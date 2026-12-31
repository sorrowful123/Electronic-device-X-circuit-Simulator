"""Paired experiment. Only train and validation data are opened here."""
from copy import deepcopy
from dataclasses import asdict, dataclass
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch

from .data import DATA_VERSION, DESIGNS, N_OBS, SIZES, T0, default_seed, read
from .model import (CVAE, compact, encoder_layers, fit_scales, keep_indices, losses, objective,
                    observations, taylor_scores)


@dataclass(frozen=True)
class Config:
    profile: str = "pilot"
    seed: int = 137
    train_seed: int = 17
    epochs: int = 60
    tune: int = 10
    batch: int = 32
    lr: float = .002
    beta: float = .0001
    wg: float = .25
    wc: float = .25
    fraction: float = .2
    width: int = 64

    def __post_init__(self):
        if self.profile not in SIZES or min(self.batch, self.epochs, self.tune) < 1:
            raise ValueError("Invalid experiment size")
        if self.lr <= 0 or min(self.beta, self.wg, self.wc) < 0:
            raise ValueError("Check the loss and optimizer settings")
        if not 1 <= round(3 * self.width * self.fraction) <= 3 * (self.width - 8):
            raise ValueError("Need at least 8 retained neurons per hidden layer")


@dataclass(frozen=True)
class TuneConfig(Config):
    """Longer D16 tune phase with a paired random stream for the final phase."""
    extra_tune: int = 0
    final_epochs: int = 0

    def __post_init__(self):
        super().__post_init__()
        if not 0 <= self.extra_tune < self.tune or self.final_epochs < 1:
            raise ValueError("Invalid phase lengths")


@dataclass(frozen=True)
class RegularizedConfig(Config):
    """Keep the original D16 L2 configuration and positional argument order."""
    l2: float = 0.
    extra_tune: int = 0
    final_epochs: int = 0

    def __post_init__(self):
        super().__post_init__()
        if not np.isfinite(self.l2) or self.l2 < 0:
            raise ValueError("Invalid L2 coefficient")
        if not 0 <= self.extra_tune < self.tune or self.final_epochs < 1:
            raise ValueError("Invalid phase lengths")


def weight_norm(model):
    """Joint Euclidean norm of linear weights. Biases are not penalized."""
    weights = [m.weight.flatten() for m in model.modules() if isinstance(m, torch.nn.Linear)]
    return torch.linalg.vector_norm(torch.cat(weights))


def _epoch_seed(cfg, phase, step):
    # Insert new tune epochs after all old draws in RNG space. This keeps
    # the final phase paired, including shuffled samples and posterior noise.
    if phase == "base":
        return cfg.train_seed + step
    start = cfg.train_seed + cfg.epochs
    extra = cfg.extra_tune if isinstance(cfg, (TuneConfig, RegularizedConfig)) else 0
    if phase == "final":
        return start + cfg.tune - extra + step
    if extra and step >= cfg.tune - extra:
        return start + step + cfg.final_epochs
    return start + step


def preset(profile):
    epochs, tune = {"smoke": (3, 1), "pilot": (60, 10), "full": (160, 20)}[profile]
    return Config(profile=profile, seed=default_seed(profile), epochs=epochs, tune=tune)


def inputs(raw, device, scales=None):
    # Deliberately whitelist inputs: no model-card variation or device ID enters the net.
    data = {k: torch.as_tensor(raw[k], device=device)
            for k in ("c", "group", "v", "temp", "y", "j")}
    if scales is not None:
        data["x"] = observations(data, scales)
    return data


def subset(data, idx):
    return {k: v[idx] for k, v in data.items()}


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def save(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def load_model(path, device="cpu"):
    data = torch.load(path, map_location=device, weights_only=True)
    model = CVAE(data["widths"], data.get("polarity", 0),
                 residual=data.get("residual", False), protocol=data.get("protocol")).to(device)
    # The observation protocol fixes the input and latent sizes, not the hidden widths.
    if model.protocol == "E":
        hidden = tuple(data["state"][f"encoder.{i}.weight"].shape[0] for i in (0, 2))
        if hidden != (model.encoder[0].out_features, model.encoder[2].out_features):
            model.encoder = encoder_layers(model.encoder[0].in_features, hidden,
                                           model.decoder.latent).to(device)
    omega = data["state"].get("decoder.siren_omega")
    if omega is not None:
        if (omega.shape != (len(model.decoder.widths),) or not torch.isfinite(omega).all()
                or (omega <= 0).any()):
            raise ValueError("Invalid SIREN frequencies")
        model.decoder.siren_omega = torch.empty_like(omega)
    model.load_state_dict(data["state"])
    return model.eval(), data["scales"]


def prior_queries(batch, polarity, generator, latent=2):
    """One new device per row, 16 independent bias queries, no teacher labels."""
    n = len(batch["c"])
    z = torch.randn(n, latent, dtype=torch.float64, generator=generator)
    v = 3.3 * torch.rand(n, 16, 4, dtype=z.dtype, generator=generator)
    v *= z.new_tensor([polarity, polarity, -polarity, 0.])
    t = z.new_tensor([260., T0, 380.])[torch.randint(3, (n, 16, 1), generator=generator)]
    return tuple(a.to(batch["c"].device) for a in (z, v, t))


def epoch(model, data, scales, cfg, beta, seed, opt=None, mono=0.):
    train = opt is not None
    model.train(train)
    n = len(data["c"])
    # Separate deterministic stream per epoch, identical in both tuning arms.
    rng = torch.Generator().manual_seed(seed)
    # Validation uses a frozen independent draw, without perturbing the paired stream.
    extra = torch.Generator().manual_seed(seed + 200000 if train else cfg.train_seed + 300000)
    order = torch.randperm(n, generator=rng) if train else torch.arange(n)
    noise = torch.randn(n, model.decoder.latent, dtype=torch.float64, generator=rng) if train else None
    stats = {}
    for idx in order.split(cfg.batch):
        batch = subset(data, idx.to(data["c"].device))
        eps = noise[idx].to(batch["c"].device) if train else None
        if train:
            opt.zero_grad(set_to_none=True)
        parts = losses(model, batch, scales, noise=eps, training=train,
                       start=0 if train else N_OBS,
                       prior=prior_queries(batch, model.decoder.polarity, extra, model.decoder.latent) if mono else None)
        parts["loss"] = objective(parts, beta, cfg.wg, cfg.wc, mono)
        if isinstance(cfg, RegularizedConfig):
            # Use the same prediction + KL criterion for validation in all new arms.
            if train:
                parts["l2"] = weight_norm(model)
                if cfg.l2:
                    parts["loss"] = parts["loss"] + cfg.l2 * parts["l2"]
            else:
                parts["l2"] = weight_norm(model).detach()
        if train:
            parts["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10., error_if_nonfinite=True)
            opt.step()
        for key, value in parts.items():
            stats[key] = stats.get(key, 0.) + value.detach() * len(idx) / n
    result = {key: float(value) for key, value in stats.items()}
    if not all(np.isfinite(list(result.values()))):
        raise ArithmeticError(f"Non-finite losses at epoch seed {seed}")
    return result


@torch.no_grad()
def latent_stats(model, val):
    """Per-design aggregate posterior moments. The prior has mean 0 and std 1."""
    mu, logvar = model.encode(val["x"], val["c"])
    # read() concatenates equal-sized contiguous groups in design order.
    means = mu.reshape(len(DESIGNS)//2 if model.decoder.polarity else len(DESIGNS), -1, mu.shape[-1])
    var = means.var(1, unbiased=False) + logvar.exp().reshape_as(means).mean(1)
    return dict(z_mean_abs=float(means.mean(1).abs().mean()),
                z_std_min=float(var.sqrt().min()), z_std_max=float(var.sqrt().max()))


def fit_phase(name, model, train, val, scales, cfg, folder, history, callback, *, mono=0.,
              extension=0, epoch_data=None):
    warm = name == "base"
    count, lr = (cfg.epochs, cfg.lr) if warm else (cfg.tune, cfg.lr * .25)
    if extension:
        count = extension
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=count, eta_min=lr*.1)
    last = folder / f"{name}-resume.pt"
    best_path = folder / f"{name}.pt"
    best, first = float("inf"), 0
    if last.exists():
        checkpoint = torch.load(last, weights_only=True, map_location="cpu")
        model.load_state_dict(checkpoint["state"])
        opt.load_state_dict(checkpoint["optimizer"])
        schedule.load_state_dict(checkpoint["schedule"])
        first, best = checkpoint["epoch"], checkpoint["best"]
        history.extend(checkpoint["rows"])
    for step in range(first, count):
        start = time.perf_counter()
        beta = cfg.beta * min(1., (step+1) / max(1., .2*count)) if warm else cfg.beta
        seed = _epoch_seed(cfg, "base" if warm else "final" if extension else "tune", step)
        samples = train if epoch_data is None else epoch_data(train, scales, seed)
        tr = epoch(model, samples, scales, cfg, beta, seed, opt, mono)
        # Fixed KL cost and posterior means for model selection, no anchor targets.
        va = epoch(model, val, scales, cfg, cfg.beta, seed, mono=mono)
        row = dict(phase=name, epoch=step+1, beta=beta, lr=opt.param_groups[0]["lr"],
                   seconds=time.perf_counter()-start,
                   **latent_stats(model, val),
                   **{"train_"+k: v for k, v in tr.items()},
                   **{"val_"+k: v for k, v in va.items()})
        history.append(row)
        schedule.step()
        if va["loss"] < best:
            best = va["loss"]
            save(best_path, dict(state=model.state_dict(), scales=scales, mono=mono,
                                 polarity=model.decoder.polarity, residual=model.decoder.residual,
                                 protocol=model.protocol, widths=model.decoder.widths, epoch=step+1,
                                 val_loss=best, config=asdict(cfg), data_version=DATA_VERSION))
        if (step+1) % 5 == 0 or step+1 == count:
            save(last, dict(state=model.state_dict(), epoch=step+1, best=best,
                            optimizer=opt.state_dict(), schedule=schedule.state_dict(),
                            rows=history[-(step+1):]))
            write_csv(folder / "history.csv", history)
        if callback:
            callback(history)
    return load_model(best_path, next(model.parameters()).device)[0]


def compare(root, out, cfg, device="cpu", callback=None):
    """Share one unpruned warm start. Branch A and B see the same fine-tuning budget."""
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=True)
    config = dict(**asdict(cfg), data_version=DATA_VERSION)
    path = folder / "config.json"
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError("This run uses different settings. Choose a new output folder.")
    write_json(path, config)
    write_json(folder / "runtime.json", dict(torch=str(torch.__version__), numpy=np.__version__,
               device=str(device), gpu=torch.cuda.get_device_name(device)
               if torch.device(device).type == "cuda" else None, dtype="float64"))
    torch.manual_seed(cfg.train_seed)
    train = inputs(read(root, cfg.profile, cfg.seed, "train"), device)
    scales = fit_scales(train)
    train["x"] = observations(train, scales)
    val = inputs(read(root, cfg.profile, cfg.seed, "val"), device, scales)
    history = []
    base = CVAE((cfg.width,) * 3).to(device)
    base = fit_phase("base", base, train, val, scales, cfg, folder, history, callback)
    # Score only training devices. Keep all polarities and dimensions represented.
    path = folder / "pruning.json"
    if path.exists():
        keep = json.loads(path.read_text())["keep"]
    else:
        start = time.perf_counter()
        batches = ((subset(train, train["group"] == group), scales) for group in range(len(DESIGNS)))
        scores = taylor_scores(base, batches, cfg.wg, cfg.wc)
        keep = keep_indices(scores, cfg.fraction)
        write_json(path, dict(keep=keep, scores=[s.cpu().tolist() for s in scores],
                              seconds=time.perf_counter()-start))
    for name, branch in (("dense", deepcopy(base)), ("taylor", compact(base, keep))):
        fit_phase(name, branch, train, val, scales, cfg, folder, history, callback)
    return history
