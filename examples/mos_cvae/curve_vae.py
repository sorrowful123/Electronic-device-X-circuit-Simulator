"""Two-stage statistical NMOS model. VAE observations stay fixed across ANN arms."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from threadpoolctl import threadpool_limits

from . import data
from .train import save, write_csv

VERSION = "curves01"
ARMS = ("two", "eight")
SEEDS = (21, 22, 23)
DRAINS = (.05, 3.3, .1, .25, .5, 1., 1.5, 2.5)
SWEEPS = ("VD0.7", "VD1.8", "VG1.5", "VG2.8")
# Two points on observation sweeps and two on unseen drain sweeps.
PROBES = ((1.2375, .05), (2.805, 3.3), (1.2375, .7), (2.805, 1.8))


def grid(kind):
    g = np.linspace(0., 3.3, 81)
    if kind in ("obs", "extra"):
        drains = DRAINS[:2] if kind == "obs" else DRAINS[2:]
        return np.array([(vg, vd) for vd in drains for vg in g])
    if kind == "probe":
        x = np.linspace(0., 3.3, 67)
        return np.array([(vg, vd) for vd in (.7, 1.8) for vg in x] +
                        [(vg, vd) for vg in (1.5, 2.8) for vd in x])
    if kind == "prior":
        return np.array(PROBES)
    raise ValueError(kind)


def device(profile, split, index):
    """Reproduce the group-0 draw in data.sample without creating unused labels."""
    rng = np.random.default_rng([data.default_seed(profile), 0, data.SPLITS.index(split), index])
    u, w = rng.standard_normal(2)
    base = data.MOS("n")
    return data.card(0, base.reference+.01*u, base.mu0*math.exp(.05*w))


def _row(job):
    profile, split, index = job
    model = device(profile, split, index)
    row = {"card": (model.reference, model.mu0)}
    kinds = {"train": ("obs", "extra"), "val": ("obs", "extra"),
             "test": ("obs", "probe"), "prior": ("prior",)}
    for k in kinds[split]:
        v = grid(k)
        if split == "test":
            pts = np.column_stack((v, np.zeros(len(v)), np.full(len(v), data.T0)))
            raw = data.labels(model, pts)
            row[k] = np.column_stack((raw["y"][:, 1], raw["j"][:, 1, :2]))
        else:
            row[k] = np.array([model.evaluate(float(g), float(d), 0., 0.).currents[1]
                               for g, d in v])
    return row


def folder(root, profile):
    return Path(root)/VERSION/profile


def generate(root, profile, workers=1):
    if workers < 1:
        raise ValueError("workers must be positive")
    dest = folder(root, profile)
    dest.mkdir(parents=True, exist_ok=True)
    path = dest/"teacher.npz"
    if not path.exists():
        raw = {}
        with threadpool_limits(limits=1, user_api="blas"):
            pool = ProcessPoolExecutor(workers) if workers > 1 else None
            try:
                for split, n in zip(data.SPLITS, data.SIZES[profile][:4]):
                    jobs = [(profile, split, i) for i in range(n)]
                    rows = list((pool.map if pool else map)(_row, jobs))
                    for key in rows[0]:
                        raw[f"{split}_{key}"] = np.stack([r[key] for r in rows])
                    print("V1.1", split, n, flush=True)
            finally:
                if pool:
                    pool.shutdown()
        tmp = path.with_suffix(".partial.npz")
        np.savez_compressed(tmp, **raw)
        tmp.replace(path)
    with np.load(path) as f:
        raw = dict(f)
    for split, n in zip(data.SPLITS, data.SIZES[profile][:4]):
        cards = np.array([(m.reference, m.mu0) for m in
                          (device(profile, split, j) for j in range(n))])
        if not np.allclose(raw[split+"_card"], cards, rtol=1e-12, atol=0.):
            raise ValueError("Unexpected device split")
    for key, value in raw.items():
        if not np.isfinite(value).all():
            raise ValueError(key)
        if key.endswith(("obs", "extra")) and (value[..., 0] if value.ndim == 3 else value).min() <= 0:
            raise ValueError("log current requires positive samples")
    return raw


def curve_encoder():
    return nn.Sequential(nn.Linear(162, 256), nn.Tanh(), nn.Linear(256, 128),
                         nn.Tanh(), nn.Linear(128, 64), nn.Tanh(), nn.Linear(64, 6))


class VAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = curve_encoder()
        self.decode = nn.Sequential(nn.Linear(3, 64), nn.Tanh(), nn.Linear(64, 128),
                                    nn.Tanh(), nn.Linear(128, 256), nn.Tanh(), nn.Linear(256, 162))

    def encode(self, x):
        return self.encoder(x).chunk(2, dim=-1)  # mean, log variance


def vae_loss(net, x, eps):
    mu, lv = net.encode(x)
    pred = net.decode(mu + eps*(lv*.5).exp())
    kl = .5*(mu.square()+lv.exp()-lv-1).sum(-1).mean()
    return .99*(pred-x).square().mean()+.01*kl


def z_range(mu):
    lo = mu.amin(0)
    return lo, (mu.amax(0)-lo).clamp_min(1e-12)


class Current(nn.Module):
    """Inputs in V and scaled latent coordinates. Fixed W,L map to zero."""
    def __init__(self):
        super().__init__()
        self.ann = nn.Sequential(nn.Linear(7, 30), nn.Tanh(), nn.Linear(30, 30),
                                 nn.Tanh(), nn.Linear(30, 1))

    def log_g(self, v, z):
        features = torch.cat((.1*v, torch.zeros_like(v), z), -1)
        return self.ann(features).squeeze(-1)

    def forward(self, v, z):
        return v[..., 1]*10.**self.log_g(v, z)


def ann_loss(pred, target):
    # Eq. 4 on log10(I_D/V_DS), sorting the scalar samples in a batch.
    w1 = (pred.flatten().sort().values-target.flatten().sort().values).abs().mean()
    return (pred-target).square().mean()+.005*w1


def response(net, v, z):
    v = v.detach().requires_grad_(True)
    i = net(v, z.detach())
    g, = torch.autograd.grad(i.sum(), v)
    return torch.cat((i.detach().unsqueeze(-1), g), -1)


def optimize(net, objective, stage, history, smoke, *, groups=None):
    is_vae = stage == "vae"
    steps, period = (4, 2) if smoke else ((2000, 20) if is_vae else (20000, 200))
    opt = torch.optim.Adam(net.parameters() if groups is None else groups, lr=.001 if is_vae else .005)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00002)
    total = torch.zeros((), dtype=torch.float64, device=next(net.parameters()).device)
    best = math.inf
    for step in range(1, steps+1):
        opt.zero_grad(set_to_none=True)
        loss = objective(False)
        loss.backward()
        opt.step()
        decay.step()
        total += loss.detach()
        if step % period == 0:
            with torch.no_grad():
                val = objective(True).item()
            if not (math.isfinite(val) and math.isfinite(total.item())):
                raise ArithmeticError(f"{stage} loss at {step}")
            history.append(dict(stage=stage, step=step, train=total.item()/period, val=val))
            total.zero_()
            if val < best:
                best = val
                state = {k: t.cpu().clone() for k, t in net.state_dict().items()}
    net.load_state_dict(state)
    return state


def fit(root, profile, seed, raw, device="cpu"):
    dest = folder(root, profile)/f"s{seed}"
    dest.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    def tensor(x):
        return torch.as_tensor(x, device=device, dtype=torch.float64)

    curves = [tensor(raw[s+"_obs"]).log10() for s in ("train", "val")]
    center = curves[0].mean(0)
    scale = curves[0].std(0, unbiased=False).clamp_min(1.e-12)
    train, val = [(x-center)/scale for x in curves]
    net = VAE().double().to(device)
    fixed_eps = torch.randn(16, len(val), 3, device=device, dtype=train.dtype)

    def vae_step(check):
        if check:
            return vae_loss(net, val, fixed_eps)
        return vae_loss(net, train, torch.randn(len(train), 3, device=device, dtype=train.dtype))

    history = []
    state = optimize(net, vae_step, "vae", history, profile == "smoke")
    with torch.no_grad():
        mu, val_mu = net.encode(train)[0], net.encode(val)[0]
        lo, span = z_range(mu)
        codes = [(m-lo)/span for m in (mu, val_mu)]
    models = {}
    for arm in ARMS:
        torch.manual_seed(seed+10000)
        ann = Current().double().to(device)
        kinds = ("obs",) if arm == "two" else ("obs", "extra")
        points = tensor(np.vstack([grid(k) for k in kinds]))
        targets = []
        for split in ("train", "val"):
            currents = tensor(np.hstack([raw[f"{split}_{k}"] for k in kinds]))
            targets.append((currents/points[:, 1]).log10())

        def ann_step(check):
            if check:
                inputs = points.expand(len(val), -1, 2)
                z = codes[1][:, None].expand(-1, len(points), 3)
                return ann_loss(ann.log_g(inputs, z), targets[1])
            i = torch.randint(len(train), (256,), device=device)
            j = torch.randint(len(points), (256,), device=device)
            return ann_loss(ann.log_g(points[j], codes[0][i]), targets[0][i, j])

        models[arm] = optimize(ann, ann_step, arm, history, profile == "smoke")
        print(seed, arm, min(h["val"] for h in history if h["stage"] == arm), flush=True)
    path = dest/"model.pt"
    save(path, dict(version=VERSION, profile=profile, seed=seed, vae=state, models=models,
                    history=history, center=center.cpu(), scale=scale.cpu(), lo=lo.cpu(),
                    span=span.cpu(), prior_mu=mu.mean(0).cpu(), prior_sd=mu.std(0).cpu()))
    write_csv(dest/"history.csv", history)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--profile", choices=("smoke", "full"), default="full")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--workers", type=int, default=1, help="V1.1 generation processes")
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    seeds = tuple(dict.fromkeys(args.seeds))
    raw = generate(args.root, args.profile, args.workers)
    if not args.evaluate_only:
        for seed in seeds:
            fit(args.root, args.profile, seed, raw, args.device)
    from .curve_results import evaluate
    from .curve_plots import report
    report(evaluate(args.root, args.profile, seeds, raw))


if __name__ == "__main__":
    main()
