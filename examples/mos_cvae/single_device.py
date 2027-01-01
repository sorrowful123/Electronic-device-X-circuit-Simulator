"""Decoder ablation on a fixed NMOS, then controlled variation at the same W/L/T."""
import argparse
import math
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn
from threadpoolctl import threadpool_limits

from . import data, model, train

# Width, depth, residual, activation. No Taylor gates or encoder in the single-device arms.
ARMS = {
    "A": (128, 3, False, "tanh"),
    "B": (256, 3, False, "tanh"),
    "C": (128, 9, False, "tanh"),
    "D": (128, 9, True, "tanh"),
    "E": (256, 3, True, "tanh"),
    "F": (256, 3, False, "siren"),
    "G": (256, 3, False, "sigmoid"),
    "H": (128, 9, True, "sigmoid"),
    "J": (256, 3, False, "sigmoid"),  # B's *initial function*, then optimize as sigmoid.
}
# Coverage-only variants must also be restorable without changing the original study.
_ARCHITECTURES = {**ARMS, "D_silu": (*ARMS["D"][:-1], "silu"),
                  "D_selu": (*ARMS["D"][:-1], "selu"),
                  "D_wide": (192, 9, True, "tanh"),
                  "D_deep": (128, 19, True, "tanh")}
TASKS = {"I": "ABCDEFGHJ", "II": "ABCDEFGHJ", "III": "ABCDEFGHJ",
         "M": "BDG", "IV": "BDG", "V": "BDG"}
# The paired observation experiment has its own entry point and report.
GM_TASK = "Vgm"
GM_ARMS = ("B", "D")
SPLITS = ("train", "val", "test")
SWEEPS = ("low", "mid", "high", "out")
# Each case starts from scratch. Each row in a family shares the same bias grid.
SIZES = {"smoke": ((16, 8, 7), (4, 2, 2), 4, 2),
         "pilot": ((1024, 192, 129), (32, 8, 16), 1536, 32)}
VERSION = "single01"
ANCHOR = (1.5, 1.8, 0., data.T0)


def biases(profile, split):
    """Rows are VGS, VDS, VSB and K. Reference cuts are reserved for testing."""
    n = SIZES[profile][0][SPLITS.index(split)]
    if split == "test":
        x = np.linspace(0., 3.3, n)
        return np.array([(g, d, .5, data.T0) for d in (.05, .7, 1.8) for g in x]
                        + [(2.5, d, .5, data.T0) for d in x])
    # Cover the interior plus low drain bias and the turn-on region.
    grid = torch.quasirandom.SobolEngine(4, scramble=True, seed=3100+SPLITS.index(split))
    g, d, b, region = grid.draw(n, dtype=torch.float64).numpy().T
    return np.column_stack((g*np.where(region < .25, 1.5, 3.3),
                            d*np.where((region >= .25) & (region < .5), .15, 3.3),
                            3.3*b, np.full(n, data.T0)))


def samples(root, profile, split, family):
    """Cache teacher splits separately. All statistics are fitted on train."""
    directory = Path(root)/VERSION/profile
    directory.mkdir(parents=True, exist_ok=True)
    path = directory/f"{'family' if family else 'single'}-{split}.npz"
    if not path.exists():
        i = SPLITS.index(split)
        a = np.zeros((1, 2))
        if family:
            a = np.random.default_rng([20270401, i]).normal(size=(SIZES[profile][1][i], 2))
        _write_samples(path, a, biases(profile, split))
    return _read_samples(path)


def _card(u, w):
    base = data.MOS("n")
    return data.card(0, base.reference+.01*u, base.mu0*math.exp(.05*w))


def _write_samples(path, a, points):
    v = np.vstack((ANCHOR, points))
    rows = []
    with threadpool_limits(limits=1, user_api="blas"):
        for u, w in a:
            raw = data.labels(_card(u, w), v)
            rows.append(dict(c=data.conditions(0)[1:], anchor=raw["y"][0, 1],
                             **{k: x[1:] for k, x in raw.items()}))
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        np.savez(f, a=a, **{k: np.stack([r[k] for r in rows]) for k in rows[0]})
    Path(f.name).replace(path)


def _read_samples(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: torch.from_numpy(f[k]) for k in f.files}


def with_anchor_gm(batch):
    """Recreate only the fixed observation from the original V1.1 card.

    Round 14 cached ID but no derivative at the anchor. Check device alignment
    before dropping the two privileged coordinates. No query labels are read.
    """
    gm = []
    with threadpool_limits(limits=1, user_api="blas"):
        for (u, w), observed in zip(batch["a"].numpy(), batch["anchor"], strict=True):
            raw = data.labels(_card(u, w), np.array([ANCHOR]))
            if not math.isclose(raw["y"][0, 1], float(observed),
                                rel_tol=1e-12, abs_tol=1e-18):
                raise ValueError("Anchor current and card do not match")
            gm.append(raw["j"][0, 1, 0])
    return dict(anchor_gm=batch["anchor"].new_tensor(gm),
                **{k: v for k, v in batch.items() if k != "a"})


class _Sigmoid(model.Decoder):
    def _activate(self, k, u):
        return u.sigmoid()


class _SiLU(model.Decoder):
    def _activate(self, k, u):
        return nn.functional.silu(u)


class _SELU(model.Decoder):
    def _activate(self, k, u):
        return nn.functional.selu(u)


class Experiment(nn.Module):
    def __init__(self, arm, task):
        super().__init__()
        self.task = task
        width, depth, skip, act = _ARCHITECTURES[arm]
        decoder = {"sigmoid": _Sigmoid, "silu": _SiLU, "selu": _SELU}.get(act, model.Decoder)
        self.decoder = decoder((width,)*depth, 1, residual=skip, latent=4)
        self.encoder = model.encoder_layers(7, (32, 32), 4) if task == "V" else None
        if act == "siren":
            self.decoder.siren_omega = torch.tensor([3.]+[1.]*(depth-1), dtype=torch.float64)


@torch.no_grad()
def build(arm, task, seed):
    if task == GM_TASK and arm in GM_ARMS:
        net = build(arm, "V", seed)
        net.task = task
        # Add one trainable column. Preserve all paired draws and initial outputs.
        first = net.encoder[0]
        with torch.random.fork_rng(devices=[]):
            wide = nn.Linear(8, first.out_features, dtype=first.weight.dtype)
        wide.weight[:, :7].copy_(first.weight)
        wide.weight[:, 7].zero_()
        wide.bias.copy_(first.bias)
        net.encoder[0] = wide
        return net
    if task not in TASKS or arm not in _ARCHITECTURES:
        raise ValueError("Unknown experiment")
    if arm == "J":
        return equivalent_sigmoid(build("B", task, seed)).train()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        net = Experiment(arm, task)
        # Pair decoder draws even when the V encoder is present.
        rng = torch.Generator().manual_seed(seed)
        for layer in net.modules():
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight, generator=rng)
                nn.init.zeros_(layer.bias)
        if _ARCHITECTURES[arm][-1] == "siren":
            for k, layer in enumerate(net.decoder.layers[:-1]):
                n = layer.in_features
                half = 1/n if k == 0 else math.sqrt(6/n)
                layer.weight.mul_(half/math.sqrt(6/(n+layer.out_features)))
    return net


def scales(batch):
    def rms(a, floor):
        return a.square().mean((0, 1)).sqrt().clamp_min(floor)
    y, j = batch["y"], batch["j"]
    x = torch.asinh(batch["anchor"]/1e-12)
    stats = dict(i=rms(y[..., 1], 1e-12), q=rms(y[..., 4:], 1e-22),
                 g=rms(j[..., 1, :], 1e-12), cap=rms(j[..., 4:, :], 1e-22),
                 mean=x.mean(), std=x.std(unbiased=False).clamp_min(1e-6))
    if "anchor_gm" in batch:
        g = batch["anchor_gm"]
        stats.update(gm_mean=g.mean(), gm_std=g.std(unbiased=False).clamp_min(1e-12))
    return stats


def latent(net, b, sc, noise=None):
    # 'a' is privileged information for IV only. The V encoder sees one current.
    c = b["c"]
    if net.task == "IV":
        return torch.cat((b["a"], torch.zeros_like(c)), -1), None
    if net.task not in ("V", GM_TASK):
        return c.new_zeros(len(c), 4), None
    x = (torch.asinh(b["anchor"]/1e-12)-sc["mean"])/sc["std"]
    vg, vd, vsb, temp = ANCHOR
    conditions = c.new_tensor([vg/3.3, vd/3.3, -vsb/3.3, temp/data.T0]).expand(len(c), -1)
    features = [x[:, None], conditions, c]
    if net.task == GM_TASK:
        gm = (b["anchor_gm"]-sc["gm_mean"])/sc["gm_std"]
        features.append(gm[:, None])
    mu, logvar = net.encoder(torch.cat(features, -1)).chunk(2, -1)
    logvar = logvar.clamp(-16., 8.)
    z = mu if noise is None else mu + noise*torch.exp(.5*logvar)
    return z, .5*(mu.square()+logvar.exp()-1.-logvar).sum(-1).mean()


def loss(net, b, sc, *, training=False, noise=None, beta=1e-4):
    z, kl = latent(net, b, sc, noise)
    args = z, b["c"], b["v"], b["temp"]
    y, j = b["y"], b["j"]
    terms = {}
    if net.task in ("I", "II"):
        v = b["v"].detach().requires_grad_(net.task == "II")
        i = net.decoder(z, b["c"], v, b["temp"])[0]
        if net.task == "II":
            g = torch.autograd.grad(i.sum(), v, create_graph=training)[0]
    else:
        pred, jac = net.decoder.stamp(*args, training=training)
        i, g = pred[..., 1], jac[..., 1, :]
        terms["q"] = ((pred[..., 4:]-y[..., 4:])/sc["q"]).square().mean()
        terms["cap"] = .25*((jac[..., 4:, :]-j[..., 4:, :])/sc["cap"]).square().mean()
    terms["linear"] = ((i-y[..., 1])/sc["i"]).square().mean()
    terms["log"] = ((torch.asinh(i/1e-12)-torch.asinh(y[..., 1]/1e-12))/4).square().mean()
    if net.task != "I":
        terms["g"] = ((g-j[..., 1, :])/sc["g"]).square().mean()
    if net.task == "M":
        terms["mono"] = 25*model.monotonicity(g[..., 1], sc["g"][1])
    if kl is not None:
        terms["kl"] = beta*kl
    return terms


def batches(b, seed, steps, device):
    """64 paired queries per update. Family batches use 4 devices x 16 points."""
    n, points = b["v"].shape[:2]
    size = min(points, 64)
    devices = min(4, n)
    rng = torch.Generator().manual_seed(74100+seed)
    for k in range(steps):
        if k % (points//size) == 0:
            order = torch.randperm(points, generator=rng).reshape(-1, size).to(device)
        ix = order[k % len(order)].reshape(devices, -1)
        rows = torch.randperm(n, generator=rng)[:devices].to(device)
        yield {key: val[rows] if key in ("c", "a", "anchor", "anchor_gm") else val[rows[:, None], ix]
               for key, val in b.items()}


def restore(path, device="cpu"):
    saved = torch.load(path, weights_only=True, map_location=device)
    if saved["version"] != VERSION:
        raise ValueError("Incompatible single-device checkpoint")
    net = build(saved["arm"], saved["task"], saved["seed"]).to(device)
    net.load_state_dict(saved["state"])
    return net.eval(), saved["scales"], saved["history"]


def fit(root, profile, task, arm, seed, device="cpu"):
    if arm not in (GM_ARMS if task == GM_TASK else TASKS[task]):
        raise ValueError("Not in the paired design")
    path = Path(root)/VERSION/profile/f"s{seed}"/f"{task}-{arm}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    steps, period = SIZES[profile][2:]
    meta = dict(version=VERSION, profile=profile, arm=arm, task=task, seed=seed)
    if path.exists():
        saved = torch.load(path, weights_only=True, map_location="cpu")
        if any(saved[k] != v for k, v in meta.items()) or saved["history"][-1]["step"] != steps:
            raise ValueError(f"Unexpected checkpoint at {path}")
        return path

    def read(split):
        raw = samples(root, profile, split, task in ("IV", "V", GM_TASK))
        if task == GM_TASK:
            raw = with_anchor_gm(raw)
        return {k: v.to(device) for k, v in raw.items()}

    tr, val = read("train"), read("val")
    sc = scales(tr)
    net = build(arm, task, seed).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=.002)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00002)
    rng = torch.Generator().manual_seed(14200+seed)
    best, history, running = math.inf, [], 0.
    for step, batch in enumerate(batches(tr, seed, steps, device), 1):
        noise = None
        if task in ("V", GM_TASK):
            noise = torch.randn((len(batch["c"]), 4), dtype=torch.float64, generator=rng).to(device)
        opt.zero_grad(set_to_none=True)
        terms = loss(net, batch, sc, training=True, noise=noise, beta=1e-4*min(1., 5*step/steps))
        total = sum(terms.values())
        total.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5., error_if_nonfinite=True)
        opt.step()
        running = running+total.detach()
        if step % period == 0:
            # Validation uses posterior means and the final KL coefficient.
            terms = {k: float(v.detach()) for k, v in loss(net, val, sc).items()}
            score = sum(terms.values())
            if not math.isfinite(score):
                raise FloatingPointError("Nonfinite validation score")
            history.append(dict(step=step, lr=opt.param_groups[0]["lr"], train=float(running/period),
                                val=score, **terms))
            running = 0.
            if score < best:
                best = score
                state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        scheduler.step()
    train.save(path, dict(**meta, state=state, scales=sc, history=history))
    return path


@torch.no_grad()
def equivalent_sigmoid(net):
    """Change coordinates of a trained B network, without fitting any labels.

    h = tanh(u) = 2 sigmoid(2u) - 1. Fold this affine map into the next
    weight AND bias. The final affine outputs h,m,p,r stay unchanged.
    """
    d = net.decoder
    if (type(d) is not model.Decoder or d.residual or d.widths != (256,)*3
            or d.siren_omega is not None):
        raise ValueError("This coordinate change requires the plain B arm")
    target = build("G", net.task, 0).to(next(net.parameters()).device)
    if net.encoder is not None:
        target.encoder.load_state_dict(net.encoder.state_dict())
    for k, (src, dst) in enumerate(zip(d.layers, target.decoder.layers)):
        scale = 1. if k == len(d.layers)-1 else 2.
        dst.weight.copy_(src.weight*(2. if k else 1.)*scale)
        shift = src.weight.sum(dim=1) if k else 0.
        dst.bias.copy_((src.bias-shift)*scale)
    return target.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--profile", choices=SIZES, default="pilot")
    parser.add_argument("--seeds", nargs="+", type=int, default=[21, 22, 23])
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    for seed in args.seeds:
        for task in args.tasks:
            for arm in TASKS[task]:
                if arm in args.arms:
                    print(fit(args.root, args.profile, task, arm, seed, args.device), flush=True)
    from .single_report import report
    print(report(args.root, args.profile, args.seeds, args.tasks, args.arms))


if __name__ == "__main__":
    main()
