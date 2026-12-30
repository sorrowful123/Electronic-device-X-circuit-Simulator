"""Does one shared observation bias per shuffled MOS batch improve transfer?"""
from functools import partial
from pathlib import Path

import numpy as np
import torch

from . import data, depth, model, observation as obs, same_bias, train

CONTROLS = ("B_same", "E_same", "B", "E")
ARMS = tuple(a for c in CONTROLS for a in (c, c+"_batch"))


def test_seed(cfg):
    return {"smoke": 20270120, "pilot": 20270121, "full": 20270122}[cfg.profile]


def selection(n, size, seed):
    """Mirror train.epoch's CPU shuffle before mapping bias indices back to device rows."""
    order = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    rng = torch.Generator().manual_seed(seed + 500000)
    independent = torch.randint(data.N_OBS, (n,), generator=rng)
    # The first device in each shuffled batch supplies only a uniform index.
    # Reuse the control stream without advancing any optimizer or noise generator.
    shared = torch.empty_like(independent)
    shared[order] = independent[order[::size]].repeat_interleave(size)[:n]
    return order, independent, shared


def shared_queries(batch, scales, seed, *, size, same):
    n = len(batch["c"])
    index = selection(n, size, seed)[2].to(batch["v"].device)
    x = model.observations(batch, scales, index)
    if not same:
        # Keep every supervised row of the broad-query control exactly as sampled.
        result = obs.queries(batch, scales, seed)
        result["x"] = x
        return result
    rows = torch.arange(n, device=index.device)
    return dict(c=batch["c"], x=x, **{k: batch[k][rows, index][:, None]
                                      for k in ("v", "temp", "y", "j")})


def spec(cfg, label, sign):
    if label not in ARMS or sign not in (1, -1) or cfg.batch != 32:
        raise ValueError("Use a known arm and 16 devices per polarity")
    base = label.removesuffix("_batch")
    settings = same_bias.spec(cfg, base, sign)
    if base != label:
        settings.update(observation_sampling="shared_after_shuffle_v1")
    return settings


def fit_one(root, out, cfg, label, sign, device="cpu", callback=None):
    settings = spec(cfg, label, sign)
    if label in CONTROLS:
        return same_bias.fit_one(root, out, cfg, label, sign, device, callback)
    sample = partial(shared_queries, size=settings["config"]["batch"], same="_same" in label)
    return obs._fit_protocol(root, out, cfg, label[0], sign, device, callback,
                             label, settings, sample)


def prepare(root, cfg, progress=print):
    if cfg.seed == test_seed(cfg):
        raise ValueError("A separate evaluation draw is required")
    data.generate(root, cfg.profile, cfg.seed, progress, splits=("train", "val"))
    data.generate(root, cfg.profile, test_seed(cfg), progress, splits=("test", "prior"))


def load(out, cfg, device="cpu"):
    return {a: obs._load_pair(out, device, a, a[0], partial(spec, cfg, a))
            for a in ARMS}


def fit(root, out, cfg, device="cpu", callback=None):
    for label in ARMS:
        for sign in (1, -1):
            cb = partial(callback, label, sign) if callback else None
            fit_one(root, out, cfg, label, sign, device, cb)


def probe(x, variance, y, held, held_variance, target):
    """Expected held-out linear readout score, using training means as baseline.

    Inputs are conditional means and diagonal variances. Use zero variance for
    deterministic features. Integrate over Gaussian noise instead of sampling it.
    """
    xc, yc = x-x.mean(0), y-y.mean(0)
    gram = xc.T @ xc + np.diag(variance.sum(0) + 1e-10*len(x))
    weights = np.linalg.solve(gram, xc.T @ yc)
    truth = target-y.mean(0)
    error = truth - (held-x.mean(0)) @ weights
    mse = np.mean(error**2 + held_variance @ (weights**2), axis=0)
    return 1. - mse / np.mean(truth**2, axis=0)


@torch.no_grad()
def readouts(training, test, networks, out, device):
    """Probe only frozen models. Card parameters are evaluation targets outside the CVAE."""
    def targets(raw):
        return np.column_stack((np.arcsinh(raw["y"][:, model.ANCHOR, 1]/1e-12),
                                raw["card"][:, 0], np.log(raw["card"][:, 1])))

    batches = [train.inputs(raw, device) for raw in (training, test)]
    train_y, test_y = targets(training), targets(test)
    rows = []
    for label, (pair, scales) in networks.items():
        encoded = []
        for batch in batches:
            x = model.observations(batch, scales)
            mu, logvar = pair.encode(x, batch["c"])
            encoded.append((mu.cpu().numpy(), logvar.exp().cpu().numpy()))
        (mean, var), (held, held_var) = encoded
        for g in range(len(data.DESIGNS)):
            a, b = training["group"] == g, test["group"] == g
            row = dict(model=label, design=data.design(g))
            for kind, x, v, h, hv in (
                ("input", train_y[a, :1], np.zeros_like(train_y[a, :1]),
                 test_y[b, :1], np.zeros_like(test_y[b, :1])),
                ("mean", mean[a], np.zeros_like(var[a]), held[b], np.zeros_like(held_var[b])),
                ("sample", mean[a], var[a], held[b], held_var[b]),
            ):
                scores = probe(x, v, train_y[a], h, hv, test_y[b])
                if not np.isfinite(scores).all():
                    raise ArithmeticError("Non-finite readout")
                row.update(zip((kind+"_"+q for q in ("ID", "VR", "log_mu")), scores))
            rows.append(row)
    train.write_csv(Path(out)/"readouts.csv", rows)


def trace(training, out, cfg):
    """Replay per-batch draws and save the first actual minibatch per polarity."""
    counts, first = [], []
    for sign in (1, -1):
        run = depth._config(cfg, sign)
        subset = np.flatnonzero(training["c"][:, 0] == sign)
        steps = run.epochs + run.tune + depth.EXTRA[cfg.profile]
        for step in range(steps):
            order, independent, shared = selection(len(subset), run.batch, run.train_seed+step)
            for k, idx in enumerate(order.split(run.batch)):
                if shared[idx].unique().numel() != 1:
                    raise AssertionError("Training batch contains mixed observations")
                j = int(shared[idx[0]])
                counts.append(dict(sign=sign, epoch=step+1, batch=k+1, size=len(idx),
                                   point=j, control_unique=independent[idx].unique().numel()))
                if not step and not k:
                    for pos, r in enumerate(idx.tolist()):
                        i = subset[r]
                        kind, w, length = data.DESIGNS[training["group"][i]]
                        vg, vd, vb, vs = training["v"][i, j]
                        first.append(dict(kind=kind, order=pos+1, uid=training["uid"][i],
                                          W_um=w, L_um=length, individual=int(independent[r]),
                                          shared=j, VGS=vg-vs, VDS=vd-vs, VBS=vb-vs,
                                          kelvin=training["temp"][i, j, 0],
                                          ID_uA=training["y"][i, j, 1]*1e6))
    train.write_csv(Path(out)/"batches.csv", counts)
    train.write_csv(Path(out)/"first_batch.csv", first)


def measure(root, out, cfg, device="cpu", *, points=33):
    rows = same_bias._measure(root, out, cfg, device, points, test_seed(cfg), load)
    training = data.read(root, cfg.profile, cfg.seed, "train")
    test = data.read(root, cfg.profile, test_seed(cfg), "test")
    readouts(training, test, load(out, cfg, device), out, device)
    trace(training, out, cfg)
    return rows


def main():
    import argparse
    from .batch_bias_plots import export
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--profile", choices=data.SIZES, default="pilot")
    parser.add_argument("--seeds", type=int, nargs="+", default=[17])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Provide unique seeds")
    torch.set_num_threads(1)
    root = args.root/"data"
    prepare(root, depth.preset(args.profile))
    paths = []
    for seed in args.seeds:
        cfg = depth.preset(args.profile, seed)
        out = args.root/args.profile/f"s{seed}"

        def update(label, sign, history):
            if len(history) % 10 == 0:
                print(seed, label, sign, len(history), history[-1]["val_loss"], flush=True)

        fit(root, out, cfg, args.device, update)
        measure(root, out, cfg, args.device)
        paths.append(out)
    report = args.root/args.profile/"report"
    export(paths, report)
    print((report/"summary.csv").read_text())


if __name__ == "__main__":
    main()
