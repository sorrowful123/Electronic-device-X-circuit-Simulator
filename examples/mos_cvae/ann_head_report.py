"""Held-out evaluation of the five output laws. All saved signals use SI units."""
import argparse
from pathlib import Path

import numpy as np
import torch

from . import ann_heads as ann, single_device as old
from .train import write_csv

AXIS = np.arange(67)/20
BODIES = (0., .5, 1.5)
LABELS = ("id", "gm", "gds", "gmb")
LIMIT = -1e-11


def grid():
    return np.array([(g, d, b, old.data.T0) for b in BODIES for d in AXIS for g in AXIS])


def reference(profile):
    points = np.vstack([grid(), old.biases(ann.base_profile(profile), "test")])
    held = set(map(tuple, points))
    for split in (ann.train_biases(profile), old.biases(ann.base_profile(profile), "val")):
        if held.intersection(map(tuple, split)):
            raise ValueError("Evaluation intersects training or validation")
    raw = old.data.labels(old._card(0., 0.), points)
    ref = np.column_stack((raw["y"][:, 1], raw["j"][:, 1, :3]))
    return torch.from_numpy(raw["v"]), ref


def metrics(pred, ref):
    if not np.isfinite(pred).all():
        raise FloatingPointError("Nonfinite prediction")
    rmse = np.mean((pred-ref)**2, axis=0)**.5
    norm = rmse/np.maximum(np.abs(ref).max(0), 1.e-30)
    return dict(zip(LABELS, norm), rmse_A=rmse[0], rmse_gds_S=rmse[2],
                negative=int((pred[:, 2] < LIMIT).sum()), min_gds_S=pred[:, 2].min(),
                count=len(pred))


def audit(net, v):
    # Include the troubled region, the origin and points outside this one cut.
    sample = torch.cat((v[::137], v[[0, 67*67+7*67+30, 67*67+16*67+30]]))
    _, g = ann.response(net, sample)
    with torch.no_grad():
        h = 2.e-5
        cols = []
        for dv in h*torch.eye(4, dtype=v.dtype):
            cols.append((net(sample-2*dv)-8*net(sample-dv)+8*net(sample+dv)
                         -net(sample+2*dv))/(12*h))
        diff = (torch.stack(cols, -1)-g).abs().max().item()
        zero = net(v[v[:, 1] == v[:, 3]]).abs().max().item()
        # Reverse only the low-drain cut. Negative d is outside the fit domain.
        probe = v[(v[:, 1] == .05) & (v[:, 0] > .1)]
        swap = (net(probe)+net(probe[:, [0, 3, 2, 1]])).abs().max().item()
    values = dict(fd_err_S=diff, zero_A=zero, reverse_50mV_A=swap,
                  gauge_S=g.sum(-1).abs().max().item(), probes=len(g))
    if not np.isfinite(list(values.values())).all():
        raise FloatingPointError(values)
    return values


def evaluate(root, profile, seeds, dest, *, variants=None):
    v, ref = reference(profile)
    pairs = variants if variants is not None else [(arm, "tanh") for arm in ann.ARMS]
    n = len(AXIS)
    total = len(BODIES)*n*n
    curves = old.SIZES[ann.base_profile(profile)][0][2]
    fields = dict(v=v.numpy(), reference=ref)
    rows, sweeps, history, checks = [], [], [], []
    for use_g, mode in ((True, "IG"), (False, "I")):
        for arm, activation in pairs:
            for seed in seeds:
                path = ann.location(root, profile, arm, seed, use_g, activation)
                net, ck = ann.restore(path)
                if (net.activation != activation or
                        (ck["arm"], ck["use_g"], ck["seed"], ck["profile"]) != (arm, use_g, seed, profile)):
                    raise ValueError(f"Wrong run: {path}")
                meta = dict(mode=mode, arm=arm, seed=seed)
                if variants is not None:
                    meta["activation"] = activation
                checks.append(dict(**meta, **audit(net, v)))
                history.extend({**meta, **r, "g": r.get("g", "")} for r in ck["history"])
                chunks = []
                for part in v.split(1024):
                    i, g = ann.response(net, part)
                    chunks.append(torch.cat((i[:, None], g[:, :3]), -1).numpy())
                pred = np.concatenate(chunks)
                key = f"{mode}_{arm}_{seed}"
                fields[key if variants is None else f"{key}_{activation}"] = pred
                if arm in "DE" and pred[:, 2].min() < LIMIT:
                    raise AssertionError("Negative gds in monotonic model")
                if arm in "CDE" and checks[-1]["zero_A"] > 1.e-16:
                    raise AssertionError("Nonzero current at zero VDS")
                for j, body in enumerate(BODIES):
                    sl = slice(j*n*n, (j+1)*n*n)
                    y = pred[sl].reshape(n, n, 4)
                    rows.append(dict(**meta, VSB=body, parameters=sum(p.numel() for p in net.parameters()),
                                     step=ck["best_step"], **metrics(pred[sl], ref[sl]),
                                     gds_035_S=y[7, 30, 2], gds_080_S=y[16, 30, 2],
                                     delta_A=y[17, 30, 0]-y[15, 30, 0]))
                for k, label in enumerate(old.SWEEPS):
                    sl = slice(total+k*curves, total+(k+1)*curves)
                    sweeps.append(dict(**meta, sweep=label, **metrics(pred[sl], ref[sl])))
        print(mode, "evaluated", flush=True)
    dest.mkdir(parents=True, exist_ok=True)
    for name, values in (("scores", rows), ("sweeps", sweeps), ("history", history), ("audit", checks)):
        write_csv(dest/f"{name}.csv", values)
    np.savez_compressed(dest/"signals.npz", **fields)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--profile", choices=ann.PROFILES, default="pilot")
    p.add_argument("--seeds", nargs="+", type=int, default=ann.SEEDS)
    a = p.parse_args()
    torch.set_num_threads(1)
    dest = a.root/ann.VERSION/a.profile/"report"
    evaluate(a.root, a.profile, tuple(dict.fromkeys(a.seeds)), dest)
    from .ann_head_plots import report
    report(dest)


if __name__ == "__main__":
    main()
