"""Round 27. A deterministic intrinsic NMOS ANN with independent W and L inputs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import math
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from . import ann_coverage as coverage, data, single_device as single, train

VERSION = "geometry01"
WIDTHS = (10., 15., 20.)
LENGTHS = (.55, .75, 1.)
TRAIN = tuple(product(WIDTHS, LENGTHS))
ALL = tuple(product((10., 12.5, 15., 17.5, 20.), (.55, .625, .75, .875, 1.)))
WEIGHTS = (1, 25)
SEEDS = coverage.SEEDS
PER_SIZE = 16


def group(width, length):
    if width in WIDTHS:
        return "seen" if length in LENGTHS else "new_l"
    return "new_w" if length in LENGTHS else "new_both"


def conditions(sizes):
    """Accept (W, L) in micrometres and keep the original decoder convention."""
    wl = np.asarray(sizes, dtype=float)
    if wl.ndim != 2 or wl.shape[1] != 2 or not np.isfinite(wl).all() or np.any(wl <= 0):
        raise ValueError("Expected positive finite W and L in micrometres")
    return np.log(wl / [10., 1.])


def points(profile):
    old = coverage.points(profile)
    x = np.linspace(0., 3.3, 67)
    scan = [(g, d, 0., data.T0) for d in (.7, 1.8) for g in x]
    scan.extend((2.5, d, 0., data.T0) for d in x)
    return dict(train=old["random"], val=old["val"], test=old["test"], scan=np.array(scan))


def directory(root, profile):
    return Path(root)/VERSION/profile


def _labels(job):
    w, length, pts = job
    with threadpool_limits(limits=1, user_api="blas"):
        return data.labels(data.MOS("n", width=w*1.e-6, length=length*1.e-6, extrinsic=None), pts)


def _sizes(split):
    return TRAIN if split in ("train", "val") else ALL


def read(root, profile, split, device="cpu"):
    path = directory(root, profile)/(split+".npz")
    return _read_dataset(path, _sizes(split), points(profile)[split], device)


def _read_dataset(path, sizes, pts, device="cpu"):
    n, k = len(sizes), len(pts)
    with np.load(path, allow_pickle=False) as f:
        raw = dict(f)
    shapes = dict(c=(n, 2), v=(n, k, 4), temp=(n, k, 1), y=(n, k, 8), j=(n, k, 8, 4))
    if (any(raw[t].shape != shape or not np.isfinite(raw[t]).all() for t, shape in shapes.items())
            or not np.allclose(raw["c"], conditions(sizes), atol=1.e-14, rtol=0.)
            or not np.all(raw["v"] == np.column_stack((pts[:, :3]*[1, 1, -1], np.zeros(k))))
            or not np.all(raw["temp"] == pts[:, 3:])):
        raise ValueError(f"Incompatible geometry data in {path}")
    return {key: torch.from_numpy(raw[key]).to(device) for key in shapes}


def prepare(root, profile, workers=1):
    folder = directory(root, profile)
    folder.mkdir(exist_ok=True, parents=True)
    for split, pts in points(profile).items():
        _prepare_dataset(folder/(split+".npz"), _sizes(split), pts, workers)


def _prepare_dataset(path, sizes, pts, workers):
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        print("Label", path.stem, len(sizes), "x", len(pts), flush=True)
        jobs = [(w, l, pts) for w, l in sizes]
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                labels = list(pool.map(_labels, jobs))
        else:
            labels = list(map(_labels, jobs))
        raw = {k: np.stack([item[k] for item in labels]) for k in labels[0]}
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, c=conditions(sizes), **raw)
        tmp.replace(path)
    _read_dataset(path, sizes, pts)


def order(profile, seed):
    steps = coverage.PROFILES[profile][-2]
    n = len(points(profile)["train"])
    rng = np.random.default_rng(74100+seed)
    passes = math.ceil(steps*PER_SIZE/n)
    draws = np.array([[rng.permutation(n) for _ in TRAIN] for _ in range(passes)])
    return draws.reshape(passes, len(TRAIN), -1, PER_SIZE).transpose(0, 2, 1, 3).reshape(
        -1, len(TRAIN), PER_SIZE)[:steps]


def scales(tr):
    # Keep the exact reference denominators of round 22. No other geometry or holdout.
    b = {k: tr[k][:1, :48] for k in ("y", "j")}
    b["anchor"] = b["y"][:, 0, 1]  # unused by the deterministic M task
    return {k: x for k, x in single.scales(b).items() if k in ("i", "g", "q", "cap")}


def objective(net, b, sc, weight, training=False):
    if weight not in WEIGHTS:
        raise ValueError("Unknown drain weight")
    # Scale only the drain column before the four-terminal MSE. Its denominator
    # also enters the squared Mono penalty, so cancel that change exactly.
    if weight == 1:
        return sum(single.loss(net, b, sc, training=training).values())
    g = sc["g"].clone()
    g[1] /= math.sqrt(weight)
    parts = single.loss(net, b, dict(sc, g=g), training=training)
    parts["mono"] = parts["mono"]/weight
    return sum(parts.values())


def trace(net):
    """No labels. Monitor the original geometry without choosing weights on this sweep."""
    p = next(net.parameters())
    x = torch.linspace(0., 3.3, 67, device=p.device, dtype=p.dtype)
    v = torch.stack((x, x.new_full(x.shape, 1.8), x*0, x*0), dim=-1)[None]
    c = p.new_tensor(conditions(TRAIN[:1]))
    _, j = net.decoder.stamp(p.new_zeros(1, 4), c, v, p.new_full((1, len(x), 1), data.T0))
    return j[0, :, 1, 1].cpu()


def checkpoint(root, profile, weight, seed):
    return directory(root, profile)/f"w{weight}-s{seed}.pt"


def metadata(profile, weight, seed):
    return dict(version=single.VERSION, experiment=VERSION, profile=profile, seed=seed,
                arm="D", task="M", gds_weight=weight, sizes=TRAIN, batch_per_size=PER_SIZE)


def check(root, profile, weight, seed):
    path = checkpoint(root, profile, weight, seed)
    return _check_checkpoint(path, metadata(profile, weight, seed))


def _check_checkpoint(path, meta):
    profile = meta["profile"]
    ck = torch.load(path, map_location="cpu", weights_only=True)
    steps, period = coverage.PROFILES[profile][-2:]
    if (any(ck.get(k) != value for k, value in meta.items())
            or [h["step"] for h in ck["history"]] != list(range(period, steps+1, period))
            or ck["trace"].shape != (steps//period, 67)):
        raise ValueError(f"Mismatched geometry checkpoint {path}")
    return ck


def fit(root, profile, weight, seed, device="cpu"):
    torch.set_num_threads(1)
    path = checkpoint(root, profile, weight, seed)
    if path.is_file():
        check(root, profile, weight, seed)
        return path
    tr, val = (read(root, profile, name, device) for name in ("train", "val"))
    return _fit_dataset(path, metadata(profile, weight, seed), tr, val)


def _fit_dataset(path, meta, tr, val, *, indices=None, extra_scales=None, train_step=None):
    profile, seed, weight = meta["profile"], meta["seed"], meta["gds_weight"]
    device = tr["v"].device
    sc = scales(tr)
    if extra_scales is not None:
        sc.update(extra_scales)
    steps, period = coverage.PROFILES[profile][-2:]
    net = single.build(meta["arm"], "M", seed).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=.002)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00002)
    rows = torch.arange(len(TRAIN), device=device)[:, None]
    batches = torch.from_numpy(order(profile, seed) if indices is None else indices).to(device)
    history, snapshots = [], []
    best, running = math.inf, 0.
    for step, idx in enumerate(batches, 1):
        b = {k: tr[k][rows, idx] for k in ("v", "temp", "y", "j")}
        b["c"] = tr["c"]
        opt.zero_grad(set_to_none=True)
        loss = (objective(net, b, sc, weight, training=True) if train_step is None
                else train_step(net, b, sc, step-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5., error_if_nonfinite=True)
        opt.step()
        decay.step()
        running += loss.detach()
        if step % period == 0:
            # Same unweighted four-terminal objective on the nine seen sizes.
            parts = {k: float(v) for k, v in single.loss(net, val, sc).items()}
            score = sum(parts.values())
            if not math.isfinite(score):
                raise FloatingPointError(f"Nonfinite validation score at {step}")
            history.append(dict(step=step, train=float(running/period), val=score, **parts))
            snapshots.append(trace(net))
            running = 0.
            if score < best:
                best = score
                state = {k: p.detach().cpu().clone() for k, p in net.state_dict().items()}
            if step % (period*8) == 0 or step == steps:
                run = path.stem if train_step else f"w={weight} seed={seed}"
                print(run, f"step={step} val={score:.6g}", flush=True)
    train.save(path, dict(**meta, state=state, scales=sc, history=history, trace=torch.stack(snapshots)))
    return path


def run(root, profile, seeds=SEEDS, workers=1, device="cpu", evaluate_only=False):
    from . import ann_geometry_report as report
    torch.set_num_threads(1)
    if workers < 1 or (device != "cpu" and workers != 1):
        raise ValueError("Use positive workers, one for CUDA")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Expected distinct training seeds")
    if not evaluate_only:
        prepare(root, profile, workers)
        jobs = [(root, profile, w, s, device) for w, s in product(WEIGHTS, seeds)]
        if workers == 1:
            for job in jobs:
                fit(*job)
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(fit, *job) for job in jobs]
                for future in futures:
                    future.result()
    return report.evaluate(root, profile, seeds)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--profile", choices=("pilot", "smoke"), default="pilot")
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--evaluate-only", action="store_true")
    print(run(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
