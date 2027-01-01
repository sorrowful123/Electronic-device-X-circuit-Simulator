"""Round 25. Cross added random bias coverage with a negative-gds penalty."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from . import curve_gds as gd, curve_vae as cv, data
from .train import save

RUN = "curve-dense01"
ARMS = ("base", "mono", "dense", "both")
MONO = 25.


def biases(profile, split, index):
    sizes = {"train": 4096, "test": 512}
    n = sizes[split] if profile == "full" else 16
    rng = np.random.default_rng([2501, data.default_seed(profile), data.SPLITS.index(split), index])
    return rng.uniform(0., 3.3, (n, 2))


def teacher(job):
    pts = biases(*job)
    bias = np.column_stack((pts, np.zeros(len(pts)), np.full(len(pts), data.T0)))
    raw = data.labels(cv.device(*job), bias)
    return np.column_stack((pts, raw["y"][:, 1], raw["j"][:, 1, :2]))


def samples(root, profile, workers=1):
    dest = Path(root)/RUN/profile
    dest.mkdir(parents=True, exist_ok=True)
    path = dest/"random.npz"
    if not path.exists():
        records = {}
        with ProcessPoolExecutor(workers) as pool:
            for split in ("train", "test"):
                count = data.SIZES[profile][data.SPLITS.index(split)]
                jobs = [(profile, split, i) for i in range(count)]
                rows = []
                for i, row in enumerate(pool.map(teacher, jobs), 1):
                    rows.append(row)
                    if i % 16 == 0:
                        print(split, i, "/", count, flush=True)
                records[split] = np.stack(rows)
        tmp = path.with_suffix(".partial.npz")
        np.savez_compressed(tmp, **records)
        tmp.replace(path)
    with np.load(path) as saved:
        result = dict(saved)
    for split in ("train", "test"):
        rows = result[split]
        count = data.SIZES[profile][data.SPLITS.index(split)]
        pts = np.stack([biases(profile, split, i) for i in range(count)])
        if (rows.shape != (*pts.shape[:2], 5) or not np.array_equal(rows[..., :2], pts)
                or not np.isfinite(rows).all() or (rows[..., 1:3] <= 0).any()):
            raise ValueError(f"Invalid {split} bias samples or teacher values")
    return result


def checkpoint(root, profile, seed, arm):
    return Path(root)/RUN/profile/f"s{seed}"/(arm+".pt")


def load(root, profile, seed, arm):
    ck = torch.load(checkpoint(root, profile, seed, arm), weights_only=True, map_location="cpu")
    if (ck["version"], ck["profile"], ck["seed"], ck["arm"]) != (RUN, profile, seed, arm):
        raise ValueError("Mismatched dense experiment checkpoint")
    return ck


def train(root, profile, seed, raw, slopes, extra, device="cpu"):
    if not (cv.folder(root, profile)/f"s{seed}"/"model.pt").exists():
        cv.fit(root, profile, seed, raw, device)
    _, codes = gd.frozen_codes(root, profile, seed, raw, device)
    grid = torch.from_numpy(np.vstack([cv.grid("obs"), cv.grid("extra")])).to(device)

    def lines(split):
        current = np.hstack((raw[split+"_obs"], raw[split+"_extra"]))
        v = grid.expand(len(current), -1, -1)
        return v, torch.from_numpy(current).to(device), torch.from_numpy(slopes[split]).to(device)

    v_val, i_val, g_val = lines("val")
    y_val = (i_val/v_val[..., 1]).log10()
    z_val = codes[1][:, None].expand(-1, len(grid), -1)
    v0, i0, g0 = lines("train")
    scale = g0.square().mean().sqrt().clamp_min(1.e-12)
    random = torch.from_numpy(extra).to(device)
    for arm in ARMS:
        path = checkpoint(root, profile, seed, arm)
        if path.exists():
            load(root, profile, seed, arm)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        mono = MONO if arm in ("mono", "both") else 0.
        v, current, gds = v0, i0, g0
        if arm in ("dense", "both"):
            v = torch.cat((v, random[..., :2]), 1)
            current = torch.cat((current, random[..., 2]), 1)
            gds = torch.cat((gds, random[..., 4]), 1)
        y = (current/v[..., 1]).log10()
        ann = gd.initial(seed+10000, device, shifted=True)

        def step(check):
            if check:
                # All four candidates are selected by the original validation criterion.
                return gd.objective(ann, v_val, z_val, y_val, g_val, scale, False)
            i = torch.randint(len(v), (256,), device=device)
            j = torch.randint(v.shape[1], (256,), device=device)
            return gd.objective(ann, v[i, j], codes[0][i], y[i, j], gds[i, j],
                                scale, True, mono=mono)

        history = []
        state = cv.optimize(ann, step, "eight", history, profile == "smoke")
        save(path, dict(version=RUN, profile=profile, seed=seed, arm=arm, state=state,
                        history=history, mono=mono, scale_S=scale.item(), points=v.shape[1],
                        initial_bias_shift=-3., gds_weight=gd.WEIGHT))
        print(seed, arm, min(h["val"] for h in history), flush=True)


def run(root, profile, seeds, workers=1, device="cpu", evaluate_only=False):
    torch.set_num_threads(1)
    raw = cv.generate(root, profile, workers)
    random = samples(root, profile, workers)
    if not evaluate_only:
        slopes = gd.labels(root, profile, raw, workers)
        for seed in seeds:
            train(root, profile, seed, raw, slopes, random["train"], device)
    from .curve_dense_report import report
    return report(root, profile, seeds, raw, random["test"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--profile", choices=("full", "smoke"), default="full")
    p.add_argument("--seeds", nargs="+", type=int, default=cv.SEEDS)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--evaluate-only", action="store_true")
    args = p.parse_args()
    run(args.root, args.profile, tuple(dict.fromkeys(args.seeds)), args.workers,
        args.device, args.evaluate_only)


if __name__ == "__main__":
    main()
