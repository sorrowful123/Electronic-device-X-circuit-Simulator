"""Round 18. Paired Tanh and SiLU hidden layers with the C and E output laws."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from . import ann_head_report as bench, ann_heads as ann
from .train import write_csv

VARIANTS = tuple((arm, act) for arm in "CE" for act in ("tanh", "silu"))
STEPS = (1.e-2, 1.e-3, 1.e-4, 1.e-5)
BANDS = ((0., 1., "below_1"), (1., 50., "1_to_50"), (50., np.inf, "from_50"))


def train(root, profile, seeds, device="cpu", workers=1):
    if workers < 1 or (workers != 1 and device != "cpu"):
        raise ValueError("Use positive workers, one on GPU")
    for split in ("train", "val"):
        ann.samples(root, profile, split)
    jobs = [(root, profile, arm, seed, use_g, device, act)
            for use_g in (True, False) for arm, act in VARIANTS
            for seed in dict.fromkeys(seeds)]
    if workers == 1:
        for job in jobs:
            ann.fit(*job)
    else:
        with ProcessPoolExecutor(workers) as pool:
            list(pool.map(ann._job, jobs))


def continuity(model):
    """Maximum two-sided change at fixed centres. A diagnostic, not a proof."""
    x = bench.AXIS[5::5]
    centres = [[g, d, -.5, 0.] for d in x for g in x]
    centres += [[1.5, d, -.5, 0.] for d in (.35, .8)]
    v = torch.tensor(centres, dtype=torch.float64)
    for h in STEPS:
        gaps = []
        for col in (0, 1):
            dv = torch.zeros(4, dtype=v.dtype)
            dv[col] = h
            _, g = ann.response(model, torch.cat((v+dv, v-dv)))
            plus, minus = g[:, col].chunk(2)
            gaps.append(float((plus-minus).abs().max()))
        if not np.isfinite(gaps).all():
            raise FloatingPointError("Non-finite slope gap")
        yield dict(h_V=h, centres=len(v), gm_gap_S=gaps[0], gds_gap_S=gaps[1])


def evaluate(root, profile, seeds):
    seeds = tuple(dict.fromkeys(seeds))
    dest = root/ann.VERSION/profile/"silu-comparison"
    bench.evaluate(root, profile, seeds, dest, variants=VARIANTS)
    bands, gaps = [], []
    with np.load(dest/"signals.npz") as arrays:
        n = len(bench.AXIS)**2
        plane = slice(n, 2*n)
        ref = arrays["reference"][plane, 2]*1e6
        for mode in ("IG", "I"):
            for arm, act in VARIANTS:
                for seed in seeds:
                    meta = dict(mode=mode, arm=arm, activation=act, seed=seed)
                    path = ann.location(root, profile, arm, seed, mode == "IG", act)
                    model, _ = ann.restore(path)
                    gaps.extend({**meta, **row} for row in continuity(model))
                    pred = arrays[f"{mode}_{arm}_{seed}_{act}"][plane, 2]*1e6
                    for lo, hi, label in BANDS:
                        mask = (abs(ref) >= lo) & (abs(ref) < hi)
                        err = pred[mask]-ref[mask]
                        bands.append(dict(**meta, band_uS=label, count=len(err),
                                          rmse_uS=np.sqrt(np.mean(err**2)),
                                          negative=int((pred[mask] < 1e6*bench.LIMIT).sum()),
                                          below_minus_1uS=int((pred[mask] < -1.).sum())))
    write_csv(dest/"bands.csv", bands)
    write_csv(dest/"continuity.csv", gaps)
    return dest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--profile", choices=ann.PROFILES, default="dense")
    p.add_argument("--seeds", nargs="+", type=int, default=ann.SEEDS)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = p.parse_args()
    torch.set_num_threads(1)
    train(args.root, args.profile, args.seeds, args.device, args.workers)
    dest = evaluate(args.root, args.profile, args.seeds)
    from .ann_silu_plots import report
    report(dest)


if __name__ == "__main__":
    main()
