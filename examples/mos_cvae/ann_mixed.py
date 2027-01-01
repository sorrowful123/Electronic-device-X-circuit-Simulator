"""Round 28. Replace a quarter of the bias cube by fixed-bias sweeps at VSB=0."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import torch

from . import ann_geometry as geo

VERSION = "mixed01"
# Test the three original cuts at VD=.7, 1.8 and VG=2.5 strictly between training points.
DRAINS = (.05, .35, .65, .75, 1.2, 1.55, 1.75, 1.85, 2.05, 2.4, 2.9, 3.3)
GATES = (1., 1.6, 2.35, 3.1)
FRESH = ((11.25, .675), (13.75, .925), (16.25, .575), (18.75, .825))


def training_points(profile):
    original = geo.points(profile)["train"]
    n = len(original)
    k = n//(4*(len(DRAINS)+len(GATES)))
    x = 3.3*(np.arange(k)+.5)/k
    t = geo.data.T0
    sweeps = [(g, d, 0., t) for d, g in product(DRAINS, x)]
    sweeps += [(g, d, 0., t) for g, d in product(GATES, x)]
    # Keep the first 48 training rows unchanged for the original RMS scales.
    return np.vstack((original[:3*n//4], sweeps))


def directory(root, profile):
    return Path(root)/VERSION/profile


def prepare_training(root, profile, workers):
    points = geo.points(profile)
    for split in ("train", "val"):
        geo._prepare_dataset(geo.directory(root, profile)/(split+".npz"),
                             geo.TRAIN, points[split], workers)
    geo._prepare_dataset(directory(root, profile)/"train.npz",
                         geo.TRAIN, training_points(profile), workers)


def read(root, profile, split, device="cpu"):
    if split == "train":
        return geo._read_dataset(directory(root, profile)/"train.npz",
                                 geo.TRAIN, training_points(profile), device)
    return geo.read(root, profile, split, device)


def checkpoint(root, profile, weight, seed):
    return directory(root, profile)/geo.checkpoint(root, profile, weight, seed).name


def metadata(profile, weight, seed):
    meta = geo.metadata(profile, weight, seed)
    meta.update(experiment=VERSION, drains=DRAINS, gates=GATES)
    return meta


def check(root, profile, weight, seed):
    return geo._check_checkpoint(checkpoint(root, profile, weight, seed),
                                 metadata(profile, weight, seed))


def fit(root, profile, weight, seed, device="cpu"):
    torch.set_num_threads(1)
    path = checkpoint(root, profile, weight, seed)
    if path.is_file():
        check(root, profile, weight, seed)
        return path
    tr, val = (read(root, profile, name, device) for name in ("train", "val"))
    return geo._fit_dataset(path, metadata(profile, weight, seed), tr, val)


def train_paired(root, profile, seeds, workers, device):
    torch.set_num_threads(1)
    prepare_training(root, profile, workers)
    jobs = [(root, profile, w, s, device) for s, w in product(seeds, geo.WEIGHTS)]
    if workers == 1:
        for args in jobs:
            geo.fit(*args)
            fit(*args)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(fn, *args) for args in jobs for fn in (geo.fit, fit)]
            for task in futures:
                task.result()


def probes(profile):
    """New random cube, VSB=0 plane and high-gate neighbourhood for four new sizes."""
    n = len(geo.points(profile)["test"])

    def draw(seed, count, low, high):
        v = np.random.default_rng(seed).uniform(low, high, (count, 3))
        return np.column_stack((v, np.full(count, geo.data.T0)))

    return dict(volume=draw(2801, n, 0., 3.3),
                plane=draw(2802, n//2, 0., [3.3, 3.3, 0.]),
                near=draw(2803, n//4, [2.6, 1.6, 0.], [3.3, 2., .1]),
                scan=geo.points(profile)["scan"])


def prepare_tests(root, profile, workers):
    for split, pts in geo.points(profile).items():
        if split in ("test", "scan"):
            geo._prepare_dataset(geo.directory(root, profile)/(split+".npz"), geo.ALL, pts, workers)
    for split, pts in probes(profile).items():
        geo._prepare_dataset(directory(root, profile)/(split+".npz"), FRESH, pts, workers)


def run(root, profile, seeds=geo.SEEDS, workers=1, device="cpu", evaluate_only=False):
    from . import ann_mixed_report as report
    torch.set_num_threads(1)
    if workers < 1 or (device != "cpu" and workers != 1):
        raise ValueError("Use positive workers, one for CUDA")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Expected distinct training seeds")
    if not evaluate_only:
        train_paired(root, profile, seeds, workers, device)
        prepare_tests(root, profile, workers)
    return report.evaluate(root, profile, seeds, workers)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--profile", choices=("pilot", "smoke"), default="pilot")
    p.add_argument("--seeds", type=int, nargs="+", default=geo.SEEDS)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--evaluate-only", action="store_true")
    print(run(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
