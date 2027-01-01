"""Round 30. Pair the low-asinh loss grid with matched wider and deeper Tanh models."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import torch

from . import ann_geometry as geo, ann_shape as shape, single_device as single

VERSION = "capacity01"
ARMS = {"base": "D", "wide": "D_wide", "deep": "D_deep"}
CASES = {"P0": (1., 0.), "P1": (1., 1.),
         "F1": (.99, 0.), "F2": (.95, 0.), "F3": (.90, 0.),
         "F4": (.99, 1.), "F5": (.95, 1.), "F6": (.90, 1.)}
CONTROLS = ("P1", "F5")


def directory(root, profile):
    return Path(root)/VERSION/profile


def jobs_for(seeds, cases=None, networks=None):
    """All F1–F6 on the base. Widen and deepen P1 and F5 unless a grid is requested."""
    standard = cases is None and networks is None
    cases = tuple(CASES) if cases is None else cases
    networks = tuple(ARMS) if networks is None else networks
    for items, allowed in ((seeds, None), (cases, CASES), (networks, ARMS)):
        if not items or len(set(items)) != len(items) or (allowed and not set(items) <= set(allowed)):
            raise ValueError("Use distinct seeds, cases and network names")
    return [(name, case, seed) for seed, name, case in product(seeds, networks, cases)
            if not standard or name == "base" or case in CONTROLS]


def metadata(profile, name, case, seed):
    alpha, delta = CASES[case]
    arm = ARMS[name]
    width, depth = single._ARCHITECTURES[arm][:2]
    meta = shape.metadata(profile, "tanh", "P1" if delta else "P0", seed)
    meta.update(arm=arm, case=case, network=name, experiment=VERSION, alpha=alpha,
                delta=delta, width=width, depth=depth)
    return meta


def checkpoint(root, profile, name, case, seed):
    if name == "base" and case in ("P0", "P1"):
        return shape.checkpoint(root, profile, "tanh", case, seed)
    return directory(root, profile)/f"{name}-{case}-s{seed}.pt"


def check(root, profile, name, case, seed):
    if name == "base" and case in ("P0", "P1"):
        return shape.check(root, profile, "tanh", case, seed)
    meta = metadata(profile, name, case, seed)
    return geo._check_checkpoint(checkpoint(root, profile, name, case, seed), meta)


def fit(root, profile, name, case, seed, device="cpu"):
    torch.set_num_threads(1)
    if name == "base" and case in ("P0", "P1"):
        return shape.fit(root, profile, "tanh", case, seed, device)
    path = checkpoint(root, profile, name, case, seed)
    if path.is_file():
        check(root, profile, name, case, seed)
        return path
    return shape._fit_case(root, path, metadata(profile, name, case, seed), device)


def train_all(root, profile, jobs, workers, device):
    torch.set_num_threads(1)
    shape.prepare(root, profile, workers)
    directory(root, profile).mkdir(exist_ok=True, parents=True)
    if workers == 1:
        for job in jobs:
            fit(root, profile, *job, device)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            tasks = [pool.submit(fit, root, profile, *job, device) for job in jobs]
            for task in tasks:
                task.result()


def run(root, profile, seeds=geo.SEEDS, cases=None, networks=None, workers=1,
        device="cpu", evaluate_only=False):
    from . import ann_capacity_report as report
    if profile not in ("smoke", "pilot") or workers < 1 or (device != "cpu" and workers != 1):
        raise ValueError("Use pilot or smoke with positive workers, one for CUDA")
    jobs = jobs_for(seeds, cases, networks)
    if not evaluate_only:
        train_all(root, profile, jobs, workers, device)
        report.prepare(root, profile, workers)
    return report.evaluate(root, profile, jobs, workers)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--profile", choices=("pilot", "smoke"), default="pilot")
    p.add_argument("--seeds", type=int, nargs="+", default=geo.SEEDS)
    p.add_argument("--cases", choices=tuple(CASES), nargs="+")
    p.add_argument("--networks", choices=tuple(ARMS), nargs="+",
                   help="Request a Cartesian grid instead of the matched 12-arm study.")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--evaluate-only", action="store_true")
    print(run(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
