"""Round 31. Widen and deepen the two-layer current ANN, keeping the round-20 loss."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import curve_dense as dense, curve_gds as gd, curve_vae as cv, data, train

VERSION = "small-ann01"
ARMS = {"30x2": (30, 2), "60x2": (60, 2), "30x5": (30, 5), "60x5": (60, 5)}
TASKS = ("size", "device")
TRAIN = tuple(product((10., 15., 20.), (.55, .75, 1.)))
GRID = tuple(product((10., 12.5, 15., 17.5, 20.), (.55, .625, .75, .875, 1.)))
NEW = ((11.4, .58), (14.2, .69), (16.6, .81), (18.4, .94))
SIZES = TRAIN + tuple(x for x in GRID if x not in TRAIN) + NEW


def directory(root, profile):
    return Path(root)/VERSION/profile


def conditions(sizes):
    return (np.asarray(sizes)-[10., .55])/[10., .45]


def grids(profile):
    n = 1024 if profile == "full" else 16
    return dict(train=np.vstack((cv.grid("obs"), cv.grid("extra"))),
                val=np.random.default_rng(3101).uniform(0., 3.3, (n//4, 2)),
                probe=cv.grid("probe"),
                random=np.random.default_rng(3102).uniform(0., 3.3, (n, 2)))


def _label(mos, pts):
    points = np.column_stack((pts, np.zeros(len(pts)), np.full(len(pts), data.T0)))
    raw = data.labels(mos, points)
    return np.column_stack((raw["y"][:, 1], raw["j"][:, 1, :2]))


def _samples(path, jobs, teacher, workers):
    if not path.is_file():
        path.parent.mkdir(exist_ok=True, parents=True)
        if workers > 1:
            with ProcessPoolExecutor(workers) as pool:
                values = np.stack(list(pool.map(teacher, jobs)))
        else:
            values = np.stack(list(map(teacher, jobs)))
        tmp = path.with_suffix(".partial.npz")
        np.savez_compressed(tmp, values=values)
        tmp.replace(path)
    with np.load(path) as f:
        samples = f["values"]
    if not np.isfinite(samples).all():
        raise ValueError(f"Nonfinite labels in {path}")
    return samples


def size_data(root, profile, workers):
    result = {}
    for split, pts in grids(profile).items():
        sizes = TRAIN if split in ("train", "val") else SIZES
        result[split] = size_split(root, profile, split, sizes, pts, workers)
    return result


def size_split(root, profile, split, sizes, pts, workers):
    path = directory(root, profile)/(split+".npz")
    values = _samples(path, [(s, pts) for s in sizes], _size_row, workers)
    if (values.shape != (len(sizes), len(pts), 7)
            or not np.all(values[..., :2] == np.asarray(sizes)[:, None])
            or not np.all(values[..., 2:4] == pts)):
        raise ValueError(f"Invalid geometry split {split}")
    return values[..., 4:].copy()


def _size_row(job):
    size, pts = job
    mos = data.MOS("n", width=size[0]*1e-6, length=size[1]*1e-6, extrinsic=None)
    return np.column_stack((np.tile(size, (len(pts), 1)), pts, _label(mos, pts)))


def _extra_row(job):
    mos = cv.device(*job)
    pts = cv.grid("extra")
    return np.column_stack((np.tile((mos.reference, mos.mu0), (len(pts), 1)), pts, _label(mos, pts)))


def device_extra(root, profile, cards, workers):
    """Six training drain lines on new devices, excluded from their encoder inputs."""
    jobs = [(profile, "test", i) for i in range(len(cards))]
    a = _samples(directory(root, profile)/"extra6.npz", jobs, _extra_row, workers)
    pts = cv.grid("extra")
    if (a.shape != (len(cards), len(pts), 7) or not np.all(a[..., 2:4] == pts)
            or not np.allclose(a[..., :2], cards[:, None], rtol=1.e-12, atol=0.)):
        raise ValueError("Invalid test device or drain grid")
    return a[..., 4:]


def device_test(root, profile, workers):
    jobs = [(profile, "test", i) for i in range(data.SIZES[profile][2])]
    samples = _samples(directory(root, profile)/"device.npz", jobs, dense.teacher, workers)
    pts = np.stack([dense.biases(*job) for job in jobs])
    if samples.shape != (*pts.shape[:2], 5) or not np.array_equal(samples[..., :2], pts):
        raise ValueError("Invalid held-out bias samples")
    return samples


class Current(cv.Current):
    """Original 7 inputs for device codes. Pure geometry uses only VGS, VDS, W, L."""
    def __init__(self, task, arm):
        nn.Module.__init__(self)
        self.task = task
        width, depth = ARMS[arm]
        n = {"device": 7, "size": 4}[task]
        layers = []
        for _ in range(depth):
            layers.extend((nn.Linear(n, width), nn.Tanh()))
            n = width
        self.ann = nn.Sequential(*layers, nn.Linear(n, 1))

    def log_g(self, v, z):
        if self.task == "device":
            return super().log_g(v, z)
        return self.ann(torch.cat((.1*v, z), -1)).squeeze(-1)


def initial(task, arm, seed, device):
    # Restore exactly the post-initialization RNG position of round 20 for every arm.
    gd.initial(seed+10000, device, shifted=True)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed+10000)
        net = Current(task, arm).double().to(device)
        with torch.no_grad():
            net.ann[-1].bias.sub_(3.)
    return net


def checkpoint(root, profile, task, arm, seed):
    return directory(root, profile)/f"{task}-{arm}-s{seed}.pt"


def restore(root, profile, task, arm, seed):
    ck = torch.load(checkpoint(root, profile, task, arm, seed), map_location="cpu", weights_only=True)
    if (ck["version"], ck["profile"], ck["task"], ck["arm"], ck["seed"]) != (
            VERSION, profile, task, arm, seed):
        raise ValueError("Mismatched small ANN checkpoint")
    net = Current(task, arm).double()
    net.load_state_dict(ck["state"])
    return net.eval(), ck


def batches(root, profile, task, seed, samples, device):
    pts = grids(profile)
    if task == "device":
        raw, slopes = samples
        _, codes = gd.frozen_codes(root, profile, seed, raw, device)
    rows = []
    for i, split in enumerate(("train", "val")):
        if task == "device":
            current = np.hstack((raw[split+"_obs"], raw[split+"_extra"]))
            slope, v, c = slopes[split], pts["train"], codes[i]
        else:
            current, slope = samples[split][..., 0], samples[split][..., 2]
            v, c = pts[split], torch.from_numpy(conditions(TRAIN)).to(device)
        v = torch.from_numpy(v).to(device)
        target = (torch.from_numpy(current).to(device)/v[:, 1]).log10()
        rows.append((v, c, target, torch.from_numpy(slope).to(device)))
    return rows


def validation(net, batch, scale):
    v, c, y, g = batch
    return gd.objective(net, v.expand(len(c), -1, -1),
                        c[:, None].expand(-1, len(v), -1), y, g, scale, False)


def fit(root, profile, task, arm, seed, samples, device="cpu"):
    torch.set_num_threads(1)
    path = checkpoint(root, profile, task, arm, seed)
    if path.exists():
        restore(root, profile, task, arm, seed)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    (v, c, y, g), val = batches(root, profile, task, seed, samples, device)
    scale = g.square().mean().sqrt().clamp_min(1.e-12)
    net = initial(task, arm, seed, device)

    def step(check):
        if check:
            return validation(net, val, scale)
        i = torch.randint(len(c), (256,), device=device)
        j = torch.randint(len(v), (256,), device=device)
        return gd.objective(net, v[j], c[i], y[i, j], g[i, j], scale, True)

    history = []
    print("Fit", path.stem, flush=True)
    state = cv.optimize(net, step, "eight", history, profile == "smoke")
    train.save(path, dict(version=VERSION, profile=profile, task=task, arm=arm, seed=seed,
                          state=state, history=history, scale_S=scale.item()))
    print("Done", path.stem, min(r["val"] for r in history), flush=True)
    return path


def prepare(root, profile, tasks, seeds, workers, device, evaluate_only):
    datasets = {}
    if "device" in tasks:
        raw = cv.generate(root, profile, workers)
        for seed in seeds:
            if not (cv.folder(root, profile)/f"s{seed}"/"model.pt").exists():
                if evaluate_only:
                    raise FileNotFoundError(f"Missing encoder for seed {seed}")
                cv.fit(root, profile, seed, raw, device)
        datasets["device"] = (raw, gd.labels(root, profile, raw, workers))
        device_test(root, profile, workers)
    if "size" in tasks:
        datasets["size"] = size_data(root, profile, workers)
    return datasets


def run(root, profile="full", seeds=cv.SEEDS, workers=1, device="cpu",
        tasks=TASKS, evaluate_only=False):
    if (profile not in ("full", "smoke") or workers < 1 or (device != "cpu" and workers != 1)
            or not seeds or len(set(seeds)) != len(seeds) or not tasks
            or len(set(tasks)) != len(tasks) or not set(tasks) <= set(TASKS)):
        raise ValueError("Invalid profile, workers, tasks or seeds")
    torch.set_num_threads(1)
    datasets = prepare(root, profile, tasks, seeds, workers, device, evaluate_only)
    jobs = [(root, profile, t, a, s, datasets[t], device)
            for s, t, a in product(seeds, tasks, ARMS)]
    if not evaluate_only:
        if workers > 1:
            with ProcessPoolExecutor(workers) as pool:
                futures = [pool.submit(fit, *args) for args in jobs]
                for task in futures:
                    task.result()
        else:
            for args in jobs:
                fit(*args)
    from .small_ann_report import evaluate
    return evaluate(root, profile, tasks, seeds, datasets)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--profile", choices=("full", "smoke"), default="full")
    p.add_argument("--seeds", type=int, nargs="+", default=cv.SEEDS)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    p.add_argument("--evaluate-only", action="store_true")
    print(run(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
