"""Round 33. Paired, bounded variations for the frozen-encoder 30 x 5 study."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from . import curve_dense as dense, curve_vae as cv, data, process_dc as dc
from . import small_ann as ann, train

VERSION = "process01"
ARM = "30x5"


def folder(root, group):
    return Path(root)/VERSION/group


def _cards(group, profile, split):
    count = data.SIZES[profile][data.SPLITS.index(split)]
    return np.stack([dc.draw(profile, split, i, group) for i in range(count)])


def _prepare(job):
    path, profile, group = job
    torch.set_num_threads(1)
    dest = path/profile/"labels.npz"
    if dest.exists():
        read(path, profile, group)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    obs, extra, probe = (cv.grid(k) for k in ("obs", "extra", "probe"))
    arrays = {}
    for split in ("train", "val", "test"):
        cards = _cards(group, profile, split)
        arrays[split+"_card"] = cards
        rows = []
        for i, card in enumerate(cards):
            if split == "test":
                pts = np.vstack((obs, probe, dense.biases(profile, split, i)))
            else:
                pts = np.vstack((obs, extra))
            rows.append(dc.labels(card, pts))
        y = np.stack(rows)
        if split == "test":
            arrays["test_obs"], arrays["test_probe"], arrays["test_random"] = np.split(
                y, [len(obs), len(obs)+len(probe)], axis=1)
        else:
            arrays[split+"_obs"], arrays[split+"_extra"] = np.split(y[..., 0], [len(obs)], axis=1)
            arrays[split+"_gds"] = y[..., 2]
        print(group, split, len(cards), flush=True)
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(dest)


def read(path, profile, group):
    with np.load(path/profile/"labels.npz") as f:
        raw = dict(f)
    for split in ("train", "val", "test"):
        cards = _cards(group, profile, split)
        if not np.array_equal(raw[split+"_card"], cards):
            raise ValueError("Process group or sampling mismatch")
        n = len(cards)
        if split == "test":
            shapes = {"obs": (162, 3), "probe": (268, 3),
                      "random": (len(dense.biases(profile, split, 0)), 3)}
        else:
            shapes = {"obs": (162,), "extra": (486,), "gds": (648,)}
        for key, shape in shapes.items():
            a = raw[split+"_"+key]
            if a.shape != (n, *shape) or not np.isfinite(a).all():
                raise ValueError(f"Invalid {split} {key} labels")
            if key in ("obs", "extra") and ((a[..., 0] if a.ndim == 3 else a) <= 0).any():
                raise ValueError("Log-current observations must be positive")
    return raw


def _encoder(path, profile, group, seed, raw, device):
    """Same encoder stage as curve_vae.fit without fitting its two old ANN heads."""
    dest = cv.folder(path, profile)/f"s{seed}"/"model.pt"
    if dest.exists():
        ck = torch.load(dest, map_location="cpu", weights_only=True)
        if (ck["process"], ck["group"], ck["seed"], ck["profile"]) != (VERSION, group, seed, profile):
            raise ValueError("Mismatched process encoder")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    x, v = (torch.from_numpy(raw[s+"_obs"]).to(device).log10() for s in ("train", "val"))
    center, scale = x.mean(0), x.std(0, unbiased=False).clamp_min(1.e-12)
    x, v = (x-center)/scale, (v-center)/scale
    net = cv.VAE().double().to(device)
    eps = torch.randn(16, len(v), 3, dtype=v.dtype, device=device)

    def step(check):
        if check:
            return cv.vae_loss(net, v, eps)
        return cv.vae_loss(net, x, torch.randn(len(x), 3, dtype=x.dtype, device=device))

    history = []
    state = cv.optimize(net, step, "vae", history, profile == "smoke")
    with torch.no_grad():
        mu = net.encode(x)[0]
        lo, span = cv.z_range(mu)
    train.save(dest, dict(version=cv.VERSION, process=VERSION, profile=profile, group=group,
                          seed=seed, vae=state, history=history, center=center.cpu(), scale=scale.cpu(),
                          lo=lo.cpu(), span=span.cpu(), prior_mu=mu.mean(0).cpu(), prior_sd=mu.std(0).cpu()))


def _fit(job):
    path, profile, group, seed, device = job
    torch.set_num_threads(1)
    raw = read(path, profile, group)
    fit_data = {k: v for k, v in raw.items() if k.startswith(("train_", "val_"))}
    _encoder(path, profile, group, seed, fit_data, device)
    slopes = {s: fit_data[s+"_gds"] for s in ("train", "val")}
    print(group, "30x5", seed, flush=True)
    ann.fit(path, profile, "device", ARM, seed, (fit_data, slopes), device)


def run(root, profile, seeds, groups, workers, device="cpu"):
    torch.set_num_threads(1)
    if device not in ("cpu", "cuda") or (device == "cuda" and workers != 1):
        raise ValueError("Use CPU workers or a single CUDA process")
    if (workers < 1 or len(set(seeds)) != len(seeds) or len(set(groups)) != len(groups)
            or not groups or not seeds or not set(groups) <= dc.GROUPS.keys()):
        raise ValueError("Invalid process study configuration")
    prep = [(folder(root, g), profile, g) for g in groups]
    jobs = [(*job, s, device) for s in seeds for job in prep]
    if workers == 1:
        for job in prep:
            _prepare(job)
        for job in jobs:
            _fit(job)
    else:
        with ProcessPoolExecutor(workers) as pool:
            list(pool.map(_prepare, prep))
            list(pool.map(_fit, jobs))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--profile", choices=("smoke", "full"), default="full")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--seeds", type=int, nargs="+", default=cv.SEEDS)
    p.add_argument("--groups", choices=dc.GROUPS, nargs="+", default=tuple(dc.GROUPS))
    run(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
