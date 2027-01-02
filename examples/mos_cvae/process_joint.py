"""Round 35. Two observed curves -> stochastic encoder -> 30x5 current ANN."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from . import curve_gds as gd, curve_joint as joint, curve_vae as cv
from . import process_dc as dc, process_study as study, small_ann as ann, train

VERSION = "process-joint01"


def model(seed, device="cpu"):
    # Keep the posterior, sampling and fixed affine coordinates of round 26.
    # Its decoder slot is the scalar current ANN, never a 162-output network.
    net = joint.Joint(seed, device)
    net.decoder = ann.initial("device", study.ARM, seed, device)
    return net


def checkpoint(root, profile, group, seed):
    return study.folder(root, group)/VERSION/profile/f"s{seed}.pt"


def restore(root, profile, group, seed):
    ck = torch.load(checkpoint(root, profile, group, seed), map_location="cpu", weights_only=True)
    if (ck["version"], ck["process"], ck["profile"], ck["group"], ck["seed"], ck["arm"],
        ck["beta"], ck["gds_weight"], ck["points"]) != (
            VERSION, study.VERSION, profile, group, seed, study.ARM, joint.BETA, gd.WEIGHT, 648):
        raise ValueError("Mismatched joint process checkpoint")
    net = model(seed)
    net.load_state_dict(ck["state"])
    return net.eval(), ck


def prepare(raw, device="cpu"):
    slopes = {split: raw[split+"_gds"] for split in ("train", "val")}
    # No additional random training biases. Match the original 8 x 81 grid.
    extra = np.empty((len(raw["train_obs"]), 0, 5))
    return joint.prepare(raw, slopes, extra, device)


def fit(root, profile, group, seed, raw, device="cpu"):
    dest = checkpoint(root, profile, group, seed)
    if dest.exists():
        restore(root, profile, group, seed)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    center, std, scale, (x, v, y, g), val = prepare(raw, device)
    smoke = profile == "smoke"
    noise = torch.Generator(device=device).manual_seed(seed+26000)
    net = model(seed, device)
    groups = [dict(params=net.encoder.parameters(), lr=.001),
              dict(params=net.decoder.parameters(), lr=.005)]
    history = []
    step = 0

    def objective(check):
        nonlocal step
        if check:
            return joint.validation(net, val, scale)
        step += 1
        if step == 1 or step % 5000 == 0:
            print(group, seed, step, flush=True)
        i = torch.randint(len(x), (256,), device=device)
        j = torch.randint(v.shape[1], (256,), device=device)
        eps = torch.randn(len(x), 3, generator=noise, dtype=x.dtype, device=device)
        code, kl = net.draw(x, i, eps)
        loss = gd.objective(net.decoder, v[i, j], code, y[i, j], g[i, j], scale, True, joint=True)
        return loss + joint.BETA*min(1., step/(1 if smoke else 4000))*kl

    state = cv.optimize(net, objective, "joint", history, smoke, groups=groups)
    train.save(dest, dict(version=VERSION, process=study.VERSION, profile=profile, group=group,
                          seed=seed, arm=study.ARM, state=state, center=center.cpu(), std=std.cpu(),
                          scale_S=scale.item(), points=v.shape[1], beta=joint.BETA, gds_weight=gd.WEIGHT,
                          history=history))
    print(group, seed, "best validation", min(h["val"] for h in history), flush=True)
    return dest


def _run(job):
    root, profile, group, seed, device = job
    torch.set_num_threads(1)
    raw = study.read(study.folder(root, group), profile, group)
    inputs = {k: v for k, v in raw.items() if k.startswith(("train_", "val_")) and "card" not in k}
    return fit(root, profile, group, seed, inputs, device)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--profile", choices=("full", "smoke"), default="full")
    p.add_argument("--seeds", type=int, nargs="+", default=cv.SEEDS)
    p.add_argument("--groups", choices=dc.GROUPS, nargs="+", default=tuple(dc.GROUPS))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    a = p.parse_args()
    if a.workers < 1 or (a.device == "cuda" and a.workers != 1):
        p.error("Use positive CPU workers or a single CUDA worker")
    groups = tuple(dict.fromkeys(a.groups))
    for group in groups:
        study._prepare((study.folder(a.root, group), a.profile, group))
    jobs = [(a.root, a.profile, g, s, a.device) for s in dict.fromkeys(a.seeds) for g in groups]
    if a.workers == 1:
        for job in jobs:
            _run(job)
    else:
        with ProcessPoolExecutor(a.workers) as pool:
            list(pool.map(_run, jobs))


if __name__ == "__main__":
    main()
