"""Round 20. Supervise dID/dVD in the frozen-encoder, two-stage experiment."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from . import curve_vae as cv, data, model
from .train import save, write_csv

WEIGHT = 25.
RUN = "gds25"
SHIFT = "gds25-mS"
CONTROL = "gds0-mS"


def teacher_row(job):
    profile, split, index = job
    points = np.vstack((cv.grid("obs"), cv.grid("extra")))
    bias = np.column_stack((points, np.zeros(len(points)), np.full(len(points), data.T0)))
    raw = data.labels(cv.device(profile, split, index), bias)
    return raw["y"][:, 1], raw["j"][:, 1, 1]


def labels(root, profile, raw, workers=1):
    """Cache training/validation derivatives only. Check identities against the DC labels."""
    dest = cv.folder(Path(root)/RUN, profile)
    dest.mkdir(parents=True, exist_ok=True)
    path = dest/"slopes.npz"
    splits = ("train", "val")
    if not path.exists():
        records = {}
        with threadpool_limits(limits=1, user_api="blas"):
            pool = ProcessPoolExecutor(workers) if workers > 1 else None
            try:
                for split in splits:
                    n = len(raw[split+"_obs"])
                    jobs = [(profile, split, i) for i in range(n)]
                    i, g = zip(*(pool.map if pool else map)(teacher_row, jobs))
                    records[split+"_i"] = np.stack(i)
                    records[split] = np.stack(g)
                    print("V1.1 gds", split, n, flush=True)
            finally:
                if pool:
                    pool.shutdown()
        tmp = path.with_suffix(".partial.npz")
        np.savez_compressed(tmp, **records)
        tmp.replace(path)
    with np.load(path) as saved:
        result = {}
        for split in splits:
            current = np.hstack((raw[split+"_obs"], raw[split+"_extra"]))
            np.testing.assert_allclose(saved[split+"_i"], current, rtol=1.e-10, atol=1.e-26)
            g = saved[split]
            if current.shape != g.shape or not np.isfinite(g).all():
                raise ValueError("Invalid slope grid")
            result[split] = g
    return result


def objective(net, v, z, target, slope, scale, training, *, mono=0., joint=False):
    # The outer validation loop uses no_grad, but its voltage derivative is still needed.
    with torch.enable_grad():
        v = v.detach().requires_grad_(True)
        # z is independent of the query voltage. Joint training needs dgds/dz.
        y = net.log_g(v, z if joint else z.detach())
        current = v[..., 1]*10.**y
        grad, = torch.autograd.grad(current.sum(), v, create_graph=training)
    base = cv.ann_loss(y if training else y.detach(), target)
    loss = base + WEIGHT*((grad[..., 1]-slope)/scale).square().mean()
    if mono:
        loss = loss + mono*model.monotonicity(grad[..., 1], scale)
    return loss


def initial(seed, device, shifted):
    torch.manual_seed(seed)
    ann = cv.Current().double().to(device)
    if shifted:
        # y is log10 of a conductance in S. Only change its initial bias.
        with torch.no_grad():
            ann.ann[-1].bias.sub_(3.)
    return ann


def frozen_codes(root, profile, seed, raw, device):
    baseline = cv.folder(root, profile)/f"s{seed}"/"model.pt"
    ck = torch.load(baseline, weights_only=True, map_location="cpu")
    if ((ck["profile"], ck["version"], ck["seed"]) != (profile, cv.VERSION, seed)
            or "gds_weight" in ck):
        raise ValueError("Expected the matching current-only baseline")
    splits = ("train", "val")
    net = cv.VAE().double().to(device)
    net.load_state_dict(ck["vae"])
    with torch.no_grad():
        codes = []
        for split in splits:
            x = torch.from_numpy(raw[split+"_obs"]).to(device).log10()
            mu = net.encode((x-ck["center"].to(device))/ck["scale"].to(device))[0]
            codes.append((mu-ck["lo"].to(device))/ck["span"].to(device))
    return ck, codes


def fit(root, profile, seed, raw, slopes, device="cpu", *, shifted=False):
    ck, codes = frozen_codes(root, profile, seed, raw, device)
    variant = (SHIFT if shifted else RUN) if slopes is not None else (CONTROL if shifted else "gds0")
    dest = cv.folder(Path(root)/variant, profile)/f"s{seed}"
    dest.mkdir(parents=True, exist_ok=True)
    splits = ("train", "val")
    history, models, scales = [], {}, {}
    for arm in cv.ARMS:
        ann = initial(seed+10000, device, shifted)
        kinds = ("obs",) if arm == "two" else ("obs", "extra")
        points = torch.from_numpy(np.vstack([cv.grid(k) for k in kinds])).to(device)
        targets, gds = [], []
        for split in splits:
            currents = np.hstack([raw[f"{split}_{k}"] for k in kinds])
            targets.append((torch.from_numpy(currents).to(device)/points[:, 1]).log10())
            if slopes is not None:
                gds.append(torch.from_numpy(slopes[split][:, :len(points)]).to(device))
        if slopes is not None:
            scale = gds[0].square().mean().sqrt().clamp_min(1.e-12)
            scales[arm] = scale.item()

        def step(check):
            if check:
                v = points.expand(len(codes[1]), -1, 2)
                z = codes[1][:, None].expand(-1, len(points), 3)
                if slopes is None:
                    return cv.ann_loss(ann.log_g(v, z), targets[1])
                return objective(ann, v, z, targets[1], gds[1], scale, False)
            i = torch.randint(len(codes[0]), (256,), device=device)
            j = torch.randint(len(points), (256,), device=device)
            if slopes is None:
                return cv.ann_loss(ann.log_g(points[j], codes[0][i]), targets[0][i, j])
            return objective(ann, points[j], codes[0][i], targets[0][i, j], gds[0][i, j], scale, True)

        models[arm] = cv.optimize(ann, step, arm, history, profile == "smoke")
        print(variant, seed, arm, min(h["val"] for h in history if h["stage"] == arm), flush=True)

    path = dest/"model.pt"
    save(path, dict(ck, history=history, models=models, gds_weight=WEIGHT if slopes is not None else 0.,
                    gds_scale=scales,
                    initial_bias_shift=-3. if shifted else 0.))
    write_csv(dest/"history.csv", history)
    return path


def train(root, profile, seeds, raw, device="cpu", workers=1):
    slopes = labels(root, profile, raw, workers)
    for seed in seeds:
        path = cv.folder(root, profile)/f"s{seed}"/"model.pt"
        if not path.exists():
            cv.fit(root, profile, seed, raw, device)
        fit(root, profile, seed, raw, slopes, device)
        fit(root, profile, seed, raw, None, device, shifted=True)
        fit(root, profile, seed, raw, slopes, device, shifted=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--profile", choices=("full", "smoke"), default="full")
    p.add_argument("--seeds", nargs="+", type=int, default=cv.SEEDS)
    p.add_argument("--workers", type=int, default=1, help="V1.1 generation only")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--evaluate-only", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    seeds = tuple(dict.fromkeys(args.seeds))
    raw = cv.generate(args.root, args.profile, args.workers)
    if not args.evaluate_only:
        train(args.root, args.profile, seeds, raw, args.device, args.workers)
    from .gds_report import report
    report(args.root, args.profile, seeds, raw)


if __name__ == "__main__":
    main()
