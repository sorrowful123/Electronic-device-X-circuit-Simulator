"""Fixed nominal NMOS, paired dense and sparse supervision of the D decoder."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import torch

from . import data, single_device as single, train

VERSION = "coverage01"
ARMS = ("sparse", "random", "grid", "sobol")
DECODERS = {"tanh": "D", "silu": "D_silu"}
SEEDS = (21, 22, 23)
# Cube edge, validation, independent volume test, plane edge, sweep, steps, log period.
PROFILES = {"smoke": (4, 16, 32, 5, 13, 6, 3),
            "pilot": (16, 256, 4096, 67, 265, 6144, 64)}


def points(profile):
    edge, val, test, plane, sweep, _, _ = PROFILES[profile]

    def random(n, seed):
        return np.random.default_rng(seed).uniform(0., 3.3, (n, 3))

    x = np.linspace(0., 3.3, sweep)
    axis = np.linspace(0., 3.3, plane)
    iid = random(edge**3, 2201)
    sobol = torch.quasirandom.SobolEngine(3, scramble=True, seed=2202)
    sets = dict(sparse=iid[:48], random=iid,
                grid=list(product((np.arange(edge)+.5)*3.3/edge, repeat=3)),
                sobol=3.3*sobol.draw(edge**3, dtype=torch.float64).numpy(),
                val=random(val, 2203), test=random(test, 2204),
                plane=[(g, d, .5) for d in axis for g in axis],
                sweeps=[(g, d, .5) for d in (.05, .7, 1.8) for g in x]
                       + [(2.5, d, .5) for d in x])
    return {k: np.column_stack((v, np.full(len(v), data.T0))) for k, v in sets.items()}


def schedule(size, steps, seed):
    """Each shuffled pass is complete. For 48 rows the 3 batches omit one third each."""
    if steps <= 0 or size < 32 or (steps*32) % size or (size != 48 and size % 32):
        raise ValueError("Require complete passes of 32-row batches")
    rng = np.random.default_rng(74100+seed)
    if size == 48:
        blocks = [rng.permutation(48).reshape(3, 16) for _ in range(steps//3)]
        thirds = np.stack(blocks)
        pairs = np.concatenate((thirds, np.roll(thirds, 1, axis=1)), axis=2)
        return pairs.reshape(-1, 32)
    return np.concatenate([rng.permutation(size) for _ in range(steps*32//size)]).reshape(-1, 32)


def directory(root, profile):
    return Path(root)/VERSION/profile


def read(root, profile, split, device="cpu"):
    batch = single._read_samples(directory(root, profile)/f"{split}.npz")
    return {k: v.to(device) for k, v in batch.items()}


def prepare(root, profile):
    folder = directory(root, profile)
    folder.mkdir(exist_ok=True, parents=True)
    for name, pts in points(profile).items():
        path = folder/f"{name}.npz"
        if not path.exists():
            print("Label", name, len(pts), flush=True)
            single._write_samples(path, np.zeros((1, 2)), pts)
        batch = read(root, profile, name)
        v = batch["v"][0].numpy()
        if (not np.array_equal(v[:, :3], pts[:, :3]*[1, 1, -1]) or
                not np.array_equal(batch["temp"][0].numpy(), pts[:, 3:]) or
                batch["a"].tolist() != [[0., 0.]]):
            raise ValueError(f"Incompatible nominal data at {path}")


def checkpoint(root, profile, arm, seed, activation="tanh"):
    if activation not in DECODERS:
        raise ValueError(activation)
    prefix = "" if activation == "tanh" else f"{activation}-"
    return directory(root, profile)/f"{prefix}{arm}-{seed}.pt"


def check_run(root, profile, arm, seed, activation):
    """Validate identity before reusing weights or including them in a comparison."""
    if arm not in ARMS:
        raise ValueError(arm)
    path = checkpoint(root, profile, arm, seed, activation)
    meta = dict(version=single.VERSION, experiment=VERSION, profile=profile,
                arm=DECODERS[activation], task="M", sampling=arm, seed=seed)
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if (any(saved.get(k) != v for k, v in meta.items())
                or saved["history"][-1]["step"] != PROFILES[profile][-2]):
            raise ValueError(f"Unexpected checkpoint at {path}")
    return path, meta


def fit(root, profile, arm, seed, device="cpu", activation="tanh"):
    path, meta = check_run(root, profile, arm, seed, activation)
    if path.exists():
        return path
    steps, period = PROFILES[profile][-2:]
    # Identical loss denominators across arms. No validation/test statistics.
    scales = single.scales(read(root, profile, "sparse", device))
    tr = read(root, profile, arm, device)
    val = read(root, profile, "val", device)
    net = single.build(meta["arm"], "M", seed).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=.002)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00002)
    history, running, best = [], 0., np.inf
    order = torch.as_tensor(schedule(tr["v"].shape[1], steps, seed), device=device)
    for step, idx in enumerate(order, 1):
        batch = {k: v[:, idx] if k in ("v", "temp", "y", "j") else v for k, v in tr.items()}
        opt.zero_grad(set_to_none=True)
        total = sum(single.loss(net, batch, scales, training=True).values())
        total.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5., error_if_nonfinite=True)
        opt.step()
        running += total.detach()
        if step % period == 0:
            terms = {k: float(v.detach()) for k, v in single.loss(net, val, scales).items()}
            score = sum(terms.values())
            if not np.isfinite(score):
                raise FloatingPointError("Nonfinite validation score")
            history.append(dict(step=step, train=float(running/period), val=score, **terms))
            running = 0.
            if score < best:
                best = score
                state = {k: p.detach().cpu().clone() for k, p in net.state_dict().items()}
        scheduler.step()
    train.save(path, dict(**meta, state=state, scales=scales, history=history))
    print(arm, seed, "best validation", best, flush=True)
    return path


def _job(args):
    torch.set_num_threads(1)
    return fit(*args)


def run(root, profile="pilot", seeds=SEEDS, workers=1, device="cpu", activation="tanh"):
    if workers < 1 or (device != "cpu" and workers != 1):
        raise ValueError("Use positive workers, one on GPU")
    torch.set_num_threads(1)
    prepare(root, profile)
    jobs = [(root, profile, arm, seed, device, activation)
            for seed in dict.fromkeys(seeds) for arm in ARMS]
    if workers == 1:
        for job in jobs:
            _job(job)
    else:
        with ProcessPoolExecutor(workers) as pool:
            list(pool.map(_job, jobs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--profile", choices=PROFILES, default="pilot")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--activation", choices=DECODERS, default="tanh")
    run(**vars(parser.parse_args()))
