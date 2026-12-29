"""Generate per-device V1.1 labels with terminal AD. No PyTorch or GPU required."""
from dataclasses import replace
from itertools import product
from pathlib import Path
import argparse
import math

import numpy as np
from threadpoolctl import threadpool_limits

from ADEngine import ADContext
from examples.bsim3_compare.compact import MOS

# Per design: train, validation, test, independent prior reference, random points, curve length.
SIZES = {"smoke": (4, 2, 2, 8, 8, 11), "pilot": (24, 8, 8, 64, 24, 25),
         "full": (160, 32, 64, 1024, 64, 41)}
DESIGNS = tuple(product(("n", "p"), (10, 20), (.55, 1.)))
N_OBS = 16
T0 = 300.15
OBS = tuple(product((.5, .8, 1.5, 3.), (.05, 1.8), (0., 1.), (T0,)))
PRIOR = ((1.2, .1, 0., T0), (2.8, 2.5, .5, T0))
SPLITS = ("train", "val", "test", "prior")
DATA_VERSION = "v1p1-01"


def default_seed(profile):
    # Reserve an independent data draw for full runs after pilot exploration.
    return 20261229 if profile == "full" else 137


def design(group):
    kind, w, length = DESIGNS[group]
    return f"{kind.upper()} W{w} L{length:g}"


def conditions(group):
    kind, w, length = DESIGNS[group]
    return np.array([1. if kind == "n" else -1., math.log(w / 10), math.log(length)])


def card(group, reference, mobility):
    kind, w, length = DESIGNS[group]
    return MOS(kind, length=length * 1e-6, width=w * 1e-6, reference=reference,
               mobility=mobility, extrinsic=None)


def queries(rng, n):
    # Rows are s*VGS, s*VDS, s*VSB and kelvin. Only the first 16 feed the encoder.
    random = rng.uniform(0., 3.3, (n, 3))
    temps = rng.choice([260., T0, 380.], size=n)
    drains = np.r_[rng.uniform(-.1, 0., 8), rng.uniform(3.3, 3.4, 8)]
    extra = [(rng.uniform(0., 3.3), d, 0., T0) for d in drains]
    special = [(2., d, .5, T0) for d in (0., -1e-6, 1e-6)]
    special += [(.55, .025, 0., 260.), (.65, .025, 0., 380.), (.8, .01, .1, T0)]
    # Two reversed cases are obtained by swapping physical pins after conversion.
    return np.vstack((OBS, np.column_stack((random, temps)), extra, special, OBS[1], OBS[14]))


def sweeps(k):
    # Held-out transfer and output slices. Neither intersects the encoder grid.
    x = np.linspace(0., 3.3, k)
    return np.array([(g, .7, .5, T0) for g in x] + [(2.5, d, .5, T0) for d in x])


def labels(model, inputs, swap=False):
    sign = 1 if model.kind == "n" else -1
    v = sign * np.column_stack((inputs[:, :2], -inputs[:, 2], np.zeros(len(inputs))))
    if swap:
        v[-2:] = v[-2:, [0, 3, 2, 1]]
    y = np.empty((len(v), 8))
    j = np.empty((len(v), 8, 4))
    ctx = ADContext("dense", 4)
    for k, (bias, temp) in enumerate(zip(v, inputs[:, 3])):
        try:
            response = replace(model, temperature=float(temp)).evaluate(
                *(ctx.Var(float(value), i) for i, value in enumerate(bias)))
            values = (*response.currents, *response.charges)
            y[k] = [float(q) for q in values]
            j[k] = [q.getDeriv() for q in values]
            if not np.isfinite(y[k]).all() or not np.isfinite(j[k]).all():
                raise ArithmeticError("non-finite teacher")
        except (ArithmeticError, ValueError) as exc:
            raise ArithmeticError(f"V1.1 failed at {bias}, {temp} K, {model}") from exc
    return dict(v=v, temp=inputs[:, 3:4], y=y, j=j)


def sample(profile, seed, group, split, i):
    # Keyed RNG keeps device identity independent of chunk size, restarts and split size.
    rng = np.random.default_rng([seed, group, SPLITS.index(split), i])
    u, v = rng.standard_normal(2)
    nominal = MOS(DESIGNS[group][0])
    params = [nominal.reference + .01 * u, nominal.mu0 * math.exp(.05 * v)]
    model = card(group, *params)
    row = dict(c=conditions(group), group=group, card=params,
               uid=group * 100000 + SPLITS.index(split) * 10000 + i)
    if split == "prior":
        row.update(labels(model, np.asarray(PRIOR)))
    else:
        row.update(labels(model, queries(rng, SIZES[profile][4]), swap=True))
        if split == "test":
            row.update({"curve_" + k: a for k, a in labels(model, sweeps(SIZES[profile][5])).items()})
    return row


def cachedir(root, profile, seed):
    return Path(root) / f"{DATA_VERSION}-{profile}-{seed}"


def shards(root, profile, seed, split):
    size = SIZES[profile][SPLITS.index(split)]
    for g in range(len(DESIGNS)):
        for start in range(0, size, 32):
            path = cachedir(root, profile, seed) / f"{split}-{g}-{start:04}.npz"
            yield path, g, range(start, min(start + 32, size))


def generate(root, profile="pilot", seed=None, progress=print, *, splits=SPLITS):
    if seed is None:
        seed = default_seed(profile)
    folder = cachedir(root, profile, seed)
    folder.mkdir(parents=True, exist_ok=True)
    # Small 96-point quadratures are much faster with a single BLAS thread.
    with threadpool_limits(limits=1, user_api="blas"):
        for split in splits:
            todo = list(shards(root, profile, seed, split))
            for k, (path, group, indices) in enumerate(todo, 1):
                if not path.exists():
                    rows = [sample(profile, seed, group, split, i) for i in indices]
                    tmp = path.with_suffix(".partial.npz")
                    np.savez(tmp, **{key: np.stack([r[key] for r in rows]) for key in rows[0]})
                    tmp.replace(path)
                if k == len(todo) or k % max(1, len(todo) // 8) == 0:
                    progress(f"{split}   {k}/{len(todo)} shards")
    return folder


def read(root, profile, seed, split):
    arrays = []
    for path, group, indices in shards(root, profile, seed, split):
        with np.load(path, allow_pickle=False) as archive:
            data = dict(archive)
        expected = group * 100000 + SPLITS.index(split) * 10000 + np.array(indices)
        if not np.array_equal(data["uid"], expected) or not np.all(data["c"] == conditions(group)):
            raise ValueError(f"Bad device identities in {path}")
        if not all(np.isfinite(a).all() for a in data.values()):
            raise ValueError(f"Non-finite data in {path}")
        arrays.append(data)
    return {k: np.concatenate([r[k] for r in arrays]) for k in arrays[0]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--profile", choices=SIZES, default="pilot")
    args = parser.parse_args()
    print(generate(args.root, args.profile, args.seed))
