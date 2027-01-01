"""Round 29. Fit the same NMOS with linear/asinh drain loss and local differences."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import torch

from . import ann_geometry as geo, ann_log_slope as logs, ann_mixed as mix
from . import model, single_device as single

VERSION = "shape01"
ALPHAS = {"A": 1., "AC1": .75, "AC2": .5, "AC3": .25, "C": 0.}
DELTAS = {"P0": 0., "P01": .1, "P1": 1., "P10": 10.}
ARMS = {"tanh": "D", "selu": "D_selu"}
CASES = (*ALPHAS, *DELTAS)


def points(profile):
    if profile == "pilot":
        return mix.training_points(profile)
    # Round 28 smoke has just one sample per line. Use four here for paired tests.
    t = geo.data.T0
    x = (np.arange(4)+.5)*3.3/4
    base = np.random.default_rng(2201).uniform(0., 3.3, (192, 3))
    lines = [(g, d, 0., t) for d, g in product(mix.DRAINS, x)]
    lines += [(g, d, 0., t) for g, d in product(mix.GATES, x)]
    return np.vstack((np.column_stack((base, np.full(192, t))), lines))


def grouped(profile, seed):
    """12 random biases and one block of 4 per device, no wraparound targets."""
    n = len(points(profile))
    k = n//64
    start = 3*n//4
    steps = geo.coverage.PROFILES[profile][-2]
    rng = np.random.default_rng(74100+seed)
    blocks = np.arange(start, n).reshape(16, k)
    passes = []
    for epoch in range((steps*16+n-1)//n):
        # Rotate the boundaries. Every physical neighbour appears in 3/4 passes.
        lines = np.roll(blocks, epoch % 4, axis=1).reshape(-1, 4)
        passes.append(np.stack([
            np.column_stack((rng.permutation(start).reshape(-1, 12), rng.permutation(lines)))
            for _ in geo.TRAIN], axis=1))
    order = np.concatenate(passes)[:steps]
    tail = order[..., -4:]
    use = (np.diff(tail, axis=-1) == 1) & (tail[..., 1:] < start+len(mix.DRAINS)*k)
    return order, use


def calibration(tr):
    g = tr["j"][..., 1, 1]
    n = g.shape[1]
    k = n//64
    curves = g[:, 3*n//4:3*n//4+len(mix.DRAINS)*k].reshape(len(g), -1, k)
    return dict(asinh=torch.asinh(g[0, :48]/logs.G0).square().mean().sqrt().clamp_min(1e-12),
                delta=curves.diff(dim=-1).square().mean().sqrt().clamp_min(1e-12))


def drain(pred, ref, linear_scale, asinh_scale, alpha):
    if not 0. <= alpha <= 1.:
        raise ValueError("Linear fraction outside [0,1]")
    linear = ((pred-ref)/linear_scale).square().mean()
    if alpha == 1.:
        return linear
    z = torch.asinh(pred/logs.G0)-torch.asinh(ref/logs.G0)
    return alpha*linear + (1.-alpha)*(z/asinh_scale).square().mean()


def difference(residual, valid, scale):
    """Signed differences in S, averaged only over consecutive transfer points."""
    d = residual.diff(dim=-1)/scale
    return (d.square()*valid).sum()/valid.sum().clamp_min(1)


def objective(net, b, sc, alpha, delta, mask):
    c = b["c"]
    pred, jac = net.decoder.stamp(c.new_zeros(len(c), 4), c, b["v"], b["temp"], training=True)
    g, ref = jac[..., 1, :], b["j"][..., 1, :]
    i, target = pred[..., 1], b["y"][..., 1]
    err = ((g-ref)/sc["g"]).square()
    gd, truth = g[..., 1], ref[..., 1]
    term = drain(gd, truth, sc["g"][1], sc["asinh"], alpha)
    loss = (((pred[..., 4:]-b["y"][..., 4:])/sc["q"]).square().mean()
            + .25*((jac[..., 4:, :]-b["j"][..., 4:, :])/sc["cap"]).square().mean()
            + ((i-target)/sc["i"]).square().mean()
            + ((torch.asinh(i/logs.I0)-torch.asinh(target/logs.I0))/4).square().mean()
            + ((err[..., 0]+err[..., 2]+err[..., 3]).mean()+25*term)/4
            + 25*model.monotonicity(gd, sc["g"][1]))
    if delta:
        loss = loss + delta*difference((gd-truth)[:, -4:], mask, sc["delta"])
    return loss


def directory(root, profile):
    return Path(root)/VERSION/profile


def training_path(root, profile):
    folder = mix.directory(root, profile) if profile == "pilot" else directory(root, profile)
    return folder/"train.npz"


def metadata(profile, activation, case, seed):
    if case not in CASES or activation not in ARMS:
        raise ValueError("Unknown study arm")
    meta = mix.metadata(profile, 25, seed)
    meta.update(arm=ARMS[activation], experiment=VERSION, case=case, activation=activation,
                alpha=ALPHAS.get(case, 1.), delta=DELTAS.get(case, 0.), grouped=case in DELTAS)
    return meta


def baseline(profile, activation, case):
    return (profile, activation, case) == ("pilot", "tanh", "A")


def checkpoint(root, profile, activation, case, seed):
    if baseline(profile, activation, case):
        return mix.checkpoint(root, profile, 25, seed)
    return directory(root, profile)/f"{activation}-{case}-s{seed}.pt"


def check(root, profile, activation, case, seed):
    if baseline(profile, activation, case):
        return mix.check(root, profile, 25, seed)
    return geo._check_checkpoint(checkpoint(root, profile, activation, case, seed),
                                 metadata(profile, activation, case, seed))


def fit(root, profile, activation, case, seed, device="cpu"):
    torch.set_num_threads(1)
    if baseline(profile, activation, case):
        return mix.fit(root, profile, 25, seed, device)
    path = checkpoint(root, profile, activation, case, seed)
    meta = metadata(profile, activation, case, seed)
    if path.exists():
        check(root, profile, activation, case, seed)
        return path
    return _fit_case(root, path, meta, device)


def _fit_case(root, path, meta, device):
    profile, seed = meta["profile"], meta["seed"]
    tr = geo._read_dataset(training_path(root, profile), geo.TRAIN, points(profile), device)
    val = geo.read(root, profile, "val", device)
    indices = masks = None
    if meta["grouped"]:
        indices, valid = grouped(profile, seed)
        masks = torch.from_numpy(valid).to(device)
    elif profile == "smoke":
        rng = np.random.default_rng(74100+seed)
        indices = np.stack([rng.permutation(len(points(profile))) for _ in geo.TRAIN])
        indices = indices.reshape(9, -1, 16).transpose(1, 0, 2)[:geo.coverage.PROFILES[profile][-2]]

    def train_step(net, b, sc, step):
        mask = None if masks is None else masks[step]
        return objective(net, b, sc, meta["alpha"], meta["delta"], mask)

    print("Fit", path.stem, flush=True)
    return geo._fit_dataset(path, meta, tr, val, indices=indices,
                            extra_scales=calibration(tr), train_step=train_step)


def prepare(root, profile, workers):
    directory(root, profile).mkdir(exist_ok=True, parents=True)
    geo._prepare_dataset(training_path(root, profile), geo.TRAIN, points(profile), workers)
    geo._prepare_dataset(geo.directory(root, profile)/"val.npz", geo.TRAIN,
                         geo.points(profile)["val"], workers)


def train_all(root, profile, jobs, workers, device):
    torch.set_num_threads(1)
    prepare(root, profile, workers)
    if workers == 1:
        for job in jobs:
            fit(root, profile, *job, device)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            tasks = [pool.submit(fit, root, profile, *job, device) for job in jobs]
            for task in tasks:
                task.result()


def jobs_for(seeds, cases=CASES, activations=None):
    """Default: nine Tanh arms + the SELU A control. Explicit activations cross all cases."""
    for items, allowed in ((seeds, None), (cases, CASES),
                           (("tanh",) if activations is None else activations, ARMS)):
        if not items or len(set(items)) != len(items) or (allowed and not set(items) <= set(allowed)):
            raise ValueError("Expected nonempty, distinct seeds, cases and activations")
    menu = list(product(activations or ("tanh",), cases))
    if activations is None and "A" in cases:
        menu.append(("selu", "A"))
    return [(act, case, seed) for seed in seeds for act, case in menu]


def run(root, profile, seeds=geo.SEEDS, cases=CASES, activations=None, workers=1,
        device="cpu", evaluate_only=False):
    from . import ann_shape_report as report
    if profile not in ("smoke", "pilot") or workers < 1 or (device != "cpu" and workers != 1):
        raise ValueError("Use pilot or smoke with positive workers, one for CUDA")
    jobs = jobs_for(seeds, cases, activations)
    if not evaluate_only:
        train_all(root, profile, jobs, workers, device)
        report.prepare(root, profile, workers)
    return report.evaluate(root, profile, jobs, workers)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--profile", choices=("pilot", "smoke"), default="pilot")
    p.add_argument("--seeds", type=int, nargs="+", default=geo.SEEDS)
    p.add_argument("--cases", choices=CASES, nargs="+", default=CASES)
    p.add_argument("--activations", choices=tuple(ARMS), nargs="+",
                   help="Cross the selected cases with these activations. Default adds SELU for A.")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--evaluate-only", action="store_true")
    print(run(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
