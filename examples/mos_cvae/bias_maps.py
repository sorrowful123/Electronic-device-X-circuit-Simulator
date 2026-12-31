"""Residual maps for round 15 NMOS checkpoints, using CPU double precision."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from . import anchor_gm, single_device as exp, train

STEP = .05
AXIS = np.arange(67) / 20
N = len(AXIS)
PROBE = 1.525
SEEDS = (21, 22, 23)
SIGNALS = ("ID_A", "gm_S", "gds_S")


def biases():
    """Drain rows, gate columns. Append the first legacy point and the off-grid cut."""
    return np.array([(g, d, .5, exp.data.T0) for d in AXIS for g in AXIS]
                    + [(1.2, .1, 0., exp.data.T0)]
                    + [(g, PROBE, .5, exp.data.T0) for g in AXIS])


def reference(a):
    with threadpool_limits(limits=1, user_api="blas"):
        row = exp.data.labels(exp._card(*a), biases())
    return np.column_stack((row["y"][:, 1], row["j"][:, 1, :2]))


def predict(net, z, c, points, chunk=128):
    """Query only ID and its two partials with one fixed latent per device."""
    v = torch.from_numpy(np.column_stack((points[:, :2], -points[:, 2], np.zeros(len(points)))))
    t = torch.from_numpy(points[:, 3:])
    values = []
    for bias, temp in zip(v.split(chunk), t.split(chunk), strict=True):
        volt = bias.repeat(len(z), 1, 1).requires_grad_(True)
        current = net.decoder(z, c, volt, temp.expand(len(z), -1, -1))[0]
        jac = torch.autograd.grad(current.sum(), volt)[0]
        values.append(torch.cat((current.detach()[..., None], jac[..., :2]), -1).numpy())
    result = np.concatenate(values, axis=1)
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite decoder output")
    return result


def statistics(delta):
    """One seed at a time. Axis 0 is always devices, never training seeds."""
    return np.concatenate((delta.mean(0), delta[..., :1].std(0, ddof=1)), axis=-1)


def aggregate(values):
    """Average seed means and pool only within-seed sample variances."""
    result = values.mean(0)
    result[..., 3] = np.sqrt(np.mean(values[..., 3]**2, axis=0))
    return result


def reference_mean(ref):
    return ref[8:, :N*N].mean(0).reshape(N, N, 3)


def bias_share(error):
    """Fraction of squared error attributable to the per-bias device mean."""
    total = np.mean(error**2)
    return np.mean(error.mean(0)**2)/total if total else 0.


def local_fit(calibration_current):
    """Only calibration residuals [device, drain, gate], in A. Return slopes in S."""
    windows = np.lib.stride_tricks.sliding_window_view(calibration_current.mean(0), 5, axis=0)
    design = np.vander(np.arange(-2., 3.), N=3, increasing=True)
    coeff = windows @ np.linalg.pinv(design).T
    centers = coeff[..., 1]/STEP
    mid = np.flatnonzero(AXIS == 1.5)[0]
    # Use one fixed 1.40..1.60 V fit, never a sample at the probe itself.
    _, b, c = coeff[mid-2].T
    return centers, (b+2*c*(PROBE-AXIS[mid])/STEP)/STEP


def devices(base):
    # Reuse the exact validation and fresh cards in the round 15 download.
    samples = [exp._read_samples(base/f"family-{name}.npz")
               for name in ("val", f"fresh-{anchor_gm.FRESH_SEED}")]
    if [len(s["a"]) for s in samples] != [8, 64]:
        raise ValueError("Expected 8 calibration and 64 evaluation cards")
    inputs = {k: torch.cat([s[k] for s in samples]) for k in ("a", "c", "anchor")}
    if len(torch.unique(inputs["a"], dim=0)) != 72:
        raise ValueError("Repeated cards across or within sets")
    return inputs["a"].numpy(), exp.with_anchor_gm(inputs)


def rmse(x):
    return np.sqrt(np.mean(x**2))


def measure(meta, ref, pred, ncal=8):
    delta = ref-pred
    plane = delta[:, :N*N].reshape(len(delta), N, N, 3)
    test = plane[ncal:]
    fields = statistics(test)
    rows = []
    for k, name in enumerate(SIGNALS):
        avg = fields[..., k]
        d, g = np.unravel_index(np.argmax(np.abs(avg)), avg.shape)
        rows.append(dict(**meta, signal=name, rmse=rmse(test[..., k]),
                         bias_fraction=bias_share(test[..., k]), peak_mean=avg[d, g],
                         VGS=AXIS[g], VDS=AXIS[d]))
    local, probe = local_fit(plane[:ncal, :, :, 0])
    checks = []
    raw = pred[ncal:, :N*N, 2].reshape(-1, N, N)
    for name, err, correction, slope in (
            ("interior", test[:, 2:-2, :, 2], local, raw[:, 2:-2]),
            ("probe", delta[ncal:, -N:, 2], probe, pred[ncal:, -N:, 2])):
        after = err-correction
        checks.append(dict(**meta, region=name, points=err.size,
                           raw_S=rmse(err), corrected_S=rmse(after),
                           raw_negative=np.count_nonzero(slope < -1e-11),
                           corrected_negative=np.count_nonzero(slope+correction < -1e-11),
                           improved_fraction=np.mean(abs(after) < abs(err))))
    return fields, rows, checks


def legacy(meta, net, batch, ref, pred):
    """Separate population comparisons. The prior has no device pairing."""
    ids = [N*N, 50*N+56]
    rng = torch.Generator().manual_seed(20270412)
    draw = torch.randn(4096, 4, dtype=torch.float64, generator=rng)
    prior = predict(net, draw, batch["c"][:1].expand(len(draw), -1), biases()[ids])
    for label, values in (("V1.1", ref[:, ids]), ("posterior_mean", pred[:, ids]),
                          ("prior", prior)):
        for i, (g, d, b, _) in enumerate(biases()[ids]):
            yield dict(**meta, source=label, VGS=g, VDS=d, VSB=b, count=len(values),
                       ID_A=values[:, i, 0].mean(), sd_ID_A=values[:, i, 0].std(ddof=1),
                       gds_S=values[:, i, 2].mean())


def evaluate(base, dest, batch, ref):
    """Evaluate all paired runs. Never train or overwrite checkpoints here."""
    if ref.shape != (72, len(biases()), 3) or not np.isfinite(ref).all():
        raise ValueError("Invalid V1.1 reference")
    dest.mkdir(parents=True, exist_ok=True)
    maps, summary, fits, points = {}, [], [], []
    for task in anchor_gm.TASKS:
        for arm in exp.GM_ARMS:
            for seed in SEEDS:
                meta = dict(task=task, arm=arm, seed=seed)
                path = base/f"s{seed}"/f"{task}-{arm}.pt"
                # Check metadata before loading a saved network.
                saved = torch.load(path, weights_only=True, map_location="cpu")
                if any(saved[k] != v for k, v in dict(**meta, profile="pilot").items()):
                    raise ValueError(f"Checkpoint mismatch: {path}")
                net, scales, _ = exp.restore(path)
                with torch.no_grad():
                    z, _ = exp.latent(net, batch, scales)
                pred = predict(net, z, batch["c"], biases())
                fields, rows, checks = measure(meta, ref, pred)
                maps[f"{task}_{arm}_{seed}"] = fields
                summary.extend(rows)
                fits.extend(checks)
                points.extend(legacy(meta, net, batch, ref[8:], pred[8:]))
                print(task, arm, seed, "done", flush=True)
    np.savez_compressed(dest/"maps.npz", axis=AXIS, reference=reference_mean(ref), **maps)
    for name, rows in (("scores", summary), ("local", fits), ("legacy", points)):
        train.write_csv(dest/f"{name}.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="unpacked round 15 directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(1)
    base = args.root/exp.VERSION/"pilot"
    cards, batch = devices(base)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        ref = np.stack(list(pool.map(reference, cards)))
    evaluate(base, args.out, batch, ref)
    from .bias_map_plots import report
    report(args.out)


if __name__ == "__main__":
    main()
