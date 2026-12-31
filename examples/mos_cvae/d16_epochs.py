"""Compare the original D16, its doubled training schedule and the original M16."""
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from . import data, device_batch as batch, evaluate, observation, train

ARMS = ("device16", batch.LONG, "mixed16")
PHASES = ("base", "tune", "final")
SWEEPS = ("vds0.05", "vds0.7", "vds1.8", "output", "combined")
KEYS = ("ID", "gm", "gds", "gmb")


def draws(cfg):
    fresh = {"smoke": 20270220, "pilot": 20270221, "full": 20270222}[cfg.profile]
    return {"original": batch.test_seed(cfg), "fresh": fresh}


def prepare(root, cfg, progress=print):
    if cfg.seed in draws(cfg).values():
        raise ValueError("Keep evaluation cards separate")
    batch.prepare(root, cfg, progress)
    data.generate(root, cfg.profile, draws(cfg)["fresh"], progress, splits=("test",))


def fit(root, out, cfg, device="cpu", callback=None):
    for arm in ARMS:
        for sign in (1, -1):
            update = partial(callback, arm, sign) if callback else None
            batch.fit_one(root, out, cfg, arm, sign, device, update)


def load(out, cfg, device="cpu"):
    return {arm: observation._load_pair(out, device, arm, "E", partial(batch.spec, cfg, arm))
            for arm in ARMS}


def sweeps(root, cfg, seed, cards):
    """Reuse the original two curves. Cache only the extra low and high VDS slices."""
    n = cards["curve_v"].shape[1]//2
    bias = np.array([(g, d, .5, data.T0) for d in (.05, 1.8) for g in np.linspace(0., 3.3, n)])
    path = data.cachedir(root, cfg.profile, seed)/"d16-transfers.npz"
    if not path.exists():
        with threadpool_limits(limits=1, user_api="blas"):
            rows = [data.labels(data.card(g, *p), bias) for g, p in zip(cards["group"], cards["card"])]
        tmp = path.with_suffix(".partial.npz")
        np.savez(tmp, bias=bias, uid=cards["uid"], card=cards["card"],
                 **{k: np.stack([r[k] for r in rows]) for k in rows[0]})
        tmp.replace(path)
    result = dict(c=cards["c"], group=cards["group"])
    with np.load(path, allow_pickle=False) as extra:
        for key, expected in (("uid", cards["uid"]), ("card", cards["card"]), ("bias", bias)):
            if not np.array_equal(extra[key], expected):
                raise ValueError("Transfer cache belongs to another draw")
        for key in ("v", "temp", "y", "j"):
            lo, hi = np.split(extra[key], 2, axis=1)
            mid, output = np.split(cards["curve_"+key], 2, axis=1)
            result[key] = np.concatenate((lo, mid, hi, output), axis=1)
    return result


def score(group, truth, pred):
    """Use each card's own peak. Combined follows the original two-sweep metric."""
    if pred.shape != truth.shape or not np.isfinite(pred).all() or not np.isfinite(truth).all():
        raise ValueError("Invalid transfer curves")
    rows, medians = [], []
    for name, ref, y in zip(SWEEPS, np.split(truth, 4, axis=1), np.split(pred, 4, axis=1)):
        peak = np.abs(ref).max(axis=1)
        rmse = np.sqrt(np.mean((y-ref)**2, axis=1))
        if (peak <= 0).any():
            raise ValueError("NRMSE needs a nonzero curve peak")
        values = np.column_stack((rmse/peak, rmse*1e6))
        medians.append(np.stack([np.median(values[group == g], axis=0)
                                 for g in range(len(data.DESIGNS))]))
        rows.append(dict(sweep=name, negative=int((y[..., 2] < -1e-11).sum()),
                         points=int(np.prod(y.shape[:2]))))
    rows.append(dict(sweep=SWEEPS[-1], negative=rows[1]["negative"]+rows[3]["negative"],
                     points=rows[1]["points"]+rows[3]["points"]))
    medians.append(np.concatenate((medians[1], medians[3])))
    for row, a in zip(rows, medians):
        row.update(zip((*KEYS, "ID_uA", "gm_uS", "gds_uS", "gmb_uS"), np.median(a, axis=0)))
    return rows


def measure(root, out, cfg, device="cpu"):
    return measure_models(root, out, cfg, device, load(out, cfg, device), draws(cfg))


def measure_models(root, out, cfg, device, models, test_draws):
    """Evaluate matched decoders on the same cards and save all four sweeps."""
    rows = []
    for tag, seed in test_draws.items():
        cards = data.read(root, cfg.profile, seed, "test")
        curves = sweeps(root, cfg, seed, cards)
        query = train.inputs(curves, device)
        columns = [evaluate.NAMES.index(k) for k in KEYS]
        truth = evaluate.components(curves["y"], curves["j"])[..., columns]
        arrays = dict(uid=cards["uid"], group=cards["group"], card=cards["card"],
                      v=curves["v"], ref=truth)
        for arm, (net, scale) in models.items():
            obs = train.inputs(cards, device, scale)
            with torch.no_grad():
                z = net.encode(obs["x"], obs["c"])[0]
            pred = evaluate.predict(net, query, z)[..., columns]
            arrays[arm], arrays[arm+"_z"] = pred, z.cpu().numpy()
            rows.extend(dict(seed=cfg.train_seed, draw=tag, model=arm, **r)
                        for r in score(cards["group"], truth, pred))
        np.savez_compressed(Path(out)/(tag+".npz"), **arrays)
    train.write_csv(Path(out)/"scores.csv", rows)
    train.write_json(Path(out)/"epochs.json", dict(config=asdict(cfg), draws=test_draws,
                     arms=list(models), version=data.DATA_VERSION, anchor=batch.model.ANCHOR))
    return rows


def main():
    import argparse
    from .d16_epoch_plots import export
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--profile", choices=data.SIZES, default="pilot")
    p.add_argument("--seeds", type=int, nargs="+", default=[17])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        p.error("Use distinct training seeds")
    torch.set_num_threads(1)
    root = args.root/"data"
    prepare(root, batch.preset(args.profile))
    paths = []
    for seed in args.seeds:
        cfg = batch.preset(args.profile, seed)
        out = args.root/cfg.profile/f"s{seed}"

        def update(arm, sign, rows):
            if len(rows) % 10 == 0:
                print(seed, arm, sign, len(rows), rows[-1]["val_loss"], flush=True)

        fit(root, out, cfg, args.device, update)
        measure(root, out, cfg, args.device)
        paths.append(out)
    dest = args.root/args.profile/"epochs-report"
    export(paths, dest)
    print((dest/"summary.csv").read_text())


if __name__ == "__main__":
    main()
