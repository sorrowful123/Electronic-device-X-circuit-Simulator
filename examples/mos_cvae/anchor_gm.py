"""Paired MOS CVAE observations: one current vs current and gm at the same bias."""
import argparse
import math
from pathlib import Path

import numpy as np
import torch

from . import data, single_device as exp, single_report as metrics, train

TASKS = ("V", exp.GM_TASK)
FRESH_SEED = 20270411


def fresh(root, profile):
    """Independent cards, same geometry, temperature, anchor and 516 pilot queries."""
    folder = Path(root)/exp.VERSION/profile
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/f"family-fresh-{FRESH_SEED}.npz"
    if not path.exists():
        n = 64 if profile == "pilot" else 4
        a = np.random.default_rng(FRESH_SEED).normal(size=(n, 2))
        exp._write_samples(path, a, exp.biases(profile, "test"))
    return exp._read_samples(path)


def voltages(points):
    g, d, b, _ = points.T
    return [dict(name=name, points=len(x), min_V=x.min(), max_V=x.max(),
                 above_3v3=int((x > 3.3).sum()))
            for name, x in (("VGS", g), ("VDS", d), ("VSB", b), ("VBS", -b),
                            ("VGB", g+b), ("VDB", d+b))]


def matched_examples(profile):
    """Round 14's equal-ID devices. Use a common observed current to remove roundoff."""
    anchor, *query = metrics.matched_devices(profile)
    keys = ("minus", "plus")
    obs = [anchor[k+"_A"] for k in keys]
    if abs(obs[0]-obs[1]) > 1e-16:
        raise ValueError("Ambiguous pair no longer matches at anchor")
    x = exp.biases(profile, "test")
    voltages_v = np.column_stack((x[:, :2], -x[:, 2], np.zeros(len(x))))
    b = dict(anchor=torch.full((2,), np.mean(obs), dtype=torch.float64),
             anchor_gm=torch.tensor([anchor[k+"_gm_S"] for k in keys], dtype=torch.float64),
             c=torch.from_numpy(data.conditions(0)[1:]).repeat(2, 1),
             v=torch.from_numpy(voltages_v).repeat(2, 1, 1),
             temp=torch.from_numpy(x[:, 3:]).repeat(2, 1, 1))
    return b, np.array([r["plus_A"]-r["minus_A"] for r in query])


def matched_gap(meta, net, sc, pair, gap):
    with torch.no_grad():
        z, _ = exp.latent(net, pair, sc)
        y = net.decoder(z, pair["c"], pair["v"], pair["temp"])[0].numpy()
    delta = y[1]-y[0]
    index = len(gap)//2-1   # high gate end of the 0.7 V drain cut
    return dict(**meta, true_gap_A=gap[index], predicted_gap_A=delta[index],
                gap_rmse_A=np.sqrt(np.mean((delta-gap)**2)))


def _summarize(rows, scores):
    seeds = metrics.aggregate(rows, ("task", "arm", "seed", "sweep"))
    sweeps = metrics.aggregate(seeds, ("task", "arm", "sweep"))
    summary = metrics.comparison(sweeps)
    for r in summary:
        group = [s for s in scores if s["arm"] == r["arm"] and s["task"] == r["task"]]
        for k in ("skill", "spread"):
            r[k] = np.median([s[k] for s in group])
    return seeds, sweeps, summary


def report(root, profile, seeds, *, plots=True):
    base = Path(root)/exp.VERSION/profile
    dest = base/("anchor-gm-"+"-".join(map(str, seeds)))
    dest.mkdir(exist_ok=True)
    pair, gap = matched_examples(profile)
    logs, matched, scores, pairs = [], [], [], []
    curves, by_seed, sweeps, summary, examples = [], [], [], [], {}
    runs = {}
    for arm in exp.GM_ARMS:
        for seed in seeds:
            for task in TASKS:
                meta = dict(arm=arm, seed=seed, task=task)
                path = base/f"s{seed}"/f"{task}-{arm}.pt"
                net, sc, h = exp.restore(path)
                runs[arm, seed, task] = net, sc
                best = min(h, key=lambda r: r["val"])
                logs.extend(dict(**meta, selected=int(r is best), **r) for r in h)
                matched.append(matched_gap(meta, net, sc, pair, gap))
    for draw in ("original", "fresh"):
        raw = exp.samples(root, profile, "test", True) if draw == "original" else fresh(root, profile)
        batch = exp.with_anchor_gm(raw)
        ref = metrics.signals(batch["y"].numpy(), batch["j"].numpy())
        results, skills = [], []
        for (arm, seed, task), (net, sc) in runs.items():
            meta = dict(arm=arm, seed=seed, task=task)
            pred = metrics.signals(*metrics.predict(net, batch, sc))
            results.extend(metrics.curves(meta, pred, ref))
            skills.append(metrics.variation(meta, pred["id"], ref["id"]))
            if draw == "fresh" and seed == seeds[0]:
                examples["V1.1"] = ref
                examples[arm, task] = pred
        # Use the previous round's metrics, never pooling devices across draws.
        parts = _summarize(results, skills)
        for target, source in zip((curves, scores, by_seed, sweeps, summary),
                                  (results, skills, *parts)):
            target.extend(dict(draw=draw, **r) for r in source)
        lookup = {(s["arm"], s["seed"], s["task"]): s for s in skills}
        for arm in exp.GM_ARMS:
            for seed in seeds:
                a, b = [lookup[arm, seed, key] for key in TASKS]
                pairs.append(dict(draw=draw, arm=arm, seed=seed, id_skill=a["skill"],
                                  both_skill=b["skill"], delta_skill=b["skill"]-a["skill"],
                                  id_spread=a["spread"], both_spread=b["spread"]))

    train_pts = exp.biases(profile, "train")
    for name, rows in (("history", logs), ("matched", matched), ("pairs", pairs),
                       ("variation", scores), ("curves", curves), ("seeds", by_seed),
                       ("sweeps", sweeps), ("summary", summary), ("ranges", voltages(train_pts))):
        train.write_csv(dest/f"{name}.csv", rows)
    train.write_csv(dest/"train-bias.csv",
                    [dict(VGS_V=g, VDS_V=d, VSB_V=b, VBS_V=-b, temp_K=t) for g, d, b, t in train_pts])
    if plots:
        from .anchor_plots import draw_report
        draw_report(dest, train_pts, logs, pairs, examples, seeds[0])
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--profile", choices=exp.SIZES, default="pilot")
    parser.add_argument("--seeds", nargs="+", type=int, default=[21, 22, 23])
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    for seed in args.seeds:
        for arm in exp.GM_ARMS:
            for task in TASKS:
                print(exp.fit(args.root, args.profile, task, arm, seed, args.device), flush=True)
    print(report(args.root, args.profile, args.seeds))


if __name__ == "__main__":
    main()
