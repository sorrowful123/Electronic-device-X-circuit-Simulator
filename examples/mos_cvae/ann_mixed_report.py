"""Matched sampling comparisons. Select only on the original nine-size validation set."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import torch

from . import ann_geometry as geo, ann_geometry_report as ref, ann_mixed as mix
from . import single_device as single, train

SAMPLERS = {"random": geo, "mixed": mix}
SIZES = geo.ALL+mix.FRESH
METRICS = ("id_pct", "gm_pct", "gds_pct", "gmb_pct", "q_pct", "cap_pct",
           "id_uA", "gm_uS", "gds_uS", "gmb_uS", "small_gds_uS")


def size_meta(size):
    group = "fresh" if size in mix.FRESH else ("seen" if size in geo.TRAIN else "unseen")
    return dict(w_um=size[0], l_um=size[1], group=group)


def bend(teacher, pred):
    """Three signed samples, plus error over the full and high-gate 1.8 V transfer."""
    if pred.shape != (67, 25) or teacher.shape != pred.shape:
        raise ValueError("Need the 67-point transfer with 25 electrical quantities")
    g, true = pred[:, 6]*1.e6, teacher[:, 6]*1.e6
    fall, rebound = g[58]-g[64], g[66]-g[64]
    diff = g-true
    return dict(at290_uS=g[58], at320_uS=g[64], at330_uS=g[66], fall_uS=fall,
                rebound_uS=rebound, fall_error_uS=abs(fall-(true[58]-true[64])),
                matched=int(fall > 0. and rebound > 0.), rmse_uS=np.sqrt(np.mean(diff**2)),
                tail_rmse_uS=np.sqrt(np.mean(diff[48:]**2)))


def summarize(scores):
    """As in round 27, aggregate within seed first. Pool counts across all predictions."""
    grouped = defaultdict(lambda: defaultdict(list))
    for row in scores:
        grouped[row["sampling"], row["weight"], row["group"], row["split"]][row["seed"]].append(row)
    out = []
    for (sampling, weight, group, split), seeds in grouped.items():
        rows = sum(seeds.values(), [])
        count = sum(r["points"] for r in rows)
        neg = sum(r["below_minus_1uS"] for r in rows)
        d = dict(sampling=sampling, weight=weight, group=group, split=split,
                 sizes=len(rows)//len(seeds), count=count, negative_1uS=neg, negative_pct=100.*neg/count,
                 worst_uS=min(r["min_gds_uS"] for r in rows))
        for k in METRICS:
            values = [[r[k] for r in rs if r[k] != ""] for rs in seeds.values()]
            d[k] = np.median([np.median(v) for v in values]) if all(values) else ""
        out.append(d)
    return out


def pairs(scores):
    """A win means strictly lower RMSE for the same size, seed, weight and test split."""
    grouped = defaultdict(dict)
    for r in scores:
        key = tuple(r[k] for k in ("weight", "group", "split", "seed", "w_um", "l_um"))
        if r["sampling"] in grouped[key]:
            raise ValueError(f"Duplicate score {key}")
        grouped[key][r["sampling"]] = r
    out = {}
    fields = ("gds_uS", "id_pct", "gm_pct", "cap_pct")
    for (weight, group, split, *_), pair in grouped.items():
        if set(pair) != set(SAMPLERS):
            raise ValueError("Missing paired score")
        counts = out.setdefault((weight, group, split), dict(
            weight=weight, group=group, split=split, pairs=0, **{k+"_wins": 0 for k in fields}))
        counts["pairs"] += 1
        for k in fields:
            counts[k+"_wins"] += int(pair["mixed"][k] < pair["random"][k])
    return list(out.values())


def _tables(scans, seeds):
    """Report individual runs and differences of pointwise medians separately."""
    medians = {("V1.1", 0): scans["V1.1", 0, 0]}
    for method, w in product(SAMPLERS, geo.WEIGHTS):
        medians[method, w] = np.median([scans[method, w, seed] for seed in seeds], axis=0)
    curves, bends = [], []
    for i, size in enumerate(SIZES):
        meta = size_meta(size)
        teacher = medians["V1.1", 0][i, 67:134]
        for (name, w, seed), pred in scans.items():
            bends.append(dict(sampling=name, weight=w, seed=seed, **meta,
                              **bend(teacher, pred[i, 67:134])))
        for (name, w), pred in medians.items():
            if w:
                bends.append(dict(sampling=name, weight=w, seed="median", **meta,
                                  **bend(teacher, pred[i, 67:134])))
        for j in range(67):
            row = dict(**meta, vg_V=j*.05, ref_uS=teacher[j, 6]*1.e6)
            for m, w in product(SAMPLERS, geo.WEIGHTS):
                key = f"{m}_w{w}"
                row[key+"_uS"] = medians[m, w][i, j+67, 6]*1.e6
                for seed in seeds:
                    row[key+f"_s{seed}_uS"] = scans[m, w, seed][i, j+67, 6]*1.e6
            curves.append(row)
    return medians, curves, bends


def _data(root, profile):
    folder = mix.directory(root, profile)
    scan = geo.read(root, profile, "scan")
    new = {name: geo._read_dataset(folder/(name+".npz"), mix.FRESH, pts)
           for name, pts in mix.probes(profile).items()}
    extra = new.pop("scan")
    combined = {k: torch.cat((scan[k], extra[k])) for k in scan}
    tests = [(geo.ALL, "volume", geo.read(root, profile, "test"))]
    tests.extend((mix.FRESH, name, b) for name, b in new.items())
    return combined, [(sizes, name, b, ref._reference(b)) for sizes, name, b in tests]


def _restore(module, root, profile, weight, seed, val, scales):
    ck = module.check(root, profile, weight, seed)
    net, sc, hist = single.restore(module.checkpoint(root, profile, weight, seed))
    for key in scales:
        torch.testing.assert_close(sc[key], scales[key], rtol=1.e-11, atol=0.)
    best = min(hist, key=lambda row: row["val"])
    objective = geo.objective(net, val, sc, 1).item()
    np.testing.assert_allclose(objective, best["val"], rtol=1.e-8, atol=1.e-13)
    np.testing.assert_allclose(geo.trace(net), ck["trace"][hist.index(best)], rtol=1.e-7, atol=1.e-12)
    return net, sc, hist, best["step"]


def _measure(root, profile, jobs):
    torch.set_num_threads(1)
    val = geo.read(root, profile, "val")
    scales = geo.scales(geo.read(root, profile, "train"))
    scan, tests = _data(root, profile)
    target = ref._reference(scan)
    results = {}
    for method, weight, seed in jobs:
        scores, history, checks = [], [], []
        print("Score", method, weight, seed, flush=True)
        net, sc, hist, step = _restore(SAMPLERS[method], root, profile, weight, seed, val, scales)
        run = dict(sampling=method, weight=weight, seed=seed)
        history.extend(dict(**run, **row) for row in hist)
        for sizes, split, batch, teacher in tests:
            for i, size in enumerate(sizes):
                pred = ref._predict(net, ref._device(batch, i), sc)
                scores.append(dict(**run, **size_meta(size), split=split, best_step=step,
                                   **ref.metrics(teacher[i], pred)))
        signals = []
        for i, size in enumerate(SIZES):
            b = ref._device(scan, i)
            curve = ref._predict(net, b, sc)
            signals.append(curve)
            checks.append(dict(**run, **size_meta(size), **ref.assess.audit(net, b, curve)))
            for name, actual, predicted in zip(ref.SCANS, np.split(target[i], 3), np.split(curve, 3)):
                scores.append(dict(**run, **size_meta(size), split=name, best_step=step,
                                   **ref.metrics(actual, predicted)))
        results[method, weight, seed] = (np.stack(signals), scores, history, checks)
    return target, results


def evaluate(root, profile, seeds, workers=1):
    """Score in isolated CPU workers. Always write results in the same experiment order."""
    jobs = list(product(SAMPLERS, geo.WEIGHTS, seeds))
    workers = min(workers, len(jobs))
    if workers == 1:
        target, results = _measure(root, profile, jobs)
    else:
        results = {}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            tasks = [pool.submit(_measure, root, profile, jobs[i::workers]) for i in range(workers)]
            for task in tasks:
                target, block = task.result()
                results.update(block)
    folder = mix.directory(root, profile)/"report"
    folder.mkdir(parents=True, exist_ok=True)
    scans = {("V1.1", 0, 0): target}
    scores, history, checks = [], [], []
    for key in jobs:
        signals, rows, hist, audit = results[key]
        scans[key] = signals
        scores.extend(rows)
        history.extend(hist)
        checks.extend(audit)
    medians, curves, bends = _tables(scans, seeds)
    tables = dict(summary=summarize(scores), pairs=pairs(scores), scores=scores, bends=bends,
                  history=history, checks=checks, curves=curves)
    for name, rows in tables.items():
        train.write_csv(folder/(name+".csv"), rows)
    np.savez_compressed(folder/"scans.npz", sizes=np.asarray(SIZES), names=ref.ev.NAMES,
                        biases=geo.points(profile)["scan"],
                        **{f"{m}_w{w}_s{s}": v for (m, w, s), v in scans.items()})
    from .ann_mixed_plots import plot
    plot(folder, profile, medians, tables, seeds)
    from . import ann_mixed_neighbors
    ann_mixed_neighbors.evaluate(root, profile, seeds, folder)
    return folder
