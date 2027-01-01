"""Independent devices, conductance errors, shape and derivative checks for round 29."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from . import ann_geometry as geo, ann_geometry_report as ref, ann_mixed as mix
from . import ann_mixed_report as prev, ann_shape as exp, single_device as single, train

NEW = ((10.8, .59), (13.2, .715), (16.8, .855), (19.2, .965))
SIZES = geo.ALL + mix.FRESH + NEW


def probes(profile):
    n = len(geo.points(profile)["test"])

    def random(seed, count, low, high):
        x = np.random.default_rng(seed).uniform(low, high, (count, 3))
        return np.column_stack((x, np.full(count, geo.data.T0)))

    return dict(volume=random(2901, n, 0., 3.3),
                near=random(2902, n//4, [2.6, 1.6, 0.], [3.3, 2., .1]),
                scan=geo.points(profile)["scan"])


def prepare(root, profile, workers):
    mix.prepare_tests(root, profile, workers)
    for key, pts in probes(profile).items():
        geo._prepare_dataset(exp.directory(root, profile)/(key+".npz"), NEW, pts, workers)


def size_meta(size):
    group = ("seen" if size in geo.TRAIN else "new4" if size in NEW else
             "old4" if size in mix.FRESH else "old16")
    return dict(group=group, w_um=size[0], l_um=size[1])


def data(root, profile):
    scan, tests = prev._data(root, profile)
    for key, pts in probes(profile).items():
        batch = geo._read_dataset(exp.directory(root, profile)/(key+".npz"), NEW, pts)
        if key == "scan":
            scan = {k: torch.cat((scan[k], batch[k])) for k in scan}
        else:
            tests.append((NEW, key, batch, ref._reference(batch)))
    return scan, tests


def crossings(net):
    """Locate first-layer zeros as a function of VG at W10 L0.55, VD=1.8 and VB=VS=0."""
    first = net.decoder.layers[0]
    w, b = first.weight.detach(), first.bias.detach()
    c = w.new_tensor(geo.conditions(geo.TRAIN[:1]))
    z = w.new_zeros(1, 4)
    origin = torch.cat((z, c, w.new_tensor([[1., -.9, -.9, 1.8**2]])), dim=-1)
    roots = -(origin @ w.T + b).flatten()/w[:, -3]
    roots = roots[(roots > 1e-4) & (roots < 3.3-1e-4)]
    out = dict(roots=len(roots))
    for key, h in (("jump_100uV_uS", 1.e-4), ("jump_nV_uS", 1.e-9)):
        if not len(roots):
            out[key] = ""
            continue
        x = torch.cat((roots-h, roots+h))
        v = torch.stack((x, x.new_full(x.shape, 1.8), x*0, x*0), -1)[None]
        _, j = net.decoder.stamp(z, c, v, x.new_full((1, len(x), 1), geo.data.T0))
        left, right = j[0, :, 1, 1].chunk(2)
        out[key] = float((left-right).abs().max()*1.e6)
    return out


def label(activation, case):
    return case if activation == "tanh" else "SELU-"+case


def summarize(rows):
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        grouped[row["model"], row["group"], row["split"]][row["seed"]].append(row)
    out = []
    for (model, group, split), seeds in grouped.items():
        rows = sum(seeds.values(), [])
        count = sum(r["points"] for r in rows)
        negative = sum(r["below_minus_1uS"] for r in rows)
        d = dict(model=model, group=group, split=split, seeds=len(seeds), sizes=len(rows)//len(seeds),
                 count=count, negative_1uS=negative, negative_pct=100*negative/count,
                 worst_uS=min(r["min_gds_uS"] for r in rows))
        for key in prev.METRICS:
            values = [[r[key] for r in rs if r[key] != ""] for rs in seeds.values()]
            d[key] = np.median([np.median(v) for v in values]) if all(values) else ""
        out.append(d)
    return out


def _verify_selected(net, val, sc, hist, ck):
    best = min(hist, key=lambda r: r["val"])
    score = geo.objective(net, val, sc, 1).item()
    np.testing.assert_allclose(score, best["val"], rtol=1e-8, atol=1e-13)
    np.testing.assert_allclose(geo.trace(net), ck["trace"][hist.index(best)], rtol=1e-7, atol=1e-12)
    return best["step"]


def _restore(root, profile, job, val, scales):
    ck = exp.check(root, profile, *job)
    net, sc, hist = single.restore(exp.checkpoint(root, profile, *job))
    for k, value in scales.items():
        if k in ("asinh", "delta") and exp.baseline(profile, *job[:2]):
            continue
        torch.testing.assert_close(value, sc[k], rtol=1e-10, atol=0.)
    return net, sc, hist, _verify_selected(net, val, sc, hist, ck)


def _score_curves(net, sc, run, best, tests, scan, target, scan_sizes, describe):
    """Use identical bias splits, per-device metrics and audits for architecture comparisons."""
    scores, checks, signals = [], [], []
    for sizes, split, batch, reference in tests:
        for i, size in enumerate(sizes):
            pred = ref._predict(net, ref._device(batch, i), sc)
            scores.append(dict(**run, **describe(size), split=split, best_step=best,
                               **ref.metrics(reference[i], pred)))
    for i, size in enumerate(scan_sizes):
        b = ref._device(scan, i)
        curve = ref._predict(net, b, sc)
        signals.append(curve)
        checks.append(dict(**run, **describe(size), **ref.assess.audit(net, b, curve)))
        for name, truth, pred in zip(ref.SCANS, np.split(target[i], 3), np.split(curve, 3)):
            scores.append(dict(**run, **describe(size), split=name, best_step=best,
                               **ref.metrics(truth, pred)))
    return scores, checks, signals


def _measure(root, profile, jobs):
    torch.set_num_threads(1)
    val = geo.read(root, profile, "val")
    tr = geo._read_dataset(exp.training_path(root, profile), geo.TRAIN, exp.points(profile))
    scales = dict(**geo.scales(tr), **exp.calibration(tr))
    scan, tests = data(root, profile)
    target, results = ref._reference(scan), {}
    for job in jobs:
        act, case, seed = job
        run = dict(model=label(act, case), seed=seed)
        print("Score", *job, flush=True)
        net, sc, hist, best = _restore(root, profile, job, val, scales)
        scores, checks, signals = _score_curves(net, sc, run, best, tests, scan, target, SIZES, size_meta)
        results[job] = (np.stack(signals), scores, [dict(**run, **r) for r in hist],
                        checks, dict(**run, **crossings(net)))
    return target, results


def _bend_rows(model, seed, target, pred, *, sizes=SIZES, describe=size_meta):
    rows = []
    for size, y, p in zip(sizes, target, pred, strict=True):
        actual, estimate = y[67:134], p[67:134]
        b = prev.bend(actual, estimate)
        err = (estimate[:, 6]-actual[:, 6])*1.e6
        rows.append(dict(model=model, seed=seed, **describe(size), **b,
                         end_rmse_uS=np.sqrt(np.mean(err[58:]**2)),
                         delta_rmse_uS=np.sqrt(np.mean(np.diff(err)**2))))
    return rows


def report_dir(root, profile, jobs):
    """Separate subset runs so the notebook never exports plots for stale cases."""
    models = list(dict.fromkeys(label(a, c) for a, c, s in jobs))
    standard = [label(a, c) for a, c, s in exp.jobs_for([21])]
    name = "report" if models == standard else "report_"+"_".join(models)
    return exp.directory(root, profile)/name


def evaluate(root, profile, jobs, workers):
    workers = min(workers, len(jobs))
    if workers == 1:
        target, results = _measure(root, profile, jobs)
    else:
        results = {}
        torch.set_num_threads(1)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_measure, root, profile, jobs[i::workers]) for i in range(workers)]
            for task in futures:
                target, block = task.result()
                results.update(block)
    folder = report_dir(root, profile, jobs)
    folder.mkdir(parents=True, exist_ok=True)
    scans, runs = {"V1.1": target}, defaultdict(list)
    tables = dict(scores=[], history=[], checks=[], jumps=[],
                  bends=_bend_rows("V1.1", 0, target, target))
    for job in jobs:
        act, case, seed = job
        model = label(act, case)
        signals, scores, history, checks, jump = results[job]
        scans[f"{model}_s{seed}"] = signals
        runs[model].append(signals)
        tables["scores"].extend(scores)
        tables["history"].extend(history)
        tables["checks"].extend(checks)
        tables["jumps"].append(jump)
        tables["bends"].extend(_bend_rows(model, seed, target, signals))
    medians = {"V1.1": target}
    for model, block in runs.items():
        medians[model] = np.median(block, axis=0)
        tables["bends"].extend(_bend_rows(model, "median", target, medians[model]))
    tables["summary"] = summarize(tables["scores"])
    for name, rows in tables.items():
        train.write_csv(folder/(name+".csv"), rows)
    np.savez_compressed(folder/"scans.npz", sizes=np.asarray(SIZES), names=ref.ev.NAMES,
                        biases=geo.points(profile)["scan"], **scans)
    from .ann_shape_plots import plot
    plot(folder, medians, tables)
    return folder
