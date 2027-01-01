"""Matched W/L holdouts, per-seed transfer curves and CPU inference cost."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter_ns

import numpy as np
import torch

from . import ann_capacity as exp, ann_geometry as geo, ann_geometry_report as ref
from . import ann_shape as shape, ann_shape_report as prev, single_device as single, train

NEW = ((11.9, .56), (13.4, .67), (16.1, .82), (18.65, .935))
SIZES = prev.SIZES + NEW


def probes(profile):
    n = len(geo.points(profile)["test"])

    def draw(seed, count, low, high):
        v = np.random.default_rng(seed).uniform(low, high, (count, 3))
        return np.column_stack((v, np.full(count, geo.data.T0)))

    return dict(volume=draw(3001, n, 0., 3.3),
                near=draw(3002, n//4, [2.6, 1.6, 0.], [3.3, 2., .1]),
                scan=geo.points(profile)["scan"])


def prepare(root, profile, workers):
    prev.prepare(root, profile, workers)
    for key, pts in probes(profile).items():
        geo._prepare_dataset(exp.directory(root, profile)/(key+".npz"), NEW, pts, workers)


def _data(root, profile):
    scan, tests = prev.data(root, profile)
    for key, pts in probes(profile).items():
        batch = geo._read_dataset(exp.directory(root, profile)/(key+".npz"), NEW, pts)
        if key == "scan":
            scan = {k: torch.cat((scan[k], batch[k])) for k in scan}
        else:
            tests.append((NEW, key, batch, ref._reference(batch)))
    return scan, tests


def size_meta(size):
    meta = prev.size_meta(size)
    if size in NEW:
        meta["group"] = "new4"
    elif size in prev.NEW:
        meta["group"] = "r29"
    return meta


def label(name, case):
    return name[0].upper()+"-"+case


def paired(scores):
    """Count strict reductions vs same-loss base or vs no-difference twin."""
    by_model = defaultdict(dict)
    for r in scores:
        key = (r["seed"], r["w_um"], r["l_um"], r["group"], r["split"])
        by_model[r["model"]][key] = r["gds_uS"]
    rows = []
    for model, values in by_model.items():
        network, case = model.split("-")
        comparisons = []
        if network != "B":
            comparisons.append("B-"+case)
        if case in ("P1", "F4", "F5", "F6"):
            twin = {"P1": "P0", "F4": "F1", "F5": "F2", "F6": "F3"}[case]
            comparisons.append(network+"-"+twin)
        if case.startswith("F"):
            comparisons.append(network+("-P0" if case in ("F1", "F2", "F3") else "-P1"))
        for control in comparisons:
            if control not in by_model:
                continue
            groups = defaultdict(list)
            for key, y in values.items():
                groups[key[-2:]].append(y-by_model[control][key])
            for (group, split), diff in groups.items():
                a = np.asarray(diff)
                rows.append(dict(model=model, control=control, group=group, split=split,
                                 pairs=len(a), wins=int((a < 0).sum()), ties=int((a == 0).sum()),
                                 median_delta_uS=np.median(a)))
    return rows


def _restore(root, profile, job, val, scales):
    ck = exp.check(root, profile, *job)
    net, sc, hist = single.restore(exp.checkpoint(root, profile, *job))
    for k, value in scales.items():
        torch.testing.assert_close(value, sc[k], rtol=1.e-10, atol=0.)
    return net, sc, hist, prev._verify_selected(net, val, sc, hist, ck)


def _charge(net, val):
    """Detect suppressed mobile or bulk charge even when the current fits well."""
    raw = []
    c = val["c"]
    with net.decoder.layers[-1].register_forward_hook(lambda m, args, y: raw.append(y.detach())):
        y, _ = net.decoder.stamp(c.new_zeros(len(c), 4), c, val["v"], val["temp"])
    ref_q = val["y"][..., 4:]
    err = torch.linalg.vector_norm(y[..., 4:]-ref_q)/torch.linalg.vector_norm(ref_q)
    mobile, bulk = raw[0][..., 1], raw[0][..., 2]
    return dict(val_q_pct=100*err.item(), mobile_min=mobile.min().item(), mobile_max=mobile.max().item(),
                bulk_min=bulk.min().item(), bulk_max=bulk.max().item())


def _measure(root, profile, jobs):
    torch.set_num_threads(1)
    val = geo.read(root, profile, "val")
    tr = geo._read_dataset(shape.training_path(root, profile), geo.TRAIN, shape.points(profile))
    scales = dict(**geo.scales(tr), **shape.calibration(tr))
    scan, tests = _data(root, profile)
    target, results = ref._reference(scan), {}
    for job in jobs:
        name, case, seed = job
        run = dict(model=label(name, case), seed=seed)
        print("Score", *job, flush=True)
        net, sc, hist, best = _restore(root, profile, job, val, scales)
        scores, checks, signals = prev._score_curves(
            net, sc, run, best, tests, scan, target, SIZES, size_meta)
        charge = dict(**run, best_step=best, **_charge(net, val))
        results[job] = np.stack(signals), scores, [dict(**run, **r) for r in hist], checks, charge
    return target, results


def _bends(model, seed, target, pred):
    return prev._bend_rows(model, seed, target, pred, sizes=SIZES, describe=size_meta)


def _time_us(call, args, repeats, calls):
    for _ in range(4):
        call(*args)
    times = []
    for _ in range(repeats):
        start = perf_counter_ns()
        for _ in range(calls):
            call(*args)
        times.append((perf_counter_ns()-start)/(1000*calls))
    return float(np.median(times))


@torch.no_grad()
def benchmark(root, profile, jobs):
    """Warm per-call medians, excluding tensor construction and weight loading."""
    torch.set_num_threads(1)
    rows = []
    repeats, calls = (7, 12) if profile == "pilot" else (2, 2)
    sample = geo.read(root, profile, "scan")
    idx = np.random.default_rng(3030).permutation(len(jobs))
    for i in idx:
        name, case, seed = jobs[i]
        net, _, _ = single.restore(exp.checkpoint(root, profile, name, case, seed))
        params = sum(p.numel() for p in net.parameters())
        c = sample["c"][:1]
        for count in (1, 64):
            sl = slice(67+48, 67+49) if count == 1 else slice(67, 131)
            args = c.new_zeros(1, 4), c, sample["v"][:1, sl], sample["temp"][:1, sl]
            latency = _time_us(net.decoder, args, repeats, calls)
            stamp = _time_us(net.decoder.stamp, args, repeats, calls)
            rows.append(dict(model=label(name, case), seed=seed, parameters=params,
                             points=count, repeats=repeats, calls=calls,
                             forward_us=latency, stamp_us=stamp))
    return rows


def report_dir(root, profile, jobs):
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
    tables = dict(scores=[], history=[], checks=[], charge=[], bends=list(_bends("V1.1", 0, target, target)))
    for job in jobs:
        name, case, seed = job
        model = label(name, case)
        signals, scores, history, checks, charge = results[job]
        scans[f"{model}_s{seed}"] = signals
        runs[model].append(signals)
        tables["scores"].extend(scores)
        tables["history"].extend(history)
        tables["checks"].extend(checks)
        tables["charge"].append(charge)
        tables["bends"].extend(_bends(model, seed, target, signals))
    medians = {"V1.1": target}
    for model, block in runs.items():
        medians[model] = np.median(block, axis=0)
        tables["bends"].extend(_bends(model, "median", target, medians[model]))
    tables["summary"] = prev.summarize(tables["scores"])
    tables["pairs"] = paired(tables["scores"])
    tables["timing"] = benchmark(root, profile, jobs)
    for name, rows in tables.items():
        if rows:
            train.write_csv(folder/(name+".csv"), rows)
    np.savez_compressed(folder/"scans.npz", sizes=np.asarray(SIZES), names=ref.ev.NAMES,
                        biases=geo.points(profile)["scan"], **scans)
    from .ann_capacity_plots import plot
    plot(folder, medians, tables)
    return folder
