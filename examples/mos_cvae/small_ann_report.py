"""Independent bias sweeps, test devices and held-out nominal width/length pairs."""
from collections import defaultdict

import numpy as np
import torch

from . import curve_dense_report as metrics, curve_results as cr, curve_vae as cv
from . import small_ann as exp, train


def size_groups():
    parts = {"seen": [], "new_w": [], "new_l": [], "new_both": [], "fresh": []}
    for i, (w, length) in enumerate(exp.SIZES):
        if (w, length) in exp.NEW:
            name = "fresh"
        elif (w, length) in exp.TRAIN:
            name = "seen"
        elif w in (10., 15., 20.):
            name = "new_l"
        elif length in (.55, .75, 1.):
            name = "new_w"
        else:
            name = "new_both"
        parts[name].append(i)
    parts["unseen"] = list(range(len(exp.TRAIN), len(exp.SIZES)))
    return parts


def _response(net, v, c):
    v = torch.as_tensor(v, dtype=torch.float64)
    if v.ndim == 2:
        v = v.expand(len(c), -1, -1)
    z = c[:, None].expand(-1, v.shape[1], -1)
    # Chunk by device so a wide ANN fits on CPU even over all training points.
    return torch.cat([cv.response(net, x, y) for x, y in zip(v.split(8), z.split(8))]).numpy()


def _audit(net, ck, batches):
    (v, c, y, slope), val = batches
    scale = slope.square().mean().sqrt()
    best = min(ck["history"], key=lambda row: row["val"])
    np.testing.assert_allclose(ck["scale_S"], scale.item(), rtol=1.e-10)
    score = exp.validation(net, val, scale).item()
    np.testing.assert_allclose(score, best["val"], rtol=1.e-7, atol=1.e-13)
    pred = _response(net, v, c)
    err = pred[..., 2]-slope.numpy()
    current = (v[:, 1]*10.**y).numpy()
    id_pct = 100*np.sqrt(np.mean((pred[..., 0]-current)**2))/abs(current).max()
    return dict(parameters=sum(p.numel() for p in net.parameters()), selected=best["step"],
                val=score, scale_S=scale.item(), train_id_pct=id_pct,
                train_gds_uS=np.sqrt(np.mean(err**2))*1.e6, **cr.audit(net, c))


def _test(root, profile, task, samples, seed):
    if task == "device":
        raw, _ = samples
        ck, _ = exp.gd.frozen_codes(root, profile, seed, raw, "cpu")
        code = cr.identify(ck, raw)[0]
        random = exp.device_test(root, profile, 1)
        extra = exp.device_extra(root, profile, raw["test_card"], 1)
        return (code, {"device": list(range(len(code)))},
                {"probe": (cv.grid("probe"), raw["test_probe"]),
                 "random": (random[..., :2], random[..., 2:]),
                 "extra6": (cv.grid("extra"), extra),
                 "observed": (cv.grid("obs"), raw["test_obs"])})
    code = torch.from_numpy(exp.conditions(exp.SIZES))
    grids = exp.grids(profile)
    held = exp.size_split(root, profile, "held8", exp.SIZES[len(exp.TRAIN):], grids["train"], 1)
    tests = {k: (grids[k], samples[k]) for k in ("probe", "random")}
    tests["grid8"] = grids["train"], np.concatenate((samples["train"], held))
    return code, size_groups(), tests


def _splits(kind, ref, pred):
    yield kind, ref, pred
    if kind == "probe":
        yield from zip(cv.SWEEPS, np.split(ref, 4, axis=1), np.split(pred, 4, axis=1))
    elif kind == "random":
        small = (ref[..., 2] >= 1.e-6) & (ref[..., 2] < 50.e-6)
        if small.any():
            yield "small", ref[small], pred[small]


def _bend(signal):
    g = signal[67:134, 2]*1.e6
    return g[58]-g[64], g[66]-g[64]


def _turns(task, arm, seed, ref, pred):
    for i, (actual, estimate) in enumerate(zip(ref, pred, strict=True)):
        a, b = _bend(actual)
        x, y = _bend(estimate)
        w, length = exp.SIZES[i] if task == "size" else (10., .55)
        yield dict(task=task, arm=arm, seed=seed, index=i, w_um=w, l_um=length,
                   ref_fall_uS=a, ref_rise_uS=b, fall_uS=x, rise_uS=y,
                   ref_turn=int(a > 0 and b > 0), turn=int(x > 0 and y > 0))


def _summary(rows):
    by_group = defaultdict(list)
    for row in rows:
        by_group[row["group"]].append(row)
    return [dict(group=k, **r) for k, group in by_group.items() for r in metrics.aggregate(group)]


def evaluate(root, profile, tasks, seeds, datasets):
    folder = exp.directory(root, profile)/("report" if len(tasks) == 2 else "report_"+tasks[0])
    folder.mkdir(parents=True, exist_ok=True)
    out = dict(scores=[], checks=[], history=[], bends=[], individual=[])
    signals = dict(bias=cv.grid("probe"), sizes=np.asarray(exp.SIZES))
    for task in tasks:
        for seed in seeds:
            code, groups, tests = _test(root, profile, task, datasets[task], seed)
            batches = exp.batches(root, profile, task, seed, datasets[task], "cpu")
            for arm in exp.ARMS:
                meta = dict(task=task, seed=seed, arm=arm)
                net, ck = exp.restore(root, profile, task, arm, seed)
                audit = _audit(net, ck, batches)
                out["history"].extend(dict(**meta, **h) for h in ck["history"])
                for kind, (v, truth) in tests.items():
                    pred = _response(net, v, code)
                    if kind == "probe":
                        signals[task+"_ref"] = truth
                        signals[f"{task}_{arm}_{seed}"] = pred
                        zero = np.max(abs(pred[:, v[:, 1] == 0, 0]))
                        if zero != 0:
                            raise ArithmeticError("Expected zero current at VDS = 0")
                        r2 = cr.scores(pred, truth)["variation_r2"] if task == "device" else ""
                        out["checks"].append(dict(**meta, **audit, zero_A=zero, variation_r2=r2))
                        out["bends"].extend(_turns(task, arm, seed, truth, pred))
                    for group, ix in groups.items():
                        for sweep, a, b in _splits(kind, truth[ix], pred[ix]):
                            out["scores"].append(dict(**meta, group=group, sweep=sweep,
                                                      **metrics.metrics(b, a)))
                    for sweep, a, b in _splits(kind, truth, pred):
                        if sweep == "small":
                            continue
                        for i, (target, estimate) in enumerate(zip(a, b, strict=True)):
                            w, length = exp.SIZES[i] if task == "size" else (10., .55)
                            out["individual"].append(dict(**meta, index=i, w_um=w, l_um=length,
                                                          sweep=sweep, **metrics.metrics(estimate, target)))
        for arm in exp.ARMS:
            med = np.median([signals[f"{task}_{arm}_{seed}"] for seed in seeds], axis=0)
            out["bends"].extend(_turns(task, arm, "median", signals[task+"_ref"], med))
    out["summary"] = _summary(out["scores"])
    for k, rows in out.items():
        train.write_csv(folder/(k+".csv"), rows)
    np.savez_compressed(folder/"signals.npz", **signals)
    from .small_ann_plots import plot
    plot(folder, tasks, seeds, out, signals)
    return folder
