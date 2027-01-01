"""Score each geometry first. No geometry from the interpolation set selects a model."""
from collections import defaultdict
import numpy as np
import torch

from . import ann_coverage_report as assess, ann_geometry as geo, evaluate as ev
from . import single_device as single, single_report, train

GROUPS = ("seen", "new_w", "new_l", "new_both", "unseen")
SCANS = ("VD0.7", "VD1.8", "VG2.5")
CHANNELS = {0: "id_uA", 1: "qg_fC", 5: "gm_uS", 6: "gds_uS", 7: "gmb_uS", 9: "cgg_fF"}


def metrics(ref, pred):
    result = assess.scores(ref, pred)
    result.update(assess.detail(ref, pred))
    return result


def summary(rows):
    """Give each geometry one vote per seed, then take the median across seeds. Pool counts."""
    out = []
    for weight in geo.WEIGHTS:
        for group in GROUPS:
            by_seed = defaultdict(list)
            for row in rows:
                if row["weight"] == weight and (row["group"] == group or
                                                (group == "unseen" and row["group"] != "seen")):
                    by_seed[row["seed"]].append(row)
            selected = sum(by_seed.values(), [])
            count = sum(r["points"] for r in selected)
            neg = sum(r["below_minus_1uS"] for r in selected)
            result = dict(weight=weight, group=group, sizes=len(selected)//len(by_seed),
                          count=count, negative_1uS=neg, negative_pct=100.*neg/count)
            for key in ("id_pct", "gm_pct", "gds_pct", "gmb_pct", "q_pct", "cap_pct",
                        "id_uA", "gm_uS", "gds_uS", "gmb_uS", "small_gds_uS"):
                vals = [[r[key] for r in part if r[key] != ""] for part in by_seed.values()]
                result[key] = np.median([np.median(v) for v in vals]) if all(vals) else ""
            out.append(result)
    return out


def turn(signals):
    """The 67-point 1.8 V transfer scan starts after the 0.7 V scan."""
    g = signals[67:134, 6]
    return dict(peak_V=.05*np.argmax(g), peak_uS=1.e6*g.max(), at290_uS=1.e6*g[58],
                at320_uS=1.e6*g[64], at330_uS=1.e6*g[66], fall_uS=1.e6*(g[58]-g[64]),
                rebound_uS=1.e6*(g[66]-g[64]))


def _device(batch, i):
    return {k: v[i:i+1] for k, v in batch.items()}


def _reference(batch):
    return ev.components(batch["y"].numpy(), batch["j"].numpy())


def _predict(net, batch, sc):
    return ev.components(*single_report.predict(net, batch, sc))[0]


def _geometry(size):
    return dict(w_um=size[0], l_um=size[1], group=geo.group(*size))


def _curves(scans):
    points = geo.points("pilot")["scan"]
    for (weight, seed), signals in scans.items():
        for size, pred in zip(geo.ALL, signals):
            for k, (vg, vd, _, _) in enumerate(points):
                row = dict(weight=weight, seed=seed, **_geometry(size), sweep=SCANS[k//67],
                           vg_V=vg, vd_V=vd)
                for j, name in CHANNELS.items():
                    row[name] = pred[k, j]*(1.e15 if j in (1, 9) else 1.e6)
                yield row


def evaluate(root, profile, seeds):
    torch.set_num_threads(1)
    folder = geo.directory(root, profile)/"report"
    folder.mkdir(exist_ok=True, parents=True)
    val, test, scan = [geo.read(root, profile, key) for key in ("val", "test", "scan")]
    ref, target = _reference(test), _reference(scan)
    scans = {(0, 0): target}
    history, scores, checks, turns, traces = [], [], [], [], []
    for size, y in zip(geo.ALL, target):
        turns.append(dict(weight=0, seed=0, **_geometry(size), **turn(y)))
    for weight in geo.WEIGHTS:
        for seed in seeds:
            run = dict(weight=weight, seed=seed)
            ck = geo.check(root, profile, weight, seed)
            net, sc, hist = single.restore(geo.checkpoint(root, profile, weight, seed))
            best = min(hist, key=lambda h: h["val"])
            actual = geo.objective(net, val, sc, 1)
            np.testing.assert_allclose(actual.item(), best["val"], rtol=1.e-8, atol=1.e-13)
            history.extend(dict(**run, **h) for h in hist)
            for h, values in zip(hist, ck["trace"]):
                traces.append(dict(**run, step=h["step"], **{
                    f"gds_{k*50}mV_uS": 1.e6*y for k, y in enumerate(values.tolist())}))
            predictions = []
            for i, size in enumerate(geo.ALL):
                meta = dict(**run, **_geometry(size))
                pred = _predict(net, _device(test, i), sc)
                scores.append(dict(**meta, best_step=best["step"], **metrics(ref[i], pred)))
                b = _device(scan, i)
                curve = _predict(net, b, sc)
                predictions.append(curve)
                checks.append(dict(**meta, **assess.audit(net, b, curve)))
                diff = (curve-target[i])[67:134, 6]
                turns.append(dict(**meta, **turn(curve), rmse_uS=1.e6*np.mean(diff**2)**.5))
                if i == 0:
                    np.testing.assert_allclose(curve[67:134, 6], ck["trace"][hist.index(best)],
                                               rtol=1.e-7, atol=1.e-12)
            scans[weight, seed] = np.stack(predictions)
    for row in turns:
        row.setdefault("rmse_uS", 0.)
    tables = dict(history=history, scores=scores, summary=summary(scores), checks=checks,
                  turns=turns, snapshots=traces, curves=list(_curves(scans)))
    for name, rows in tables.items():
        train.write_csv(folder/(name+".csv"), rows)
    from .ann_geometry_plots import plot
    plot(folder, scans, tables, seeds)
    return folder
