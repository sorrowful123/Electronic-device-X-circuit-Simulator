"""Volume 5. Isolate nonlinear depletion from the effect of refitting."""
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import compare, reference as ref, study


PSI_REF = .9  # V, volume 2 worked example. A fixed hypothesis, not a fitted eighth parameter.
LENGTHS = (5e-6, 1e-6, .5e-6)
BULKS = (0., -.5, -1., -2., -3.3)
GATES = (.3, 1.2, 2., 3.3)
RESISTANCES = (1e3, 1e4, 1e5)
VDD = 3.3
TOL = 1e-9  # V, residual scaled by R


def load_line(fit):
    """Single common-source NMOS with resistive load, two starting points.

    This is a scalar DC diagnostic. Use Newton on Vd + R Id - VDD,
    bisecting the sign bracket when the step would leave it.
    """
    vb, vg, r, initial = np.meshgrid(BULKS, GATES, RESISTANCES, (0., VDD), indexing="ij")
    results, steps = [], []
    for length in LENGTHS:
        s = ref.Sweep("load", length, "vd", 0.)
        v = initial.copy()
        low, high = np.zeros_like(v), np.full_like(v, VDD)
        count = np.zeros_like(v, dtype=int)
        for _ in range(41):
            y = study.predict(s, dict(vg=vg, vd=v, vb=vb), fit["params"],
                              psi_ref=fit.get("psi_ref_V"))
            residual = (v-VDD) + r*y["id"]
            jac = 1 + r*y["gds"]
            if not np.isfinite(residual).all() or not np.isfinite(jac).all():
                raise ArithmeticError("Nonfinite load-line evaluation")
            active = np.abs(residual) > TOL
            if not active.any():
                break
            low = np.where(residual < 0, v, low)
            high = np.where(residual > 0, v, high)
            trial = v - residual/np.where(jac != 0, jac, 1.)
            # In cutoff, VDD can be the nearest representable solution.
            # Accept a step onto a rail, but never a no-op at nonzero residual.
            inside = (trial >= low) & (trial <= high) & (trial != v) & (jac != 0)
            v = np.where(active, np.where(inside, trial, (low+high)/2), v)
            count += active
        else:
            raise ArithmeticError("Load-line iteration limit exceeded")
        results.append(v)
        steps.append(count)
    return np.array(results), np.array(steps)


def _scores(p, y, weak):
    scores = {}
    for key in ("id", "gm", "gmb", "gds"):
        scores[key+"_nrmse"] = compare.rms(y[key]-p[key])/compare.rms(p[key])
    if weak.any():
        scores["weak_rmse_dec"] = compare.rms(np.log10(y["id"][weak]/p["id"][weak]))
    return scores


def _summary(curves, labels):
    out = {"count": len(curves)}
    for key in ("id_nrmse", "gm_nrmse", "gmb_nrmse", "gds_nrmse", "weak_rmse_dec"):
        valid = [p for p in curves if key in p["b"]]
        out[key] = {
            "count": len(valid),
            "median": {k: float(np.median([p[k][key] for p in valid])) for k in labels},
            "c_lower_than_b": sum(p["c"][key] < p["b"][key] for p in valid),
        }
    return out


def export(out, version, data, fits):
    """Use only the BSIM3 current to define a common low-current window."""
    from . import figures
    out.mkdir(parents=True, exist_ok=True)
    psi = fits["c"]["psi_ref_V"]
    variants = {"b": (fits["b"], None), "frozen": (fits["b"], psi), "c": (fits["c"], psi)}
    info = {
        "engine": version, "bsim3": "3.3.0", "T_K": ref.TEMP,
        "card_sha256": sha256(Path(ref.__file__).with_name("demo.mod").read_bytes()).hexdigest(),
        "fits": {k: fits[k] for k in ("b", "c")},
        "frozen": "B parameters with C reference potential",
        "weak_id_times_L_over_W_A": [1e-12, 1e-9],
        "curves": {},
    }
    groups = {"grounded": [], "reverse": [], "new_reverse": []}
    panels = {}
    with (out/"curves.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        units = dict(study.UNITS, gmb="S")
        writer.writerow(["curve", "role", "weak", "W_m", "L_m", "VG_V", "VD_V", "VS_V", "VB_V"]
                        + [f"{name}_{k}_{unit}" for name in ("bsim", *variants)
                           for k, unit in units.items()])
        for s in study.SWEEPS + ref.BODY_EXTRA:
            p = data[s.name]
            cases = {k: study.predict(s, p, fit["params"], psi_ref=potential)
                     for k, (fit, potential) in variants.items()}
            use = study.training_mask(s, p)
            scaled = p["id"]*s.length/ref.WIDTH
            weak = (s.axis == "vg") & (scaled >= 1e-12) & (scaled <= 1e-9)
            role = "calibration" if s.name in study.TRAIN else "validation"
            result = info["curves"][s.name] = {
                "role": role, "L_m": s.length, "VB_V": s.vb, "weak_count": int(weak.sum()),
                **{k: _scores(p, y, weak) for k, y in cases.items()},
            }
            if role == "validation":
                groups["reverse" if s.vb else "grounded"].append(result)
                if s in ref.BODY_EXTRA:
                    groups["new_reverse"].append(result)
            series = {"bsim": p, **cases}
            if s.axis == "vg" and s.fixed == .05:
                panels[s.length, s.vb] = series
            for i in range(len(use)):
                tag = ("fit" if use[i] else "same_curve") if role == "calibration" else role
                writer.writerow([s.name, tag, int(weak[i]), ref.WIDTH, s.length,
                                 p["vg"][i], p["vd"][i], 0., p["vb"][i]]
                                + [y[k][i] for y in series.values() for k in units])
    info["groups"] = {k: _summary(group, variants) for k, group in groups.items()}
    load = info["load"] = dict(length_m=LENGTHS, vb_V=BULKS, vg_V=GATES, resistance_ohm=RESISTANCES,
                               starts_V=[0., VDD], vdd_V=VDD, tolerance_V=TOL)
    for key in ("b", "c"):
        v, count = load_line(fits[key])
        load[key] = dict(converged=count.size, median_steps=float(np.median(count)),
                         max_steps=int(count.max()),
                         max_difference_V=float(np.max(abs(v[..., 0]-v[..., 1]))))
    figures.draw_body(out, panels)
    (out/"metrics.json").write_text(json.dumps(info, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    return info
