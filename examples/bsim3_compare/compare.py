"""One-curve calibration and out-of-sample comparison. See docs/bsim3-comparison.md."""
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from . import model, reference as ref

# Use the oxide permittivity and k/e of the BSIM3v3.3 source (b3set.c, b3temp.c).
COX = 3.453133e-11 / ref.TOX
UT = 8.617087e-5 * ref.TEMP
FLOOR = 1e-15


def predict(p, length, params):
    return model.evaluate(p["vg"], p["vd"], p["vb"], ut=UT, cox=COX, width=ref.WIDTH,
                          length=length, **params)


def training_mask(vg):
    # Reserve intersections with output sweeps. The remaining long_low points
    # still belong to the same curve, so they are not counted as held-out curves.
    return (vg >= .1) & (vg <= 1.2) & (vg != .6) & (vg != 1.2)


def fit(low):
    """Fit only VR, n and effective mobility to low-drain, long-channel log ID."""
    use = training_mask(low["vg"])
    bias = {k: low[k][use] for k in ("vg", "vd", "vb")}
    measured = low["id"][use]
    if not np.all(np.isfinite(measured) & (measured > FLOOR)):
        raise ValueError("Invalid calibration current")

    def residual(x):
        params = dict(vr=x[0], n=x[1], mu=x[2])
        current = predict(bias, 5e-6, params)["id"]
        return np.log10(current) - np.log10(measured)

    result = least_squares(residual, [.7, 1.3, .05], bounds=([0, 1, .001], [2, 3, .2]),
                           xtol=1e-12, gtol=1e-12, ftol=1e-12)
    if not result.success or np.any(result.active_mask):
        raise RuntimeError(f"Calibration failed or limited by bounds: {result.message}")
    return dict(zip(("vr", "n", "mu"), result.x.tolist()))


def rms(x):
    return float(np.sqrt(np.mean(x*x)))


def partition_resolved(p):
    """Conservative roundoff/sign screen before forming QD/Qch for this NMOS."""
    floor = 100 * np.finfo(float).eps * (abs(p["qg"]) + abs(p["qb"]))
    return (p["qch"] < -floor) & (p["qch"] < p["qd"]) & (p["qd"] < 0)


def metrics(s, p, m):
    result = {}
    if s.axis == "vg":
        low = (p["vg"] >= .1) & (p["vg"] <= .5)
        valid = low & (np.minimum(m["id"], p["id"]) >= FLOOR)
        log = np.log10(m["id"][valid]/p["id"][valid])
        result["low_log_rmse_dec"] = rms(log) if log.size else None
        result["low_excluded"] = int(low.sum() - valid.sum())
        high = p["vg"] >= 1.5
        result["high_id_nrmse"] = rms(m["id"][high]-p["id"][high])/rms(p["id"][high])
    else:
        result["at_zero_abs_A"] = abs(float(m["id"][0]-p["id"][0]))

    for key, unit in (("id", "A"), ("gm", "S"), ("gds", "S"), ("cgg", "F"),
                      ("cgd", "F"), ("cdg", "F"), ("qch", "C"), ("qd", "C")):
        result[f"{key}_rmse_{unit}"] = rms(m[key]-p[key])
    return result


COLUMNS = {"id": "A", "gm": "S", "gds": "S", "cgg": "F", "cgd": "F", "cdg": "F",
           "qch": "C", "qd": "C"}


def write_results(out, version, data):
    params = fit(data["long_low"])
    info = {
        "engine": version, "bsim3": "3.3.0", "T_K": ref.TEMP,
        "card_sha256": sha256(Path(ref.__file__).with_name("demo.mod").read_bytes()).hexdigest(),
        "Cox_F_per_m2": COX, "Ut_V": UT, "log_floor_A": FLOOR,
        "fit": params, "curves": {},
    }
    predictions = {}
    out.mkdir(exist_ok=True, parents=True)
    with (out/"curves.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        fields = [f"{k}_{unit}" for k, unit in COLUMNS.items()] + ["gm_id_per_V"]
        writer.writerow(["curve", "role", "capmod", "W_m", "L_m", "VG_V", "VD_V", "VS_V",
                         "VB_V", "bsim_partition_resolved"] + [prefix+"_"+k for prefix in ("bsim", "candidate") for k in fields])
        for s in ref.SWEEPS:
            p = data[s.name]
            m = predictions[s.name] = predict(p, s.length, params)
            scores = metrics(s, p, m)
            resolved = partition_resolved(p)
            scores["partition_excluded"] = int((~resolved).sum())
            role = "diagnostic" if s.control else "validation"
            roles = np.full(len(p["id"]), role, dtype="U12")
            if s.name == "long_low":
                use = training_mask(p["vg"])
                roles[:] = "same_curve"
                roles[use] = "fit"
                scores["fit_log_rmse_dec"] = rms(np.log10(m["id"][use]/p["id"][use]))
                scores["fit_count"] = int(use.sum())
                role = "calibration"
            info["curves"][s.name] = dict(role=role, **scores)
            for i, label in enumerate(roles):
                row = [s.name, label, s.capmod, ref.WIDTH, s.length,
                       p["vg"][i], p["vd"][i], 0., p["vb"][i], int(resolved[i])]
                for v in (p, m):
                    row.extend(v[k][i] for k in COLUMNS)
                    row.append(v["gm"][i]/v["id"][i] if p["vd"][i] and v["id"][i] else "")
                writer.writerow(row)
    (out/"metrics.json").write_text(json.dumps(info, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    return info, predictions
