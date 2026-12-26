"""Matched DC comparison of volume 2 equations (67) and (102–105)."""
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from . import compare, model, reference as ref

SWEEPS = tuple(s for s in ref.SWEEPS + ref.DC_EXTRA if not s.control)
TRAIN = ("long_low", "long_18", "long_out20", "short_low", "short_18", "short_out20")
# initial, lower and upper bounds (SI). Keep delta and Vk fixed as in vol. 2.
BOUNDS = {
    "vr": (.7, 0., 2.), "n": (1.3, 1., 3.), "mu": (.05, .001, .2),
    "eta": (.04, 0., .2), "lam": (.06, 0., .5), "theta": (.25, 0., 3.),
    "vsat": (1e5, 1e4, 1e6),
}


def training_mask(s, p):
    """Keep whole curves for validation, and remove crossings from calibration."""
    if s.name not in TRAIN:
        return np.zeros_like(p[s.axis], dtype=bool)
    if s.axis == "vg":
        return (p["vg"] >= .1) & ~np.isin(p["vg"], [.6, 1.2, 3.3])
    # .05 and 1.8 V are already in the training transfers. 3.3 V is held out.
    return ~np.isin(p["vd"], [0., .05, 1.8, 3.3])


def slope_mask(s, p):
    return (s.axis == "vd") & (p["vd"] > 1.8)


def local_lambda(params, length):
    # Hypothesis for this experiment, not part of eq. (102) itself.
    return params["lam_1um"] * 1e-6 / length


def predict(s, p, params, disabled=(), *, psi_ref=None):
    """Use local lambda in the book equations. Only the B fit scales it with L."""
    if "lam_1um" in params:
        params = dict(params, lam=local_lambda(params, s.length))
    if "lam" in params:
        c = model.Corrections(**{k: params[k] for k in model.EFFECTS.values()})
    else:
        c = model.Corrections().without(*model.EFFECTS)
    return model.dc(p["vg"], p["vd"], p["vb"], length=s.length, width=ref.WIDTH,
                    vr=params["vr"], n=params["n"], mu=params["mu"], cox=compare.COX,
                    ut=compare.UT, corrections=c.without(*disabled), psi_ref=psi_ref)


def calibrate(data, *, psi_ref=None):
    """Matched A/B loss. Retain two controls to separate slope and length effects."""
    blocks = []
    for s in SWEEPS:
        if s.name not in TRAIN:
            continue
        p = data[s.name]
        use = training_mask(s, p)
        bias = {k: p[k][use] for k in ("vg", "vd", "vb")}
        target = p["id"][use]
        if not len(target) or not np.all(np.isfinite(target) & (target >= compare.FLOOR)):
            raise ValueError(f"Invalid training current: {s.name}")
        tail = slope_mask(s, bias)  # only the VG=2 V output curves
        slopes = p["gds"][use][tail]
        if slopes.size and not (np.isfinite(slopes).all() and compare.rms(slopes) > 0):
            raise ValueError(f"Invalid training conductance: {s.name}")
        blocks.append((s, bias, target, compare.rms(target), tail, slopes))

    def solve(names, with_slopes=True, reference_potential=None):
        def residual(x):
            params = dict(zip(names, x))
            errors = []
            for s, bias, target, rms, tail, slopes in blocks:
                y = predict(s, bias, params, psi_ref=reference_potential)
                errors.extend((np.log10(y["id"]/target), (y["id"]-target)/rms))
                if with_slopes and slopes.size:
                    errors.append((y["gds"][tail]-slopes)/compare.rms(slopes))
            return np.concatenate(errors)

        x0, low, high = zip(*(BOUNDS["lam" if k == "lam_1um" else k] for k in names))
        result = least_squares(residual, x0, bounds=(low, high), x_scale="jac",
                               ftol=1e-11, gtol=1e-11, xtol=1e-11)
        if not result.success:
            raise RuntimeError(result.message)
        return dict(params=dict(zip(names, result.x.tolist())),
                    count=sum(len(b[2]) for b in blocks),
                    slope_count=sum(len(b[-1]) for b in blocks) if with_slopes else 0,
                    objective_rms=compare.rms(result.fun),
                    at_bounds=[name for name, side in zip(names, result.active_mask) if side])

    scaled = ("vr", "n", "mu", "eta", "lam_1um", "theta", "vsat")
    fits = {
        "a": solve(("vr", "n", "mu")),
        "b": solve(scaled),
        "current_only": solve(tuple(BOUNDS), with_slopes=False),
        "shared": solve(tuple(BOUNDS)),
    }
    if psi_ref is not None:
        fits["c"] = dict(solve(scaled, reference_potential=psi_ref), psi_ref_V=psi_ref)
    return fits


UNITS = {"id": "A", "gm": "S", "gds": "S"}


def _errors(s, p, y):
    result = {}
    for key, unit in UNITS.items():
        error = compare.rms(y[key]-p[key])
        result[f"{key}_rmse_{unit}"] = error
        result[f"{key}_nrmse"] = error / compare.rms(p[key])
    if s.axis == "vd":
        tail = slope_mask(s, p)
        result["tail_gds_rmse_S"] = compare.rms(y["gds"][tail]-p["gds"][tail])
        result["at_zero_abs_A"] = abs(float(y["id"][0]-p["id"][0]))
    return result


def _validation(curves, fits):
    """Give each held-out curve one vote, regardless of its current scale."""
    summary = {}
    for metric in ("id_nrmse", "gm_nrmse", "gds_nrmse", "tail_gds_rmse_S"):
        valid = [v for v in curves.values() if v["role"] == "validation" and metric in v["a"]]
        summary[metric] = {
            "count": len(valid),
            "b_lower_than_a": sum(v["b"][metric] < v["a"][metric] for v in valid),
            "median": {k: float(np.median([v[k][metric] for v in valid])) for k in fits},
        }
    return summary


def export(out, version, data, fits, disabled=()):
    """Record matched refits and changes at frozen B parameters, in SI."""
    # Volume 5 has its own export including the extra reference potential.
    fits = {k: fits[k] for k in ("a", "b", "current_only", "shared")}
    out.mkdir(exist_ok=True, parents=True)
    settings = model.Corrections()
    info = {
        "engine": version, "bsim3": "3.3.0", "T_K": ref.TEMP,
        "card_sha256": sha256(Path(ref.__file__).with_name("demo.mod").read_bytes()).hexdigest(),
        "delta_V": settings.delta, "vk_V": settings.vk,
        "fits": fits, "disabled": list(disabled), "curves": {},
    }
    models = {}
    with (out/"curves.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        for index, s in enumerate(SWEEPS):
            p = data[s.name]
            cases = models[s.name] = {k: predict(s, p, fit["params"]) for k, fit in fits.items()}
            params = fits["b"]["params"]
            for effect in model.EFFECTS:
                cases["no_"+effect] = predict(s, p, params, (effect,))
            if disabled:
                cases["selected"] = predict(s, p, params, disabled)
            use = training_mask(s, p)
            slope = use & slope_mask(s, p)
            training = s.name in TRAIN
            scores = info["curves"][s.name] = {
                "role": "calibration" if training else "validation",
                "fit_count": int(use.sum()), "slope_count": int(slope.sum()),
                "lambda_per_V": local_lambda(params, s.length),
            }
            for key in fits:
                scores[key] = _errors(s, p, cases[key])
            series = {"bsim": p, **cases}
            if index == 0:
                fields = ["curve", "role", "fit_gds", "W_m", "L_m", "VG_V", "VD_V", "VS_V", "VB_V"]
                writer.writerow(fields + [f"{name}_{field}_{unit}" for name in series
                                          for field, unit in UNITS.items()])
            for i in range(len(use)):
                role = ("fit" if use[i] else "same_curve") if training else "validation"
                writer.writerow([s.name, role, int(slope[i]), ref.WIDTH, s.length,
                                 p["vg"][i], p["vd"][i], 0., p["vb"][i]]
                                + [y[k][i] for y in series.values() for k in UNITS])
    info["validation"] = _validation(info["curves"], fits)
    (out/"metrics.json").write_text(json.dumps(info, indent=2, allow_nan=False)+"\n",
                                    encoding="utf-8")
    return models
