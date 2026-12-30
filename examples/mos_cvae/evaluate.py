"""Held-out reconstruction, prior predictive checks, and paired speed measurements."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .data import DATA_VERSION, DESIGNS, N_OBS, SIZES, design, read
from .train import Config, inputs, load_model, subset, write_csv, write_json

ARMS = ("dense", "taylor")
PINS = "GDBS"
VALUES = ["ID", "QG", "QD", "QB", "QS"]
DERIV = ["gm", "gds", "gmb", "dID_dVS"] + ["C"+a+b for a in PINS for b in PINS]
NAMES = VALUES + DERIV


def components(y, j):
    """Last axis packs the five nonredundant/charge values and signed partials."""
    return np.concatenate((y[..., 1:2], y[..., 4:], j[..., 1, :],
                           j[..., 4:, :].reshape(*y.shape[:-1], 16)), axis=-1)


def predict(model, data, z, batch=64):
    y, j = [], []
    for i in range(0, len(z), batch):
        idx = slice(i, i+batch)
        b = subset(data, idx)
        values, jac = model.decoder.stamp(z[idx], b["c"], b["v"], b["temp"])
        y.append(values.cpu().numpy())
        j.append(jac.cpu().numpy())
    return components(np.concatenate(y), np.concatenate(j))


def curve_rows(groups, reference, prediction, arm):
    for name, ref, pred in zip(("transfer", "output"), np.split(reference, 2, axis=1),
                               np.split(prediction, 2, axis=1)):
        rmse = np.sqrt(np.mean((pred-ref)**2, axis=1))
        peak = np.max(np.abs(ref), axis=1)
        relative = np.divide(rmse, peak, out=np.full_like(peak, np.nan), where=peak > 0)
        for g in range(len(DESIGNS)):
            mask = groups == g
            for k, key in enumerate(NAMES):
                rel = relative[mask, k]
                use = rel[np.isfinite(rel)]
                yield dict(model=arm, design=design(g), sweep=name, quantity=key,
                           n=int(mask.sum()), absolute_rmse=np.median(rmse[mask, k]),
                           zero_peak=int(len(rel)-len(use)),
                           median_nrmse=np.median(use) if len(use) else "",
                           p95_nrmse=np.quantile(use, .95) if len(use) else "",
                           worst_nrmse=np.max(use) if len(use) else "")


def prior_rows(groups, ref, pred, arm):
    for g in range(len(DESIGNS)):
        for name in ("ID", "gm", "QG"):
            idx = NAMES.index(name)
            a, b = ref[groups == g, :, idx], pred[groups == g, :, idx]
            for key, samples in (("teacher", a), (arm, b)):
                std = samples.std(0, ddof=1)
                r = np.corrcoef(samples.T)[0, 1] if min(std) > 0 else ""
                for p in (0, 1):
                    q = np.quantile(samples[:, p], [.05, .5, .95])
                    yield dict(model=key, design=design(g), quantity=name, point=p+1,
                               n=len(samples), mean=samples[:, p].mean(), std=std[p],
                               q05=q[0], q50=q[1], q95=q[2], correlation=r)


def prior_errors(rows):
    ref = {(r["design"], r["quantity"], r["point"]): r for r in rows if r["model"] == "teacher"}
    for r in rows:
        if r["model"] == "teacher":
            continue
        baseline = ref[r["design"], r["quantity"], r["point"]]
        ratio = r["std"]/baseline["std"] if baseline["std"] else ""
        corr, true = r["correlation"], baseline["correlation"]
        yield dict(model=r["model"], design=r["design"], quantity=r["quantity"], point=r["point"],
                   mean_error=r["mean"]-baseline["mean"], std_ratio=ratio,
                   std_error=r["std"]-baseline["std"],
                   corr_abs_error=abs(corr-true) if "" not in (corr, true) else "")


def timing(model, data, z):
    # One batch of independent devices/queries; transfers and circuit assembly excluded.
    n = min(len(z), 32)
    c, v, t = (data[k][:n] for k in ("c", "v", "temp"))
    def run():
        model.decoder.stamp(z[:n], c, v, t)

    def sync():
        if v.is_cuda:
            torch.cuda.synchronize(v.device)

    for _ in range(4):
        run()
    times = []
    for _ in range(11):
        sync()
        start = perf_counter()
        run()
        sync()
        times.append(perf_counter()-start)
    return float(np.median(times) * 1e6 / v.numel() * 4)


def verify_negatives(model, data, z, values, truth, uid, arm, tag, rows):
    """Recheck flagged V_D slopes using five-point differences, retaining all cases."""
    idx = np.argwhere(values[..., NAMES.index("gds")] < -1e-11)
    groups = data["group"].cpu().numpy()
    # Prior draws have no matched device. Compare the entire independent group.
    population = tag.startswith("prior")
    by_design = np.split(truth[..., 6], len(DESIGNS)) if population else None
    with torch.no_grad():
        for chunk in range(0, len(idx), 4096):
            a, b = idx[chunk:chunk+4096].T
            v = data["v"][a, b][:, None, :]
            t = data["temp"][a, b][:, None, :]
            step = v.new_tensor([0., 2e-5, 0., 0.])
            def current(n):
                return model.decoder(z[a], data["c"][a], v + n*step, t)[0][:, 0]
            fd = ((current(-2)-8*current(-1)+8*current(1)-current(2))/(12*2e-5)).cpu().numpy()
            coords = torch.cat((v[:, 0], t[:, 0]), -1).cpu().numpy()
            for i, k, slope, coord in zip(a, b, fd, coords):
                ref = by_design[groups[i]][:, k] if population else truth[i:i+1, k, 6]
                rows.append(dict(model=arm, source=tag, group=groups[i],
                                 sample=i if population else uid[i], point=k,
                                 vg=coord[0], vd=coord[1], vb=coord[2], vs=coord[3],
                                 kelvin=coord[4], gds=values[i, k, 6], fd=slope,
                                 ref_min=ref.min(), ref_negative=np.mean(ref < -1e-11),
                                 confirmed=int(slope < -1e-11)))
    return len(idx)


def evaluate(root, out, device="cpu", *, cfg=None, models=None):
    """Use after model selection. Never fit or rank gates on these samples."""
    folder = Path(out)
    if cfg is None:
        options = json.loads((folder / "config.json").read_text())
        if options.pop("data_version") != DATA_VERSION:
            raise ValueError("Dataset version mismatch")
        cfg = Config(**options)
    if models is None:
        models = {arm: load_model(folder / f"{arm}.pt", device) for arm in ARMS}
    test = read(root, cfg.profile, cfg.seed, "test")
    prior = read(root, cfg.profile, cfg.seed, "prior")
    cases = {k: test["curve_"+k] for k in ("v", "temp", "y", "j")}
    ref = components(cases["y"], cases["j"])
    prior_ref = components(prior["y"], prior["j"])
    rng = torch.Generator().manual_seed(cfg.train_seed+100000)
    # Share the same prior draws. Smaller baselines take the leading coordinates.
    latent = max(net.decoder.latent for net, _ in models.values())
    draws = torch.randn(len(prior["c"]), latent, dtype=torch.float64, generator=rng).to(device)
    arrays = dict(uid=test["uid"], group=test["group"], v=cases["v"], ref=ref,
                  card=test["card"], prior_ref=prior_ref, prior_group=prior["group"],
                  draw=draws.cpu().numpy())
    metrics, curves, mc, flags, screens = [], [], [], [], []
    first = [np.flatnonzero(test["group"] == g)[0] for g in range(len(DESIGNS))]
    grid_idx = np.asarray(first)[prior["group"]]
    for arm, (model, scales) in models.items():
        draw = draws[:, :model.decoder.latent]
        batch = inputs(test, device, scales)
        with torch.no_grad():
            z = model.encode(batch["x"], batch["c"])[0]
        sweep = inputs(dict(c=test["c"], group=test["group"], **cases), device)
        samples = inputs(prior, device)
        pred = predict(model, sweep, z)
        synth = predict(model, samples, draw)
        grid = {"c": samples["c"], "group": samples["group"],
                "v": sweep["v"][grid_idx], "temp": sweep["temp"][grid_idx]}
        generated = predict(model, grid, draw)
        zero = predict(model, sweep, torch.zeros_like(z))
        query = {k: a[:, N_OBS:] if k in ("v", "temp", "y", "j") else a
                 for k, a in batch.items()}
        independent = predict(model, query, z)
        truth = components(test["y"][:, N_OBS:], test["j"][:, N_OBS:])
        if not all(np.isfinite(t).all() for t in (pred, synth, zero, independent, generated)):
            raise ArithmeticError(f"Non-finite {arm} evaluation")
        arrays.update({arm: pred, arm+"_z": z.cpu().numpy(), arm+"_prior": synth})
        curves.extend(curve_rows(test["group"], ref, pred, arm))
        mc.extend(r for r in prior_rows(prior["group"], prior_ref, synth, arm)
                  if arm == next(iter(models)) or r["model"] != "teacher")
        count = total = 0
        for tag, data, latent, model_y, teacher in (
            ("posterior_curve", sweep, z, pred, ref),
            ("posterior_query", query, z, independent, truth),
            ("prior", samples, draw, synth, prior_ref),
            ("prior_curve", grid, draw, generated, ref),
        ):
            count += verify_negatives(model, data, latent, model_y, teacher, test["uid"],
                                      arm, tag, flags)
            total += model_y[..., 6].size
            for g, (a, b) in enumerate(zip(np.split(model_y[..., 6], len(DESIGNS)),
                                          np.split(teacher[..., 6], len(DESIGNS)))):
                screens.append(dict(model=arm, source=tag, design=design(g),
                                    points=a.size, ref_points=b.size, min_gds=a.min(),
                                    ref_min=b.min(), negative=np.mean(a < -1e-11),
                                    ref_negative=np.mean(b < -1e-11)))
        k = SIZES[cfg.profile][-1]
        low = np.abs(cases["v"][:, :k, 0]) <= .7
        def id_error(a):
            return float(np.sqrt(np.mean((ref[..., 0]-a[..., 0])**2)))
        def decades(a):
            return np.log10(np.maximum(np.abs(a[:, :k, 0][low]), 1e-15))
        summary = dict(model=arm, widths=list(model.decoder.widths),
                       parameters=sum(p.numel() for p in model.decoder.parameters()),
                       us_per_point=timing(model, sweep, z), id_rmse_A=id_error(pred),
                       z0_id_rmse_A=id_error(zero),
                       weak_log_mae_dec=float(np.abs(decades(pred)-decades(ref)).mean()),
                       query_id_rmse_A=float(np.sqrt(((independent[..., 0]-truth[..., 0])**2).mean())),
                       min_gds_S=float(min(r["min_gds"] for r in screens if r["model"] == arm)),
                       screened=total, negative_count=count,
                       negative_confirmed=sum(r["confirmed"] for r in flags if r["model"] == arm))
        for key in ("ID", "QG", "gm", "gds", "gmb", "CGD"):
            errs = [r["median_nrmse"] for r in curves if r["model"] == arm
                    and r["quantity"] == key and r["median_nrmse"] != ""]
            summary[key+"_nrmse"] = float(np.median(errs)) if errs else None
        metrics.append(summary)
    np.savez_compressed(folder / "predictions.npz", **arrays)
    write_json(folder / "summary.json", metrics)
    write_csv(folder / "curves.csv", curves)
    write_csv(folder / "prior.csv", mc)
    write_csv(folder / "prior_errors.csv", list(prior_errors(mc)))
    write_csv(folder / "screen.csv", screens)
    if flags:
        write_csv(folder / "negative.csv", flags)
    else:
        (folder / "negative.csv").write_text(
            "model,source,group,sample,point,vg,vd,vb,vs,kelvin,gds,fd,ref_min,ref_negative,confirmed\n")
    return metrics
