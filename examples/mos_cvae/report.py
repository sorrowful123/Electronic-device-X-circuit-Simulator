"""Diagnostics for the polarity ablation. DC rates exclude all pulse rows."""
import csv
from collections import defaultdict
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .plots import COLORS, INK, LABELS, canvas, device_plot
from .train import write_csv


def read_rows(out, name):
    with (Path(out)/name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def dc_trials(out):
    """One record per attempted DC point. Diagnose period-two motion from six stamps."""
    trials = defaultdict(list)
    for r in read_rows(out, "newton.csv"):
        if r["mode"] == "dc":
            trials[r["model"], r["vin"]].append(r)
    for point in read_rows(out, "inverter.csv"):
        if point["mode"] != "dc":
            continue
        steps = trials[point["model"], point["vin"]]
        v = np.array([float(s["vout"]) for s in steps[-6:]])
        cycle = (len(v) == 6 and np.max(abs(v[2:]-v[:-2])) < 1e-8 and np.ptp(v) > 1e-6)
        yield dict(model=point["model"], vin=point["vin"], status=point["status"],
                   iterations=point["iterations"], cycle=int(cycle),
                   negative_J=sum(float(s["jacobian_S"]) < 0 for s in steps),
                   min_J_S=min((float(s["jacobian_S"]) for s in steps), default=""),
                   max_trial_excess_V=point["max_trial_excess_V"])


def summarize(out):
    out = Path(out)
    metrics = json.loads((out/"summary.json").read_text())
    dc = list(dc_trials(out))
    write_csv(out/"dc_trials.csv", dc)
    screens = read_rows(out, "screen.csv")
    priors = read_rows(out, "prior_errors.csv")
    curves = read_rows(out, "curves.csv")
    comparison, devices = [], []
    for m in metrics:
        arm = m["model"]
        trial = [s for s in dc if s["model"] == arm]
        failures = [s for s in trial if s["status"] != "ok"]
        for polarity in ("N", "P", "both"):
            def selected(r):
                return r["model"] == arm and (polarity == "both" or r["design"].startswith(polarity))

            row = dict(model=arm, polarity=polarity)
            for key in ("ID", "QG", "gm", "gds", "gmb", "CGD"):
                errs = [float(r["median_nrmse"]) for r in curves if selected(r)
                        and r["quantity"] == key and r["median_nrmse"]]
                row[key+"_nrmse"] = np.median(errs) if errs else ""
            for source in ("posterior_curve", "prior_curve", "posterior_query", "prior"):
                rates = [float(r["negative"]) for r in screens if selected(r) and r["source"] == source]
                row["neg_"+source] = np.mean(rates)
            ratios = [float(r["std_ratio"]) for r in priors if selected(r)
                      and r["quantity"] == "ID" and r["std_ratio"]]
            row["ID_std_ratio"] = np.median(ratios) if ratios else ""
            if polarity == "both":
                row.update(parameters=m["parameters"], weak_dec=m["weak_log_mae_dec"],
                           min_gds_S=m["min_gds_S"], negative_confirmed=m["negative_confirmed"],
                           screened=m["screened"], dc_points=len(trial), dc_failed=len(failures),
                           failed_negative_J=sum(s["negative_J"] > 0 for s in failures),
                           failed_cycle=sum(s["cycle"] for s in failures))
                comparison.append(row)
            else:
                devices.append(row)
    write_csv(out/"by_polarity.csv", devices)
    write_csv(out/"comparison.csv", comparison)
    return comparison


def comparison_plot(out):
    rows = read_rows(out, "comparison.csv")
    arms = [r["model"] for r in rows]
    fig, axes = canvas("CVAE comparison", "Held-out devices    /    negative gds threshold = -10 pS"
                       "    /    DC on one inverter pair", 2, 3, legend=arms)
    for ax, key, title, scale in zip(axes,
            ("ID_nrmse", "gds_nrmse", "dc_failed", "neg_posterior_curve", "neg_prior_curve", "ID_std_ratio"),
            ("Current error (%)", "Output conductance error (%)", f'DC failures / {rows[0]["dc_points"]}',
             "Negative gds: reconstructed (%)", "Negative gds: generated (%)", "Generated / reference ID std"),
            (100, 100, 1, 100, 100, 1)):
        values = [float(r[key])*scale for r in rows]
        bars = ax.bar(arms, values, color=[COLORS[a] for a in arms], width=.65)
        ax.bar_label(bars, fmt="%.0f" if key == "dc_failed" else "%.2f", padding=3, color=INK, size=9)
        ax.set_ylim(0, max(max(values)*1.25, 1.3))
        if key == "ID_std_ratio":
            ax.axhline(1., color=INK, ls="--", lw=1)
        ax.set_title(title, loc="left", size=11, color=INK, weight="bold")
    return fig


def newton_plot(out, index=None):
    """Default to the first failed input. All arms show the same applied vin."""
    trials = read_rows(out, "dc_trials.csv")
    voltages = [r["vin"] for r in trials if r["model"] == "teacher"]
    if index is None:
        vin = next((r["vin"] for r in trials if r["status"] != "ok"), voltages[0])
    else:
        vin = voltages[index]
    rows = [r for r in read_rows(out, "newton.csv") if r["mode"] == "dc" and r["vin"] == vin]
    arms = list(dict.fromkeys(r["model"] for r in rows))
    fig, axes = canvas("Newton iterations", f"DC input {float(vin):.4g} V    /    correction limited to 0.25 V"
                       "    /    traces end at convergence or termination", 2, 2, legend=arms)
    for ax, field, title, scale in zip(axes, ("vout", "residual_A", "jacobian_S", "applied_V"),
                           ("Output (V)", "KCL residual (µA)", "gn + gp (µS)", "Applied change (V)"),
                           (1, 1e6, 1e6, 1)):
        for arm in arms:
            pts = [s for s in rows if s["model"] == arm and s[field]]
            ax.plot([int(s["iteration"]) for s in pts], [float(s[field])*scale for s in pts],
                    color=COLORS[arm], marker=".", markersize=4, lw=1.4, ls="--" if arm == "D" else "-")
        ax.set_title(title, loc="left", size=11, color=INK, weight="bold")
        ax.set_xlabel("Newton iteration")
        ax.axhline(0, color="#b35071", lw=.7)
    return fig


def learning_plot(out):
    fig, axes = canvas("Split training", "Solid = N    /    dashed = P    /    validation on unseen queries",
                       2, 2, legend=("A", "B", "C"))
    for name in ("A", "Bn", "Bp", "Cn", "Cp"):
        rows = [r for r in read_rows(Path(out)/name, "history.csv") if r["phase"] != "taylor"]
        for ax, field, title in zip(axes, ("val_log", "val_conductance", "val_mono_post", "val_mono_prior"),
                     ("asinh current loss", "Conductance loss", "C: posterior penalty", "C: prior penalty")):
            if field not in rows[0]:
                continue
            ax.semilogy(np.arange(len(rows))+1, [max(1e-16, float(r[field])) for r in rows],
                        color=COLORS[name[0]], ls="--" if name.endswith("p") else "-")
            ax.set_title(title, loc="left", size=11, color=INK, weight="bold")
            ax.set_xlabel("Epoch")
    return fig


def export(out):
    out = Path(out)
    arms = [row["model"] for row in summarize(out)]
    for tag, plot in (("comparison", comparison_plot), ("newton", newton_plot),
                      ("learning", learning_plot), ("transfer", device_plot), ("output", device_plot)):
        fig = plot(out, arms=arms, sweep=tag) if plot is device_plot else plot(out)
        fig.savefig(out/(tag+".png"), dpi=145)
        plt.close(fig)
