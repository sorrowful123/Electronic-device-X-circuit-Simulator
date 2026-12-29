"""Notebook and headless plots. All result figures can be reopened from the run folder."""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from .data import DESIGNS, design
from .evaluate import ARMS, NAMES

COLORS = {"teacher": "#172e42", "base": "#53627b", "dense": "#00796b", "taylor": "#d25319"}
LABELS = {"teacher": "Compact V1.1", "base": "Shared", "dense": "Dense", "taylor": "Taylor"}
COLORS.update(A="#647d9d", B="#9964b6", C="#00796b", D="#d25319")
LABELS.update(A="A Mixed", B="B Split", C="C + Mono", D="D + Taylor")
INK = COLORS["teacher"]


def canvas(title, subtitle, rows, cols, *, height=None, legend=()):
    fig, axes = plt.subplots(rows, cols, figsize=(12, height or 3.18*rows+1.1), squeeze=False)
    fig.patch.set_facecolor("#f5f8fb")
    top = 1 - .98 / fig.get_figheight()
    fig.subplots_adjust(top=top, left=.08, right=.975, bottom=.69/fig.get_figheight(),
                        hspace=.52, wspace=.34)
    fig.text(.045, 1-.34/fig.get_figheight(), title, color=INK, size=17, weight="bold")
    fig.text(.045, 1-.61/fig.get_figheight(), subtitle, color="#485f74", size=10)
    if legend:
        handles = [Line2D([], [], lw=2.6, color=COLORS[k], label=LABELS[k]) for k in legend]
        fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.983, .995),
                   frameon=False, ncol=len(handles), labelcolor=INK, columnspacing=1.1)
    for ax in axes.flat:
        ax.grid(color="#e1e9ef", lw=.7)
        ax.set_axisbelow(True)
        ax.spines[["right", "top"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#b7c9d4")
        ax.tick_params(colors="#465c70", labelsize=9)
        ax.yaxis.label.set_color(INK)
        ax.xaxis.label.set_color(INK)
    return fig, list(axes.flat)


def history_plot(rows):
    """Pass this a list of callback rows or the run directory."""
    if isinstance(rows, (str, Path)):
        with (Path(rows) / "history.csv").open() as f:
            rows = list(csv.DictReader(f))
    fig, axes = canvas("Learning curves", "Solid = validation    /    dashed = train    /    shaded = fine-tuning",
                       2, 3, legend=("base", *ARMS))
    warm = sum(r["phase"] == "base" for r in rows)
    for ax, key, title in zip(axes, ("loss", "log", "charge", "conductance", "capacitance", "kl"),
                              ("Objective", "asinh current loss", "Charge loss",
                               "Conductance loss", "Capacitance loss", "KL per device")):
        for arm in ("base", *ARMS):
            group = [r for r in rows if r["phase"] == arm]
            if not group:
                continue
            offset = 0 if arm == "base" else warm
            for tag, ls in (("train_", "--"), ("val_", "-")):
                ax.plot([int(r["epoch"])+offset for r in group],
                        [max(float(r[tag+key]), 1e-16) for r in group],
                        color=COLORS[arm], ls=ls, lw=1.6, marker="." if len(group) < 5 else None)
        if len(rows) > warm:
            ax.axvspan(warm+.5, warm+max(int(r["epoch"]) for r in rows[warm:])+.5,
                       color="#e7eff6", zorder=-2)
        ax.set_yscale("log")
        ax.set_title(title, loc="left", color=INK, size=11, weight="bold")
        ax.set_xlabel("Epoch")
    return fig


def device_plot(out, group=1, device_index=0, sweep="transfer", *, arms=ARMS):
    """Overlay all three models for one held-out device. Choose a row within its design."""
    if sweep not in ("transfer", "output"):
        raise ValueError("Use transfer or output")
    with np.load(Path(out) / "predictions.npz") as a:
        i = np.flatnonzero(a["group"] == group)[device_index]
        k = a["v"].shape[1]//2
        cut = slice(0, k) if sweep == "transfer" else slice(k, None)
        v = a["v"][i, cut]
        x = np.abs(v[:, 0 if sweep == "transfer" else 1])
        xlabel = "|VGS| (V)" if sweep == "transfer" else "|VDS| (V)"
        other = "|VDS| = 0.7 V" if sweep == "transfer" else "|VGS| = 2.5 V"
        uid = int(a["uid"][i])
        data = {"teacher": a["ref"][i, cut], **{arm: a[arm][i, cut] for arm in arms}}
    title = f"{sweep.title()}  /  {design(group)} µm"
    fig, axes = canvas(title, f"Held-out device {uid}    /    {other}    /    |VSB| = 0.5 V    /    300.15 K",
                       2, 4, height=7.5, legend=tuple(data))
    for ax, key, label, scale in zip(axes, ("ID", "ID", "QG", "CGD", "gm", "gds", "gmb", "QD"),
                                    ("ID (mA)", "|ID| (A)", "QG (fC)", "dQG / dVD (fF)",
                                     "gm (mS)", "gds (mS)", "gmb (mS)", "QD (fC)"),
                                    (1e3, 1., 1e15, 1e15, 1e3, 1e3, 1e3, 1e15)):
        for name, arr in data.items():
            y = arr[:, NAMES.index(key)] * scale
            if scale == 1.:
                ax.set_yscale("log")
                y = np.maximum(np.abs(y), 1e-15)
            ax.plot(x, y, lw=1.9, ls="--" if name in ("taylor", "D") else "-",
                    color=COLORS[name], marker="." if name == "teacher" else None)
        if key == "gds":
            ax.axhline(0, lw=.8, color="#ac285c")
        ax.set(xlabel=xlabel, xlim=(0, 3.3))
        ax.set_title(label, color=INK, size=11, weight="bold", loc="left")
    return fig


def comparison_plot(out):
    out = Path(out)
    summary = json.loads((out / "summary.json").read_text())
    pruning = json.loads((out / "pruning.json").read_text())
    n = sum(map(len, pruning["scores"]))
    kept = sum(map(len, pruning["keep"]))
    fig, axes = canvas("Pruning audit", f"Decoder    /    {kept} of {n} hidden units retained"
                       "    /    lower errors are better", 2, 2, legend=ARMS)
    ax = axes[0]
    keys = ["ID", "QG", "gm", "gds", "gmb", "CGD"]
    for k, row in enumerate(summary):
        x = np.arange(len(keys)) + .36 * (k-.5)
        ax.bar(x, [100*row[key+"_nrmse"] for key in keys], width=.34, color=COLORS[row["model"]])
    ax.set_xticks(np.arange(len(keys)), keys)
    ax.set_ylabel("Median of group medians (%)")
    ax.set_title("Peak-normalized curve RMSE", loc="left", size=11, color=INK)
    ax = axes[1]
    for layer, (scores, keep) in enumerate(zip(pruning["scores"], pruning["keep"])):
        x = np.argsort(scores)[::-1]
        for i, unit in enumerate(x):
            ax.scatter(i, max(scores[unit], 1e-32), c=COLORS["dense" if unit in keep else "taylor"],
                       s=18, marker=("o", "^", "s")[layer])
    ax.set_yscale("log")
    ax.set(xlabel="Rank in each layer", ylabel="Taylor score")
    ax.set_title("Gate scores    /    green kept, orange removed", loc="left", size=11, color=INK)
    for ax, key, title in zip(axes[2:], ("parameters", "us_per_point"),
                              ("Decoder parameters", "I, Q and Jacobian  (µs per point, batched)")):
        for i, row in enumerate(summary):
            val = row[key]
            ax.barh([1-i], [val], height=.47, color=COLORS[row["model"]])
            ax.text(val*1.025, 1-i, f"{val:,.0f}" if key == "parameters" else f"{val:.2f}",
                    va="center", size=10, color=INK)
        ax.set_yticks([1, 0], ["Dense", "Taylor"])
        ax.set_xlim(0, 1.24*max(row[key] for row in summary))
        ax.set_title(title, loc="left", size=11, color=INK)
    return fig


def distribution_plot(out, group=1):
    with np.load(Path(out) / "predictions.npz") as a:
        subset = a["prior_group"] == group
        sample = {"teacher": a["prior_ref"][subset], **{k: a[k+"_prior"][subset] for k in ARMS}}
        mask = a["group"] == group
        latent = [a[k+"_z"][mask] for k in ARMS]
        offset = (a["card"][mask, 0]-.8405846781)*1000
    fig, axes = canvas(f"Variation    /    {design(group)} µm",
                       "Top: independent prior draws at two biases    /    bottom: posterior means on held-out devices",
                       2, 2, legend=tuple(sample))
    for ax, k in zip(axes[:2], (0, 1)):
        for name, vals in sample.items():
            currents = np.sort(vals[:, k, 0]) * 1e3
            ax.step(currents, np.arange(1, len(currents)+1)/len(currents), where="post",
                    color=COLORS[name], lw=2.)
        ax.set(xlabel=f"ID at bias {k+1} (mA)", ylabel="Empirical CDF", ylim=(0, 1.04))
    for ax, arm, z in zip(axes[2:], ARMS, latent):
        points = ax.scatter(z[:, 0], z[:, 1], c=offset, cmap="coolwarm", s=35)
        ax.set(xlabel="z1", ylabel="z2")
        ax.set_title(LABELS[arm], color=COLORS[arm], size=11, loc="left")
        fig.colorbar(points, ax=ax, label="Reference offset (mV)")
    return fig


def inverter_plot(out):
    with (Path(out) / "inverter.csv").open() as f:
        rows = list(csv.DictReader(f))
    pulse = any(r["mode"] == "pulse" for r in rows)
    errors = sum(r["status"] != "ok" for r in rows)
    fig, axes = canvas("CMOS inverter", f"One held-out pair    /    {errors} failed or out-of-domain points",
                       1, 3 if pulse else 2, height=4.65, legend=("teacher", *ARMS))
    for key in ("teacher", *ARMS):
        for ax, field, label, mode in zip(axes, ("vout", "gain_dc", "vout"),
                                          ("Output (V)", "DC gain (V/V)", "Output (V)"),
                                          ("dc", "dc", "pulse")):
            vals = [r for r in rows if r["mode"] == mode and r["model"] == key]
            x = "vin" if mode == "dc" else "time_ns"
            ax.plot([float(r[x]) for r in vals], [float(r[field] or "nan") for r in vals],
                    color=COLORS[key], lw=2, ls="--" if key == "taylor" else "-")
            failures = [float(r[x]) for r in vals if r["status"] != "ok"]
            ax.scatter(failures, [.05+.05*("teacher", *ARMS).index(key)]*len(failures),
                       transform=ax.get_xaxis_transform(), marker="x", s=20, color=COLORS[key])
            ax.set(xlabel="Input (V)" if mode == "dc" else "Time (ns)", ylabel=label)
    return fig


def export(out):
    for name, fn in (("training", history_plot), ("pruning", comparison_plot),
                     ("transfer", device_plot), ("output", lambda p: device_plot(p, sweep="output")),
                     ("variation", distribution_plot), ("inverter", inverter_plot)):
        if name == "inverter" and not (Path(out) / "inverter.csv").exists():
            continue
        fig = fn(out)
        fig.savefig(Path(out) / f"{name}.png", dpi=145)
        plt.close(fig)
