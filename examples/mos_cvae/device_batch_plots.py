"""Bias sensitivity, electrical sweeps and training histories for matched batches."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from . import batch_bias_plots as batch, data, train
from .depth_plots import COUNTS, INK, SUB
from .device_batch import ARMS
from .report import read_rows
from .same_bias_plots import heading

NAMES = ("Orig", "Shared", "M16", "D16", "M1", "D1")
COLORS = ("#647183", "#9E7BA9", "#23598C", "#B8491B", "#079390", "#B42C68")
KEY = ("Original grid    Orig = independent, Shared = one bias      |      "
       "48 biases    M = 16 devices, D = one device      |      16 = broad targets, 1 = same bias")


def consistency(z, prediction, truth):
    """Each row is a card. Vary the observation while holding the query fixed."""
    if z.ndim != 3 or prediction.ndim != 3 or z.shape[:2] != prediction.shape[:2]:
        raise ValueError("Expect [card, observation, feature or query]")
    if truth.shape != prediction[:, 0].shape:
        raise ValueError("Expected one true curve per card")
    z_rms = np.sqrt(z.var(axis=1).mean(axis=-1))
    spread = np.sqrt(prediction.var(axis=1).mean(axis=-1))
    return z_rms, spread / np.maximum(np.abs(truth).max(axis=1), 1e-12)


def scores(runs):
    raw, summary = batch._scores(runs, ARMS)
    for seed, path in runs.items():
        with np.load(path/"grid.npz") as grid:
            group = grid["group"]
            for row in raw:
                if row["seed"] != seed:
                    continue
                arm = row["model"]
                values = consistency(grid[arm+"_z"], grid[arm], grid["ref"])
                for key, v in zip(("z_rms", "spread"), values):
                    row[key] = np.median([np.median(v[group == g]) for g in range(len(data.DESIGNS))])
    for row in summary:
        for key in ("z_rms", "spread"):
            row[key] = np.median([r[key] for r in raw if r["model"] == row["model"]])
    return raw, summary


def compare(raw, summary, title, caption, metrics):
    fig, axes = batch.page(title, caption, KEY)
    x = np.array([0, 1, 2.5, 3.5, 5, 6])
    for ax, (key, name, factor) in zip(axes.flat, metrics):
        heading(ax, name)
        ax.bar(x, [factor*r[key] for r in summary], color=COLORS, width=.76, alpha=.9)
        if key not in COUNTS:
            for values in np.array([r[key]*factor for r in raw]).reshape(-1, len(ARMS)):
                for i in (2, 4):
                    ax.plot(x[i:i+2], values[i:i+2], color=INK, lw=.8, alpha=.6)
                ax.scatter(x, values, color=INK, edgecolor="white", s=18, lw=.7, zorder=3)
        ax.axhline(0., color=SUB, lw=.6)
        ax.set_xticks(x, NAMES, fontsize=8)
        ax.margins(y=.1)
    return fig


def curves(pred, seed, g):
    i = np.flatnonzero(pred["group"] == g)[0]
    fig, axes = batch.page(f"Electrical sweeps   /   {data.design(g)} µm",
                           f"Seed {seed}. First test device of this design. Fixed posterior mean from point 10. Dark line is V1.1.", KEY)
    for r, section in enumerate(np.split(np.arange(pred["v"].shape[1]), 2)):
        x = abs(pred["v"][i, section, r])
        for ax, (k, name) in zip(axes[r], ((0, "Drain current (mA)"), (5, "Transconductance (mS)"),
                                            (6, "Output conductance (mS)"))):
            heading(ax, name)
            ax.plot(x, pred["ref"][i, section, k]*1e3, color=INK, lw=2.6, label="V1.1")
            for arm, label, color in zip(ARMS, NAMES, COLORS):
                ax.plot(x, pred[arm][i, section, k]*1e3, color=color, label=label,
                        lw=1.6, ls="--" if arm.endswith("1") else "-")
            ax.set_xlabel(("|VGS| (V), |VDS| = 0.7 V", "|VDS| (V), |VGS| = 2.5 V")[r], color=SUB)
    axes[0, 0].legend(ncol=2, frameon=False, fontsize=8)
    return fig


def training(runs, meta):
    fig, axes = batch.page("Training history   /   one observation per encoder call",
                           "Medians across seeds. Each epoch has the same update budget. Validation uses a fixed observation and a common set of targets.", KEY)
    logs = []
    for r, suffix in enumerate("np"):
        for arm, label, color in zip(ARMS, NAMES, COLORS):
            records = [read_rows(path/(arm+suffix), "history.csv") for path in runs.values()]
            for ax, metric, name in zip(axes[r], ("train_loss", "val_loss", "val_kl"),
                                        ("Training loss", "Validation loss", "Validation KL")):
                heading(ax, f"{suffix.upper()}MOS   /   {name}")
                y = np.array([[float(row[metric]) for row in run] for run in records])
                xs = np.arange(1, y.shape[1]+1)
                median = np.median(y, 0)
                ax.semilogy(xs, median, label=label, color=color, lw=1.55,
                            ls="--" if arm.endswith("1") else "-")
                logs.extend(dict(model=arm, polarity=suffix, epoch=i, metric=metric,
                                 median=m, low=a, high=b)
                            for i, m, a, b in zip(xs, median, y.min(0), y.max(0)))
        for ax in axes[r]:
            ax.set_xlabel("Epoch", color=SUB)
            for n in (meta["epochs"], meta["epochs"]+meta["tune"]):
                ax.axvline(n+.5, ls=":", lw=1, color=SUB)
    axes[0, 0].legend(ncol=2, frameon=False, fontsize=8)
    return fig, logs


def export(paths, dest):
    runs, common = {}, None
    for path in map(Path, paths):
        meta = json.loads((path/"pairing.json").read_text())
        seed = meta["train"].pop("train_seed")
        if seed in runs or meta["arms"] != list(ARMS) or (common is not None and common != meta):
            raise ValueError("Supply distinct seeds with matched settings")
        common, runs[seed] = meta, path
    if not runs:
        raise ValueError("No runs to compare")
    runs = dict(sorted(runs.items()))
    raw, summary = scores(runs)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    train.write_csv(dest/"seeds.csv", raw)
    train.write_csv(dest/"summary.csv", summary)
    seed = min(runs)
    with PdfPages(dest/"report.pdf") as pdf:
        def save(fig, name):
            pdf.savefig(fig)
            fig.savefig(dest/(name+".png"), dpi=132)
            plt.close(fig)

        save(compare(raw, summary, "Grouping by device   /   current prediction",
                        "Dots show seeds. Lines pair the same training records. Lower errors and higher variation scores are better.",
                        [("same_error", "Observed bias   /   error (%)", 100),
                         ("other_error", "Other grid biases   /   error (%)", 100),
                         ("ID_nrmse", "Independent sweeps   /   error (%)", 100),
                         ("same_skill", "Observed bias   /   variation", 1),
                         ("other_skill", "Other grid biases   /   variation", 1),
                         ("sweep_skill", "Independent sweeps   /   variation", 1)]), "comparison")
        save(compare(raw, summary, "Changing the observation   /   electrical checks",
                     "Lower spread means less sensitivity at a fixed query. Check variation scores alongside it. Counts sum over seeds.",
                     [("spread", "Current spread (% of peak)", 100),
                      ("z_rms", "Posterior mean spread (RMS)", 1),
                      ("sample_ID", "Sampled z   /   current readout", 1),
                      ("gm_nrmse", "Transconductance error (%)", 100),
                      ("negative_confirmed", "Confirmed negative slopes", 1),
                      ("dc_failed", "Failed DC points   /   one pair", 1)]), "diagnostics")
        fig, logs = training(runs, common["train"])
        train.write_csv(dest/"loss.csv", logs)
        save(fig, "loss")
        with np.load(runs[seed]/"predictions.npz") as arrays:
            save(curves(arrays, seed, 0), "nmos")
            save(curves(arrays, seed, 4), "pmos")
    return summary
