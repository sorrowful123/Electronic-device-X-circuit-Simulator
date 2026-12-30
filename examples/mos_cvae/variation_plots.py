"""Compare matched E runs and their device-to-device current differences."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from . import batch_bias_plots as batch, data, train
from .depth_plots import COUNTS, INK, SUB
from .report import read_rows
from .same_bias_plots import heading
from .variation import ARMS

NAMES = ("Original", "Same", "Shared", "Both", "Both + L")
COLORS = ("#24528C", "#B86420", "#007868", "#8651AC", "#C93357")
KEY = ("Original   individual / 16 targets        Same   reconstruct 1        "
       "Shared   batch / 16        Both   batch / 1        Both + L   add mismatch loss")


def comparison(raw, summary, title, caption, metrics):
    fig, axes = batch.page(title, caption, KEY)
    x = np.arange(len(ARMS))
    for ax, (key, name, factor) in zip(axes.flat, metrics):
        heading(ax, name)
        values = [factor*r[key] for r in summary]
        ax.bar(x, values, color=COLORS, width=.67, alpha=.88)
        if key not in COUNTS:
            for i, arm in enumerate(ARMS):
                y = [r[key]*factor for r in raw if r["model"] == arm]
                ax.scatter(np.full(len(y), i), y, color=INK, edgecolor="white",
                           s=17, lw=.65, zorder=3)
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
                        lw=1.6, ls="--" if "_same" in arm else "-")
            ax.set_xlabel(("|VGS| (V), |VDS| = 0.7 V", "|VDS| (V), |VGS| = 2.5 V")[r], color=SUB)
    axes[0, 0].legend(ncol=2, frameon=False, fontsize=8)
    return fig


def training(runs, meta):
    fig, axes = batch.page("Learning curves   /   standardized current",
                           "Lines show medians across training seeds. Validation uses the same 48 targets. Only Both + L adds a training penalty.", KEY)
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
                            ls="--" if "_same" in arm else "-")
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
    raw, summary = batch._scores(runs, ARMS)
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

        save(comparison(raw, summary, "Five training methods   /   E protocol",
                        "Bars show medians. Dots show individual training seeds. Lower errors and higher variation scores are better.",
                        [("same_error", "Observed bias   /   error (%)", 100),
                         ("other_error", "Other grid biases   /   error (%)", 100),
                         ("ID_nrmse", "Independent sweeps   /   error (%)", 100),
                         ("same_skill", "Observed bias   /   variation", 1),
                         ("other_skill", "Other grid biases   /   variation", 1),
                         ("sweep_skill", "Independent sweeps   /   variation", 1)]), "comparison")
        save(comparison(raw, summary, "Latent information and circuit checks",
                        "Top row uses a linear readout with one posterior sample. Counts sum over seeds. DC uses one inverter pair.",
                        [("sample_ID", "Readout   /   asinh current", 1),
                         ("sample_VR", "Readout   /   reference voltage", 1),
                         ("sample_log_mu", "Readout   /   log mobility", 1),
                         ("gm_nrmse", "Transconductance error (%)", 100),
                         ("negative_confirmed", "Confirmed negative slopes", 1),
                         ("dc_failed", "Failed DC points", 1)]), "diagnostics")
        fig, logs = training(runs, common["train"])
        train.write_csv(dest/"loss.csv", logs)
        save(fig, "loss")
        with np.load(runs[seed]/"predictions.npz") as arrays:
            save(curves(arrays, seed, 0), "nmos")
            save(curves(arrays, seed, 4), "pmos")
    return summary
