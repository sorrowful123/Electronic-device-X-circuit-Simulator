"""Paired encoder sampling results. Report every training seed and the median."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np

from . import data, model, same_bias_plots as previous, train
from .batch_bias import ARMS, CONTROLS
from .depth_plots import COUNTS, INK, SUB
from .report import read_rows

INDIVIDUAL, SHARED = "#32649B", "#D4502A"
GROUPS = ("B1", "E1", "B16", "E16")


def scores(runs):
    return _scores(runs, ARMS)


def _scores(runs, arms):
    raw, summary = previous._scores(runs, arms)
    for seed, path in runs.items():
        table = read_rows(path, "readouts.csv")
        for row in raw:
            if row["seed"] != seed:
                continue
            selected = [r for r in table if r["model"] == row["model"]]
            if [r["design"] for r in selected] != [data.design(g) for g in range(len(data.DESIGNS))]:
                raise ValueError("Incomplete per-design readouts")
            for key in table[0]:
                if key not in ("model", "design"):
                    row[key] = np.median([float(r[key]) for r in selected])
    for row in summary:
        for key in raw[0]:
            if key.startswith(("input_", "sample_", "mean_")):
                row[key] = np.median([r[key] for r in raw if r["model"] == row["model"]])
    return raw, summary


def page(title, caption, legend):
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.4))
    fig.subplots_adjust(left=.073, right=.968, bottom=.095, top=.775, wspace=.32, hspace=.5)
    fig.text(.056, .93, title, color=INK, size=21, weight="bold")
    fig.text(.056, .883, caption, color=SUB, size=11)
    fig.text(.056, .836, legend, color=SUB, size=10)
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DBE5ED", lw=.7)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#C3CFD9")
        ax.tick_params(colors=SUB, length=0, pad=5)
    return fig, axes


def comparison(raw, summary, title, caption, items):
    fig, axes = page(title, caption, "B   scaled current        E   standardized current        "
                     "1   same target        16   broad targets")
    fig.legend([Line2D([], [], color=c, marker="o", lw=0, ms=9) for c in (INDIVIDUAL, SHARED)],
               ["Per device", "Per batch"], bbox_to_anchor=(.965, .869), ncol=2, frameon=False)
    for ax, (key, label, factor) in zip(axes.flat, items):
        previous.heading(ax, label)
        for i, arm in enumerate(CONTROLS):
            names = (arm, arm+"_batch")
            x = np.array([i-.17, i+.17])
            y = [row[key]*factor for row in summary if row["model"] in names]
            ax.bar(x, y, width=.27, color=(INDIVIDUAL, SHARED), alpha=.9)
            if key not in COUNTS:
                pairs = np.array([row[key]*factor for row in raw if row["model"] in names]).reshape(-1, 2)
                for pair in pairs:
                    ax.plot(x, pair, color=INK, marker="o", lw=.7, alpha=.75,
                            markeredgecolor="white", markeredgewidth=.6, markersize=4)
        if key.startswith(("mean_", "sample_")):
            ref = summary[0][key.replace("mean_", "input_").replace("sample_", "input_")]
            ax.axhline(ref, color="#137F6F", ls="--", lw=1.2)
        ax.axhline(0, color=SUB, lw=.6)
        ax.set_xticks(range(4), GROUPS)
        ax.margins(y=.12)
    return fig


def history(runs, meta):
    fig, axes = page("Training and validation   /   standardized current",
                     "Lines show medians across training seeds. Shading spans all seeds. Dotted lines separate training phases.",
                     "Blue   per device        Orange   per batch        Dashed   same target        Solid   16 broad targets")
    logs = []
    for row, suffix in enumerate("np"):
        for arm in ARMS:
            records = [read_rows(p/(arm+suffix), "history.csv") for p in runs.values()]
            for ax, metric, name in zip(axes[row], ("train_loss", "val_loss", "val_kl"),
                                        ("Training loss", "Validation loss", "Validation KL")):
                previous.heading(ax, f"{suffix.upper()}MOS   /   {name}")
                y = np.array([[float(r[metric]) for r in run] for run in records])
                x = np.arange(1, y.shape[1]+1)
                median = np.median(y, axis=0)
                logs.extend(dict(polarity=suffix, model=arm, metric=metric, epoch=i,
                                 median=m, low=a, high=b)
                            for i, m, a, b in zip(x, median, y.min(0), y.max(0)))
                if arm.startswith("E"):
                    color = SHARED if arm.endswith("_batch") else INDIVIDUAL
                    ax.fill_between(x, y.min(0), y.max(0), color=color, alpha=.08)
                    ax.semilogy(x, median, color=color, lw=1.6, ls="--" if "_same" in arm else "-")
        for ax in axes[row]:
            for n in (meta["epochs"], meta["epochs"]+meta["tune"]):
                ax.axvline(n+.5, color=SUB, ls=":", lw=1.)
            ax.set_xlabel("Epoch", color=SUB)
    return fig, logs


def curves(pred, seed, g, protocol="E"):
    i = np.flatnonzero(pred["group"] == g)[0]
    k = pred["v"].shape[1]//2
    fig, axes = page(f"Electrical sweeps   /   {data.design(g)} µm   /   {protocol}",
                     f"First test device of this design, seed {seed}. Fixed posterior mean from point {model.ANCHOR}. Dark line is V1.1.",
                     "Blue   per device        Orange   per batch        Dashed   same target        Solid   16 broad targets")
    for r, section in enumerate((slice(0, k), slice(k, None))):
        x = abs(pred["v"][i, section, r])
        for ax, (col, name) in zip(axes[r], ((0, "Drain current (mA)"),
                                             (5, "Transconductance (mS)"),
                                             (6, "Output conductance (mS)"))):
            previous.heading(ax, name)
            ax.plot(x, pred["ref"][i, section, col]*1e3, color=INK, lw=2.5)
            for arm in ARMS:
                if arm.startswith(protocol):
                    ax.plot(x, pred[arm][i, section, col]*1e3, lw=1.6,
                            color=SHARED if arm.endswith("_batch") else INDIVIDUAL,
                            ls="--" if "_same" in arm else "-")
            ax.set_xlabel(("|VGS| (V), |VDS| = 0.7 V", "|VDS| (V), |VGS| = 2.5 V")[r], color=SUB)
    return fig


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
    for name in ("first_batch", "batches", "readouts"):
        train.write_csv(dest/(name+".csv"), [dict(seed=seed, **row) for seed, path in runs.items()
                                             for row in read_rows(path, name+".csv")])
    seed = min(runs)
    with PdfPages(dest/"report.pdf") as pdf:
        def save(fig, name):
            pdf.savefig(fig)
            fig.savefig(dest/(name+".png"), dpi=132)
            plt.close(fig)

        save(comparison(raw, summary, "One observation bias per batch   /   current",
                        "Bars show medians. Dots link paired seeds. Lower errors and higher within-design scores are better.",
                        [("same_error", "Observed bias   /   error (%)", 100),
                         ("other_error", "Other grid biases   /   error (%)", 100),
                         ("ID_nrmse", "Independent sweeps   /   error (%)", 100),
                         ("same_skill", "Observed bias   /   variation", 1),
                         ("other_skill", "Other grid biases   /   variation", 1),
                         ("sweep_skill", "Independent sweeps   /   variation", 1)]), "comparison")
        save(comparison(raw, summary, "What can be read from the latent vector?",
                        "Fixed bias. Linear readouts fitted on training devices after freezing the CVAE. Green dashes use the observed current directly.",
                        [(key+"_"+q, title+"   /   "+name, 1)
                         for key, title in (("mean", "Posterior mean"), ("sample", "One sample"))
                         for q, name in (("ID", "asinh current"), ("VR", "reference voltage"),
                                         ("log_mu", "log mobility"))]), "latent")
        save(comparison(raw, summary, "Electrical quality and circuit checks",
                        "Counts sum over training seeds. DC uses one inverter pair. The current standard deviation ratio should be close to one.",
                        [("gm_nrmse", "Transconductance error (%)", 100),
                         ("gds_nrmse", "Output conductance error (%)", 100),
                         ("QG_nrmse", "Gate charge error (%)", 100),
                         ("ID_std_ratio", "Generated / reference SD", 1),
                         ("negative_confirmed", "Confirmed negative slopes", 1),
                         ("dc_failed", "Failed DC points", 1)]), "electrical")
        fig, logs = history(runs, common["train"])
        train.write_csv(dest/"loss.csv", logs)
        save(fig, "loss")
        with np.load(runs[seed]/"predictions.npz") as arrays:
            save(curves(arrays, seed, 0), "nmos")
            save(curves(arrays, seed, 4), "pmos")
    return summary
