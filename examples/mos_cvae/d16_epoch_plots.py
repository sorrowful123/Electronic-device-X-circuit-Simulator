"""D16 phase histories and fixed-drain transfer comparisons."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from . import data, train
from .batch_bias_plots import page
from .d16_epochs import ARMS, KEYS, PHASES, SWEEPS
from .depth_plots import INK, SUB
from .report import read_rows
from .same_bias_plots import heading

LABELS = ("D16", "D16 × 2", "M16")
COLORS = ("#BC521B", "#007970", "#4865AB")


def histories(runs):
    logs, stages = [], []
    for seed, folder in runs.items():
        for arm in ARMS:
            for suffix in "np":
                rows = read_rows(folder/(arm+suffix), "history.csv")
                common = dict(seed=seed, model=arm, polarity=suffix)
                for i, r in enumerate(rows, 1):
                    logs.append(dict(**common, step=i, **{k: r[k] for k in
                                     ("phase", "epoch", "lr", "beta", "train_loss",
                                      "val_loss", "val_conductance", "val_kl")}))
                for phase in PHASES:
                    segment = [r for r in rows if r["phase"] == phase]
                    best = min(segment, key=lambda r: float(r["val_loss"]))
                    stages.append(dict(**common, phase=phase, epochs=len(segment),
                                       best_epoch=best["epoch"], best_val=best["val_loss"],
                                       end_val=segment[-1]["val_loss"]))
    return logs, stages


def learning(logs, by_phase=False):
    if by_phase:
        title = "Validation loss   /   each phase on its own time scale"
        note = "Compare equal fractions of a phase. Each stage restarts Adam from the preceding best validation checkpoint."
    else:
        title = "D16 training   /   twice as many epochs in all three phases"
        note = "The original runs stop halfway along the x-axis. Dotted lines mark learning-rate restarts in the matching color."
    fig, axes = page(title, note, "Medians across seeds. Shading shows the minimum and maximum across seeds.")
    for row, suffix in enumerate("np"):
        for arm, label, color in zip(ARMS, LABELS, COLORS):
            selected = [r for r in logs if r["polarity"] == suffix and r["model"] == arm]
            seeds = sorted({r["seed"] for r in selected})
            for i, ax in enumerate(axes[row]):
                key = "val_loss" if by_phase else ("train_loss", "val_loss", "val_conductance")[i]
                name = PHASES[i].title() if by_phase else ("Training loss", "Validation loss", "Validation conductance loss")[i]
                heading(ax, f"{suffix.upper()}MOS   /   {name}")
                records = [r for r in selected if not by_phase or r["phase"] == PHASES[i]]
                y = np.array([[float(r[key]) for r in records if r["seed"] == s] for s in seeds])
                x = np.arange(1, y.shape[1]+1)
                if by_phase:
                    x = 100*x/len(x)
                elif arm != "mixed16":
                    for phase in PHASES[1:]:
                        start = next(r["step"] for r in records if r["phase"] == phase)
                        ax.axvline(start-.5, color=color, linestyle=":", lw=1.0)
                ax.fill_between(x, y.min(axis=0), y.max(axis=0), color=color, alpha=.10)
                ax.semilogy(x, np.median(y, axis=0), color=color, label=label, lw=1.5)
                ax.set_xlabel("Phase completed (%)" if by_phase else "Epoch", color=SUB)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper right",
               bbox_to_anchor=(.97, .865), ncol=3, frameon=False)
    return fig


def transfer(runs, group, draw="original", *, arms=ARMS, labels=LABELS):
    curves = {k: [] for k in ("ref", *arms)}
    for folder in runs.values():
        with np.load(folder/(draw+".npz")) as archive:
            mask = archive["group"] == group
            v = np.abs(archive["v"][mask][0])
            for k in curves:
                curves[k].append(np.median(archive[k][mask], 0))
    title = f"Fixed drain bias   /   {data.design(group)} µm"
    fig, axes = page(title, f"{draw.title()} test cards. Median across devices of this design, then across seeds. Fixed posterior mean.",
                     "Top row   transconductance (mS)          Bottom row   output conductance (µS)")
    for col, ix in enumerate(np.split(np.arange(len(v)), 4)[:3]):
        for row, (k, factor) in enumerate(((1, 1e3), (2, 1e6))):
            ax = axes[row, col]
            heading(ax, f"{KEYS[k]}   /   |VDS| = {v[ix[0], 1]:g} V")
            ax.axhline(0., color=SUB, lw=.7)
            for arm, color, name in zip(curves, (INK, *COLORS, "#932C78"), ("V1.1", *labels)):
                y = np.median(curves[arm], axis=0)[ix, k]*factor
                ax.plot(v[ix, 0], y, label=name, color=color,
                        lw=2.8 if arm == "ref" else 1.8, ls="--" if arm == "mixed16" else "-")
            ax.set_xlabel("|VGS| (V)", color=SUB)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper right",
               bbox_to_anchor=(.97, .865), ncol=len(curves), frameon=False)
    return fig


def aggregate(paths, arms):
    runs, common = {}, None
    for path in map(Path, paths):
        meta = json.loads((path/"epochs.json").read_text())
        seed = meta["config"].pop("train_seed")
        if seed in runs or meta["arms"] != list(arms) or (common is not None and meta != common):
            raise ValueError("Use distinct seeds with matching settings")
        runs[seed], common = path, meta
    if not runs:
        raise ValueError("No completed runs")
    raw = [r for path in runs.values() for r in read_rows(path, "scores.csv")]
    summary = []
    for draw in common["draws"]:
        for name in SWEEPS:
            for arm in arms:
                subset = [r for r in raw if (r["draw"], r["sweep"], r["model"]) == (draw, name, arm)]
                if len(subset) != len(runs) or {int(r["seed"]) for r in subset} != set(runs):
                    raise ValueError("Missing or duplicate scores")
                row = dict(draw=draw, sweep=name, model=arm)
                for key in ("negative", "points", *KEYS, "ID_uA", "gm_uS", "gds_uS", "gmb_uS"):
                    values = [float(r[key]) for r in subset]
                    row[key] = int(sum(values)) if key in ("negative", "points") else np.median(values)
                summary.append(row)
    return runs, raw, summary


def export(paths, dest):
    runs, raw, summary = aggregate(paths, ARMS)
    logs, stages = histories(runs)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for file, rows in (("loss", logs), ("stages", stages), ("seeds", raw), ("summary", summary)):
        train.write_csv(dest/(file+".csv"), rows)
    with PdfPages(dest/"report.pdf") as pdf:
        def save(fig, name):
            pdf.savefig(fig)
            fig.savefig(dest/(name+".png"), dpi=140)
            plt.close(fig)

        save(learning(logs), "loss")
        save(learning(logs, True), "phases")
        save(transfer(runs, 1), "nmos")
        save(transfer(runs, 5), "pmos")
    return summary
