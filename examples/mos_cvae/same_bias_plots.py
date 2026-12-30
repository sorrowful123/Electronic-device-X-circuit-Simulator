"""Paired comparisons for one-point supervision and the historical B/E protocols."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from . import data, model, observation, train
from .depth_plots import COUNTS, INK, SUB
from .report import read_rows
from .same_bias import ARMS

LABELS = ("B16", "B1x", "B1=", "E16", "E1x", "E1=")
PALETTE = ("#536886", "#D27B24", "#008878", "#849BC1", "#9F4923", "#5745A5")
COLOR = dict(zip(ARMS, PALETTE))


def scores(runs):
    return _scores(runs, ARMS)


def _scores(runs, arms):
    rows = []
    for seed, path in runs.items():
        grid = read_rows(path, "grid.csv")
        comparisons = read_rows(path, "comparison.csv")
        if [r["model"] for r in comparisons] != list(arms):
            raise ValueError("Incomplete comparison")
        with np.load(path/"predictions.npz") as pred:
            for result in comparisons:
                arm = result["model"]
                row = dict(seed=seed, model=arm)
                for k, value in result.items():
                    if k not in ("model", "polarity", "parameters"):
                        row[k] = int(value) if k in COUNTS else float(value)
                selected = [v for v in grid if v["model"] == arm]
                if len(selected) != len(data.DESIGNS):
                    raise ValueError("Incomplete bias grid")
                for key in ("same_error", "same_skill", "other_error", "other_skill"):
                    row[key] = np.median([float(v[key]) for v in selected])
                # Transfer from a single, pre-selected observation to both sweeps.
                skill, distances = [], []
                for g in range(len(data.DESIGNS)):
                    q = pred["group"] == g
                    skill.append(observation.skill(pred["ref"][q, :, 0], pred[arm][q, :, 0]))
                    p = pred["prior_group"] == g
                    ref = np.sort(pred["prior_ref"][p, :, 0], 0)
                    gen = np.sort(pred[arm+"_prior"][p, :, 0], 0)
                    distances.extend(np.abs(ref-gen).mean(0)/ref.std(0, ddof=1))
                row["sweep_skill"] = np.median(skill)
                row["W1_sigma"] = np.median(distances)
                if not np.isfinite([v for k, v in row.items() if k != "model"]).all():
                    raise ArithmeticError("Non-finite metric")
                rows.append(row)
    summary = []
    for arm in arms:
        group = [r for r in rows if r["model"] == arm]
        record = dict(model=arm)
        for k in group[0]:
            if k not in ("seed", "model"):
                reduce = sum if k in COUNTS else min if k == "min_gds_S" else np.median
                record[k] = reduce([r[k] for r in group])
        summary.append(record)
    return rows, summary


def page(title, caption, *, rows=2):
    fig, axes = plt.subplots(rows, 3, figsize=(14, 8.4))
    fig.subplots_adjust(left=.073, right=.967, bottom=.085, top=.782, wspace=.31, hspace=.46)
    fig.text(.055, .929, title, color=INK, size=21, weight="bold")
    fig.text(.055, .884, caption, color=SUB, size=11)
    fig.text(.055, .842, "B   scaled current      E   standardized current        |        "
             "16   broad queries      1x   one different bias      1=   same bias", color=SUB, size=10)
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DEE7EE", lw=.7)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#C3CFD9")
        ax.tick_params(colors=SUB, length=0, pad=5)
    return fig, axes


def heading(ax, text):
    ax.set_title(text, loc="left", color=INK, weight="bold", size=12, pad=10)


def bars(raw, summary, *, electrical=False):
    if electrical:
        title = "Electrical fidelity and circuit checks"
        caption = "Fixed posterior for both sweeps. Prior SD targets 1. Counts are summed over seeds. DC uses one inverter pair."
        keys = [("Transconductance error (%)", "gm_nrmse", 100),
                ("Output conductance error (%)", "gds_nrmse", 100),
                ("Gate charge error (%)", "QG_nrmse", 100),
                ("Generated / reference current SD", "ID_std_ratio", 1),
                ("Confirmed negative slopes", "negative_confirmed", 1),
                ("Failed DC points", "dc_failed", 1)]
    else:
        title = "Does a single observation transfer to other biases?"
        caption = "Current error uses peak-normalized RMSE. Within-design skill targets 1. Bars show medians. Dots show individual training seeds."
        keys = [(label+"   /   error (%)", name, 100) for label, name in
                zip(("Same bias", "Other grid biases", "Held-out sweeps"),
                    ("same_error", "other_error", "ID_nrmse"))]
        keys += [(label+"   /   skill", name, 1) for label, name in
                 zip(("Same bias", "Other grid biases", "Held-out sweeps"),
                     ("same_skill", "other_skill", "sweep_skill"))]
    fig, axes = page(title, caption)
    for ax, (text, key, factor) in zip(axes.flat, keys):
        heading(ax, text)
        for i, r in enumerate(summary):
            ax.bar(i, factor*r[key], color=PALETTE[i], width=.63, alpha=.86)
            if key not in COUNTS:
                y = [factor*u[key] for u in raw if u["model"] == r["model"]]
                ax.scatter(i+.07*(np.arange(len(y))-(len(y)-1)/2), y, s=27,
                           edgecolors="white", linewidths=.7, color=INK, zorder=3)
        ax.set_xticks(range(6), LABELS)
        ax.axhline(0., color=SUB, lw=.85)
        if key == "ID_std_ratio" or key.endswith("_skill"):
            ax.axhline(1., ls="--", color=INK, lw=1)
        ax.margins(y=.13)
    return fig


def history(runs, meta):
    fig, axes = page("Training and common validation",
                     "Per-epoch median. Shading spans seeds. Training targets differ. All models use the same 48-point validation task.")
    logs = []
    for r, suffix in enumerate("np"):
        for arm, label in zip(ARMS, LABELS):
            records = [read_rows(path/(arm+suffix), "history.csv") for path in runs.values()]
            for ax, metric, name in zip(axes[r], ("train_loss", "val_loss", "val_kl"),
                                         ("Training", "Validation", "Validation KL")):
                heading(ax, f"{suffix.upper()}MOS   /   {name}")
                y = np.array([[float(row[metric]) for row in run] for run in records])
                x = np.arange(1, y.shape[1]+1)
                median = np.median(y, axis=0)
                ax.fill_between(x, y.min(0), y.max(0), color=COLOR[arm], alpha=.08)
                ax.plot(x, median, label=label, color=COLOR[arm], lw=1.5,
                        ls="--" if arm.startswith("B") else "-")
                logs.extend(dict(polarity=suffix, model=arm, metric=metric, epoch=i,
                                 median=m, low=a, high=b)
                            for i, m, a, b in zip(x, median, y.min(0), y.max(0)))
        for ax in axes[r]:
            for x in (meta["train"]["epochs"], meta["train"]["epochs"]+meta["train"]["tune"]):
                ax.axvline(x+.5, ls=":", lw=1, color=SUB)
            ax.set_yscale("log")
            ax.set_xlabel("Epoch", color=SUB)
    axes[0, 0].legend(ncol=3, frameon=False, fontsize=8, loc="upper right")
    return fig, logs


def curves(pred, seed, g):
    i = np.flatnonzero(pred["group"] == g)[0]
    k = pred["v"].shape[1]//2
    fig, axes = page(f"Electrical sweeps   /   {data.design(g)} µm",
                     f"First test device of this design, seed {seed}. Fixed posterior mean from grid point {model.ANCHOR}. "
                     "Dark line is V1.1. Dashed lines use B, solid lines use E.")
    for r, section in enumerate((slice(0, k), slice(k, None))):
        x = abs(pred["v"][i, section, r])
        for ax, (col, name) in zip(axes[r], ((0, "Drain current (mA)"),
                                             (5, "Transconductance (mS)"),
                                             (6, "Output conductance (mS)"))):
            heading(ax, name)
            ax.plot(x, pred["ref"][i, section, col]*1e3, color=INK, lw=2.7, label="V1.1")
            for arm, label in zip(ARMS, LABELS):
                ax.plot(x, pred[arm][i, section, col]*1e3, lw=1.45, color=COLOR[arm],
                        ls="--" if arm.startswith("B") else "-", label=label)
            ax.set_xlabel(("|VGS| (V), |VDS| = 0.7 V", "|VDS| (V), |VGS| = 2.5 V")[r], color=SUB)
    axes[0, 0].legend(ncol=2, frameon=False, fontsize=8)
    return fig


def spread(grid, seed):
    j = model.ANCHOR
    fig, axes = page("At the observed bias   /   device-to-device differences",
                     f"Seed {seed}, |VGS| = 1.5 V, |VDS| = 1.8 V, VSB = 0 V. Center each design. "
                     "Both axes use the signed V1.1 design mean.")
    def centered(values):
        result = np.empty_like(values)
        for g in range(len(data.DESIGNS)):
            m = grid["group"] == g
            result[m] = 100*(values[m]-values[m].mean())/grid["ref"][m, j].mean()
        return result
    x = centered(grid["ref"][:, j])
    ys = [centered(grid[arm][:, j, j]) for arm in ARMS]
    lim = 1.08*max(np.abs(x).max(), np.abs(ys).max())
    for ax, label, color, y in zip(axes.flat, LABELS, PALETTE, ys):
        heading(ax, label)
        ax.plot([-lim, lim], [-lim, lim], color=INK, lw=1, ls="--")
        ax.scatter(x, y, s=23, color=color, alpha=.78, linewidths=0)
        ax.set(xlim=(-lim, lim), ylim=(-lim, lim))
        ax.set_xlabel("V1.1 deviation (%)", color=SUB)
        ax.set_ylabel("Predicted (%)", color=SUB)
    return fig


def export(paths, dest):
    runs, common = {}, None
    for path in map(Path, paths):
        meta = json.loads((path/"pairing.json").read_text())
        seed = meta["train"].pop("train_seed")
        if seed in runs or (common is not None and meta != common):
            raise ValueError("Supply distinct seeds with matched settings")
        runs[seed] = path
        common = meta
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

        save(bars(raw, summary), "comparison")
        with np.load(runs[seed]/"grid.npz") as arrays:
            save(spread(arrays, seed), "spread")
        save(bars(raw, summary, electrical=True), "electrical")
        fig, logs = history(runs, common)
        train.write_csv(dest/"loss.csv", logs)
        save(fig, "loss")
        with np.load(runs[seed]/"predictions.npz") as arrays:
            save(curves(arrays, seed, 0), "nmos")
            save(curves(arrays, seed, 4), "pmos")
    return summary
