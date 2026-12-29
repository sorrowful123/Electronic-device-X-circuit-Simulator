"""Plots for paired decoder runs. Derivatives always come from one checkpoint."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np

from .data import DESIGNS
from .depth import ARMS
from .evaluate import NAMES
from .report import read_rows
from .train import write_csv

INK, SUB, PAPER = "#132D43", "#446175", "#F4F8FA"
COLORS = {5: "#007B77", 7: "#C15B0B", 9: "#7650B5"}
PAIRS = tuple((f"G{i}", f"G{i+3}") for i in (1, 2, 3))
COUNTS = ("dc_points", "dc_failed", "failed_cycle", "failed_negative_J",
          "negative_confirmed", "screened")
KEYS = ("ID", "gm", "gds", "gmb", "QG", "CGD")
XLABELS = ("|VGS| (V)   ·   |VDS| = 0.7 V", "|VDS| (V)   ·   |VGS| = 2.5 V")


def read_runs(paths):
    runs, match = {}, None
    for path in map(Path, paths):
        meta = json.loads((path/"depth.json").read_text())
        seed = meta["train"].pop("train_seed")
        if seed in runs or (match is not None and match != meta):
            raise ValueError("Use distinct seeds with otherwise identical experiments")
        runs[seed] = path
        match = meta
    if not runs:
        raise ValueError("No experiments")
    return dict(sorted(runs.items())), match


def scores(runs):
    """Retain each seed's scores, including separate transfer and output sweeps."""
    raw = []
    for seed, path in runs.items():
        curves = read_rows(path, "curves.csv")
        for r in read_rows(path, "comparison.csv"):
            entry = dict(seed=seed, model=r["model"], params_per_decoder=int(r["parameters"])//2)
            for k, v in r.items():
                if k not in ("model", "polarity", "parameters"):
                    entry[k] = int(v) if k in COUNTS else float(v)
            for sweep in ("transfer", "output"):
                for name in KEYS:
                    vals = [float(row["median_nrmse"]) for row in curves
                            if row["model"] == r["model"] and row["quantity"] == name
                            and row["sweep"] == sweep and row["median_nrmse"]]
                    entry[name+"_"+sweep] = np.median(vals)
            raw.append(entry)
    summary = []
    for arm in ARMS:
        rows = [r for r in raw if r["model"] == arm]
        value = dict(model=arm, layers=ARMS[arm][0], residual=int(ARMS[arm][1]),
                     params_per_decoder=rows[0]["params_per_decoder"])
        for key in rows[0]:
            if key in value or key == "seed":
                continue
            fn = sum if key in COUNTS else min if key == "min_gds_S" else np.median
            value[key] = fn([r[key] for r in rows])
        summary.append(value)
    return raw, summary


def losses(runs, meta):
    cfg = meta["train"]
    length = cfg["epochs"] + cfg["tune"] + meta["extra"]
    result = []
    for polarity in ("N", "P"):
        for arm in ARMS:
            curves = [read_rows(path/(arm+polarity.lower()), "history.csv") for path in runs.values()]
            if any(len(c) != length for c in curves):
                raise ValueError(f"Incomplete history for {arm} {polarity}")
            for i, epochs in enumerate(zip(*curves)):
                row = dict(model=arm, polarity=polarity, phase=epochs[0]["phase"], epoch=i+1)
                for part in ("train_loss", "val_loss", "val_conductance", "val_capacitance"):
                    row[part] = np.median([float(e[part]) for e in epochs])
                result.append(row)
    return result


def style(arm):
    if arm == "ref":
        return dict(color=INK, marker="o", markersize=4.2, markeredgecolor="white",
                    markeredgewidth=.55, lw=.8, zorder=6)
    d, residual = ARMS[arm]
    return dict(color=COLORS[d], lw=1.9 if residual else 1.6,
                ls="-" if residual else (0, (3.5, 2)), alpha=.91, zorder=3 if residual else 4)


def canvas(title, detail, cols=3, *, legend=True, ref=False):
    fig, axes = plt.subplots(2, cols, figsize=(14, 8.4), facecolor=PAPER)
    fig.subplots_adjust(left=.074, right=.971, bottom=.095, top=.80 if legend else .85,
                        hspace=.54, wspace=.29)
    fig.text(.042, .944, title, fontsize=20, color=INK, weight="bold")
    fig.text(.043, .906, detail, fontsize=11, color=SUB)
    if legend:
        handles = [Line2D([], [], **style(a), label=f"{a}   {d}L " + ("residual" if r else "plain"))
                   for a, (d, r) in ARMS.items()]
        if ref:
            handles.insert(0, Line2D([], [], **style("ref"), label="V1.1"))
        fig.legend(handles=handles, ncol=len(handles), loc="upper left",
                   bbox_to_anchor=(.041, .89), borderaxespad=0, labelcolor=INK,
                   handlelength=2.6, handletextpad=.55, columnspacing=1.6, frameon=False)
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(color="#E1E9EF", linewidth=.75)
        ax.tick_params(colors=SUB, labelsize=9.5, length=0, pad=6)
        ax.spines[:].set_visible(False)
        ax.xaxis.label.set_color(SUB)
        ax.yaxis.label.set_color(SUB)
        ax.margins(x=.02, y=.10)
    return fig, axes


def heading(ax, title):
    ax.set_title(title, loc="left", size=12, color=INK, weight="bold", pad=9)


def shared_y(axes):
    lo, hi = zip(*(ax.get_ylim() for ax in axes))
    for ax in axes:
        ax.set_ylim(min(lo), max(hi))


def run_count(n):
    return f"{n} run" if n == 1 else f"{n} runs"


def loss_plot(rows, meta, seeds, *, derivatives=False):
    cfg = meta["train"]
    a, b = cfg["epochs"], cfg["epochs"]+cfg["tune"]
    panels = (("train_loss", "Training"), ("val_loss", "Validation"))
    label = "Learning curves    /    G1–G6"
    if derivatives:
        panels = (("val_conductance", "Conductance"), ("val_capacitance", "Charge Jacobian"))
        label = "Validation losses    /    derivative terms before weighting"
    fig, axes = canvas(label, f"Median across {run_count(len(seeds))} per polarity    •    logarithmic scale"
                       f"    •    vertical lines mark optimizer restarts after epochs {a} and {b}", 2)
    for j, sign in enumerate("NP"):
        for i, (field, title) in enumerate(panels):
            ax = axes[i, j]
            for arm in ARMS:
                vals = [r[field] for r in rows if r["model"] == arm and r["polarity"] == sign]
                ax.semilogy(np.arange(1, len(vals)+1), vals, **style(arm))
            for boundary in (a, b):
                ax.axvline(boundary+.5, color=SUB, lw=1, ls=":")
            heading(ax, f"{sign}MOS   /   {title}")
            ax.set(xlabel="Epoch", ylabel="Normalized MSE" if derivatives else "Total loss")
    shared_y(list(axes.flat))
    return fig


def electrical_plot(path, group=1, device_index=0, *, paired=False):
    """One actual device per plot. PMOS uses signed currents, charges and partials."""
    path = Path(path)
    seed = json.loads((path/"depth.json").read_text())["train"]["train_seed"]
    kind, w, length = DESIGNS[group]
    with np.load(path/"predictions.npz") as data:
        idx = np.flatnonzero(data["group"] == group)[device_index]
        v = data["v"][idx]
        y = {arm: data[arm][idx] for arm in (*ARMS, "ref")}
    k = len(v)//2
    title = "Conductance by depth" if paired else "Transfer and output characteristics"
    fig, axes = canvas(f"{kind.upper()}MOS    /    {title}",
                       f"W/L = {w}/{length:g} µm    •    test device {device_index+1}"
                       f"    •    run {seed}    •    300.15 K    •    |VSB| = 0.5 V"
                       "    •    fixed posterior mean    •    signed values", ref=True)
    fields = [("gm",)*3, ("gds",)*3] if paired else [("ID", "gm", "QG"), ("ID", "gds", "CGD")]
    units = dict(ID=("Drain current", "mA", 1e3), gm=("Transconductance", "mS", 1e3),
                 gds=("Output conductance", "mS", 1e3), QG=("Gate charge", "fC", 1e15),
                 CGD=("∂QG / ∂VD", "fF", 1e15))
    for i, s in enumerate((slice(0, k), slice(k, None))):
        x = abs(v[s, i])
        for j, field in enumerate(fields[i]):
            ax = axes[i, j]
            label, unit, scale = units[field]
            arms = PAIRS[j] if paired else ARMS
            for arm in (*arms, "ref"):
                ax.plot(x, y[arm][s, NAMES.index(field)]*scale, **style(arm))
            heading(ax, f"{5+2*j} layers   /   {arms[0]} + {arms[1]}" if paired else label)
            ax.set(xlabel=XLABELS[i], ylabel=f"{field} ({unit})")
        if paired:
            shared_y(axes[i])
    return fig


def bias_errors(ref, pred):
    """Absolute error relative to each device's peak over the selected sweep."""
    peak = np.max(abs(ref), axis=1, keepdims=True)
    return np.divide(abs(pred-ref), peak, where=peak > 0, out=np.full_like(ref, np.nan))


def bias_plot(runs):
    """Pointwise median over devices and runs. Separate the two types of sweep."""
    fields = (("ID", "gm", "gmb"), ("ID", "gds", "CGD"))
    errors = {(a, i, key): [] for a in ARMS for i, group in enumerate(fields) for key in group}
    for path in runs.values():
        with np.load(path/"predictions.npz") as data:
            ref = data["ref"]
            k = ref.shape[1]//2
            x = abs(data["v"][0, :k, 0])
            for arm in ARMS:
                pred = data[arm]
                for i, group in enumerate(fields):
                    for field in group:
                        idx = (slice(None), slice(i*k, (i+1)*k), NAMES.index(field))
                        errors[arm, i, field].append(bias_errors(ref[idx], pred[idx]))
    fig, axes = canvas("Where the curves differ    /    error by bias",
                       f"Median absolute error over {len(ref)} test devices × {run_count(len(runs))}"
                       "    •    normalized by each device’s V1.1 peak on that sweep")
    for i, group in enumerate(fields):
        for ax, field in zip(axes[i], group):
            for arm in ARMS:
                values = np.nanmedian(np.vstack(errors[arm, i, field]), axis=0)
                ax.plot(x, values*100, **style(arm))
            heading(ax, ("Transfer" if not i else "Output") + "   /   " + field)
            ax.set(xlabel=XLABELS[i], ylabel="Error (% of peak)")
            ax.set_ylim(bottom=0)
    return fig


def metrics_plot(raw, summary):
    n = len(raw)//len(summary)
    fig, axes = canvas("Held-out reconstruction    /    normalized curve error",
                       f"Bars show median error (%) over {run_count(n)}    •    dots show each run"
                       "    •    plain on the left, residual on the right    •    lower is better",
                       legend=False)
    for ax, key, title in zip(axes.flat, KEYS,
            ("Drain current   /   ID", "Transconductance   /   gm", "Output conductance   /   gds",
             "Body transconductance   /   gmb", "Gate charge   /   QG", "Gate–drain derivative   /   CGD")):
        heading(ax, title)
        ax.grid(axis="x", visible=False)
        field = key+"_nrmse"
        labels = []
        top = 0.
        for j, pair in enumerate(PAIRS):
            for side, arm in enumerate(pair):
                x = 3*j+side
                labels.append(arm)
                color = COLORS[ARMS[arm][0]]
                scores = [r[field]*100 for r in raw if r["model"] == arm]
                median = next(r[field]*100 for r in summary if r["model"] == arm)
                ax.bar(x, median, width=.84, color=color, alpha=.94 if side else .42)
                offsets = .31*((np.arange(n)+.5)/n-.5)
                ax.scatter(x+offsets, scores, s=20, c=INK, linewidth=.6, edgecolors="white", zorder=4)
                value = f"{median:.2f}" if median < 10 else f"{median:.1f}"
                ax.annotate(value, (x, max(scores)), xytext=(2 if side else -2, 6), textcoords="offset points",
                            ha="center", color=INK, size=10, weight="bold")
                top = max(top, max(scores))
        ax.set_xticks((0, 1, 3, 4, 6, 7), labels)
        ax.set_ylim(0, 1.22*top)
        for x, label in zip((.5, 3.5, 6.5), ("5 layers", "7 layers", "9 layers")):
            ax.text(x, -.205, label, transform=ax.get_xaxis_transform(), ha="center", color=SUB)
    return fig


def export(paths, folder):
    runs, meta = read_runs(paths)
    raw, summary = scores(runs)
    history = losses(runs, meta)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, rows in (("summary", summary), ("seeds", raw), ("loss", history)):
        write_csv(folder/(name+".csv"), rows)
    first = next(iter(runs.values()))
    with PdfPages(folder/"report.pdf", metadata={"Title": "MOS CVAE | G1–G6"}) as pdf:
        def save(name, fig):
            fig.savefig(folder/(name+".png"), dpi=145)
            pdf.savefig(fig)
            plt.close(fig)

        save("metrics", metrics_plot(raw, summary))
        save("loss", loss_plot(history, meta, runs))
        save("derivatives", loss_plot(history, meta, runs, derivatives=True))
        save("bias", bias_plot(runs))
        for name, group in (("nmos", 1), ("pmos", 7)):
            save(name, electrical_plot(first, group))
            save(name+"-pairs", electrical_plot(first, group, paired=True))
