"""Paired-seed scores and plots. All data come from saved, frozen measurements."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np

from . import data, observation as obs, train
from .depth_plots import COUNTS, INK, KEYS, SUB
from .report import read_rows

ARMS = (*obs.ARMS, "G6")
COLORS = dict(A="#B34338", B="#C57B09", C="#007C79", D="#534BC6", E="#1376B5", G6="#738999")
LABELS = dict(A="1 current", B="1 current + bias", C="16 currents",
              D="16 currents + charges", E="B standardized", G6="Previous model")


def runs_by_seed(paths):
    runs, common = {}, None
    for folder in map(Path, paths):
        meta = json.loads((folder/"observation.json").read_text())
        seed = meta["train"].pop("train_seed")
        if seed in runs or (common is not None and meta != common):
            raise ValueError("Supply unique seeds and matching experiments")
        runs[seed] = folder
        common = meta
    if not runs:
        raise ValueError("No experiments")
    return dict(sorted(runs.items())), common


def scores(runs):
    rows, sensitivity = [], []
    for seed, path in runs.items():
        anchors = read_rows(path, "anchors.csv")
        prior = read_rows(path, "prior_errors.csv")
        curves = read_rows(path, "curves.csv")
        for a in anchors:
            sensitivity.append(dict(seed=seed, **a))
        with np.load(path/"predictions.npz") as pred:
            gate = np.abs(pred["v"][0, :pred["v"].shape[1]//2, 0])
            lo = int(np.argmin(abs(gate-2.2)))
            hi = len(gate)-1
            ref = pred["ref"][:, :, 5]
            for r in read_rows(path, "comparison.csv"):
                arm = r["model"]
                row = dict(seed=seed, model=arm)
                for k, v in r.items():
                    if k not in ("polarity", "model", "parameters"):
                        row[k] = int(v) if k in COUNTS else float(v)
                gm = pred[arm][:, :, 5]
                wrong = (gm[:, hi] > gm[:, lo]) != (ref[:, hi] > ref[:, lo])
                row.update(gm_wrong=int(wrong.sum()), gm_curves=len(wrong),
                           gm_low_V=gate[lo], gm_high_V=gate[hi])
                for key in KEYS:
                    for sw in ("transfer", "output"):
                        row[key+"_"+sw] = np.median([float(c["median_nrmse"]) for c in curves
                            if c["model"] == arm and c["quantity"] == key and c["sweep"] == sw])
                row["ID_skill"] = np.median([float(a["skill"]) for a in anchors
                    if a["model"] == arm and int(a["anchor"]) in (-1, obs.ANCHOR)])
                row["ID_corr_error"] = np.median([float(p["corr_abs_error"]) for p in prior
                    if p["model"] == arm and p["point"] == "1" and p["quantity"] == "ID"])
                # Uniform empirical distributions with equal sample counts per design.
                ref_i, gen_i = pred["prior_ref"][:, :, 0], pred[arm+"_prior"][:, :, 0]
                distances = []
                for g in range(len(data.DESIGNS)):
                    mask = pred["prior_group"] == g
                    a, b = np.sort(ref_i[mask], axis=0), np.sort(gen_i[mask], axis=0)
                    distances.extend(np.abs(a-b).mean(0)/a.std(0, ddof=1))
                row["ID_W1_sigma"] = np.median(distances)
                if not np.isfinite([v for k, v in row.items() if k != "model"]).all():
                    raise ValueError("Non-finite metric")
                rows.append(row)
    summary = []
    for arm in ARMS:
        selected = [r for r in rows if r["model"] == arm]
        if len(selected) != len(runs):
            raise ValueError(f"Missing {arm} measurements")
        result = dict(model=arm)
        for k in rows[0]:
            if k not in ("model", "seed"):
                reduce = (sum if k in (*COUNTS, "gm_wrong", "gm_curves")
                          else min if k == "min_gds_S" else np.median)
                result[k] = reduce([r[k] for r in selected])
        summary.append(result)
    return rows, summary, sensitivity


def page(title, subtitle, rows=2, cols=3, *, teacher=False):
    fig, axes = plt.subplots(rows, cols, figsize=(14, 8.4), squeeze=False)
    fig.subplots_adjust(left=.075, right=.972, bottom=.095, top=.78, wspace=.30, hspace=.48)
    fig.text(.055, .932, title, fontsize=21, weight="bold", color=INK)
    fig.text(.055, .882, subtitle, fontsize=11, color=SUB)
    handles = [Line2D([], [], color=COLORS[a], lw=2.7, label=f"{a}   {LABELS[a]}") for a in ARMS]
    if teacher:
        handles.insert(0, Line2D([], [], color=INK, lw=2.7, label="V1.1"))
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(.048, .833),
               frameon=False, ncol=len(handles), labelcolor=INK, fontsize=9, columnspacing=1.5)
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DFE8EF", lw=.8)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#C0CDD7")
        ax.tick_params(colors=SUB, length=0, pad=6)
    return fig, axes


def title(ax, text):
    ax.set_title(text, loc="left", color=INK, weight="bold", fontsize=12, pad=10)


def overview(rows, summary):
    fig, axes = page("How much variation survives the encoder?",
                    "Dots show individual training seeds. Bars show medians. G6 is a reference with a larger query budget and a 2-D latent.")
    for ax, (name, key, factor, target) in zip(axes.flat, [
            ("Current NRMSE (%)", "ID_nrmse", 100, 0),
            ("Transconductance NRMSE (%)", "gm_nrmse", 100, 0),
            ("Output conductance NRMSE (%)", "gds_nrmse", 100, 0),
            ("Within-design current skill", "ID_skill", 1, 1),
            ("Prior / reference current SD", "ID_std_ratio", 1, 1),
            ("Prior distance (reference SD)", "ID_W1_sigma", 1, 0)]):
        title(ax, name)
        for i, r in enumerate(summary):
            y = r[key]*factor
            arm = r["model"]
            ax.bar(i, y, color=COLORS[arm], width=.59, alpha=.80)
            values = [s[key]*factor for s in rows if s["model"] == arm]
            ax.scatter(np.arange(len(values))*.08+i-(len(values)-1)*.04, values,
                       color=INK, edgecolors="white", linewidth=.7, s=30, zorder=3)
        ax.set_xticks(range(len(ARMS)), ARMS)
        ax.axhline(target, color=INK, ls="--", lw=1)
        ax.margins(y=.12)
    return fig


def history(runs, meta):
    cfg = meta["train"]
    labels = (("train_loss", "Training"), ("val_loss", "Validation"), ("val_kl", "Validation KL"))
    fig, axes = page("Training and validation", "Median by epoch. Shading spans the seeds. Each phase starts from the previous validation winner.")
    records = []
    for r, kind in enumerate("np"):
        for col, (metric, label) in enumerate(labels):
            ax = axes[r, col]
            title(ax, f"{kind.upper()}MOS    /    {label}")
            for arm in ARMS:
                logs = [read_rows(f/(arm+kind), "history.csv") for f in runs.values()]
                vals = np.array([[float(v[metric]) for v in log] for log in logs])
                steps = np.arange(1, vals.shape[1]+1)
                med = np.median(vals, 0)
                ax.fill_between(steps, vals.min(0), vals.max(0), color=COLORS[arm], alpha=.09)
                ax.plot(steps, med, color=COLORS[arm], lw=1.6, ls="--" if arm == "G6" else "-")
                records.extend(dict(polarity=kind, model=arm, metric=metric, epoch=k, median=y,
                                    low=a, high=b) for k, y, a, b in zip(steps, med, vals.min(0), vals.max(0)))
            for stage in (cfg["epochs"], cfg["epochs"] + cfg["tune"]):
                ax.axvline(stage+.5, color=SUB, lw=.8, ls=":")
            ax.set_yscale("log")
            ax.set_xlabel("Epoch", color=SUB)
    return fig, records


def curves(pred, seed, g):
    i = np.flatnonzero(pred["group"] == g)[0]
    k = pred["v"].shape[1]//2
    fig, axes = page(f"Electrical curves    /    {data.design(g)} µm",
                     f"Training seed {seed}, first independent device in this design. Same posterior mean across both sweeps. |VSB| = 0.5 V.",
                     teacher=True)
    for r, (section, label) in enumerate(((slice(0, k), "|VGS| (V)   at   |VDS| = 0.7 V"),
                                          (slice(k, None), "|VDS| (V)   at   |VGS| = 2.5 V"))):
        x = abs(pred["v"][i, section, r])
        for ax, (name, col, scale) in zip(axes[r], [("Drain current (mA)", 0, 1e3),
                                                  ("Transconductance (mS)", 5, 1e3),
                                                  ("Output conductance (mS)", 6, 1e3)]):
            title(ax, name)
            ref = pred["ref"][i, section, col]*scale
            ax.plot(x, ref, color=INK, lw=3, marker="o", ms=3.5)
            for arm in reversed(ARMS):
                ax.plot(x, pred[arm][i, section, col]*scale, color=COLORS[arm],
                        lw=1.5, ls="--" if arm in ("B", "D") else "-")
            ax.set_xlabel(label, color=SUB)
    return fig


def offsets(ref, current, group):
    """Center within each design. The signed reference mean also orients PMOS."""
    result = np.empty_like(ref, dtype=float)
    for g in np.unique(group):
        mask = group == g
        values = current[mask]
        result[mask] = 100 * (values-values.mean()) / ref[mask].mean()
    return result


def mismatch(pred, seed):
    gate = np.abs(pred["v"][0, :pred["v"].shape[1]//2, 0])
    j = np.argmin(abs(gate-2.2))
    fig, axes = page("Can the model tell devices of the same design apart?",
                     f"Seed {seed}, |VGS| = {gate[j]:g} V, |VDS| = 0.7 V, |VSB| = 0.5 V. "
                     "One dot per device. Both axes are centered by design and scaled by the V1.1 mean.")
    ref, group = pred["ref"][:, j, 0], pred["group"]
    x = offsets(ref, ref, group)
    ys = [offsets(ref, pred[a][:, j, 0], group) for a in ARMS]
    lim = max(np.abs(x).max(), np.abs(ys).max()) * 1.12
    for ax, arm, y in zip(axes.flat, ARMS, ys):
        title(ax, f"{arm}    /    {LABELS[arm]}")
        ax.plot([-lim, lim], [-lim, lim], ls="--", color=INK, lw=1)
        ax.axhline(0, color=SUB, lw=.7)
        ax.scatter(x, y, color=COLORS[arm], s=24, alpha=.7, linewidth=0)
        ax.set(xlim=(-lim, lim), ylim=(-lim, lim))
        ax.set_xlabel("V1.1 deviation (%)", color=SUB)
        ax.set_ylabel("Predicted (%)", color=SUB)
    return fig


def scatter(pred, seed):
    fig, axes = page("Do generated devices vary together at two biases?",
                     f"Seed {seed}, NMOS W10 L0.55 µm. Gray dots are independent V1.1 devices. Both axes use the V1.1 mean and SD for this design.")
    mask = pred["prior_group"] == 0
    ref = pred["prior_ref"][mask, :, 0]
    displayed = [("V1.1", INK, ref)] + [(a, COLORS[a], pred[a+"_prior"][mask, :, 0]) for a in ARMS]
    points = [(label, color, (x-ref.mean(0))/ref.std(0, ddof=1)) for label, color, x in displayed]
    limit = max(np.max(np.abs(x)) for _, _, x in points)*1.08
    for ax, (label, color, x) in zip(axes.flat, points[1:]):
        ax.scatter(points[0][2][:, 0], points[0][2][:, 1], color=INK, s=15, alpha=.35)
        title(ax, f"{label}      r = {np.corrcoef(x.T)[0, 1]:.3f}")
        ax.axvline(0, color=SUB, lw=.7)
        ax.axhline(0, color=SUB, lw=.7)
        ax.scatter(x[:, 0], x[:, 1], color=color, s=21, alpha=.78, linewidth=0)
        ax.set(xlim=(-limit, limit), ylim=(-limit, limit))
        ax.set_xlabel("ID at (1.2, 0.1, 0) V", color=SUB)
        ax.set_ylabel("ID at (2.8, 2.5, 0.5) V", color=SUB)
    return fig


def sensitivity_plot(records):
    fig, axes = page("Does the choice of one observation matter?",
                     "Each point uses just one current. Medians across designs, then seeds. Index 10 is the fixed evaluation bias. Current errors use a joint sweep peak.",
                     rows=1, cols=2)
    for ax, (key, factor, name) in zip(axes.flat, [("skill", 1, "Within-design skill   /   target 1"),
                                                  ("nrmse", 100, "Both sweeps together   /   current NRMSE (%)")]):
        title(ax, name)
        for arm in ARMS:
            chosen = [a for a in records if a["model"] == arm]
            seeds = sorted(set(a["seed"] for a in chosen))
            def metric(j):
                return factor*np.median([np.median([float(a[key]) for a in chosen if a["seed"] == seed
                                                    and int(a["anchor"]) == j]) for seed in seeds])
            if arm in obs.SINGLE:
                ax.plot([metric(j) for j in range(data.N_OBS)], color=COLORS[arm], marker="o", ms=5)
            else:
                ax.axhline(metric(-1), color=COLORS[arm], ls="--", lw=1.6)
        ax.set_xticks(range(data.N_OBS))
        ax.axvspan(obs.ANCHOR-.25, obs.ANCHOR+.25, color=SUB, alpha=.12)
        ax.set_xlabel("Observation index   /   see anchors.csv", color=SUB)
    return fig


def export(paths, dest):
    runs, meta = runs_by_seed(paths)
    raw, summary, anchors = scores(runs)
    dest = Path(dest)
    dest.mkdir(exist_ok=True, parents=True)
    for r in anchors:
        j = int(r["anchor"])
        v = data.OBS[j][:3] if j >= 0 else ("",)*3
        r.update(abs_VGS=v[0], abs_VDS=v[1], abs_VSB=v[2])
    for name, rows in (("seeds", raw), ("summary", summary), ("anchors", anchors)):
        train.write_csv(dest/(name+".csv"), rows)
    seed = next(iter(runs))
    with PdfPages(dest/"report.pdf") as pdf, np.load(runs[seed]/"predictions.npz") as pred:
        def write(fig, name):
            pdf.savefig(fig)
            fig.savefig(dest/(name+".png"), dpi=138)
            plt.close(fig)
        write(overview(raw, summary), "summary")
        write(mismatch(pred, seed), "mismatch")
        fig, records = history(runs, meta)
        train.write_csv(dest/"loss.csv", records)
        write(fig, "loss")
        write(curves(pred, seed, 0), "nmos")
        write(curves(pred, seed, 4), "pmos")
        write(scatter(pred, seed), "prior")
        write(sensitivity_plot(anchors), "anchors")
