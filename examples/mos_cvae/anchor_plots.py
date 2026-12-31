"""Plots for the paired single-anchor CVAE study."""
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from . import single_device as exp

COLORS = ("#c4612d", "#007c7f")
INK = "#17324a"
TITLES = ("256 × 3 Tanh", "128 × 9 residual Tanh")
TASKS = ("V", exp.GM_TASK)
NAMES = ("ID only", "ID + gm")


def draw_report(dest, bias, history, pairs, examples, seed):
    def canvas(title, note, rows, cols):
        fig, axes = plt.subplots(rows, cols, figsize=(13, 8), squeeze=False)
        fig.subplots_adjust(top=.805, bottom=.087, left=.084, right=.963, wspace=.28, hspace=.36)
        fig.text(.05, .932, title, fontsize=20, weight="bold", color=INK)
        fig.text(.05, .88, note, fontsize=11.5, color="#46647d")
        for ax in axes.flat:
            ax.spines[["right", "top"]].set_visible(False)
            ax.grid(alpha=.16)
            ax.tick_params(labelsize=9, colors=INK)
        return fig, axes

    def save(fig, name):
        fig.savefig(dest/f"{name}.png", dpi=145)
        pdf.savefig(fig)
        plt.close(fig)

    with PdfPages(dest/"plots.pdf") as pdf:
        g, d, b, _ = bias.T
        fig, axes = canvas("Decoder training queries    /    NMOS",
                           f"{len(g):,} biases at 300.15 K. Source grounded. "
                           "Star marks the encoder observation, outside the query set.", 2, 2)
        for ax, x, y, xlabel, ylabel, obs in [
                (axes[0, 0], g, d, "VGS", "VDS", (1.5, 1.8)),
                (axes[0, 1], d, b, "VDS", "VSB", (1.8, 0.))]:
            ax.scatter(x, y, s=9, alpha=.57, color=COLORS[1])
            ax.scatter(*obs, s=170, color=COLORS[0], marker="*", edgecolors=INK, lw=.7)
            ax.set(xlabel=xlabel+" (V)", ylabel=ylabel+" (V)", xlim=(-.08, 3.36), ylim=(-.11, 3.37))
        for ax, x, title in zip(axes[1], (g+b, d+b), ("VGB = VGS + VSB", "VDB = VDS + VSB")):
            ax.hist(x, bins=np.linspace(0., 6.6, 31), color="#567996", rwidth=.9)
            ax.axvline(3.3, color=COLORS[0], linestyle="--", label="3.3 V")
            ax.set(xlabel=title+" (V)", ylabel="Query count", xlim=(0, 6.6))
            ax.legend(frameon=False)
        save(fig, "voltage")

        fig, axes = canvas("Learning at one observation bias",
                           "ID only (orange) vs ID + gm (teal). Median across seeds, shading spans all runs.",
                           2, 2)
        for col, arm in enumerate(exp.GM_ARMS):
            axes[0, col].set_title(TITLES[col], color=INK)
            for j, task in enumerate(TASKS):
                entries = [r for r in history if r["task"] == task and r["arm"] == arm]
                steps = sorted(set(r["step"] for r in entries))
                for row, k in enumerate(("train", "val")):
                    vals = np.array([r[k] for r in entries]).reshape(-1, len(steps))
                    ax = axes[row, col]
                    ax.semilogy(steps, np.median(vals, axis=0), color=COLORS[j], label=NAMES[j])
                    ax.fill_between(steps, vals.min(0), vals.max(0), color=COLORS[j], alpha=.12)
            axes[1, col].set_xlabel("Adam updates")
            axes[0, col].legend(frameon=False)
        axes[0, 0].set_ylabel("Training loss")
        axes[1, 0].set_ylabel("Validation loss")
        save(fig, "loss")

        fig, axes = canvas("Do we recover variation across transistors?",
                           "Each line pairs one training seed. For both metrics the ideal value is 1. "
                           "Circles are the original draw, triangles the fresh draw.", 2, 2)
        for col, arm in enumerate(exp.GM_ARMS):
            axes[0, col].set_title(TITLES[col], color=INK)
            for row, key in enumerate(("skill", "spread")):
                ax = axes[row, col]
                ax.axhline(1., c=INK, ls=":", alpha=.65)
                for r in pairs:
                    if r["arm"] == arm:
                        y = [r["id_"+key], r["both_"+key]]
                        ax.plot([0, 1], y, lw=1.2, alpha=.45, c=INK)
                        ax.scatter([0, 1], y, c=COLORS, marker="o" if r["draw"] == "original" else "^")
                ax.set_xticks([0, 1], NAMES)
                ax.set_xlim(-.2, 1.2)
        axes[0, 0].set_ylabel("Variation score")
        axes[1, 0].set_ylabel("Predicted / reference spread")
        save(fig, "variation")

        fig, axes = canvas("Per-device current deviations    /    fresh draw",
                           f"Seed {seed}. Subtract the mean at each voltage. "
                           "Dashed line indicates agreement with V1.1. All values in µA.", 2, 2)
        ref = examples["V1.1"]["id"]
        x = (ref-ref.mean(0))*1e6
        limit = 1.04*max(np.abs(r["id"]-r["id"].mean(0)).max()*1e6 for r in examples.values())
        for i, arm in enumerate(exp.GM_ARMS):
            for j, task in enumerate(TASKS):
                ax = axes[i, j]
                y = examples[arm, task]["id"]
                ax.plot([-limit, limit], [-limit, limit], color=INK, ls="--", lw=1.)
                ax.scatter(x, (y-y.mean(0))*1e6, s=2, alpha=.16, color=COLORS[j], rasterized=True)
                ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal")
                if j == 0:
                    ax.set_ylabel(TITLES[i]+"\nPredicted ΔI")
                if i == 0:
                    ax.set_title(NAMES[j], color=INK)
                else:
                    ax.set_xlabel("V1.1  ΔI")
        save(fig, "scatter")


        for arm, title in zip(exp.GM_ARMS, TITLES):
            fig, axes = canvas(title+"    /    transfer curves",
                               f"First fresh NMOS, seed {seed}. VSB = 0.5 V. V1.1 (black), "
                               "ID only (orange) and ID + gm (teal).",
                               3, 3)
            for i, (key, label, scale) in enumerate([
                    ("id", "ID (mA)", 1e3), ("gm", "gm (mS)", 1e3), ("gds", "gds (µS)", 1e6)]):
                for j, vd in enumerate((.05, .7, 1.8)):
                    ax = axes[i, j]
                    for k, name in enumerate(((arm, "V"), (arm, exp.GM_TASK), "V1.1")):
                        y = np.split(examples[name][key][0], 4)[j]*scale
                        x = np.linspace(0., 3.3, len(y))
                        if k == 2:
                            ax.plot(x, y, c=INK, lw=.9, marker="o", ms=3., mfc="white",
                                    markevery=max(1, len(x)//15))
                        else:
                            ax.plot(x, y, c=COLORS[k], lw=1.9, ls="--" if k == 0 else "-")
                    if i == 0:
                        ax.set_title(f"VDS = {vd} V", color=INK)
                    if j == 0:
                        ax.set_ylabel(label)
                    if i == 2:
                        ax.set_xlabel("VGS (V)")
                    ax.set_xlim(0., 3.3)
            save(fig, "transfer-"+arm)
