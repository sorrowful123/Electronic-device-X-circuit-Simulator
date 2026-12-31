"""Render comparable scales across Decoder architectures, observations and seeds."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

from .bias_maps import AXIS, SEEDS, aggregate

INK = "#132f47"
SUB = "#486479"
DIVERGE = LinearSegmentedColormap.from_list(
    "bias", ["#172f75", "#2669a5", "#78b7cf", "#f7f8f4", "#f6b871", "#ce5632", "#871a37"])
SPREAD = LinearSegmentedColormap.from_list(
    "spread", ["#f4f8f6", "#b0e2d8", "#4dadab", "#176881", "#132c52"])
TITLES = ("Mean current residual", "Mean transconductance residual",
          "Mean output conductance residual", "Device spread of current residuals")
SYMBOLS = (r"$\Delta I_D$", r"$\Delta g_m$", r"$\Delta g_{ds}$", r"$s(\Delta I_D)$")
UNITS = ("µA", "µS", "µS", "µA")
MODELS = {"B": "256 × 3 Tanh", "D": "128 × 9 residual Tanh"}
OBS = {"Vgm": "ID + gm", "V": "ID only"}


def page(title, info, number):
    fig = plt.figure(figsize=(13.6, 9), facecolor="white")
    fig.text(.052, .948, "MOSFET    /    CVAE     +     V1.1       •       16     /     BIAS MAPS",
             size=11, color="#007876", weight="bold")
    fig.text(.947, .948, f"{number:02d}", size=12, color=SUB, ha="right")
    fig.text(.05, .89, title, size=21, color=INK, weight="bold")
    fig.text(.052, .852, info, size=11.7, color=SUB)
    fig.text(.052, .026, "NMOS    ·    W 10 µm    /    L 0.55 µm    /    300.15 K    /    VSB 0.5 V"
             "                       64 devices    ·    50 mV grid    ·    posterior mean", size=10, color=SUB)
    return fig


def panel(fig, pos, field, k, limit, title, *, mark=False):
    x, y, w, h = pos
    ax = fig.add_axes(pos)
    ax.set_title(title, loc="left", color=INK, fontsize=12, pad=9, weight="bold")
    low = 0 if k == 3 else -limit
    levels = np.linspace(low, limit, 29)
    art = ax.contourf(AXIS, AXIS, field, levels, cmap=SPREAD if k == 3 else DIVERGE)
    if np.ptp(field) > 0:
        ax.contour(AXIS, AXIS, field, levels[2::4], colors=INK, alpha=.26, linewidths=.45)
    if mark:
        d, g = np.unravel_index(abs(field).argmax(), field.shape)
        ax.plot(AXIS[g], AXIS[d], marker="o", ms=6.5, mec=INK, mfc="white", clip_on=False)
        ax.text(.025, .947, f"peak   {field[d,g]:+.1f} {UNITS[k]}    ({AXIS[g]:.2f}, {AXIS[d]:.2f}) V",
                color=INK, size=9.5, va="center", transform=ax.transAxes,
                bbox=dict(boxstyle="round,pad=.28", fc="white", ec="none", alpha=.91))
    ticks = [0, .5, 1, 1.5, 2, 2.5, 3.0, 3.3] if w > .3 else [0, 1, 2, 3.3]
    ax.set(xticks=ticks, yticks=ticks, xlabel=r"$V_{GS}$ (V)", ylabel=r"$V_{DS}$ (V)")
    for spine in ax.spines.values():
        spine.set_color("#96a7b4")
    ax.tick_params(colors=SUB, labelsize=9)
    bar = fig.colorbar(art, cax=fig.add_axes((x+w+.011, y, .009, h)),
                       ticks=np.linspace(low, limit, 5), format="%g")
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=SUB, length=0, labelsize=9)
    bar.ax.set_title(UNITS[k], color=INK, size=10, pad=9)


def sections(ref, runs, number):
    fig = page("Current and slope along a drain sweep",
               "ID + gm observation. Lines average devices and training seeds. "
               "Shading spans the three seed means. Zoomed to the first 1.5 V.", number)
    colors = {"B": "#cb592e", "D": "#007c82"}
    for i, gate in enumerate((1.5, 2.0)):
        g = np.flatnonzero(AXIS == gate)[0]
        for j, k in enumerate((0, 2)):
            ax = fig.add_axes([.09+.464*i, .52-.402*j, .385, .255])
            ax.axhline(0, color=SUB, lw=.9, linestyle=":")
            ax.plot(AXIS, ref[:, g, k], color=INK, lw=2.8, label="V1.1")
            for arm in MODELS:
                series = ref[:, g, k]-runs["Vgm", arm][:, :, g, k]
                ax.plot(AXIS, series.mean(0), color=colors[arm], label=MODELS[arm], lw=2)
                ax.fill_between(AXIS, series.min(0), series.max(0), color=colors[arm], alpha=.16)
            ax.set_title(f"VGS = {gate:.1f} V", loc="left", weight="bold", color=INK)
            ax.set_xlim(0, 1.5)
            ax.set_ylabel((r"$I_D$ (µA)", r"$g_{ds}$ (µS)")[j], color=INK)
            ax.set_xlabel(r"$V_{DS}$ (V)", color=INK)
            ax.tick_params(labelsize=9, colors=SUB)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(alpha=.15)
            if i == j == 0:
                ax.legend(frameon=False, loc="lower right")
    return fig


def report(dest):
    dest = Path(dest)
    with np.load(dest/"maps.npz") as f:
        np.testing.assert_array_equal(f["axis"], AXIS)
        ref = f["reference"]*1e6
        runs = {(t, a): np.stack([f[f"{t}_{a}_{s}"] for s in SEEDS])*1e6
                for t in OBS for a in MODELS}
    steps = np.array([5, 10, 10, 5])
    peaks = np.max(np.abs(list(runs.values())), axis=(0, 1, 2, 3))
    limits = np.maximum(1, np.ceil(peaks/steps))*steps
    data = {f"{t}_{a}_{seed}": x.reshape(-1, 4).tolist()
            for (t, a), stack in runs.items() for seed, x in zip(SEEDS, stack, strict=True)}
    data.update(ref=ref[..., 2].ravel().tolist(), limits=limits.tolist())
    template = Path(__file__).with_name("bias_view.html.in").read_text(encoding="utf8")
    (dest/"bias-view.html").write_text(
        template.replace("__DATA__", json.dumps(data, allow_nan=False, separators=(",", ":"))),
        encoding="utf8")
    with PdfPages(dest/"bias-maps.pdf") as pdf:
        def finish(fig, name=None):
            if name:
                fig.savefig(dest/f"{name}.png", dpi=155)
            pdf.savefig(fig)
            plt.close(fig)

        for (task, arm), runs_one in runs.items():
            fig = page(f"{MODELS[arm]}     /     {OBS[task]} observation",
                       "V1.1 minus CVAE. Blue = overestimate, orange = underestimate. "
                       "Circles mark absolute peaks. Seeds 21–23 pooled within each panel.",
                       pdf.get_pagecount()+1)
            for k, field in enumerate(aggregate(runs_one).transpose(2, 0, 1)):
                pos = (.09+.472*(k % 2), .521-.409*(k//2), .337, .264)
                panel(fig, pos, field, k, limits[k], TITLES[k]+"    "+SYMBOLS[k], mark=True)
            finish(fig, f"{task}-{arm}")

        finish(sections(ref, runs, pdf.get_pagecount()+1), "drain-cuts")

        for k in (2, 1, 0, 3):
            fig = page(TITLES[k]+"     /     "+SYMBOLS[k],
                       "ID + gm observation. Each panel uses the same 64 devices. "
                       "Rows compare Decoders. Columns compare training seeds.", pdf.get_pagecount()+1)
            for i, arm in enumerate(MODELS):
                for j, seed in enumerate(SEEDS):
                    pos = (.075+.312*j, .52-.405*i, .207, .263)
                    panel(fig, pos, runs["Vgm", arm][j, :, :, k], k, limits[k],
                          f"{MODELS[arm]}    /    {seed}")
            finish(fig, "seeds-gds" if k == 2 else None)
