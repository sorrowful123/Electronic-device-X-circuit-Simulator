"""Plot individual frozen ANNs so a median cannot create a spurious turn."""
import csv

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np

from . import curve_vae as cv, small_ann as ann

INK, MUTED, ACCENT = "#112d45", "#506a80", "#007967"
COLORS = ("#0076bc", "#cd6000", "#008573")
STYLES = ("--", "-.", ":")


def page(number, title, note, foot, dots=False):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.subplots_adjust(left=.087, right=.958, bottom=.118, top=.724, wspace=.24, hspace=.58)
    fig.text(.05, .94, "NMOS    /    32       •       VAE   +   ANN", color=ACCENT, weight="bold")
    fig.text(.95, .94, f"{number:02d}", color=MUTED, ha="right")
    fig.text(.05, .86, title, color=INK, fontsize=19, weight="bold")
    fig.text(.05, .804, note, color=MUTED, fontsize=10.5)
    fig.text(.05, .035, foot, color=MUTED)
    for ax in axes.flat:
        ax.grid(color="#dfeaf1", axis="y" if dots else "both")
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, labelsize=9)
        for spine in ax.spines.values():
            spine.set_color("#c5d5df")
    items = [] if dots else [Line2D([], [], color=INK, lw=2.7, label="V1.1 標稱")]
    for i, seed in enumerate(cv.SEEDS):
        items.append(Line2D([], [], color=COLORS[i], label=f"種子 {seed}", lw=2.2,
                            ls="none" if dots else STYLES[i], marker="o" if dots else ""))
    fig.legend(handles=items, ncol=len(items), loc="upper right", frameon=False,
               bbox_to_anchor=(.91, .975), columnspacing=1.4, handlelength=3)
    return fig, axes


def curves(ax, signals, arm, column, title, zoom=False):
    segment = slice(117 if zoom else 67, 134)
    x = signals["bias"][segment, 0]
    scale = (1e3, 1e3, 1e6)[column]
    ax.plot(x, signals["ref"][segment, column]*scale, color=INK, lw=2.8)
    for seed, color, style in zip(cv.SEEDS, COLORS, STYLES, strict=True):
        pred = signals[f"{arm}_{seed}_raw_zero"]
        ax.plot(x, pred[segment, column]*scale, color=color, ls=style, lw=2.1)
    if zoom:
        ax.axvspan(2.9, 3.2, color="#fbecce", alpha=.58, zorder=-1)
        ax.set_xticks(np.linspace(2.5, 3.3, 9))
    ax.set_title(title, loc="left", pad=8, fontsize=11, color=INK)
    ax.set(xlabel=r"$V_{GS}$   (V)", xlim=(x[0], x[-1]))


def comparison(out):
    with (out/"scores.csv").open(encoding="utf-8") as f:
        scores = {(r["target"], r["code"], int(r["seed"])): r for r in csv.DictReader(f)
                  if r["arm"] == "30x5"}
    fig, axes = page(3, "30 × 5      /      零向量放在哪一層？",
                     "縱軸為對數刻度，越低越好。每個點代表一份權重對 V1.1 標稱曲線的誤差。",
                     "原始零經訓練集範圍縮放。噪聲零使用訓練編碼的平均值。標稱編碼來自兩條標稱轉移曲線。", True)
    codes = ("raw_zero", "ann_zero", "noise_zero", "encoded")
    labels = ("原始 z = 0", "ANN 直接填零", "噪聲 ε = 0", "標稱編碼")
    for row, (target, name) in enumerate((("probe", "四條掃描"), ("random", "隨機偏壓"))):
        for col, (key, metric) in enumerate((("id_pct", "ID   NRMSE   (%)"),
                                            ("gds_uS", "gds   RMSE   (µS)"))):
            ax = axes[row, col]
            for i, seed in enumerate(cv.SEEDS):
                y = [float(scores[target, code, seed][key]) for code in codes]
                ax.scatter(np.arange(4)+.14*(i-1), y, s=40, color=COLORS[i])
            ax.set_yscale("log")
            ax.set_xticks(range(4), labels)
            ax.set_xlim(-.5, 3.5)
            ax.set_title(name+"      /      "+metric, loc="left", pad=8, fontsize=11, color=INK)
    return fig


def render(out):
    style = {"font.family": ["DejaVu Sans", "Noto Sans CJK JP"],
             "axes.labelcolor": MUTED, "text.color": INK}
    with np.load(out/"signals.npz") as signals, plt.rc_context(style), PdfPages(out/"Zero32.pdf") as pdf:
        def save(fig, name):
            fig.savefig(out/(name+".png"), dpi=155)
            pdf.savefig(fig)
            plt.close(fig)

        foot = "NMOS     •     W = 10 µm     /     L = 0.55 µm     /     300.15 K     /     VSB = 0 V     /     VDS = 1.8 V"
        fig, axes = page(1, "30 × 5      /      原始 z = 0 能重現標稱曲線嗎？",
                         "固定汲壓 1.8 V。右下圖標出閘壓 2.90 至 3.20 V 的下降區間。三個種子分別固定同一組編碼掃描。", foot)
        curves(axes[0, 0], signals, "30x5", 0, r"$I_D$   (mA)")
        curves(axes[0, 1], signals, "30x5", 1, r"$g_m$   (mS)")
        curves(axes[1, 0], signals, "30x5", 2, r"$g_{ds}$   (µS)")
        curves(axes[1, 1], signals, "30x5", 2, "gds   (µS)      /      高閘壓放大", True)
        save(fig, "nominal")
        fig, axes = page(2, "原始 z = 0      /      加寬與加深後的輸出電導",
                         "固定汲壓 1.8 V。各圖的縱軸範圍不同，60 × 5 保留原先失準的兩份權重。", foot)
        for ax, arm in zip(axes.flat, ann.ARMS, strict=True):
            curves(ax, signals, arm, 2, arm.replace("x", " × ")+r"      /      $g_{ds}$   (µS)")
        save(fig, "width")
        save(comparison(out), "origins")
