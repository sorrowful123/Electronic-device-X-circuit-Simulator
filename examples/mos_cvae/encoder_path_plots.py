"""Static projections and an offline, rotatable viewer for the P7 size experiment."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np

from .encoder_path import FIELDS

INK, GREY, TEAL = "#102d43", "#4c677b", "#00766e"
COLORS = ("#0867ad", "#048676", "#ce571e")
CM = LinearSegmentedColormap.from_list("step", ["#1c539f", "#009b9a", "#e3a026", "#c13d24"])


def _page(i, name, note, footer, cols=3):
    fig, axes = plt.subplots(2, cols, figsize=(12.6, 8.0))
    fig.subplots_adjust(left=.087, right=.962, top=.735, bottom=.124,
                        wspace=.38 if cols == 3 else .24, hspace=.56)
    fig.text(.047, .94, "NMOS    /    P7      •      ENCODER    /    TEST  0", color=TEAL, weight="bold")
    fig.text(.954, .94, f"34    /    {i:02d}", color=GREY, ha="right")
    fig.text(.047, .865, name, weight="bold", size=19)
    fig.text(.047, .807, note, color=GREY, size=11)
    fig.text(.047, .032, footer, color=GREY, size=10)
    for a in axes.flat:
        a.set_axisbelow(True)
        a.grid(color="#dae6ec", lw=.7)
        a.tick_params(labelsize=9, colors=GREY)
        for spine in a.spines.values():
            spine.set_color("#b6cbd6")
    return fig, axes


def _trace(ax, x, y):
    p = np.column_stack((x, y))
    lines = LineCollection(np.stack((p[:-1], p[1:]), 1), cmap=CM, linewidths=3.2)
    lines.set_array(np.linspace(0, 1, len(p)-1))
    ax.add_collection(lines)
    for t in (.1, .25, .5, .75):
        ax.scatter(*p[round(t*(len(p)-1))], s=44, color=CM(t), edgecolor="white", zorder=3)
    for j, color, marker in ((0, CM(0.), "o"), (-1, CM(1.), "s")):
        ax.scatter(*p[j], s=76, color=color, marker=marker, edgecolor="white", zorder=4)
    ax.margins(.1)
    ax.autoscale_view()


def _projections(z, local):
    name = "固定 W/L 的短路徑" if local else "從小尺寸到大尺寸的潛在空間軌跡"
    limits = "9.50 × 0.5225 → 10.10 × 0.5555" if local else "10.00 × 0.55 → 20.00 × 1.00"
    note = ("兩個實際尺寸均落在訓練資料各自的範圍內。" if local
            else "大尺寸端為外推。")
    fig, axes = _page(4 if local else 1, name+"     /     種子 21",
                      f"設計 W × L 從 {limits} µm。藍色圓點為起點，紅色方點為終點。"+note,
                      "上排為後驗平均，下排為後驗標準差。各軸獨立取範圍。小圓點標示尺寸進度 10%、25%、50%、75%。")
    for row, symbol in enumerate(("μ", "σ")):
        for col, (a, b) in enumerate(((0, 1), (0, 2), (1, 2))):
            ax = axes[row, col]
            _trace(ax, z[:, a+3*row], z[:, b+3*row])
            ax.set(xlabel=f"{symbol}{a+1}", ylabel=f"{symbol}{b+1}")
            ax.locator_params(nbins=5)
    bar = fig.colorbar(plt.cm.ScalarMappable(cmap=CM), cax=fig.add_axes([.63, .948, .21, .012]),
                       orientation="horizontal")
    bar.set_ticks([0, .5, 1], labels=["0%", "50%", "100%"])
    bar.ax.tick_params(labelsize=9, colors=GREY, length=2)
    bar.outline.set_visible(False)
    return fig


def _components(z, outside):
    fig, axes = _page(2, "哪一維會轉向？     /     種子 21",
                      "寬度與長度同步線性增加。淡橘色表示部分電流超出訓練範圍，深橘底色表示全部 162 點超出。",
                      "各工作點分別以 160 顆訓練元件的電流最小值和最大值判斷。此檢查僅涵蓋單點範圍。")
    t = np.linspace(0, 100, len(z))
    for k, ax in enumerate(axes.flat):
        for level, color in ((1, "#fff4e0"), (162, "#fce1cc")):
            ax.fill_between(t, 0, 1, where=outside >= level, transform=ax.get_xaxis_transform(),
                            color=color, lw=0, zorder=-2)
        ax.plot(t, z[:, k], color=COLORS[k//3], lw=2.3)
        ax.set(xlim=(0, 100), xlabel="尺寸進度  (%)", ylabel=("μ" if k < 3 else "σ")+str(1+k%3))
        ax.locator_params(axis="y", nbins=5)
    return fig


def _compare(data):
    fig, axes = _page(3, "同一對端點，三種尺寸走法",
                      "上排為種子 21 的平面投影。下排以三個種子分別計算，細線為單一種子，粗線為中位數。",
                      "每一步的距離為六個後驗分量的歐氏距離，等於對角高斯分布間的二階 Wasserstein 距離。", 2)
    for route, color in zip(("direct", "width_first", "length_first"), COLORS, strict=True):
        z = np.stack([d[route][:, 4:10] for d in data.values()])
        for ax, a, b in ((axes[0, 0], 0, 1), (axes[0, 1], 3, 5)):
            ax.plot(z[0, :, a], z[0, :, b], lw=2.3, color=color)
            ax.scatter(z[0, 100, a], z[0, 100, b], color=color, s=30, zorder=3)
            ax.scatter(z[0, [0, -1], a], z[0, [0, -1], b], color=INK, s=32, zorder=3)
        steps = np.linalg.norm(np.diff(z, axis=1), axis=2)
        arc = np.column_stack((np.zeros(len(z)), steps.cumsum(1)))
        for ax, y in zip(axes[1], (arc, 100*arc/arc[:, -1:]), strict=True):
            t = np.linspace(0, 100, y.shape[1])
            ax.plot(t, y.T, lw=1, color=color, alpha=.32)
            ax.plot(t, np.median(y, 0), lw=2.4, color=color)
            ax.set(xlim=(0, 100), xlabel="路徑進度  (%)")
    axes[0, 0].set(xlabel="μ1", ylabel="μ2")
    axes[0, 1].set(xlabel="σ1", ylabel="σ3")
    axes[1, 0].set_ylabel("累積路徑長")
    axes[1, 1].set_ylabel("已走比例  (%)")
    items = [Line2D([], [], color=c, label=n, lw=2.3) for c, n in
             zip(COLORS, ("同步", "先加寬", "先加長"), strict=True)]
    fig.legend(handles=items, frameon=False, ncol=3, loc="upper right", bbox_to_anchor=(.89, .974))
    return fig


def render(out, rows):
    data = {}
    keys = ("W_um", "L_um", "actual_W_um", "actual_L_um", *FIELDS, "outside", "arc")
    for r in rows:
        group = data.setdefault(int(r["seed"]), {}).setdefault(r["route"], [])
        group.append([float(r[k]) for k in keys])
    template = Path(__file__).with_name("encoder_path.html.in").read_text(encoding="utf-8")
    (out/"Path34.html").write_text(template.replace("__PATH_DATA__", json.dumps(data, allow_nan=False)),
                                   encoding="utf-8")
    curves = {s: {k: np.array(v) for k, v in a.items()} for s, a in data.items()}
    main = curves[21]["direct"]
    style = {"font.family": ["DejaVu Sans", "Noto Sans CJK JP"], "text.color": INK, "axes.labelcolor": INK}
    with plt.rc_context(style), PdfPages(out/"Path34.pdf") as pdf:
        for name, fig in (("path", _projections(main[:, 4:10], False)),
                          ("components", _components(main[:, 4:10], main[:, 10])),
                          ("routes", _compare(curves)),
                          ("local", _projections(curves[21]["local"][:, 4:10], True))):
            fig.savefig(out/(name+".png"), dpi=150)
            pdf.savefig(fig)
            plt.close(fig)
