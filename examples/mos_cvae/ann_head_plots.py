"""Render the ANN comparison from saved predictions only. Needs CJK fonts."""
import csv
from pathlib import Path

from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np

from .ann_heads import ARMS
from .ann_head_report import AXIS, BODIES

INK, SUB, TEAL = "#122f48", "#526c7e", "#007563"
COLOR = dict(zip(ARMS, ["#8a6579", "#bc821c", "#1d68ab", "#cb502a", TEAL]))
NAMES = dict(zip(ARMS, ["線性", "Sinh", "Softplus", "單調網路", "單調基底"]))
MODES = {"IG": "電流與電導監督", "I": "僅電流監督"}


def score(rows, mode, arm, key, body=.5):
    vals = [float(r[key]) for r in rows if r["mode"] == mode and r["arm"] == arm
            and float(r["VSB"]) == body]
    return int(sum(vals)) if key == "negative" else np.median(vals)


def page(number, title, note, design):
    fig = plt.figure(figsize=(13.4, 8.5), facecolor="white")
    fig.text(.057, .94, "MOSFET     /     ANN     +     V1.1          17     /     OUTPUT LAWS",
             size=11, color=TEAL, weight="bold")
    fig.text(.948, .94, f"{number:02d}", ha="right", color=SUB, size=12)
    fig.text(.055, .876, title, size=21, color=INK, weight="bold")
    fig.text(.057, .824, note, size=11.5, color=SUB)
    fig.text(.057, .026, "NMOS    ·    W 10 µm    /    L 0.55 µm    /    300.15 K"
             "          |          128 × 9    ·    Residual Tanh          |          "+design,
             size=10, color=SUB)
    return fig


def legend(fig, arms, reference=True):
    lines = [Line2D([], [], color=INK, lw=2.2, ls="--", label="V1.1")] if reference else []
    lines += [Line2D([], [], color=COLOR[a], lw=2.6, label=f"{a}   {NAMES[a]}") for a in arms]
    fig.legend(handles=lines, loc="upper left", ncol=len(lines), frameon=False,
               bbox_to_anchor=(.047, .804), fontsize=11, labelcolor=INK)


def panels(fig):
    axes = fig.subplots(2, 2)
    fig.subplots_adjust(left=.085, right=.948, top=.704, bottom=.113, hspace=.51, wspace=.21)
    for ax in axes.flat:
        ax.grid(color="#e3ecf1", lw=.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=SUB, labelsize=10)
        for spine in ax.spines.values():
            spine.set_color("#bbcad3")
    return axes


def overview(rows, design, runs):
    fig = page(1, "五種電流輸出方式的擬合誤差",
               "固定 VSB = 0.5 V，在 67 × 67 個偏壓上評估。各誤差取種子中位數，負電導取全部種子的總次數。", design)
    ax = fig.add_axes((.05, .184, .9, .575))
    ax.axis("off")
    cols = ["監督資料", "輸出方式", "ID   %", "gm   %", "gmb   %", "gds   µS", "負 gds 次數"]
    cells = []
    for mode, label in MODES.items():
        for arm in ARMS:
            line = [label if arm == "A" else "", arm+"    "+NAMES[arm]]
            line += [f"{100*score(rows, mode, arm, k):.3f}" for k in ("id", "gm", "gmb")]
            line += [f"{1.e6*score(rows, mode, arm, 'rmse_gds_S'):.2f}",
                     f"{score(rows, mode, arm, 'negative'):,}"]
            cells.append(line)
    table = ax.table(cellText=cells, colLabels=cols, cellLoc="center", bbox=(0, 0, 1, 1),
                     colWidths=[.18, .18, .12, .12, .12, .13, .15])
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    for (i, j), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor(INK if not i else ("#eff4fa" if i <= 5 else "#edf7f3"))
        cell.set_text_props(color="white" if not i else (COLOR[ARMS[(i-1)%5]] if j == 1 else INK),
                            weight="bold" if j == 1 or not i else "normal")
    fig.text(.058, .122, "電流、跨導與基板跨導採 RMSE 除以該平面參考峰值。輸出電導直接列出 RMSE。", color=SUB, size=11)
    fig.text(.058, .085, f"負值門檻為 −10 pS，每列共檢查 {runs*len(AXIS)**2:,} 點。只給電流時，選模也不讀取電導。", color=SUB, size=11)
    return fig


def trace(values, mode, arm):
    data = np.stack([v for k, v in values.items() if k.startswith(mode+"_"+arm+"_")])
    return np.median(data, axis=0)


def plot_cuts(values, design, transfer):
    if transfer:
        fig = page(3, "固定汲壓下的跨導與輸出電導",
                   "電流與電導共同監督。左欄 VDS = 0.05 V，右欄 VDS = 1.80 V。固定 VSB = 0.5 V，取逐點種子中位數。", design)
        arms = ARMS
    else:
        fig = page(2, "汲極掃描中的電流與局部斜率",
                   "固定 VGS = 1.50 V、VSB = 0.5 V。灰帶是曾出現負斜率的 0.75 至 0.85 V。顯示局部範圍，取逐點種子中位數。", design)
        arms = "CDE"
    legend(fig, arms)
    axes = panels(fig)
    for col, mode in enumerate(MODES):
        if transfer:
            mode = "IG"
        line = (1, [1, 36][col], slice(None)) if transfer else (1, slice(None), 30)
        for row, k in enumerate([1, 2] if transfer else [0, 2]):
            ax = axes[row, col]
            ref = values["reference"][line][:, k]*1e6
            for a in arms:
                y = trace(values, mode, a)[line][:, k]*1e6
                ax.plot(AXIS, y, color=COLOR[a], lw=1.85)
            ax.plot(AXIS, ref, color=INK, ls="--", lw=1.9)
            unit = ["ID  (µA)", "gm  (µS)", "gds  (µS)"][k]
            label = ["VDS = 0.05 V", "VDS = 1.80 V"][col] if transfer else MODES[mode]
            ax.set_title(f"{unit}     /     {label}", color=INK, fontsize=11.5, loc="left")
            ax.set_xlabel("VGS  (V)" if transfer else "VDS  (V)", color=SUB)
            if transfer:
                ax.set_xlim(0, 3.3)
            else:
                ax.axvspan(.75, .85, facecolor="#dee5eb", alpha=.58, zorder=0)
                ax.set_xlim(.2, 1.4)
                ax.set_ylim((125, 285) if not row else (-90, 270))
                if row:
                    ax.axhline(0, color=SUB, lw=.8)
    return fig


def losses(history, design):
    fig = page(4, "訓練與驗證損失",
               "每條線取種子中位數，陰影涵蓋最小至最大值。訓練曲線為每段平均。兩欄監督項不同，僅在同欄內比較損失。", design)
    legend(fig, ARMS, False)
    axes = panels(fig)
    for col, (mode, label) in enumerate(MODES.items()):
        for ax, field, part in zip(axes[:, col], ("train", "val"), ("訓練", "驗證")):
            for arm in ARMS:
                sub = [r for r in history if r["arm"] == arm and r["mode"] == mode]
                steps = sorted({int(r["step"]) for r in sub})
                y = np.array([float(r[field]) for r in sub]).reshape(-1, len(steps))
                ax.fill_between(steps, y.min(0), y.max(0), color=COLOR[arm], alpha=.10)
                ax.semilogy(steps, np.median(y, axis=0), color=COLOR[arm], lw=1.9)
            ax.set_title(f"{part}損失     /     {label}", loc="left", color=INK, fontsize=11.5)
            ax.set_xlabel("Adam 更新次數", color=SUB)
    return fig


def maps(values, design):
    fig = page(5, "輸出電導在哪些偏壓失準",
               "種子中位數減去 V1.1，VSB = 0.5 V。藍色低估，橘色高估。色階截於 ±100 µS，圓圈標出 (1.5, 0.8) V。", design)
    axes = fig.subplots(2, 3)
    fig.subplots_adjust(left=.095, right=.876, top=.746, bottom=.125, hspace=.38, wspace=.21)
    for col, a in enumerate("CDE"):
        for row, (mode, label) in enumerate(MODES.items()):
            ax = axes[row, col]
            diff = 1.e6*(trace(values, mode, a)-values["reference"])[1, :, :, 2]
            im = ax.imshow(diff, origin="lower", extent=(-.025, 3.325, -.025, 3.325),
                           interpolation="nearest", cmap="RdBu_r", vmin=-100, vmax=100, aspect="auto")
            ax.plot(1.5, .8, marker="o", ms=6, mec=INK, mfc="none")
            ax.set_title(f"{a}    {NAMES[a]}    /    {label}", size=11, color=INK, loc="left")
            ax.set(xlim=(0, 3.3), ylim=(0, 3.3))
            ax.tick_params(colors=SUB, labelsize=9)
            if not col:
                ax.set_ylabel("VDS  (V)", color=SUB)
            if row:
                ax.set_xlabel("VGS  (V)", color=SUB)
    bar = fig.colorbar(im, cax=fig.add_axes((.899, .126, .013, .615)), extend="both")
    bar.ax.set_title("µS", color=SUB, size=11)
    return fig


def currents(values, design):
    fig = page(6, "只提供電流標籤時的轉移與輸出曲線",
               "固定 VSB = 0.5 V。上排取逐點種子中位數，下排放大 B 至 E 的電流殘差，正值代表高估。", design)
    legend(fig, ARMS)
    axes = panels(fig)
    for col, line in enumerate(((1, 36, slice(None)), (1, slice(None), 50))):
        ref = values["reference"][line][:, 0]
        title = ["VDS = 1.80 V", "VGS = 2.50 V"][col]
        for arm in ARMS:
            pred = trace(values, "I", arm)[line][:, 0]
            axes[0, col].plot(AXIS, 1e3*pred, lw=1.9, color=COLOR[arm])
            if arm != "A":
                axes[1, col].plot(AXIS, 1e6*(pred-ref), lw=1.9, color=COLOR[arm])
        axes[0, col].plot(AXIS, 1e3*ref, color=INK, ls="--", lw=1.9)
        axes[1, col].axhline(0, color=INK, lw=.8)
        for ax, signal in zip(axes[:, col], ("ID  (mA)", "ID 殘差  (µA)")):
            ax.set_title(f"{signal}     /     {title}", color=INK, fontsize=11.5, loc="left")
            ax.set_xlabel(["VGS  (V)", "VDS  (V)"][col], color=SUB)
            ax.set_xlim(0, 3.3)
    return fig


def report(dest):
    dest = Path(dest)
    def read(name):
        with (dest/f"{name}.csv").open(encoding="utf8") as stream:
            return list(csv.DictReader(stream))
    scores, history = read("scores"), read("history")
    n = len(AXIS)
    with np.load(dest/"signals.npz") as data:
        values = {k: data[k][:len(BODIES)*n*n].reshape(len(BODIES), n, n, 4)
                  for k in data.files if k != "v"}
    runs = len({r["seed"] for r in history})
    points = {"smoke": 16, "pilot": 1024, "dense": 4096}[dest.parent.name]
    design = f"{points:,} 個訓練偏壓    /    {runs} 個種子"
    available = set(font_manager.get_font_names())
    fonts = [f"Noto Sans CJK {lang}" for lang in ("TC", "JP", "SC")]
    cjk = next((f for f in fonts if f in available), None)
    if not cjk:
        raise RuntimeError("Install fonts-noto-cjk to render the Chinese plots")
    # Outline CJK glyphs to avoid PDF readers treating OpenType CFF as TrueType.
    config = {"font.family": ["DejaVu Sans", cjk], "pdf.fonttype": 3}
    with plt.rc_context(config), PdfPages(dest/"ANN-Heads.pdf") as pdf:
        for name, fig in (("summary", overview(scores, design, runs)),
                          ("drain", plot_cuts(values, design, False)),
                          ("transfer", plot_cuts(values, design, True)),
                          ("loss", losses(history, design)),
                          ("maps", maps(values, design)),
                          ("currents", currents(values, design))):
            pdf.savefig(fig)
            fig.savefig(dest/f"{name}.png", dpi=125)
            plt.close(fig)
