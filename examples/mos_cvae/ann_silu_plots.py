"""Round 18 figures. Replot from the saved CSV and NPZ without training."""
import csv
from pathlib import Path

from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np

from .ann_head_plots import INK, SUB, TEAL, panels
from .ann_head_report import AXIS
from .ann_silu import VARIANTS
from .train import write_csv

MODES = {"IG": "電流與電導監督", "I": "僅電流監督"}
LABELS = {"tanh": "Tanh", "silu": "SiLU"}
STYLES = {("C", "tanh"): ("#7295cb", "--"), ("C", "silu"): ("#004fa5", "-"),
          ("E", "tanh"): ("#df924b", "--"), ("E", "silu"): ("#b33c13", "-")}


def summary(rows):
    table = []
    for mode in MODES:
        for arm, act in VARIANTS:
            sub = [r for r in rows if r["mode"] == mode and r["arm"] == arm
                   and r["activation"] == act and float(r["VSB"]) == .5]
            scores = {k: np.median([float(r[k]) for r in sub])
                      for k in ("id", "gm", "gmb", "rmse_gds_S", "gds_080_S")}
            table.append(dict(mode=mode, arm=arm, activation=act, **scores,
                              negative=sum(int(r["negative"]) for r in sub)))
    return table


def page(index, title, note, design):
    fig = plt.figure(figsize=(13.4, 8.5), facecolor="white")
    fig.text(.057, .94, "MOSFET    /    ANN     +     V1.1        18     /     TANH   vs   SiLU",
             size=11, color=TEAL, weight="bold")
    fig.text(.948, .94, f"{index:02d}", ha="right", color=SUB, size=12)
    fig.text(.055, .876, title, size=21, color=INK, weight="bold")
    fig.text(.057, .824, note, size=11.5, color=SUB)
    fig.text(.057, .026, "NMOS    ·    W 10 µm    /    L 0.55 µm    /    300.15 K"
             "          |          128 × 9    ·    Residual MLP          |          "+design,
             size=10, color=SUB)
    return fig


def overview(rows, design, count):
    fig = page(1, "只更換隱藏層，電流和電導有何改變？",
               "C 保留汲源電壓乘 Softplus，E 保留單調 Tanh 基底。固定 VSB = 0.5 V，閘壓與汲壓各掃描 0 至 3.3 V。", design)
    ax = fig.add_axes((.05, .206, .9, .547))
    ax.axis("off")
    cols = ["監督", "模型", "ID   %", "gm   %", "gmb   %", "gds 誤差", "0.8 V 的 gds", "負 gds 次數"]
    cells = []
    for r in rows:
        label = r["arm"]+"    "+LABELS[r["activation"]]
        cells.append([r["mode"], label]+[f"{100*r[k]:.3f}" for k in ("id", "gm", "gmb")]
                     +[f"{r[k]*1e6:.2f}" for k in ("rmse_gds_S", "gds_080_S")]+[f"{r['negative']:,}"])
    table = ax.table(cellText=cells, colLabels=cols, cellLoc="center", bbox=(0, 0, 1, 1),
                     colWidths=[.08, .16, .1, .1, .1, .13, .17, .16])
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    for (i, j), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor(INK if not i else ("#eff4fa" if i <= 4 else "#edf7f3"))
        color = STYLES[VARIANTS[(i-1)%4]][0] if j == 1 else INK
        cell.set_text_props(color=color if i else "white", weight="bold" if j == 1 or not i else "normal")
    notes = ["IG 同時監督電流及四端電流偏導，I 只用電流訓練與選模。誤差取種子中位數，百分比依該平面的參考峰值正規化。",
             "gds 誤差為整個平面的 RMSE（µS）。下一欄為 VGS = 1.5 V、VDS = 0.8 V 的預測值（µS），V1.1 為 +15.32 µS。",
             f"負電導門檻為 −10 pS，每列共 {count*4489:,} 次檢查。測試元件與訓練元件相同，偏壓另行取樣。"]
    for y, note in zip((.153, .114, .075), notes):
        fig.text(.058, y, note, color=SUB, size=11)
    return fig


def legend(fig, ref):
    lines = [Line2D([], [], color=INK, lw=2, label="V1.1")] if ref else []
    for (arm, act), (color, ls) in STYLES.items():
        lines.append(Line2D([], [], color=color, lw=2.3, ls=ls, label=f"{arm}   {LABELS[act]}"))
    fig.legend(handles=lines, loc="upper left", ncol=len(lines), frameon=False,
               bbox_to_anchor=(.047, .804), fontsize=11, labelcolor=INK)


def curves(data, design, transfer):
    if transfer:
        fig = page(3, "固定汲壓時的跨導與輸出電導",
                   "共同監督電流與電導。左欄 VDS = 0.05 V，右欄 VDS = 1.80 V。固定 VSB = 0.5 V，逐點取種子中位數。", design)
    else:
        fig = page(2, "汲壓升高時，電流還在增加嗎？",
                   "固定 VGS = 1.50 V、VSB = 0.5 V，逐點取種子中位數。灰帶標出 0.75 至 0.85 V，下排放大電導過零區。", design)
    legend(fig, True)
    axes = panels(fig)
    for col, mode in enumerate(MODES):
        if transfer:
            mode = "IG"
        line = ([1, 36][col], slice(None)) if transfer else (slice(None), 30)
        for row, signal in enumerate((1 if transfer else 0, 2)):
            ax = axes[row, col]
            for (arm, act), (color, ls) in STYLES.items():
                y = data[mode, arm, act][line][:, signal]
                ax.plot(AXIS, y*1e6, color=color, ls=ls, lw=2.)
            ax.plot(AXIS, data["reference"][line][:, signal]*1e6, color=INK, lw=1.6)
            label = ("ID  (µA)", "gm  (µS)", "gds  (µS)")[signal]
            context = ("0.05 V", "1.80 V")[col] if transfer else MODES[mode]
            ax.set_title(f"{label}     /     {context}", loc="left", fontsize=12, color=INK)
            ax.set_xlabel("VGS  (V)" if transfer else "VDS  (V)", color=SUB)
            if transfer:
                ax.set_xlim(0, 3.3)
            else:
                ax.axvspan(.75, .85, color="#dbe2e8", alpha=.45, zorder=0)
                ax.set_xlim(.2, 1.4)
                ax.set_ylim((-100, 270) if row else (125, 285))
                if row:
                    ax.axhline(0, color=SUB, lw=.8)
    return fig


def losses(rows, design):
    fig = page(4, "訓練及驗證損失",
               "曲線為種子中位數，陰影為種子範圍。訓練損失為每段平均。兩欄監督項不同，僅在同欄比較損失。", design)
    legend(fig, False)
    axes = panels(fig)
    for col, (mode, label) in enumerate(MODES.items()):
        for ax, field, name in zip(axes[:, col], ("train", "val"), ("訓練", "驗證")):
            for (arm, act), (color, ls) in STYLES.items():
                sub = [r for r in rows if (r["arm"], r["mode"], r["activation"]) == (arm, mode, act)]
                steps = sorted({int(r["step"]) for r in sub})
                loss = np.array([float(r[field]) for r in sub]).reshape(-1, len(steps))
                ax.fill_between(steps, loss.min(0), loss.max(0), color=color, alpha=.12)
                ax.semilogy(steps, np.median(loss, 0), lw=1.9, color=color, ls=ls)
            ax.set_title(f"{name}損失     /     {label}", loc="left", color=INK, fontsize=12)
            ax.set_xlabel("Adam 更新次數", color=SUB)
    return fig


def maps(data, design):
    fig = page(5, "輸出電導的偏壓誤差分布",
               "IG 監督、VSB = 0.5 V。種子中位數減去 V1.1，藍色低估、紅色高估。色階截於 ±100 µS，圓圈標出 (1.5, 0.8) V。", design)
    axes = fig.subplots(2, 2)
    fig.subplots_adjust(left=.091, right=.86, top=.75, bottom=.119, hspace=.39, wspace=.18)
    for ax, (arm, act) in zip(axes.flat, VARIANTS, strict=True):
        diff = (data["IG", arm, act]-data["reference"])[..., 2]*1e6
        image = ax.imshow(diff, origin="lower", interpolation="nearest", aspect="auto",
                          extent=(-.025, 3.325, -.025, 3.325), cmap="RdBu_r", vmin=-100, vmax=100)
        ax.plot(1.5, .8, marker="o", ms=6, mec=INK, mfc="none")
        ax.set_title(f"{arm}    /    {LABELS[act]}", size=12, color=INK, loc="left")
        ax.set(xlim=(0, 3.3), ylim=(0, 3.3), ylabel="VDS  (V)")
        if arm == "E":
            ax.set_xlabel("VGS  (V)")
    fig.colorbar(image, cax=fig.add_axes((.899, .119, .014, .63)), extend="both").ax.set_title("µS")
    return fig


def report(dest):
    dest = Path(dest)
    def read(name):
        with (dest/f"{name}.csv").open(encoding="utf8") as stream:
            return list(csv.DictReader(stream))
    table = summary(read("scores"))
    write_csv(dest/"summary.csv", table)
    history = read("history")
    seeds = sorted({r["seed"] for r in history})
    n = len(AXIS)
    def plane(arr):
        return arr[n*n:2*n*n].reshape(n, n, 4)
    with np.load(dest/"signals.npz") as f:
        data = {"reference": plane(f["reference"])}
        for mode in MODES:
            for arm, act in VARIANTS:
                runs = [plane(f[f"{mode}_{arm}_{s}_{act}"]) for s in seeds]
                data[mode, arm, act] = np.median(runs, axis=0)
    count = {"smoke": 16, "pilot": 1024, "dense": 4096}[dest.parent.name]
    design = f"{count:,} 個訓練偏壓    /    {len(seeds)} 個種子"
    installed = set(font_manager.get_font_names())
    fonts = [f"Noto Sans CJK {lang}" for lang in ("TC", "JP", "SC")]
    font = next((name for name in fonts if name in installed), None)
    if not font:
        raise RuntimeError("Install fonts-noto-cjk for Chinese labels")
    with plt.rc_context({"font.family": ["DejaVu Sans", font], "pdf.fonttype": 3}), \
            PdfPages(dest/"ANN-SiLU.pdf") as pdf:
        for name, fig in (("summary", overview(table, design, len(seeds))),
                          ("drain", curves(data, design, False)),
                          ("transfer", curves(data, design, True)),
                          ("loss", losses(history, design)), ("maps", maps(data, design))):
            pdf.savefig(fig)
            fig.savefig(dest/f"{name}.png", dpi=125)
            plt.close(fig)
