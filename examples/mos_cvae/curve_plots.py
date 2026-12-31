"""Plot saved two-stage predictions, without opening the hidden model parameters."""
import csv
from pathlib import Path

from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np

from . import curve_vae as cv
from .train import write_csv

INK, SUB, TEAL = "#14304a", "#526b7e", "#047461"
COLORS = (INK, "#ba4d15", "#006fae")
LABELS = ("V1.1", "ANN   /   2 條訓練曲線", "ANN   /   8 條訓練曲線")
STYLES = ("-", "--", "-.")


def summary(rows):
    table = []
    for sweep in ("obs", "probe"):
        for arm in cv.ARMS:
            group = [r for r in rows if r["arm"] == arm and r["sweep"] == sweep]
            record = dict(sweep=sweep, arm=arm)
            for name in ("id_nrmse", "gm_nrmse", "gds_rmse_S", "variation_r2"):
                record[name] = np.median([float(r[name]) for r in group])
            for name in ("negative", "count"):
                record[name] = sum(int(r[name]) for r in group)
            table.append(record)
    return table


def page(num, title, caption, footer):
    fig = plt.figure(figsize=(13.4, 8.5), facecolor="white")
    fig.text(.057, .94, "MOSFET     /     V1.1       19     /     VAE    +    ANN",
             color=TEAL, size=11, weight="bold")
    fig.text(.947, .94, f"{num:02d}", ha="right", color=SUB, size=12)
    fig.text(.055, .876, title, size=21, weight="bold", color=INK)
    fig.text(.057, .824, caption, size=11.5, color=SUB)
    fig.text(.057, .025, "NMOS    ·    W 10 µm     /     L 0.55 µm     /     300.15 K     /     VSB = 0 V"
             "           |           "+footer, color=SUB, size=10)
    return fig


def panels(fig, labels=LABELS):
    axes = fig.subplots(2, 2)
    fig.subplots_adjust(left=.095, right=.948, top=.704, bottom=.113, hspace=.55, wspace=.235)
    for ax in axes.flat:
        ax.grid(color="#e3ecf1", lw=.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=SUB, labelsize=10)
        for spine in ax.spines.values():
            spine.set_color("#bbcad3")
    if labels:
        lines = [Line2D([], [], color=c, lw=2.4, ls=s, label=t)
                 for c, s, t in zip(COLORS, STYLES, labels)]
        fig.legend(handles=lines, loc="upper left", ncol=3, frameon=False,
                   bbox_to_anchor=(.047, .804), fontsize=11, labelcolor=INK)
    return axes


def overview(table, latent, footer):
    fig = page(1, "用兩條轉移曲線辨識一顆 NMOS",
               "兩組共用同一個 Encoder。只改變後段 ANN 訓練用的汲壓數，測試時每顆元件的 z 固定。", footer)
    fig.text(.058, .748, "VAE     162   →   256   →   128   →   64   →   z (3)   →   64   →   128   →   256   →   162",
             size=13, weight="bold", color=TEAL)
    fig.text(.058, .700, "ANN     VGS, VDS, W, L, z   →   30   →   30   →   y                     ID = VDS × 10ʸ",
             size=13, weight="bold", color=TEAL)
    titles = ["測試偏壓", "ANN 訓練", "ID  %", "gm  %", "gds  µS", "變異 R²", "負 gds  %"]
    cells = [["觀測網格" if r["sweep"] == "obs" else "未見掃描", "2 條" if r["arm"] == "two" else "8 條",
              f"{100*r['id_nrmse']:.3f}", f"{100*r['gm_nrmse']:.2f}", f"{1e6*r['gds_rmse_S']:.2f}",
              f"{r['variation_r2']:.3f}", f"{100*r['negative']/r['count']:.2f}"] for r in table]
    ax = fig.add_axes([.055, .328, .89, .315])
    ax.axis("off")
    grid = ax.table(cellText=cells, colLabels=titles, cellLoc="center", bbox=(0, 0, 1, 1))
    grid.auto_set_font_size(False)
    grid.set_fontsize(12)
    for (i, j), cell in grid.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor(INK if not i else ("#eff4fa" if i < 3 else "#eaf5f2"))
        color = COLORS[1+(i-1)%2] if j == 1 else INK
        cell.set_text_props(color=color if i else "white", weight="bold" if j == 1 or not i else "normal")
    r2 = np.median([float(r["recon_r2"]) for r in latent])
    for y, text in zip((.256, .198, .14, .082), (
            f"VAE 重建兩條曲線的 R² 為 {r2:.5f}，使用每個偏壓各自標準化的對數電流。表格列的是後段 ANN。",
            "觀測網格為 Encoder 看到的偏壓。未見掃描有兩條 ID–VGS 和兩條 ID–VDS，兩組均未用這些工作點訓練。",
            "ID、gm 列峰值正規化 RMSE，gds 列絕對 RMSE。變異 R² 扣除各偏壓平均電流，單獨衡量元件間差異。",
            "誤差與 R² 取種子中位數。負電導比例合計所有種子，門檻 −10 pS。模型僅使用電流標籤。")):
        fig.text(.058, y, text, size=11.5, color=SUB)
    return fig


def sweeps(kind, raw, outputs, footer):
    obs = kind == "obs"
    drain = kind == "drain"
    key = "obs" if obs else "probe"
    n = 81 if obs else 67
    x = np.linspace(0., 3.3, n)
    num, title, note = {
        "obs": (2, "觀測曲線的電流與汲壓方向斜率", "固定 VDS，沿閘壓掃描。電流吻合時，垂直於掃描方向的偏導仍需獨立驗證。"),
        "drain": (3, "新的汲壓掃描能否保持電流單調？", "固定 VGS，沿汲壓掃描。下排顯示輸出電導，水平線標出零點。"),
        "transfer": (4, "未見汲壓下的跨導與輸出電導", "固定 VDS，沿閘壓掃描。兩個汲壓都未用於訓練或選模。")
    }[kind]
    fig = page(num, title, note+"  各線先取元件平均，再取種子中位數。", footer)
    axes = panels(fig)
    arrays = [raw["test_"+key].mean(0)]
    for arm in cv.ARMS:
        arrays.append(np.median([a[arm+"_"+key].mean(0) for a in outputs], axis=0))
    for col, voltage in enumerate(cv.DRAINS[:2] if obs else ((1.5, 2.8) if drain else (.7, 1.8))):
        start = (col+2*int(drain))*n
        for ax, field in zip(axes[:, col], (1 if kind == "transfer" else 0, 2)):
            for array, color, ls in zip(arrays, COLORS, STYLES):
                ax.plot(x, array[start:start+n, field]*1e6, color=color, ls=ls, lw=2.)
            value = ("ID  (µA)", "gm  (µS)", "gds  (µS)")[field]
            bias = "VGS" if drain else "VDS"
            ax.set_title(f"{value}     /     {bias} = {voltage:g} V", loc="left", fontsize=12, color=INK)
            ax.set_xlabel("VDS  (V)" if drain else "VGS  (V)", color=SUB)
            ax.set_xlim(0, 3.3)
            if field == 2:
                ax.axhline(0., lw=.85, color=SUB)
    return fig


def generation(raw, outputs, footer):
    n = len(raw["prior_prior"])
    fig = page(5, "生成的電流分布有沒有偏移？",
               f"獨立 V1.1 元件 {n:,} 顆。每個種子抽 {n:,} 組 z，逐分位數取種子中位數。上排為觀測汲壓，下排為新汲壓。", footer)
    axes = panels(fig)
    for j, (ax, (vg, vd)) in enumerate(zip(axes.flat, cv.PROBES)):
        x = [np.sort(raw["prior_prior"][:, j])]
        for arm in cv.ARMS:
            x.append(np.median([np.sort(a[arm+"_mc"][:, j]) for a in outputs], axis=0))
        for line, color, ls in zip(x, COLORS, STYLES):
            ax.plot(line*1e6, (np.arange(n)+.5)/n, color=color, ls=ls, lw=2.)
        ax.set_title(f"VGS = {vg:g} V     /     VDS = {vd:g} V", loc="left", fontsize=12, color=INK)
        ax.set_xlabel("ID  (µA)", color=SUB)
        ax.set_ylabel("累積機率", color=SUB)
    return fig


def loss(rows, footer):
    fig = page(6, "兩階段的訓練與驗證損失",
               "上排為 VAE，下排為兩個 ANN。曲線為種子中位數，陰影為種子範圍。訓練損失取每段平均。", footer)
    axes = panels(fig, ("VAE", *LABELS[1:]))
    for col, (k, label) in enumerate((("train", "訓練"), ("val", "驗證"))):
        for i, stage in enumerate(("vae", *cv.ARMS)):
            ax = axes[int(i > 0), col]
            sub = [r for r in rows if r["stage"] == stage]
            steps = sorted({int(r["step"]) for r in sub})
            vals = np.array([float(r[k]) for r in sub]).reshape(-1, len(steps))
            ax.fill_between(steps, vals.min(0), vals.max(0), color=COLORS[i], alpha=.12)
            ax.semilogy(steps, np.median(vals, axis=0), lw=2., ls=STYLES[i], color=COLORS[i])
            ax.set_title(("ANN" if i else "VAE")+"     /     "+label, loc="left", fontsize=12, color=INK)
            ax.set_xlabel("Adam 更新次數", color=SUB)
    return fig


def report(folder):
    folder = Path(folder)
    def read(name):
        with (folder/(name+".csv")).open(encoding="utf8") as f:
            return list(csv.DictReader(f))
    latent = read("latent")
    table = summary(read("scores"))
    write_csv(folder/"summary.csv", table)
    outputs = []
    for row in latent:
        with np.load(folder/("s"+row["seed"])/"signals.npz") as f:
            outputs.append(dict(f))
    with np.load(folder/"teacher.npz") as f:
        raw = dict(f)
    footer = f"{len(raw['test_obs'])} 顆測試元件    /    {len(outputs)} 個種子"
    installed = set(font_manager.get_font_names())
    fonts = [f"Noto Sans CJK {lang}" for lang in ("TC", "JP", "SC")]
    font = next((name for name in fonts if name in installed), None)
    if not font:
        raise RuntimeError("Install fonts-noto-cjk to draw Chinese labels")
    with plt.rc_context({"font.family": ["DejaVu Sans", font], "pdf.fonttype": 3}), \
            PdfPages(folder/"MOS-Curve-VAE.pdf") as pdf:
        for name, fig in (("summary", overview(table, latent, footer)),
                          ("obs", sweeps("obs", raw, outputs, footer)),
                          ("drain", sweeps("drain", raw, outputs, footer)),
                          ("transfer", sweeps("transfer", raw, outputs, footer)),
                          ("prior", generation(raw, outputs, footer)),
                          ("loss", loss(read("history"), footer))):
            pdf.savefig(fig)
            fig.savefig(folder/(name+".png"), dpi=125)
            plt.close(fig)
