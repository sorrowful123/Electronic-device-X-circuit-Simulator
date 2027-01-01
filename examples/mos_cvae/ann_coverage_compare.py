"""Paired Tanh and SiLU figures for the round 22 nominal-NMOS bias sets."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np

from .ann_coverage import ARMS
from .ann_coverage_plots import INK, SUB, LABEL, panel, summary
from .train import write_csv

ACT = {"tanh": "Tanh", "silu": "SiLU"}
COLORS = {"ref": INK, "tanh": "#bd5222", "silu": "#007d76"}


def page(index, title, note, design, legend=()):
    fig = plt.figure(figsize=(13.4, 8.3), facecolor="white")
    fig.text(.055, .94, "MOSFET    /    ANN     23        •        TANH   vs   SiLU",
             color=COLORS["silu"], weight="bold", size=11)
    fig.text(.95, .94, f"{index:02d}    /    06", ha="right", color=SUB, size=11)
    fig.text(.052, .867, title, color=INK, size=22, weight="bold")
    fig.text(.055, .811, note, color=SUB, size=11.6)
    fig.text(.055, .024, "V1.1   NMOS     /     10 × 0.55 µm     /     300.15 K     /     128 × 9    殘差網路",
             size=10, color=SUB)
    fig.text(.95, .024, design, size=10, color=SUB, ha="right")
    if legend:
        keys = [Line2D([], [], color=COLORS[a], lw=2.4, label=ACT.get(a, "V1.1"),
                       ls="--" if a == "tanh" else "-") for a in legend]
        fig.legend(handles=keys, loc="upper center", bbox_to_anchor=(.5, .792),
                   ncol=len(keys), frameon=False)
    return fig


def overview(rows, design):
    fig = page(1, "在相同的偏壓與初始權重下切換隱藏層",
               "獨立三維測試。電流與電導為 RMSE，電荷與電容為相對二範數誤差，均取各次中位數。右欄合計所有種子。", design)
    data = {(r["arm"], r["activation"]): r for r in rows if r["split"] == "test"}
    cells = []
    for arm in ARMS:
        for act in ACT:
            r = data[arm, act]
            cells.append([LABEL[arm], ACT[act], f"{r['id_uA']:.3f}", f"{r['gm_uS']:.2f}",
                          f"{r['gds_uS']:.2f}", f"{r['gmb_uS']:.2f}",
                          f"{r['q_pct']:.3f}%", f"{r['cap_pct']:.2f}%",
                          f"{r['below_minus_1uS']:,} / {r['points']:,}"])
    ax = fig.add_axes([.055, .144, .895, .59])
    ax.axis("off")
    t = ax.table(cellText=cells, cellLoc="center", bbox=(0, 0, 1, 1),
                 colLabels=["取樣", "激活函數", "$I_D$ (µA)", "$g_m$ (µS)", "$g_{ds}$ (µS)",
                            "$g_{mb}$ (µS)", "電荷", "電容", "$g_{ds}$ < −1 µS"],
                 colWidths=[.119, .10, .098, .102, .102, .102, .096, .096, .155])
    t.auto_set_font_size(False)
    t.set_fontsize(11)
    for (i, j), cell in t.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor(INK if not i else ("#eef4f7" if (i-1)//2 % 2 == 0 else "#f9fafb"))
        cell.get_text().set_color("white" if not i else INK)
        if i and j == 1:
            cell.get_text().set_color(COLORS["tanh" if i % 2 else "silu"])
            cell.get_text().set_weight("bold")
    fig.text(.055, .087, "每個種子對應相同的初始權重和取樣順序。單調性懲罰係數固定為 25。", color=SUB)
    return fig


def losses(history, design):
    fig = page(2, "訓練和驗證損失如何隨更新次數變化",
               "上排與下排使用不同取樣方式。各線是同一更新次數的跨種子中位數，縱軸為對數刻度。", design)
    lines = []
    for ax, arm in zip(panel(fig).flat, ARMS):
        for act, rows in history.items():
            runs = [r for r in rows if r["arm"] == arm]
            seeds = sorted({r["seed"] for r in runs})
            steps = [int(r["step"]) for r in runs if r["seed"] == seeds[0]]
            for field, label, style in (("train", "訓練", "--"), ("val", "驗證", "-")):
                y = [[float(r[field]) for r in runs if r["seed"] == s] for s in seeds]
                line, = ax.semilogy(steps, np.median(y, 0), style, lw=1.6, color=COLORS[act],
                                    label=ACT[act]+"   "+label)
                if arm == ARMS[0]:
                    lines.append(line)
        ax.set_title(LABEL[arm], loc="left", color=INK, size=12, weight="bold")
        ax.set_xlabel("更新次數")
    fig.legend(handles=lines, ncol=4, loc="upper center", bbox_to_anchor=(.5, .792), frameon=False)
    return fig


def curves(raw, design, output):
    ref = raw["tanh"]
    n = len(ref["sweeps_v"])//4
    sl = slice(3*n, 4*n) if output else slice(n, 2*n)
    x = ref["sweeps_v"][sl, int(output)]
    title = "輸出特性與飽和區斜率" if output else "轉移特性與小電導區"
    bias = "固定 VGS = 2.5 V" if output else "固定 VDS = 0.7 V"
    fig = page(4 if output else 3, title,
               f"密集隨機組，{bias}，VSB = 0.5 V。各線取逐點中位數。右下角放大輸出電導的局部變化。", design, COLORS)
    series = {"ref": ref["sweeps_ref"][sl]}
    for act, data in raw.items():
        series[act] = np.median([data[f"sweeps_random_{s}"][sl] for s in data["seeds"]], axis=0)
    for ax, (col, label, zoom) in zip(panel(fig).flat, (
            (0, "$I_D$  (mA)", False), (5, "$g_m$  (µS)", False),
            (6, "$g_{ds}$  (µS)", False), (6, "$g_{ds}$  (µS)   ·   Zoom", True))):
        keep = np.ones(n, dtype=bool)
        if zoom:
            keep = x >= 1.7 if output else (x >= 1.05) & (x <= 1.65)
            if not output:
                ax.axhline(0, color=SUB, lw=.9)
                ax.axvline(1.375, color=SUB, lw=.9, ls=":")
        for key, y in series.items():
            ax.plot(x[keep], y[keep, col]*(1e3 if col == 0 else 1e6), color=COLORS[key],
                    ls="--" if key == "tanh" else "-", lw=2.8 if key == "ref" else 1.65)
        ax.set_title(label, loc="left", color=INK, size=12)
        ax.set_xlabel("$V_{DS}$ (V)" if output else "$V_{GS}$ (V)")
    return fig


def local(raw, design):
    fig = page(5, "逐次查看 0.7 V 汲壓下的輸出電導",
               "VSB = 0.5 V。每條彩色曲線代表一次訓練，圓點標出 VGS = 1.375 V 的結果。縱軸是輸出電導，單位為 µS。",
               design, COLORS)
    ref = raw["tanh"]
    n = len(ref["sweeps_v"])//4
    x = ref["sweeps_v"][n:2*n, 0]
    sel = (x >= 1.05) & (x <= 1.65)
    probe = np.argmin(abs(x-1.375))
    for arm, ax in zip(ARMS, panel(fig).flat):
        ax.axhline(0, color=SUB, lw=.8)
        ax.axvline(1.375, color=SUB, ls=":", lw=.9)
        ax.plot(x[sel], ref["sweeps_ref"][n:2*n, 6][sel]*1e6, color=INK, lw=2.4)
        for act, data in raw.items():
            for s in data["seeds"]:
                y = data[f"sweeps_{arm}_{s}"][n:2*n, 6]*1e6
                ax.plot(x[sel], y[sel], color=COLORS[act], lw=1.5, alpha=.85,
                        ls="--" if act == "tanh" else "-")
                ax.scatter(x[probe], y[probe], color=COLORS[act], s=22, zorder=4)
        ax.set_title(LABEL[arm], loc="left", color=INK, size=12, weight="bold")
        ax.set_xlabel("$V_{GS}$ (V)")
    return fig


def diagnostics(pairs, design):
    fig = page(6, "小電導、基板電荷與電容的誤差",
               "獨立三維測試。每個點代表一次訓練。左上圖只計入 V1.1 輸出電導在 1 µS 以上、低於 50 µS 的偏壓。", design)
    for ax, (key, label) in zip(panel(fig).flat, (
            ("small_gds_uS", "小輸出電導 RMSE  (µS)"), ("qb_pct", "基板電荷相對誤差  (%)"),
            ("q_pct", "四端電荷相對誤差  (%)"), ("cap_pct", "電容矩陣相對誤差  (%)"))):
        for k, arm in enumerate(ARMS):
            runs = [r for r in pairs if r["arm"] == arm]
            for act, off in (("tanh", -.1), ("silu", .1)):
                values = [float(r[act+"_"+key]) for r in runs if r[act+"_"+key]]
                ax.scatter(np.full(len(values), k+off), values, color=COLORS[act], s=38, alpha=.85,
                           label=ACT[act] if k == 0 else None)
        ax.set_xticks(range(len(ARMS)), [LABEL[a] for a in ARMS])
        ax.margins(x=.12, y=.15)
        ax.set_title(label, loc="left", color=INK, size=12)
        if key.endswith("_pct"):
            ax.set_yscale("log")
    fig.legend(*fig.axes[0].get_legend_handles_labels(), loc="upper center", ncol=2,
               bbox_to_anchor=(.5, .792), frameon=False)
    return fig


def read(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def report(folder):
    dest = Path(folder)
    raw, history, table = {}, {}, []
    for act, name in (("tanh", "report"), ("silu", "silu-report")):
        src = dest.parent/name
        history[act] = read(src/"history.csv")
        with np.load(src/"signals.npz", allow_pickle=False) as f:
            raw[act] = dict(f)
        for row in summary(read(src/"metrics.csv")):
            table.append(dict(activation=act, **row))
    for key in ("names", "seeds", "sweeps_v", "sweeps_ref", "plane_v", "plane_ref", "test_v", "test_ref"):
        if not np.array_equal(raw["tanh"][key], raw["silu"][key]):
            raise ValueError(f"Unpaired evaluation data in {key}")
    pairs = read(dest/"paired.csv")
    seeds = raw["tanh"]["seeds"]
    if [(r["arm"], int(r["seed"])) for r in pairs] != [(a, s) for a in ARMS for s in seeds]:
        raise ValueError("Paired table does not match the selected networks")
    write_csv(dest/"summary.csv", table)
    size = {r["arm"]: r["points"]//len(seeds) for r in table if r["split"] == "train"}
    design = f"稀疏 {size['sparse']} 點    /    密集 {size['random']:,} 點    /    {len(seeds)} 個種子"
    fonts = set(font_manager.get_font_names())
    font = next((x for x in ("Noto Sans CJK TC", "Noto Sans CJK JP", "Noto Sans CJK SC") if x in fonts), None)
    if not font:
        raise RuntimeError("Install fonts-noto-cjk to render Traditional Chinese")
    with plt.rc_context({"font.family": ["DejaVu Sans", font], "pdf.fonttype": 3}), \
            PdfPages(dest/"ANN-Tanh-SiLU.pdf") as pdf:
        for key, fig in (("summary", overview(table, design)), ("loss", losses(history, design)),
                         ("transfer", curves(raw, design, False)), ("output", curves(raw, design, True)),
                         ("local", local(raw, design)), ("diagnostics", diagnostics(pairs, design))):
            pdf.savefig(fig)
            fig.savefig(dest/f"{key}.png", dpi=130)
            plt.close(fig)


if __name__ == "__main__":
    import sys
    report(sys.argv[1])
