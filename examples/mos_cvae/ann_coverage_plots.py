"""Round 22. Rebuild the coverage figures from archived predictions and CSVs."""
import csv
from pathlib import Path

from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import SymLogNorm
from matplotlib.lines import Line2D
import numpy as np

from .ann_coverage import ARMS
from .train import write_csv

INK, SUB = "#152d41", "#49637a"
COLOR = dict(ref=INK, sparse="#c74b37", random="#cc8500", grid="#5962ce", sobol="#008476")
STYLE = dict(ref="-", sparse="--", random="-.", grid=":", sobol="-")
LABEL = dict(ref="V1.1", sparse="稀疏隨機", random="密集隨機", grid="均勻網格", sobol="Sobol")


def summary(rows):
    result = []
    for arm, split in dict.fromkeys((r["arm"], r["split"]) for r in rows):
        group = [r for r in rows if r["arm"] == arm and r["split"] == split]
        values = dict(arm=arm, split=split)
        for k in sorted(group[0].keys()-{"arm", "split", "seed"}):
            if k in ("negative", "points", "below_minus_1uS", "ref_negative"):
                values[k] = sum(int(r[k]) for r in group)
            else:
                values[k] = np.median([float(r[k]) for r in group])
        result.append(values)
    return result


def page(title, note, index, design, *, legend=None):
    fig = plt.figure(figsize=(13.4, 8.3), facecolor="white")
    fig.text(.055, .939, "MOSFET    /    ANN     22        •        V1.1     ×     NMOS",
             color=COLOR["sobol"], weight="bold", size=11)
    fig.text(.95, .939, f"{index:02d}    /    06", ha="right", color=SUB, size=11)
    fig.text(.052, .867, title, color=INK, size=22, weight="bold")
    fig.text(.055, .814, note, color=SUB, size=11.8)
    fig.text(.055, .024, "W / L    10 / 0.55 µm      •      300.15 K      •      z = 0      •      128 × 9   殘差 Tanh",
             size=10, color=SUB)
    fig.text(.95, .024, design, size=10, color=SUB, ha="right")
    if legend:
        handles = [Line2D([], [], color=COLOR[k], ls=STYLE[k], lw=2.4, label=LABEL[k])
                   for k in legend]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .79),
                   ncol=len(handles), handlelength=3., columnspacing=2.8, frameon=False)
    return fig


def overview(table, design):
    fig = page("同一顆 NMOS，改變訓練偏壓的分布",
               "誤差為各種子的 RMSE 中位數。括號內為 RMSE 除以該測試集的 V1.1 絕對峰值。負電導欄合計所有種子。", 1, design)
    for tag, label, y in (("test", "三維隨機偏壓", .715), ("plane", "固定基板偏壓平面", .385)):
        selected = [r for r in table if r["split"] == tag]
        fig.text(.055, y, label, color=INK, size=14, weight="bold")
        fig.text(.95, y, "VGS、VDS、VSB 各 0 至 3.3 V" if tag == "test" else "VSB = 0.5 V",
                 color=SUB, ha="right", size=11)
        ax = fig.add_axes([.055, y-.262, .895, .236])
        ax.axis("off")
        cells = []
        for r in selected:
            def val(key, unit):
                return f"{r[key+'_'+unit]:.2f}  ({r[key+'_pct']:.2f}%)"
            cells.append([LABEL[r["arm"]], val("id", "uA"), val("gm", "uS"), val("gds", "uS"),
                          val("gmb", "uS"), f"{r['below_minus_1uS']:,} / {r['points']:,}"])
        t = ax.table(cellText=cells, cellLoc="center", bbox=(0, 0, 1, 1),
                     colWidths=[.13, .17, .17, .17, .17, .19],
                     colLabels=["取樣", "$I_D$   (µA)", "$g_m$   (µS)", "$g_{ds}$   (µS)",
                                "$g_{mb}$   (µS)", "$g_{ds}$ < −1 µS"])
        t.auto_set_font_size(False)
        t.set_fontsize(11)
        for (i, j), cell in t.get_celld().items():
            cell.set_edgecolor("white")
            cell.set_facecolor(INK if i == 0 else ("#eff4f7" if i % 2 else "#f8fafb"))
            cell.get_text().set_color("white" if i == 0 else (INK if j else COLOR[selected[i-1]["arm"]]))
            if not j:
                cell.get_text().set_weight("bold")
    return fig


def panel(fig, count=2):
    axes = fig.subplots(2, count)
    fig.subplots_adjust(left=.085, right=.95, top=.69, bottom=.12, hspace=.54, wspace=.25)
    for ax in axes.flat:
        ax.grid(True, color="#e4ebef", linewidth=.8)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=9.5, colors=SUB)
        for spine in ax.spines.values():
            spine.set_visible(False)
    return axes


def losses(history, design):
    fig = page("固定更新次數，分開檢查訓練與驗證誤差",
               "粗線為每個記錄點的中位數，陰影涵蓋各種子的範圍。下排為驗證損失的兩個分項，縱軸均為對數刻度。",
               2, design, legend=ARMS)
    axes = panel(fig)
    for arm in ARMS:
        runs = [r for r in history if r["arm"] == arm]
        seeds = sorted({r["seed"] for r in runs})
        steps = [int(r["step"]) for r in runs if r["seed"] == seeds[0]]
        for ax, field, title in zip(axes.flat, ("train", "val", "g", "mono"),
                                    ("訓練總損失", "驗證總損失", "電導損失", "單調性損失")):
            y = np.array([[float(r[field]) for r in runs if r["seed"] == s] for s in seeds])
            y = np.maximum(y, 1e-12)
            ax.fill_between(steps, y.min(0), y.max(0), color=COLOR[arm], alpha=.08)
            ax.semilogy(steps, np.median(y, 0), color=COLOR[arm], ls=STYLE[arm], lw=1.7)
            ax.set_title(title, size=12, loc="left", color=INK)
            ax.set_xlabel("更新次數", size=10)
    return fig


def curves(raw, design, output):
    title = "輸出特性與飽和區的斜率" if output else "轉移特性與先前出現負電導的區域"
    note = ("VGS = 2.5 V" if output else "VDS = 0.7 V")+"，VSB = 0.5 V。各線取逐點中位數。右下圖放大電導較小的區段，只顯示密集組與 V1.1。"
    fig = page(title, note, 4 if output else 3, design, legend=COLOR)
    axes = panel(fig)
    n = len(raw["sweeps_v"])//4
    sl = slice(3*n, 4*n) if output else slice(n, 2*n)
    x = raw["sweeps_v"][sl, int(output)]
    for arm in COLOR:
        y = raw["sweeps_ref"] if arm == "ref" else np.median(
            [raw[f"sweeps_{arm}_{s}"] for s in raw["seeds"]], axis=0)
        for ax, col, label in zip(axes.flat, [0, 5, 6, 6],
                                  ["$I_D$   (mA)", "$g_m$   (µS)", "$g_{ds}$   (µS)", "$g_{ds}$   (µS)   ·   Zoom"]):
            zoom = ax is axes[1, 1]
            if zoom and arm == "sparse":
                continue
            keep = x >= 1.7 if output else (x >= 1.05) & (x <= 1.65)
            if not zoom:
                keep = np.ones(n, dtype=bool)
            ax.plot(x[keep], y[sl, col][keep]*(1e3 if col == 0 else 1e6),
                    color=COLOR[arm], ls=STYLE[arm], lw=2.5 if arm == "ref" else 1.8)
            ax.set_title(label, size=12, loc="left", color=INK)
            ax.set_xlabel("$V_{DS}$ (V)" if output else "$V_{GS}$ (V)", size=10)
    if not output:
        axes[1, 1].axhline(0, c=SUB, lw=.85)
        axes[1, 1].axvline(1.375, c=SUB, lw=.9, ls="--")
    return fig


def maps(raw, design):
    fig = page("輸出電導的偏差集中在哪些偏壓？",
               "VSB = 0.5 V。每個偏壓取各種子的有號誤差中位數，紅色為高估，藍色為低估。黑圈標出 VGS = 1.375 V、VDS = 0.7 V。",
               5, design)
    axes = fig.subplots(2, 2)
    fig.subplots_adjust(left=.08, right=.86, top=.74, bottom=.11, hspace=.45, wspace=.21)
    side = int(len(raw["plane_ref"])**.5)
    for ax, arm in zip(axes.flat, ARMS):
        error = np.median([raw[f"plane_{arm}_{s}"][:, 6] for s in raw["seeds"]], 0)-raw["plane_ref"][:, 6]
        a = np.linspace(0, 3.3, side)
        im = ax.pcolormesh(a, a, 1e6*error.reshape(side, side), shading="nearest", cmap="RdBu_r",
                           norm=SymLogNorm(1, vmin=-300, vmax=300), rasterized=True)
        ax.plot(1.375, .7, "o", ms=8, mec=INK, mfc="none", mew=1.4)
        ax.set_title(LABEL[arm], color=COLOR[arm], loc="left", size=12, weight="bold")
        ax.set(xlabel="$V_{GS}$ (V)", ylabel="$V_{DS}$ (V)", xlim=(0, 3.3), ylim=(0, 3.3))
    cb = fig.colorbar(im, cax=fig.add_axes([.89, .13, .014, .58]), extend="both")
    cb.set_label("ANN − V1.1   (µS)")
    return fig


def by_seed(rows, detail, design):
    fig = page("逐次檢查電導與電荷的擬合",
               "三維隨機測試集，每點代表一次訓練。左上圖只計入 V1.1 的輸出電導介於 1 至 50 µS 的偏壓。",
               6, design, legend=ARMS)
    axes = panel(fig)
    index = {(r["arm"], r["seed"]): r for r in detail}
    for ax, (key, title) in zip(axes.flat, [("small_gds_uS", "小輸出電導的 RMSE  (µS)"),
                                            ("qb_pct", "基板電荷相對誤差  (%)"),
                                            ("q_pct", "四端電荷相對誤差  (%)"),
                                            ("cap_pct", "電容矩陣相對誤差  (%)")]):
        for j, arm in enumerate(ARMS):
            runs = [r for r in rows if r["arm"] == arm and r["split"] == "test"]
            y = [dict(r, **index[arm, r["seed"]])[key] for r in runs]
            x = np.arange(len(runs))+.15*(j-1.5)
            ax.scatter(x, [float(v) if v else np.nan for v in y], s=55, c=COLOR[arm])
        ax.set_xticks(np.arange(len(runs)), [f"Seed {r['seed']}" for r in runs])
        if key.endswith("pct"):
            ax.set_yscale("log")
        ax.set_title(title, loc="left", size=12, color=INK)
        ax.margins(x=.1, y=.18)
    return fig


def report(folder):
    folder = Path(folder)

    def read(file):
        with (folder/file).open(encoding="utf-8") as f:
            return list(csv.DictReader(f))

    rows = read("metrics.csv")
    table = summary(rows)
    write_csv(folder/"summary.csv", table)
    with np.load(folder/"signals.npz", allow_pickle=False) as data:
        raw = dict(data)
    counts = {r["arm"]: int(r["points"]) for r in rows if r["split"] == "train"}
    design = f"稀疏 {counts['sparse']} 點    /    密集 {counts['sobol']:,} 點    /    {len(raw['seeds'])} 個種子"
    installed = set(font_manager.get_font_names())
    font = next((f"Noto Sans CJK {k}" for k in ("TC", "JP", "SC") if f"Noto Sans CJK {k}" in installed), None)
    if not font:
        raise RuntimeError("Install fonts-noto-cjk to render Traditional Chinese")
    with plt.rc_context({"font.family": ["DejaVu Sans", font], "pdf.fonttype": 3}), \
            PdfPages(folder/"ANN-Coverage.pdf") as pdf:
        for key, fig in (("summary", overview(table, design)), ("loss", losses(read("history.csv"), design)),
                         ("transfer", curves(raw, design, False)), ("output", curves(raw, design, True)),
                         ("maps", maps(raw, design)), ("seeds", by_seed(rows, read("detail.csv"), design))):
            pdf.savefig(fig)
            fig.savefig(folder/f"{key}.png", dpi=130)
            plt.close(fig)


if __name__ == "__main__":
    import sys
    report(sys.argv[1])
