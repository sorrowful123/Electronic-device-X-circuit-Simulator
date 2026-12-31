"""Round 20. Compare the same test devices and bias grids across initialization and loss."""
import csv
from pathlib import Path

from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
import torch

from . import curve_gds as exp, curve_vae as cv, curve_results as cr
from .train import write_csv

# Directory, starting log10 offset, coefficient, label, color, line style.
RUNS = ((".", 0., 0., "原始   /   0", "#748798", "--"),
        (exp.RUN, 0., 25., "原始   /   25", "#aa492a", ":"),
        (exp.CONTROL, -3., 0., "mS   /   0", "#9b6505", "-."),
        (exp.SHIFT, -3., 25., "mS   /   25", "#0069af", "-"))
INK, SUB, TEAL = "#14304a", "#526b7e", "#047461"


def aggregate(rows, arm, sweep):
    group = [r for r in rows if r["arm"] == arm and r["sweep"] == sweep]
    result = dict(arm=arm, sweep=sweep)
    for k in ("id_nrmse", "gm_nrmse", "gds_rmse_S", "variation_r2"):
        result[k] = np.median([float(r[k]) for r in group])
    for k in ("negative", "count"):
        result[k] = sum(int(r[k]) for r in group)
    return result


def collect(root, profile, seeds, raw):
    dest = Path(root)/"comparison"/profile
    dest.mkdir(parents=True, exist_ok=True)
    tables = {k: [] for k in ("history", "audit", "prior", "scores", "summary", "sign")}
    curves, codes = {}, {}
    for run, offset, weight, *_ in RUNS:
        meta = dict(offset=offset, weight=weight)
        path = Path(root)/run
        for seed in seeds:
            ck = torch.load(cv.folder(path, profile)/f"s{seed}"/"model.pt",
                            map_location="cpu", weights_only=True)
            if ck.get("gds_weight", 0.) != weight or ck.get("initial_bias_shift", 0.) != offset:
                raise ValueError(f"Unexpected condition for {run}, seed {seed}")
        f = cr.evaluate(path, profile, seeds, raw)
        for name in ("history", "audit", "prior", "scores"):
            with (f/(name+".csv")).open(encoding="utf8") as stream:
                rows = [dict(**meta, **r) for r in csv.DictReader(stream) if r.get("stage") != "vae"]
            tables[name].extend(rows)
            if name == "scores":
                for arm in cv.ARMS:
                    for sweep in ("probe", "obs", *cv.SWEEPS):
                        tables["summary"].append(dict(**meta, **aggregate(rows, arm, sweep)))
        for seed in seeds:
            with np.load(f/f"s{seed}"/"signals.npz") as sig:
                code = sig["code"]
                np.testing.assert_array_equal(code, codes.setdefault(seed, code))
                for arm in cv.ARMS:
                    for k in ("probe", "obs"):
                        pred = sig[arm+"_"+k]
                        curves.setdefault((run, arm, k), []).append(pred.mean(0))
                        g = pred[..., 2]
                        if arm == "eight" and k == "probe":
                            curves.setdefault((run, "sign"), []).append(g.copy())
                        tables["sign"].append(dict(**meta, arm=arm, seed=seed, sweep=k,
                                                   below_minus_1uS=int((g < -1.e-6).sum()),
                                                   minimum_S=g.min(), count=g.size))
    for name, rows in tables.items():
        write_csv(dest/(name+".csv"), rows)
    return dest, tables, curves


def page(num, title, subtitle, footer):
    fig = plt.figure(figsize=(13.4, 8.5), facecolor="white")
    fig.text(.057, .94, "MOSFET     /     V1.1        20     /     VAE + ANN      ·      gds",
             color=TEAL, size=11, weight="bold")
    fig.text(.947, .94, f"{num:02d}", ha="right", color=SUB, size=12)
    fig.text(.055, .876, title, size=21, color=INK, weight="bold")
    fig.text(.057, .824, subtitle, size=11.5, color=SUB)
    fig.text(.057, .025, "NMOS    ·    W 10 µm     /     L 0.55 µm     /     300.15 K     /     VSB = 0 V"
             "          |          "+footer, size=10, color=SUB)
    return fig


def overview(rows, footer):
    fig = page(1, "輸出電導損失的係數設為 25，會改善擬合嗎？",
               "每顆元件用兩條曲線取得固定的 z。表中曲線數為 ANN 訓練所用，測試合併四條未見掃描。", footer)
    cells = []
    for arm in cv.ARMS:
        for _, offset, w, *_ in RUNS:
            r, = [r for r in rows if (r["arm"], r["offset"], r["weight"], r["sweep"]) ==
                  (arm, offset, w, "probe")]
            cells.append(["2 條" if arm == "two" else "8 條", "原始" if offset == 0 else "mS",
                          str(int(w)), f"{r['id_nrmse']*100:.3f}", f"{r['gm_nrmse']*100:.2f}",
                          f"{r['gds_rmse_S']*1e6:.2f}", f"{r['negative']*100/r['count']:.2f}",
                          f"{r['variation_r2']:.3f}"])
    ax = fig.add_axes([.055, .265, .89, .511])
    ax.axis("off")
    labels = ["ANN", "初始化", "係數", "ID  %", "gm  %", "gds  µS", "負 gds  %", "變異 R²"]
    table = ax.table(cellText=cells, colLabels=labels, cellLoc="center", bbox=(0, 0, 1, 1))
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    for (i, j), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor(INK if not i else ("#eef4fa" if i <= 4 else "#eaf6f2"))
        cell.set_text_props(color="white" if not i else (RUNS[(i-1)%4][-2] if j in (1, 2) else INK),
                            weight="bold" if not i or j in (1, 2) else "normal")
    for y, line in zip((.196, .141, .086), (
            "mS 組把輸出層初始偏置減 3，讓初始電流與電導各縮小至千分之一。兩種初始化均使用相同電流公式。",
            "ID 與 gm 為峰值正規化 RMSE，gds 為絕對 RMSE。變異 R² 針對各偏壓扣除跨元件平均後的電流。",
            "誤差與 R² 取種子中位數。負 gds 比例合計所有種子，門檻為 −10 pS。係數作用於訓練 RMS 正規化後的電導 MSE。")):
        fig.text(.057, y, line, color=SUB, size=11)
    return fig


def axes_grid(fig, runs, ref=True):
    lines = [Line2D([], [], color=INK, label="V1.1", lw=2.)] if ref else []
    lines += [Line2D([], [], color=c, lw=2.3, ls=s, label=t) for _, _, _, t, c, s in runs]
    fig.legend(handles=lines, loc="upper left", ncol=len(lines), frameon=False,
               bbox_to_anchor=(.047, .804), fontsize=11, labelcolor=INK)
    axes = fig.subplots(2, 2)
    fig.subplots_adjust(left=.095, right=.948, top=.704, bottom=.113, hspace=.55, wspace=.235)
    for ax in axes.flat:
        ax.grid(color="#e3ecf1", lw=.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=SUB, labelsize=10)
        for spine in ax.spines.values():
            spine.set_color("#bbcad3")
    return axes


def plot_bias(num, arm, raw, curves, footer, *, transfer=False, direct=False):
    runs = RUNS[:2] if direct else (RUNS[0], *RUNS[2:])
    title = ("兩條" if arm == "two" else "八條")+"訓練曲線     /     "
    title += "固定汲壓，掃描閘壓" if transfer else "固定閘壓，掃描汲壓"
    note = "原始初始化的直接比較。" if direct else "比較 mS 初始化下的兩種權重與原始基準。"
    fig = page(num, title, note+"  每條線先取測試元件平均，再取種子中位數。下排水平線為零電導。", footer)
    axes = axes_grid(fig, runs)
    points = cv.grid("probe")
    for col in range(2):
        start = (col+(0 if transfer else 2))*67
        sl = slice(start, start+67)
        x = points[sl, 0 if transfer else 1]
        label = ("VDS" if transfer else "VGS")+f" = {points[start, int(transfer)]:g} V"
        for ax, k in zip(axes[:, col], (1 if transfer else 0, 2)):
            ax.plot(x, raw["test_probe"].mean(0)[sl, k]*1e6, color=INK, lw=2.)
            for name, _, _, _, color, ls in runs:
                y = np.median(curves[name, arm, "probe"], axis=0)[sl, k]
                ax.plot(x, y*1e6, color=color, ls=ls, lw=2.)
            signal = ("ID  (µA)", "gm  (µS)", "gds  (µS)")[k]
            ax.set_title(signal+"     /     "+label, loc="left", color=INK, size=12)
            ax.set_xlabel("VGS  (V)" if transfer else "VDS  (V)", color=SUB)
            ax.set_xlim(0, 3.3)
            if k == 2:
                ax.axhline(0., lw=.8, color=SUB)
    return fig


def loss(rows, footer):
    fig = page(6, "相同損失下，初始電導尺度的影響",
               "兩欄的目標函數不同，請在同欄比較。實驗各更新 20,000 步，曲線為驗證損失中位數，陰影為種子範圍。", footer)
    axes = axes_grid(fig, RUNS, False)
    for row, arm in enumerate(cv.ARMS):
        for _, offset, weight, _, color, ls in RUNS:
            sub = [r for r in rows if (r["offset"], r["weight"], r["stage"]) == (offset, weight, arm)]
            steps = sorted({int(r["step"]) for r in sub})
            vals = np.array([float(r["val"]) for r in sub]).reshape(-1, len(steps))
            ax = axes[row, int(weight > 0)]
            ax.fill_between(steps, vals.min(0), vals.max(0), color=color, alpha=.12)
            ax.semilogy(steps, np.median(vals, 0), ls=ls, color=color, lw=2.)
            ax.set_title(("兩條" if row == 0 else "八條")+f"曲線     /     係數 {weight:g}",
                         loc="left", color=INK, size=12)
            ax.set_xlabel("Adam 更新次數", color=SUB)
    return fig


def negative_rates(slopes):
    return (np.asarray(slopes) < -1.e-11).mean(axis=(0, 1))*100


def signs(curves, footer):
    fig = page(7, "負輸出電導集中在哪些偏壓？",
               "八條訓練曲線。每點合計所有種子和測試元件，縱軸為 gds 低於 −10 pS 的比例。V1.1 在四條線上均為零。", footer)
    runs = (RUNS[0], *RUNS[2:])
    axes = axes_grid(fig, runs, False)
    points = cv.grid("probe")
    for index, ax in enumerate(axes.flat):
        sl = slice(67*index, 67*(index+1))
        col = int(index >= 2)
        label = ("VGS" if col else "VDS")+f" = {points[sl.start, 1-col]:g} V"
        for name, _, _, _, color, style in runs:
            rate = negative_rates(curves[name, "sign"])[sl]
            ax.plot(points[sl, col], rate, color=color, ls=style, lw=2.)
        ax.set_title(label, loc="left", color=INK, size=12)
        ax.set(xlim=(0, 3.3), ylim=(-3, 103), xlabel="VDS  (V)" if col else "VGS  (V)",
               ylabel="負 gds  (%)")
    return fig


def report(root, profile, seeds, raw):
    dest, tables, curves = collect(root, profile, seeds, raw)
    footer = f"{len(raw['test_obs'])} 顆測試元件    /    {len(seeds)} 個種子"
    installed = set(font_manager.get_font_names())
    font = next((name for name in ("Noto Sans CJK TC", "Noto Sans CJK JP", "Noto Sans CJK SC")
                 if name in installed), None)
    if not font:
        raise RuntimeError("Install fonts-noto-cjk to draw Chinese labels")
    with plt.rc_context({"font.family": ["DejaVu Sans", font], "pdf.fonttype": 3}), \
            PdfPages(dest/"MOS-gds25.pdf") as pdf:
        for name, fig in (("summary", overview(tables["summary"], footer)),
                          ("direct", plot_bias(2, "eight", raw, curves, footer, direct=True)),
                          ("drain", plot_bias(3, "eight", raw, curves, footer)),
                          ("transfer", plot_bias(4, "eight", raw, curves, footer, transfer=True)),
                          ("two", plot_bias(5, "two", raw, curves, footer)),
                          ("loss", loss(tables["history"], footer)),
                          ("sign", signs(curves, footer))):
            pdf.savefig(fig)
            fig.savefig(dest/(name+".png"), dpi=125)
            plt.close(fig)
    return dest
