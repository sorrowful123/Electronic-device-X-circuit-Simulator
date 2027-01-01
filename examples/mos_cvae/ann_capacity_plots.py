"""Round 30. Contrast equal-budget networks and the 2 × 4 drain loss grid."""
from collections import defaultdict

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from . import ann_capacity_report as report

INK, GREY, TEAL = "#132e47", "#496578", "#007d76"
COLORS = {"V": INK, "B": "#847362", "W": TEAL, "D": "#c44830"}
FAMILIES = {"B": "128 × 9", "W": "192 × 9", "D": "128 × 19"}
MIX = ["#847362", "#007d76", "#1668b1", "#974eaa"]
X = np.linspace(0., 3.3, 67)


def page(title, note, footer, number):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.subplots_adjust(left=.084, right=.966, bottom=.125, top=.739, wspace=.23, hspace=.55)
    fig.text(.046, .943, "NMOS    /    30      •      PURE ANN      /      WIDTH AND DEPTH",
             color=TEAL, weight="bold", size=11)
    fig.text(.953, .943, f"{number:02d}", color=GREY, ha="right")
    fig.text(.046, .878, title, size=20, color=INK, weight="bold")
    fig.text(.046, .832, note, size=10.5, color=GREY)
    fig.text(.046, .026, footer, size=10, color=GREY)
    for ax in axes.flat:
        ax.grid(color="#e0e9ef", linewidth=.7)
        ax.set_axisbelow(True)
        ax.tick_params(colors=GREY, labelsize=9)
        for line in ax.spines.values():
            line.set_edgecolor("#bacdd8")
    return fig, axes


def title(ax, text):
    ax.set_title(text, loc="left", size=11, color=INK, pad=9)


def legend(fig, ax):
    fig.legend(*ax.get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(.976, .817),
               frameon=False, ncol=5, columnspacing=1.25, handlelength=2.7)


def draw(ax, x, y, key, *, color=None, text=None):
    ax.plot(x, y, color=color or COLORS[key[0]], ls="--" if key.startswith("B") and not color else "-",
            lw=2.35 if key == "V1.1" else 1.7, label=text or key)


def _transfer(idx, case, models, medians):
    note = "相同取樣、損失與更新次數。右欄放大高閘壓，陰影標出 2.90 至 3.20 V。"
    foot = "VDS = 1.8 V     VSB = 0 V     300.15 K    •    種子逐點中位數。上排使用訓練過的尺寸，下排使用全新尺寸。"
    fig, axes = page(f"{case}    /    加寬和加深後的輸出電導", note, foot, idx)
    for row, size in enumerate((report.SIZES[0], report.NEW[0])):
        i = report.SIZES.index(size)
        for col, ax in enumerate(axes[row]):
            title(ax, f"W = {size[0]:g} µm    L = {size[1]:g} µm")
            first = 48 if col else 0
            ax.axvspan(2.9, 3.2, color="#eef3f7")
            for name in ["V1.1", *models]:
                draw(ax, X[first:], medians[name][i, 67+first:134, 6]*1.e6, name,
                     text=FAMILIES.get(name[0], "V1.1"))
            ax.set(xlabel="VGS  (V)", ylabel="gds  (µS)", xlim=(X[first], 3.3))
    legend(fig, axes[0, 0])
    return fig


def _electric(idx, case, models, medians):
    fig, axes = page(f"{case}    /    全新尺寸的電流與偏導", "W = 11.9 µm，L = 0.56 µm。三個電導都從同一個電流輸出微分取得。",
                     "VDS = 1.8 V     VSB = 0 V     300.15 K    •    種子逐點中位數。", idx)
    for ax, (j, text) in zip(axes.flat, [(0, "ID  (µA)"), (5, "gm  (µS)"),
                                        (6, "gds  (µS)"), (7, "gmb  (µS)")]):
        title(ax, text)
        for name in ["V1.1", *models]:
            draw(ax, X, medians[name][-4, 67:134, j]*1.e6, name, text=FAMILIES.get(name[0], "V1.1"))
        ax.set(xlabel="VGS  (V)", xlim=(0, 3.3))
    legend(fig, axes[0, 0])
    return fig


def _fractions(idx, net, medians):
    fig, axes = page(FAMILIES[net]+"    /    小比例 Asinh 的影響",
                     "固定 12 個隨機點加 4 個掃描點。左欄只改變 Asinh 比例，右欄另加入相鄰電導差值損失。",
                     "VDS = 1.8 V    VSB = 0 V    300.15 K    •    固定閘壓掃汲壓的訓練點不計入差值損失。", idx)
    for row, size in enumerate((report.SIZES[0], report.NEW[0])):
        i = report.SIZES.index(size)
        for col, cases in enumerate([("P0", "F1", "F2", "F3"), ("P1", "F4", "F5", "F6")]):
            ax = axes[row, col]
            title(ax, f"W = {size[0]:g} µm    L = {size[1]:g} µm    /    λ = {col}")
            draw(ax, X[48:], medians["V1.1"][i, 115:134, 6]*1.e6, "V1.1")
            for k, case in enumerate(cases):
                key = net+"-"+case
                if key in medians:
                    draw(ax, X[48:], medians[key][i, 115:134, 6]*1.e6, key,
                         color=MIX[k], text=case+"  "+("0%", "1%", "5%", "10%")[k])
            ax.set(xlim=(2.4, 3.3), xlabel="VGS  (V)", ylabel="gds  (µS)")
            if not row:
                ax.legend(frameon=False, fontsize=8, ncol=2, loc="lower left")
    return fig


def _errors(idx, names, tables):
    fig, axes = page("未見尺寸的輸出電導誤差與負值率",
                     "B 為基準，W 為加寬，D 為加深。小電導區取參考值 1 至 50 µS，負值超標指預測低於 −1 µS。",
                     "誤差先取尺寸中位數再取種子中位數。負值率合併所有種子與測試點計算。", idx)
    s = {(r["model"], r["group"], r["split"]): r for r in tables["summary"]}
    for ax, (text, split, key) in zip(axes.flat, [
            ("全偏壓 RMSE  (µS)", "volume", "gds_uS"),
            ("小電導 RMSE  (µS)", "volume", "small_gds_uS"),
            ("1.8 V 掃描 RMSE  (µS)", "VD1.8", "gds_uS"),
            ("全偏壓負值超標率  (%)", "volume", "negative_pct")]):
        title(ax, text)
        for group, label, color, symbol in [("old16", "第 27 輪留測 16 組", INK, "o"),
                                             ("new4", "本輪新增 4 組", TEAL, "D")]:
            y = [s[name, group, split][key] for name in names]
            ax.scatter(range(len(names)), [np.nan if a == "" else a for a in y],
                       label=label, color=color, marker=symbol, s=34)
        ax.set_xticks(range(len(names)), names, rotation=40, ha="right")
        if key != "negative_pct" and ax.get_ylim()[1] > 2*max(ax.get_ylim()[0], .01):
            ax.set_yscale("log")
    legend(fig, axes[0, 0])
    return fig


def _loss(idx, groups, tables):
    fig, axes = page("訓練與共同驗證損失", "左欄為各自的訓練目標，右欄為相同的驗證目標。每條曲線取各種子在該步的中位數。",
                     "相同偏壓與驗證目標。選模時不讀取任何未見尺寸。", idx)
    for row, models in enumerate(groups):
        for col, stat in enumerate(("train", "val")):
            ax = axes[row, col]
            title(ax, ("訓練" if not col else "共同驗證")+"    /    "+models[0].split("-")[1])
            for name in models:
                values = defaultdict(list)
                for rec in tables["history"]:
                    if rec["model"] == name:
                        values[rec["step"]].append(rec[stat])
                draw(ax, list(values), [np.median(v) for v in values.values()], name)
            ax.set(xlabel="Update", ylabel="Loss", yscale="log")
            ax.legend(frameon=False, fontsize=8)
    if len(groups) == 1:
        for ax in axes[1]:
            ax.axis("off")
    return fig


def plot(folder, medians, tables):
    names = list(medians)[1:]
    groups = {case: [n for n in names if n.split("-")[1] == case] for case in report.exp.CASES}
    groups = {k: v for k, v in groups.items() if v}
    targets = [k for k in report.exp.CONTROLS if k in groups] or list(groups)[:2]
    with plt.rc_context({"font.family": ["DejaVu Sans", "Noto Sans CJK JP"],
                         "axes.labelcolor": GREY, "font.size": 10}), PdfPages(folder/"Capacity30.pdf") as pdf:
        number = 0

        def save(name, fn, *args):
            nonlocal number
            number += 1
            fig = fn(number, *args)
            pdf.savefig(fig)
            fig.savefig(folder/(name+".png"), dpi=145)
            plt.close(fig)

        for case in targets:
            save("turn-"+case, _transfer, case, groups[case], medians)
        for net in FAMILIES:
            if sum(n.startswith(net+"-") for n in names) > 2:
                save("blend-"+net, _fractions, net, medians)
        save("electric", _electric, targets[-1], groups[targets[-1]], medians)
        for start in range(0, len(names), 12):
            save("errors"+(str(start) if start else ""), _errors, names[start:start+12], tables)
        save("loss", _loss, [groups[k] for k in targets], tables)
