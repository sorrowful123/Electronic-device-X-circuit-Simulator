"""Plots from paired seeds. Keep the V1.1 reference visible for each ablation."""
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from . import ann_shape as exp, ann_shape_report as report

INK, GREY, TEAL = "#122e47", "#4c687c", "#007f76"
COLORS = {"V1.1": INK, "A": "#857361", "AC1": TEAL, "AC2": "#1769bd",
          "AC3": "#8c48a6", "C": "#da5728", "P0": "#8271bd", "P01": TEAL,
          "P1": "#2173b5", "P10": "#dc6e10", "SELU-A": "#be3964"}
X = np.arange(67)*.05


def _axes(title, note, footer, page):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.subplots_adjust(left=.085, right=.964, bottom=.12, top=.741, hspace=.56, wspace=.255)
    fig.text(.046, .943, "NMOS     /     29      •      PURE ANN      /      DRAIN CONDUCTANCE",
             color=TEAL, weight="bold", size=11)
    fig.text(.953, .943, f"{page:02d}", color=GREY, ha="right")
    fig.text(.046, .88, title, size=20, color=INK, weight="bold")
    fig.text(.046, .84, note, size=10.5, color=GREY)
    fig.text(.046, .027, footer, color=GREY, size=10)
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(color="#e1eaf0", linewidth=.7)
        ax.tick_params(labelsize=9, colors=GREY)
        for side in ax.spines.values():
            side.set_edgecolor("#bacdd8")
    return fig, axes


def _legend(fig, ax):
    fig.legend(*ax.get_legend_handles_labels(), ncol=6, frameon=False, fontsize=10,
               handlelength=2.8, columnspacing=1.15, loc="upper right", bbox_to_anchor=(.976, .817))


def _title(ax, title):
    ax.set_title(title, loc="left", size=10.5, color=INK, pad=9)


def _line(ax, x, y, name):
    ax.plot(x, y, color=COLORS.get(name, COLORS.get(name.removeprefix("SELU-"), TEAL)),
            lw=2.4 if name == "V1.1" else 1.7, ls="--" if name in ("A", "P0") else "-",
            label=name, alpha=.97)


def _transfer(page, title, note, models, medians):
    fig, axes = _axes(title, note, "VDS = 1.8 V     VSB = 0 V     300.15 K     •     逐點種子中位數。陰影為計算降幅的 2.90 至 3.20 V。", page)
    for row, size in enumerate((report.SIZES[0], report.NEW[0])):
        idx = report.SIZES.index(size)
        for col, ax in enumerate(axes[row]):
            _title(ax, f"W = {size[0]:g} µm   L = {size[1]:g} µm    /    "+("新增留測" if row else "訓練尺寸"))
            start = 48 if col else 0
            ax.axvspan(2.9, 3.2, color="#eff3f6")
            for name in ["V1.1", *models]:
                _line(ax, X[start:], 1.e6*medians[name][idx, 67+start:134, 6], name)
            ax.set(xlabel="VGS  (V)", ylabel="gds  (µS)", xlim=(X[start], 3.3))
    _legend(fig, axes[0, 0])
    return fig


def _selu(page, models, medians):
    fig, axes = _axes("更換隱藏層激活函數", "同一組新尺寸 W = 10.8 µm、L = 0.59 µm。保留相同輸出層與初始化。選取相同損失的模型對照。",
                      "VDS = 1.8 V     VSB = 0 V     300.15 K     •     逐點種子中位數。縱軸為 SI 單位的分量換算。", page)
    for ax, (key, title, unit) in zip(axes.flat, ((0, "ID", "µA"), (5, "gm", "µS"),
                                                  (6, "gds", "µS"), (7, "gmb", "µS"))):
        _title(ax, f"{title}    ({unit})")
        for name in ["V1.1", *models]:
            _line(ax, X, 1.e6*medians[name][-4, 67:134, key], name)
        ax.set(xlabel="VGS  (V)", xlim=(0, 3.3))
    _legend(fig, axes[0, 0])
    return fig


def _summary(page, models, tables):
    fig, axes = _axes("留測尺寸的電導誤差與負值率", "對照原 16 組留測尺寸和第 29 輪新增的 4 組尺寸。小電導區依 V1.1 的 1 至 50 µS 劃分。",
                      "RMSE 先取尺寸中位數再取種子中位數，負值率合併計數。前三張採對數縱軸，數值越小越好。", page)
    summary = {(r["model"], r["group"], r["split"]): r for r in tables["summary"]}
    items = (("全偏壓 RMSE  (µS)", "volume", "gds_uS"), ("小電導 RMSE  (µS)", "volume", "small_gds_uS"),
             ("固定汲壓 1.8 V 掃描 RMSE  (µS)", "VD1.8", "gds_uS"),
             ("全偏壓 gds < −1 µS  (%)", "volume", "negative_pct"))
    for ax, (title, split, key) in zip(axes.flat, items):
        _title(ax, title)
        for group, label, color, marker in (("old16", "原 16 組", INK, "o"), ("new4", "新 4 組", TEAL, "D")):
            y = [summary[name, group, split][key] for name in models]
            ax.scatter(range(len(models)), [float(a) if a != "" else np.nan for a in y],
                       label=label, color=color, marker=marker, s=34)
        if key != "negative_pct":
            ax.set_yscale("log")
        ax.set_xticks(range(len(models)), models, rotation=35, ha="right")
    _legend(fig, axes[0, 0])
    return fig


def _loss(page, models, tables):
    fig, axes = _axes("訓練與共同驗證誤差", "上排比較 Linear 與 Asinh 配比，下排比較連續取樣和差值損失。各欄共用同一批驗證資料。",
                      "三維驗證偏壓只取九個訓練尺寸。訓練目標的尺度不同，選模使用相同的驗證損失。", page)
    for row, group in enumerate(models):
        for col, key in enumerate(("train", "val")):
            ax = axes[row, col]
            _title(ax, "訓練目標" if not col else "共同驗證目標")
            for name in group:
                rows = [r for r in tables["history"] if r["model"] == name]
                steps = sorted({r["step"] for r in rows})
                records = {}
                for r in rows:
                    records.setdefault(r["step"], []).append(r[key])
                _line(ax, steps, [np.median(records[s]) for s in steps], name)
            ax.set(xlabel="Update", ylabel="Loss", yscale="log")
        if group:
            axes[row, 1].legend(frameon=False, fontsize=8, ncol=2)
    return fig


def plot(folder, medians, tables):
    names = list(medians)[1:]
    with plt.rc_context({"font.family": ["DejaVu Sans", "Noto Sans CJK JP"],
                         "axes.labelcolor": GREY, "font.size": 10}), PdfPages(folder/"Shape29.pdf") as pdf:
        page = 0

        def save(name, func, *args):
            nonlocal page
            page += 1
            fig = func(page, *args)
            pdf.savefig(fig)
            fig.savefig(folder/(name+".png"), dpi=145)
            plt.close(fig)

        for act in exp.ARMS:
            prefix = "" if act == "tanh" else "SELU-"
            pick = lambda keys: [prefix+k for k in keys if prefix+k in names]
            alpha, paired = pick(exp.ALPHAS), pick(exp.DELTAS)
            if len(alpha) > 1 or (not paired and len(names) == 1):
                save(prefix+"blend", _transfer, act.upper()+"    /    線性與 Asinh 電導損失",
                     "A、AC1、AC2、AC3、C 的線性比重依序為 100%、75%、50%、25%、0%。右圖放大高閘壓範圍。",
                     alpha, medians)
            if paired:
                save(prefix+"delta", _transfer, act.upper()+"    /    相鄰閘壓的電導差值",
                     "A 使用原批次。P0、P01、P1、P10 使用連續取樣，差值損失權重依序為 0、0.1、1、10。",
                     pick(["A"])+paired, medians)
        shared = [c for c in exp.CASES if c in names and "SELU-"+c in names]
        if shared:
            save("selu", _selu, [shared[0], "SELU-"+shared[0]], medians)
        for i in range(0, len(names), 10):
            group = names[i:i+10]
            suffix = str(i//10+1) if i else ""
            save("summary"+suffix, _summary, group, tables)
            regular = [m for m in group if m.removeprefix("SELU-") in exp.ALPHAS]
            paired = [m for m in group if m not in regular or m in ("A", "SELU-A")]
            save("loss"+suffix, _loss, [regular, paired], tables)
