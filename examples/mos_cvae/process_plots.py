"""Distribution, device spread, high-gate turn and training curves for round 33."""
import csv

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np

from . import curve_vae as cv, process_dc as dc

INK, GREY, TEAL = "#102f48", "#49667b", "#00776c"
COLORS = ("#146eb0", "#c25c18", TEAL)
STYLES = ("--", "-.", ":")
DESC = ("P2   /   參考電壓、遷移率", "P4   /   加入寬度與長度", "P7   /   再加入氧化層、摻雜與飽和速度")


def _page(number, title, note, foot, shape=(2, 2), legend=True):
    fig, axes = plt.subplots(*shape, figsize=(12, 8))
    fig.subplots_adjust(left=.083, right=.957, top=.734, bottom=.124,
                        wspace=.35 if shape[1] == 4 else .26, hspace=.6)
    fig.text(.05, .943, "NMOS   /   33      •      PROCESS VARIATION      /      30 × 5",
             color=TEAL, weight="bold")
    fig.text(.95, .943, f"{number:02d}", color=GREY, ha="right")
    fig.text(.05, .86, title, color=INK, size=19, weight="bold")
    fig.text(.05, .807, note, color=GREY, size=10.5)
    fig.text(.05, .033, foot, color=GREY)
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(color="#dfeaf1", lw=.7)
        ax.tick_params(colors=GREY, labelsize=9)
        for spine in ax.spines.values():
            spine.set_color("#bed1dd")
    if legend:
        items = [Line2D([], [], color=INK, lw=2.6, label="參考值")]
        for seed, color, ls in zip(cv.SEEDS, COLORS, STYLES, strict=True):
            items.append(Line2D([], [], color=color, lw=2, ls=ls, label=f"種子 {seed}"))
        fig.legend(handles=items, ncol=4, frameon=False, loc="upper right",
                   bbox_to_anchor=(.91, .975), columnspacing=1.2, handlelength=2.8)
    return fig, axes.flat


def _title(ax, name):
    ax.set_title(name, loc="left", fontsize=11, pad=8, color=INK)


def _distribution(rows):
    fig, axes = _page(1, "七個變異來源      /      每顆元件只抽一次",
                      "P7 共 256 顆 NMOS。橫軸為相對標稱值的變動百分比，縱軸為元件數。最後一格為合成後的參考電壓。",
                      "限制範圍為 ±5%。超限重抽，柱寬 0.5 個百分點。各圖的刻度相同。", (2, 4), False)
    names = ("參考電壓殘差", "低場遷移率", "寬度 W", "長度 L", "氧化層厚度", "基板摻雜濃度", "飽和速度", "參考電壓合計")
    for ax, key, name in zip(axes, dc.INPUTS+("Vref",), names, strict=True):
        x = [float(r[key+"_pct"]) for r in rows if r["group"] == "P7"]
        ax.hist(x, bins=np.linspace(-5, 5, 21), color=TEAL if key != "Vref" else COLORS[0],
                edgecolor="white", lw=.6)
        _title(ax, name)
        ax.set(xlim=(-5, 5), ylim=(0, 60), xlabel="相對變動  (%)")
    return fig


def _sweep(ax, signals, group, col, title, zoom=False, nominal=False):
    part = slice(117 if zoom else 67, 134)
    x = signals["bias"][part, 0]
    scale = (1e3, 1e3, 1e6)[col]
    def curve(key):
        y = signals[key]
        return (y.mean(0) if y.ndim == 3 else y)[part, col]*scale
    ax.plot(x, curve("nominal" if nominal else group+"_ref"), lw=2.7, color=INK)
    for seed, color, ls in zip(cv.SEEDS, COLORS, STYLES, strict=True):
        ax.plot(x, curve(f"{group}_{seed}"+("_zero" if nominal else "")), color=color, ls=ls, lw=2)
    if zoom:
        ax.axvspan(2.9, 3.2, color="#f7d999", alpha=.32, zorder=-1)
    ax.set(xlim=(x[0], x[-1]), xlabel=r"$V_{GS}$   (V)")
    _title(ax, title)


def _electrical(signals):
    fig, axes = _page(2, "P7      /      七項變異下的電性擬合",
                      "固定汲壓 1.8 V，各線為 64 顆留測元件的平均值。逐顆編碼後固定掃描，右下圖放大高閘壓區。",
                      "設計尺寸 W = 10 µm、L = 0.55 µm      /      VSB = 0 V      /      300.15 K      /      黃色區間為 2.9 至 3.2 V")
    for i, name in enumerate((r"$I_D$   (mA)", r"$g_m$   (mS)", r"$g_{ds}$   (µS)", "gds   (µS)     /     高閘壓放大")):
        _sweep(axes[i], signals, "P7", min(i, 2), name, zoom=i == 3)
    return fig


def _turns(signals):
    fig, axes = _page(3, "輸出電導轉折      /      固定汲壓 1.8 V",
                      "前三圖比較逐顆編碼後的 64 顆平均電導。右下圖將 P7 的原始 z 固定為零，改與標稱元件比較。",
                      "縱軸均為 gds (µS)，各圖依數據範圍調整。黃色區間用來量化降幅。")
    for i, group in enumerate(dc.GROUPS):
        _sweep(axes[i], signals, group, 2, DESC[i], zoom=True)
    _sweep(axes[3], signals, "P7", 2, "P7   /   原始 z = 0 與標稱元件", zoom=True, nominal=True)
    return fig


def _scatter(signals):
    fig, axes = _page(4, "同一偏壓下，模型能分辨每一顆元件嗎？",
                      "每個顏色各有 64 顆留測元件，虛線是預測與參考相同的位置。所有圖使用相同的電流範圍。",
                      "VGS = 3.3 V      /      VDS = 1.8 V      /      右下圖只顯示參考電流的分布。", legend=False)
    for i, group in enumerate(dc.GROUPS):
        ax = axes[i]
        y = signals[group+"_ref"][:, 133, 0]*1e3
        for seed, color in zip(cv.SEEDS, COLORS, strict=True):
            p = signals[f"{group}_{seed}"][:, 133, 0]*1e3
            ax.scatter(y, p, color=color, s=13, alpha=.66, label=f"種子 {seed}")
        _title(ax, DESC[i])
        ax.set(xlabel="參考電流  (mA)", ylabel="預測電流  (mA)")
        axes[3].scatter(y, np.full_like(y, i), color=COLORS[i], alpha=.6, s=19)
    bounds = np.array([ax.get_ylim() for ax in axes[:3]]+[axes[3].get_xlim()])
    lim = (bounds.min(), bounds.max())
    for ax in axes[:3]:
        ax.plot(lim, lim, "--", color=INK, lw=1)
        ax.set(xlim=lim, ylim=lim)
    _title(axes[3], "參考元件的電流分散程度")
    axes[3].set(xlim=lim, ylim=(-.5, 2.5), xlabel="參考電流  (mA)")
    axes[3].set_yticks(range(3), dc.GROUPS.keys())
    axes[3].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=3,
               frameon=False, bbox_to_anchor=(.91, .975))
    return fig


def _loss(rows):
    fig, axes = _page(5, "30 × 5      /      各訓練階段的損失",
                      "每條線是三個種子在該步數的中位數，訓練損失取記錄區間平均，驗證損失取當下值。縱軸為對數刻度。",
                      "VAE 訓練 2,000 步，再固定 Encoder 訓練電流 ANN 20,000 步。各模型依自身驗證損失選擇權重。", legend=False)
    for ax, stage, metric, name in zip(axes, ("vae", "vae", "eight", "eight"),
                                        ("train", "val")*2, ("VAE 訓練", "VAE 驗證", "ANN 訓練", "ANN 驗證"), strict=True):
        for group, color, ls in zip(dc.GROUPS, COLORS, ("-", "--", "-."), strict=True):
            batch = [r for r in rows if r["group"] == group and r["stage"] == stage]
            x = [int(r["step"]) for r in batch if int(r["seed"]) == cv.SEEDS[0]]
            y = np.array([float(r[metric]) for r in batch]).reshape(len(cv.SEEDS), -1)
            ax.semilogy(x, np.median(y, axis=0), ls, lw=1.8, color=color, label=group)
        _title(ax, name)
        ax.set_xlabel("更新步數")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=3,
               frameon=False, bbox_to_anchor=(.91, .975))
    return fig


def _errors(signals):
    fig, axes = _page(6, "四條掃描      /      哪裡的輸出電導最難預測？",
                      "每個偏壓先對 64 顆留測元件計算 gds 的 RMSE，再取三個種子的中位數。縱軸單位為 µS。",
                      "所有面板共用相同的誤差刻度。上排固定汲壓，下排固定閘壓。", legend=False)
    for group, color, ls in zip(dc.GROUPS, COLORS, ("-", "--", "-."), strict=True):
        ref = signals[group+"_ref"][:, :, 2]
        err = np.stack([signals[f"{group}_{s}"][:, :, 2]-ref for s in cv.SEEDS])
        rms = 1e6*np.median(np.sqrt(np.mean(err**2, axis=1)), axis=0)
        for i, part in enumerate(np.split(rms, 4)):
            axes[i].plot(signals["bias"][:67, 0], part, lw=2, ls=ls, color=color, label=group)
    top = max(ax.get_ylim()[1] for ax in axes[:])
    for i, label in enumerate(("VDS = 0.7 V", "VDS = 1.8 V", "VGS = 1.5 V", "VGS = 2.8 V")):
        _title(axes[i], label)
        axes[i].set(xlim=(0., 3.3), ylim=(0., top), xlabel="VGS  (V)" if i < 2 else "VDS  (V)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=3,
               frameon=False, bbox_to_anchor=(.91, .975))
    return fig


def render(out):
    def read(name):
        with (out/(name+".csv")).open(encoding="utf-8") as f:
            return list(csv.DictReader(f))
    style = {"font.family": ["DejaVu Sans", "Noto Sans CJK JP"],
             "axes.labelcolor": GREY, "text.color": INK}
    with plt.rc_context(style), PdfPages(out/"Variation33.pdf") as pdf:
        with np.load(out/"signals.npz") as file:
            signals = dict(file)
        for name, draw, values in (("distribution", _distribution, read("cards")),
                                   ("electrical", _electrical, signals), ("turns", _turns, signals),
                                   ("spread", _scatter, signals), ("loss", _loss, read("history")),
                                   ("errors", _errors, signals)):
            fig = draw(values)
            fig.savefig(out/(name+".png"), dpi=150)
            pdf.savefig(fig)
            plt.close(fig)
