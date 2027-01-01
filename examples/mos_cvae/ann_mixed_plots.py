"""Plot bias coverage, electrical curves, matched changes and convergence for round 28."""
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
import numpy as np

from . import ann_geometry as geo, ann_mixed as mix, ann_mixed_report as report

NAVY, TEAL, RUST, GREY = "#132F46", "#007E78", "#C35421", "#48657A"
STYLE = {"V1.1": (NAVY, "-", "V1.1"), "random": (RUST, "--", "全隨機"),
         "mixed": (TEAL, "-", "混合取樣")}
X = np.linspace(0., 3.3, 67)


def _page(title, note, page, footer):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.subplots_adjust(left=.085, right=.965, top=.767, bottom=.12, wspace=.23, hspace=.53)
    fig.text(.046, .947, "NMOS     /     28      •      PURE ANN      /      BIAS SAMPLING",
             fontsize=11, weight="bold", color=TEAL)
    fig.text(.955, .947, f"{page:02d}   /   06", color=GREY, ha="right")
    fig.text(.046, .876, title, size=21, color=NAVY, weight="bold")
    fig.text(.046, .831, note, size=11, color=GREY)
    fig.text(.046, .025, footer, color=GREY, fontsize=10)
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(color="#DEE9EE", linewidth=.7)
        ax.tick_params(colors=GREY, labelsize=9)
        for sp in ax.spines.values():
            sp.set_edgecolor("#B7CBD5")
    return fig, axes


def _title(ax, text):
    ax.set_title(text, loc="left", fontsize=11, color=NAVY, pad=8)


def _legend(fig, ax):
    fig.legend(*ax.get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(.976, .91),
               frameon=False, ncol=3, columnspacing=1.3, handlelength=2.9, fontsize=10)


def _line(ax, x, y, method):
    color, ls, label = STYLE[method]
    ax.plot(x, y, color=color, ls=ls, lw=2.35 if method == "V1.1" else 1.9, label=label)


def _transfer(ax, medians, size, w, zoom):
    i = report.SIZES.index(size)
    sl = slice(48 if zoom else 0, None)
    ax.axvspan(2.9, 3.2, color="#EFF2F6")
    for method in STYLE:
        y = medians[method, 0 if method == "V1.1" else w][i, 67:134, 6]*1.e6
        _line(ax, X[sl], y[sl], method)
    ax.set(xlim=(2.4 if zoom else 0., 3.3), xlabel="VGS  (V)", ylabel="gds  (µS)")


def _anchor(medians, info):
    fig, axes = _page("原尺寸的輸出電導轉折",
                      "W = 10 µm，L = 0.55 µm。左圖為完整掃描，右圖放大高閘壓。陰影標出 2.90 至 3.20 V。",
                      1, info)
    for row, w in enumerate(geo.WEIGHTS):
        for col, ax in enumerate(axes[row]):
            _title(ax, f"w = {w}     /     "+("高閘壓" if col else "完整掃描"))
            _transfer(ax, medians, (10., .55), w, col)
    _legend(fig, axes[0, 0])
    return fig


def _transfer_holdout(medians, info):
    fig, axes = _page("換一組寬度和長度",
                      "上排沿用第 27 輪留測尺寸，下排是本輪新增的留測尺寸。兩者的寬度與長度皆未用於訓練。",
                      2, info)
    for row, size in enumerate(((12.5, .625), mix.FRESH[0])):
        for col, w in enumerate(geo.WEIGHTS):
            ax = axes[row, col]
            _title(ax, f"W = {size[0]:g} µm     L = {size[1]:g} µm     /     w = {w}")
            _transfer(ax, medians, size, w, True)
        limits = [a.get_ylim() for a in axes[row]]
        for ax in axes[row]:
            ax.set_ylim(min(a for a, b in limits), max(b for a, b in limits))
    _legend(fig, axes[0, 0])
    return fig


def _changes(tables, info):
    fig, axes = _page("轉折幅度能否跨尺寸重現？",
                      "每點代表一組留測尺寸。虛線對角線表示預測與 V1.1 一致。負值表示變化方向相反。",
                      3, info)
    for row, (key, title) in enumerate((("fall_uS", "降幅   2.90 → 3.20 V"),
                                        ("rebound_uS", "回升   3.20 → 3.30 V"))):
        values = {(r["sampling"], r["weight"], r["w_um"], r["l_um"]): r[key]
                  for r in tables["bends"] if r["group"] != "seen" and (r["weight"] == 0 or r["seed"] == "median")}
        low, high = min(0., min(values.values())), max(0., max(values.values()))
        delta = (high-low)*.065
        lim = low-delta, high+delta
        for ax, w in zip(axes[row], geo.WEIGHTS):
            _title(ax, f"{title}     /     w = {w}")
            ax.axhline(0., color=GREY, lw=.8)
            ax.plot(lim, lim, "--", color=NAVY, lw=1.4)
            for m, marker in zip(report.SAMPLERS, ("o", "^")):
                points = [(values["V1.1", 0, a, b], val)
                          for (name, wt, a, b), val in values.items() if m == name and w == wt]
                ax.scatter(*zip(*points), color=STYLE[m][0], s=34, marker=marker,
                           label=STYLE[m][2], edgecolors="white", lw=.45, alpha=.92)
            ax.set(xlim=lim, ylim=lim, xlabel="V1.1  (µS)", ylabel="ANN  (µS)")
    _legend(fig, axes[0, 0])
    return fig


def _coverage(profile):
    base = geo.points(profile)["train"]
    fig, axes = _page("同一筆預算，兩種偏壓分布",
                      f"每個尺寸共 {len(base):,} 點。上排顯示基板偏壓不超過 0.1 V 的工作點，下排放大高閘壓區。",
                      4, "橘框為 VGS = 2.9 至 3.2 V，VDS = 1.7 至 1.9 V。虛線為留測的 1.8 V，九種訓練尺寸共用偏壓座標。")
    for col, pts in enumerate((base, mix.training_points(profile))):
        g, d, b, _ = pts.T
        mask = b <= .1
        region = mask & (g >= 2.9) & (g <= 3.2) & (abs(d-1.8) <= .1)
        for row, ax in enumerate(axes[:, col]):
            ax.scatter(g[mask], d[mask], s=22 if row else 7, lw=0, color=TEAL, alpha=.84)
            ax.axhline(1.8, color=NAVY, lw=1., ls="--")
            ax.add_patch(Rectangle((2.9, 1.7), .3, .2, fill=False, edgecolor=RUST, lw=1.6))
            ax.set(xlim=(2.4 if row else 0., 3.3), ylim=(1.5, 2.1) if row else (0., 3.3),
                   xlabel="VGS  (V)", ylabel="VDS  (V)")
            name = "全隨機" if not col else "混合取樣"
            count = f"框內 {region.sum()} 點" if row else f"VSB ≤ 0.1 V 共 {mask.sum():,} 點"
            _title(ax, f"{name}     /     {count}")
    return fig


def _summary(tables):
    fig, axes = _page("不同偏壓範圍的表現",
                      "前兩欄為第 27 輪留測與新增尺寸的隨機偏壓。後兩欄只用新增四組尺寸。",
                      5, "電導誤差先取尺寸中位數，再取種子中位數。負電導比例為全部預測中低於 −1 µS 的百分比。")
    splits = (("unseen", "volume"), ("fresh", "volume"), ("fresh", "plane"), ("fresh", "near"))
    labels = ("原 16 組", "新 4 組", "基板零偏壓", "轉折附近")
    x = np.arange(len(splits))
    for row, (key, label) in enumerate((("gds_uS", "gds RMSE (µS)"), ("negative_pct", "gds < −1 µS  (%)"))):
        for ax, w in zip(axes[row], geo.WEIGHTS):
            _title(ax, f"{label}    /    w = {w}")
            values = []
            for method, offset in zip(report.SAMPLERS, (-.19, .19)):
                color, _, name = STYLE[method]
                lookup = {(r["group"], r["split"]): r[key] for r in tables["summary"]
                          if r["sampling"] == method and r["weight"] == w}
                y = [lookup[p] for p in splits]
                bars = ax.bar(x+offset, y, width=.37, label=name, color=color)
                ax.bar_label(bars, fmt="%.2f", fontsize=8.5, padding=2)
                values.extend(y)
            ax.set_xticks(x, labels)
            ax.set_ylim(0, max(values)*1.2 if max(values) else 1.)
    _legend(fig, axes[0, 0])
    return fig


def _loss(tables, seeds):
    fig, axes = _page("訓練與驗證損失",
                      "同一欄使用相同的訓練權重。驗證只用原九組訓練尺寸的新偏壓，固定 w = 1 選模。",
                      6, f"曲線為 {len(seeds)} 個種子的中位數，陰影為種子範圍。兩種取樣均保留 25 倍 Mono Loss。")
    for row, key in enumerate(("train", "val")):
        for ax, w in zip(axes[row], geo.WEIGHTS):
            _title(ax, ("訓練" if not row else "共同驗證")+f"     /     w = {w}")
            for method in report.SAMPLERS:
                runs = [[r for r in tables["history"] if r["sampling"] == method
                         and r["weight"] == w and r["seed"] == seed] for seed in seeds]
                x = [r["step"] for r in runs[0]]
                y = np.array([[r[key] for r in run] for run in runs])
                ax.fill_between(x, y.min(0), y.max(0), color=STYLE[method][0], alpha=.13)
                _line(ax, x, np.median(y, axis=0), method)
            ax.set(yscale="log", xlabel="Update", ylabel="Loss")
    _legend(fig, axes[0, 0])
    return fig


def plot(folder, profile, medians, tables, seeds):
    info = (f"VDS = 1.8 V    VSB = 0 V    T = 300.15 K    •    {len(seeds)} 個種子逐點中位數"
            "    •    w 為歸一化後的輸出電導權重，Mono 均為 25。")
    with plt.rc_context({"font.family": ["DejaVu Sans", "Noto Sans CJK JP"],
                         "axes.labelcolor": GREY, "font.size": 10}), \
            PdfPages(folder/"Mixed28.pdf") as pdf:
        for name, func, args in (("turn", _anchor, (medians, info)),
                                 ("holdout", _transfer_holdout, (medians, info)),
                                 ("changes", _changes, (tables, info)),
                                 ("bias", _coverage, (profile,)),
                                 ("summary", _summary, (tables,)),
                                 ("loss", _loss, (tables, seeds))):
            fig = func(*args)
            pdf.savefig(fig)
            fig.savefig(folder/(name+".png"), dpi=150)
            plt.close(fig)
