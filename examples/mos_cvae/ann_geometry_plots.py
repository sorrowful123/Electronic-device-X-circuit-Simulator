"""Figures for the deterministic two-dimensional NMOS geometry study."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap

from . import ann_geometry as geo

NAVY, TEAL, RUST, GREY = "#132F46", "#007E78", "#C35421", "#48657A"
STYLE = {0: (NAVY, "-", "V1.1"), 1: (TEAL, "-", "ANN   w = 1"), 25: (RUST, "--", "ANN   w = 25")}
X = np.linspace(0., 3.3, 67)


def _page(title, note, n, footer, grid=True):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.subplots_adjust(left=.085, right=.965, top=.767, bottom=.12, wspace=.23, hspace=.53)
    fig.text(.046, .947, "NMOS     /     27      •      W  ×  L      /      PURE ANN",
             fontsize=11, weight="bold", color=TEAL)
    fig.text(.955, .947, f"{n:02d}   /   05", color=GREY, ha="right")
    fig.text(.046, .876, title, size=21, color=NAVY, weight="bold")
    fig.text(.046, .831, note, size=11, color=GREY)
    fig.text(.046, .025, footer, color=GREY, fontsize=10)
    for ax in axes.flat:
        ax.set_axisbelow(True)
        if grid:
            ax.grid(color="#DEE9EE", linewidth=.7)
        ax.tick_params(colors=GREY, labelsize=9)
        for sp in ax.spines.values():
            sp.set_edgecolor("#B7CBD5")
    return fig, axes


def _legend(fig, ax):
    fig.legend(*ax.get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(.976, .91),
               frameon=False, ncol=3, columnspacing=1.2, handlelength=2.6, fontsize=10)


def _line(ax, x, y, weight):
    color, style, label = STYLE[weight]
    ax.plot(x, y, color=color, ls=style, lw=2.3 if weight == 0 else 1.85, label=label)


def _title(ax, label):
    ax.set_title(label, loc="left", fontsize=11, color=NAVY, pad=8)


def _turn(medians, info):
    fig, axes = _page("輸出電導在高閘壓處的轉折",
                      "左圖為完整掃描，右圖放大高閘壓。陰影標出 2.90 至 3.20 V，方便比較電導降幅。",
                      1, info)
    for row, size in enumerate(((10., .55), (12.5, .625))):
        idx = geo.ALL.index(size)
        for col, ax in enumerate(axes[row]):
            name = "訓練尺寸" if row == 0 else "寬與長都未見"
            _title(ax, f"{name}     W = {size[0]:g} µm     L = {size[1]:g} µm")
            ax.axvspan(2.90, 3.20, color="#EDF1F6")
            for w, pred in medians.items():
                y = pred[idx, 67:134, 6]*1e6
                sl = slice(48 if col else 0, None)
                _line(ax, X[sl], y[sl], w)
            ax.set(xlim=(2.4 if col else 0, 3.3), xlabel="VGS  (V)", ylabel="gds  (µS)")
    _legend(fig, axes[0, 0])
    return fig


def _heat(tables, seeds):
    fig, axes = _page("未見尺寸的插值誤差",
                      "每格為測試 RMSE 除以該尺寸的 V1.1 最大絕對值，單位為 %。同一列使用相同色階。",
                      2, f"星號為訓練尺寸，其他 16 格保留給測試。每格取 {len(seeds)} 個種子中位數。"
                      "    •    橫軸為 L，縱軸為 W，單位均為 µm。", False)
    cm = LinearSegmentedColormap.from_list("wl", ["#F2F9F7", "#ACDCD0", TEAL, NAVY])
    for row, key in enumerate(("id_pct", "gds_pct")):
        field = "ID" if row == 0 else "gds"
        lookup = {(r["weight"], r["w_um"], r["l_um"], r["seed"]): r[key] for r in tables["scores"]}
        data = np.array([[np.median([lookup[w, a, b, s] for s in seeds])
                          for a, b in geo.ALL] for w in geo.WEIGHTS]).reshape(2, 5, 5)
        for w, z, ax in zip(geo.WEIGHTS, data, axes[row]):
            _title(ax, f"{field}   (%)      /      w = {w}")
            ax.imshow(z, vmin=0., vmax=data.max(), cmap=cm, aspect="auto")
            ax.set_xticks(range(5), [f"{b:g}" for _, b in geo.ALL[:5]])
            ax.set_yticks(range(5), [f"{a:g}" for a, _ in geo.ALL[::5]])
            ax.set(xlabel="L  (µm)", ylabel="W  (µm)")
            for (i, j), v in np.ndenumerate(z):
                mark = "*" if geo.ALL[5*i+j] in geo.TRAIN else ""
                ax.text(j, i, f"{v:.3f}{mark}", color="white" if v > data.max()*.56 else NAVY,
                        ha="center", va="center", fontsize=10)
    return fig


def _ratio(medians, info):
    fig, axes = _page("相同寬長比能否分辨尺寸？",
                      "兩組元件的 W/L 均為 20，寬與長均未參與訓練。上排比較電流，下排比較閘極電荷。",
                      3, info)
    for row, (k, scale, label) in enumerate(((0, 1e3, "ID  (mA)"), (1, 1e15, "QG  (fC)"))):
        for ax, size in zip(axes[row], ((12.5, .625), (17.5, .875))):
            _title(ax, f"W = {size[0]:g} µm      L = {size[1]:g} µm")
            for w, pred in medians.items():
                _line(ax, X, pred[geo.ALL.index(size), 67:134, k]*scale, w)
            ax.set(xlim=(0, 3.3), xlabel="VGS  (V)", ylabel=label)
        limits = [ax.get_ylim() for ax in axes[row]]
        for ax in axes[row]:
            ax.set_ylim(min(a for a, _ in limits), max(b for _, b in limits))
    _legend(fig, axes[0, 0])
    return fig


def _arrays(rows, weight, seeds, key):
    return np.array([[r[key] for r in rows if r["weight"] == weight and r["seed"] == s]
                     for s in seeds])


def _loss(tables, seeds):
    fig, axes = _page("訓練與驗證的收斂過程",
                      "訓練採各自的電導權重，驗證統一為 w = 1。實線或虛線為中位數，陰影為種子範圍。",
                      4, f"每批 9 個尺寸，各取 16 點。驗證只用訓練尺寸的新偏壓。    •    {len(seeds)} 個種子")
    hist = tables["history"]
    x = _arrays(hist, 1, seeds, "step")[0]
    for row, key in enumerate(("train", "val")):
        for col, ax in enumerate(axes[row]):
            label = "訓練目標" if not row else "共同驗證目標"
            _title(ax, label + ("   /   後半段" if col else "   /   全程"))
            start = len(x)//2 if col and len(x) > 3 else 0
            for w in geo.WEIGHTS:
                y = _arrays(hist, w, seeds, key)[:, start:]
                ax.fill_between(x[start:], y.min(0), y.max(0), color=STYLE[w][0], alpha=.13)
                _line(ax, x[start:], np.median(y, 0), w)
            ax.set(yscale="log", xlabel="Update", ylabel="Loss")
    _legend(fig, axes[0, 0])
    return fig


def _steps(tables, seeds, target):
    fig, axes = _page("訓練過程中有沒有出現轉折？",
                      "上排追蹤電導降幅，下排放大後半段。高於零表示電導下降，橫線為 V1.1 的降幅。",
                      5, "W = 10 µm    L = 0.55 µm    VDS = 1.8 V    VSB = 0 V    •    "
                      "只監測曲線，模型選擇依共同驗證目標。")
    rows = tables["snapshots"]
    ref = (target[0, 125, 6]-target[0, 131, 6])*1.e6
    for col, w in enumerate(geo.WEIGHTS):
        x = _arrays(rows, w, seeds, "step")[0]
        y = _arrays(rows, w, seeds, "gds_2900mV_uS")-_arrays(rows, w, seeds, "gds_3200mV_uS")
        for row, ax in enumerate(axes[:, col]):
            start = len(x)//2 if row and len(x) > 3 else 0
            _title(ax, f"w = {w}     /     gds (2.90 V) − gds (3.20 V)")
            ax.axhline(ref, color=NAVY, lw=1.8, label="V1.1")
            ax.axhline(0, color=GREY, lw=.7)
            for i, seed in enumerate(seeds):
                ax.plot(x[start:], y[i, start:], label=str(seed), lw=1.45,
                        color=(TEAL, RUST, "#8255A2")[i % 3])
            ax.set(xlabel="Update", ylabel="Δgds  (µS)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper right",
               bbox_to_anchor=(.976, .91), frameon=False, ncol=4)
    return fig


def plot(folder, scans, tables, seeds):
    medians = {0: scans[0, 0]}
    for w in geo.WEIGHTS:
        medians[w] = np.median([scans[w, s] for s in seeds], axis=0)
    info = (f"VDS = 1.8 V    VSB = 0 V    T = 300.15 K    •    {len(seeds)} 個種子逐點中位數"
            "    •    w 為歸一化後的輸出電導權重，Mono 均為 25。")
    with plt.rc_context({"font.family": ["DejaVu Sans", "Noto Sans CJK JP"],
                         "axes.labelcolor": GREY, "font.size": 10}), \
            PdfPages(folder/"Geometry27.pdf") as pdf:
        for name, func, args in (("turn", _turn, (medians, info)), ("errors", _heat, (tables, seeds)),
                                 ("ratio", _ratio, (medians, info)), ("loss", _loss, (tables, seeds)),
                                 ("steps", _steps, (tables, seeds, medians[0]))):
            fig = func(*args)
            pdf.savefig(fig)
            fig.savefig(folder/(name+".png"), dpi=150)
            plt.close(fig)
