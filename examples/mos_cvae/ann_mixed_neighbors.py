"""In-sample diagnostic on the two added sweeps bracketing VD=1.8 V."""
import matplotlib.pyplot as plt
import numpy as np

from . import ann_geometry as geo, ann_mixed as mix, ann_mixed_report as report
from . import ann_mixed_plots as plots, single_device as single, single_report, train

DRAINS = (1.75, 1.85)


def indices(profile, drain):
    pts = mix.training_points(profile)
    idx = np.flatnonzero((pts[:, 1] == drain) & (pts[:, 2] == 0.))
    if drain not in DRAINS or len(idx) != len(pts)//64 or idx.min() < 3*len(pts)//4:
        raise ValueError("Expected one of the two VSB=0 training sweeps")
    return idx


def _figure(folder, x, data, count):
    with plt.rc_context({"font.family": ["DejaVu Sans", "Noto Sans CJK JP"],
                         "axes.labelcolor": plots.GREY, "font.size": 10}):
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        fig.subplots_adjust(left=.085, right=.965, top=.775, bottom=.12, wspace=.23, hspace=.53)
        fig.text(.05, .945, "NMOS     /     28      •      TRAINING POINTS",
                 fontsize=11, weight="bold", color=plots.TEAL)
        fig.text(.05, .874, "混合取樣實際學過的兩條線", fontsize=21, color=plots.NAVY, weight="bold")
        fig.text(.05, .829, "圓點為 V1.1 在混合組訓練點的電導，兩組 ANN 均在同一批座標查詢。"
                 "全隨機組未看過這些點。", color=plots.GREY, fontsize=11)
        for col, d in enumerate(DRAINS):
            g = x[col]
            high = g >= 2.4 if len(g) > 1 else np.ones_like(g, dtype=bool)
            for row, w in enumerate(geo.WEIGHTS):
                ax = axes[row, col]
                plots._title(ax, f"VDS = {d:.2f} V     /     w = {w}")
                ax.grid(color="#DEE9EE", linewidth=.7)
                ax.set_axisbelow(True)
                for sp in ax.spines.values():
                    sp.set_edgecolor("#B7CBD5")
                ax.tick_params(colors=plots.GREY, labelsize=9)
                ax.scatter(g[high], data["V1.1", 0][0, col, high], s=25, color=plots.NAVY,
                           label="V1.1", zorder=4)
                for m in report.SAMPLERS:
                    plots._line(ax, g[high], data[m, w][0, col, high], m)
                    ax.lines[-1].set_marker(".")
                ax.set(xlim=(2.4 if len(g) > 1 else 0., 3.3), xlabel="VGS  (V)", ylabel="gds  (µS)")
        plots._legend(fig, axes[0, 0])
        fig.text(.05, .025, f"W = 10 µm    L = 0.55 µm    VSB = 0 V    •    {count} 個種子逐點中位數"
                 "    •    這張圖檢查訓練點的擬合，留測曲線在 1.8 V。", color=plots.GREY)
        fig.savefig(folder/"neighbors.png", dpi=150)
        plt.close(fig)


def evaluate(root, profile, seeds, folder):
    batch = mix.read(root, profile, "train")
    idx = np.stack([indices(profile, d) for d in DRAINS])
    b = {k: v[:, idx.ravel()] for k, v in batch.items() if k != "c"}
    b["c"] = batch["c"]
    shape = len(geo.TRAIN), *idx.shape
    x = b["v"][0, :, 0].numpy().reshape(idx.shape)
    data = {("V1.1", 0, 0): b["j"][..., 1, 1].numpy().reshape(shape)*1.e6}
    med = {("V1.1", 0): data["V1.1", 0, 0]}
    for method, module in report.SAMPLERS.items():
        for w in geo.WEIGHTS:
            for seed in seeds:
                net, sc, _ = single.restore(module.checkpoint(root, profile, w, seed))
                _, j = single_report.predict(net, b, sc)
                data[method, w, seed] = j[..., 1, 1].reshape(shape)*1.e6
            med[method, w] = np.median([data[method, w, s] for s in seeds], axis=0)
    rows = []
    for i, (width, length) in enumerate(geo.TRAIN):
        for j, d in enumerate(DRAINS):
            for k, g in enumerate(x[j]):
                row = dict(w_um=width, l_um=length, vd_V=d, vg_V=g, ref_uS=med["V1.1", 0][i, j, k])
                for (name, w, seed), values in data.items():
                    if w:
                        row[f"{name}_w{w}_s{seed}_uS"] = values[i, j, k]
                rows.append(row)
    train.write_csv(folder/"neighbors.csv", rows)
    _figure(folder, x, med, len(seeds))
