"""Geometry and device generalization for the current-only, two-stage study."""
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np

from . import small_ann as exp

INK, GREY, TEAL = "#132e47", "#496578", "#007a70"
COLORS = dict(zip(exp.ARMS, ("#b85421", TEAL, "#2268be", "#924b99")))
STYLES = {"30x2": "--", "60x2": "-", "30x5": "-.", "60x5": ":"}
X = np.linspace(0., 3.3, 67)


def page(n, title, note, foot, reference=True):
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    fig.subplots_adjust(left=.087, right=.962, bottom=.124, top=.73, wspace=.24, hspace=.53)
    fig.text(.048, .94, "NMOS   /   31      •      CURRENT ANN     /     30 × 2", color=TEAL, weight="bold")
    fig.text(.955, .94, f"{n:02d}", color=GREY, ha="right")
    fig.text(.048, .877, title, size=20, weight="bold", color=INK)
    fig.text(.048, .83, note, size=11, color=GREY)
    fig.text(.048, .029, foot, size=10, color=GREY)
    for a in ax.flat:
        a.grid(color="#dce6ee", lw=.7)
        a.set_axisbelow(True)
        a.tick_params(colors=GREY, labelsize=9)
        for spine in a.spines.values():
            spine.set_color("#b9cad8")
    items = [Line2D([], [], color=INK, lw=2.5, label="V1.1")] if reference else []
    items.extend(Line2D([], [], color=color, ls=STYLES[k], lw=2, label=k.replace("x", " × "))
                 for k, color in COLORS.items())
    fig.legend(handles=items, ncol=5, loc="upper right", bbox_to_anchor=(.968, .814),
               columnspacing=1.3, frameon=False, handlelength=3)
    return fig, ax


def _draw(ax, x, values, title, ylabel, xlabel="VGS  (V)"):
    ax.set_title(title, loc="left", fontsize=11, pad=7)
    for name, y in values.items():
        ax.plot(x, y, color=COLORS.get(name, INK), ls=STYLES.get(name, "-"),
                lw=2.5 if name == "V1.1" else 1.9)
    ax.set(xlabel=xlabel, ylabel=ylabel, xlim=(x[0], x[-1]))


def _curves(task, seeds, signals, index):
    def get(block):
        return block.mean(axis=0) if index is None else block[index]
    values = {"V1.1": get(signals[task+"_ref"])}
    for arm in exp.ARMS:
        values[arm] = np.median([get(signals[f"{task}_{arm}_{s}"]) for s in seeds], axis=0)
    return values


def _transfer(n, task, seeds, signals):
    if task == "device":
        count = len(signals["device_ref"])
        title = "固定 VAE 編碼，改變電流 ANN 的寬度與深度"
        note = "上排先平均元件再取種子中位數，下排只看同一顆。逐點中位數可能掩蓋單次失準，請對照分種子誤差。"
        examples = [(None, f"{count} 顆測試元件平均"), (0, "測試元件 0")]
    else:
        title = "純 ANN    /    加寬、加深能否保留轉折？"
        note = "上排是訓練過的尺寸，下排是全新尺寸。兩個尺寸的 1.8 V 掃描都未用於訓練。曲線取逐點種子中位數。"
        examples = [(0, "W = 10 µm    L = 0.55 µm"), (-4, "W = 11.4 µm    L = 0.58 µm")]
    fig, axes = page(n, title, note, "VDS = 1.8 V      VSB = 0 V      300.15 K     •     右圖放大高閘壓。陰影標示 2.90 至 3.20 V。")
    for row, (i, desc) in enumerate(examples):
        values = _curves(task, seeds, signals, i)
        for col, a in enumerate(axes[row]):
            start = 48 if col else 0
            a.axvspan(2.9, 3.2, color="#eef3f7")
            _draw(a, X[start:], {k: v[67+start:134, 2]*1.e6 for k, v in values.items()},
                  desc, "gds  (µS)")
    return fig


def _electrical(n, seeds, signals):
    fig, axes = page(n, "寬長均未見    /    電流與電導", "W = 11.4 µm，L = 0.58 µm。上排固定汲壓 0.7 V，下排固定閘壓 2.8 V。",
                     "VSB = 0 V      300.15 K     •     電導由同一個電流對電壓微分取得。")
    values = _curves("size", seeds, signals, -4)
    for ax, (i, j, desc) in zip(axes.flat, [(0, 1, "gm  (µS)"), (0, 2, "gds  (µS)"),
                                            (3, 0, "ID  (µA)"), (3, 2, "gds  (µS)")]):
        _draw(ax, X, {k: v[67*i:67*(i+1), j]*1.e6 for k, v in values.items()},
              "VDS = 0.7 V" if not i else "VGS = 2.8 V", desc, "VDS  (V)" if i else "VGS  (V)")
    return fig


def _generalization(n, tasks, out):
    fig, axes = page(n, "未見偏壓測試    /    泛化誤差", "在各組內合併所有點計算 RMSE，再取種子中位數。右欄為電流 RMSE 除以 V1.1 絕對峰值。",
                     "縱軸使用對數尺度。尺寸類別為純 ANN，固定 z 為另一組有觀測資料的測試元件。", False)
    scores = {(r["group"], r["sweep"], r["arm"]): r for r in out["summary"]}
    for row, split in enumerate(("probe", "random")):
        for col, field in enumerate(("gds_uS", "id_pct")):
            a = axes[row, col]
            labels = {}
            if "size" in tasks:
                labels.update(seen="已見", new_w="新 W", new_l="新 L", new_both="新 W,L", fresh="新增 4 組")
            if "device" in tasks:
                labels["device"] = "固定 z"
            x = np.arange(len(labels))
            for j, k in enumerate(exp.ARMS):
                a.scatter(x+(j-1.5)*.18, [scores[g, split, k][field] for g in labels],
                          s=36, marker="os^D"[j], color=COLORS[k])
            a.set_yscale("log")
            a.set_xticks(x, labels.values())
            a.set_title(("四條掃描" if row == 0 else "隨機偏壓")+"    /    "+("gds  (µS)" if col == 0 else "ID  (%)"),
                        fontsize=11, loc="left", pad=8)
    return fig


def _seeds(n, tasks, seeds, out):
    fig, axes = page(n, "同一架構換種子，電導誤差有多大？",
                     "每點是一份模型。左圖為四條掃描，右圖為獨立隨機偏壓。縱軸使用對數尺度。",
                     "種子控制初始化和取樣順序。固定編碼組也會更換配對的 VAE。所有結果均保留。", False)
    scores = {(r["group"], r["sweep"], r["arm"], r["seed"]): r["gds_uS"] for r in out["scores"]}
    for row, task in enumerate(tasks):
        group = "unseen" if task == "size" else "device"
        for col, split in enumerate(("probe", "random")):
            a = axes[row, col]
            x = np.arange(len(seeds))
            for j, (arm, color) in enumerate(COLORS.items()):
                a.scatter(x+(j-1.5)*.10, [scores[group, split, arm, s] for s in seeds],
                          s=40, color=color, marker="os^D"[j])
            a.set_xticks(x, [f"Seed {s}" for s in seeds])
            a.set(yscale="log", ylabel="gds RMSE  (µS)", xlim=(-.4, len(seeds)-.6))
            a.set_title(("純 ANN 未見尺寸" if group == "unseen" else "未見元件")+
                        ("    /    掃描" if not col else "    /    隨機"), fontsize=11, loc="left", pad=8)
    if len(tasks) == 1:
        for a in axes[1]:
            a.axis("off")
    return fig


def _loss(n, tasks, seeds, out):
    fig, axes = page(n, "訓練與驗證損失", "每條線取相同步數的種子中位數。各架構在同一任務內使用相同批次順序。",
                     "左欄為訓練，右欄為驗證。上下兩組的資料與驗證方式不同，請在各組內比較。", False)
    for row, task in enumerate(tasks):
        for col, key in enumerate(("train", "val")):
            values = {}
            for arm in exp.ARMS:
                batch = [r for r in out["history"] if r["task"] == task and r["arm"] == arm]
                steps = [r["step"] for r in batch if r["seed"] == seeds[0]]
                values[arm] = np.median(np.reshape([r[key] for r in batch], (len(seeds), -1)), axis=0)
            a = axes[row, col]
            _draw(a, steps, values, ("純 ANN" if task == "size" else "固定 VAE 編碼")+
                  ("    /    訓練" if col == 0 else "    /    驗證"), "Loss", "Update")
            a.set_yscale("log")
    if len(tasks) == 1:
        for a in axes[1]:
            a.axis("off")
    return fig


def plot(folder, tasks, seeds, out, signals):
    with plt.rc_context({"font.family": ["DejaVu Sans", "Noto Sans CJK JP"], "font.size": 10,
                         "axes.labelcolor": GREY, "text.color": INK}), PdfPages(folder/"Small31.pdf") as pdf:
        def save(name, fn, *args):
            fig = fn(pdf.get_pagecount()+1, *args)
            pdf.savefig(fig)
            fig.savefig(folder/(name+".png"), dpi=150)
            plt.close(fig)
        for task in tasks:
            save(task, _transfer, task, seeds, signals)
        if "size" in tasks:
            save("electric", _electrical, seeds, signals)
        save("errors", _generalization, tasks, out)
        save("seeds", _seeds, tasks, seeds, out)
        save("loss", _loss, tasks, seeds, out)
