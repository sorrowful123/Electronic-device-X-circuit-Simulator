"""Plot the paired electrical comparison from saved, held-out predictions."""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np

from .curve_vae import SEEDS
from .process_dc import GROUPS

INK, OLD, NEW, MUTE = "#162F48", "#BC580F", "#007C83", "#496783"
STYLES = [(INK, "-", "V1.1"), (OLD, "--", "兩階段   VAE + ANN"), (NEW, "-", "聯合訓練   Encoder + ANN")]
LABELS = ["P2    參考電壓殘差、遷移率", "P4    再加入 W、L", "P7    再加入氧化層厚度、摻雜與飽和速度"]


def curves(data, group, seeds=SEEDS):
    def means(method):
        return np.stack([data[f"{group}_{method}_{seed}"].mean(0) for seed in seeds])
    return data[group+"_ref"].mean(0), means("two"), means("joint")


def _frame(n, title, caption, ref=True):
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.8))
    fig.subplots_adjust(left=.07, right=.975, top=.735, bottom=.116, hspace=.48, wspace=.255)
    fig.text(.052, .944, "MOSFET    /    V1.1      •      35       /       P2    P4    P7", color=NEW, weight="bold")
    fig.text(.953, .944, f"{n:02}    /    07", ha="right", color=MUTE)
    fig.text(.052, .88, title, fontsize=21, weight="bold")
    fig.text(.052, .83, caption, fontsize=11.5, color=MUTE)
    handles = [Line2D([], [], color=c, lw=2.4, ls=ls, label=l) for c, ls, l in STYLES[int(not ref):]]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.044, .804),
               frameon=False, ncol=3, fontsize=10.5, handlelength=3.2)
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(color="#E2EBF1", lw=.75)
        ax.tick_params(colors=MUTE, labelsize=9)
        for sp in ax.spines.values():
            sp.set_color("#BCD0DA")
    fig.text(.052, .035, "NMOS    /    W 10 µm    /    L 0.55 µm    /    300.15 K    /    VSB 0 V",
             fontsize=10, color=MUTE)
    fig.text(.953, .035, "測試集每組 64 顆     •     種子 21、22、23", ha="right", fontsize=10, color=MUTE)
    return fig, axes


def _line(ax, x, y, style):
    c, ls, _ = STYLES[style]
    if y.ndim == 2:
        ax.fill_between(x, y.min(0), y.max(0), color=c, alpha=.105, lw=0)
        y = np.median(y, 0)
    ax.plot(x, y, lw=2.1, ls=ls, color=c)


def _sweeps(data, n, title, caption, rows):
    fig, axes = _frame(n, title, caption)
    for col, group in enumerate(GROUPS):
        series = curves(data, group)
        for row, (sweep, field, ylabel, zoom) in enumerate(rows):
            ax = axes[row, col]
            bounds = slice(67*sweep+(50 if zoom else 0), 67*(sweep+1))
            x = data["bias"][bounds, int(sweep >= 2)]
            if zoom:
                ax.axvspan(2.9, 3.2, color="#EFF3F5")
                ax.set_xticks([2.5, 2.7, 2.9, 3.1, 3.2, 3.3])
            for i, y in enumerate(series):
                _line(ax, x, y[..., bounds, field]*(1.e3 if field in (0, 1) else 1.e6), i)
            ax.set_title(f"{group}    /    {ylabel}", loc="left", fontsize=11.5)
            ax.set_xlabel("VGS  (V)" if sweep < 2 else "VDS  (V)", color=MUTE)
            ax.set_xlim(x[0], x[-1])
    # Give the three process groups a common y scale for each sweep.
    for row in axes:
        lo, hi = zip(*(ax.get_ylim() for ax in row))
        for ax in row:
            ax.set_ylim(min(lo), max(hi))
    return fig


def _read(out, name):
    with (out/(name+".csv")).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _loss(out):
    fig, axes = _frame(5, "同一套電性指標下，驗證誤差如何下降？",
        "上排為 ANN 訓練目標，聯合訓練另含 KL。下排均用固定 μ 評估電性，排除 KL。陰影為三個種子的範圍。", False)
    rows = _read(out, "history")
    for col, group in enumerate(GROUPS):
        for row, field in enumerate(("train", "val")):
            ax = axes[row, col]
            for i, method in enumerate(("two", "joint"), 1):
                runs = [[r for r in rows if r["group"] == group and r["method"] == method
                         and int(r["seed"]) == s] for s in SEEDS]
                x = np.array([int(r["step"]) for r in runs[0]])/1000.
                _line(ax, x, np.array([[float(r[field]) for r in run] for run in runs]), i)
            ax.set_title(group+"    /    "+("訓練" if row == 0 else "驗證"), loc="left", fontsize=12)
            ax.set_yscale("log")
            ax.set_xlim(0, 20)
            ax.set_xlabel("更新次數  (千次)", color=MUTE)
    return fig


def _latent(out):
    fig, axes = _frame(6, "最接近先驗的那一維，對電性有多少影響？",
        "每次訓練依訓練集 KL 由小到大排序。上排為測試集 KL，下排逐維固定為訓練均值後，量測預測值的改變。每點是一個種子。", False)
    rows = _read(out, "posterior")
    for i, (field, label) in enumerate((("kl_nats", "KL  (nat)"), ("delta_gds_uS", "gds 改變量 RMS  (µS)"))):
        for col, group in enumerate(GROUPS):
            ax = axes[i, col]
            for j, method in enumerate(("two", "joint")):
                c = (OLD, NEW)[j]
                for rank in range(1, 4):
                    y = [float(r[field]) for r in rows if r["group"] == group
                         and r["method"] == method and int(r["rank"]) == rank]
                    x = rank+(j-.5)*.32
                    ax.scatter(x+np.arange(-1, 2)*.065, y, color=c, s=26)
                    ax.plot([x-.1, x+.1], [np.median(y)]*2, color=c, lw=1.3)
            ax.set_title(group+"    /    "+label, loc="left", fontsize=11.5)
            ax.set_yscale("log")
            ax.set_xticks([1, 2, 3], ["最低 KL", "中間", "最高 KL"])
            ax.set_xlim(.55, 3.45)
    return fig


def _errors(data):
    fig, axes = _frame(7, "轉折區的誤差來自平均曲線，還是元件之間的差異？",
        "固定 VDS = 1.8 V。上排為 64 顆的平均預測減平均參考。下排扣除各自的平均曲線，再計算元件間的偏差 RMSE。", False)
    x = data["bias"][117:134, 0]
    for col, group in enumerate(GROUPS):
        ref = data[group+"_ref"][:, 117:134, 2]
        for idx, method in enumerate(("two", "joint"), 1):
            pred = np.stack([data[f"{group}_{method}_{seed}"][:, 117:134, 2] for seed in SEEDS])
            err = (pred-ref)*1.e6
            bias = err.mean(1)
            rms = np.sqrt(((err-bias[:, None])**2).mean(1))
            _line(axes[0, col], x, bias, idx)
            _line(axes[1, col], x, rms, idx)
        axes[0, col].axhline(0, color=MUTE, lw=.9)
        for ax, lab in zip(axes[:, col], ("平均誤差", "元件差異 RMSE")):
            ax.set_title(f"{group}    /    {lab}  (µS)", loc="left", fontsize=11.5)
            ax.set_xlabel("VGS  (V)", color=MUTE)
            ax.set_xlim(x[0], x[-1])
    for i, row in enumerate(axes):
        lo, hi = zip(*(ax.get_ylim() for ax in row))
        for ax in row:
            ax.set_ylim(0 if i else min(lo), max(hi))
    return fig


def _overview(out):
    fig, axes = _frame(1, "省去曲線重建 Decoder，直接用電流與輸出電導訓練",
        "兩條 81 點轉移曲線   →   Encoder   →   三維 z  +  查詢電壓   →   30 × 5 ANN   →   ID      /      測試時以 μ 固定元件", False)
    for ax in axes.flat:
        ax.remove()
    summary = {(r["arm"], r["sweep"]): r for r in _read(out, "summary")}
    spread = _read(out, "spread")
    cols = [.055, .14, .278, .385, .51, .649, .788, .924]
    headers = ["製程", "方法", "ID  (%)", "gm  (%)", "gds  (µS)", "隨機  (µS)", "轉折區  (µS)", "變異 R²"]
    for i, (x, label) in enumerate(zip(cols, headers)):
        fig.text(x, .691, label, ha="left" if i < 2 else "right", fontsize=11.5, color=MUTE)
    for k, group in enumerate(GROUPS):
        for m, method in enumerate(("two", "joint")):
            y = .629-.128*k-.051*m
            color = STYLES[m+1][0]
            a = group+"_"+method
            p = summary[a, "probe"]
            r2 = np.median([float(r["gds_r2"]) for r in spread
                            if r["group"] == group and r["method"] == method])
            vals = [float(p["id_pct"]), float(p["gm_pct"]), float(p["gds_uS"]),
                    float(summary[a, "random"]["gds_uS"]), float(summary[a, "high"]["gds_uS"]), r2]
            fig.text(cols[0], y, group if m == 0 else "", fontsize=13, weight="bold")
            fig.text(cols[1], y, ("兩階段", "聯合")[m], fontsize=12, color=color)
            for i, v in enumerate(vals):
                fig.text(cols[2+i], y, f"{v:.3f}" if i in (0, 1, 5) else f"{v:.2f}",
                         fontsize=13, color=color, ha="right")
        fig.add_artist(Line2D([.055, .945], [y-.025]*2, color="#DCE7EE", lw=1))
    for k, label in enumerate(LABELS):
        fig.text((.055, .36, .62)[k], .227, label, fontsize=11.5, color=INK)
    notes = [
        "數值為三個種子的中位數。前三項使用四條固定掃描的 268 點。ID、gm 為 RMSE 除以參考峰值，gds 為絕對 RMSE。",
        "隨機欄為每顆另抽 512 點的 gds 誤差。轉折區取 VDS = 1.8 V、VGS = 2.5 至 3.3 V。以上五欄越低越好。",
        "變異 R² 越接近 1 越好。每個偏壓分別扣除預測與參考的元件平均值，再評估 gds 能否重現個別元件的差異。"]
    for i, line in enumerate(notes):
        fig.text(.055, .165-.04*i, line, color=MUTE, fontsize=11)
    return fig


def render(out):
    specs = [
        ("turn", "輸出電導在高閘壓下的轉折",
         "固定 VDS = 1.8 V。下排放大 2.5 至 3.3 V，灰底為 2.9 至 3.2 V。曲線先平均元件再取種子中位數，陰影為種子範圍。",
         [(1, 2, "gds  (µS)", False), (1, 2, "gds  (µS)     放大", True)]),
        ("transfer", "相同汲壓下的電流與跨導",
         "固定 VDS = 1.8 V。每顆元件以固定 μ 掃描 VGS，對同一個預測電流做自動微分。陰影為三個種子各自平均曲線的範圍。",
         [(1, 0, "ID  (mA)", False), (1, 1, "gm  (mS)", False)]),
        ("low", "低汲壓與高閘壓的輸出電導",
         "上排固定 VDS = 0.7 V，下排固定 VGS = 2.8 V。陰影為三個種子的範圍。橫軸分別為閘極與汲極電壓。",
         [(0, 2, "gds  (µS)     VDS = 0.7 V", False), (3, 2, "gds  (µS)     VGS = 2.8 V", False)])]
    with plt.rc_context({"font.family": ["DejaVu Sans", "Noto Sans CJK JP"],
                         "text.color": INK, "axes.titlecolor": INK, "pdf.fonttype": 3}), \
            PdfPages(out/"Direct35.pdf") as pdf, np.load(out/"signals.npz") as data:
        def save(fig, name):
            fig.savefig(out/(name+".png"), dpi=145)
            pdf.savefig(fig)
            plt.close(fig)
        save(_overview(out), "overview")
        for n, (name, title, caption, rows) in enumerate(specs, 2):
            save(_sweeps(data, n, title, caption, rows), name)
        save(_loss(out), "loss")
        save(_latent(out), "latent")
        save(_errors(data), "errors")
    viewer(out)


def viewer(out):
    template = Path(__file__).with_name("process_joint.html").read_text(encoding="utf-8")
    with np.load(out/"signals.npz") as data:
        compact = {k: np.char.mod("%.7g", data[k]).astype(float).tolist() for k in data.files}
    # Keep seven significant digits for display. The archive retains float64.
    payload = json.dumps(compact, allow_nan=False, separators=(",", ":"))
    (out/"Direct35.html").write_text(template.replace("__SIGNALS__", payload), encoding="utf-8")
