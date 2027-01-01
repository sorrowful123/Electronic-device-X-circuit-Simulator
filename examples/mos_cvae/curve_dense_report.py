"""Test fixed device codes on the original four sweeps and independent random biases."""
from pathlib import Path

import numpy as np
import torch

from . import curve_dense as exp, curve_vae as cv, curve_results as cr
from .train import write_csv


def negative_rms(g):
    """Root of the unscaled Mono term in µS. The denominator counts all samples."""
    return 1.e6*np.sqrt(np.mean(np.minimum(g, 0.)**2))


def training_signs(ann, codes):
    grid = torch.from_numpy(np.vstack((cv.grid("obs"), cv.grid("extra"))))
    v = grid.expand(len(codes), -1, -1)
    z = codes[:, None].expand(-1, len(grid), -1)
    g = cv.response(ann, v, z)[..., 2].numpy()
    return dict(train8_count=g.size, train8_negative=int((g < -1.e-11).sum()),
                train8_negative_rms_uS=negative_rms(g))


def metrics(pred, ref):
    if not np.isfinite(pred).all() or not np.isfinite(ref).all():
        raise ArithmeticError("Nonfinite test data")
    err = (pred-ref).reshape(-1, 3)
    rms = np.sqrt(np.mean(err**2, axis=0))
    peak = abs(ref.reshape(-1, 3)).max(axis=0)
    g = pred[..., 2]
    return dict(id_pct=100*rms[0]/peak[0], gm_pct=100*rms[1]/peak[1], gds_uS=1.e6*rms[2],
                negative=int((g < -1.e-11).sum()), below_minus_1uS=int((g < -1.e-6).sum()),
                negative_rms_uS=negative_rms(g), min_uS=1.e6*g.min(), count=g.size)


def aggregate(rows):
    out = []
    for arm, sweep in dict.fromkeys((r["arm"], r["sweep"]) for r in rows):
        group = [r for r in rows if r["arm"] == arm and r["sweep"] == sweep]
        row = dict(arm=arm, sweep=sweep)
        for key in ("id_pct", "gm_pct", "gds_uS", "negative_rms_uS"):
            row[key] = np.median([r[key] for r in group])
        for key in ("negative", "below_minus_1uS", "count"):
            row[key] = sum(r[key] for r in group)
        row["min_uS"] = min(r["min_uS"] for r in group)
        row["negative_pct"] = 100*row["negative"]/row["count"]
        out.append(row)
    return out


def evaluate(root, profile, seeds, raw, test):
    dest = Path(root)/exp.RUN/profile/"report"
    dest.mkdir(parents=True, exist_ok=True)
    rows, checks, history, curves = [], [], [], []
    grid = cv.grid("probe")
    sweeps = np.split(grid, len(cv.SWEEPS))
    ref = raw["test_probe"]
    small = (test[..., 4] >= 1.e-6) & (test[..., 4] <= 50.e-6)
    signals = {}
    for seed in seeds:
        ck, (train_codes, _) = exp.gd.frozen_codes(root, profile, seed, raw, "cpu")
        code = cr.identify(ck, raw)[0]
        for arm in exp.ARMS:
            meta = dict(seed=seed, arm=arm)
            state = exp.load(root, profile, seed, arm)
            ann = cv.Current().double()
            ann.load_state_dict(state["state"])
            history.extend(dict(**meta, **h) for h in state["history"])
            best = min(state["history"], key=lambda h: h["val"])
            for name, pts, truth in (("probe", np.broadcast_to(grid, ref.shape[:2]+(2,)), ref),
                                     ("random", test[..., :2], test[..., 2:])):
                v = torch.from_numpy(pts.copy())
                z = code[:, None].expand(-1, v.shape[1], -1)
                pred = cv.response(ann, v, z).numpy()
                if (pred[..., 0][pts[..., 1] == 0] != 0).any():
                    raise ArithmeticError("Nonzero ID at zero VDS")
                rows.append(dict(**meta, sweep=name, **metrics(pred, truth)))
                if name == "random":
                    if small.any():
                        rows.append(dict(**meta, sweep="small", **metrics(pred[small], truth[small])))
                    continue
                checks.append(dict(**meta, **cr.audit(ann, code), **training_signs(ann, train_codes),
                                   scale_S=state["scale_S"],
                                   selected_step=best["step"], variation_r2=cr.scores(pred, ref)["variation_r2"]))
                signals[seed, arm] = pred
                for k, points, a, b in zip(cv.SWEEPS, sweeps, np.split(pred, 4, axis=1),
                                           np.split(ref, 4, axis=1)):
                    rows.append(dict(**meta, sweep=k, **metrics(a, b)))
                    for j, (vg, vd) in enumerate(points):
                        g = a[:, j, 2]
                        curves.append(dict(**meta, sweep=k, vg_V=vg, vd_V=vd,
                                           ref_uS=1.e6*b[:, j, 2].mean(), mean_uS=1.e6*g.mean(),
                                           device0_ref_uS=1.e6*b[0, j, 2], device0_uS=1.e6*g[0],
                                           negative_pct=100*(g < -1.e-11).mean()))
    tables = dict(scores=rows, checks=checks, summary=aggregate(rows), curves=curves, history=history)
    for name, records in tables.items():
        write_csv(dest/(name+".csv"), records)
    return dest, tables, signals


def plot(dest, tables, signals, ref, seeds):
    from matplotlib import font_manager
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.lines import Line2D
    import matplotlib.pyplot as plt

    ink, sub = "#142e42", "#49687d"
    colors = dict(ref=ink, base="#c0521e", mono="#8053b8", dense="#2476b8", both="#008373")
    styles = dict(ref="-", base="--", mono=":", dense="-.", both="-")
    labels = dict(ref="V1.1", base="原八條", mono="只加 Mono",
                  dense="只加隨機點", both="隨機點 + Mono")
    installed = set(font_manager.get_font_names())
    font = next((f"Noto Sans CJK {s}" for s in ("TC", "JP", "SC")
                 if f"Noto Sans CJK {s}" in installed), None)
    if not font:
        raise RuntimeError("Install fonts-noto-cjk to render the report")
    all_curves = ("ref", *exp.ARMS)
    pair = ("ref", "base", "both")
    grid = cv.grid("probe")
    sweeps = np.split(grid, len(cv.SWEEPS))
    n = len(sweeps[0])
    g = {a: np.stack([signals[s, a][..., 2] for s in seeds])*1.e6 for a in exp.ARMS}
    g["ref"] = ref[None, :, :, 2]*1.e6
    scale = f"{len(ref)} 顆測試元件   /   {len(seeds)} 次訓練"
    avg = "每次訓練先取元件平均，再畫各點的種子中位數。"

    def page(title, note, arms, rows=2):
        fig, axes = plt.subplots(rows, 2, squeeze=False, figsize=(12.6, 8.2+2.5*(rows-2)))
        fig.subplots_adjust(left=.09, bottom=.15 if rows == 1 else .115,
                            top=.64 if rows == 1 else .707,
                            right=.96, hspace=.65, wspace=.25)
        fig.text(.052, .942, "MOSFET    /    VAE  +  ANN      25", color=colors["both"],
                 weight="bold", size=11)
        fig.text(.95, .942, scale+"／組", ha="right", color=sub, size=10.5)
        fig.text(.05, .865, title, weight="bold", color=ink, size=21)
        fig.text(.052, .81, note, color=sub, size=11.5)
        handles = [Line2D([], [], label=labels[k], color=colors[k], lw=2.5, ls=styles[k])
                   for k in arms]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .798),
                   frameon=False, ncol=len(arms), handlelength=3.2, columnspacing=2., fontsize=11)
        fig.text(.052, .025, "NMOS    /    W 10 µm     L 0.55 µm     VSB = 0 V     300.15 K",
                 color=sub, size=10)
        fig.text(.95, .025, "Tanh   30 × 2     /     mS 初始化     /     gds Loss  × 25",
                 ha="right", color=sub, size=10)
        for ax in axes.flat:
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color("#9fb3be")
            ax.tick_params(labelsize=10, colors=sub)
            ax.grid(color="#e3ebf0", lw=.8)
            ax.set_axisbelow(True)
        return fig, axes

    def draw(ax, k, arms, title, interval=None, idx=None, sign=False):
        x = sweeps[k][:, int(k >= 2)]
        keep = np.ones(n, dtype=bool) if interval is None else (x >= interval[0]) & (x <= interval[1])
        for a in arms:
            y = g[a][:, :, n*k:n*(k+1)]  # µS
            if sign:
                values = 100*(y < -1.e-5).mean((0, 1))
            elif idx is None:
                values = np.median(y.mean(1), axis=0)
            else:
                values = y[0 if a == "ref" else idx, 0]
            ax.plot(x[keep], values[keep], lw=2.6 if a == "ref" else 2.1,
                    color=colors[a], ls=styles[a], alpha=.96)
        ax.margins(x=0, y=.12)
        ax.set_title(title, loc="left", weight="bold", color=ink, size=12, pad=8)
        ax.set_xlabel(r"$V_{GS}$  (V)" if k < 2 else r"$V_{DS}$  (V)", color=sub)
        ax.set_ylabel("負電導比例  (%)" if sign else r"$g_{ds}$  (µS)", color=sub)
        if sign:
            ax.set_ylim(-3, 103)
        elif ax.get_ylim()[0] < 0:
            ax.axhline(0, color="#7895a6", lw=1., zorder=1)

    with plt.rc_context({"font.family": ["DejaVu Sans", font], "pdf.fonttype": 3}), \
            PdfPages(dest/"Curve25.pdf") as pdf:
        def save(fig, name):
            fig.savefig(dest/(name+".png"), dpi=150)
            pdf.savefig(fig)
            plt.close(fig)

        focus = ((0, "固定 VDS = 0.7 V", (.65, 1.55)), (2, "固定 VGS = 1.5 V", (.8, 3.3)))
        fig, axes = page("原八條曲線與兩項改動合用的輸出電導", avg+"右圖放大小電導區。", pair)
        for row, (k, title, region) in zip(axes, focus):
            draw(row[0], k, pair, title+"   /   全範圍")
            draw(row[1], k, pair, title+"   /   局部", region)
        save(fig, "fit")

        fig, axes = page("分開看密集取樣和單調性懲罰", avg+"左欄掃閘壓，右欄掃汲壓。", all_curves)
        for row, (k, title, region) in zip(axes.T, focus):
            draw(row[0], k, all_curves, title+"   /   全範圍")
            draw(row[1], k, all_curves, title+"   /   局部", region)
        save(fig, "controls")

        fig, axes = page("同一顆元件在不同訓練下的局部斜率",
                         "取測試集編號 0。每列是一個種子的模型，固定該顆元件的潛在向量。", pair,
                         rows=len(seeds))
        for i, row in enumerate(axes):
            for ax, (k, title, region) in zip(row, focus):
                draw(ax, k, pair, f"種子 {seeds[i]}   /   {title}", region, idx=i)
        save(fig, "seeds")

        fig, axes = page("負輸出電導出現在哪裡", "逐點合計所有測試元件和種子。門檻為 −10 pS。",
                         exp.ARMS)
        for k, ax in enumerate(axes.flat):
            draw(ax, k, exp.ARMS, "固定 "+("VDS" if k < 2 else "VGS")+" = "+
                 cv.SWEEPS[k][2:]+" V", sign=True)
        save(fig, "sign")

        fig, axes = page("訓練與驗證過程", "各線為種子中位數。四組共用八條驗證曲線和相同選模準則。",
                         exp.ARMS)
        for j, key in enumerate(("train", "val")):
            for a in exp.ARMS:
                series = [[r for r in tables["history"] if r["seed"] == s and r["arm"] == a]
                          for s in seeds]
                x = np.array([r["step"] for r in series[0]])
                y = np.median([[r[key] for r in rs] for rs in series], axis=0)
                for k, ax in enumerate(axes[:, j]):
                    start = 0 if k == 0 else len(x)//2
                    ax.semilogy(x[start:], y[start:], ls=styles[a], color=colors[a], lw=1.9)
                    ax.set_xlabel("更新步數", color=sub)
                    ax.set_ylabel("Loss", color=sub)
                    title = "訓練目標含各自懲罰項" if j == 0 else "共同驗證目標"
                    ax.set_title(title+("   /   後半段" if k else ""), loc="left",
                                 weight="bold", size=12, color=ink)
        save(fig, "loss")


def report(root, profile, seeds, raw, test):
    dest, tables, signals = evaluate(root, profile, seeds, raw, test)
    plot(dest, tables, signals, raw["test_probe"], seeds)
    return dest
