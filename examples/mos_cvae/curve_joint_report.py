"""Paired, fixed-code comparison, including the 1.8 V output conductance turnover."""
from pathlib import Path

import numpy as np
import torch

from . import curve_dense as dense, curve_gds as gd, curve_joint as joint
from . import curve_results as cr, curve_vae as cv
from .curve_dense_report import aggregate, metrics
from .train import write_csv

ARMS = dense.ARMS+joint.ARMS
FOCUS = ARMS[2:]


def turning(x, g):
    """Values on the actual gate grid. Positive fall means declining conductance."""
    if (x.shape != (67,) or g.shape != x.shape or not np.isfinite(g).all()
            or not np.allclose(x, np.linspace(0., 3.3, 67))):
        raise ValueError("Expected the 67 point transfer sweep")
    k = np.argmax(g)
    return dict(peak_V=x[k], peak_uS=g[k], at290_uS=g[58], at320_uS=g[64], at330_uS=g[66],
                fall_uS=g[58]-g[64], rise_uS=g[66]-g[64])


def models(root, profile, seed, raw):
    ck, (train_z, _) = gd.frozen_codes(root, profile, seed, raw, "cpu")
    code = cr.identify(ck, raw)[0]
    for arm in dense.ARMS:
        state = dense.load(root, profile, seed, arm)
        ann = cv.Current().double()
        ann.load_state_dict(state["state"])
        yield arm, ann, train_z, code, state
    for arm in joint.ARMS:
        state = joint.load(root, profile, seed, arm)
        net = joint.Joint(seed, "cpu")
        net.load_state_dict(state["state"])
        for key, prev in (("center", "center"), ("std", "scale")):
            torch.testing.assert_close(state[key], ck[prev], rtol=1.e-10, atol=1.e-12)

        def codes(x):
            return net.codes((torch.from_numpy(x).log10()-state["center"])/state["std"])

        with torch.no_grad():
            train_z, code = codes(raw["train_obs"]), codes(raw["test_obs"][..., 0])
        yield arm, net.decoder, train_z, code, state


def readout(train, test, raw):
    # Held-out device labels are only used to score the linear diagnostic.
    def phi(z):
        return np.column_stack((np.ones(len(z)), z.numpy()))

    coeff = np.linalg.lstsq(phi(train), raw["train_card"], rcond=None)[0]
    actual = raw["test_card"]
    r = 1.-np.mean((phi(test)@coeff-actual)**2, axis=0)/actual.var(0)
    return dict(ref_r2=r[0], mobility_r2=r[1])


def predict(ann, code, v):
    inputs = torch.from_numpy(v.copy())
    if inputs.ndim == 2:
        inputs = inputs.expand(len(code), -1, -1)
    z = code[:, None].expand(-1, inputs.shape[1], -1)
    return cv.response(ann, inputs, z).numpy()


def evaluate(root, profile, seeds, raw, test):
    dest = Path(root)/joint.RUN/profile/"report"
    dest.mkdir(parents=True, exist_ok=True)
    grid = cv.grid("probe")
    ref = raw["test_probe"]
    split = dict(zip(cv.SWEEPS, np.split(np.arange(len(grid)), len(cv.SWEEPS))))
    vd = split["VD1.8"]
    x = grid[vd, 0]
    split["tail"] = vd[x >= 2.5]
    ref_mean = ref.mean(0)*1.e6
    rows, checks, histories, curves, turns = [], [], [], [], []
    turns.append(dict(arm="V1.1", seed="ref", **turning(x, ref_mean[vd, 2])))
    means = {k: [] for k in ARMS}
    small = (test[..., 4] >= 1.e-6) & (test[..., 4] <= 50.e-6)
    for seed in seeds:
        for arm, ann, train_z, code, state in models(root, profile, seed, raw):
            meta = dict(arm=arm, seed=seed)
            histories.extend(dict(**meta, **h) for h in state["history"])
            pred = predict(ann, code, grid)
            rnd = predict(ann, code, test[..., :2])
            obs = predict(ann, code, cv.grid("obs"))
            if np.any(pred[:, grid[:, 1] == 0., 0] != 0.):
                raise ArithmeticError("ID at VDS = 0 must be zero")
            rows.append(dict(**meta, sweep="probe", **metrics(pred, ref)))
            rows.append(dict(**meta, sweep="random", **metrics(rnd, test[..., 2:])))
            if small.any():
                rows.append(dict(**meta, sweep="small", **metrics(rnd[small], test[..., 2:][small])))
            for name, ix in split.items():
                rows.append(dict(**meta, sweep=name, **metrics(pred[:, ix], ref[:, ix])))
            best = min(state["history"], key=lambda h: h["val"])
            obs_err = 100.*np.abs(obs[..., 0]/raw["test_obs"][..., 0]-1.)
            checks.append(dict(**meta, **cr.audit(ann, code), **readout(train_z, code, raw),
                               selected_step=best["step"], scale_S=state["scale_S"],
                               obs_median_pct=np.median(obs_err), obs_p95_pct=np.percentile(obs_err, 95),
                               variation_r2=cr.scores(pred, ref)["variation_r2"]))
            mean = pred.mean(0)*1.e6
            means[arm].append(mean)
            turns.append(dict(**meta, **turning(x, mean[vd, 2])))
            for i, (vg, vd_v) in enumerate(grid):
                curves.append(dict(**meta, sweep=cv.SWEEPS[i//67], vg_V=vg, vd_V=vd_v,
                                   ref_gds_uS=ref_mean[i, 2], gds_uS=mean[i, 2],
                                   ref_gm_uS=ref_mean[i, 1], gm_uS=mean[i, 1],
                                   negative_pct=100*(pred[:, i, 2] < -1.e-11).mean()))
    for arm, series in means.items():
        turns.append(dict(arm=arm, seed="curve_median",
                          **turning(x, np.median(series, axis=0)[vd, 2])))
    tables = dict(scores=rows, summary=aggregate(rows), checks=checks, turns=turns,
                  history=histories, curves=curves)
    for name, table in tables.items():
        write_csv(dest/(name+".csv"), table)
    return dest, means, ref_mean, histories


def plot(dest, means, ref, histories, seeds):
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.lines import Line2D
    from matplotlib.backends.backend_pdf import PdfPages

    ink, sub = "#142f47", "#4c657c"
    colors = dict(zip(("ref", *ARMS), (ink, "#73889c", "#b890aa", "#2c73bc", "#9262ad",
                                      "#cd5818", "#008273")))
    styles = dict(zip(("ref", *ARMS), ("-", "--", ":", "--", "-.", "-", "-")))
    labels = dict(zip(("ref", *ARMS), ("V1.1", "A   八條", "B   八條 + Mono",
                                      "C   兩階段", "D   兩階段 + Mono",
                                      "E   聯合", "F   聯合 + Mono")))
    grid = cv.grid("probe")
    panels = np.split(np.arange(len(grid)), 4)
    curves = {arm: np.median(series, 0) for arm, series in means.items()}
    installed = font_manager.get_font_names()
    font = next((f"Noto Sans CJK {s}" for s in ("TC", "JP", "SC")
                 if f"Noto Sans CJK {s}" in installed), None)
    if not font:
        raise RuntimeError("Install fonts-noto-cjk to render the report")

    def page(title, note, groups, rows=2, cols=2):
        fig, axes = plt.subplots(rows, cols, squeeze=False, figsize=(13.4, 6.25+2.3*(rows-1)))
        fig.subplots_adjust(left=.075, bottom=.15 if rows == 1 else .11,
                            right=.96, top=.64 if rows == 1 else .71, wspace=.22, hspace=.62)
        fig.text(.05, .935, "MOSFET     /     CVAE      26", color=colors["joint_mono"],
                 weight="bold", size=11)
        fig.text(.957, .935, "NMOS     /     V1.1     •     " + str(len(seeds))+" 個種子",
                 ha="right", color=sub, size=10.5)
        fig.text(.049, .855, title, color=ink, size=21, weight="bold")
        fig.text(.05, .798, note, color=sub, size=11.5)
        handles = [Line2D([], [], color=colors[k], lw=2.5, ls=styles[k], label=labels[k])
                   for k in groups]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .783),
                   ncol=len(handles), frameon=False, fontsize=10.8,
                   handlelength=2.8, columnspacing=1.65)
        fig.text(.05, .024, "W = 10 µm      L = 0.55 µm     /     300.15 K     /     VSB = 0 V",
                 color=sub, size=10)
        fig.text(.954, .024, "30 × 2   Tanh     /     mS 初始化     /     gds Loss × 25",
                 color=sub, size=10, ha="right")
        for ax in axes.flat:
            for spine in ax.spines.values():
                spine.set_color("#b3c6d0")
            ax.tick_params(colors=sub, labelsize=10)
            ax.grid(color="#dce8ef", lw=.8)
            ax.set_axisbelow(True)
        return fig, axes

    def draw(ax, k, armset=FOCUS, *, channel=2, zoom=False, seed_idx=None):
        ix = panels[k]
        x = grid[ix, 0 if k < 2 else 1]
        if zoom:
            keep = x >= 2.45 if k == 1 else (x >= .65) & (x <= 1.55)
            x, ix = x[keep], ix[keep]
        if k == 1 and channel == 2:
            ax.axvspan(2.9, 3.2, color="#f6eee3", zorder=0)
        for arm in ("ref", *armset):
            y = ref if arm == "ref" else curves[arm] if seed_idx is None else means[arm][seed_idx]
            ax.plot(x, y[ix, channel], color=colors[arm], ls=styles[arm],
                    lw=2.8 if arm == "ref" else 2.05, alpha=.96)
        name = (r"$g_m$" if channel == 1 else r"$g_{ds}$")+"  (µS)"
        bias = (r"$V_{DS}$" if k < 2 else r"$V_{GS}$")+" = "+cv.SWEEPS[k][2:]+" V"
        prefix = "" if seed_idx is None else f"Seed {seeds[seed_idx]}    /    "
        ax.set_title(prefix+name+"     /     "+bias, loc="left", color=ink, size=12, pad=8)
        ax.set_xlabel(r"$V_{GS}$  (V)" if k < 2 else r"$V_{DS}$  (V)", color=sub)
        ax.set_xlim(x[0], x[-1])
        ax.margins(y=.1)
        if ax.get_ylim()[0] < 0.:
            ax.axhline(0, color="#718b9e", lw=.95, zorder=1)

    with plt.rc_context({"font.family": ["DejaVu Sans", font], "pdf.fonttype": 3}), \
            PdfPages(dest/"Joint26.pdf") as pdf:
        def save(fig, name):
            fig.savefig(dest/(name+".png"), dpi=155)
            pdf.savefig(fig)
            plt.close(fig)

        groups = ("ref", *FOCUS)
        fig, axes = page("固定汲壓 1.8 V，掃描閘壓",
                         "左圖為完整範圍，右圖放大轉折。淺色區標示 2.90 至 3.20 V。先取測試元件平均，再取種子中位數。",
                         groups, 1)
        draw(axes[0, 0], 1)
        draw(axes[0, 1], 1, zoom=True)
        save(fig, "turn")

        fig, axes = page("同一個種子能否學到峰值後的下降？",
                         "每列對應同一訓練種子。左側只比較無 Mono 組，右側只比較有 Mono 組。曲線為測試元件平均。",
                         groups, len(seeds))
        for i, row in enumerate(axes):
            draw(row[0], 1, FOCUS[::2], zoom=True, seed_idx=i)
            draw(row[1], 1, FOCUS[1::2], zoom=True, seed_idx=i)
        save(fig, "seeds")

        fig, axes = page("轉移特性     /     固定汲壓，掃描閘壓",
                         "上排為跨導，下排為輸出電導。兩個偏導都由同一電流函數取得，計算時固定每顆元件的編碼。", groups)
        for col in (0, 1):
            draw(axes[0, col], col, channel=1)
            draw(axes[1, col], col)
        save(fig, "transfer")

        fig, axes = page("與第 25 輪的四條曲線對照",
                         "A、B 使用原八條曲線。C 到 F 每顆另加 4,096 個隨機偏壓。左側放大小電導區，右側為完整閘壓掃描。",
                         ("ref", *ARMS), 1)
        draw(axes[0, 0], 0, ARMS, zoom=True)
        draw(axes[0, 1], 1, ARMS)
        save(fig, "all")

        fig, axes = page("訓練過程與共同驗證目標",
                         "曲線為種子中位數。只對右側的共同驗證目標選模，左側各組的訓練損失含不同的懲罰項。", FOCUS)
        for col, key in enumerate(("train", "val")):
            for arm in FOCUS:
                series = [[r for r in histories if r["arm"] == arm and r["seed"] == s] for s in seeds]
                x = [r["step"] for r in series[0]]
                y = np.median([[r[key] for r in h] for h in series], 0)
                for k, ax in enumerate(axes[:, col]):
                    start = len(x)//2 if k else 0
                    ax.semilogy(x[start:], y[start:], lw=2., ls=styles[arm], color=colors[arm])
                    ax.set_title(("訓練損失" if col == 0 else "共同驗證損失")+("   /   後半段" if k else ""),
                                 loc="left", color=ink, size=12)
                    ax.set_xlabel("更新步數", color=sub)
                    ax.set_ylabel("Loss", color=sub)
        save(fig, "loss")


def report(root, profile, seeds, raw, test):
    dest, means, ref, histories = evaluate(root, profile, seeds, raw, test)
    plot(dest, means, ref, histories, seeds)
    return dest
