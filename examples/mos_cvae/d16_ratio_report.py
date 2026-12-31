"""Fixed-latent sweeps, held-out diagnostics and plots for the paired D16 comparison."""
import csv
from dataclasses import asdict

import numpy as np
import torch

from . import d16_epochs as epochs, d16_ratio as exp, data, evaluate, train


def metrics(sign, ref, pred):
    """Pool all four sweeps. Each point has equal weight, in physical units."""
    if ref.shape != pred.shape or not np.isfinite(pred).all() or not np.isfinite(ref).all():
        raise ValueError("Invalid predictions or labels")
    for label, mask in (("N", sign == 1), ("P", sign == -1), ("both", sign != 0)):
        err = pred[mask]-ref[mask]
        ds = pred[mask, :, 6]
        rms = np.sqrt(np.mean(err**2, axis=(0, 1))) * 1.e6

        def relative(columns):
            return np.linalg.norm(err[..., columns])/np.linalg.norm(ref[mask, :, columns])

        yield dict(polarity=label, points=ds.size, ID_uA=rms[0], gm_uS=rms[5],
                   gds_uS=rms[6], gmb_uS=rms[7], source_uS=rms[8],
                   Q_rel=relative(slice(1, 5)), C_rel=relative(slice(9, 25)),
                   negative=int((ds < -1.e-11).sum()), below_1uS=int((ds < -1.e-6).sum()),
                   min_uS=ds.min()*1.e6)


@torch.no_grad()
def check(net, query, z, pred, h=2.e-5):
    """Five-point FD on all four pins. One interior bias per sweep and device."""
    n = pred.shape[1]//4
    where = slice(n//2, None, n)
    v, t = query["v"][:, where], query["temp"][:, where]
    jac = pred[..., 5:].reshape(*pred.shape[:2], 5, 4)
    fd = []
    for step in h*torch.eye(4, dtype=v.dtype, device=v.device):
        def values(k):
            y = net.decoder(z, query["c"], v+k*step, t)
            return torch.stack((*y, -sum(y[1:])), dim=-1)
        fd.append((values(-2)-8*values(-1)+8*values(1)-values(2))/(12*h))
    err = np.abs(torch.stack(fd, dim=-1).cpu().numpy()-jac[:, where])
    return dict(fd_S=err[..., 0, :].max(), fd_F=err[..., 1:, :].max(),
                sum_Q_C=np.abs(pred[..., 1:5].sum(-1)).max(),
                sum_g_S=np.abs(jac[..., 0, :].sum(-1)).max(),
                row_F=np.abs(jac[..., 1:, :].sum(-1)).max(),
                column_F=np.abs(jac[..., 1:, :].sum(-2)).max())


def history(out, cfg):
    for arm in exp.ARMS:
        for sign, label in ((1, "N"), (-1, "P")):
            settings = exp.spec(cfg, arm, sign)
            params = settings["config"]
            schedule = (params["epochs"], params["tune"], settings["extension"])
            expected = [(p, i+1) for p, n in zip(epochs.PHASES, schedule) for i in range(n)]
            with (exp.path(out, arm, sign)/"history.csv").open() as f:
                rows = list(csv.DictReader(f))
            if [(r["phase"], int(r["epoch"])) for r in rows] != expected:
                raise ValueError("Unexpected training schedule")
            for step, row in enumerate(rows, 1):
                yield dict(seed=cfg.train_seed, model=arm, polarity=label, step=step,
                           phase=row["phase"], train_loss=float(row["train_loss"]),
                           val_loss=float(row["val_loss"]), val_linear=float(row["val_linear"]),
                           val_log=float(row["val_log"]), val_charge=float(row["val_charge"]),
                           val_capacitance=float(row["val_capacitance"]))


def measure(root, out, cfg, dc=False):
    models = {arm: exp.load(out, cfg, arm) for arm in exp.ARMS}
    tables = dict(history=list(history(out, cfg)), scores=[], pooled=[], checks=[], variation=[],
                  prior=list(exp.old.paired._prior(models, cfg, "cpu")))
    for tag, seed in exp.draws(cfg).items():
        cards = data.read(root, cfg.profile, seed, "test")
        curves = epochs.sweeps(root, cfg, seed, cards)
        query = train.inputs(curves, "cpu")
        ref = evaluate.components(curves["y"], curves["j"])
        arrays = dict(uid=cards["uid"], group=cards["group"], card=cards["card"],
                      v=curves["v"], ref=ref, columns=evaluate.NAMES)
        columns = [evaluate.NAMES.index(k) for k in epochs.KEYS]
        for arm, (net, scale) in models.items():
            obs = train.inputs(cards, "cpu", scale)
            with torch.no_grad():
                z = net.encode(obs["x"], obs["c"])[0]
            y = evaluate.predict(net, query, z)
            arrays[arm], arrays[arm+"_z"] = y, z.numpy()
            key = dict(seed=cfg.train_seed, draw=tag, data_seed=seed, model=arm)
            tables["scores"].extend(dict(**key, **r) for r in
                                    epochs.score(cards["group"], ref[..., columns], y[..., columns]))
            tables["pooled"].extend(dict(**key, **r) for r in metrics(cards["c"][:, 0], ref, y))
            tables["checks"].append(dict(**key, **check(net, query, z, y)))
            for group in range(len(data.DESIGNS)):
                mask = cards["group"] == group
                skill = exp.observation.skill(ref[mask, :, 0], y[mask, :, 0])
                tables["variation"].append(dict(**key, design=data.design(group), ID_skill=skill))
        np.savez_compressed(out/(tag+".npz"), **arrays)
        if dc and tag == "new":
            from . import circuit
            folder = out/"dc"
            folder.mkdir(exist_ok=True)
            rows = circuit.inverter_check(root, folder, 33, settings=asdict(cfg), networks=models,
                                          test_data=cards, pair_index=0)
            tables["dc"] = [dict(seed=cfg.train_seed, **r) for r in rows]
    return tables


INK, MUTED, TEAL = "#152f46", "#536f83", "#007c6f"
LABELS = ("V1.1", "原 CVAE", "固定 8 : 1 : 25", "N、P 分別計算", "固定比例除以 34")
COLORS = (INK, "#b65319", "#2164b5", TEAL, "#9b42a5")
STYLES = ("-", "--", "-.", "-", ":")


def page(number, title, caption, footer, *, reference=True):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6))
    fig.subplots_adjust(left=.09, bottom=.119, right=.955, top=.73, hspace=.50, wspace=.23)
    fig.text(.052, .94, "MOSFET     /     21      •      CVAE     /     D16    E0    Tanh", color=TEAL,
             fontsize=11, weight="bold")
    fig.text(.95, .94, f"{number:02d}", ha="right", fontsize=11, color=MUTED)
    fig.text(.05, .878, title, fontsize=21, color=INK, weight="bold")
    fig.text(.052, .832, caption, fontsize=11.3, color=MUTED)
    fig.text(.052, .029, footer, fontsize=10.6, color=MUTED)
    handles = [Line2D([], [], color=c, ls=s, label=l, lw=2.3)
               for c, s, l in zip(COLORS, STYLES, LABELS)]
    fig.legend(handles=handles[0 if reference else 1:], ncol=5, frameon=False, fontsize=11,
               loc="center left", bbox_to_anchor=(.043, .794), handlelength=3)
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(True, axis="y", color="#dbe6ee", linewidth=.85)
        ax.spines[["top", "right"]].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#becfdd")
        ax.tick_params(colors=MUTED, labelsize=10)
    return fig, axes.flat


def overview(rows, n, nseeds, diagnostics=False):
    if diagnostics:
        fig, axes = page(6, "負電導、電荷與電容的代價",
                         "上排比較負電導的比例和幅度。下排合併四端電荷或 16 個電荷偏導，誤差範數除以 V1.1 的範數。",
                         "每個種子合併新測試集的四條掃描。長條為中位數，圓點為個別種子。最低電導越負，局部斜率偏離越嚴重。",
                         reference=False)
        keys = ("negative", "min_uS", "Q_rel", "C_rel")
        titles = ("gds < −10 pS  (%)", "最低 gds  (µS)", "電荷相對誤差  (%)", "電容相對誤差  (%)")
    else:
        fig, axes = page(1, "電導加權後，哪些誤差有改善？",
                         f"新測試集共 {n} 顆元件。每個種子合併四條掃描計算 RMSE，長條為 {nseeds} 個種子的中位數，圓點為個別種子。",
                         "前三條掃描固定 |VDS| 為 0.05、0.7、1.8 V，第四條固定 |VGS| 為 2.5 V。各點等權，數值越低越好。",
                         reference=False)
        keys = ("gm_uS", "gds_uS", "gmb_uS", "ID_uA")
        titles = ("跨導 gm  (µS)", "輸出電導 gds  (µS)", "基板跨導 gmb  (µS)", "汲極電流 ID  (µA)")
    for ax, key, title in zip(axes, keys, titles):
        def value(row):
            if key == "negative":
                return 100*row[key]/row["points"]
            return row[key]*(100 if key.endswith("_rel") else 1)
        for i, arm in enumerate(exp.ARMS):
            x = np.arange(3)+.211*(i-1.5)
            values = np.array([[value(r) for r in rows if r["draw"] == "new" and
                                r["polarity"] == label and r["model"] == arm]
                               for label in ("both", "N", "P")])
            ax.bar(x, np.median(values, axis=1), width=.19, color=COLORS[i+1], alpha=.88)
            ax.scatter(np.repeat(x, nseeds), values.ravel(), s=24, color=INK,
                       edgecolor="white", linewidth=.7, zorder=3)
        ax.set_xticks(range(3), ["全部", "NMOS", "PMOS"])
        ax.set_title(title, loc="left", color=INK, fontsize=12)
    return fig


def curves(number, raw, groups, output=False):
    title = ("輸出特性與飽和區斜率" if output else
             ("NMOS" if groups[0] == 0 else "PMOS")+"  固定汲壓下的跨導與輸出電導")
    n = (raw[0]["group"] == groups[0]).sum()
    fig, axes = page(number, title, f"W = 10 µm，L = 0.55 µm。每個設計先對 {n} 顆元件取平均，再對訓練種子取中位數。",
                     "300.15 K     /     |VSB| = 0.5 V     /     電壓軸取大小，電導保留實際正負號。各元件在整條掃描中使用同一個 z。")
    for i, ax in enumerate(axes):
        group = groups[i % 2]
        mask = raw[0]["group"] == group
        npts = raw[0]["ref"].shape[1]//4
        sweep = 3 if output else 1+i % 2
        section = slice(sweep*npts, (sweep+1)*npts)
        col = 6 if i >= 2 else (0 if output else 5)
        x = np.abs(raw[0]["v"][mask, section, int(output)][0])
        for k, key in enumerate(("ref", *exp.ARMS)):
            y = np.median([a[key][mask, section, col].mean(0) for a in raw], axis=0)
            y = 1.e3*np.abs(y) if col == 0 else 1.e6*y
            ax.plot(x, y, color=COLORS[k], ls=STYLES[k], lw=2.7 if not k else 1.85,
                    marker="o" if k == 3 else None, ms=3.5, markevery=3, alpha=.95)
        ax.set_xlim(x[0], x[-1])
        bias = (("NMOS" if group == 0 else "PMOS")+"    |VGS| = 2.5 V" if output
                else f"|VDS| = {(0.7, 1.8)[i%2]} V")
        ax.set_title(bias, color=INK, fontsize=12, loc="left")
        ax.set_ylabel({0: "$|I_D|$  (mA)", 5: "$g_m$  (µS)", 6: "$g_{ds}$  (µS)"}[col])
        ax.set_xlabel("|VDS|  (V)" if output else "|VGS|  (V)")
    return fig


def losses(rows):
    fig, axes = page(5, "各組訓練歷程與共同驗證指標",
                     "上排各組的電導項權重不同，只看各自的收斂趨勢。下排使用相同尺度，可直接比較。",
                     "曲線為 NMOS、PMOS 及各種子的中位數。縱軸為對數刻度，垂直虛線標記微調與末段的起點。",
                     reference=False)
    for ax, key, title in zip(axes, ("train_loss", "val_loss", "val_linear", "val_capacitance"),
                              ("訓練總損失", "驗證總損失", "驗證電流  /  線性尺度 MSE",
                               "驗證電容  /  正規化 MSE")):
        for i, arm in enumerate(exp.ARMS, 1):
            group = [r for r in rows if r["model"] == arm]
            n = max(r["step"] for r in group)
            values = np.array([r[key] for r in group]).reshape(-1, n)
            ax.semilogy(np.arange(1, n+1), np.median(values, axis=0),
                        color=COLORS[i], ls=STYLES[i], lw=1.7)
        for phase in epochs.PHASES[1:]:
            ax.axvline(next(r["step"] for r in group if r["phase"] == phase),
                       ls=":", color=MUTED, lw=1)
        ax.set_xlim(1, n)
        ax.set_title(title, loc="left", color=INK, fontsize=12)
        ax.set_xlabel("Epoch")
    return fig


def local_curves(raw):
    """Decompose the signed slope at 0.7 V. Average terms so their sum is exact."""
    n = raw[0]["v"].shape[1]//4
    for label, sign in (("N", 1), ("P", -1)):
        for name in ("ref", *exp.ARMS):
            for j in range(n, 2*n):
                terms = []
                for sample in raw:
                    mask = sample["v"][:, j, 1]*sign > 0.
                    voltage = sample["v"][mask, j]
                    vg = sign*(voltage[:, 0]-voltage[:, 3])
                    vd = voltage[:, 1]-voltage[:, 3]
                    np.testing.assert_allclose(sign*vd, .7)
                    y = sample[name][mask, j]
                    terms.append(np.stack([vg, y[:, 0]/vd, y[:, 6]]))
                x, conductance, gds = np.concatenate(terms, axis=1)
                np.testing.assert_allclose(x, x[0])
                yield dict(polarity=label, model=name, abs_VGS=x[0], points=len(gds),
                           negative=int((gds < -1.e-11).sum()), below_1uS=int((gds < -1.e-6).sum()),
                           median_uS=np.median(gds)*1.e6, mean_uS=gds.mean()*1.e6,
                           ID_over_VDS_uS=conductance.mean()*1.e6,
                           remainder_uS=(gds-conductance).mean()*1.e6)


def zoom(rows):
    fig, axes = page(7, "汲壓 0.7 V 附近的負電導集中在哪裡？",
                     "上排為各閘壓的輸出電導中位數。下排為低於 −1 µS 的比例，排除接近零的微小負值。",
                     "每個閘壓合併所有幾何尺寸、測試元件與訓練種子。灰色虛線標示零電導，圓點為取樣位置。")
    for i, ax in enumerate(axes):
        label = ("N", "P")[i % 2]
        for k, name in enumerate(("ref", *exp.ARMS)):
            use = [r for r in rows if r["polarity"] == label and r["model"] == name
                   and .6 <= r["abs_VGS"] <= 1.77]
            x = [r["abs_VGS"] for r in use]
            y = [r["median_uS"] if i < 2 else 100*r["below_1uS"]/r["points"] for r in use]
            ax.plot(x, y, color=COLORS[k], ls=STYLES[k], lw=2., marker="o", ms=4)
        if i < 2:
            ax.axhline(0., color=MUTED, ls="--", lw=.8, zorder=0)
        else:
            ax.set_ylim(-4, 104)
        ax.set_xlim(x[0]-.02, x[-1]+.02)
        ax.set_title(label+"MOS    |VDS| = 0.7 V", color=INK, loc="left", fontsize=12)
        ax.set_xlabel("|VGS|  (V)")
        ax.set_ylabel("$g_{ds}$  (µS)" if i < 2 else "比例  (%)")
    return fig


def export(dest, tables, seeds):
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.backends.backend_pdf import PdfPages
    raw = []
    for seed in seeds:
        with np.load(dest.parent/f"s{seed}"/"new.npz") as f:
            raw.append(dict(f))
    local = list(local_curves(raw))
    train.write_csv(dest/"local.csv", local)
    installed = set(font_manager.get_font_names())
    names = ["Noto Sans CJK "+lang for lang in ("TC", "JP", "SC")]
    font = next((f for f in names if f in installed), None)
    if not font:
        raise RuntimeError("Install fonts-noto-cjk to draw Chinese labels")
    with plt.rc_context({"font.family": ["DejaVu Sans", font], "pdf.fonttype": 3}), \
            PdfPages(dest/"CVAE-Weights.pdf") as pdf:
        for name, fig in (("summary", overview(tables["pooled"], len(raw[0]["uid"]), len(seeds))),
                          ("nmos", curves(2, raw, [0, 0])),
                          ("pmos", curves(3, raw, [4, 4])),
                          ("output", curves(4, raw, [0, 4], True)),
                          ("loss", losses(tables["history"])),
                          ("diagnostics", overview(tables["pooled"], len(raw[0]["uid"]),
                                                   len(seeds), diagnostics=True)),
                          ("zoom", zoom(local))):
            pdf.savefig(fig)
            fig.savefig(dest/(name+".png"), dpi=130)
            plt.close(fig)
