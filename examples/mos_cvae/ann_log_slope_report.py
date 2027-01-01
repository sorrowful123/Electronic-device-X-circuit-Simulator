"""Held-out gds sweeps and matched, positive-current log stencils for round 24."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from . import ann_coverage as coverage, ann_coverage_report as assess, ann_log_slope as study
from . import evaluate as ev, single_device as single, single_report
from .train import write_csv

ZOOM = {"gate": (1.05, 1.65), "drain": (.5, 1.5), "strong": (1.7, 3.3)}


def sweeps(root, profile):
    b = coverage.read(root, profile, "sweeps")
    n = b["v"].shape[1]//4
    for name, k in (("gate", 1), ("strong", 3)):
        yield name, {key: value[:, k*n:(k+1)*n] if key in ("v", "temp", "j", "y") else value
                     for key, value in b.items()}
    d = np.linspace(0., 3.3, n)
    if profile == "smoke":
        d = np.unique(np.r_[d, .6, .7, .8, 1.])
    x = np.column_stack([np.full_like(d, 1.375), d, np.full_like(d, .5),
                         np.full_like(d, single.data.T0)])
    raw = single.data.labels(single._card(0., 0.), x)
    yield "drain", {**b, **{k: torch.from_numpy(v[None]) for k, v in raw.items()}}


@torch.no_grad()
def stencil(net, batch):
    # Always vary VD, even when the horizontal plot axis is VG.
    v = batch["v"]
    mask = (v[0, :, 1] > study.H) & (v[0, :, 1]+study.H <= 3.3)
    coords = v[:, mask]
    delta = v.new_tensor([0., study.H, 0., 0.])
    z = v.new_zeros(1, 4)
    def current(k):
        return net.decoder(z, batch["c"], coords+k*delta, batch["temp"][:, mask])[0][0].numpy()
    left, mid, right = map(current, (-1, 0, 1))
    log = np.full(len(mask), np.nan)
    linear = log.copy()
    log[mask.numpy()] = 1e6*study.log_center(left, mid, right, study.H)
    linear[mask.numpy()] = 1e6*(right-left)/(2*study.H)
    return linear, log


def evaluate(root, profile="pilot", seeds=coverage.SEEDS, arms=study.ARMS):
    torch.set_num_threads(1)
    dest = coverage.directory(root, profile)/"log-slope"/"report"
    dest.mkdir(exist_ok=True, parents=True)
    sets = dict(sweeps(root, profile))
    sets.update({s: coverage.read(root, profile, s) for s in ("test", "plane")})
    val = coverage.read(root, profile, "val")
    curves, scores, checks, history = [], [], [], []
    for arm in arms:
        for seed in dict.fromkeys(seeds):
            path = study.checkpoint(root, profile, arm, seed)
            if not path.exists():
                raise FileNotFoundError(path)
            # fit validates metadata and returns immediately on a completed model.
            study.fit(root, profile, arm, seed)
            net, sc, hist = single.restore(path)
            meta = dict(arm=arm, seed=seed)
            best = min(hist, key=lambda h: h["val"])
            value = float(sum(study.loss(net, val, sc, arm).values()))
            if not np.isclose(value, best["val"], rtol=1e-7, atol=1e-12):
                raise ValueError(f"Validation mismatch in {path}")
            history.extend({**meta, **h} for h in hist)
            for field, batch in sets.items():
                ref = ev.components(batch["y"].numpy(), batch["j"].numpy())[0]
                pred = ev.components(*single_report.predict(net, batch, sc))[0]
                row = dict(**meta, split=field, best=best["step"], **assess.scores(ref, pred))
                scores.append(row)
                if field == "plane":
                    checks.append(dict(**meta, **assess.audit(net, batch, pred)))
                    continue
                if field == "test":
                    small = (ref[:, 6] >= 1e-6) & (ref[:, 6] < 50e-6)
                    if small.any():
                        scores.append(dict(**meta, split="small", best=best["step"],
                                           **assess.scores(ref[small], pred[small])))
                    continue
                x = batch["v"][0, :, 0 if field == "gate" else 1].numpy()
                lo, hi = ZOOM[field]
                zoom = (x >= lo-1e-10) & (x <= hi+1e-10)
                scores.append(dict(**meta, split=field+"_zoom", best=best["step"],
                                   **assess.scores(ref[zoom], pred[zoom])))
                if field == "gate":
                    high = x > hi+1e-10
                    scores.append(dict(**meta, split="gate_high", best=best["step"],
                                       **assess.scores(ref[high], pred[high])))
                lin, log = stencil(net, batch)
                for k, (vg, vd, _, _) in enumerate(batch["v"][0].numpy()):
                    curves.append(dict(**meta, sweep=field, vg_V=vg, vd_V=vd,
                                       ref_id_uA=1e6*ref[k, 0], id_uA=1e6*pred[k, 0],
                                       ref_uS=1e6*ref[k, 6], ad_uS=1e6*pred[k, 6],
                                       linear_uS=lin[k] if np.isfinite(lin[k]) else "",
                                       log_uS=log[k] if np.isfinite(log[k]) else ""))
    for name, rows in (("scores", scores), ("curves", curves), ("checks", checks), ("history", history)):
        write_csv(dest/f"{name}.csv", rows)
    return dest


def read_curves(dest):
    with (dest/"curves.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    seeds = sorted({int(r["seed"]) for r in rows})
    data = {}
    for key in ("gate", "drain", "strong"):
        table = {}
        for a in dict.fromkeys(r["arm"] for r in rows):
            for seed in seeds:
                cut = [r for r in rows if r["sweep"] == key and r["arm"] == a and int(r["seed"]) == seed]
                for field in ("vg_V", "vd_V", "ref_uS", "ad_uS", "linear_uS", "log_uS"):
                    v = np.array([float(r[field] or "nan") for r in cut])
                    if field in ("vg_V", "vd_V", "ref_uS"):
                        if not np.array_equal(table.setdefault(field, v), v):
                            raise ValueError("Mismatched sweeps")
                    else:
                        table[a, seed, field] = v
        data[key] = table
    return data, seeds


def plot(dest, direct_only=False):
    from matplotlib import font_manager
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.lines import Line2D

    dest = Path(dest)
    data, seeds = read_curves(dest)
    ink, sub = "#122e43", "#48657a"
    colors = dict(ref=ink, A="#bb521d", B="#007b7c", C="#594cbb", BC="#bf3871", fd="#2d62c1")
    styles = dict(ref="-", A="--", B="-", C="-.", BC=":")
    labels = dict(ref="V1.1", A="A   原版", B="B   對數斜率", C="C   asinh 電導",
                  BC="B + C   各半", fd="原版電流做對數中心差分")
    pick = 22 if 22 in seeds else seeds[0]
    installed = set(font_manager.get_font_names())
    font = next((f"Noto Sans CJK {x}" for x in ("TC", "JP", "SC") if f"Noto Sans CJK {x}" in installed), None)
    if not font:
        raise RuntimeError("Install fonts-noto-cjk to render Traditional Chinese")

    def page(title, note, arms, rows=2, cols=2):
        fig, axes = plt.subplots(rows, cols, squeeze=False, figsize=(13.2, 4.65+rows*1.95))
        fig.subplots_adjust(left=.083, bottom=.125, top=.66 if rows == 1 else .71,
                            right=.965, hspace=.64, wspace=.21)
        fig.text(.052, .934, "MOSFET    /    ANN    24      •      OUTPUT  CONDUCTANCE", size=11,
                 weight="bold", color=colors["B"])
        fig.text(.95, .934, "V1.1    /    NMOS     10 × 0.55 µm", ha="right", size=10, color=sub)
        fig.text(.05, .851, title, color=ink, weight="bold", size=21)
        fig.text(.052, .796, note, color=sub, size=11.5)
        handles = [Line2D([], [], color=colors[k], lw=2.3, ls=styles.get(k, "none"),
                          marker="o" if k == "fd" else None, mfc="white", mew=1.6,
                          label=labels[k]) for k in ("ref", *arms)]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .787), ncol=len(handles),
                   frameon=False, fontsize=11, handlelength=3.2, columnspacing=2.2)
        fig.text(.052, .024, "Tanh   128 × 9     /     Mono × 25     /     300.15 K     /     VSB = 0.5 V",
                 color=sub, size=10)
        fig.text(.95, .024, "輸出電導   µS      •      端電壓   V", color=sub, size=10, ha="right")
        return fig, axes

    def draw(ax, sweep, limits, arms, title, seed=None):
        d = data[sweep]
        gate = sweep == "gate"
        x = d["vg_V" if gate else "vd_V"]
        lo, hi = limits
        sel = (x >= lo-1e-10) & (x <= hi+1e-10)
        ax.grid(color="#dfe8ec", lw=.8)
        ax.set_axisbelow(True)
        if sweep != "strong" or lo == 0.:
            ax.axhline(0, lw=.9, c=sub)
        if sweep != "strong":
            ax.axvline(1.375 if gate else .7, c="#718a9f", ls=":", lw=1.15)
        for k in ("ref", *arms):
            if k == "fd":
                idx = np.flatnonzero(sel)
                idx = idx[::max(1, len(idx)//19)]
                ax.plot(x[idx], d["A", pick, "log_uS"][idx], "o", ms=5., mfc="white",
                        mec=colors[k], mew=1.25)
                continue
            if k == "ref":
                y = d["ref_uS"]
            elif seed is None:
                y = np.median([d[k, s, "ad_uS"] for s in seeds], axis=0)
            else:
                y = d[k, seed, "ad_uS"]
            ax.plot(x[sel], y[sel], c=colors[k], ls=styles[k], lw=2.55 if k == "ref" else 1.95)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set(xlim=limits, xlabel="$V_{GS}$  (V)" if gate else "$V_{DS}$  (V)", ylabel="$g_{ds}$  (µS)")
        ax.tick_params(colors=sub, labelsize=9.5)
        ax.set_title(title, size=11.5, color=ink, loc="left", pad=6, weight="bold")

    def two_cuts(title, note, arms, seed=None):
        fig, axes = page(title, note, arms)
        for row, (key, name) in enumerate((("gate", "VDS = 0.7 V"), ("drain", "VGS = 1.375 V"))):
            draw(axes[row, 0], key, (0., 3.3), arms, name+"   ·   全範圍", seed)
            draw(axes[row, 1], key, ZOOM[key], arms, name+"   ·   局部放大", seed)
        return fig

    def pages():
        yield "direct", two_cuts("相同 ANN 電流，改用對數中心差分",
            f"種子 {pick}。橘色虛線是自動微分，空心圓是汲壓左右各 10 mV 的對數差分。兩列均對汲壓求導。", ("A", "fd"), pick)
        if direct_only:
            return
        note = f"每條 ANN 曲線取 {len(seeds)} 個種子的逐點中位數，均由電流自動微分。垂直虛線標出兩條掃描線的交點。"
        yield "fit", two_cuts("改用對數斜率訓練後，輸出電導如何變化？", note, ("A", "B"))
        yield "controls", two_cuts("原版、對數斜率、asinh 電導與混合損失", note, study.ARMS)
        fig, axes = page("同一次初始化下的局部電導",
                         "每欄使用相同的種子。上排固定 VDS = 0.7 V，下排固定 VGS = 1.375 V。各圖縱軸按資料調整。",
                         study.ARMS, cols=len(seeds))
        for col, seed in enumerate(seeds):
            draw(axes[0, col], "gate", ZOOM["gate"], study.ARMS, f"Seed {seed}   ·   VDS = 0.7 V", seed)
            draw(axes[1, col], "drain", ZOOM["drain"], study.ARMS, f"Seed {seed}   ·   VGS = 1.375 V", seed)
        yield "seeds", fig
        fig, axes = page("高閘壓的輸出電導", "固定 VGS = 2.5 V。右圖放大飽和區，各條曲線取逐點中位數。",
                         study.ARMS, rows=1)
        draw(axes[0, 0], "strong", (0., 3.3), study.ARMS, "完整汲壓掃描")
        draw(axes[0, 1], "strong", ZOOM["strong"], study.ARMS, "飽和區放大")
        yield "strong", fig

    with plt.rc_context({"font.family": ["DejaVu Sans", font], "pdf.fonttype": 3}), \
            PdfPages(dest/("direct.pdf" if direct_only else "Gds.pdf")) as pdf:
        for name, fig in pages():
            fig.savefig(dest/f"{name}.png", dpi=150)
            pdf.savefig(fig)
            plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--profile", choices=coverage.PROFILES, default="pilot")
    parser.add_argument("--seeds", type=int, nargs="+", default=coverage.SEEDS)
    args = parser.parse_args()
    folder = evaluate(**vars(args))
    plot(folder)
    print(folder)
