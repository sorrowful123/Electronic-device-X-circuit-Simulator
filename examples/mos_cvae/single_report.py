"""Held-out DC and quasi-static comparison for the fixed-device experiments."""
from pathlib import Path

import numpy as np
import torch

from . import single_device as exp
from .train import write_csv

LABELS = dict(A="128×3 Tanh", B="256×3 Tanh", C="128×9 Tanh", D="128×9 Tanh + skip",
              E="256×3 Tanh + skip", F="256×3 SIREN", G="256×3 Sigmoid", H="128×9 Sigmoid + skip",
              J="256×3 Sigmoid (B init)")
METRICS = ("id", "gm", "gds", "gmb", "qg", "cgg", "cgd")
COLORS = dict(zip(exp.ARMS, ("#5593af", "#007d7d", "#ae9445", "#6557ad",
                             "#43893c", "#c23e6b", "#db671e", "#9c5736", "#293e58")))


def nrmse(pred, ref):
    """Fraction of the peak of each device's own reference slice."""
    return np.sqrt(np.mean((pred-ref)**2, axis=1))/np.max(np.abs(ref), axis=1)


def signals(y, j):
    return dict(id=y[..., 1], gm=j[..., 1, 0], gds=j[..., 1, 1], gmb=j[..., 1, 2],
                qg=y[..., 4], cgg=j[..., 4, 0], cgd=-j[..., 4, 1])


def predict(net, batch, sc):
    with torch.no_grad():
        z, _ = exp.latent(net, batch, sc)
    y, j = net.decoder.stamp(z, batch["c"], batch["v"], batch["temp"])
    if not torch.isfinite(y).all() or not torch.isfinite(j).all():
        raise FloatingPointError("Nonfinite prediction")
    return y.numpy(), j.numpy()


def curves(meta, result, ref):
    for s, sweep in enumerate(exp.SWEEPS):
        k = ref["id"].shape[1]//len(exp.SWEEPS)
        section = slice(s*k, (s+1)*k)
        scores = {name: nrmse(result[name][:, section], ref[name][:, section])
                  for name in METRICS}
        for i, gds in enumerate(result["gds"][:, section]):
            row = {name: float(e[i]) for name, e in scores.items()}
            if meta["task"] in ("I", "II"):
                row.update(qg=None, cgg=None, cgd=None)
            yield dict(**meta, sweep=sweep, device=i, **row, points=k,
                       negative=int((gds < -1e-11).sum()), min_gds_S=float(gds.min()))


def variation(meta, pred, ref):
    # Remove the average at *each* query bias across the same held-out devices.
    dy = ref-ref.mean(axis=0)
    dp = pred-pred.mean(axis=0)
    return dict(**meta, skill=1.-np.sum((dp-dy)**2)/np.sum(dy**2),
                spread=np.linalg.norm(dp)/np.linalg.norm(dy))


def matched_devices(profile):
    """Independent V1.1 counterexample. Match one ID by varying mobility."""
    from scipy.optimize import brentq
    from threadpoolctl import threadpool_limits

    points = np.vstack((exp.ANCHOR, exp.biases(profile, "test")))
    nominal = exp.data.MOS("n")

    def anchor(reference, mu):
        card = exp.data.card(0, reference, mu)
        return exp.data.labels(card, points[:1])["y"][0, 1]

    rows = [dict(vgs_V=g, vds_V=d, vsb_V=b) for g, d, b, _ in points]
    with threadpool_limits(limits=1, user_api="blas"):
        target = anchor(nominal.reference, nominal.mu0)
        for key, delta in (("minus", -.01), ("plus", .01)):
            ref = nominal.reference+delta
            mu = brentq(lambda u: anchor(ref, u)-target, .75*nominal.mu0, 1.25*nominal.mu0,
                        xtol=1e-16)
            labels = exp.data.labels(exp.data.card(0, ref, mu), points)
            for r, y, j in zip(rows, labels["y"], labels["j"]):
                r[key+"_reference_V"] = ref
                r[key+"_mu"] = mu
                r[key+"_A"] = y[1]
                r[key+"_gm_S"] = j[1, 0]
                r[key+"_gds_S"] = j[1, 1]
    return rows


def check_coordinates(meta, net, batch, sc, y, j):
    other, dj = predict(exp.equivalent_sigmoid(net), batch, sc)
    errors = {}
    for name, first, second, atol in (
            ("i_A", y[:, :, :4], other[:, :, :4], 1e-15),
            ("q_C", y[:, :, 4:], other[:, :, 4:], 1e-26),
            ("g_S", j[:, :, :4], dj[:, :, :4], 1e-14),
            ("c_F", j[:, :, 4:], dj[:, :, 4:], 1e-26)):
        np.testing.assert_allclose(first, second, atol=atol, rtol=1e-10)
        errors[name] = np.max(np.abs(first-second))
    return dict(**meta, points=y.shape[0]*y.shape[1], **errors)


def aggregate(rows, by):
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in by), []).append(r)
    result = []
    for key, group in groups.items():
        row = dict(zip(by, key))
        for k in METRICS:
            row[k] = None if group[0][k] is None else float(np.median([r[k] for r in group]))
        for k in ("points", "negative"):
            row[k] = sum(r[k] for r in group)
        row["min_gds_S"] = min(r["min_gds_S"] for r in group)
        result.append(row)
    return result


def comparison(summary):
    """One row per experiment. Report low- and high-drain errors separately."""
    groups = {}
    for row in summary:
        groups.setdefault((row["task"], row["arm"]), {})[row["sweep"]] = row
    results = []
    for (task, arm), table in groups.items():
        def across(k):
            if table["low"][k] is None:
                return None
            return float(np.median([r[k] for r in table.values()]))
        results.append(dict(task=task, arm=arm, label=LABELS[arm], id=across("id"),
                            gm=across("gm"), gds=across("gds"), gmb=across("gmb"),
                            low_gm=table["low"]["gm"], mid_gds=table["mid"]["gds"],
                            high_gds=table["high"]["gds"], qg=across("qg"), cgg=across("cgg"),
                            negative=sum(r["negative"] for r in table.values()),
                            points=sum(r["points"] for r in table.values())))
    return results


def report(root, profile, seeds, tasks, arms, *, plots=True):
    base = Path(root)/exp.VERSION/profile
    # A partial run must never inherit plots or summaries from another selection.
    name = "-".join(map(str, seeds))+"-"+"-".join(tasks)+"-"+"".join(arms)
    dest = base/f"report-{name}"
    dest.mkdir(exist_ok=True)
    results, logs, skills, samples, changes = [], [], [], {}, []
    for task in tasks:
        family = task in ("IV", "V")
        batch = exp.samples(root, profile, "test", family)
        ref = signals(batch["y"].numpy(), batch["j"].numpy())
        if not family:
            samples["V1.1"] = ref
        for arm in task_arms(task, arms):
            for seed in seeds:
                meta = dict(task=task, arm=arm, seed=seed)
                net, sc, history = exp.restore(base/f"s{seed}"/f"{task}-{arm}.pt")
                best = min(history, key=lambda r: r["val"])
                logs.extend(dict(**meta, selected=int(h is best), **h) for h in history)
                y, j = predict(net, batch, sc)
                if arm == "B":
                    changes.append(check_coordinates(meta, net, batch, sc, y, j))
                pred = signals(y, j)
                results.extend(curves(meta, pred, ref))
                if family:
                    skills.append(variation(meta, pred["id"], ref["id"]))
                    if seed == seeds[0]:
                        samples["family"] = ref["id"]
                        samples[task, arm] = pred["id"]
                elif seed == seeds[0]:
                    samples[task, arm] = pred

    if not results:
        raise ValueError("No matching task and arm")
    for row in logs:
        for k in ("g", "q", "cap", "mono", "kl"):
            row.setdefault(k, None)
    write_csv(dest/"history.csv", logs)
    write_csv(dest/"curves.csv", results)
    per_seed = aggregate(results, ("task", "arm", "seed", "sweep"))
    write_csv(dest/"seeds.csv", per_seed)
    summary = aggregate(per_seed, ("task", "arm", "sweep"))
    write_csv(dest/"summary.csv", summary)
    write_csv(dest/"comparison.csv", comparison(summary))
    if skills:
        write_csv(dest/"variation.csv", skills)
        samples["matched"] = matched_devices(profile)
        write_csv(dest/"matched.csv", samples["matched"])
    if changes:
        write_csv(dest/"equivalence.csv", changes)
    if plots:
        draw(dest, summary, logs, samples, seeds[0])
    return dest


def task_arms(task, arms):
    return [a for a in exp.TASKS[task] if a in arms]


TITLES = {"I": "current", "II": "current + conductance", "III": "current, charge + derivatives",
          "M": "full + monotonicity", "IV": "known variation", "V": "CVAE, one observation"}


def draw(dest, summary, logs, samples, seed):
    """One set of axes per objective, shared physical units across models."""
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.lines import Line2D

    ink, gray = "#132f47", "#48627a"
    tasks = list(dict.fromkeys(r["task"] for r in summary))
    active = {t: list(dict.fromkeys(r["arm"] for r in summary if r["task"] == t)) for t in tasks}

    def canvas(title, note, rows, cols):
        fig, ax = plt.subplots(rows, cols, figsize=(13.5, 8.5), squeeze=False)
        fig.subplots_adjust(left=.085, right=.975, bottom=.085, top=.78, wspace=.26, hspace=.32)
        fig.text(.042, .938, title, fontsize=19, weight="bold", color=ink)
        fig.text(.042, .896, note, fontsize=11.5, color=gray)
        for a in ax.flat:
            a.grid(True, alpha=.18)
            a.spines[["top", "right"]].set_visible(False)
            a.tick_params(colors=gray, labelsize=9)
        return fig, ax

    def legend(fig, arms, teacher=False):
        handles = [Line2D([], [], color=COLORS[a], lw=2.3, label=f"{a}  {LABELS[a]}") for a in arms]
        if teacher:
            handles.insert(0, Line2D([], [], marker="o", markersize=4, color="black",
                                     mfc="white", lw=1., label="V1.1"))
        fig.legend(handles=handles, ncol=min(5, len(handles)), loc="center left", frameon=False,
                   bbox_to_anchor=(.034, .85), columnspacing=1.5, fontsize=9.6)

    def save(fig, name):
        fig.savefig(dest/f"{name}.png", dpi=150, facecolor="white")
        pdf.savefig(fig)
        plt.close(fig)

    def learning(group, name):
        arms = [a for a in exp.ARMS if any(a in active[t] for t in group)]
        fig, axes = canvas("Learning curves    /    independent fits",
                           "Median across training seeds. Each column has its own objective. "
                           "Validation uses the posterior mean for V.", 2, len(group))
        legend(fig, arms)
        for col, task in enumerate(group):
            axes[0, col].set_title(task+"   "+TITLES[task], color=ink, fontsize=11)
            for a in active[task]:
                entries = [r for r in logs if r["task"] == task and r["arm"] == a]
                steps = sorted(set(r["step"] for r in entries))
                for row, metric in enumerate(("train", "val")):
                    vals = np.array([r[metric] for r in entries]).reshape(-1, len(steps))
                    axes[row, col].semilogy(steps, np.median(vals, axis=0), color=COLORS[a], lw=1.6)
            axes[1, col].set_xlabel("Adam updates")
        axes[0, 0].set_ylabel("Training loss")
        axes[1, 0].set_ylabel("Validation loss")
        save(fig, name)

    def overview():
        group = [t for t in ("I", "II", "III") if t in tasks]
        if not group:
            return
        fig, axes = canvas("Single NMOS    /    prediction errors by objective",
                           "Peak-normalized RMSE (%)    •    lower is better    •    "
                           "current uses the median of four cuts    •    identical axes across tasks",
                           1, len(group))
        metrics = ("id", "low_gm", "mid_gds", "high_gds")
        data = comparison(summary)
        for col, t in enumerate(group):
            a = axes[0, col]
            rows = [row for row in data if row["task"] == t]
            errors = np.array([[100*r[k] for k in metrics] for r in rows])
            a.grid(False)
            a.imshow(np.log10(np.clip(errors, .1, 100)), vmin=-1, vmax=2, aspect="auto",
                     cmap="YlGnBu")
            a.set_xticks(range(4), ["ID", "gm\n0.05 V", "gds\n0.7 V", "gds\n1.8 V"])
            a.set_yticks(range(len(rows)), [r["arm"] for r in rows], weight="bold")
            a.set_title(t+"   "+TITLES[t], fontsize=11, color=ink, pad=10)
            for (i, j), x in np.ndenumerate(errors):
                a.text(j, i, f"{x:.2f}", ha="center", va="center", fontsize=10.5,
                       color="white" if x > 7 else ink,
                       weight="bold" if i == errors[:, j].argmin() else "normal")
        fig.subplots_adjust(top=.81, bottom=.16, left=.065, wspace=.18)
        keys = [a+"   "+LABELS[a] for a in exp.ARMS if a in active[group[0]]]
        fig.text(.045, .054, "      /      ".join(keys[:5]), fontsize=10, color=gray)
        fig.text(.045, .022, "      /      ".join(keys[5:]), fontsize=10, color=gray)
        save(fig, "overview")

    def sweep(task, arms, name, signals, output=False):
        arms = [a for a in arms if a in active[task]]
        if not arms:
            return
        title = task+"    /    "+TITLES[task]+"    /    "+("output" if output else "transfer")
        fig, axes = canvas(title, f"Single NMOS     W/L = 10 / 0.55 µm     300.15 K     "
                           f"$V_{{SB}}$ = 0.5 V     seed {seed}     /     129 points per cut in pilot",
                           1 if output else len(signals), 3)
        legend(fig, arms, True)
        for i, (key, label, scale) in enumerate(signals):
            y = np.split(samples["V1.1"][key][0], 4)
            x = np.linspace(0., 3.3, len(y[0]))
            for j in ([3] if output else range(3)):
                ax = axes[0, i] if output else axes[i, j]
                for a in arms:
                    pred = np.split(samples[task, a][key][0], 4)[j]
                    ax.plot(x, scale*pred, color=COLORS[a], lw=1.6)
                ax.plot(x, scale*y[j], color="#132332", lw=1., marker="o", ms=3.1,
                        mfc="white", markevery=max(1, len(x)//16))
                ax.set_xlim(0., 3.3)
                if j == 0 or output:
                    ax.set_ylabel(label)
                if i == 0 or output:
                    title = "Gate = 2.5 V" if output else f"Drain = {(.05, .7, 1.8)[j]} V"
                    ax.set_title(title, color=ink, fontsize=11)
                if i == len(signals)-1 or output:
                    ax.set_xlabel("Drain voltage (V)" if output else "Gate voltage (V)")
        save(fig, name)

    def mismatch(group):
        arms = [a for a in "BDG" if any(a in active[t] for t in group)]
        fig, axes = canvas("Transfer across devices    /    current differences",
                           f"Seed {seed}    •    subtract the device mean at each bias    •    "
                           "same scale    •    dashed line is perfect agreement",
                           len(group), len(arms))
        ref = samples["family"]
        x = (ref-ref.mean(0))*1e6
        bound = 1.08*max(np.abs(y-y.mean(0)).max()*1e6 for y in
                         [ref]+[samples[t, a] for t in group for a in active[t]])
        for i, t in enumerate(group):
            for j, a in enumerate(arms):
                ax = axes[i, j]
                y = samples[t, a]
                ax.plot([-bound, bound], [-bound, bound], ls="--", color=gray, lw=1)
                ax.scatter(x, (y-y.mean(0))*1e6, s=2, alpha=.23, color=COLORS[a], rasterized=True)
                ax.set(xlim=(-bound, bound), ylim=(-bound, bound), aspect="equal")
                if i == 0:
                    ax.set_title(f"{a}   {LABELS[a]}", color=ink, fontsize=11)
                if j == 0:
                    ax.set_ylabel(f"{t}    predicted ΔI (µA)")
                if i == len(group)-1:
                    ax.set_xlabel("V1.1   ΔI (µA)")
        save(fig, "mismatch")

    def paired_cards():
        ref, *points = samples["matched"]
        cut = [p for p in points if p["vds_V"] == .7 and p["vsb_V"] == .5]
        fig, ax = canvas("Two V1.1 devices    /    one observed current",
                         "Observation at VGS = 1.5 V, VDS = 1.8 V and VSB = 0 V. "
                         "The four curves below use VDS = 0.7 V and VSB = 0.5 V.", 2, 2)
        g = [p["vgs_V"] for p in cut]
        for k, (prefix, color) in enumerate((("minus", COLORS["B"]), ("plus", COLORS["G"]))):
            fig.text(.044+.47*k, .842, f"Reference {ref[prefix+'_reference_V']:.4f} V      "
                     f"observed ID {ref[prefix+'_A']*1e6:.4f} µA      "
                     f"gm {ref[prefix+'_gm_S']*1e3:.4f} mS", color=color, weight="bold")
        for j, (key, quantity, unit) in enumerate((("_A", "$I_D$", "A"), ("_gm_S", "$g_m$", "S"))):
            minus, plus = [np.array([p[prefix+key] for p in cut]) for prefix in ("minus", "plus")]
            ax[0, j].plot(g, minus*1e3, color=COLORS["B"], lw=2.)
            ax[0, j].plot(g, plus*1e3, color=COLORS["G"], ls="--", lw=2.)
            ax[0, j].set_ylabel(quantity+f"  (m{unit})")
            ax[1, j].plot(g, (plus-minus)*1e6, color=ink, lw=2.)
            ax[1, j].axhline(0., color=gray, lw=.8)
            ax[1, j].set_ylabel("Δ"+quantity+f"  (µ{unit})")
            ax[1, j].set_xlabel("Gate voltage (V)")
        save(fig, "matched")

    electrical = (("id", "$I_D$  (mA)", 1e3), ("gm", "$g_m$  (mS)", 1e3),
                  ("gds", "$g_{ds}$  (µS)", 1e6))
    with PdfPages(dest/"plots.pdf") as pdf:
        overview()
        for group, name in (("I II III", "loss"), ("M IV V", "family-loss")):
            selected = [t for t in group.split() if t in tasks]
            if selected:
                learning(selected, name)
        for t in tasks:
            if t in ("IV", "V"):
                continue
            sweep(t, "BDGJ", f"{t}-transfer", electrical)
            if t in ("II", "III"):
                sweep(t, "BCDE", f"{t}-topology", electrical)
                sweep(t, "BFGJ", f"{t}-activation", electrical)
            if t == "III":
                sweep(t, "BDGJ", "III-charge", (("qg", "$Q_G$  (fC)", 1e15),
                      ("cgg", "$C_{gg}$  (fF)", 1e15), ("cgd", "$C_{gd}$  (fF)", 1e15)))
                sweep(t, "BDGJ", "III-output", electrical, True)
        family = [t for t in ("IV", "V") if t in tasks]
        if family:
            mismatch(family)
            paired_cards()
