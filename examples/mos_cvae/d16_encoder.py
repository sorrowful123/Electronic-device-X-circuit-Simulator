"""Paired D16 × 2 experiment. Change only the two encoder hidden widths."""
from dataclasses import replace
from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import torch

from . import d16_epoch_plots as plots, d16_epochs as epochs, data
from . import device_batch as batch, observation, same_bias, train
from .batch_bias_plots import page
from .device_batch_plots import consistency
from .report import read_rows
from .same_bias_plots import heading

ARMS = {"E0": batch.LONG, "E2": batch.WIDE}
LABELS = ("E0   32–32", "E2   128–64")


def preset(profile, seed=17):
    return replace(batch.preset(profile, seed), wg=1.)


def draws(cfg):
    unseen = {"smoke": 20270310, "pilot": 20270311, "full": 20270312}[cfg.profile]
    return dict(original=batch.test_seed(cfg), unseen=unseen)


def prepare(root, cfg, progress=print):
    if cfg.seed in draws(cfg).values():
        raise ValueError("Use separate test cards")
    batch.prepare(root, cfg, progress)
    data.generate(root, cfg.profile, draws(cfg)["unseen"], progress, splits=("test",))


def fit(root, out, cfg, device="cpu", callback=None):
    for label, arm in ARMS.items():
        for sign in (1, -1):
            update = partial(callback, label, sign) if callback else None
            batch.fit_one(root, Path(out)/"wg1", cfg, arm, sign, device, update)


def load(out, cfg, device="cpu"):
    models = {}
    for label, arm in ARMS.items():
        spec = partial(batch.spec, cfg, arm)
        pair, scales = observation._load_pair(Path(out)/"wg1", device, arm, "E", spec)
        for sign, net in ((1, pair.n), (-1, pair.p)):
            hidden = [net.encoder[i].out_features for i in (0, 2)]
            if hidden != spec(sign).get("encoder_hidden", [32, 32]):
                raise ValueError(f"Incorrect encoder widths for {label}")
        models[label] = pair, scales
    return models


def variation(dest, draw, seed):
    """Separate between-card signal from sensitivity to the observation bias."""
    return _variation(dest, draw, seed, ARMS)


def _variation(dest, draw, seed, arms):
    rows = []
    with np.load(dest/(draw+".npz")) as sweeps, np.load(dest/draw/"grid.npz") as grid:
        np.testing.assert_array_equal(grid["uid"], sweeps["uid"])
        # The reference metric uses the 0.7 V transfer and 2.5 V output curves.
        def current(arm):
            _, transfer, _, output = np.split(sweeps[arm][..., 0], 4, axis=1)
            return np.concatenate((transfer, output), axis=1)

        y = current("ref")
        for label in arms:
            pred = current(label)
            z_rms, spread = consistency(grid[label+"_z"], grid[label], grid["ref"])
            for g in range(len(data.DESIGNS)):
                idx = sweeps["group"] == g
                rows.append(dict(seed=seed, draw=draw, model=label, design=data.design(g),
                                 skill=observation.skill(y[idx], pred[idx]),
                                 spread=np.median(spread[idx]), z_rms=np.median(z_rms[idx])))
    return rows


def measure(root, out, cfg, device="cpu"):
    dest = Path(out)/"encoder"
    dest.mkdir(parents=True, exist_ok=True)
    models = load(out, cfg, device)
    scores = epochs.measure_models(root, dest, cfg, device, models, draws(cfg))
    rows = []
    for draw, seed in draws(cfg).items():
        (dest/draw).mkdir(exist_ok=True)
        test = data.read(root, cfg.profile, seed, "test")
        same_bias.grid(test, models, dest/draw, device)
        rows.extend(variation(dest, draw, cfg.train_seed))
    train.write_csv(dest/"designs.csv", rows)
    return scores


def histories(runs):
    logs = []
    for seed, path in runs.items():
        for label, arm in ARMS.items():
            for sign in "np":
                h = read_rows(path.parent/"wg1"/(arm+sign), "history.csv")
                for step, row in enumerate(h, 1):
                    logs.append(dict(seed=seed, model=label, polarity=sign, step=step,
                                     **{k: row[k] for k in ("phase", "epoch", "train_loss",
                                                            "val_loss", "val_conductance", "val_kl")}))
    return logs


def learning(logs):
    fig, axes = page("D16 × 2   /   encoder width",
                     "Both networks use a 4D latent, a 128 × 9 residual decoder and a conductance weight of 1.",
                     "Median and range over seeds. Dotted lines mark Adam restarts.")
    metrics = (("val_loss", "Validation loss"), ("val_conductance", "Conductance"),
               ("val_kl", "KL divergence"))
    for row, sign in enumerate("np"):
        for ax, (key, title) in zip(axes[row], metrics):
            heading(ax, f"{sign.upper()}MOS   /   {title}")
            for arm, label, color in zip(ARMS, LABELS, plots.COLORS):
                rows = [r for r in logs if r["model"] == arm and r["polarity"] == sign]
                if arm == "E0":
                    for phase in epochs.PHASES[1:]:
                        start = next(r["step"] for r in rows if r["phase"] == phase)
                        ax.axvline(start-.5, color=plots.SUB, linestyle=":", lw=1.)
                y = np.array([[float(r[key]) for r in rows if r["seed"] == seed]
                              for seed in sorted({r["seed"] for r in rows})])
                x = np.arange(1, y.shape[1]+1)
                ax.fill_between(x, y.min(axis=0), y.max(axis=0), color=color, alpha=.12)
                ax.semilogy(x, np.median(y, axis=0), label=label, color=color, lw=1.5)
            ax.set_xlabel("Epoch")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper right",
               bbox_to_anchor=(.97, .865), ncol=2, frameon=False)
    return fig


def export(paths, dest):
    runs, raw, summary = plots.aggregate([Path(p)/"encoder" for p in paths], ARMS)
    logs = histories(runs)
    designs, stats = [], []
    for seed, path in runs.items():
        rows = read_rows(path, "designs.csv")
        designs.extend(rows)
        for draw in sorted({r["draw"] for r in rows}):
            for label in ARMS:
                part = [r for r in rows if r["draw"] == draw and r["model"] == label]
                if len({r["design"] for r in part}) != len(data.DESIGNS) or len(part) != len(data.DESIGNS):
                    raise ValueError("Missing or duplicate designs")
                stats.append(dict(seed=seed, draw=draw, model=label,
                                  **{k: np.median([float(r[k]) for r in part])
                                     for k in ("skill", "spread", "z_rms")}))
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for name, rows in (("loss", logs), ("seeds", raw), ("summary", summary),
                       ("designs", designs), ("variation", stats)):
        train.write_csv(dest/(name+".csv"), rows)
    with PdfPages(dest/"report.pdf") as pdf:
        def save(fig, name):
            pdf.savefig(fig)
            fig.savefig(dest/(name+".png"), dpi=140)
            plt.close(fig)

        save(learning(logs), "loss")
        for draw in ("original", "unseen"):
            for group, name in ((1, "nmos"), (5, "pmos")):
                save(plots.transfer(runs, group, draw, arms=ARMS, labels=LABELS), f"{draw}-{name}")
    return summary


def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--profile", choices=data.SIZES, default="pilot")
    p.add_argument("--seeds", type=int, nargs="+", default=[17])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        p.error("Use distinct training seeds")
    torch.set_num_threads(1)
    root = args.root/"data"
    prepare(root, preset(args.profile))
    paths = []
    for seed in args.seeds:
        cfg = preset(args.profile, seed)
        out = args.root/cfg.profile/f"s{seed}"

        def update(arm, sign, rows):
            if len(rows) % 10 == 0:
                print(seed, arm, sign, len(rows), rows[-1]["val_conductance"], flush=True)

        fit(root, out, cfg, args.device, update)
        measure(root, out, cfg, args.device)
        paths.append(out)
    dest = args.root/args.profile/"encoder-report"
    export(paths, dest)
    print((dest/"summary.csv").read_text())


if __name__ == "__main__":
    main()
