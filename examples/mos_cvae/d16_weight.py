"""D16 × 2 with conductance weight 1, paired with the original 0.25 control."""
from dataclasses import replace
from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import torch

from . import d16_epoch_plots as plots, d16_epochs as epochs, data, device_batch as batch
from . import observation, train
from .batch_bias_plots import page
from .report import read_rows
from .same_bias_plots import heading

WEIGHTS = {"wg025": .25, "wg1": 1.}
LABELS = ("D16 × 2   wg = 0.25", "D16 × 2   wg = 1")


def draws(cfg):
    unseen = {"smoke": 20270303, "pilot": 20270301, "full": 20270302}[cfg.profile]
    return dict(epochs.draws(cfg), unseen=unseen)


def prepare(root, cfg, progress=print):
    if cfg.seed in draws(cfg).values():
        raise ValueError("Use separate test cards")
    epochs.prepare(root, cfg, progress)
    data.generate(root, cfg.profile, draws(cfg)["unseen"], progress, splits=("test",))


def cases(out, cfg):
    """Reuse existing D16 × 2 checkpoints. Keep new weights and scores separate."""
    for label, wg in WEIGHTS.items():
        folder = Path(out) if label == "wg025" else Path(out)/label
        yield label, folder, replace(cfg, wg=wg)


def fit(root, out, cfg, device="cpu", callback=None):
    for label, folder, settings in cases(out, cfg):
        for sign in (1, -1):
            update = partial(callback, label, sign) if callback else None
            batch.fit_one(root, folder, settings, batch.LONG, sign, device, update)


def load(out, cfg, device="cpu"):
    return {label: observation._load_pair(folder, device, batch.LONG, "E",
                                           partial(batch.spec, settings, batch.LONG))
            for label, folder, settings in cases(out, cfg)}


def measure(root, out, cfg, device="cpu"):
    models = load(out, cfg, device)
    return epochs.measure_models(root, Path(out)/"wg1", replace(cfg, wg=1.), device,
                                 models, draws(cfg))


def histories(runs):
    """Re-score both objectives at wg = 0.25 for comparison only."""
    result = []
    for seed, folder in runs.items():
        for label, weight in WEIGHTS.items():
            parent = folder.parent if label == "wg025" else folder
            for suffix in "np":
                rows = read_rows(parent/(batch.LONG+suffix), "history.csv")
                for step, r in enumerate(rows, 1):
                    g = float(r["val_conductance"])
                    result.append(dict(seed=seed, model=label, polarity=suffix, step=step,
                                       phase=r["phase"], epoch=r["epoch"], wg=weight,
                                       train_loss=r["train_loss"], val_loss=r["val_loss"],
                                       train_conductance=r["train_conductance"], val_conductance=g,
                                       val_at_025=float(r["val_loss"])+(.25-weight)*g))
    return result


def learning(logs):
    fig, axes = page("D16 × 2   /   conductance weight",
                     "Unweighted conductance terms. The last column uses the original 0.25 objective for both runs.",
                     "Median and range over seeds. Dotted lines mark Adam restarts.")
    metrics = (("train_conductance", "Training conductance"),
               ("val_conductance", "Validation conductance"),
               ("val_at_025", "Validation total at wg = 0.25"))
    for row, suffix in enumerate("np"):
        for ax, (key, title) in zip(axes[row], metrics):
            heading(ax, f"{suffix.upper()}MOS   /   {title}")
            for arm, label, color in zip(WEIGHTS, LABELS, plots.COLORS):
                rows = [r for r in logs if r["polarity"] == suffix and r["model"] == arm]
                if arm == "wg025":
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
    runs, raw, summary = plots.aggregate([Path(p)/"wg1" for p in paths], WEIGHTS)
    logs = histories(runs)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for name, rows in (("loss", logs), ("seeds", raw), ("summary", summary)):
        train.write_csv(dest/(name+".csv"), rows)
    with PdfPages(dest/"report.pdf") as pdf:
        def save(fig, name):
            pdf.savefig(fig)
            fig.savefig(dest/(name+".png"), dpi=140)
            plt.close(fig)

        save(learning(logs), "loss")
        for draw in ("original", "unseen"):
            for group, name in ((1, "nmos"), (5, "pmos")):
                save(plots.transfer(runs, group, draw, arms=WEIGHTS, labels=LABELS), f"{draw}-{name}")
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
    prepare(root, batch.preset(args.profile))
    paths = []
    for seed in args.seeds:
        cfg = batch.preset(args.profile, seed)
        out = args.root/cfg.profile/f"s{seed}"

        def update(arm, sign, rows):
            if len(rows) % 10 == 0:
                print(seed, arm, sign, len(rows), rows[-1]["val_conductance"], flush=True)

        fit(root, out, cfg, args.device, update)
        measure(root, out, cfg, args.device)
        paths.append(out)
    dest = args.root/args.profile/"weight-report"
    export(paths, dest)
    print((dest/"summary.csv").read_text())


if __name__ == "__main__":
    main()
