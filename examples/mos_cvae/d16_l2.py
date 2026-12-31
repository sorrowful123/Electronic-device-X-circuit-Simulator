"""Paired removal of mono, weight regularization and a longer D16 tune phase."""
from dataclasses import asdict, replace
from functools import partial
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import torch

from . import circuit, d16_encoder as enc, d16_epochs as epochs, d16_epoch_plots as plots
from . import data, depth, device_batch as batch, observation, report, same_bias, study, train
from .batch_bias_plots import page
from .same_bias_plots import heading

LAMBDA = 5e-5
EXTRA_OFFSET = 4000000
ARMS = ("mono", "free", "l2", "long")


def spec(cfg, width, arm, sign):
    if arm not in ARMS or width not in enc.ARMS:
        raise ValueError("Unknown D16 variant")
    base = batch.spec(cfg, enc.ARMS[width], sign)
    if arm == "mono":
        return base
    extra = 2*base["config"]["tune"] if arm == "long" else 0
    config = dict(base["config"], extra_tune=extra, final_epochs=base["extension"],
                  l2=0. if arm == "free" else LAMBDA)
    config["tune"] += extra
    return dict(base, config=config, mono=0., penalty="linear_weights_norm",
                extra_seed_offset=EXTRA_OFFSET, variant=arm)


def plan(cfg, width, sign, params, n, queries):
    original = depth._config(cfg, sign)
    shared = batch._training_plan(original, enc.ARMS[width], n, queries)
    if not params.extra_tune:
        return shared
    extra = replace(original, train_seed=original.train_seed + EXTRA_OFFSET)
    count = params.extra_tune * (n//batch.BATCH)
    additional = batch.schedule(extra, n, queries, single=True)
    if len(additional) < count:
        raise ValueError("Insufficient D16 tune samples")
    return np.concatenate((shared, additional[:count]))


def folder(out, width, arm, sign):
    return Path(out)/("wg1" if arm == "mono" else arm)/(enc.ARMS[width]+("n" if sign == 1 else "p"))


def _open(path, settings):
    path.mkdir(parents=True, exist_ok=True)
    f = path/"spec.json"
    if f.exists() and json.loads(f.read_text()) != settings:
        raise ValueError(f"Incompatible run in {path}")
    train.write_json(f, settings)


def fit_one(root, out, cfg, width, arm, sign, device="cpu", callback=None):
    settings = spec(cfg, width, arm, sign)
    if arm == "mono":
        return batch.fit_one(root, Path(out)/"wg1", cfg, enc.ARMS[width], sign, device, callback)
    dest = folder(out, width, arm, sign)
    _open(dest, settings)
    params = train.RegularizedConfig(**settings["config"])
    tr, bank, scales, val = batch._training_data(root, cfg, sign, device)
    draws = plan(cfg, width, sign, params, len(tr["c"]), tr["v"].shape[1]-data.N_OBS)
    sample = partial(batch.epoch_rows, cfg=params, bank=bank, plan=draws, same=False)
    # The two L2 schedules share the exact same base checkpoint. Train each
    # width/polarity serially, with independent tune and final optimizers.
    base = dest
    init = params
    if arm in ("long", "l2"):
        base = folder(out, width, "shared", sign)
        common = spec(cfg, width, "l2", sign)
        _open(base, common)
        init = train.RegularizedConfig(**common["config"])
    net = batch._initial(settings).to(device)
    history = []
    for phase in ("base", "tune", "final"):
        net = train.fit_phase(phase, net, tr, val, scales, init if phase == "base" else params,
                              base if phase == "base" else dest, history, callback,
                              epoch_data=sample, mono=0.,
                              extension=settings["extension"] if phase == "final" else 0)
    return history


def load(out, cfg, width, arm, device="cpu"):
    settings = partial(spec, cfg, width, arm)
    dest = folder(out, width, arm, 1).parent
    return observation._load_pair(dest, device, enc.ARMS[width], "E", settings)


def draws(cfg):
    fresh = {"smoke": 20270320, "pilot": 20270321, "full": 20270322}[cfg.profile]
    previous = enc.draws(cfg)
    return dict(original=previous["original"], repeat=previous["unseen"], fresh=fresh)


def prepare(root, cfg, progress=print):
    if cfg.seed in draws(cfg).values():
        raise ValueError("Keep evaluation cards separate")
    enc.prepare(root, cfg, progress)
    data.generate(root, cfg.profile, draws(cfg)["fresh"], progress, splits=("test",))


def fit(root, out, cfg, device="cpu", callback=None, widths=("E0", "E2")):
    for width in widths:
        for arm in ARMS:
            for sign in (1, -1):
                update = partial(callback, width, arm, sign) if callback else None
                fit_one(root, out, cfg, width, arm, sign, device, update)


def _prior(models, cfg, device):
    """One shared, independent standard-normal draw per synthetic device.

    Sweep the same biases with z held constant. Only the sign is supervised
    by the former mono prior, so no per-device current targets are assumed.
    """
    rng = torch.Generator().manual_seed(20270322)
    count = 32
    geom = np.repeat([data.conditions(g) for g in range(len(data.DESIGNS))], count, axis=0)
    c = torch.as_tensor(geom, dtype=torch.float64, device=device)
    z = torch.randn(len(c), 4, generator=rng, dtype=c.dtype).to(device)
    sweep = data.sweeps(data.SIZES[cfg.profile][-1])
    bias = np.column_stack((sweep[:, :2], -sweep[:, 2], np.zeros(len(sweep))))
    v = c[:, :1, None]*c.new_tensor(bias)
    t = torch.full_like(v[..., :1], data.T0)
    for arm, (pair, _) in models.items():
        x = v.detach().requires_grad_(True)
        current = pair.decoder(z, c, x, t)[0]
        gds = torch.autograd.grad(current.sum(), x)[0][..., 1]
        if not torch.isfinite(gds).all():
            raise ArithmeticError("Non-finite prior derivative")
        yield dict(seed=cfg.train_seed, model=arm, points=gds.numel(),
                   negative=int((gds < -1e-11).sum()), min_uS=float(gds.min())*1e6)


def measure(root, out, cfg, width, device="cpu"):
    models = {arm: load(out, cfg, width, arm, device) for arm in ARMS}
    return _measure(root, out, cfg, width, device, models, draws(cfg))


def _measure(root, out, cfg, width, device, models, test_draws):
    dest = Path(out)/"eval"/width
    dest.mkdir(parents=True, exist_ok=True)
    scores = epochs.measure_models(root, dest, cfg, device, models, test_draws)
    rows = []
    for draw, seed in test_draws.items():
        test = data.read(root, cfg.profile, seed, "test")
        (dest/draw).mkdir(exist_ok=True)
        same_bias.grid(test, models, dest/draw, device)
        rows.extend(enc._variation(dest, draw, cfg.train_seed, tuple(models)))
    train.write_csv(dest/"designs.csv", rows)
    train.write_csv(dest/"prior.csv", list(_prior(models, cfg, device)))
    return scores


def dc(root, out, cfg, draw, index, widths=("E0", "E2"), arms=ARMS):
    """Run one 33-point DC sweep per pairing using the unmodified local bench."""
    return _dc(root, out, cfg, draw, index, widths, arms, draws(cfg)[draw], load)


def _dc(root, out, cfg, draw, index, widths, arms, seed, loader):
    cards = data.read(root, cfg.profile, seed, "test")
    nets = {}
    for arm in arms:
        for width in widths:
            nets[f"{width}-{arm}"] = loader(out, cfg, width, arm)
        if set(widths) == set(enc.ARMS):
            e0, sc = nets[f"E0-{arm}"]
            e2, sc2 = nets[f"E2-{arm}"]
            if not all(torch.equal(sc[k], sc2[k]) for k in ("mean", "std")):
                raise ValueError("Incompatible input scaling")
            nets[f"N2P0-{arm}"] = study.Pair(e2.n, e0.p), sc
    dest = Path(out)/"dc"/draw/"-".join(arms)/str(index)
    dest.mkdir(parents=True, exist_ok=True)
    circuit.inverter_check(root, dest, 33, settings=asdict(cfg), networks=nets,
                           test_data=cards, pair_index=index)
    rows = [dict(seed=cfg.train_seed, draw=draw, pair=index, **r) for r in report.dc_trials(dest)]
    train.write_csv(dest/"trials.csv", rows)
    return rows


def _logs(paths, width, arms=ARMS):
    rows, stages = [], []
    for seed, path in paths.items():
        for arm in arms:
            for sign, kind in ((1, "n"), (-1, "p")):
                dest = folder(path.parent.parent, width, arm, sign)
                settings = json.loads((dest/"spec.json").read_text())
                cfg = settings["config"]
                h = report.read_rows(dest, "history.csv")
                lengths = (cfg["epochs"], cfg["tune"], settings["extension"])
                expected = [(phase, k+1) for phase, n in zip(epochs.PHASES, lengths) for k in range(n)]
                if [(r["phase"], int(r["epoch"])) for r in h] != expected:
                    raise ValueError(f"Incomplete history at {dest}")
                common = dict(width=width, seed=seed, model=arm, polarity=kind)
                series = []
                for step, r in enumerate(h, 1):
                    # Recompute the same metric on each arm, including the historical
                    # control whose selected checkpoint still includes mono.
                    def fit_loss(prefix):
                        return sum(float(r[prefix+"_"+k])*w for k, w in (
                            ("linear", 1.), ("log", 1.), ("charge", 1.), ("conductance", cfg["wg"]),
                            ("capacitance", cfg["wc"]), ("kl", cfg["beta"] if prefix == "val"
                                                       else float(r["beta"]))))
                    series.append(dict(**common, step=step, phase=r["phase"], epoch=int(r["epoch"]),
                                       lr=r["lr"], train_loss=r["train_loss"], val_loss=r["val_loss"],
                                       train_common=fit_loss("train"), val_common=fit_loss("val"),
                                       val_conductance=r["val_conductance"], val_kl=r["val_kl"],
                                       val_norm=r.get("val_l2", "")))
                rows.extend(series)
                for phase in epochs.PHASES:
                    segment = [r for r in series if r["phase"] == phase]
                    best = min(segment, key=lambda r: float(r["val_loss"]))
                    stages.append(dict(**best, epochs=len(segment)))
    return rows, stages


LABELS = ("Mono", "Free", "L2", "L2 long")


def learning(logs, width):
    return _learning(logs, width, ARMS, LABELS, "D16 training without monotonicity loss",
                     "Comparable losses exclude both regularizers. The common objective includes KL and derivative supervision.",
                     "train_common", "val_common")


def _learning(logs, width, arms, labels, title, subtitle, train_key, val_key):
    fig, axes = page(f"{width}   /   {title}", subtitle,
                     "Lines show seed medians. Shading shows the range. Vertical lines mark the start of the tune and final phases.")
    for row, kind in enumerate("np"):
        for ax, (key, name) in zip(axes[row], ((train_key, "Training"), (val_key, "Validation"),
                                                ("val_conductance", "Conductance validation"))):
            heading(ax, f"{kind.upper()}MOS   /   {name}")
            for arm, label, color in zip(arms, labels, (*plots.COLORS, "#932C78")):
                rows = [r for r in logs if r["polarity"] == kind and r["model"] == arm]
                if arm in ("mono", "long"):
                    for phase in (("tune", "final") if arm == "mono" else ("final",)):
                        start = next(r["step"] for r in rows if r["phase"] == phase)
                        ax.axvline(start-.5, lw=1, ls=":", color=color)
                y = np.array([[float(r[key]) for r in rows if r["seed"] == seed]
                              for seed in sorted({r["seed"] for r in rows})])
                x = np.arange(1, y.shape[1]+1)
                ax.fill_between(x, y.min(0), y.max(0), color=color, alpha=.1)
                ax.semilogy(x, np.median(y, 0), color=color, label=label, lw=1.55)
            ax.set_xlabel("Epoch")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper right",
               bbox_to_anchor=(.97, .865), ncol=4, frameon=False)
    return fig


def export(paths, dest, widths=("E0", "E2")):
    return _export(paths, dest, widths, ARMS, LABELS, learning)


def _export(paths, dest, widths, arms, labels, learning_plot):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    tables = {k: [] for k in ("loss", "stages", "seeds", "summary", "variation", "designs", "prior")}
    figures = {}
    for width in widths:
        runs, raw, summary = plots.aggregate([Path(p)/"eval"/width for p in paths], arms)
        figures[width] = runs
        logs, stages = _logs(runs, width, arms)
        tables["loss"].extend(logs)
        tables["stages"].extend(stages)
        for name, items in (("seeds", raw), ("summary", summary)):
            tables[name].extend(dict(width=width, **r) for r in items)
        for seed, path in runs.items():
            for name in ("designs", "prior"):
                tables[name].extend(dict(width=width, **r) for r in report.read_rows(path, name+".csv"))
            rows = report.read_rows(path, "designs.csv")
            for draw in sorted({r["draw"] for r in rows}):
                for arm in arms:
                    part = [r for r in rows if r["draw"] == draw and r["model"] == arm]
                    if len(part) != len(data.DESIGNS) or len({r["design"] for r in part}) != len(part):
                        raise ValueError("Missing or duplicate designs")
                    stats = {key: np.median([float(r[key]) for r in part])
                             for key in ("skill", "spread", "z_rms")}
                    tables["variation"].append(dict(width=width, seed=seed, draw=draw, model=arm, **stats))
    for name, rows in tables.items():
        train.write_csv(dest/(name+".csv"), rows)
    with PdfPages(dest/"report.pdf") as pdf:
        def save(fig, name):
            pdf.savefig(fig)
            fig.savefig(dest/(name+".png"), dpi=140)
            plt.close(fig)

        for width, runs in figures.items():
            save(learning_plot([r for r in tables["loss"] if r["width"] == width], width), width+"-loss")
            for group, name in ((1, "nmos"), (5, "pmos")):
                fig = plots.transfer(runs, group, "fresh", arms=arms, labels=labels)
                fig.texts[0].set_text(width+"   /   "+fig.texts[0].get_text())
                save(fig, width+"-"+name)
    return tables["summary"]


def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--profile", choices=data.SIZES, default="pilot")
    p.add_argument("--seeds", type=int, nargs="+", default=[17])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dc", action="store_true", help="Also run the two inverter DC sweeps on CPU")
    args = p.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        p.error("Use distinct training seeds")
    torch.set_num_threads(1)
    root = args.root/"data"
    prepare(root, enc.preset(args.profile))
    paths, trials = [], []
    for seed in args.seeds:
        cfg = enc.preset(args.profile, seed)
        out = args.root/cfg.profile/f"s{seed}"

        def update(width, arm, sign, rows):
            if len(rows) % 10 == 0:
                print(seed, width, arm, sign, len(rows), rows[-1]["val_conductance"], flush=True)

        fit(root, out, cfg, args.device, update)
        for width in enc.ARMS:
            measure(root, out, cfg, width, args.device)
        if args.dc:
            for draw in ("original", "fresh"):
                for index in range(min(data.SIZES[cfg.profile][2], 8)):
                    trials.extend(dc(root, out, cfg, draw, index))
        paths.append(out)
    dest = args.root/args.profile/"l2-report"
    export(paths, dest)
    if args.dc:
        train.write_csv(dest/"dc_trials.csv", trials)
    print((dest/"summary.csv").read_text())


if __name__ == "__main__":
    main()
