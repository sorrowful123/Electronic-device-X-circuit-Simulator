"""Paired G1–G6 experiments on the same intrinsic V1.1 training cards as model C."""
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np
import torch

from . import data, model, study, train

ARMS = {f"G{i+1}": (depth, i >= 3) for i, depth in enumerate((5, 7, 9, 5, 7, 9))}
EXTRA = {"smoke": 1, "pilot": 30, "full": 30}
HOLDOUT = 20261231


def preset(profile, seed=17):
    return replace(study.preset(profile, seed), width=128)


def initial(arm, polarity, seed):
    """Replicate the earlier width comparison, including its common encoder."""
    layers, residual = ARMS[arm]
    torch.manual_seed(seed)
    encoder = model.CVAE((64,)*3, polarity).encoder
    torch.manual_seed(seed)
    net = model.CVAE((128,)*layers, polarity, residual=residual)
    net.encoder.load_state_dict(encoder.state_dict())
    return net


def _spec(cfg, arm, polarity):
    return dict(config=asdict(cfg), arm=arm, polarity=polarity, layers=ARMS[arm][0],
                residual=ARMS[arm][1], mono=study.WEIGHT, extension=EXTRA[cfg.profile],
                data_version=data.DATA_VERSION)


def _config(cfg, polarity):
    return replace(cfg, batch=cfg.batch//2, train_seed=cfg.train_seed + (10000 if polarity < 0 else 0))


def fit_one(root, out, cfg, arm, polarity, device="cpu", callback=None):
    """A worker owns its checkpoints. No calls here access test or prior devices."""
    if polarity not in (1, -1) or cfg.width != 128 or cfg.batch % 2:
        raise ValueError("Use polarity ±1, width 128 and an even combined batch size")
    cfg = _config(cfg, polarity)
    dest = Path(out)/(arm + ("n" if polarity > 0 else "p"))
    dest.mkdir(exist_ok=True, parents=True)
    spec = _spec(cfg, arm, polarity)
    path = dest/"spec.json"
    if path.exists() and json.loads(path.read_text()) != spec:
        raise ValueError(f"Choose a new run directory. Different settings in {path}")
    train.write_json(path, spec)
    tr = study._partition(data.read(root, cfg.profile, cfg.seed, "train"), polarity, device)
    scales = model.fit_scales(tr)
    tr["x"] = model.observations(tr, scales)
    val = study._partition(data.read(root, cfg.profile, cfg.seed, "val"), polarity, device, scales)
    net = initial(arm, polarity, cfg.train_seed).to(device)
    history = []
    for phase in ("base", "tune", "final"):
        net = train.fit_phase(phase, net, tr, val, scales, cfg, dest, history, callback,
                              mono=study.WEIGHT, extension=spec["extension"] if phase == "final" else 0)
    train.write_csv(dest/"history.csv", history)
    return history


def test_seed(cfg):
    # Keep future full runs independent from exploration on smoke and pilot cards.
    return HOLDOUT + {"smoke": 0, "pilot": 0, "full": 1}[cfg.profile]


def prepare(root, cfg, progress=print):
    if cfg.seed == test_seed(cfg):
        raise ValueError("Reserve a separate data seed for evaluation")
    data.generate(root, cfg.profile, cfg.seed, progress, splits=("train", "val"))
    data.generate(root, cfg.profile, test_seed(cfg), progress, splits=("test", "prior"))


def fit(root, out, cfg, device="cpu", callback=None):
    """Run sequentially on Colab. The independent fits also support CPU workers."""
    for i in (1, 2, 3):
        for sign in (1, -1):
            for arm in (f"G{i}", f"G{i+3}"):
                def report(rows):
                    if callback:
                        callback(arm, sign, rows)
                fit_one(root, out, cfg, arm, sign, device, report)


def load(out, cfg, device="cpu"):
    """Match checkpoints to their training configuration before touching test data."""
    networks = {}
    for arm, (layers, residual) in ARMS.items():
        nets, scales = [], []
        for sign, suffix in ((1, "n"), (-1, "p")):
            src = Path(out)/(arm+suffix)
            if json.loads((src/"spec.json").read_text()) != _spec(_config(cfg, sign), arm, sign):
                raise ValueError(f"Incompatible experiment at {src}")
            state = torch.load(src/"final-resume.pt", map_location="cpu", weights_only=True)
            if state["epoch"] != EXTRA[cfg.profile]:
                raise ValueError(f"Unfinished training at {src}")
            net, scale = train.load_model(src/"final.pt", device)
            if net.decoder.residual != residual or net.decoder.widths != (128,)*layers:
                raise ValueError(f"Incompatible decoder at {src}")
            nets.append(net)
            scales.append(scale)
        networks[arm] = study.Pair(*nets), {k: torch.cat([s[k] for s in scales])
                                           for k in ("mean", "std")}
    return networks


def measure(root, out, cfg, device="cpu", *, points=33):
    """One new holdout, one identical pair for DC, no checkpoint selection here."""
    from . import evaluate, report, circuit
    if cfg.seed == test_seed(cfg):
        raise ValueError("Training and evaluation share a seed")
    folder = Path(out)
    networks = load(folder, cfg, device)
    held = replace(cfg, seed=test_seed(cfg))
    metrics = evaluate.evaluate(root, folder, device, cfg=held, models=networks)
    if torch.device(device).type != "cpu":
        networks = load(folder, cfg, "cpu")
    circuit.inverter_check(root, folder, points, settings=asdict(held), networks=networks)
    report.summarize(folder)
    train.write_json(folder/"depth.json", dict(train=asdict(cfg), holdout=held.seed,
                     data_version=data.DATA_VERSION, weight=study.WEIGHT,
                     extra=EXTRA[cfg.profile], points=points, torch=str(torch.__version__),
                     numpy=np.__version__, evaluation_device=str(device)))
    return metrics


def main():
    import argparse
    from . import depth_plots
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--profile", choices=data.SIZES, default="pilot")
    parser.add_argument("--seeds", type=int, nargs="+", default=[17])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Do not repeat training seeds")
    torch.set_num_threads(1)
    root = args.root/"data"
    prepare(root, preset(args.profile))
    runs = []

    def update(arm, sign, rows):
        if len(rows) == 1 or len(rows) % 10 == 0:
            print(arm, "N" if sign > 0 else "P", len(rows), rows[-1]["val_loss"], flush=True)

    for seed in args.seeds:
        cfg = preset(args.profile, seed)
        dest = args.root/args.profile/f"s{seed}"
        fit(root, dest, cfg, args.device, update)
        measure(root, dest, cfg, args.device)
        runs.append(dest)
    output = args.root/args.profile/"report"
    depth_plots.export(runs, output)
    print((output/"summary.csv").read_text())


if __name__ == "__main__":
    main()
