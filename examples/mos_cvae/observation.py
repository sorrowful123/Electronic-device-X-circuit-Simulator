"""Compare single and multi-point observation encoders on intrinsic V1.1."""
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np
import torch

from . import data, depth, model, study, train
from .model import ANCHOR

HOLDOUT = 20270103
BUDGET = 16
ARMS = tuple(model.OBS_WIDTH)
SINGLE = ("A", "B", "E")


def initial(arm, sign, seed):
    torch.manual_seed(seed)
    net = model.CVAE((128,)*9, sign, residual=True, protocol=arm)
    # Input widths change the RNG stream. Give every decoder an identical start.
    torch.manual_seed(seed + 600000)
    for layer in net.decoder.layers:
        torch.nn.init.xavier_uniform_(layer.weight)
    return net


def queries(batch, scales, seed):
    """Use a random observation for A/B/E. Only non-observation labels go to the loss."""
    n, points = batch["v"].shape[:2]
    rng = torch.Generator().manual_seed(seed + 500000)
    device = batch["v"].device
    anchor = torch.randint(data.N_OBS, (n,), generator=rng).to(device)
    selected = torch.rand(n, points-data.N_OBS, generator=rng).argsort()[:, :BUDGET]
    idx = selected.to(device) + data.N_OBS
    rows = torch.arange(n, device=device)[:, None]
    return dict(c=batch["c"], x=model.observations(batch, scales, anchor),
                **{k: batch[k][rows, idx] for k in ("v", "temp", "y", "j")})


def spec(cfg, arm, sign):
    return dict(config=asdict(depth._config(cfg, sign)), arm=arm, polarity=sign,
                mono=study.WEIGHT, extension=depth.EXTRA[cfg.profile], anchor=ANCHOR,
                budget=BUDGET, data_version=data.DATA_VERSION, version=1)


def fit_one(root, out, cfg, arm, sign, device="cpu", callback=None):
    if arm not in ARMS or sign not in (1, -1):
        raise ValueError("Choose an observation arm and polarity")
    return _fit_protocol(root, out, cfg, arm, sign, device, callback, arm,
                         spec(cfg, arm, sign), queries)


def _fit_protocol(root, out, cfg, arm, sign, device, callback, label, settings, sample):
    folder = Path(out)/(label + ("n" if sign == 1 else "p"))
    folder.mkdir(parents=True, exist_ok=True)
    cfg = depth._config(cfg, sign)
    path = folder/"spec.json"
    if path.exists() and json.loads(path.read_text()) != settings:
        raise ValueError(f"Incompatible run in {folder}")
    train.write_json(path, settings)
    tr = study._partition(data.read(root, cfg.profile, cfg.seed, "train"), sign, device)
    scales = dict(model.fit_scales(tr), protocol=arm)
    val = study._partition(data.read(root, cfg.profile, cfg.seed, "val"), sign, device, scales)
    net = initial(arm, sign, cfg.train_seed).to(device)
    history = []
    for phase in ("base", "tune", "final"):
        net = train.fit_phase(phase, net, tr, val, scales, cfg, folder, history, callback,
                              epoch_data=sample, mono=study.WEIGHT,
                              extension=settings["extension"] if phase == "final" else 0)
    return history


def test_seed(cfg):
    return HOLDOUT + (cfg.profile == "full")


def prepare(root, cfg, progress=print):
    if cfg.seed == test_seed(cfg):
        raise ValueError("Reserve a separate holdout")
    data.generate(root, cfg.profile, cfg.seed, progress, splits=("train", "val"))
    data.generate(root, cfg.profile, test_seed(cfg), progress, splits=("test", "prior"))


def fit(root, out, cfg, device="cpu", callback=None):
    for arm in (*ARMS, "G6"):
        for sign in (1, -1):
            trainer = depth.fit_one if arm == "G6" else fit_one

            def update(rows):
                if callback:
                    callback(arm, sign, rows)

            trainer(root, out, cfg, arm, sign, device, update)


def load(out, cfg, device="cpu"):
    """Check paired checkpoint metadata before opening any test card."""
    return {arm: _load_pair(out, device, arm, None if arm == "G6" else arm,
                            lambda sign: (depth._spec(depth._config(cfg, sign), arm, sign)
                                          if arm == "G6" else spec(cfg, arm, sign)))
            for arm in (*ARMS, "G6")}


def _load_pair(out, device, label, protocol, settings_for):
    pair, scales = [], []
    for sign, suffix in ((1, "n"), (-1, "p")):
        folder = Path(out)/(label + suffix)
        settings = settings_for(sign)
        if json.loads((folder/"spec.json").read_text()) != settings:
            raise ValueError(f"Wrong training settings at {folder}")
        state = torch.load(folder/"final-resume.pt", map_location="cpu", weights_only=True)
        if state["epoch"] != settings["extension"]:
            raise ValueError(f"Incomplete training at {folder}")
        net, scale = train.load_model(folder/"final.pt", device)
        if (net.protocol != protocol or scale.get("protocol") != protocol
                or net.decoder.widths != (128,)*9 or not net.decoder.residual
                or net.decoder.polarity != sign):
            raise ValueError(f"Wrong checkpoint at {folder}")
        pair.append(net)
        scales.append(scale)
    both = {k: torch.cat([s[k] for s in scales]) for k in ("mean", "std")}
    return study.Pair(*pair), dict(both, protocol=protocol)


def skill(truth, pred):
    """Fraction of within-design ID variation explained after centering each bias."""
    actual = truth - truth.mean(0)
    centered = pred - pred.mean(0)
    return 1. - np.sum((actual-centered)**2)/np.sum(actual**2)


@torch.no_grad()
def diagnostic(test, networks, out, device):
    """Switch single observations one at a time. Use no test labels for calibration."""
    batch = train.inputs(test, device)
    v, temp = (torch.as_tensor(test["curve_"+k], device=device) for k in ("v", "temp"))
    truth = test["curve_y"][:, :, 1]
    records = []
    for arm, (net, sc) in networks.items():
        for j in (range(data.N_OBS) if arm in SINGLE else [ANCHOR]):
            x = model.observations(batch, sc, j)
            z = net.encode(x, batch["c"])[0]
            pred = net.decoder(z, batch["c"], v, temp)[0].cpu().numpy()
            for g in range(len(data.DESIGNS)):
                idx = test["group"] == g
                a, b = truth[idx], pred[idx]
                err = np.sqrt(np.mean((a-b)**2, axis=1))/np.abs(a).max(1)
                records.append(dict(model=arm, design=data.design(g), anchor=j if arm in SINGLE else -1,
                                    skill=skill(a, b), nrmse=np.median(err)))
    train.write_csv(Path(out)/"anchors.csv", records)


def measure(root, out, cfg, device="cpu", *, points=33):
    from . import circuit, evaluate, report
    if cfg.seed == test_seed(cfg):
        raise ValueError("Training and evaluation share a seed")
    networks = load(out, cfg, device)
    held = replace(cfg, seed=test_seed(cfg))
    evaluate.evaluate(root, out, device, cfg=held, models=networks)
    cards = data.read(root, cfg.profile, held.seed, "test")
    diagnostic(cards, networks, out, device)
    if torch.device(device).type != "cpu":
        networks = load(out, cfg)
    circuit.inverter_check(root, out, points, settings=asdict(held), networks=networks,
                           test_data=cards)
    train.write_json(Path(out)/"observation.json", dict(train=asdict(cfg), holdout=held.seed,
                     data_version=data.DATA_VERSION, weight=study.WEIGHT, anchor=ANCHOR,
                     budget=BUDGET, extra=depth.EXTRA[cfg.profile], points=points,
                     torch=str(torch.__version__), numpy=np.__version__, device=str(device)))
    return report.summarize(out)


def main():
    import argparse
    from .observation_plots import export
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--profile", choices=data.SIZES, default="pilot")
    parser.add_argument("--seeds", type=int, nargs="+", default=[17])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Training seeds must be unique")
    torch.set_num_threads(1)
    root = args.root/"data"
    prepare(root, depth.preset(args.profile))
    paths = []

    def update(arm, sign, rows):
        if len(rows) == 1 or len(rows) % 10 == 0:
            print(arm, sign, len(rows), rows[-1]["val_loss"], flush=True)

    for seed in args.seeds:
        cfg = depth.preset(args.profile, seed)
        folder = args.root/args.profile/f"s{seed}"
        fit(root, folder, cfg, args.device, update)
        measure(root, folder, cfg, args.device)
        paths.append(folder)
    output = args.root/args.profile/"report"
    export(paths, output)
    print((output/"summary.csv").read_text())


if __name__ == "__main__":
    main()
