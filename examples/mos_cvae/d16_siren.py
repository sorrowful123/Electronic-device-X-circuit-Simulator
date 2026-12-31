"""D16 with monotonicity: isolate the tune schedule, then the sinusoidal decoder."""
from functools import partial
import math
from pathlib import Path

import torch

from . import d16_encoder as enc, d16_l2 as paired, data, device_batch as batch, observation, train
from .d16_l2 import folder, plan

ARMS = ("mono", "long", "siren")
LABELS = ("Tanh 20", "Tanh 60", "SIREN 60")


def spec(cfg, width, arm, sign):
    if width not in enc.ARMS or arm not in ARMS:
        raise ValueError("Unknown D16 variant")
    base = batch.spec(cfg, enc.ARMS[width], sign)
    if arm == "mono":
        return base
    extra = 2*base["config"]["tune"]
    config = dict(base["config"], extra_tune=extra, final_epochs=base["extension"])
    config["tune"] += extra
    settings = dict(base, config=config, variant=arm, extra_seed_offset=paired.EXTRA_OFFSET)
    if arm == "siren":
        # The squared drain input spans 0..10.89. Limit the initial frequency
        # for this unscaled coordinate and retain the original residual skips.
        settings["siren_omega"] = [3.] + [1.]*8
    return settings


@torch.no_grad()
def initial(settings):
    net = batch._initial(settings)
    if "siren_omega" in settings:
        layers = net.decoder.layers
        omega = settings["siren_omega"]
        net.decoder.siren_omega = layers[0].weight.new_tensor(omega)
        for k, layer in enumerate(layers[:-1]):
            n = layer.in_features
            limit = 1/n if k == 0 else math.sqrt(6/n)/omega[k]
            # Rescale the *same* Xavier draws to the SIREN uniform bounds.
            layer.weight.mul_(limit / math.sqrt(6/(n + layer.out_features)))
    return net


def fit_one(root, out, cfg, width, arm, sign, device="cpu", callback=None):
    settings = spec(cfg, width, arm, sign)
    if arm == "mono":
        return batch.fit_one(root, Path(out)/"wg1", cfg, enc.ARMS[width], sign, device, callback)
    dest = folder(out, width, arm, sign)
    paired._open(dest, settings)
    params = train.TuneConfig(**settings["config"])
    tr, bank, scales, val = batch._training_data(root, cfg, sign, device)
    draws = plan(cfg, width, sign, params, len(tr["c"]), tr["v"].shape[1]-data.N_OBS)
    sample = partial(batch.epoch_rows, cfg=params, bank=bank, plan=draws, same=False)
    net = initial(settings).to(device)
    history = []
    for phase in ("base", "tune", "final"):
        path, conf = dest, params
        if phase == "base" and arm == "long":
            # Resume the original tanh base, not its short tune or final phase.
            path = folder(out, width, "mono", sign)
            short = spec(cfg, width, "mono", sign)
            paired._open(path, short)
            conf = train.Config(**short["config"])
        net = train.fit_phase(phase, net, tr, val, scales, conf, path, history, callback,
                              epoch_data=sample, mono=settings["mono"],
                              extension=settings["extension"] if phase == "final" else 0)
    return history


def load(out, cfg, width, arm, device="cpu"):
    dest = folder(out, width, arm, 1).parent
    pair, scales = observation._load_pair(dest, device, enc.ARMS[width], "E",
                                          partial(spec, cfg, width, arm))
    for sign, model in ((1, pair.n), (-1, pair.p)):
        omega = model.decoder.siren_omega
        expected = spec(cfg, width, arm, sign).get("siren_omega")
        if (None if omega is None else omega.tolist()) != expected:
            raise ValueError(f"Wrong decoder activation at {dest}")
    return pair, scales


def draws(cfg):
    fresh = {"smoke": 20270330, "pilot": 20270331, "full": 20270401}[cfg.profile]
    return dict(original=batch.test_seed(cfg), repeat=paired.draws(cfg)["fresh"], fresh=fresh)


def prepare(root, cfg, progress=print):
    if cfg.seed in draws(cfg).values():
        raise ValueError("Keep evaluation cards separate")
    batch.prepare(root, cfg, progress)
    for name in ("repeat", "fresh"):
        data.generate(root, cfg.profile, draws(cfg)[name], progress, splits=("test",))


def fit(root, out, cfg, device="cpu", callback=None, widths=("E0", "E2")):
    for width in widths:
        for arm in ARMS:
            for sign in (1, -1):
                update = partial(callback, width, arm, sign) if callback else None
                fit_one(root, out, cfg, width, arm, sign, device, update)


def measure(root, out, cfg, width, device="cpu"):
    models = {arm: load(out, cfg, width, arm, device) for arm in ARMS}
    return paired._measure(root, out, cfg, width, device, models, draws(cfg))


def dc(root, out, cfg, draw, index, widths=("E0", "E2"), arms=ARMS):
    return paired._dc(root, out, cfg, draw, index, widths, arms, draws(cfg)[draw], load)


def learning(logs, width):
    return paired._learning(logs, width, ARMS, LABELS, "D16   /   Tanh and sinusoidal decoders",
                            "All objectives include monotonicity. Colors distinguish activation and tune duration.",
                            "train_loss", "val_loss")


def export(paths, dest, widths=("E0", "E2")):
    return paired._export(paths, dest, widths, ARMS, LABELS, learning)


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
    dest = args.root/args.profile/"siren-report"
    export(paths, dest)
    if args.dc:
        train.write_csv(dest/"dc_trials.csv", trials)
    print((dest/"summary.csv").read_text())


if __name__ == "__main__":
    main()
