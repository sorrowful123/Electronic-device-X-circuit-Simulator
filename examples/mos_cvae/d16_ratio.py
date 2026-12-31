"""Paired CVAE conductance supervision with the round-13 E0 Tanh 60 schedule."""
import argparse
from functools import partial
from pathlib import Path

import torch

from . import d16_siren as old, data, observation, train
from .d16_encoder import preset

ARMS = ("long", "ratio", "rms", "unit")
SEEDS = (17, 18, 19)


def weights(arm, scale):
    """G, D, B order follows the Jacobian. The source derivative is dependent."""
    if arm == "ratio":
        return scale.new_tensor([8., 25., 1.])
    if arm == "unit":
        return weights("ratio", scale)/34.
    if arm == "rms":
        return 25.*(scale[:3]/scale[1]).square()
    raise ValueError(arm)


def path(out, arm, sign):
    return old.folder(out, "E0", arm, sign)


def spec(cfg, arm, sign):
    if arm not in ARMS:
        raise ValueError(arm)
    base = old.spec(cfg, "E0", "long", sign)
    if arm == "long":
        return base
    return dict(base, variant=arm, conductance="GDB-sum-v1")


def fit_one(root, out, cfg, arm, sign, device="cpu", callback=None):
    settings = spec(cfg, arm, sign)
    dest = path(out, arm, sign)
    if arm == "long":
        return old.fit_one(root, out, cfg, "E0", "long", sign, device, callback)
    old.paired._open(dest, settings)
    params = train.TuneConfig(**settings["config"])
    tr, bank, scales, val = old.batch._training_data(root, cfg, sign, device)
    scales["g_weights"] = weights(arm, scales["g"])
    draws = old.plan(cfg, "E0", sign, params, len(tr["c"]), tr["v"].shape[1]-data.N_OBS)
    sample = partial(old.batch.epoch_rows, cfg=params, bank=bank, plan=draws, same=False)
    net = old.initial(settings).to(device)
    history = []
    for phase in ("base", "tune", "final"):
        net = train.fit_phase(phase, net, tr, val, scales, params, dest, history, callback,
                              epoch_data=sample, mono=settings["mono"],
                              extension=settings["extension"] if phase == "final" else 0)
    return history


def load(out, cfg, arm, device="cpu"):
    for sign in (1, -1):
        _, scale = train.load_model(path(out, arm, sign)/"final.pt")
        if arm == "long":
            if "g_weights" in scale:
                raise ValueError("Weighted baseline")
        else:
            torch.testing.assert_close(scale["g_weights"], weights(arm, scale["g"]))
    return observation._load_pair(Path(out)/arm, device, old.enc.ARMS["E0"], "E",
                                  partial(spec, cfg, arm))


def draws(cfg):
    fresh = {"smoke": 20271012, "pilot": 20271013, "full": 20271014}[cfg.profile]
    return {"previous": old.draws(cfg)["fresh"], "new": fresh}


def prepare(root, cfg, progress=print):
    if cfg.seed in draws(cfg).values():
        raise ValueError("Keep evaluation draws separate from training")
    old.batch.prepare(root, cfg, progress)
    for seed in draws(cfg).values():
        data.generate(root, cfg.profile, seed, progress, splits=("test",))


def run(root, profile="pilot", seeds=SEEDS, device="cpu", evaluate_only=False,
        dc=False, callback=None):
    from . import d16_ratio_report as report
    torch.set_num_threads(1)
    root = Path(root)
    prepare(root/"data", preset(profile, seeds[0]))
    tables = {}
    for seed in seeds:
        cfg = preset(profile, seed)
        out = root/profile/f"s{seed}"
        if not evaluate_only:
            for arm in ARMS:
                for sign in (1, -1):
                    update = partial(callback, seed, arm, sign) if callback else None
                    fit_one(root/"data", out, cfg, arm, sign, device, update)
        # Use CPU for all comparisons, including the local inverter.
        for name, rows in report.measure(root/"data", out, cfg, dc).items():
            tables.setdefault(name, []).extend(rows)
    dest = root/profile/"report"
    dest.mkdir(exist_ok=True)
    for name, rows in tables.items():
        train.write_csv(dest/(name+".csv"), rows)
    report.export(dest, tables, seeds)
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--profile", choices=tuple(data.SIZES), default="pilot")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--dc", action="store_true")
    args = parser.parse_args()

    def update(seed, arm, sign, history):
        if len(history) == 1 or len(history) % 20 == 0:
            print(seed, arm, sign, len(history), history[-1]["val_loss"], flush=True)

    print(run(**vars(args), callback=update))


if __name__ == "__main__":
    main()
