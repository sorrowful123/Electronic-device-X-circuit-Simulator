"""Paired E protocols and one additional within-design mismatch objective."""
from functools import partial
from pathlib import Path

from . import batch_bias as batch, data, depth, model, observation as obs, same_bias

EXTRA = "E_same_batch_var"
ARMS = ("E", "E_same", "E_batch", "E_same_batch", EXTRA)


def test_seed(cfg):
    return {"smoke": 20270131, "pilot": 20270201, "full": 20270202}[cfg.profile]


def samples(devices, scales, seed):
    rows = batch.shared_queries(devices, scales, seed, size=16, same=True)
    return model._with_variation(rows, devices["group"])


def spec(cfg, label, sign):
    if label not in ARMS:
        raise ValueError("Unknown E arm")
    if label == EXTRA:
        return dict(batch.spec(cfg, "E_same_batch", sign), variation="centered_ID_rms_v1")
    return batch.spec(cfg, label, sign)


def fit_one(root, out, cfg, label, sign, device="cpu", callback=None):
    settings = spec(cfg, label, sign)
    if label != EXTRA:
        return batch.fit_one(root, out, cfg, label, sign, device, callback)
    return obs._fit_protocol(root, out, cfg, "E", sign, device, callback, label, settings, samples)


def load(out, cfg, device="cpu"):
    return {a: obs._load_pair(out, device, a, "E", partial(spec, cfg, a)) for a in ARMS}


def prepare(root, cfg, progress=print):
    if cfg.seed == test_seed(cfg):
        raise ValueError("A separate evaluation draw is required")
    data.generate(root, cfg.profile, cfg.seed, progress, splits=("train", "val"))
    data.generate(root, cfg.profile, test_seed(cfg), progress, splits=("test", "prior"))


def fit(root, out, cfg, device="cpu", callback=None):
    for label in ARMS:
        for sign in (1, -1):
            cb = partial(callback, label, sign) if callback else None
            fit_one(root, out, cfg, label, sign, device, cb)


def measure(root, out, cfg, device="cpu", *, points=33):
    result = same_bias._measure(root, out, cfg, device, points, test_seed(cfg), load)
    training = data.read(root, cfg.profile, cfg.seed, "train")
    test = data.read(root, cfg.profile, test_seed(cfg), "test")
    batch.readouts(training, test, load(out, cfg, device), out, device)
    batch.trace(training, out, cfg)
    return result


def main():
    import torch
    import argparse
    from .variation_plots import export
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--profile", choices=data.SIZES, default="pilot")
    parser.add_argument("--seeds", type=int, nargs="+", default=[17])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Provide unique seeds")
    torch.set_num_threads(1)
    root = args.root/"data"
    prepare(root, depth.preset(args.profile))
    paths = []
    for seed in args.seeds:
        cfg = depth.preset(args.profile, seed)
        out = args.root/args.profile/f"s{seed}"

        def update(label, sign, history):
            if len(history) % 10 == 0:
                print(seed, label, sign, len(history), history[-1]["val_loss"], flush=True)

        fit(root, out, cfg, args.device, update)
        measure(root, out, cfg, args.device)
        paths.append(out)
    report = args.root/args.profile/"report"
    export(paths, report)
    print((report/"summary.csv").read_text())


if __name__ == "__main__":
    main()
