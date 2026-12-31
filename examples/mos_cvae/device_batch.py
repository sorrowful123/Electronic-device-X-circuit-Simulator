"""Matched MOS batches. Change the grouping of the same (device, bias, labels) rows."""
from dataclasses import replace
from functools import partial
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from . import batch_bias, data, depth, model, observation as obs, same_bias, study, train

BATCH = 16
POOL = 48
REFERENCES = ("E", "E_batch")
PAIRED = ("mixed16", "device16", "mixed1", "device1")
ARMS = REFERENCES + PAIRED
# Opt in separately so the original six-arm study and its checkpoints stay valid.
LONG = "device16x2"
WIDE = "device16x2E2"
SECOND_PASS_SEED = 2000000


def preset(profile, seed=17):
    cfg = depth.preset(profile, seed)
    # A smoke dataset has only one batch per polarity per epoch.
    return replace(cfg, epochs=14) if profile == "smoke" else cfg


def test_seed(cfg):
    return {"smoke": 20270210, "pilot": 20270211, "full": 20270212}[cfg.profile]


def extra_bias(cfg):
    rng = np.random.default_rng([cfg.seed, 7601])
    v = rng.uniform((.5, .05, 0.), (3., 1.8, 1.), (POOL-data.N_OBS, 3))
    return np.column_stack((v, np.full(len(v), data.T0)))


def bank_path(root, cfg):
    return data.cachedir(root, cfg.profile, cfg.seed)/"device-bias-v1.npz"


def prepare(root, cfg, progress=print):
    if cfg.seed == test_seed(cfg):
        raise ValueError("Use a separate evaluation draw")
    data.generate(root, cfg.profile, cfg.seed, progress, splits=("train", "val"))
    dest = bank_path(root, cfg)
    if not dest.exists():
        raw = data.read(root, cfg.profile, cfg.seed, "train")
        v = extra_bias(cfg)
        with threadpool_limits(limits=1, user_api="blas"):
            rows = [data.labels(data.card(g, *p), v) for g, p in zip(raw["group"], raw["card"])]
        tmp = dest.with_suffix(".partial.npz")
        np.savez(tmp, bias=v, uid=raw["uid"], card=raw["card"],
                 **{k: np.stack([r[k] for r in rows]) for k in rows[0]})
        tmp.replace(dest)
    data.generate(root, cfg.profile, test_seed(cfg), progress, splits=("test", "prior"))


def observations(root, cfg, raw):
    with np.load(bank_path(root, cfg), allow_pickle=False) as extra:
        if not (np.array_equal(extra["bias"], extra_bias(cfg))
                and np.array_equal(extra["uid"], raw["uid"])
                and np.array_equal(extra["card"], raw["card"])):
            raise ValueError("Observation bank does not match the training cards")
        bank = {k: np.concatenate((raw[k][:, :data.N_OBS], extra[k]), 1)
                for k in ("v", "temp", "y", "j")}
    if not all(np.isfinite(a).all() for a in bank.values()):
        raise ArithmeticError("Non-finite observation")
    return dict(bank, group=raw["group"], c=raw["c"])


def calibration(original, bank):
    """Extend E's per-bias reference without changing any supervised loss scales."""
    scales = dict(model.fit_scales(original), protocol="E")
    groups = [model.fit_scales({k: (a[:, i:i+data.N_OBS] if k in ("y", "j") else a)
                                for k, a in bank.items()})
              for i in range(0, POOL, data.N_OBS)]
    for k in ("mean", "std"):
        scales[k] = torch.cat([g[k] for g in groups], 1)
    return scales


def schedule(cfg, n, queries, *, single):
    """Rows [device, anchor, 16 broad query indices]. Same multiset for both layouts."""
    steps = (cfg.epochs+cfg.tune+depth.EXTRA[cfg.profile]) * (n//BATCH)
    if n % BATCH or cfg.batch != BATCH or queries < BATCH or 0 < steps % n < BATCH:
        raise ValueError("Need at least 16 distinct devices per pass, with batches of 16")
    rng = np.random.default_rng([cfg.train_seed, 7602])
    blocks = []
    for begin in range(0, steps, n):
        size = min(n, steps-begin)
        ids = np.broadcast_to(rng.permutation(n)[:size, None, None], (size, BATCH, 1))
        anchor = rng.random((size, POOL)).argsort(1)[:, :BATCH, None]
        targets = rng.random((size, BATCH, queries)).argsort(2)[:, :, :BATCH]+data.N_OBS
        block = np.concatenate((ids, anchor, targets), 2)
        # Within a pass, independently rotate every column by a distinct amount.
        # Always consume the same randomness, even for the single-device arm.
        offsets = rng.permutation(size)[:BATCH]
        if not single:
            sources = (np.arange(size)[:, None]+offsets) % size
            block = block[sources, np.arange(BATCH)]
        blocks.append(block)
    return np.concatenate(blocks)


def epoch_rows(original, scales, seed, *, cfg, bank, plan, same):
    """Invert train.epoch's shuffle, preserving its normal noise and prior draws."""
    n = len(original["c"])
    start = (seed-cfg.train_seed)*(n//BATCH)
    block = torch.as_tensor(plan[start:start+n//BATCH].reshape(n, -1))
    order = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    rows = block[order.argsort()].to(original["c"].device)
    ids = rows[:, 0]
    # Gather the observation only. Never move the entire pool through the encoder.
    obs_rows = {k: bank[k][ids] for k in ("y", "group", "v", "temp")}
    x = model.observations(obs_rows, scales, rows[:, 1])
    source, idx = (bank, rows[:, 1:2]) if same else (original, rows[:, 2:])
    return dict(c=original["c"][ids], x=x,
                **{k: source[k][ids[:, None], idx] for k in ("v", "temp", "y", "j")})


def spec(cfg, label, sign):
    if label in REFERENCES:
        return batch_bias.spec(cfg, label, sign)
    if label == WIDE:
        return dict(spec(cfg, LONG, sign), grouping=WIDE, encoder_hidden=[128, 64])
    if label == LONG:
        longer = replace(cfg, epochs=2*cfg.epochs, tune=2*cfg.tune)
        base = spec(longer, "device16", sign)
        return dict(base, grouping=LONG, extension=2*base["extension"],
                    second_pass_seed_offset=SECOND_PASS_SEED)
    if label not in PAIRED or sign not in (1, -1):
        raise ValueError("Unknown training arm or polarity")
    return dict(obs.spec(cfg, "E", sign), grouping=label, pool=POOL, schedule_version=1,
                budget=1 if label.endswith("1") else BATCH)


def _training_plan(cfg, label, n, queries):
    # Keep the partial last pass of D16 intact. Generating one longer pass
    # would move the RNG stream for the last 24 minibatches of the pilot.
    first = schedule(cfg, n, queries, single=label.startswith("device"))
    if label not in (LONG, WIDE):
        return first
    second = replace(cfg, train_seed=cfg.train_seed + SECOND_PASS_SEED)
    return np.concatenate((first, schedule(second, n, queries, single=True)))


def _initial(settings):
    seed = settings["config"]["train_seed"]
    net = obs.initial("E", settings["polarity"], seed)
    if "encoder_hidden" in settings:
        # Keep the decoder bit-identical to the original paired run.
        torch.manual_seed(seed)
        net.encoder = model.encoder_layers(net.encoder[0].in_features,
                                           settings["encoder_hidden"], net.decoder.latent)
        for layer in net.encoder:
            if isinstance(layer, torch.nn.Linear):
                torch.nn.init.xavier_uniform_(layer.weight)
                torch.nn.init.zeros_(layer.bias)
    return net


def _training_data(root, cfg, sign, device):
    raw = data.read(root, cfg.profile, cfg.seed, "train")
    tr = study._partition(raw, sign, device)
    bank = study._partition(observations(root, cfg, raw), sign, device)
    scales = calibration(tr, bank)
    val = study._partition(data.read(root, cfg.profile, cfg.seed, "val"), sign, device, scales)
    return tr, bank, scales, val


def fit_one(root, out, cfg, label, sign, device="cpu", callback=None):
    if label in REFERENCES:
        return batch_bias.fit_one(root, out, cfg, label, sign, device, callback)
    settings = spec(cfg, label, sign)
    folder = Path(out)/(label+("n" if sign == 1 else "p"))
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/"spec.json"
    if path.exists() and json.loads(path.read_text()) != settings:
        raise ValueError(f"Incompatible run in {folder}")
    train.write_json(path, settings)
    tr, bank, scales, val = _training_data(root, cfg, sign, device)
    plan = _training_plan(depth._config(cfg, sign), label, len(tr["c"]),
                          tr["v"].shape[1]-data.N_OBS)
    cfg = train.Config(**settings["config"])
    sample = partial(epoch_rows, cfg=cfg, bank=bank, plan=plan, same=label.endswith("1"))
    net = _initial(settings).to(device)
    history = []
    for phase in ("base", "tune", "final"):
        net = train.fit_phase(phase, net, tr, val, scales, cfg, folder, history, callback,
                              epoch_data=sample, mono=study.WEIGHT,
                              extension=settings["extension"] if phase == "final" else 0)
    return history


def load(out, cfg, device="cpu"):
    return {a: obs._load_pair(out, device, a, "E", partial(spec, cfg, a)) for a in ARMS}


def fit(root, out, cfg, device="cpu", callback=None):
    for label in ARMS:
        for sign in (1, -1):
            cb = partial(callback, label, sign) if callback else None
            fit_one(root, out, cfg, label, sign, device, cb)


def trace(root, training, out, cfg):
    """Replay the one-device schedule and report the first minibatch of each polarity."""
    counts, first = [], []
    bank = observations(root, cfg, training)
    for sign in (1, -1):
        subset = np.flatnonzero(training["c"][:, 0] == sign)
        plan = schedule(depth._config(cfg, sign), len(subset),
                        training["v"].shape[1]-data.N_OBS, single=True)
        for step, rows in enumerate(plan, 1):
            i = subset[rows[0, 0]]
            counts.append(dict(sign=sign, step=step, uid=training["uid"][i],
                               devices=len(set(rows[:, 0])), biases=len(set(rows[:, 1]))))
        for pos, row in enumerate(plan[0], 1):
            i, j = subset[row[0]], row[1]
            kind, width, length = data.DESIGNS[training["group"][i]]
            vg, vd, vb, vs = bank["v"][i, j]
            first.append(dict(kind=kind, order=pos, uid=training["uid"][i],
                              W_um=width, L_um=length, anchor=j,
                              VGS=vg-vs, VDS=vd-vs, VBS=vb-vs,
                              kelvin=bank["temp"][i, j, 0], ID_uA=bank["y"][i, j, 1]*1e6))
    train.write_csv(Path(out)/"batches.csv", counts)
    train.write_csv(Path(out)/"first_batch.csv", first)

def measure(root, out, cfg, device="cpu", *, points=33):
    result = same_bias._measure(root, out, cfg, device, points, test_seed(cfg), load)
    training = data.read(root, cfg.profile, cfg.seed, "train")
    test = data.read(root, cfg.profile, test_seed(cfg), "test")
    batch_bias.readouts(training, test, load(out, cfg, device), out, device)
    trace(root, training, out, cfg)
    return result


def main():
    import argparse
    from .device_batch_plots import export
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
    prepare(root, preset(args.profile))
    paths = []
    for seed in args.seeds:
        cfg = preset(args.profile, seed)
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
