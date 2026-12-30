"""Isolate the effect of supervising the decoder at the observation bias."""
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path

import numpy as np
import torch

from . import data, depth, model, observation as obs, train

ARMS = ("B", "B_other", "B_same", "E", "E_other", "E_same")


def test_seed(cfg):
    return {"smoke": 20270110, "pilot": 20270111, "full": 20270112}[cfg.profile]


def one_query(batch, scales, seed, *, same):
    """Preserve the B/E observation stream and pair it with one labelled point."""
    n = len(batch["c"])
    device = batch["v"].device
    rng = torch.Generator().manual_seed(seed + 500000)
    anchor = torch.randint(data.N_OBS, (n,), generator=rng)
    # Both targets are marginally uniform on the same grid. Never redraw a match.
    target = anchor if same else (
        anchor + torch.randint(1, data.N_OBS, (n,), generator=rng)) % data.N_OBS
    x = model.observations(batch, scales, anchor.to(device))
    rows = torch.arange(n, device=device)
    index = target.to(device)
    return dict(c=batch["c"], x=x, **{k: batch[k][rows, index][:, None]
                                      for k in ("v", "temp", "y", "j")})


def spec(cfg, label, sign):
    if label not in ARMS:
        raise ValueError("Unknown pairing")
    settings = obs.spec(cfg, label[0], sign)
    if "_" in label:
        settings.update(pairing=label.split("_")[1], budget=1)
    return settings


def fit_one(root, out, cfg, label, sign, device="cpu", callback=None):
    if sign not in (1, -1):
        raise ValueError("Use a single polarity")
    settings = spec(cfg, label, sign)
    sample = (obs.queries if "_" not in label else
              partial(one_query, same=label.endswith("_same")))
    return obs._fit_protocol(root, out, cfg, label[0], sign, device, callback,
                             label, settings, sample)


def prepare(root, cfg, progress=print):
    if cfg.seed == test_seed(cfg):
        raise ValueError("A separate evaluation draw is required")
    data.generate(root, cfg.profile, cfg.seed, progress, splits=("train", "val"))
    data.generate(root, cfg.profile, test_seed(cfg), progress, splits=("test", "prior"))


def load(out, cfg, device="cpu"):
    return {a: obs._load_pair(out, device, a, a[0], partial(spec, cfg, a))
            for a in ARMS}


def fit(root, out, cfg, device="cpu", callback=None):
    for label in ARMS:
        for sign in (1, -1):
            cb = partial(callback, label, sign) if callback else None
            fit_one(root, out, cfg, label, sign, device, cb)


def grid_scores(truth, prediction):
    """IDs [device, query] vs [device, observation, query], within one design."""
    n = truth.shape[1]
    diagonal = np.eye(n, dtype=bool)
    ref = np.broadcast_to(truth[:, None, :], prediction.shape)
    peak = np.abs(truth).max(axis=1)
    result = {}
    for name, mask in (("same", diagonal), ("other", ~diagonal)):
        a, b = ref[:, mask], prediction[:, mask]
        result[name+"_error"] = np.median(np.sqrt(np.mean((a-b)**2, axis=1))/peak)
        result[name+"_skill"] = obs.skill(a, b)
    return result


@torch.no_grad()
def grid(test, networks, out, device):
    """Evaluate every input-output bias pair, retaining one z for each grid row."""
    batch = train.inputs(test, device)
    n = data.N_OBS
    c = batch["c"]
    arrays = dict(uid=test["uid"], group=test["group"], v=test["v"][:, :n],
                  ref=test["y"][:, :n, 1])
    records = []
    for label, (pair, scales) in networks.items():
        codes, values = [], []
        for j in range(n):
            x = model.observations(batch, scales, j)
            z = pair.encode(x, c)[0]
            current = pair.decoder(z, c, batch["v"][:, :n], batch["temp"][:, :n])[0]
            values.append(current.cpu().numpy())
            codes.append(z.cpu().numpy())
        arrays[label] = np.stack(values, axis=1)
        arrays[label+"_z"] = np.stack(codes, axis=1)
        for g in range(len(data.DESIGNS)):
            mask = test["group"] == g
            scores = grid_scores(arrays["ref"][mask], arrays[label][mask])
            if not np.isfinite(list(scores.values())).all():
                raise ArithmeticError("Non-finite grid score")
            records.append(dict(model=label, design=data.design(g), **scores))
    train.write_csv(Path(out)/"grid.csv", records)
    np.savez_compressed(Path(out)/"grid.npz", **arrays)


def measure(root, out, cfg, device="cpu", *, points=33):
    return _measure(root, out, cfg, device, points, test_seed(cfg), load)


def _measure(root, out, cfg, device, points, holdout, loader):
    """Shared single-observation checks, with the study's own loader and test draw."""
    from . import circuit, evaluate, report
    if cfg.seed == holdout:
        raise ValueError("Training and evaluation share a seed")
    networks = loader(out, cfg, device)
    held = replace(cfg, seed=holdout)
    evaluate.evaluate(root, out, device, cfg=held, models=networks)
    cards = data.read(root, cfg.profile, held.seed, "test")
    grid(cards, networks, out, device)
    if torch.device(device).type != "cpu":
        networks = loader(out, cfg)
    circuit.inverter_check(root, out, points, settings=asdict(held), networks=networks,
                           test_data=cards)
    rows = report.summarize(out)
    train.write_json(Path(out)/"pairing.json", dict(train=asdict(cfg), holdout=held.seed,
                     arms=list(networks), data_version=data.DATA_VERSION, anchor=model.ANCHOR,
                     points=points, torch=str(torch.__version__), numpy=np.__version__,
                     device=str(device)))
    return rows


def main():
    import argparse
    from .same_bias_plots import export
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
