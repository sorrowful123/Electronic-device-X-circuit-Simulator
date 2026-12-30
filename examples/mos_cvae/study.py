"""A mixed CVAE, B separate N/P, C separate with monotonicity, optional D after C."""
from copy import deepcopy
from dataclasses import asdict, replace
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from . import data, model, train

WEIGHT = 25.
PILOT_SEED = 20261230


def _partition(raw, sign, device, scales=None):
    indices = raw["c"][:, 0] == sign if sign else slice(None)
    b = train.inputs({k: a[indices] for k, a in raw.items()}, device, scales)
    if sign:
        b["c"] = b["c"][:, 1:]  # the network sees only log width and length
    return b


def _prune(folder, net, tr, val, scales, cfg, rows, callback, weight):
    path = folder / "pruning.json"
    if not path.exists():
        start = time.perf_counter()
        rng = torch.Generator().manual_seed(cfg.train_seed + 400000)
        batches = ((train.subset(tr, tr["group"] == g), scales) for g in tr["group"].unique())
        scores = model.taylor_scores(net, batches, cfg.wg, cfg.wc, mono=weight,
                    prior_fn=lambda b: train.prior_queries(b, net.decoder.polarity, rng))
        train.write_json(path, dict(keep=model.keep_indices(scores, cfg.fraction),
                                   scores=[s.cpu().tolist() for s in scores],
                                   seconds=time.perf_counter()-start))
    kept = json.loads(path.read_text())["keep"]
    train.fit_phase("taylor", model.compact(net, kept), tr, val, scales, cfg,
                    folder, rows, callback, mono=weight)


def fit(root, out, cfg, device="cpu", *, weight=WEIGHT, prune=False, callback=None):
    """Only train and validation splits. Match steps and example exposures per arm."""
    if not np.isfinite(weight) or weight <= 0 or cfg.batch % 2:
        raise ValueError("Need a positive constraint weight and an even batch size")
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=True)
    settings = dict(config=asdict(cfg), data_version=data.DATA_VERSION, weight=weight)
    path = folder / "study.json"
    if path.exists() and json.loads(path.read_text()) != settings:
        raise ValueError("Different settings detected. Use a fresh result directory.")
    train.write_json(path, settings)
    train.write_json(folder / "runtime.json", dict(torch=str(torch.__version__), numpy=np.__version__,
                     device=str(device), gpu=torch.cuda.get_device_name(device)
                     if torch.device(device).type == "cuda" else None, dtype="float64"))
    raw, held = [data.read(root, cfg.profile, cfg.seed, s) for s in ("train", "val")]
    history = {}
    for name in ("A", "Bn", "Bp", "Cn", "Cp"):
        sign = {"A": 0, "n": 1, "p": -1}[name[-1]]
        mono = weight if name.startswith("C") else 0.
        config = replace(cfg, batch=cfg.batch//2 if sign else cfg.batch,
                         train_seed=cfg.train_seed + (10000 if sign == -1 else 0))
        torch.manual_seed(config.train_seed)
        dest = folder / name
        dest.mkdir(exist_ok=True)
        tr = _partition(raw, sign, device)
        scales = model.fit_scales(tr)
        tr["x"] = model.observations(tr, scales)
        val = _partition(held, sign, device, scales)
        rows = history[name] = []

        def report(log):
            if callback:
                callback(name, log)

        net = model.CVAE((config.width,)*3, sign).to(device)
        base = train.fit_phase("base", net, tr, val, scales, config, dest, rows, report, mono=mono)
        train.fit_phase("dense", deepcopy(base), tr, val, scales, config, dest, rows, report, mono=mono)
        if prune and mono:
            _prune(dest, base, tr, val, scales, config, rows, report, mono)
        train.write_csv(dest / "history.csv", rows)
    return history


class PairedDecoder(nn.Module):
    """Dispatch by polarity, then restore input order. Only geometry reaches each net."""
    def __init__(self, n, p):
        super().__init__()
        if (n.polarity, p.polarity) != (1, -1):
            raise ValueError("Expected an N checkpoint followed by P")
        if n.latent != p.latent:
            raise ValueError("Incompatible latent dimensions")
        self.latent = n.latent
        self.n, self.p = n, p
        self.widths = (n.widths, p.widths)

    def _route(self, z, c, v, temp, stamp):
        indices, values = [], []
        for decoder in (self.n, self.p):
            idx = torch.where(c[:, 0] == decoder.polarity)[0]
            if len(idx):
                fn = decoder.stamp if stamp else decoder
                indices.append(idx)
                values.append(fn(z[idx], c[idx, 1:], v[idx], temp[idx]))
        if sum(map(len, indices)) != len(c) or not indices:
            raise ValueError("Need nonempty N/P queries")
        order = torch.cat(indices).argsort()
        return tuple(torch.cat(a)[order] for a in zip(*values))

    def forward(self, z, c, v, temp):
        return self._route(z, c, v, temp, False)

    def stamp(self, z, c, v, temp):
        return self._route(z, c, v, temp, True)


class Pair:
    def __init__(self, n, p):
        self.n, self.p = n, p
        self.decoder = PairedDecoder(n.decoder, p.decoder).eval()

    def encode(self, x, c):
        # Only a small fixed number of observations are encoded once per device.
        return tuple(torch.where(c[:, :1] == 1, n, p)
                     for n, p in zip(self.n.encode(x, c[:, 1:]), self.p.encode(x, c[:, 1:])))


def load(out, device="cpu", prune=False):
    folder = Path(out)
    models = {"A": train.load_model(folder/"A/dense.pt", device)}
    for arm in (("B", "C", "D") if prune else ("B", "C")):
        phase, source = ("taylor.pt", "C") if arm == "D" else ("dense.pt", arm)
        (n, ns), (p, ps) = [train.load_model(folder/(source+k)/phase, device) for k in "np"]
        scales = {key: torch.cat((ns[key], ps[key])) for key in ("mean", "std")}
        models[arm] = Pair(n, p), scales
    return models


def measure(root, out, device="cpu", *, prune=False, points=33, pulse_ps=0):
    """Evaluate after freezing the configuration. Circuit diagnostics run on CPU."""
    from . import circuit, evaluate
    record = json.loads((Path(out)/"study.json").read_text())
    if record["data_version"] != data.DATA_VERSION:
        raise ValueError("Dataset version mismatch")
    cfg = train.Config(**record["config"])
    metrics = evaluate.evaluate(root, out, device, cfg=cfg, models=load(out, device, prune))
    circuit.inverter_check(root, out, points, pulse_ps, settings=record["config"],
                           networks=load(out, "cpu", prune))
    from .report import export
    export(out)
    return metrics


def check_pairs(root, out, count, progress=None):
    """Extend the measured DC sweep to held-out N/P pairs without retraining."""
    from . import circuit, report
    folder = Path(out)
    cfg = json.loads((folder/"study.json").read_text())["config"]
    if not 1 <= count <= data.SIZES[cfg["profile"]][2]:
        raise ValueError("Pair count outside the available held-out set")
    test = data.read(root, cfg["profile"], cfg["seed"], "test")
    first = report.read_rows(out, "dc_trials.csv")
    points = sum(s["model"] == "teacher" for s in first)
    networks = load(folder, prune=any(s["model"] == "D" for s in first))
    rows = []
    for i in range(count):
        n, p = circuit.pair_indices(test, i)
        if i:
            dest = folder / "pairs" / str(i)
            dest.mkdir(parents=True, exist_ok=True)
            circuit.inverter_check(root, dest, points, settings=cfg, networks=networks,
                                   test_data=test, pair_index=i)
            trial = list(report.dc_trials(dest))
            train.write_csv(dest/"dc_trials.csv", trial)
        else:
            trial = first
        rows.extend(dict(pair=i, uid_n=test["uid"][n], uid_p=test["uid"][p], **s) for s in trial)
        if progress:
            progress(f"DC {i+1}/{count}")
    train.write_csv(folder/"pair_trials.csv", rows)
    return rows


def preset(profile, train_seed=17, seed=None):
    cfg = train.preset(profile)
    if seed is None:
        seed = PILOT_SEED if profile == "pilot" else cfg.seed
    return replace(cfg, train_seed=train_seed, seed=seed)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--profile", choices=data.SIZES, default="pilot")
    parser.add_argument("--train-seed", type=int, default=17)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--weight", type=float, default=WEIGHT)
    parser.add_argument("--prune", action="store_true", help="include D with Taylor gates")
    parser.add_argument("--pairs", type=int, default=1)
    parser.add_argument("--pulse-ps", type=int, choices=(25, 50, 100), default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    cfg = preset(args.profile, args.train_seed, args.seed)
    if not 1 <= args.pairs <= data.SIZES[args.profile][2]:
        parser.error("--pairs outside the available test set")
    torch.set_num_threads(1)
    root = args.root / "data"
    out = args.root / f"{cfg.profile}-{cfg.seed}-{cfg.train_seed}-w{args.weight:g}"
    data.generate(root, cfg.profile, cfg.seed)

    def progress(name, rows):
        r = rows[-1]
        if r["epoch"] % 10 == 0 or r["epoch"] == 1:
            print(f'{name} {r["phase"]} {r["epoch"]} val {r["val_loss"]:.4g}', flush=True)

    fit(root, out, cfg, args.device, weight=args.weight, prune=args.prune, callback=progress)
    measure(root, out, args.device, prune=args.prune, pulse_ps=args.pulse_ps)
    check_pairs(root, out, args.pairs, print)
    print((out / "comparison.csv").read_text())
    print(out.resolve())


if __name__ == "__main__":
    main()
