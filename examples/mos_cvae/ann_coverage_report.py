"""Evaluate frozen nominal decoders. All saved raw signals use SI units."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from . import ann_coverage as exp, evaluate as ev, single_device as single, single_report
from .train import write_csv


def scores(ref, pred):
    if not np.isfinite(pred).all() or not np.isfinite(ref).all():
        raise FloatingPointError("Nonfinite signal")
    err = pred-ref
    rms = np.sqrt(np.mean(err**2, 0))
    out = dict(points=len(ref))
    for col, field, unit in ((0, "id", "uA"), (5, "gm", "uS"), (6, "gds", "uS"), (7, "gmb", "uS")):
        out[f"{field}_{unit}"] = rms[col]*1e6
        out[f"{field}_pct"] = 100*rms[col]/np.max(abs(ref[:, col]))
    for name, cols in (("q_pct", slice(1, 5)), ("cap_pct", slice(9, 25))):
        out[name] = 100*np.linalg.norm(err[:, cols])/np.linalg.norm(ref[:, cols])
    return dict(out, negative=int((pred[:, 6] < -1e-11).sum()),
                below_minus_1uS=int((pred[:, 6] < -1e-6).sum()),
                min_gds_uS=pred[:, 6].min()*1e6, ref_negative=int((ref[:, 6] < -1e-11).sum()))


def detail(ref, pred):
    """Per-run checks on the independent volume test, including round 18's 1–50 µS band."""
    small = (ref[:, 6] >= 1e-6) & (ref[:, 6] < 50e-6)
    diff = pred[small, 6]-ref[small, 6]
    return dict(qb_pct=100*np.linalg.norm(pred[:, 3]-ref[:, 3])/np.linalg.norm(ref[:, 3]),
                median_abs_QB_fC=np.median(abs(pred[:, 3]))*1e15,
                ref_median_abs_QB_fC=np.median(abs(ref[:, 3]))*1e15,
                small=int(small.sum()), small_negative=int((pred[small, 6] < -1e-11).sum()),
                small_gds_uS=1e6*np.sqrt(np.mean(diff**2)) if len(diff) else "")


@torch.no_grad()
def audit(net, batch, pred):
    """Five-point finite differences on 4 pins, including the low drain/current region."""
    v, t, c = batch["v"], batch["temp"], batch["c"]
    z = c.new_zeros(1, 4)
    jac = pred[:, 5:].reshape(-1, 5, 4)
    idx = np.linspace(0, len(pred)-1, 32, dtype=int)
    h = 2.e-5
    diffs = []
    for step in h*torch.eye(4, dtype=v.dtype):
        def ports(k):
            i, qg, qd, qb = net.decoder(z, c, v[:, idx]+k*step, t[:, idx])
            return torch.stack((i, qg, qd, qb, -qg-qd-qb), -1)[0]
        diffs.append((ports(-2)-8*ports(-1)+8*ports(1)-ports(2))/(12*h))
    err = abs(torch.stack(diffs, -1).numpy()-jac[idx])
    out = dict(fd_S=err[:, 0].max(), fd_F=err[:, 1:].max(),
               zero_A=abs(pred[v[0, :, 1].numpy() == 0., 0]).max(),
               sum_Q_C=abs(pred[:, 1:5].sum(-1)).max(),
               sum_g_S=abs(jac[:, 0].sum(-1)).max(),
               cap_row_F=abs(jac[:, 1:].sum(-1)).max(), cap_col_F=abs(jac[:, 1:].sum(-2)).max())
    if not np.isfinite(list(out.values())).all():
        raise FloatingPointError(out)
    return out


def evaluate(root, profile, seeds=exp.SEEDS, activation="tanh"):
    torch.set_num_threads(1)
    if activation not in exp.DECODERS:
        raise ValueError(activation)
    folder = exp.directory(root, profile)/("report" if activation == "tanh" else "silu-report")
    folder.mkdir(exist_ok=True, parents=True)
    holdout = {s: exp.read(root, profile, s) for s in ("test", "plane", "sweeps")}
    rows, checks, history, local, diagnostics = [], [], [], [], []
    fields = dict(names=ev.NAMES, seeds=list(dict.fromkeys(seeds)))
    for arm in exp.ARMS:
        train = exp.read(root, profile, arm)
        for seed in fields["seeds"]:
            path, _ = exp.check_run(root, profile, arm, seed, activation)
            net, sc, log = single.restore(path)
            meta = dict(arm=arm, seed=seed)
            history.extend({**meta, **h} for h in log)
            best = min(log, key=lambda h: h["val"])["step"]
            for split, batch in dict(train=train, **holdout).items():
                ref = ev.components(batch["y"].numpy(), batch["j"].numpy())[0]
                pred = ev.components(*single_report.predict(net, batch, sc))[0]
                if split != "train":
                    fields[split+"_ref"] = ref
                    fields[split+"_v"] = batch["v"][0].numpy()
                    fields[f"{split}_{arm}_{seed}"] = pred
                if split == "plane":
                    checks.append(dict(**meta, **audit(net, batch, pred)))
                if split == "test":
                    diagnostics.append(dict(**meta, **detail(ref, pred)))
                if split == "sweeps":
                    for cut, y, p in zip(single.SWEEPS, np.split(ref, 4), np.split(pred, 4)):
                        rows.append(dict(**meta, best=best, split=cut, **scores(y, p)))
                    # 1.375 is 5/12 of the full 3.3 V sweep in both profiles.
                    n = len(ref)//4
                    idx = n+5*(n-1)//12
                    pt = dict(meta)
                    for col, key in ((0, "id_uA"), (5, "gm_uS"), (6, "gds_uS")):
                        pt["ref_"+key], pt[key] = 1e6*ref[idx, col], 1e6*pred[idx, col]
                    local.append(pt)
                else:
                    rows.append(dict(**meta, best=best, split=split, **scores(ref, pred)))
    for name, records in (("metrics", rows), ("history", history), ("checks", checks),
                          ("local", local), ("detail", diagnostics)):
        write_csv(folder/(name+".csv"), records)
    np.savez_compressed(folder/"signals.npz", **fields)
    return folder


def compare(root, profile, seeds=exp.SEEDS):
    """Pair independent test metrics, the 0.7 V sweep and its 1.375 V probe."""
    seeds = tuple(dict.fromkeys(seeds))
    if not seeds:
        raise ValueError("Specify at least one seed")
    dest = exp.directory(root, profile)/"comparison"
    dest.mkdir(exist_ok=True, parents=True)
    pairs = {(a, str(s)): dict(arm=a, seed=s) for a in exp.ARMS for s in seeds}
    for act in exp.DECODERS:
        folder = evaluate(root, profile, seeds, act)
        for file in ("metrics", "detail", "local"):
            with (folder/f"{file}.csv").open(encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    pair = pairs[r.pop("arm"), r.pop("seed")]
                    split = r.pop("split", None)
                    if split not in (None, "test", "mid"):
                        continue
                    prefix = "mid_" if split == "mid" else ("local_" if file == "local" else "")
                    pair.update({f"{act}_{prefix}{k}": v for k, v in r.items()})
    write_csv(dest/"paired.csv", list(pairs.values()))
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--profile", choices=exp.PROFILES, default="pilot")
    parser.add_argument("--seeds", type=int, nargs="+", default=exp.SEEDS)
    parser.add_argument("--compare", action="store_true")
    options = vars(parser.parse_args())
    run = compare if options.pop("compare") else evaluate
    print(run(**options))
