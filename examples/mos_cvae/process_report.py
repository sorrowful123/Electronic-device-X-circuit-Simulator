"""Evaluate the paired synthetic NMOS groups without updating their weights."""
import argparse
from pathlib import Path

import numpy as np
import torch

from . import curve_dense as dense, curve_dense_report as metrics, curve_gds as gd
from . import curve_vae as cv, process_dc as dc, process_study as study
from . import small_ann as ann, small_ann_report as report, train, zero_latent


def _rows(group, raw):
    for split in ("train", "val", "test"):
        for i, d in enumerate(raw[split+"_card"]):
            shifts = np.r_[d, dc.derived(d)]
            yield dict(group=group, split=split, index=i,
                       **{k+"_pct": 100*x for k, x in zip(dc.INPUTS+dc.OUTPUTS, shifts, strict=True)})


def _turns(group, seed, pred, ref):
    for i, (p, y) in enumerate(zip(pred, ref, strict=True)):
        fall, rise = report._bend(p)
        a, b = report._bend(y)
        yield dict(group=group, seed=seed, index=i, fall_uS=fall, rise_uS=rise,
                   ref_fall_uS=a, ref_rise_uS=b, turn=int(fall > 0 and rise > 0),
                   ref_turn=int(a > 0 and b > 0))


def _encode(ck, raw, obs):
    vae = cv.VAE().double().eval()
    vae.load_state_dict(ck["vae"])
    with torch.no_grad():
        x = torch.from_numpy(raw["test_obs"][..., 0])
        mu = vae.encode((x.log10()-ck["center"])/ck["scale"])[0]
    codes = (mu-ck["lo"])/ck["span"]
    anchors = zero_latent.origins(ck, zero_latent.encode(ck, obs))
    return codes, torch.stack((anchors["raw_zero"], anchors["encoded"]))


def evaluate(root, out, profile, seeds, groups):
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=True)
    pts = cv.grid("probe")
    nominal = dc.labels(np.zeros(7), pts)
    obs = dc.labels(np.zeros(7), cv.grid("obs"))[:, 0]
    signals = dict(bias=pts, nominal=nominal)
    scores, checks, cards, bends, history, spread = [], [], [], [], [], []
    for group in groups:
        path = study.folder(root, group)
        raw = study.read(path, profile, group)
        cards.extend(_rows(group, raw))
        ref = raw["test_probe"]
        signals[group+"_ref"] = ref
        random = np.stack([dense.biases(profile, "test", i) for i in range(len(ref))])
        slopes = {s: raw[s+"_gds"] for s in ("train", "val")}
        for seed in seeds:
            key = dict(group=group, seed=seed)
            ck, _ = gd.frozen_codes(path, profile, seed, raw, "cpu")
            if (ck["group"], ck["process"]) != (group, study.VERSION):
                raise ValueError("Wrong encoder for process group")
            net, state = ann.restore(path, profile, "device", study.ARM, seed)
            batches = ann.batches(path, profile, "device", seed, (raw, slopes), "cpu")
            checks.append(dict(**key, **report._audit(net, state, batches)))
            history.extend(dict(**key, **r) for r in ck["history"]+state["history"])
            codes, anchors = _encode(ck, raw, obs)
            pred = report._response(net, pts, codes)
            test = report._response(net, random, codes)
            zero, encoded = report._response(net, pts, anchors)
            signals[f"{group}_{seed}"] = pred
            signals[f"{group}_{seed}_zero"] = zero
            signals[f"{group}_{seed}_encoded"] = encoded
            bends.extend(_turns(group, seed, pred, ref))
            sweeps = list(report._splits("probe", ref, pred))
            sweeps.extend([("random", raw["test_random"], test), ("raw_zero", nominal, zero),
                           ("encoded", nominal, encoded)])
            for sweep, actual, estimate in sweeps:
                scores.append(dict(arm=group, seed=seed, sweep=sweep.lower(),
                                   **metrics.metrics(estimate, actual)))
            # Same bias on each device. Remove the mean per bias to separate
            # device-to-device mismatch from systematic curve offsets.
            for j, name in enumerate(("id", "gm", "gds")):
                y, p = ref[..., j], pred[..., j]
                yc, pc = y-y.mean(0), p-p.mean(0)
                spread.append(dict(**key, signal=name, ref_sd=np.sqrt(np.mean(yc**2)),
                                   pred_sd=np.sqrt(np.mean(pc**2)),
                                   centered_r2=1-np.sum((pc-yc)**2)/np.sum(yc**2),
                                   ref_sd_on=y[:, 133].std(), pred_sd_on=p[:, 133].std()))
    for name, rows in (("scores", scores), ("summary", metrics.aggregate(scores)),
                       ("checks", checks), ("cards", cards), ("bends", bends),
                       ("history", history), ("spread", spread)):
        train.write_csv(out/(name+".csv"), rows)
    np.savez_compressed(out/"signals.npz", **signals)


def main():
    from .process_plots import render

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    evaluate(args.root, args.out, "full", cv.SEEDS, tuple(dc.GROUPS))
    render(args.out)


if __name__ == "__main__":
    main()
