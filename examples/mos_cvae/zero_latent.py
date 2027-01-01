"""Round 32. Evaluate fixed latent codes with the frozen round-31 device ANNs."""
import argparse
from pathlib import Path

import numpy as np
import torch

from . import curve_gds as gd, curve_results as cr, curve_vae as cv, data
from . import small_ann as ann, small_ann_report as report, train
from .curve_dense_report import metrics


def nominal(pts):
    """Group 0 with u = w = 0 in curve_vae.device, including its geometry."""
    base = data.MOS("n")
    return ann._label(data.card(0, base.reference, base.mu0), pts)


@torch.no_grad()
def encode(ck, currents):
    x = torch.as_tensor(currents, dtype=torch.float64)
    if x.shape != (len(cv.grid("obs")),) or not (torch.isfinite(x) & (x > 0)).all():
        raise ValueError("Expected two positive finite transfer curves")
    vae = cv.VAE().double().eval()
    vae.load_state_dict(ck["vae"])
    return vae.encode((x.log10()-ck["center"])/ck["scale"])[0]


def origins(ck, mu):
    """Return ANN inputs. noise_zero uses the empirical generator in curve_results."""
    lo, span = ck["lo"], ck["span"]
    if not (span > 0).all():
        raise ValueError("Invalid latent range")
    codes = dict(raw_zero=-lo/span, ann_zero=torch.zeros_like(lo),
                 noise_zero=(ck["prior_mu"]-lo)/span, encoded=(mu-lo)/span)
    if not torch.isfinite(torch.stack(list(codes.values()))).all():
        raise ValueError("Nonfinite latent code")
    return codes


def evaluate(root, out):
    out.mkdir(parents=True, exist_ok=True)
    grids = ann.grids("full")
    pts = np.vstack((grids["probe"], grids["random"]))
    n = len(grids["probe"])
    ref = nominal(pts)
    obs = nominal(cv.grid("obs"))[:, 0]
    signals = dict(bias=pts, ref=ref, obs=obs)
    scores, coordinates, bends, checks = [], [], [], []
    with np.load(cv.folder(root, "full")/"teacher.npz") as f:
        raw = dict(f)
    test = raw["test_probe"]
    for seed in cv.SEEDS:
        ck, (training, _) = gd.frozen_codes(root, "full", seed, raw, "cpu")
        matched = cr.identify(ck, raw)[0]
        codes = origins(ck, encode(ck, obs))
        torch.testing.assert_close(training.amin(0), torch.zeros_like(ck["lo"]))
        torch.testing.assert_close(training.amax(0), torch.ones_like(ck["lo"]))
        torch.testing.assert_close(training.mean(0), codes["noise_zero"])
        for name, z in codes.items():
            distance = torch.linalg.vector_norm(training-z, dim=1).min().item()
            coordinates.append(dict(seed=seed, code=name, nearest=distance,
                                    **{f"input{i+1}": v for i, v in enumerate(z.tolist())}))
        for arm in ann.ARMS:
            net, _ = ann.restore(root, "full", "device", arm, seed)
            preds = report._response(net, pts, torch.stack(list(codes.values())))
            specific = report._response(net, grids["probe"], matched)
            scores.append(dict(arm=arm, seed=seed, code="matched", target="test64",
                               **metrics(specific, test)))
            for (name, z), pred in zip(codes.items(), preds, strict=True):
                key = dict(arm=arm, seed=seed, code=name)
                signals[f"{arm}_{seed}_{name}"] = pred
                checks.append(dict(**key, **cr.audit(net, z[None])))
                fall, rise = report._bend(pred[:n])
                bends.append(dict(**key, fall_uS=fall, rise_uS=rise))
                for label, portion in (("probe", slice(n)), ("vd1.8", slice(67, 134)),
                                       ("random", slice(n, None))):
                    scores.append(dict(**key, target=label, **metrics(pred[portion], ref[portion])))
                if name == "raw_zero":
                    repeated = np.broadcast_to(pred[:n], test.shape)
                    scores.append(dict(**key, target="test64", **metrics(repeated, test)))
    for name, rows in (("scores", scores), ("codes", coordinates), ("bends", bends),
                       ("checks", checks)):
        train.write_csv(out/(name+".csv"), rows)
    np.savez_compressed(out/"signals.npz", **signals)


def main():
    from .zero_latent_plots import render

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Round-31 checkpoint root")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    evaluate(args.root, args.out)
    render(args.out)


if __name__ == "__main__":
    main()
