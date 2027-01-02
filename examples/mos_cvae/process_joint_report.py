"""Round 35. Compare both training procedures on the same devices and biases."""
import argparse
from pathlib import Path

import numpy as np
import torch

from . import curve_dense as dense, curve_dense_report as metrics, curve_joint_report as jr
from . import curve_vae as cv, process_dc as dc, process_joint as pj, process_study as study
from . import small_ann as ann, small_ann_report as report, train


def _models(root, profile, group, seed, raw):
    path = study.folder(root, group)
    ck = torch.load(cv.folder(path, profile)/f"s{seed}"/"model.pt",
                    map_location="cpu", weights_only=True)
    if (ck["process"], ck["profile"], ck["group"], ck["seed"], ck["version"]) != (
            study.VERSION, profile, group, seed, cv.VERSION):
        raise ValueError("Mismatched two-stage encoder")
    vae = cv.VAE().double().eval()
    vae.load_state_dict(ck["vae"])
    baseline, state = ann.restore(path, profile, "device", study.ARM, seed)
    joint, paired = pj.restore(root, profile, group, seed)
    center, std, _, training, val = pj.prepare(raw)
    test = (torch.from_numpy(raw["test_obs"][..., 0]).log10()-center)/std
    for method, encoder, net, model, stats in (
            ("two", vae.encode, baseline, state, ck),
            ("joint", joint.posterior, joint.decoder, paired, paired)):
        torch.testing.assert_close(center, stats["center"])
        torch.testing.assert_close(std, stats["scale" if method == "two" else "std"])

        def code(mu):
            return (mu-ck["lo"])/ck["span"] if method == "two" else .5+mu/6.

        with torch.no_grad():
            mu, lv = encoder(test)
            codes = code(mu)
            batches = [(v[0], code(encoder(x)[0]), y, g) for x, v, y, g in (training, val)]
            kl = .5*(mu**2+lv.exp()-lv-1).mean(0)
            train_mu, train_lv = encoder(training[0])
            train_kl = .5*(train_mu**2+train_lv.exp()-train_lv-1).mean(0)
            rank = train_kl.argsort().argsort()+1
            posterior = [dict(dim=j+1, rank=rank[j].item(), train_kl=train_kl[j].item(),
                              kl_nats=kl[j].item(), sd_mu=mu[:, j].std().item(),
                              mean_sigma=(lv[:, j]/2).exp().mean().item()) for j in range(3)]
        # The validation criterion uses the deterministic mean and excludes KL.
        audit = report._audit(net, model, batches)
        if audit["fd_S"] > 1.e-10:
            raise ArithmeticError("Current derivatives disagree with finite differences")
        yield method, net, codes, model["history"], audit, posterior, batches[0][1].mean(0)


def _centered(truth, pred):
    y, p = truth-truth.mean(0), pred-pred.mean(0)
    r2 = 1-((p-y)**2).sum((0, 1))/(y**2).sum((0, 1))
    return dict(zip(("id_r2", "gm_r2", "gds_r2"), r2, strict=True))


def decompose(error):
    """Split fixed-bias gds MSE into the average curve and device deviations."""
    bias = error.mean(axis=0)
    common = np.mean(bias**2)
    variation = np.mean((error-bias)**2)
    total = common+variation
    return dict(bias_rms_uS=np.sqrt(common)*1.e6, device_rms_uS=np.sqrt(variation)*1.e6,
                bias_fraction=common/total if total else 0.)


def _turns(pts, signal):
    # Average devices first. Report shape independently for every seed.
    curve = signal[:, 67:134, 2]*1e6
    return dict(**jr.turning(pts[67:134, 0], curve.mean(0)),
                fall_count=int((curve[:, 58] > curve[:, 64]).sum()))


def evaluate(root, out, profile="full", seeds=cv.SEEDS, groups=tuple(dc.GROUPS)):
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=True)
    pts = cv.grid("probe")
    records = {k: [] for k in ("scores", "checks", "history", "posterior", "turns", "spread", "error_parts")}
    signals = dict(bias=pts)
    for group in groups:
        raw = study.read(study.folder(root, group), profile, group)
        random = np.stack([dense.biases(profile, "test", i) for i in range(len(raw["test_obs"]))])
        ref = raw["test_probe"]
        signals[group+"_ref"] = ref
        records["turns"].append(dict(group=group, method="ref", seed=0, **_turns(pts, ref)))
        for seed in seeds:
            for method, net, codes, history, audit, posterior, center in _models(root, profile, group, seed, raw):
                key = dict(group=group, method=method, seed=seed)
                records["checks"].append(dict(**key, **audit))
                records["history"].extend(dict(**key, **h) for h in history)
                pred = report._response(net, pts, codes)
                if np.any(pred[:, pts[:, 1] == 0, 0] != 0):
                    raise ArithmeticError("Nonzero current at zero drain voltage")
                signals[f"{group}_{method}_{seed}"] = pred
                records["spread"].append(dict(**key, **_centered(ref, pred)))
                # Clamp one posterior coordinate to its training mean. This is
                # a sensitivity check with fixed weights, not a retrained model.
                for j, info in enumerate(posterior):
                    clamped = codes.clone()
                    clamped[:, j] = center[j]
                    changed = report._response(net, pts, clamped)
                    delta = 1.e6*np.sqrt(np.mean((pred[..., 2]-changed[..., 2])**2))
                    records["posterior"].append(dict(**key, **info, delta_gds_uS=delta,
                        clamped_gds_r2=_centered(ref, changed)["gds_r2"]))
                records["turns"].append(dict(**key, **_turns(pts, pred)))
                sweeps = list(report._splits("probe", ref, pred))
                # 2.50 to 3.30 V at VDS=1.8 V, plus independent random test biases.
                sweeps.append(("high", ref[:, 117:134], pred[:, 117:134]))
                sweeps.append(("random", raw["test_random"], report._response(net, random, codes)))
                for sweep, actual, estimate in sweeps:
                    if sweep != "random":  # random voltages differ from device to device
                        records["error_parts"].append(dict(**key, sweep=sweep.lower(),
                            **decompose(estimate[..., 2]-actual[..., 2])))
                    records["scores"].append(dict(**key, arm=f"{group}_{method}", sweep=sweep.lower(),
                                                   **metrics.metrics(estimate, actual)))
    records["summary"] = metrics.aggregate(records["scores"])
    for name, rows in records.items():
        train.write_csv(out/(name+".csv"), rows)
    np.savez_compressed(out/"signals.npz", **signals)


def main():
    from .process_joint_plots import render
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    evaluate(args.root, args.out)
    render(args.out)


if __name__ == "__main__":
    main()
