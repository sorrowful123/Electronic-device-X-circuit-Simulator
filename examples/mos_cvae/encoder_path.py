"""Round 34. Trace raw P7 encoder posteriors across a fixed sample's geometry."""
import argparse
from pathlib import Path

import numpy as np
import torch

from . import curve_vae as cv, process_dc as dc, process_study as study, train

FIELDS = ("mu1", "mu2", "mu3", "sigma1", "sigma2", "sigma3")


def designs():
    """Nominal W, L in micrometres. The short path keeps W/L fixed."""
    a, b = (10., .55), (20., 1.)
    def via(c):
        return np.vstack((np.linspace(a, c, 101)[:-1], np.linspace(c, b, 101)))
    return dict(direct=np.linspace(a, b, 201), width_first=via((20., .55)),
                length_first=via((10., 1.)), local=np.linspace(.95, 1.01, 121)[:, None]*a)


def currents(d, sizes):
    """Regenerate both transfer curves at each design, with no bias-dependent draw."""
    v = cv.grid("obs")
    return np.stack([dc._at_design(d, v, w*1e-6, l*1e-6)[:, 0] for w, l in sizes])


@torch.no_grad()
def posterior(ck, obs):
    x = torch.as_tensor(obs, dtype=torch.float64)
    if x.ndim != 2 or x.shape[1] != 162 or not (torch.isfinite(x) & (x > 0)).all():
        raise ValueError("Expected pairs of positive, finite transfer curves")
    vae = cv.VAE().double().eval()
    vae.load_state_dict(ck["vae"])
    mu, logvar = vae.encode((x.log10()-ck["center"])/ck["scale"])
    z = torch.cat((mu, (.5*logvar).exp()), dim=1)
    if not torch.isfinite(z).all() or not (z[:, 3:] > 0).all():
        raise ArithmeticError("Invalid posterior")
    return z.numpy()


def arc(z):
    return np.r_[0., np.cumsum(np.linalg.norm(np.diff(z, axis=0), axis=1))]


def evaluate(root, out):
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=True)
    path = study.folder(root, "P7")
    raw = study.read(path, "full", "P7")
    d, training = raw["test_card"][0], raw["train_obs"]
    routes = designs()
    sizes, reverse = np.unique(np.vstack(list(routes.values())), axis=0, return_inverse=True)
    obs = currents(d, sizes)
    np.testing.assert_allclose(obs[reverse.ravel()[0]], raw["test_obs"][0, :, 0], rtol=1e-12)
    outside = ((obs < training.min(0)) | (obs > training.max(0))).sum(1)
    idx = np.split(reverse.ravel(), np.cumsum([len(wl) for wl in routes.values()])[:-1])
    rows, summary = [], []
    for seed in cv.SEEDS:
        ck = torch.load(cv.folder(path, "full")/f"s{seed}"/"model.pt",
                        map_location="cpu", weights_only=True)
        if (ck["version"], ck["process"], ck["group"], ck["profile"], ck["seed"]) != (
                cv.VERSION, study.VERSION, "P7", "full", seed):
            raise ValueError("Expected the round-33 P7 encoder for this seed")
        z = posterior(ck, obs)
        anchors = posterior(ck, training)
        np.testing.assert_allclose(anchors[:, :3].min(0), ck["lo"].numpy(), atol=1e-10)
        np.testing.assert_allclose(anchors[:, :3].mean(0), ck["prior_mu"].numpy(), atol=1e-10)
        for (route, wl), ids in zip(routes.items(), idx, strict=True):
            values = z[ids]
            mu, sigma = values[:, :3], values[:, 3:]
            # For diagonal Gaussians the concatenated Euclidean distance is W2.
            distance = arc(values)
            chord = np.linalg.norm(values[-1]-values[0])
            summary.append(dict(seed=seed, route=route, points=len(wl),
                                mu_length=arc(mu)[-1], sigma_length=arc(sigma)[-1],
                                length=distance[-1], chord=chord,
                                half_fraction=distance[len(wl)//2]/distance[-1],
                                max_outside=int(outside[ids].max())))
            for i, ((w, l), point) in enumerate(zip(wl, values, strict=True)):
                rows.append(dict(seed=seed, route=route, step=i, t=i/(len(wl)-1),
                                 W_um=w, L_um=l, actual_W_um=w*(1+d[2]), actual_L_um=l*(1+d[3]),
                                 **dict(zip(FIELDS, point, strict=True)), arc=distance[i],
                                 outside=int(outside[ids[i]])))
    train.write_csv(out/"paths.csv", rows)
    train.write_csv(out/"summary.csv", summary)
    return rows


def main():
    from .encoder_path_plots import render

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    render(args.out, evaluate(args.root, args.out))


if __name__ == "__main__":
    main()
