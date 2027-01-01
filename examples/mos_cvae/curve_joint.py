"""Round 26. Jointly train a two-curve encoder and the voltage-conditioned current ANN."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import curve_dense as dense, curve_gds as gd, curve_vae as cv
from .train import save

RUN = "curve-joint01"
ARMS = ("joint", "joint_mono")
BETA = 1.e-4


class Joint(nn.Module):
    def __init__(self, seed, device):
        super().__init__()
        torch.manual_seed(seed)
        self.encoder = cv.curve_encoder().double().to(device)
        self.decoder = gd.initial(seed+10000, device, shifted=True)

    def posterior(self, x):
        mu, lv = self.encoder(x).chunk(2, -1)
        return mu, lv.clamp(-16., 8.)

    def codes(self, x):
        # Fixed affine map sends the prior's ±3 SD to [0, 1] without clipping.
        return .5+self.posterior(x)[0]/6.

    def draw(self, x, i, eps):
        mu, lv = self.posterior(x)
        z = mu+(lv*.5).exp()*eps
        kl = .5*(mu.square()+lv.exp()-1.-lv).sum(-1)
        # Repeated queries of one device share a single posterior draw in a batch.
        return .5+z[i]/6., kl[i].mean()


def checkpoint(root, profile, seed, arm):
    return Path(root)/RUN/profile/f"s{seed}"/(arm+".pt")


def load(root, profile, seed, arm):
    ck = torch.load(checkpoint(root, profile, seed, arm), weights_only=True, map_location="cpu")
    if (ck["version"], ck["profile"], ck["seed"], ck["arm"]) != (RUN, profile, seed, arm):
        raise ValueError("Mismatched joint checkpoint")
    return ck


def prepare(raw, slopes, extra, device):
    grid = torch.from_numpy(np.vstack((cv.grid("obs"), cv.grid("extra")))).to(device)
    x, val = [torch.from_numpy(raw[s+"_obs"]).to(device).log10() for s in ("train", "val")]
    center = x.mean(0)
    std = x.std(0, unbiased=False).clamp_min(1.e-12)
    scale = torch.from_numpy(slopes["train"]).to(device).square().mean().sqrt().clamp_min(1.e-12)

    def points(split, obs):
        v = grid.expand(len(obs), -1, -1)
        current = np.hstack((raw[split+"_obs"], raw[split+"_extra"]))
        current = torch.from_numpy(current).to(device)
        slope = torch.from_numpy(slopes[split]).to(device)
        if split == "train":
            rnd = torch.from_numpy(extra).to(device)
            v = torch.cat((v, rnd[..., :2]), 1)
            current = torch.cat((current, rnd[..., 2]), 1)
            slope = torch.cat((slope, rnd[..., 4]), 1)
        return (obs-center)/std, v, (current/v[..., 1]).log10(), slope

    return center, std, scale, points("train", x), points("val", val)


def validation(net, val, scale):
    x, v, target, gds = val
    with torch.no_grad():
        z = net.codes(x)[:, None].expand(-1, v.shape[1], -1)
        return gd.objective(net.decoder, v, z, target, gds, scale, False)


def train(root, profile, seed, raw, slopes, extra, device="cpu"):
    center, std, scale, (x, v, target, slope), val = prepare(raw, slopes, extra, device)
    smoke = profile == "smoke"
    for arm in ARMS:
        path = checkpoint(root, profile, seed, arm)
        if path.exists():
            load(root, profile, seed, arm)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        mono = dense.MONO if arm == "joint_mono" else 0.
        noise = torch.Generator(device=device).manual_seed(seed+26000)
        net = Joint(seed, device)
        groups = [dict(params=net.encoder.parameters(), lr=.001),
                  dict(params=net.decoder.parameters(), lr=.005)]
        history = []
        step = 0

        def objective(check):
            nonlocal step
            if check:
                return validation(net, val, scale)
            step += 1
            i = torch.randint(len(v), (256,), device=device)
            j = torch.randint(v.shape[1], (256,), device=device)
            eps = torch.randn(len(x), 3, dtype=x.dtype, device=device, generator=noise)
            z, kl = net.draw(x, i, eps)
            loss = gd.objective(net.decoder, v[i, j], z, target[i, j], slope[i, j],
                                scale, True, mono=mono, joint=True)
            beta = BETA*min(1., step/(1 if smoke else 4000))
            return loss+beta*kl

        state = cv.optimize(net, objective, arm, history, smoke, groups=groups)
        save(path, dict(version=RUN, profile=profile, seed=seed, arm=arm, state=state,
                        center=center.cpu(), std=std.cpu(), scale_S=scale.item(), points=v.shape[1],
                        mono=mono, beta=BETA, gds_weight=gd.WEIGHT, history=history))
        print(seed, arm, min(h["val"] for h in history), flush=True)


def run(root, profile, seeds, workers=1, device="cpu", evaluate_only=False):
    torch.set_num_threads(1)
    raw = cv.generate(root, profile, workers)
    rnd = dense.samples(root, profile, workers)
    if not evaluate_only:
        slopes = gd.labels(root, profile, raw, workers)
        for seed in seeds:
            train(root, profile, seed, raw, slopes, rnd["train"], device)
            # Only the reference arms require a separate reconstruction VAE.
            dense.train(root, profile, seed, raw, slopes, rnd["train"], device)
    from .curve_joint_report import report
    return report(root, profile, seeds, raw, rnd["test"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--profile", choices=("full", "smoke"), default="full")
    p.add_argument("--seeds", nargs="+", type=int, default=cv.SEEDS)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--evaluate-only", action="store_true")
    args = p.parse_args()
    run(args.root, args.profile, tuple(dict.fromkeys(args.seeds)), args.workers,
        args.device, args.evaluate_only)


if __name__ == "__main__":
    main()
