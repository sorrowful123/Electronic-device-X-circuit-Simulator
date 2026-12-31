"""Round 17. Five current-only output laws for one intrinsic V1.1 NMOS."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import single_device as old
from .train import save

ARMS = "ABCDE"
N = 12
VERSION = "heads01"
SEEDS = (21, 22, 23)
PROFILES = (*old.SIZES, "dense")


def base_profile(profile):
    return "pilot" if profile == "dense" else profile


def train_biases(profile):
    if profile != "dense":
        return old.biases(profile, "train")
    # Extend the same scrambled Sobol design, keeping its first 1024 rows.
    grid = torch.quasirandom.SobolEngine(4, scramble=True, seed=3100)
    g, d, b, region = grid.draw(4096, dtype=torch.float64).numpy().T
    return np.column_stack((g*np.where(region < .25, 1.5, 3.3),
                            d*np.where((region >= .25) & (region < .5), .15, 3.3),
                            3.3*b, np.full(len(g), old.data.T0)))


def samples(root, profile, split):
    if profile != "dense" or split != "train":
        return old.samples(root, base_profile(profile), split, False)
    path = root/VERSION/profile/"single-train.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        old._write_samples(path, np.zeros((1, 2)), train_biases(profile))
    return old._read_samples(path)


class Current(nn.Module):
    """V in G,D,B,S order, result in A. Only D and E enforce gds >= 0."""
    def __init__(self, arm, seed, activation="tanh"):
        super().__init__()
        if arm not in tuple(ARMS):
            raise ValueError(arm)
        if activation not in ("tanh", "silu"):
            raise ValueError(activation)
        self.activation = activation
        self.arm = arm
        # Pair round 14's exact hidden-layer draws and the first readout row.
        original = old.build("D", "II", seed).decoder.layers
        self.layers = original[:-1]
        constants = [0.] * 4 + old.data.conditions(0)[1:].tolist() + [1.]
        self.register_buffer("fixed", torch.tensor(constants, dtype=torch.float64))
        size = 1 if arm in "ABC" else 3*N+1
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.random.default_generator.manual_seed(17000+seed)
            self.out = nn.Linear(128, size, dtype=torch.float64)
            if size == 1:
                self.out.weight.copy_(original[-1].weight[:1])
                self.out.bias.zero_()
            else:
                # Start both conditional families with the same current scales.
                nn.init.xavier_uniform_(self.out.weight)
                self.out.weight[1+N:].mul_(.1)
                self.out.bias.zero_()
                centers = torch.linspace(.05, 2.25, N, dtype=torch.float64)
                if arm == "D":
                    self.out.bias[1+N:1+2*N].copy_(-2*centers)
                    self.raw_slope = nn.Parameter(torch.full_like(centers, 1.85))
                    self.raw_mix = nn.Parameter(4.5*torch.eye(N, dtype=centers.dtype)-4.)
                else:
                    self.out.bias[1+N:1+2*N].copy_(centers)
                    self.out.bias[1+2*N:].fill_(-.7)

    def forward(self, v):
        gate, drain, body, source = v.unbind(-1)
        d = drain-source
        if self.arm in "DE":
            # A drain-dependent conditioner would invalidate the sign proof.
            signals = gate-source, body-source, torch.zeros_like(d)
        else:
            mid = (drain+source)*.5
            signals = gate-mid, body-mid, d.square() if self.arm == "C" else d
        x = torch.cat((self.fixed.expand(*d.shape, -1), torch.stack(signals, -1)), -1)
        act = F.silu if self.activation == "silu" else torch.tanh
        x = act(self.layers[0](x))
        for i in range(1, len(self.layers), 2):
            x = x + act(self.layers[i+1](act(self.layers[i](x))))
        h = self.out(x)
        if self.arm == "A":
            return 1e-3*h[..., 0]
        if self.arm == "B":
            return 1e-12*h[..., 0].sinh()
        if self.arm == "C":
            return d*(1e-3*F.softplus(h[..., 0]))

        floor = 2e-5*F.softplus(h[..., 0])
        amplitude, b, t = h[..., 1:].chunk(3, -1)
        amps = 1e-3/N*F.softplus(amplitude)
        if self.arm == "D":
            # Monotone 1 -> N -> N path with gate and body dependent offsets.
            slope, mix = F.softplus(self.raw_slope), F.softplus(self.raw_mix)
            def features(u):
                return (F.linear(u.tanh(), mix)+t).tanh()
            delta = features(d[..., None]*slope+b)-features(b)
        else:
            width = .02+F.softplus(t)
            delta = ((d[..., None]-b)/width).tanh()-(-b/width).tanh()
        return floor*d+(amps*delta).sum(-1)


def response(net, v, training=False):
    v = v.detach().requires_grad_(True)
    i = net(v)
    g = torch.autograd.grad(i.sum(), v, create_graph=training)[0]
    return (i, g) if training else (i.detach(), g)


def objective(net, batch, scales, use_g, training):
    v = batch["v"]
    if use_g:
        i, g = response(net, v, training)
    else:
        i = net(v)
    y = batch["y"][..., 1]
    terms = dict(linear=((i-y)/scales["i"]).square().mean(),
                 log=((torch.asinh(i/1e-12)-torch.asinh(y/1e-12))/4).square().mean())
    if use_g:
        terms["g"] = ((g-batch["j"][..., 1, :])/scales["g"]).square().mean()
    return terms


def location(root, profile, arm, seed, use_g, activation="tanh"):
    suffix = "" if activation == "tanh" else f"-{activation}"
    return root/VERSION/profile/f"s{seed}"/f"{'IG' if use_g else 'I'}-{arm}{suffix}.pt"


def restore(path, device="cpu"):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["version"] != VERSION:
        raise ValueError("Checkpoint version mismatch")
    # Checkpoints from round 17 used only Tanh.
    model = Current(saved["arm"], saved["seed"], saved.setdefault("activation", "tanh"))
    model.load_state_dict(saved["state"])
    return model.to(device).eval(), saved


def fit(root, profile, arm, seed, use_g, device="cpu", activation="tanh"):
    path = location(root, profile, arm, seed, use_g, activation)
    steps, period = old.SIZES[base_profile(profile)][2:]
    meta = dict(version=VERSION, profile=profile, arm=arm, seed=seed, use_g=use_g,
                activation=activation)
    if path.exists():
        _, ck = restore(path)
        if any(ck[k] != v for k, v in meta.items()) or ck["history"][-1]["step"] != steps:
            raise ValueError(f"Inconsistent checkpoint {path}")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)

    def read(split):
        b = samples(root, profile, split)
        return {k: b[k].to(device) for k in (("v", "y", "j") if use_g else ("v", "y"))}

    tr, val = read("train"), read("val")
    scales = {"i": tr["y"][..., 1].square().mean().sqrt().clamp_min(1e-12)}
    if use_g:
        scales["g"] = tr["j"][..., 1, :].square().mean((0, 1)).sqrt().clamp_min(1e-12)
    net = Current(arm, seed, activation).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00002)
    best, running, history = math.inf, 0., []
    for step, batch in enumerate(old.batches(tr, seed, steps, device), 1):
        opt.zero_grad(set_to_none=True)
        loss = sum(objective(net, batch, scales, use_g, True).values())
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5., error_if_nonfinite=True)
        opt.step()
        running = running+loss.detach()
        if step % period == 0:
            terms = {k: float(t.detach()) for k, t in objective(net, val, scales, use_g, False).items()}
            score = sum(terms.values())
            if not math.isfinite(score):
                raise FloatingPointError(f"{path} at {step}")
            history.append(dict(step=step, train=float(running/period), val=score, **terms))
            running = 0.
            if score < best:
                best, best_step = score, step
                state = {k: t.detach().cpu().clone() for k, t in net.state_dict().items()}
        schedule.step()
    save(path, dict(**meta, state=state, best_step=best_step, history=history))
    return path


def _job(args):
    path = fit(*args)
    _, saved = restore(path)
    print(path, saved["best_step"], min(row["val"] for row in saved["history"]), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--profile", choices=PROFILES, default="pilot")
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    a = p.parse_args()
    if a.device == "cuda" and a.workers != 1:
        p.error("Use a single worker for CUDA")
    torch.set_num_threads(1)
    for split in ("train", "val"):
        samples(a.root, a.profile, split)
    jobs = [(a.root, a.profile, arm, seed, use_g, a.device)
            for use_g in (True, False) for arm in ARMS for seed in dict.fromkeys(a.seeds)]
    if a.workers == 1:
        for job in jobs:
            _job(job)
    else:
        with ProcessPoolExecutor(a.workers) as pool:
            list(pool.map(_job, jobs))


if __name__ == "__main__":
    main()
