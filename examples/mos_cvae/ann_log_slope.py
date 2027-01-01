"""Round 24. Change only the drain term of the single-device M objective."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from . import ann_coverage as coverage, model, single_device as single, train

ARMS = ("A", "B", "C", "BC")
I0 = 1e-12  # A, the existing asinh current scale
G0 = 1e-6   # S, round 22's threshold for substantial negative gds
H = .01     # V, for the diagnostic only


def log_center(left, center, right, h):
    """Positive-current central stencil, in amperes and volts."""
    x, y, z = np.broadcast_arrays(left, center, right)
    if not np.isfinite(h) or h <= 0 or any(not np.all(np.isfinite(i) & (i > 0)) for i in (x, y, z)):
        raise ValueError("Log stencil requires positive finite currents and step")
    return y*np.log1p((z-x)/x)/(2*h)


def ratio(i, g):
    return g/torch.sqrt(i.square()+I0**2)


def scales(calibration):
    sc = single.scales(calibration)
    i, g = calibration["y"][..., 1], calibration["j"][..., 1, 1]
    for k, u in (("ratio", ratio(i, g)), ("asinh", torch.asinh(g/G0))):
        sc[k] = u.square().mean().sqrt().clamp_min(1e-12)
    return sc


def drain_error(i, g, ref_i, ref_g, sc, arm):
    if arm == "B":
        return ((ratio(i, g)-ratio(ref_i, ref_g))/sc["ratio"]).square()
    if arm == "C":
        return ((torch.asinh(g/G0)-torch.asinh(ref_g/G0))/sc["asinh"]).square()
    if arm == "BC":
        return .5*sum(drain_error(i, g, ref_i, ref_g, sc, k) for k in ("B", "C"))
    raise ValueError(arm)


def loss(net, b, sc, arm, training=False):
    if arm == "A":
        return single.loss(net, b, sc, training=training)
    z, _ = single.latent(net, b, sc)
    pred, jac = net.decoder.stamp(z, b["c"], b["v"], b["temp"], training=training)
    i, g = pred[..., 1], jac[..., 1, :]
    y, j = b["y"], b["j"]
    target = y[..., 1]
    ref = j[..., 1, :]
    # Keep the other three signed derivatives, including the source derivative.
    squared = ((g-ref)/sc["g"]).square()
    drain = drain_error(i, g[..., 1], target, ref[..., 1], sc, arm)
    return dict(q=((pred[..., 4:]-y[..., 4:])/sc["q"]).square().mean(),
                cap=.25*((jac[..., 4:, :]-j[..., 4:, :])/sc["cap"]).square().mean(),
                linear=((i-target)/sc["i"]).square().mean(),
                log=((torch.asinh(i/I0)-torch.asinh(target/I0))/4).square().mean(),
                g=(squared[..., 0]+drain+squared[..., 2]+squared[..., 3]).mean()/4,
                mono=25*model.monotonicity(g[..., 1], sc["g"][1]))


def checkpoint(root, profile, arm, seed):
    if arm == "A":
        return coverage.check_run(root, profile, "random", seed, "tanh")[0]
    if arm not in ARMS:
        raise ValueError(arm)
    return coverage.directory(root, profile)/"log-slope"/f"{arm}-{seed}.pt"


def fit(root, profile, arm, seed, device="cpu"):
    torch.set_num_threads(1)
    if arm == "A":
        return coverage.fit(root, profile, "random", seed, device)
    path = checkpoint(root, profile, arm, seed)
    steps, period = coverage.PROFILES[profile][-2:]
    meta = dict(version=single.VERSION, experiment="log-slope01", profile=profile,
                arm="D", task="M", sampling="random", seed=seed, objective=arm, i0=I0, g0=G0)
    if path.is_file():
        saved = torch.load(path, weights_only=True, map_location="cpu")
        if any(saved.get(k) != v for k, v in meta.items()) or saved["history"][-1]["step"] != steps:
            raise ValueError(f"Incompatible weights at {path}")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    sc = scales(coverage.read(root, profile, "sparse", device))
    tr = coverage.read(root, profile, "random", device)
    val = coverage.read(root, profile, "val", device)
    net = single.build("D", "M", seed).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=.002)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00002)
    history, running, best = [], 0., np.inf
    order = torch.as_tensor(coverage.schedule(tr["v"].shape[1], steps, seed), device=device)
    for step, idx in enumerate(order, 1):
        batch = {k: v[:, idx] if k in ("v", "temp", "y", "j") else v for k, v in tr.items()}
        opt.zero_grad(set_to_none=True)
        total = sum(loss(net, batch, sc, arm, training=True).values())
        total.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5., error_if_nonfinite=True)
        opt.step()
        running += total.detach()
        if step % period == 0:
            terms = {k: float(v) for k, v in loss(net, val, sc, arm).items()}
            score = sum(terms.values())
            if not np.isfinite(score):
                raise FloatingPointError("Nonfinite validation score")
            history.append(dict(step=step, train=float(running/period), val=score, **terms))
            running = 0.
            if score < best:
                best = score
                state = {k: p.detach().cpu().clone() for k, p in net.state_dict().items()}
        scheduler.step()
    train.save(path, dict(**meta, state=state, scales=sc, history=history))
    print(arm, seed, "best step", min(history, key=lambda r: r["val"])["step"], flush=True)
    return path


def run(root, profile="pilot", seeds=coverage.SEEDS, workers=1, device="cpu"):
    if workers < 1 or (device != "cpu" and workers != 1):
        raise ValueError("Use positive workers, one on GPU")
    torch.set_num_threads(1)
    coverage.prepare(root, profile)
    jobs = [(root, profile, a, seed, device) for a in ARMS for seed in dict.fromkeys(seeds)]
    if workers == 1:
        for job in jobs:
            fit(*job)
    else:
        with ProcessPoolExecutor(workers) as pool:
            tasks = [pool.submit(fit, *job) for job in jobs]
            for task in tasks:
                task.result()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--profile", choices=coverage.PROFILES, default="pilot")
    parser.add_argument("--seeds", type=int, nargs="+", default=coverage.SEEDS)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    run(**vars(parser.parse_args()))
