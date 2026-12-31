"""Evaluate a fixed per-device code on calibration and unseen bias sweeps."""
import numpy as np
import torch

from . import curve_vae as cv
from .train import write_csv


def scores(pred, ref):
    if not np.isfinite(pred).all():
        raise ArithmeticError("Nonfinite ANN predictions")
    err = pred-ref
    rmse = np.sqrt(np.mean(err**2, axis=(0, 1)))
    norm = rmse/np.max(abs(ref), axis=(0, 1))
    centered = err[..., 0]-err[..., 0].mean(0)
    var = np.mean(np.var(ref[..., 0], axis=0))
    pos = ref[..., 0] > 0
    log_err = np.log10(pred[..., 0][pos])-np.log10(ref[..., 0][pos])
    return dict(id_nrmse=norm[0], gm_nrmse=norm[1], gds_rmse_S=rmse[2],
                log_rmse_dec=np.sqrt(np.mean(log_err**2)),
                variation_r2=1-np.mean(centered**2)/var,
                negative=int((pred[..., 2] < -1e-11).sum()), count=pos.size)


def audit(net, code):
    v = torch.from_numpy(cv.grid("probe")[::7])
    z = code[:1].expand(len(v), -1)
    pred = cv.response(net, v, z)
    h = 2.e-5
    with torch.no_grad():
        diff = []
        for dv in torch.eye(2, dtype=v.dtype)*h:
            diff.append((net(v-2*dv, z)-8*net(v-dv, z)+8*net(v+dv, z)
                         -net(v+2*dv, z))/(12*h))
        err = torch.stack(diff, -1)-pred[:, 1:]
    return dict(fd_S=err.abs().max().item(), probes=len(v))


def identify(ck, raw):
    net = cv.VAE().double()
    net.load_state_dict(ck["vae"])
    def standardize(i):
        return (torch.from_numpy(i).log10()-ck["center"])/ck["scale"]
    xt = standardize(raw["train_obs"])
    x = standardize(raw["test_obs"][..., 0])
    with torch.no_grad():
        mu = net.encode(x)[0]
        train_mu = net.encode(xt)[0]
        pred = net.decode(mu)
        code = (mu-ck["lo"])/ck["span"]
        recon = 10.**(pred*ck["scale"]+ck["center"])
        r2 = 1-(x-pred).square().mean()/x.var(0, unbiased=False).mean()
    # Readout is diagnostic only. No process label enters VAE or ANN training.
    def design(z):
        return np.column_stack((np.ones(len(z)), z.numpy()))
    w = np.linalg.lstsq(design(train_mu), raw["train_card"], rcond=None)[0]
    test = raw["test_card"]
    r = 1-np.mean((design(mu)@w-test)**2, axis=0)/test.var(0)
    stats = dict(recon_r2=r2.item(), ref_r2=r[0], mobility_r2=r[1],
                 **{f"sd{k+1}": float(s) for k, s in enumerate(ck["prior_sd"])})
    return code, recon.numpy(), stats


def evaluate(root, profile, seeds, raw):
    folder = cv.folder(root, profile)
    rows, latent, checks, prior, histories = [], [], [], [], []
    truth = raw["prior_prior"]
    eps = torch.from_numpy(np.random.default_rng(639).standard_normal((len(truth), 3)))
    for seed in seeds:
        dest = folder/f"s{seed}"
        ck = torch.load(dest/"model.pt", map_location="cpu", weights_only=True)
        if (ck["profile"], ck["seed"], ck["version"]) != (profile, seed, cv.VERSION):
            raise ValueError("Run metadata mismatch")
        histories.extend(dict(seed=seed, **h) for h in ck["history"])
        code, recon, stats = identify(ck, raw)
        latent.append(dict(seed=seed, **stats))
        # Match the marginal Gaussian means and SDs of training device codes.
        mc = (eps*ck["prior_sd"]+ck["prior_mu"]-ck["lo"])/ck["span"]
        out = dict(code=code.numpy(), recon=recon, mc=mc.numpy())
        for arm in cv.ARMS:
            meta = dict(seed=seed, arm=arm)
            ann = cv.Current().double()
            ann.load_state_dict(ck["models"][arm])
            checks.append(dict(**meta, **audit(ann, code)))
            for kind in ("obs", "probe"):
                v = torch.from_numpy(cv.grid(kind))
                v = v.expand(len(code), -1, -1)
                z = code[:, None].expand(-1, v.shape[1], -1)
                ref = raw["test_"+kind]
                pred = cv.response(ann, v, z).numpy()
                if np.any(pred[..., 0][v[..., 1].numpy() == 0] != 0):
                    raise ArithmeticError("Nonzero current at zero drain bias")
                out[f"{arm}_{kind}"] = pred
                rows.append(dict(**meta, sweep=kind, **scores(pred, ref)))
                names = ("VD0.05", "VD3.3") if kind == "obs" else cv.SWEEPS
                for name, a, b in zip(names, np.split(pred, len(names), axis=1),
                                       np.split(ref, len(names), axis=1)):
                    rows.append(dict(**meta, sweep=name, **scores(a, b)))
            v = torch.from_numpy(cv.grid("prior")).expand(len(mc), -1, -1)
            with torch.no_grad():
                draws = ann(v, mc[:, None].expand(-1, len(cv.PROBES), -1)).numpy()
            out[arm+"_mc"] = draws
            for (vg, vd), sim, actual in zip(cv.PROBES, draws.T, truth.T):
                sd = actual.std(ddof=1)
                prior.append(dict(**meta, vg=vg, vd=vd, ref_A=actual.mean(), pred_A=sim.mean(),
                                  mean_shift_sd=(sim.mean()-actual.mean())/sd,
                                  sd_ratio=sim.std(ddof=1)/sd,
                                  w1_sd=np.abs(np.sort(sim)-np.sort(actual)).mean()/sd))
        if not all(np.isfinite(a).all() for a in out.values()):
            raise ArithmeticError("Nonfinite simulation")
        np.savez_compressed(dest/"signals.npz", **out)
    for key, table in (("history", histories), ("scores", rows), ("latent", latent),
                       ("audit", checks), ("prior", prior)):
        write_csv(folder/(key+".csv"), table)
    return folder
