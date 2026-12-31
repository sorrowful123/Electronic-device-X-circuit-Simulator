"""Intrinsic CVAE. All tensors use SI, terminal order G,D,B,S, inputs [device, point, ...]."""
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from .data import N_OBS, T0


def features(y):
    obs = y[:, :N_OBS]
    return torch.cat((torch.asinh(obs[:, :, 1:2] / 1e-12), obs[:, :, 4:7]), -1).flatten(1)


def fit_scales(train):
    """Fit on TRAIN only. Center observation vectors within design to resolve mismatch."""
    x = features(train["y"])
    ids = train["group"].unique(sorted=True)
    groups = [x[train["group"] == k] for k in ids]
    floor = x.new_tensor([1e-6, 1e-22, 1e-22, 1e-22]).repeat(N_OBS)

    def rms(y, minimum):
        return y.square().mean((0, 1)).sqrt().clamp_min(minimum)

    return dict(offset=int(ids[0]), mean=torch.stack([a.mean(0) for a in groups]),
                std=torch.stack([a.std(0, unbiased=False).maximum(floor) for a in groups]),
                i=rms(train["y"][..., 1], 1e-12), q=rms(train["y"][..., 4:], 1e-22),
                g=rms(train["j"][..., 1, :], 1e-12),
                cap=rms(train["j"][..., 4:, :], 1e-22))


ANCHOR = 10  # s*VGS=1.5, s*VDS=1.8, VSB=0, T=T0, chosen before training
OBS_WIDTH = {"A": 1, "B": 5, "C": N_OBS, "D": 4*N_OBS, "E": 5}


def observations(batch, scales, anchor=ANCHOR):
    protocol = scales.get("protocol")
    if protocol in ("A", "B", "E"):
        # Only E uses a per-design, per-bias current reference.
        rows = torch.arange(len(batch["y"]), device=batch["y"].device)
        current = batch["y"][rows, anchor, 1:2]
        x = torch.asinh(current / 1e-12) / 10.
        if protocol == "A":
            return x
        if protocol == "E":
            group = batch["group"] - scales.get("offset", 0)
            mean = scales["mean"][group, 4*anchor].unsqueeze(-1)
            std = scales["std"][group, 4*anchor].unsqueeze(-1)
            x = (torch.asinh(current / 1e-12) - mean) / std
        v = batch["v"][rows, anchor]
        return torch.cat((x, (v[:, :3] - v[:, 3:]) / 3.3, batch["temp"][rows, anchor] / T0), -1)

    x = features(batch["y"])
    g = batch["group"] - scales.get("offset", 0)
    x = (x - scales["mean"][g]) / scales["std"][g]
    return x[:, ::4] if protocol == "C" else x


class Decoder(nn.Module):
    def __init__(self, widths=(64, 64, 64), polarity=0, *, residual=False, latent=2):
        super().__init__()
        if polarity not in (0, 1, -1):
            raise ValueError("Use 0 for mixed, +1 for N or -1 for P")
        self.polarity = polarity
        self.widths = tuple(widths)
        self.residual = residual
        if residual and (len(widths) < 3 or len(widths) % 2 == 0 or len(set(widths)) != 1):
            raise ValueError("Residual decoder needs a projection and equal-width two-layer blocks")
        self.latent = latent
        sizes = (latent + (6 if polarity else 7), *self.widths, 4)
        self.layers = nn.ModuleList(nn.Linear(a, b, dtype=torch.float64)
                                    for a, b in zip(sizes, sizes[1:]))
        # None keeps the state of all original tanh checkpoints unchanged.
        self.register_buffer("siren_omega", None)

    def _activate(self, k, u):
        return torch.tanh(u) if self.siren_omega is None else torch.sin(self.siren_omega[k]*u)

    def forward(self, z, c, v, temp, gates=None):
        vg, vd, vb, vs = v.unbind(-1)
        sign = self.polarity or c[:, 0:1]
        mid = (vd + vs) * .5
        d = sign * (vd - vs)
        bias = torch.stack((sign * (vg-mid), sign * (vb-mid), d.square()), -1)
        fixed = torch.cat((z, c), -1)[:, None, :].expand(-1, v.shape[1], -1)
        x = torch.cat((fixed, temp / T0, bias), -1)
        for k, layer in enumerate(self.layers[:-1]):
            if self.residual and k % 2:
                skip = x
            u = layer(x)
            x = self._activate(k, u)
            if gates is not None:
                x = x * gates[k]  # Shared across all devices and operating points.
            if self.residual and k > 0 and k % 2 == 0:
                x = x + skip
        h, m, p, r = self.layers[-1](x).unbind(-1)
        i = (vd - vs) * (1e-3 * F.softplus(h))
        mobile = sign * 1e-14 * F.softplus(m)
        bulk = sign * 1e-14 * F.softplus(p)
        drain = -torch.sigmoid(d*r) * mobile
        return i, mobile + bulk, drain, -bulk

    def stamp(self, z, c, v, temp, *, training=False, gates=None):
        """Four independent VJPs. No interactions across devices or bias rows."""
        def ports(i, qg, qd, qb):
            zero = torch.zeros_like(i)
            return torch.stack((zero, i, zero, -i, qg, qd, qb, -qg-qd-qb), 2)

        with torch.enable_grad():
            voltages = v.detach().requires_grad_(True)
            values = self(z, c, voltages, temp, gates)
            jac = [torch.autograd.grad(t.sum(), voltages, create_graph=training,
                                       retain_graph=training or k < 3)[0]
                   for k, t in enumerate(values)]
            y, j = ports(*values), ports(*jac)
        return (y, j) if training else (y.detach(), j.detach())


def encoder_layers(size, hidden, latent):
    h1, h2 = hidden
    return nn.Sequential(nn.Linear(size, h1), nn.Tanh(), nn.Linear(h1, h2),
                         nn.Tanh(), nn.Linear(h2, 2*latent)).double()


class CVAE(nn.Module):
    def __init__(self, widths=(64, 64, 64), polarity=0, *, residual=False, protocol=None):
        super().__init__()
        self.protocol = protocol
        if protocol is None:
            size, h1, h2, latent = 66 if polarity else 67, 128, 64, 2
        else:
            if not polarity or not residual:
                raise ValueError("Observation experiment requires a split residual model")
            size, h1, h2, latent = OBS_WIDTH[protocol] + 2, 32, 32, 4
        self.encoder = encoder_layers(size, (h1, h2), latent)
        self.decoder = Decoder(widths, polarity, residual=residual, latent=latent)
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def encode(self, x, c):
        mu, logvar = self.encoder(torch.cat((x, c), -1)).chunk(2, -1)
        return mu, logvar.clamp(-16., 8.)


def monotonicity(gds, scale):
    """Squared hinge on signed dID/dVD in SI, valid for the intrinsic study only."""
    return F.relu(-gds / scale).square().mean()


def _variation(err, group):
    """Mean squared normalized current error after removing each group's offset."""
    peers = (group[:, None] == group[None, :]).to(err.dtype)
    return (err - (peers @ err) / peers.sum(1, keepdim=True)).square().mean()


def _with_variation(samples, group):
    """Attach design labels for the training loss only, never to the encoder."""
    if samples["v"].size(1) != 1:
        raise ValueError("Mismatch supervision needs a single observation per device")
    return dict(samples, variation_group=group)


def conductance_loss(error, scale, weights=None):
    """Preserve the original four-terminal mean unless G, D, B weights are supplied."""
    if weights is None:
        return (error / scale).square().mean()
    terms = (error[..., :3] / scale[:3]).square().mean((0, 1))
    return torch.dot(terms, weights)


def losses(model, batch, scales, *, noise=None, training=False, gates=None, start=0, prior=None):
    """Each device owns one latent sample. Validation uses posterior means."""
    mu, logvar = model.encode(batch["x"], batch["c"])
    z = mu if noise is None else mu + torch.exp(.5 * logvar) * noise
    pred, jac = model.decoder.stamp(z, batch["c"], batch["v"][:, start:],
                                    batch["temp"][:, start:], training=training, gates=gates)
    y, j = batch["y"][:, start:], batch["j"][:, start:]
    err, dj = pred-y, jac-j
    # Redundant I_S and identically zero terminal rows are checked separately.
    log_diff = torch.asinh(pred[..., 1] / 1e-12) - torch.asinh(y[..., 1] / 1e-12)
    parts = dict(linear=(err[..., 1] / scales["i"]).square().mean(),
                log=(log_diff / 4.).square().mean(),
                charge=(err[..., 4:] / scales["q"]).square().mean(),
                conductance=conductance_loss(dj[..., 1, :], scales["g"], scales.get("g_weights")),
                capacitance=(dj[..., 4:, :] / scales["cap"]).square().mean(),
                kl=.5 * (mu.square() + logvar.exp() - 1. - logvar).sum(-1).mean())
    if "g_weights" in scales:
        # Store the unweighted terms for auditing the loss and its relative scale.
        gm, gds, gmb = (dj[..., 1, :3].detach()/scales["g"][:3]).square().mean((0, 1))
        parts.update(gm=gm, gds=gds, gmb=gmb)
    if training and "variation_group" in batch:
        # Center within actual shuffled mini-batches, never across unlike biases.
        keys = torch.cat((batch["variation_group"][:, None].to(y.dtype),
                          batch["v"][:, 0], batch["temp"][:, 0]), dim=1)
        _, group = torch.unique(keys, dim=0, return_inverse=True)
        parts["variation"] = _variation(err[..., 1] / scales["i"], group)
    if prior is not None:
        latent, v, temp = prior
        # The unlabelled branch needs only one VJP. Hold z constant across voltages.
        with torch.enable_grad():
            v = v.detach().requires_grad_(True)
            current = model.decoder(latent, batch["c"], v, temp, gates)[0]
            grad = torch.autograd.grad(current.sum(), v, create_graph=training)[0]
        parts["mono_post"] = monotonicity(jac[..., 1, 1], scales["g"][1])
        parts["mono_prior"] = monotonicity(grad[..., 1], scales["g"][1])
    return parts


def objective(parts, beta, wg, wc, mono=0.):
    supervised = (parts["linear"] + parts["log"] + parts["charge"]
                  + wg * parts["conductance"] + wc * parts["capacitance"] + beta * parts["kl"])
    if "variation" in parts:
        supervised = supervised + parts["variation"]
    if mono:
        return supervised + .5 * mono * (parts["mono_post"] + parts["mono_prior"])
    return supervised


def taylor_scores(model, batches, wg, wc, *, mono=0., prior_fn=None):
    """Mean squared gate gradient over calibration batches. No parameter updates."""
    model.eval()
    ref = next(model.parameters())
    gates = [ref.new_ones(w, requires_grad=True) for w in model.decoder.widths]
    total = [torch.zeros_like(g) for g in gates]
    count = 0
    for batch, scales in batches:
        prior = prior_fn(batch) if mono else None
        parts = losses(model, batch, scales, training=True, gates=gates, prior=prior)
        # KL depends on the encoder only. Include the mixed voltage/gate derivatives.
        grads = torch.autograd.grad(objective(parts, 0., wg, wc, mono), gates)
        for score, grad in zip(total, grads):
            score.add_(grad.square())
        count += 1
    if not count or not all(torch.isfinite(s).all() for s in total):
        raise ValueError("Invalid Taylor calibration")
    return [s / count for s in total]


def keep_indices(scores, fraction, minimum=8):
    """Global ranking with a minimum width per layer. Stable tie breaking."""
    widths = [len(s) for s in scores]
    remove = round(sum(widths) * fraction)
    if not 0 < remove <= sum(w - minimum for w in widths) or min(widths) < minimum:
        raise ValueError("Pruning fraction is incompatible with the width floor")
    keep = [set(range(w)) for w in widths]
    ranked = sorted((float(value), layer, unit) for layer, s in enumerate(scores)
                    for unit, value in enumerate(s.cpu().tolist()))
    for _, layer, unit in ranked:
        if len(keep[layer]) > minimum:
            keep[layer].remove(unit)
            remove -= 1
            if remove == 0:
                break
    return [sorted(group) for group in keep]


@torch.no_grad()
def compact(model, keep):
    """Rebuild dense matrices. Slice the next layer's columns and this layer's bias."""
    if model.decoder.residual:
        raise ValueError("Independent channel pruning cannot preserve residual shortcuts")
    new = deepcopy(model)
    decoder = Decoder([len(idx) for idx in keep], model.decoder.polarity).to(next(model.parameters()).device)
    incoming = list(range(model.decoder.layers[0].in_features))
    for src, dst, outgoing in zip(model.decoder.layers, decoder.layers, [*keep, list(range(4))],
                                  strict=True):
        dst.weight.copy_(src.weight[outgoing][:, incoming])
        dst.bias.copy_(src.bias[outgoing])
        incoming = outgoing
    new.decoder = decoder
    return new
