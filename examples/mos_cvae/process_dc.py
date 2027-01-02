"""Round 33. Experimental V1.1 intrinsic DC at 300.15 K, VSB=0.

Use relative process shifts for the fixed geometry. Keep the reference model
and its module constants untouched. See docs/mos-process.md for assumptions.
"""
import numpy as np
import torch

from examples.bsim3_compare import body, local_slope as local, separated as sep
from . import data

GROUPS = {"P2": 2, "P4": 4, "P7": 7}
INPUTS = ("residual", "mu", "W", "L", "tox", "NA", "vsat")
OUTPUTS = ("Cox", "psi", "gamma", "n", "Vref")
BASE = data.MOS("n", width=10e-6, length=.55e-6, extrinsic=None)
LIMIT = .05


def derived(d):
    """All values are fractional changes. Preserve the calibrated nominal point."""
    ox, na = 1+d[4], 1+d[5]
    psi = sep.PSI + 2*sep.UT*np.log(na)
    gamma = sep.GAMMA*ox*np.sqrt(na)
    n = 1+gamma/(2*np.sqrt(psi))
    shift = psi-sep.PSI + gamma*np.sqrt(psi)-sep.GAMMA*np.sqrt(sep.PSI)
    return np.array([1/ox-1, psi/sep.PSI-1, gamma/sep.GAMMA-1, n/sep.N-1,
                     d[0]+shift/BASE.reference])


def draw(profile, split, index, group):
    """Truncated normal via rejection. Keep common draws paired across groups."""
    rng = np.random.default_rng([data.default_seed(profile), 0, data.SPLITS.index(split), index])
    d = np.zeros(7)
    for i in range(GROUPS[group]):
        sigma = .01/BASE.reference if i == 0 else LIMIT/3
        while True:
            x = rng.normal(0., sigma)
            if abs(x) < LIMIT:
                d[i] = x
                break
    if group == "P7":
        # Reject the pair conditional on the same P2/P4 baseline. Clipping
        # would manufacture point masses at the process limits.
        while (abs(d[4:6]) >= LIMIT).any() or (abs(derived(d)) >= LIMIT).any():
            d[4:6] = rng.normal(0., LIMIT/3, 2)
    return d


def _endpoints(k, vd, psi, gamma, h0):
    v = torch.stack((torch.zeros_like(vd), vd))
    y, h, log_h = body._ends(k.detach().numpy(), v.detach().numpy(),
                             psi, gamma, sep.UT, h0)
    y, h = torch.from_numpy(y), torch.from_numpy(h)
    # Implicit terminal derivatives of the two converged surface potentials.
    dk, dv = k-k.detach(), v-v.detach()
    n = 1+gamma/(2*y)
    den = h+n*sep.UT
    ys, yd = y+(sep.UT*dk+h*dv)/(2*y*den)
    hs, hd = h+h/den*(dk-n*dv)
    nu = 1+gamma/(ys+yd)
    x = .5*(log_h[0]-log_h[1])
    lm = .5*h.sum(0)*torch.from_numpy(np.divide(np.tanh(x), x, out=np.ones_like(x), where=x != 0))
    delta = vd.detach()*lm/(sep.UT+lm/nu.detach())
    delta = delta+(hs-hs.detach())-(hd-hd.detach())
    return ys, yd, hs, hd, nu, delta


def _solve(h, n, delta, uc, weights):
    """Batched local._solve on forward biases, with implicit partials of j."""
    upper = delta*((sep.UT+h/n) @ weights)/uc
    j, lo, hi = upper.copy(), np.zeros_like(upper), upper.copy()
    active = np.arange(len(j))
    previous = np.full_like(j, np.inf)
    for _ in range(64):
        i = active
        w, _, _, wj = local._weights(h[i], n[i], j[i, None])
        area = delta[i]*(w @ weights)
        residual = area-uc[i]*j[i]
        den = uc[i]-delta[i]*(wj @ weights)
        mask = abs(residual) > 4e-14*np.maximum(abs(area), abs(uc[i]*j[i]))
        active = i[mask]
        if not len(active):
            break
        i, r = active, residual[mask]
        lo[i] = np.where(r > 0, j[i], lo[i])
        hi[i] = np.where(r > 0, hi[i], j[i])
        step = j[i]+r/den[mask]
        valid = (lo[i] < step) & (step < hi[i]) & (abs(r) <= .5*previous[i])
        j[i] = np.where(valid, step, .5*(lo[i]+hi[i]))
        previous[i] = abs(r)
    else:
        raise ArithmeticError("Process DC current did not converge")
    return j, local._weights(h, n, j[:, None])


def _current(hs, hd, k, gamma, delta, uc):
    # V1.1 (476). Differentiate the converged equation, not the Newton path.
    t, weights, _ = local._rule(96)
    t = torch.from_numpy(t)
    h = hs[:, None]*(1-t)+hd[:, None]*t
    v = k[:, None]-h
    y = 2*v/((gamma**2+4*v).sqrt()+gamma)
    n = 1+gamma/(2*y)
    j, partials = _solve(h.detach().numpy(), n.detach().numpy(),
                         delta.detach().numpy(), uc.detach().numpy(), weights)
    w, wh, wn, wj = map(torch.from_numpy, partials)
    a, j = torch.from_numpy(weights), torch.from_numpy(j)
    dw = wh*(h-h.detach())+wn*(n-n.detach())
    dj = (w@a)*(delta-delta.detach())+delta.detach()*(dw@a)-j*(uc-uc.detach())
    return j+dj/(uc.detach()-delta.detach()*(wj@a))


def labels(d, pts):
    """Return ID, gm and gds in SI for a single device at [VGS, VDS] pairs."""
    return _at_design(d, pts, BASE.width, BASE.length)


def _at_design(d, pts, width, length):
    """Apply the same process shifts to a specified nominal W and L in metres."""
    if not (0 < width < np.inf and 0 < length < np.inf):
        raise ValueError("Invalid design geometry")
    d = np.asarray(d, dtype=float)
    if d.shape != (7,) or not (abs(d) <= LIMIT).all() or not (abs(derived(d)) <= LIMIT).all():
        raise ValueError("Process shift out of bounds")
    if not np.isfinite(pts).all() or (pts[:, 1] < 0).any():
        raise ValueError("Expected finite biases with nonnegative VDS")
    cox, psi, gamma, n, ref = (1+derived(d))*[sep.COX, sep.PSI, sep.GAMMA, sep.N, BASE.reference]
    width, length = width*(1+d[2]), length*(1+d[3])
    mu, speed = BASE.mu0*(1+d[1]), BASE.speed*(1+d[6])
    voltage = torch.tensor(pts, dtype=torch.float64, requires_grad=True)
    vg, vd = voltage.unbind(1)
    rho = np.exp(-.5*length*1e6/.085292860567)
    bias = vd.square()/((vd.square()+.025**2).sqrt()+.025)
    gate = (vg-ref-.0822180697*(1/(length*1e6)-1)
            +(rho+2*rho*rho)*(.3965381452+.0732483490*bias))
    k = gate+psi+gamma*np.sqrt(psi)+n*sep.UT
    ys, yd, hs, hd, nu, delta = _endpoints(k, vd, psi, gamma, n*sep.UT)
    # Same three-point D-Avg and two-region CLM as V1.1.
    num = den = 0.
    for t, weight in ((.5-np.sqrt(.15), 5), (.5, 8), (.5+np.sqrt(.15), 5)):
        y = (1-t)*ys+t*yd
        h = k-y*(y+gamma)
        jac = weight*(2*y*(h+sep.UT)+gamma*sep.UT)
        num = num+jac*(gamma*y+.5*h)
        den = den+jac
    uc = speed*length*(1+.7048746518*(num/den))/mu
    drop = vd-delta/nu
    drive = drop.square()/((drop.square()+(4*sep.UT)**2).sqrt()+4*sep.UT)
    loss = BASE.clm*drive*(hs+hd)/(hs+hd+4*n*sep.UT)
    j = _current(hs, hd, k, gamma, delta, uc*(length/(length+loss)))
    current = width*cox*speed*j
    slopes, = torch.autograd.grad(current.sum(), voltage)
    out = np.column_stack((current.detach().numpy(), slopes.numpy()))
    if not np.isfinite(out).all():
        raise ArithmeticError("Nonfinite process labels")
    return out
