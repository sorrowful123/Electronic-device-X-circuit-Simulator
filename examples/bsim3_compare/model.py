"""Volume 2 NMOS model (SI). The four transport corrections apply only to DC."""
from dataclasses import dataclass, replace

import numpy as np
from scipy.special import wrightomega

from . import body


def _channel(vp, vsb, vdb, ut):
    qs = wrightomega(1 + (vp - vsb) / ut)
    qd = wrightomega(1 + (vp - vdb) / ut)
    # (78–81) Ward–Dutton moments, including the VD = VS limit.
    a, r = (qs + qd) / 2, (qs - qd) / 2
    z = r / (1 + a)
    m0 = a + r * z / 3
    return qs, qd, a, r, z, m0


def _moment_derivatives(a, r, z, dqs, dqd):
    da, dr = (dqs + dqd) / 2, (dqs - dqd) / 2
    dz = (dr - z*da) / (1 + a)
    dm0 = da + (dr*z + r*dz) / 3
    dm1 = dm0 / 2 - ((5 - z*z)*dr - 2*r*z*dz) / 30
    return dm0, dm1


def evaluate(vg, vd, vb, *, vr, n, mu, ut, cox, width, length, vs=0.):
    """Return long-channel current, intrinsic charges and signed derivatives.

    Only charge changes with bias and inversion charge are observable here.
    No absolute gate/body charge reference is inferred from a DC fit.
    """
    vp = (np.asarray(vg) - vb - vr) / n
    qs, qd, a, r, z, m0 = _channel(vp, vs - vb, vd - vb, ut)
    ispec = .5 * mu * n * cox * width / length * ut**2
    g0 = 2 * ispec / ut
    m1 = m0 / 2 - r * (5 - z*z) / 30
    area = cox * width * length
    k = area * n * ut

    # (82–84) Differentiate the moments with respect to a single terminal.
    def derivatives(dqs, dqd, dvp):
        dm0, dm1 = _moment_derivatives(a, r, z, dqs, dqd)
        return area * ((n-1)*dvp + ut*dm0), -k*dm1

    ds = qs / ((1+qs)*ut)
    dd = qd / ((1+qd)*ut)
    cgg, cdg = derivatives(ds/n, dd/n, 1/n)
    cgd, _ = derivatives(0, -dd, 0)
    return {
        "id": ispec * (qs-qd) * (2+qs+qd),
        "gm": g0 * (qs-qd) / n, "gds": g0 * np.broadcast_to(qd, np.shape(a)),
        "qch": -k * m0, "qd": -k * m1,
        "cgg": cgg, "cgd": cgd, "cdg": cdg,
    }


EFFECTS = {"dibl": "eta", "clm": "lam", "mobility": "theta", "velocity": "vsat"}


@dataclass(frozen=True)
class Corrections:
    """Illustrative p.15 values, independent of the fitted BSIM3 comparison."""
    delta: float = .025  # V
    vk: float = .20      # V
    eta: float = .04
    lam: float = .06     # 1/V
    theta: float = .25   # 1/V
    vsat: float | None = 1e5  # m/s, None disables the speed limit

    def __post_init__(self):
        positive = [self.delta, self.vk]
        if self.vsat is not None:
            positive.append(self.vsat)
        if not (all(np.isfinite(x) and x > 0 for x in positive)
                and all(np.isfinite(x) and x >= 0 for x in (self.eta, self.lam, self.theta))):
            raise ValueError("Require delta, vk, enabled vsat > 0 and eta, lam, theta >= 0")

    def without(self, *effects):
        if set(effects).difference(EFFECTS):
            raise ValueError(f"Choose effects from {tuple(EFFECTS)}")
        return replace(self, **{EFFECTS[e]: None if e == "velocity" else 0. for e in effects})


def dc(vg, vd, vb, *, vr, n, mu, ut, cox, width, length, vs=0.,
       corrections=Corrections(), psi_ref=None):
    """Equations (102–105). Return signed ID and its G, D, S and B partials.

    Supply psi_ref in volts for square-root depletion (94–97).
    M0 is an input to mobility. No dynamic charge law is inferred from it.
    """
    c = corrections
    vg, vd, vs, vb = np.broadcast_arrays(vg, vd, vs, vb)
    vds = vd - vs
    h = np.hypot(vds, c.delta)
    w = vds * (vds / (h + c.delta))  # h - delta without cancellation
    k = w*w / (w + c.vk)
    if psi_ref is None:
        vp = (vg - vb - vr)/n + c.eta*w
        qs, qd, a, r, z, m0 = _channel(vp, vs - vb, vd - vb, ut)
        ispec = .5 * mu * n * cox * width / length * ut**2
        star = ispec * (qs-qd) * (2+qs+qd)
    else:
        gate = vg - vb - vr + n*c.eta*w
        qs, qd, m0, star, partials = body.channel(
            gate, vs-vb, vd-vb, vds, psi_ref, n, ut, mu*cox*width/length)
    den = 1 + c.theta*n*ut*m0
    factor = (1 + c.lam*k) / den
    ib = factor * star
    if c.vsat is not None:
        scale = width * n * cox * ut * c.vsat
        norm = np.hypot(qs, qd)
        limit = scale * norm
        # Both roots can underflow off-state. ID and its slopes then vanish.
        ratio = np.divide(ib, limit, out=np.zeros_like(ib), where=limit > 0)
        inv = 1 / np.hypot(1., ratio)
        current = ib * inv
    else:
        current = ib

    def slope(dg, dd, ds, db):
        dw = vds/h * (dd-ds)
        dk = w*(w+2*c.vk)/(w+c.vk)**2 * dw
        if psi_ref is None:
            dp = (dg-db)/n + db + c.eta*dw
            dqs = qs/((1+qs)*ut) * (dp-ds)
            dqd = qd/((1+qd)*ut) * (dp-dd)
            dm0, _ = _moment_derivatives(a, r, z, dqs, dqd)
            dstar = 2*ispec/ut * ((qs-qd)*dp - qs*ds + qd*dd)
        else:
            dqs, dqd, dm0, dstar = partials(dg-db+n*c.eta*dw, ds-db, dd-db)
        dib = factor*dstar + ib*(c.lam*dk/(1+c.lam*k) - c.theta*n*ut*dm0/den)
        if c.vsat is None:
            return dib
        safe = np.where(norm > 0, norm, 1.)
        dlimit = scale * ((qs/safe)*dqs + (qd/safe)*dqd)
        return inv**3 * dib + (ratio*inv)**3 * dlimit

    return {"id": current, "gm": slope(1, 0, 0, 0), "gds": slope(0, 1, 0, 0),
            "gs": slope(0, 0, 1, 0), "gmb": slope(0, 0, 0, 1)}
