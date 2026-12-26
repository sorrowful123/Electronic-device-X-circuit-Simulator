"""Long-channel equations from MOSFET notes, volume 2. All quantities in SI."""
import numpy as np
from scipy.special import wrightomega


def evaluate(vg, vd, vb, *, vr, n, mu, ut, cox, width, length, vs=0.):
    """Return channel current, intrinsic charges and signed derivatives.

    Only charge changes with bias and inversion charge are observable here.
    No absolute gate/body charge reference is inferred from a DC fit.
    """
    vp = (np.asarray(vg) - vb - vr) / n
    qs = wrightomega(1 + (vp - (vs - vb)) / ut)
    qd = wrightomega(1 + (vp - (vd - vb)) / ut)
    ispec = .5 * mu * n * cox * width / length * ut**2
    g0 = 2 * ispec / ut

    # (78–81) Ward–Dutton moments, including the VD = VS limit.
    a, r = (qs + qd) / 2, (qs - qd) / 2
    z = r / (1 + a)
    m0 = a + r * z / 3
    m1 = m0 / 2 - r * (5 - z*z) / 30
    area = cox * width * length
    k = area * n * ut

    # (82–84) Differentiate the moments with respect to a single terminal.
    def derivatives(dqs, dqd, dvp):
        da, dr = (dqs + dqd) / 2, (dqs - dqd) / 2
        dz = (dr - z*da) / (1 + a)
        dm0 = da + (dr*z + r*dz) / 3
        dm1 = dm0 / 2 - ((5 - z*z)*dr - 2*r*z*dz) / 30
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
