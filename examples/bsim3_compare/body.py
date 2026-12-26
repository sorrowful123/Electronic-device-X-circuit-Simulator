"""Square-root depletion, volume 2 (94–97). h = |Qinv|/Cox in volts.

Normalize the current integral and its second moment by hs-hd before
evaluation, so neither the average charge nor its derivative needs a
zero-VDS branch. See volume 5 for the derivation.
"""
import numpy as np


def _ends(k, v, psi_ref, gamma, ut, h0):
    """Solve y² + gamma*y + h0*exp((y²-psi_ref-v)/ut) = k for y=sqrt(psi)."""
    offset = psi_ref + v
    if np.any(k <= 0) or not np.isfinite(k).all() or not np.isfinite(v).all():
        raise ValueError("Nonlinear depletion requires finite biases and positive K")
    top = offset + ut*np.log(k/h0)
    if np.any(top <= 0):
        raise ValueError("No positive surface potential in the depletion approximation")
    # Each bound drops a nonnegative term. The smaller caps exp at k/h0.
    # The residual is increasing and convex, so Newton steps from above
    # stay on the physical branch. Never return an unconverged endpoint.
    y = np.minimum(2*k/(np.sqrt(gamma*gamma+4*k)+gamma), np.sqrt(top))
    for _ in range(32):
        log_q = (y*y-offset)/ut
        h = h0*np.exp(log_q)
        residual = y*(y+gamma)+h-k
        if np.all(np.abs(residual) <= 32*np.finfo(float).eps*(k + y*y*h/ut)):
            return y, h, log_q
        y = y - residual/(gamma+2*y*(1+h/ut))
    raise ArithmeticError("Depletion endpoint did not converge")


def channel(gate, vsb, vdb, vds, psi_ref, n, ut, scale):
    """Return qs, qd, M0, I* and their directional derivatives, in that order.

    gate = VGB - VR + n*eta*w, scale = mu*Cox*W/L. Keep n and psi_ref
    fixed when taking derivatives. Both ends share a single gate equation.
    """
    if not (0 < psi_ref < np.inf and 1 <= n < np.inf and 0 < ut < np.inf):
        raise ValueError("Require positive psi_ref, UT and n >= 1")
    gamma = 2*(n-1)*np.sqrt(psi_ref)
    h0 = n*ut
    k = gate + psi_ref + gamma*np.sqrt(psi_ref) + h0
    y, h, z = _ends(k, np.stack((vsb, vdb)), psi_ref, gamma, ut, h0)
    ys, yd = y
    hs, hd = h

    # Use the logarithmic mean to compute hs-hd from VDS without cancellation.
    total = ys + yd + gamma
    f = (ys+yd)/total
    m = (hs+hd)/2
    x = (z[0]-z[1])/2
    lm = m*np.divide(np.tanh(x), x, out=np.ones_like(x), where=x != 0)
    delta = vds*lm/(ut+f*lm)
    dy = delta/total  # yd-ys
    e = gamma*dy**2/(6*total)
    a = ut + f*m - e
    b = f*delta**2/12 - e*(m + dy**2/5)
    mean = m + b/a
    star = scale*delta*a

    def derivatives(dk, ds, dd):
        dv = np.array([ds, dd]).reshape((2,)+(1,)*np.ndim(k))
        yp = (dk + h/ut*dv)/(gamma+2*y*(1+h/ut))
        hp = h*(2*y*(dk-dv) - gamma*dv)/(ut*(2*y+gamma)+2*y*h)
        sp, dp = hp
        tp = yp[0]+yp[1]
        mp = (sp+dp)/2
        fp = gamma*tp/total**2
        dyp = yp[1]-yp[0]
        ep = gamma*dy*(2*dyp-dy*tp/total)/(6*total)
        ap = fp*m + f*mp - ep
        bp = (fp*delta**2/12 + f*delta*(sp-dp)/6
              - ep*(m+dy**2/5) - e*(mp+2*dy*dyp/5))
        mean_p = mp + (bp - b/a*ap)/a
        # Leibniz rule. At fixed v, partial h/partial K = partial psi/partial v.
        # Rewrite hd*dd-hs*ds using the smaller charge and the stable
        # difference. This also preserves gmb at very small VDS.
        end = np.where(vds >= 0, hd*(dd-ds)-delta*ds, hs*(dd-ds)-delta*dd)
        star_p = scale*(f*delta*dk + end)
        return sp/h0, dp/h0, mean_p/h0, star_p

    return hs/h0, hd/h0, mean/h0, star, derivatives
