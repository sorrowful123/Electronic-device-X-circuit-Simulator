"""Export the pinned compact-ml intrinsic nMOS card and DC reference to stdout.

See docs/nmos-long.md for preparing the unmodified compact-ml source tree.
The TCAD run needs only the exported data, never this external Python package.
"""
import json
from pathlib import Path
import subprocess

import numpy as np

from ADEngine import ADContext

REVISION = "12657ae9bc734968cb763300bb1c19f0bbaf1c20"


def export():
    from bsim3_compare import compact, separated as sep, reference as ref

    root = Path(compact.__file__).parent
    for stem in ("__init__", "compact", "local_slope", "separated", "model",
                 "compare", "reference", "body"):
        path = f"examples/bsim3_compare/{stem}.py"
        if (root / f"{stem}.py").read_bytes() != subprocess.check_output(
                ["git", "show", f"{REVISION}:{path}"]):
            raise ValueError(f"source does not match {REVISION}: {path}")

    length = next(s.length for s in ref.SWEEPS if s.name == "long_low")
    m = compact.MOS("n", length=length, width=ref.WIDTH)
    theta = .7048746518  # V^-1, separated._inputs, checked below

    def inputs(vg, vd):
        return sep._inputs(vg, vd, 0., 0., length, m.speed, ut=sep.UT,
                           mobility=m.mu0, reference=m.reference, dibl=m.dibl)

    k0 = inputs(0., 0.)[3]
    points = []
    ctx = ADContext("dense", 4)
    for vg, vd in [(.7, .025), (.9, .025), (1.2, .005), (1.2, .025),
                   (1.2, .05), (1.5, .025)]:
        bias = [vg, vd, 0., 0.]  # G, D, B, S
        result = m.evaluate(*(ctx.Var(x, j) for j, x in enumerate(bias)))
        current = result.currents[1]
        gm, gds = current.getDeriv()[:2]
        h = 1e-5

        def drain(g, d):
            return float(m.evaluate(g, d, 0., 0.).currents[1])

        fd = [(drain(vg+h, vd)-drain(vg-h, vd))/(2*h),
              (drain(vg, vd+h)-drain(vg, vd-h))/(2*h)]
        np.testing.assert_allclose([gm, gds], fd, rtol=1e-6, atol=1e-14)
        _, _, _, k, _, uc = inputs(vg, vd)
        ys, _, _ = sep.body._ends(k, np.array([0., vd]), sep.PSI, sep.GAMMA,
                                  sep.UT, sep.N*sep.UT)
        mu = m.speed*length/uc
        np.testing.assert_allclose(mu, m.mu0/(1+theta*sep._average(k, *ys)), rtol=1e-12)
        points.append(dict(vg_V=vg, vd_V=vd, compact_id_A=float(current),
                           compact_gm_S=gm, compact_gds_S=gds, compact_mu_m2_Vs=mu))
    return dict(revision=REVISION, length_m=length, width_m=m.width, tox_m=ref.TOX,
                cox_F_m2=sep.COX, temperature_K=m.temperature, ut_V=sep.UT,
                mu0_m2_Vs=m.mu0, gamma_sqrtV=sep.GAMMA, k0_V=k0, theta_per_V=theta,
                points=points)


if __name__ == "__main__":
    print(json.dumps(export(), allow_nan=False, indent=2))
