"""Matched low-VDS long-channel experiment. Report SI quantities as CSV."""
import argparse
import csv
import json
from math import hypot
from pathlib import Path
import sys

import numpy as np

from device.nmos import NMOS, NMOSParameters
from device.nmos_dc import conductance
from device.pn import EPS, NI, Q


def reference():
    return json.loads(Path(__file__).with_suffix(".json").read_text(encoding="utf-8"))


def process(ref):
    """Translate the pinned depletion approximation at zero bias, without fitting Id."""
    cox = ref["cox_F_m2"]
    return NMOSParameters(
        oxide_thickness=ref["tox_m"], oxide_permittivity=cox*ref["tox_m"],
        acceptors=(ref["gamma_sqrtV"]*cox)**2/(2*Q*EPS),
        electron_mobility=ref["mu0_m2_Vs"], thermal_voltage=ref["ut_V"],
        flat_band=-ref["k0_V"], srh=False)


def transistor(ref, level):
    return NMOS(ref["length_m"]*1e6, level, parameters=process(ref))


def charge_current(point, theta):
    """2D sheet-charge proxy for D-Avg, returning A/m and m²/(V s).

    With SRH off, a spatially constant electron mobility multiplies the entire
    electron continuity equation. Changing it preserves the DC fields exactly.
    Recompute the mobility at each bias, scaling only the electron current.
    """
    d = point.device
    card = d.parameters
    if card.srh:
        raise ValueError("mobility rescaling requires a source-free DC solution")
    # Central 80% of the physical gate, excluding the n+ junctions and fringe.
    # Clip each column's dual width to the window, including the two end halves.
    half_window = .4*d.length_um*1e-6
    mid = (d.x[1:]+d.x[:-1])/2
    dx = np.diff(np.clip(np.r_[d.x[0], mid, d.x[-1]], -half_window, half_window))
    y = d.y[d.interface:]
    dy = np.diff(np.r_[y[0], (y[1:]+y[:-1])/2, y[-1]])
    p0 = card.acceptors/2 + hypot(card.acceptors/2, NI)
    n0 = NI**2/p0
    density = (p0-point.p) + .5*(point.n-n0)
    cox = card.oxide_permittivity/card.oxide_thickness
    field_proxy = Q*(dy @ density.reshape(len(y), len(dx)) @ dx)/(2*half_window*cox)
    if not np.isfinite(field_proxy) or field_proxy < 0:
        raise ValueError("charge estimate outside the depletion/inversion regime")
    factor = 1/(1+theta*field_proxy)
    electron = (d._div @ point.jn)[d.drain].sum()
    hole = (d._div @ point.jp)[d.drain].sum()
    return factor*electron+hole, factor*card.electron_mobility


def compare(ref, level=1, single=False):
    d = transistor(ref, level)
    width = ref["width_m"]
    rows = []
    for sample in ref["points"]:
        vg, vd = sample["vg_V"], sample["vd_V"]
        if single and (vg, vd) != (1.2, .025):
            continue
        p = d.solve(d.equilibrium(vg), vg, vd)
        gm, gds = conductance(p)[0, [3, 0]]  # TCAD order D, S, B, G
        current, mu = charge_current(p, ref["theta_per_V"])

        def probe(g, v):
            trial = d.solve(p, g, v)
            val, _ = charge_current(trial, ref["theta_per_V"])
            return np.array([trial.currents[0], val])

        h = 1e-5
        dg = (probe(vg+h, vd)-probe(vg-h, vd))/(2*h)
        dd = (probe(vg, vd+h)-probe(vg, vd-h))/(2*h)
        error = max(abs(dg[0]/gm-1), abs(dd[0]/gds-1))
        if not np.isfinite(error) or error > 1e-5:
            raise ArithmeticError(f"DC derivative mismatch at {vg}, {vd} V")
        rows.append(dict(level=level, **sample,
                         constant_id_A=width*p.currents[0], constant_gm_S=width*gm,
                         constant_gds_S=width*gds, charge_mu_m2_Vs=mu,
                         charge_id_A=width*current, charge_gm_S=width*dg[1],
                         charge_gds_S=width*dd[1], fd_relative=error))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", type=int, default=1)
    parser.add_argument("--single", action="store_true", help="only VGS=1.2 V, VDS=25 mV")
    args = parser.parse_args()
    results = compare(reference(), args.level, args.single)
    writer = csv.DictWriter(sys.stdout, fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
