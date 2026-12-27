"""Repeat the frozen 2D TCAD comparison. No fitting or compact-ml checkout."""
import argparse
import csv
from dataclasses import replace
from math import exp, sqrt
from pathlib import Path
from statistics import median

from scipy.integrate import quad
from scipy.optimize import brentq

from ADEngine import ADContext
from device.pb_channel import PBChannel
from device.pn import EPS, Q
from examples.nmos_long import reference


def _rows(name):
    with Path(__file__).with_name(f"pb_channel_{name}.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            yield {k: v if k == 'card' or not v else int(v) if k == 'mesh' else float(v)
                   for k, v in row.items()}


def equilibrium():
    """Match material & VFB separately for each card, compare at common VGS."""
    ref = reference()
    aligned = PBChannel()
    native = replace(aligned, acceptors=(ref['gamma_sqrtV']*aligned.cox)**2/(2*Q*EPS),
                     flat_band=-ref['k0_V'])
    cards = dict(native=native, aligned=aligned)
    for row in _rows('q'):
        m = cards[row['card']]
        s = m.sheet(row['VGS_V'])
        yield dict(row, psi_V=s.surface, Qsi_C_m2=s.bulk+s.electrons,
                   dQn_C_m2=s.electrons, dQp_C_m2=s.bulk, ns_m3=s.density,
                   teq_nm=(-1e9*s.electrons/(Q*s.density) if row['tcad_teq_nm'] else ''))


def _old_current(m, g, d):
    """Old aligned charge under the very same low-field transport integral."""
    ut = m.thermal_voltage
    gamma = sqrt(2*Q*EPS*m.acceptors)/m.cox
    ref = .8745936306736131
    n = 1+gamma/(2*sqrt(ref))
    drive = g-m.flat_band

    def charge(v):
        def h(psi):
            return n*ut*exp((psi-ref-v)/ut)

        ps = brentq(lambda psi: psi+gamma*sqrt(psi)+h(psi)-drive,
                    0., drive, xtol=1e-15)
        return m.cox*h(ps)

    integral, _ = quad(charge, 0., d, epsabs=0., epsrel=1e-10)
    return m.mobility*m.width/m.length*integral


def dc():
    """Low-field comparison. Old and new matched columns isolate electrostatics."""
    m = PBChannel()
    control = replace(m, theta=reference()['theta_per_V'])
    clm = replace(control, clm=4.2139208462898236e-8)
    ctx = ADContext('dense', 4)
    for r in _rows('dc'):
        g, d = r['VGS_V'], r['VDS_V']
        y = m.evaluate(*(ctx.Var(z, i) for i, z in enumerate((g, d, 0., 0.))))
        current = y.currents[1]
        gm, gds = current.getDeriv()[:2]
        yield dict(r, old_matched_A=_old_current(m, g, d), pb_matched_A=float(current),
                   pb_theta_A=control.evaluate(g, d, 0., 0.).currents[1],
                   pb_theta_clm_A=clm.evaluate(g, d, 0., 0.).currents[1],
                   pb_gm_S=gm, pb_gds_S=gds,
                   **dict(zip(('Qg_C', 'Qd_C', 'Qb_C', 'Qs_C'), map(float, y.charges))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, help='directory for detailed SI tables')
    args = parser.parse_args()
    q, iv = list(equilibrium()), list(dc())
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        for name, data in [('charge', q), ('current', iv)]:
            with (args.out/f'PB-{name}.csv').open('w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(data[0]))
                w.writeheader()
                w.writerows(data)
    print('L4 gate-centre Qsi vs TCAD: max absolute percentage error at common VGS')
    for key in ('native', 'aligned'):
        err = [100*abs(r['Qsi_C_m2']/r['tcad_Qsi_C_m2']-1) for r in q
               if r['mesh'] == 4 and r['card'] == key]
        print(key, len(err), f'{max(err):.4f}%')
    print('ID vs TCAD, matched transport: median absolute percentage error')
    for level in (2, 3, 4):
        group = [r for r in iv if r['mesh'] == level and r['VGS_V'] in (.55, .65)]
        print(f'L{level}', len(group),
              *(f'{median(100*abs(r[col]/r["tcad_A"]-1) for r in group):.2f}%'
                for col in ('old_matched_A', 'pb_matched_A')))


if __name__ == '__main__':
    main()
