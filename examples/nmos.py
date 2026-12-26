"""Reproducible low-bias transfer sweep. Run python3 -m examples.nmos DIR."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from device.mos import EPS_OX, NA, TOX
from device.nmos import DEPTH, ND, NMOS
from device.pn import EPS, MU_N, MU_P, NI, Q, TAU, TEMP, VT
from device.pn_solver import ConvergenceError

GATES_MV = tuple(range(0, 1201, 50))
QUICK_MV = (0, 500, 900, 1200)


def scan(length_um, level, gates=GATES_MV, limit=60, *, linear_solver=None):
    """Independent gate points, each starting with its own Vd=0 equilibrium."""
    d = NMOS(length_um, level)
    rows = []
    case = dict(length_um=length_um, level=level, interface=d.interface,
                x_m=d.x.tolist(), y_m=d.y.tolist(), probe=d.center+d.offset,
                unknowns=len(d.pot)+2*len(d.free), points=rows,
                max_iterations=limit, file=f"L{int(length_um*1000)}-s{level}.npz")
    fields = dict(edges=d.edges, faces=d.faces, doping=d.doping,
                  source=d.source, drain=d.drain, body=d.body, gate=d.gate)
    i, j = d.edges.T
    x = np.array(d.mesh.points)[:, 0]
    cut = (x[i] > 0.).astype(int)-(x[j] > 0.).astype(int)
    for mv in gates:
        gate = mv/1000
        eq = None
        for drain in (0., .05):
            k = len(rows)
            row = dict(Vg=gate, Vd=drain)
            rows.append(row)
            if drain and eq is None:
                row.update(status="skipped", reason="equilibrium failed")
                continue
            try:
                if not drain:
                    p = eq = d.equilibrium(gate, max_iterations=limit, linear_solver=linear_solver)
                else:
                    p = d.solve(eq, gate, drain, max_iterations=limit, linear_solver=linear_solver)
            except (ConvergenceError, FloatingPointError, OverflowError) as exc:
                row.update(status="failed", reason=str(exc))
                continue
            through = float(cut @ (d.faces*(p.jn+p.jp)))
            Id, Is, Ib, Ig = p.currents
            row.update(status="ok", Id=Id, Is=Is, Ib=Ib, Ig=Ig, kcl=sum(p.currents),
                       cut=through, back_right=p.back_right, cut_error=through-Id-p.back_right,
                       center_V=float(p.psi[case["probe"]]), center_n=float(p.n[d.center]),
                       center_p=float(p.p[d.center]), residual=p.residual, update=p.update,
                       iterations=p.iterations, imbalance=p.imbalance)
            for name in ("psi", "n", "p", "jn", "jp"):
                fields[f"{k}_{name}"] = getattr(p, name)
    return case, fields


def summary(cases, *, method="Box / SG / SRH / damped Newton / analytic Jacobian / spsolve"):
    return dict(format="nmos-dc-v1", cases=cases,
                model=dict(T=TEMP, ND=ND, NA=NA, ni=NI, q=Q, vt=VT, tox=TOX,
                           eps_si=EPS, eps_ox=EPS_OX, mu_n=MU_N, mu_p=MU_P,
                           tau_n=TAU, tau_p=TAU, junction_m=DEPTH, contact_m=DEPTH/2,
                           source_V=0., body_V=0., flatband_V=0.,
                           extension_m=250e-9, substrate_m=2e-6),
                method=method,
                units=dict(length_um="um", coordinates="m", voltage="V", currents="A/m",
                           density="m^-3", current_density="A/m^2", residual="1", update="1"))


def _run(args):
    out, length, level, gates, limit = args
    case, fields = scan(length, level, gates, limit)
    np.savez_compressed(out/case["file"], **fields)
    n = sum(p["status"] == "ok" for p in case["points"])
    print(f'{case["file"]}: {n}/{len(case["points"])}', flush=True)
    return case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--levels", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--quick", action="store_true", help="four sentinel gate voltages")
    parser.add_argument("--max-iterations", type=int, default=60)
    opt = parser.parse_args()
    if (opt.jobs < 1 or min(opt.levels) < 1 or opt.max_iterations < 0
            or len(set(opt.levels)) != len(opt.levels)):
        parser.error("expected positive jobs, distinct positive levels and nonnegative limit")
    opt.out.mkdir(exist_ok=True, parents=True)
    gates = QUICK_MV if opt.quick else GATES_MV
    tasks = [(opt.out, L, level, gates, opt.max_iterations)
             for level in sorted(opt.levels, reverse=True) for L in (1., .5)]
    if opt.jobs == 1:
        cases = list(map(_run, tasks))
    else:
        with ProcessPoolExecutor(max_workers=opt.jobs) as pool:
            cases = list(pool.map(_run, tasks))
    data = summary(cases)
    (opt.out/"nmos.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n",
                                     encoding="utf-8")
    return int(any(p["status"] != "ok" for c in cases for p in c["points"]))


if __name__ == "__main__":
    raise SystemExit(main())
