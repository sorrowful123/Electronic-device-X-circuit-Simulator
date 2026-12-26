"""Cross-problem CPU study. Run python3 -B -m examples.krylov_compare for JSON."""

from functools import partial
import json

import numpy as np
from scipy.constants import epsilon_0

from assembly import BiCGSTAB, CG, PreconditionedSolver, identity, ilu, jacobi
from device.plane import Mesh2D, Segment, solve
from device.pn import Junction
from device.pn_solver import sweep
from device.poisson_krylov import fgmres


RTOL = 1e-10
LIMIT = 256
RESTART = 64
EPS = {"L": 3.9*epsilon_0, "H": 7.5*epsilon_0}


def _methods(spd, limit):
    for name, method in (("cg", CG), ("bicgstab", BiCGSTAB), ("fgmres", None)):
        for build in (identity, jacobi, ilu):
            key = f"{name}/{build.__name__}"
            if method is CG and not spd:
                yield key, None, "PN Jacobian is not symmetric"
            elif method is CG and build is ilu:
                yield key, None, "general ILU is not guaranteed SPD"
            elif method is None:
                iterate = partial(fgmres, maxiter=limit, restart=RESTART)
                yield key, PreconditionedSolver(iterate, build, rtol=RTOL), None
            else:
                yield key, method(build, maxiter=limit, rtol=RTOL), None


def _compare(run, evaluate, *, spd, limit):
    # Establish a separate direct reference. Never use it as an initial guess
    # or substitute it for any rejected result.
    reference = run(None)
    baseline = evaluate(reference, reference)
    if baseline["status"] != "ok":
        raise ValueError(f"direct reference failed physical checks: {baseline}")
    rows = {"direct": dict(baseline, work=None)}
    for key, solver, skip in _methods(spd, limit):
        if skip:
            rows[key] = dict(status="skipped", reason=skip)
            continue
        try:
            solution = run(solver)
        except (ValueError, ArithmeticError) as exc:
            row = dict(status="failed", failure=str(exc))
        else:
            row = evaluate(solution, reference)
        row["work"] = dict(builds=solver.builds, iterations=solver.iterations,
                           matvecs=solver.matvecs, applications=solver.applications,
                           projection_pairs=solver.projection_pairs)
        rows[key] = row
    return rows


def plate(n, *, partial_top, maxiter=LIMIT):
    """3 µm by 2 µm bilayer. Full or centred half-width 1 V top electrode."""
    if type(n) is not int or n < 4 or n % 4:
        raise ValueError("use a positive multiple of four cells per layer")
    m = 3*n
    x = np.arange(m+1)*1e-6/n
    y = np.arange(-n, n+1)*1e-6/n
    mesh = Mesh2D.rectangles(x, y, [[r]*m for r in ("L", "H") for _ in range(n)])
    top = 2*n*(m+1)
    inset = m//4 if partial_top else 0
    bc = [Segment("bottom", "potential", 0., tuple(range(m+1))),
          Segment("top", "potential", 1., tuple(range(top+inset, top+m+1-inset)))]

    def run(solver):
        return solve(mesh, EPS, bc, linear_solver=solver)

    def evaluate(sol, ref):
        expected = ref.capacitance if partial_top else 3/(1/EPS["L"] + 1/EPS["H"])
        cap_error = abs(sol.capacitance/expected - 1.)
        volts = float(np.max(abs(sol.phi-ref.phi)))
        spread = float(np.ptp(sol.phi.reshape(len(y), len(x))[n]))
        row = dict(status="ok", capacitance_F_m=sol.capacitance, cap_relative_error=cap_error,
                   balance_C_m=sol.balance, free_residual_C_m=sol.residual,
                   max_voltage_error_V=volts, interface_range_V=spread)
        if not (cap_error <= 1e-7 and volts <= 1e-7 and abs(sol.balance) <= 1e-18):
            row.update(status="failed", failure="capacitance, voltage or charge balance")
        return row

    return _compare(run, evaluate, spd=True, limit=maxiter)


def pn(segments, *, maxiter=LIMIT):
    """Compare complete nonlinear SRH sweeps, including failed and auxiliary work."""
    junction = Junction(segments, srh=True)

    def run(solver):
        return sweep(junction, linear_solver=solver)

    def evaluate(steps, ref):
        targets = {s.bias: s.point for s in ref if not s.auxiliary}
        failed = []
        accepted = 0
        max_j = max_v = max_r = max_spread = 0.
        for s in steps:
            if s.auxiliary:
                continue
            p = s.point
            if p is None:
                failed.append(dict(bias_V=s.bias, failure=s.message))
                continue
            baseline = targets[s.bias]
            dj = abs(p.density - baseline.density)
            dv = float(np.max(abs(p.psi - baseline.psi)))
            max_j, max_v = max(max_j, dj), max(max_v, dv)
            max_r, max_spread = max(max_r, p.residual), max(max_spread, p.spread)
            if (p.residual <= 1e-10 and p.update <= 1e-8 and dv <= 1e-7
                    and dj <= 1e-7 + 1e-5*abs(baseline.density)
                    and p.spread <= 1e-7 + 1e-5*float(np.max(abs(p.jn+p.jp)))):
                accepted += 1
            else:
                failed.append(dict(bias_V=s.bias, failure="voltage, current or Newton checks"))
        row = dict(status="ok" if accepted == 13 and not failed else "failed",
                   accepted_targets=accepted, failed_targets=failed,
                   auxiliary_points=sum(s.auxiliary for s in steps),
                   retries=[reason for s in steps for reason in s.retries])
        if any(s.point is not None and not s.auxiliary for s in steps):
            row.update(max_voltage_error_V=max_v, max_current_error_A_m2=max_j,
                       max_residual=max_r, max_current_spread_A_m2=max_spread)
        return row

    return _compare(run, evaluate, spd=False, limit=maxiter)


if __name__ == "__main__":
    results = dict(plate_full=plate(8, partial_top=False), plate_partial=plate(8, partial_top=True),
                   pn_20=pn(20), pn_40=pn(40))
    print(json.dumps(dict(rtol=RTOL, maxiter=LIMIT, restart=RESTART, policy="always",
                          cases=results), indent=2, allow_nan=False))
