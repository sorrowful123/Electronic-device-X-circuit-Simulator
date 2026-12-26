"""CPU M5 experiment. Compare scaling, residual correction and product rounding.

Run python3 -B -W error -m examples.poisson_scaling for the full JSON report.
All runs start from zero. Only 'fresh' rebuilds the initial block inverse.
"""

import json

import numpy as np
from scipy.sparse import diags

from device.poisson_krylov import BlockJacobi, ConvergenceError, fgmres, product
from .poisson_reuse import RTOL, checks, line, reference


def matrix(g):
    off = -g[1:-1]
    return diags((off, g[:-1]+g[1:], off), (-1, 0, 1), format="csr")


def diagonal_error(g, a):
    """Stored diagonal minus the exact sum of each pair of positive links.

    FastTwoSum with reversed error sign. Subtract the larger link first
    to preserve the small remainder when the sum has rounded.
    """
    large = np.maximum(g[:-1], g[1:])
    small = np.minimum(g[:-1], g[1:])
    return (a.diagonal() - large) - small


def scaled_tolerance(d, b):
    """Use ||D r|| >= min(d) ||r||. Still recheck r after unscaling."""
    return float(RTOL * d.min() * np.linalg.norm(b) / np.linalg.norm(d*b))


def trial(batch, exact, a, matvec, pre, *, budget, tolerances=(RTOL,), d=None):
    """Solve for corrections, sharing one iteration budget across all stages."""
    b = batch.q[0]  # Both contacts are grounded in line().
    x = np.zeros_like(b)
    residual = b
    if d is not None:
        def op(y):
            return d * matvec(d*y)

        def apply(z):
            # (D M D)^-1 for the same physical block preconditioner M.
            return pre(z/d) / d
    else:
        op, apply = matvec, pre

    row = dict(accepted=False, stages=[], iterations=0, matvecs=0, projection_pairs=0,
               csr_checks=0, inner_tolerances=tolerances)
    for tol in tolerances:
        remaining = budget - row["iterations"]
        if not remaining:
            break
        try:
            y, stats = fgmres(op, d*residual if d is not None else residual, apply,
                              restart=112, maxiter=remaining, rtol=tol)
        except ConvergenceError as exc:
            stats = exc.stats
            row["failure"] = str(exc)
        row["stages"].append(stats["iterations"])
        for key in ("iterations", "matvecs", "projection_pairs"):
            row[key] += stats[key]
        row["last_inner_relative"] = stats["relative_residual"]
        if "failure" in row:
            return row  # An unfinished correction is never a solution.

        x += d*y if d is not None else y
        residual = b - a @ x
        row["csr_checks"] += 1
        row["csr_relative"] = float(np.linalg.norm(residual)/np.linalg.norm(b))
        if row["csr_relative"] <= RTOL:
            try:
                physical = checks(batch, np.pad(x, 1)[None, :], exact)
            except ValueError as exc:
                row["failure"] = str(exc)
                return row
            row.update(physical, accepted=True)
            return row
    row["failure"] = "unscaled CSR residual exceeds tolerance"
    return row


def experiment(edges, alpha, *, budget):
    """Use sixteen equal edge partitions, as in the original M5 comparison."""
    if edges < 16 or edges % 16:
        raise ValueError("edges must be a positive multiple of 16")
    batch = line(edges, alpha)
    exact = reference(batch)
    g = batch.g
    a = matrix(g)
    frozen = BlockJacobi(line(edges, 0.).g, edges//16)
    delta = diagonal_error(g, a)

    def run(mv, *, pre=frozen, **options):
        return trial(batch, exact, a, mv, pre, budget=budget, **options)

    def flux(x):
        return product(g, x)

    def rewritten(x):
        return flux(x) + delta*x

    loose = (1e-4, 1e-4)
    d = 1 / np.sqrt(a.diagonal())
    bound = scaled_tolerance(d, batch.q[0])
    rows = dict(csr=run(a.dot), scaled=run(a.dot, d=d),
                scaled_bound=run(a.dot, d=d, tolerances=(bound,)),
                refined=run(a.dot, tolerances=loose),
                scaled_refined=run(a.dot, d=d, tolerances=loose))
    rows.update(flux=run(flux), rewritten=run(rewritten),
                fresh=run(a.dot, pre=BlockJacobi(g, edges//16)))
    if np.finfo(np.longdouble).eps < np.finfo(float).eps:
        wide = a.astype(np.longdouble)
        diag = a.diagonal()

        def extended_sum(x):
            padded = np.pad(x, 1)
            left = -g[:-1]*padded[:-2]
            centre = diag*x
            right = -g[1:]*padded[2:]
            return (left.astype(np.longdouble) + centre + right).astype(float)

        rows["wide_sum"] = run(extended_sum)
        rows["wide_product"] = run(lambda x: (wide @ x).astype(float))
    return rows


if __name__ == "__main__":
    report = [dict(edges=65536, alpha=alpha, budget=budget,
                   rows=experiment(65536, alpha, budget=budget))
              for alpha in (.5, .501, .51) for budget in (128, 256)]
    print(json.dumps(report, indent=2, allow_nan=False))
