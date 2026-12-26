"""Experimental FP64 right-preconditioned FGMRES on a single 1D line.

A acts on interior voltages with both contact columns eliminated. Only the
preconditioner drops cross-block couplings. Arrays can reside in NumPy or CuPy.
"""

import numpy as np


class ConvergenceError(RuntimeError):
    """No iterate meeting the true residual tolerance was obtained."""

    def __init__(self, reason, stats):
        super().__init__(reason)
        self.stats = stats


def load(g, q, contacts):
    """Move both Dirichlet links to the RHS, including a one-row system."""
    if g.ndim != 1 or g.size < 2 or q.shape != (g.size-1,) or contacts.shape != (2,):
        raise ValueError("one load per interior row and two contacts required")
    b = q.copy()
    b[:1] += g[:1]*contacts[:1]
    b[-1:] += g[-1:]*contacts[1:]
    return b


def product(g, x, *, xp=np):
    """Apply the full reduced Poisson operator, retaining every crossing edge."""
    if g.ndim != 1 or g.size < 2 or x.shape != (g.size-1,):
        raise ValueError("one voltage per interior row required")
    u = xp.empty(x.size + 2, dtype=x.dtype)
    u[0] = u[-1] = 0.
    u[1:-1] = x
    flux = g * (u[:-1] - u[1:])
    return flux[1:] - flux[:-1]


class BlockJacobi:
    """Invert contiguous diagonal blocks by parallel local flux scans.

    For w interior rows each block uses w+1 edges, including the links to
    both outside neighbours. The outside *correction* is zero. Padding beyond
    the last real edge adds neither charge nor resistance.
    """

    def __init__(self, g, width, *, xp=np):
        if type(width) is not int or width < 1:
            raise ValueError("width must be a positive integer")
        if g.ndim != 1 or g.size < 2 or not bool(xp.all(xp.isfinite(g) & (g > 0))):
            raise ValueError("expected positive finite edge coefficients")
        self.xp = xp
        self.n = g.size - 1
        w = min(width, self.n)
        count = (self.n+w-1)//w
        indices = xp.arange(count)[:, None]*w + xp.arange(w+1)
        self.r = xp.where(indices <= self.n, 1./g[xp.minimum(indices, self.n)], 0.)
        self.inv_total = 1./self.r.sum(axis=1, keepdims=True)

    def __call__(self, b):
        if b.shape != (self.n,):
            raise ValueError("one residual per interior row required")
        xp = self.xp
        q = xp.zeros((self.r.shape[0], self.r.shape[1]-1), dtype=xp.float64)
        q.ravel()[:self.n] = b
        flux = xp.cumsum(q, axis=1)
        # The sum of voltage drops across each block, including both links,
        # must vanish. This fixes the otherwise unknown left flux.
        left = -(flux*self.r[:, 1:]).sum(axis=1, keepdims=True) * self.inv_total
        drops = xp.empty_like(q)
        drops[:, :1] = left
        drops[:, 1:] = left + flux[:, :-1]
        return -xp.cumsum(drops*self.r[:, :-1], axis=1).ravel()[:self.n]


def fgmres(matvec, b, precondition, *, restart=64, maxiter=256, rtol=1e-9, xp=np):
    """Restarted flexible GMRES from zero, with double Gram-Schmidt.

    Store each preconditioned vector Z[j] separately. Only the small Hessenberg
    columns and convergence scalars go to the host on the GPU path. A projected
    residual can request a check, but only a fresh b-Ax can accept a solution.
    """
    if (any(type(k) is not int or k < 1 for k in (restart, maxiter))
            or not 0 < rtol < 1 or b.ndim != 1 or b.size == 0 or b.dtype != np.float64):
        raise ValueError("expected an FP64 vector, positive iteration limits and 0 < rtol < 1")
    x = xp.zeros_like(b)
    residual = b
    beta = norm_b = float(xp.linalg.norm(b))
    if not np.isfinite(norm_b):
        raise ValueError("non-finite right-hand side norm")
    iterations = checks = projections = 0

    def stats():
        return dict(iterations=iterations, matvecs=iterations+checks,
                    projection_pairs=projections, relative_residual=beta/norm_b if norm_b else 0.)

    if not norm_b:
        return x, stats()

    m = min(restart, maxiter, b.size)
    v = xp.empty((m+1, b.size), dtype=b.dtype)
    z = xp.empty((m, b.size), dtype=b.dtype)
    h = np.zeros((m+1, m))
    target = np.zeros(m+1)
    while iterations < maxiter:
        v[0] = residual/beta
        target[0] = beta
        for j in range(min(m, maxiter-iterations)):
            z[j] = precondition(v[j])
            w = matvec(z[j])
            basis = v[:j+1]
            col = basis @ w
            w = w - col @ basis
            correction = basis @ w
            w -= correction @ basis
            column = xp.concatenate((col + correction, xp.linalg.norm(w).reshape(1)))
            h[:j+2, j] = column if xp is np else xp.asnumpy(column)
            iterations += 1
            projections += 2*(j+1)
            if not np.isfinite(h[:j+2, j]).all():
                raise ConvergenceError("non-finite Arnoldi column", stats())
            small, rhs = h[:j+2, :j+1], target[:j+2]
            y = np.linalg.lstsq(small, rhs, rcond=None)[0]
            if h[j+1, j] == 0 or np.linalg.norm(rhs-small@y) <= rtol*norm_b:
                break
            v[j+1] = w/h[j+1, j]
        x += xp.asarray(y) @ z[:j+1]
        residual = b - matvec(x)
        checks += 1
        beta = float(xp.linalg.norm(residual))
        if beta <= rtol*norm_b:
            return x, stats()
        if h[j+1, j] == 0:
            break
    raise ConvergenceError(f"after {iterations} steps true relative residual {beta/norm_b:.4g}",
                           stats())
