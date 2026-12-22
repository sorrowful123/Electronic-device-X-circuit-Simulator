"""Run from the repository root with python3 -m examples.poisson_1d."""

from math import log2

import numpy as np

from device import Field, Mesh1D, solve_poisson


def error(n: int, mode: str) -> float:
    """Weighted RMS error in volts for sin(πx) on n equal edges spanning 1 m."""
    x = np.linspace(0, 1, n + 1)
    mesh = Mesh1D(x)
    exact = np.sin(np.pi * x)
    exact[[0, -1]] = 0.0
    phi = Field(mesh, "phi", location="vertex", role="unknown", unit="V",
                values=np.zeros_like(x))
    epsilon = Field(mesh, "epsilon", location="edge", role="parameter", unit="F/m",
                    values=np.ones(n))
    rho = Field(mesh, "rho", location="vertex", role="parameter", unit="C/m^3",
                values=np.pi**2 * exact)
    solve_poisson(phi, epsilon, rho, (0, 0), mode=mode)
    mse = np.average((phi.values - exact)**2, weights=mesh.control_lengths)
    return float(np.sqrt(mse))


def main():
    print("mode      edges   weighted RMS [V]    order")
    for mode in ("analytic", "dense", "sparse"):
        previous = None
        for n in (8, 16, 32):
            current = error(n, mode)
            order = "-" if previous is None else f"{log2(previous / current):.6f}"
            print(f"{mode:8}  {n:5d}   {current:.10e}  {order:>8}")
            previous = current


if __name__ == "__main__":
    main()
