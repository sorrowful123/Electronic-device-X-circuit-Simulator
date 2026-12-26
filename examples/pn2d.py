"""Run python3 -m examples.pn2d [--triangles] for a two-terminal DC sweep."""

import argparse
import json

import numpy as np

from device.dd2d import Silicon2D
from device.plane import Mesh2D
from device.pn import LENGTH
from device.pn_solver import ConvergenceError

HEIGHT = 1e-6
DOPING = {"P": -1e21, "N": 1e21}
TARGETS = tuple(k/20 for k in (*range(-1, -5, -1), *range(1, 9)))


def _triangles(x, y, regions):
    """Alternate straight and half-step staggered columns. Keep x interfaces."""
    if (x[1]-x[0]) < .5*(y[1]-y[0]):
        raise ValueError("nonobtuse triangles require dx >= dy/2")
    shifted = np.r_[0., .5*(y[:-1]+y[1:]), y[-1]]
    points, cells, labels = [], [], []
    for index, xi in enumerate(x):
        column = shifted if index % 2 else y
        start = len(points)
        points.extend((xi, yi) for yi in column)
        current = range(start, len(points))
        if index:
            a, b = (previous, current) if index % 2 else (current, previous)
            strip = [(a[0], b[0], b[1])]
            for k in range(1, len(a)):
                strip.extend([(a[k-1], b[k], a[k]), (a[k], b[k], b[k+1])])
            cells.extend(strip if index % 2 else [(i, l, j) for i, j, l in strip])
            labels.extend([regions[index-1]]*len(strip))
        previous = current
    return Mesh2D(points, cells, labels)


def junction(nx=40, ny=10, *, partial=False, triangles=False, srh=True):
    """4 × 1 µm silicon. Left metal covers all or the lower half of the P side."""
    if nx < 2 or ny < 2 or nx % 2 or ny % 2:
        raise ValueError("use even nx and ny >= 2 so the junction and contact align")
    x, y = np.linspace(0., LENGTH, nx+1), np.linspace(0., HEIGHT, ny+1)
    regions = ["P"]*(nx//2) + ["N"]*(nx//2)
    mesh = (_triangles(x, y, regions) if triangles else
            Mesh2D.rectangles(x, y, [regions]*ny))
    left = mesh.edge_chain((0., 0.), (0., HEIGHT/2 if partial else HEIGHT))
    right = mesh.edge_chain((LENGTH, 0.), (LENGTH, HEIGHT))
    return Silicon2D(mesh, DOPING, left, right, srh=srh)


def _row(d, p):
    # Sum signed currents through an independent cut just left of the junction.
    i, j = d.edges.T
    left = (np.asarray(d.mesh.points)[:, 0] < LENGTH/2).astype(int)
    cut = (left[i]-left[j]) @ (d.faces*(p.jn+p.jp))
    return dict(status="ok", bias_V=p.bias, iterations=p.iterations, residual=p.residual,
                update=p.update, anode_A_m=p.currents[0], cathode_A_m=p.currents[1],
                cut_A_m=float(cut), imbalance_A_m=p.imbalance)


def scan(device, targets=TARGETS, *, max_iterations=50, linear_solver=None):
    """Start both arms at equilibrium. max_iterations limits biased solves only."""
    failures = (ConvergenceError, FloatingPointError, OverflowError)
    try:
        zero = device.equilibrium(linear_solver=linear_solver)
        rows = [_row(device, zero)]
    except failures as exc:
        zero = None
        rows = [dict(status="failed", bias_V=0., reason=str(exc))]
    previous = {True: zero, False: zero}
    for bias in targets:
        side = bias > 0
        if previous[side] is None:
            rows.append(dict(status="skipped", bias_V=bias, reason="previous solve failed"))
            continue
        try:
            point = device.solve_bias(previous[side], bias, max_iterations=max_iterations,
                                      linear_solver=linear_solver)
        except failures as exc:
            previous[side] = None
            rows.append(dict(status="failed", bias_V=bias, reason=str(exc)))
        else:
            previous[side] = point
            rows.append(_row(device, point))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx", type=int, default=40)
    parser.add_argument("--ny", type=int, default=10)
    parser.add_argument("--triangles", action="store_true")
    parser.add_argument("--no-srh", action="store_true")
    args = parser.parse_args()
    config = dict(nx=args.nx, ny=args.ny, triangles=args.triangles, srh=not args.no_srh)
    result = {name: scan(junction(partial=partial, **config))
              for name, partial in (("full", False), ("lower_half", True))}
    print(json.dumps(dict(config=config, length_m=LENGTH, height_m=HEIGHT,
                          doping_m3=DOPING, cases=result), allow_nan=False, indent=2))
    if any(row["status"] != "ok" for case in result.values() for row in case):
        raise SystemExit(1)
