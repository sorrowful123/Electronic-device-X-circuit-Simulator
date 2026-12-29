"""Compare independent cold-start 2-D DC nMOS solves and solution-driven remeshing."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import scipy

from device.nmos import NMOS, NMOSParameters
from device.nmos_adaptive import AdaptiveNMOS

METHODS = ('L1', 'L2', 'L3', 'surface', 'layer')
DEPTHS = {'surface': 0., 'layer': 20.}


def observe(p):
    """Independent cut through the channel, including the right substrate current."""
    d = p.device
    silicon = np.asarray(d.mesh.points)
    right = (silicon[:, 0] > 0.).astype(float)
    i, j = d.edges.T
    current = (right[i]-right[j]) @ (d.faces*(p.jn+p.jp))
    cut_error = current - (p.currents[0]+p.back_right)
    tol = 2e-14 + 1e-6*max(map(abs, p.currents))
    if not abs(cut_error) <= tol:
        raise ArithmeticError(f'current cut mismatch {cut_error:g} A/m')
    return dict(vertices=len(d.stack.points), silicon=len(silicon), unknowns=len(p.state),
                iterations=p.iterations, residual=p.residual, update=p.update,
                Id=p.currents[0], Is=p.currents[1], Ib=p.currents[2], Ig=p.currents[3],
                kcl=sum(p.currents), cut_error=cut_error, imbalance=p.imbalance,
                psi_s=p.psi[d.offset+d.center], n_s=p.n[d.center], p_s=p.p[d.center])


def run_case(gate, method, *, rounds=3, capture=None, diagonal='uniform'):
    """Start each case at equilibrium. Exclude diagnostics and visualization I/O."""
    if method not in METHODS or type(rounds) is not int or rounds < 0:
        raise ValueError('expected L1, L2, L3, surface or layer and nonnegative rounds')
    start = perf_counter()
    grid = AdaptiveNMOS(diagonal=diagonal) if method in DEPTHS else None
    d = grid.device if grid else NMOS(.5, int(method[1]))
    built = perf_counter()
    eq = d.equilibrium(gate)
    equilibrated = perf_counter()
    p = d.solve(eq, gate, .05)
    solved = perf_counter()
    stages = []
    info = dict(marked=0, balance=0, restitch=0, equilibrium_iterations=eq.iterations,
                equilibrium_s=equilibrated-built, newton_s=solved-equilibrated)
    for step in range(rounds+1):
        keys = grid.mark(p, depth_nm=DEPTHS[method]) if grid else []
        marked = perf_counter()
        stages.append(dict(**observe(p), **info, build_s=built-start, mark_s=marked-solved,
                           solve_s=solved-built, total_s=marked-start, remaining=len(keys)))
        if capture:
            capture(p, grid, step)
        if not keys or step == rounds:
            break
        start = perf_counter()
        trial = grid.refine(p, keys)
        built = perf_counter()
        p = trial.solve()
        solved = perf_counter()
        info = dict(marked=len(keys), balance=len(trial.change.split)-len(keys),
                    restitch=len(trial.change.restitch), equilibrium_iterations=0,
                    equilibrium_s=0., newton_s=solved-built)
    return stages


def snapshot(p, grid, step):
    """Only the first replicate needs a drawing. Cache actual interface values and leaves."""
    d = p.device
    xy = np.asarray(d.mesh.points)*1e9
    ids = np.flatnonzero(xy[:, 1] == 0.)
    ids = ids[np.argsort(xy[ids, 0])]
    data = dict(x=xy[ids, 0].tolist(), psi=p.psi[ids+d.offset].tolist(),
                n=p.n[ids].tolist(), step=step)
    if grid:
        data['leaves'] = [[k.x, k.y, k.level] for k in grid.box.patches]
        data['pitch'] = grid.pitch
        data['diagonal'] = grid.diagonal
    else:
        data['y'] = np.unique(xy[:, 1]).tolist()
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--gates', nargs='+', type=float, default=[.5, .9, 1.2])
    parser.add_argument('--profiles', type=Path)
    parser.add_argument('--diagonal', choices=('uniform', 'checkerboard'), default='uniform',
                        help='diagonals of ordinary squares in adaptive meshes')
    args = parser.parse_args()
    if args.repeats < 1 or args.rounds < 0:
        parser.error('need positive repeats and nonnegative rounds')
    data = dict(length_um=.5, Vd=.05, Vs=0., Vb=0., parameters=asdict(NMOSParameters()),
                repeats=args.repeats, max_rounds=args.rounds, gates=args.gates,
                python=platform.python_version(), scipy=scipy.__version__, numpy=np.__version__,
                methods=METHODS, depth_nm=DEPTHS, diagonal=args.diagonal, runs=[])
    profiles = []
    run_case(.9, 'L1')  # Unrecorded warmup.
    for rep in range(args.repeats):
        for gate in args.gates:
            for method in METHODS if rep % 2 == 0 else reversed(METHODS):
                def capture(p, grid, step):
                    profiles.append(dict(gate=gate, method=method, **snapshot(p, grid, step)))
                rows = run_case(gate, method, rounds=args.rounds, diagonal=args.diagonal,
                                capture=capture if rep == 0 and args.profiles else None)
                run = dict(gate=gate, method=method, repeat=rep+1, stages=rows,
                           total_s=sum(r['total_s'] for r in rows),
                           solve_s=sum(r['solve_s'] for r in rows))
                data['runs'].append(run)
                print(rep+1, gate, method, rows[-1]['vertices'], rows[-1]['Id'],
                      round(run['total_s'], 3), flush=True)
                args.out.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
        if rep == 0 and args.profiles:
            args.profiles.write_text(json.dumps(profiles, separators=(',', ':'), allow_nan=False))


if __name__ == '__main__':
    main()
