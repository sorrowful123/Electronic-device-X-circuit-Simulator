"""Paired DC nMOS runs. Change only the diagonal of ordinary square leaves."""
import argparse
import json
from pathlib import Path

import numpy as np

from .nmos_adaptive import DEPTHS, run_case


def _peak(a):
    return float(np.max(abs(a), initial=0.))


def _check(left, right):
    a, patches, marks = left
    b, other, selected = right
    d, e = a.device, b.device
    stats = dict(same_leaves=patches.keys() == other.keys(), same_marks=marks == selected,
                 same_points=np.array_equal(d.stack.points, e.stack.points),
                 same_edges=np.array_equal(d.edges, e.edges),
                 rel_Id=abs(b.currents[0]/a.currents[0]-1),
                 same_steps=a.iterations == b.iterations)
    if not stats['same_leaves'] or not stats['same_points']:
        return stats  # Never subtract arrays defined at different points.
    seams = {k for k, p in patches.items() if p.mask}
    different = {k for k, p in patches.items() if p.cells != other[k].cells}
    expected = {k for k in patches if k not in seams and (k.x+k.y) % 2}
    stats.update(ordinary=len(patches)-len(seams), seams=len(seams), flipped=len(different),
                 same_seams=not different.intersection(seams), correct_pattern=different == expected,
                 max_dK=_peak((d._K-e._K).data), max_darea=_peak(d.mesh.areas-e.mesh.areas),
                 max_ddoping=_peak(d.doping-e.doping), max_dpsi_V=_peak(a.psi-b.psi),
                 rel_n=_peak(b.n/a.n-1), rel_p=_peak(b.p/a.p-1))
    if stats['same_edges']:
        stats.update(max_dface=_peak(d.faces-e.faces),
                     max_djn=_peak(a.jn-b.jn), max_djp=_peak(a.jp-b.jp))
    # Evaluate at exactly the same state to separate operator from solution changes.
    args = (a.state, a.gate, a.drain)
    stats['max_dJ'] = _peak((d.jacobian(*args)-e.jacobian(*args)).data)
    stats['max_dF'] = _peak(d.residual(*args)-e.residual(*args))
    return stats


def compare(gate, method, *, rounds=3, reverse=False):
    """Select independently at every stage. All extra comparison work is untimed."""
    if method not in DEPTHS:
        raise ValueError('expected surface or layer')
    order = ('uniform', 'checkerboard')
    runs, saved = {}, {}
    for name in reversed(order) if reverse else order:
        states = []

        def capture(point, grid, step):
            marked = frozenset(grid.mark(point, depth_nm=DEPTHS[method]))
            states.append((point, grid.box.patches.copy(), marked))

        stages = run_case(gate, method, rounds=rounds, capture=capture, diagonal=name)
        runs[name] = dict(stages=stages, total_s=sum(r['total_s'] for r in stages),
                          solve_s=sum(r['solve_s'] for r in stages))
        saved[name] = states
    left, right = (saved[k] for k in order)
    return dict(gate=gate, method=method, runs=runs, same_stage_count=len(left)==len(right),
                checks=[_check(a, b) for a, b in zip(left, right)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--gates', nargs='+', type=float, default=[.9, .5, 1.2])
    parser.add_argument('--repeats', type=int, default=1)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('repeats must be positive')
    data = dict(length_um=.5, Vd=.05, Vs=0., Vb=0., repeats=args.repeats, pairs=[])
    run_case(.9, 'L1')  # Warm up SciPy outside the comparison.
    for rep in range(args.repeats):
        for gate in args.gates:
            for i, method in enumerate(DEPTHS):
                row = compare(gate, method, reverse=(i+rep) % 2 == 1)
                data['pairs'].append(dict(repeat=rep+1, **row))
                args.out.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
                print(rep+1, gate, method, row['checks'][-1],
                      {k: round(v['total_s'], 3) for k, v in row['runs'].items()}, flush=True)


if __name__ == '__main__':
    main()
