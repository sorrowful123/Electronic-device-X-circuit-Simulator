"""CPU incremental refinement loop, optionally audited against full reconstruction."""

import argparse
import json
from math import ceil
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse.linalg import LinearOperator, cg, spsolve

from device.local_stitch import LocalBox
from device.stitching import QuadTree
from .poisson_stitch import field, stiffness, volume, RTOL


def _density(x, y):
    return field(x,y)[1]


def _mark(box, phi, fraction, share):
    # One global pass over the current solution, independent of the update method.
    scores = {}
    for k,patch in box.patches.items():
        v = [phi[i] for tri in patch.cells for i in tri]
        scores[k] = max(v)-min(v)
    if share is not None:
        count = ceil(share*len(scores))
        return sorted(scores, key=lambda k: (-scores[k],k))[:count]
    cut = fraction*max(scores.values())
    return [k for k,span in scores.items() if span >= cut]


def _conditions(points):
    x,y = np.asarray(points).T
    exact = field(x,y)[0]
    free = (x != 0.) & (x != x.max())
    return exact, free, np.where(free,0.,exact)


def _solve(box, matrix, initial):
    start = perf_counter()
    exact, free, phi = _conditions(box.points)
    body = np.asarray(box.body)
    a = matrix[free][:,free]
    b = (body-matrix @ phi)[free]
    diagonal = 1./a.diagonal()
    pre = LinearOperator(a.shape, matvec=lambda v: diagonal*v, dtype=float)
    count = 0

    def record(_):
        nonlocal count
        count += 1

    x0 = None if initial is None else initial[free]
    phi[free], info = cg(a,b,M=pre,x0=x0,rtol=RTOL,atol=0.,maxiter=10000,callback=record)
    elapsed = perf_counter()-start
    r = matrix @ phi - body
    residual = float(np.linalg.norm(r[free])/np.linalg.norm(b))
    charge = float(r[~free].sum()+body.sum())
    if info or not (residual <= 2*RTOL and abs(charge) <= 1e-7):
        raise ArithmeticError(f'CG info={info}, residual={residual}, charge={charge}')
    rms = float(np.sqrt(np.average((phi-exact)**2,weights=box.areas)))
    return phi, dict(iterations=count, solve_s=elapsed, rms_V=rms,
                     residual=residual, charge_C_m=charge)


def _audit(tree, keys, mode, box, matrix, phi):
    """Time the same work as local update plus CSR packing. Exclude comparison."""
    start = perf_counter()
    if keys:
        tree = tree.refine(keys)
    fresh = tree.stitch(mode)
    mesh = fresh.mesh
    full = stiffness(mesh)
    body = volume(mesh,_density)
    elapsed = perf_counter()-start

    ids = {p:i for i,p in enumerate(box.points)}
    order = np.array([ids[p] for p in mesh.points])
    if (len(box.points) != len(order) or tree.leaves != box.patches.keys()
            or any(box.patches[k].mask != mask for k,mask in fresh.masks.items())):
        raise ArithmeticError('新舊建網結果的頂點、葉格或接縫不同')
    _,free,direct = _conditions(mesh.points)
    direct[free] = spsolve(full[free][:,free],(body-full @ direct)[free])
    err = dict(full_s=elapsed,
               area_m2=float(np.max(abs(np.asarray(box.areas)[order]-mesh.areas))),
               load_C_m=float(np.max(abs(np.asarray(box.body)[order]-body))),
               matrix_F_m=float(np.max(abs((matrix[order][:,order]-full).data),initial=0.)),
               potential_V=float(np.max(abs(phi[order]-direct))))
    if not (err['area_m2'] <= 1e-13 and err['load_C_m'] <= 1e-13
            and err['matrix_F_m'] <= 1e-12 and err['potential_V'] <= 1e-7):
        raise ArithmeticError(f'局部更新與重建不符 {err}')
    return tree,err


def experiment(base=16, rounds=3, *, mode='boundary', fraction=.1, share=None,
               transfer='p1', check=True):
    """Drive refinement with the incremental solution. Full meshes only audit it."""
    if (type(base) is not int or base < 2 or type(rounds) is not int or rounds < 0
            or not 0 < fraction <= 1 or (share is not None and not 0 < share <= 1)
            or transfer not in ('p1','bilinear')):
        raise ValueError('請檢查格數、輪數、選格條件及插值方式')
    tree = QuadTree([['bulk']*(2*base)]*base, 1/base)
    result = dict(base=base, mode=mode, fraction=fraction if share is None else None,
                  share=share, transfer=transfer, rtol=RTOL, steps=[])
    phi = None
    for step in range(rounds+1):
        start = perf_counter()
        keys = [] if step == 0 else _mark(box,phi,fraction,share)
        marked = perf_counter()
        if step == 0:
            box = LocalBox(tree,mode,density=_density)
            update = None
        else:
            update = box.refine(keys)
        updated = perf_counter()
        matrix = box.stiffness()
        packed = perf_counter()
        initial = None if update is None else update.prolong(phi,transfer)
        ready = perf_counter()
        phi, stats = _solve(box,matrix,initial)
        row = dict(step=step, nodes=len(phi), leaves=len(box.patches), marked=len(keys),
                   split=len(update.split) if update else 0,
                   restitch=len(update.restitch) if update else 0,
                   rebuilt=len(update.added) if update else len(box.patches),
                   touched=len(update.touched) if update else len(phi),
                   mark_s=marked-start, update_s=updated-marked, csr_s=packed-updated,
                   local_s=packed-marked, transfer_s=ready-packed, **stats)
        if check:
            tree,row['audit'] = _audit(tree,keys,mode,box,matrix,phi)
        result['steps'].append(row)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=int, default=16)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--mode', choices=('boundary','center'), default='boundary')
    parser.add_argument('--transfer', choices=('p1','bilinear'), default='p1')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--fraction', type=float, default=.1, help='fraction of largest span')
    group.add_argument('--share', type=float, help='fraction of leaves to split before balancing')
    parser.add_argument('--no-check', action='store_false',dest='check',
                        help='skip the full mesh and independent direct solve')
    parser.add_argument('--out',type=Path)
    args = vars(parser.parse_args())
    path = args.pop('out')
    result = experiment(**args)
    for row in result['steps']:
        print(row['step'], row['nodes'], 'nodes, rebuilt',row['rebuilt'],'of',row['leaves'],
              'leaves, CG',row['iterations'],f"RMS {row['rms_V']:.6g} V",
              f"local {row['local_s']:.5f} s",
              f"full {row['audit']['full_s']:.5f} s" if args['check'] else '')
    if path:
        path.write_text(json.dumps(result,allow_nan=False,indent=2)+'\n',encoding='utf8')


if __name__ == '__main__':
    main()
