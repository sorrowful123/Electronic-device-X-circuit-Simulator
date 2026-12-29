"""Adaptive 2-D Box Poisson experiment. Run with python -m examples.poisson_stitch."""

import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import platform
from statistics import median
from time import perf_counter

import numpy as np
import scipy
from scipy import sparse

from device.stitching import QuadTree

SOURCES = ('assembly/__init__.py', 'assembly/core.py', 'assembly/linear.py',
           'assembly/preconditioner.py', 'assembly/krylov.py', 'device/mesh.py',
           'device/plane.py', 'device/stitching.py', 'examples/poisson_stitch.py')
MODES = ('boundary', 'center')
RTOL = 1e-10
FRACTION = 0.1


def field(x, y):
    """Manufactured potential [V], charge [C/m³], epsilon = 1 F/m."""
    a = 2*np.pi*y
    f = 1 + .15*np.cos(a)
    dy = -.15*2*np.pi*np.sin(a)
    dyy = -.15*(2*np.pi)**2*np.cos(a)
    width = .18
    t = np.tanh((x-f)/width)
    return .5*(1+t), .5*(1-t*t)*(2*t*(1+dy*dy)/width**2 + dyy/width)


def volume(mesh, density):
    """Degree-two quadrature on each vertex's part of the circumcentric dual.

    For CCW edge a->b, the circumcenter lies w times the left normal
    past the midpoint, w = half cotangent. Each endpoint owns one half.
    """
    points = np.asarray(mesh.points)
    cells = np.asarray(mesh.cells)
    weights = np.asarray(mesh.weights)
    loads = np.zeros(len(points))
    for i in range(3):
        a, b = cells[:, i], cells[:, (i+1)%3]
        w = weights[:, i]
        edge = points[b]-points[a]
        area = w*np.sum(edge**2, axis=1)/4
        mid = (points[a]+points[b])/2
        center = mid+w[:, None]*np.stack((-edge[:, 1], edge[:, 0]), axis=1)
        for ids in (a, b):
            p = points[ids]
            shift = (p+mid+center)/6
            for vertex in (p, mid, center):
                rho = density(*(shift+.5*vertex).T)
                loads += np.bincount(ids, weights=rho*area/3, minlength=len(points))
    return loads


def stiffness(mesh):
    """Vectorized equivalent of Mesh2D.stiffness for triangles with unit epsilon."""
    cells = np.array(mesh.cells)
    i, j = cells.ravel(), np.roll(cells, -1, axis=1).ravel()
    w = np.asarray(mesh.weights).ravel()
    a = sparse.coo_matrix((w, (i, j)), shape=(len(mesh.points),)*2).tocsr()
    a = a + a.T
    k = (sparse.diags(a.sum(axis=1).A1) - a).tocsr()
    k.eliminate_zeros()
    k.sort_indices()
    return k


def _cuda():
    import cupy as cp
    import cupyx.scipy.sparse as cs
    import cupyx.scipy.sparse.linalg
    device = cp.cuda.Device()
    name = cp.cuda.runtime.getDeviceProperties(device.id)['name']
    return cp, cs, dict(name=name.decode() if isinstance(name, bytes) else str(name),
                        cupy=cp.__version__, runtime=cp.cuda.runtime.runtimeGetVersion())


def _benchmark(matrix, rhs, initial, repeats, backend=None):
    """Warm up once. Synchronize every phase, report median of paired trials."""
    xp, sp = (np, sparse) if backend is None else backend[:2]
    sync = (lambda: None) if backend is None else xp.cuda.Device().synchronize
    cg = sp.linalg.cg
    tol_key = 'rtol' if 'rtol' in inspect.signature(cg).parameters else 'tol'
    timings = []
    for trial in range(repeats+1):
        count = 0

        def record(_):
            nonlocal count
            count += 1

        sync()
        start = perf_counter()
        a = matrix if backend is None else sp.csr_matrix(matrix)
        b, x0 = xp.asarray(rhs), xp.asarray(initial)
        sync()
        loaded = perf_counter()
        diagonal = 1./a.diagonal()
        pre = sp.linalg.LinearOperator(a.shape, matvec=lambda v: diagonal*v, dtype=xp.float64)
        sync()
        ready = perf_counter()
        x, info = cg(a, b, x0=x0, M=pre, callback=record, atol=0.,
                     maxiter=10000, **{tol_key: RTOL})
        sync()
        solved = perf_counter()
        host = x if backend is None else xp.asnumpy(x)
        sync()
        end = perf_counter()
        residual = float(np.linalg.norm(matrix @ host-rhs)/np.linalg.norm(rhs))
        if info != 0 or not np.isfinite(residual) or residual > 2*RTOL:
            raise ArithmeticError(f'CG info={info}, host residual={residual:.4g}')
        if trial:
            t = dict(jacobi_s=ready-loaded, solve_s=solved-ready, linear_s=end-start)
            if backend is not None:
                t.update(h2d_s=loaded-start, d2h_s=end-solved)
            timings.append(t)
    return host, dict(iterations=count, residual=residual,
                      **{key: median(t[key] for t in timings) for key in timings[0]})


def _mark(s, phi, fraction):
    values = phi[np.asarray(s.mesh.cells)]
    starts = [r.start for r in s.triangles.values()]
    span = np.maximum.reduceat(values.max(axis=1), starts) - np.minimum.reduceat(
        values.min(axis=1), starts)
    return [k for k, selected in zip(s.triangles, span >= fraction*span.max()) if selected]


def _solve(s, previous, repeats, backend, status, load, audit):
    start = perf_counter()
    mesh = s.mesh
    x, y = np.asarray(mesh.points).T
    exact, rho = field(x, y)
    free = (x != x.min()) & (x != x.max())
    known = np.where(free, 0., exact)

    def integrate(method):
        if method == 'vertex':
            return rho*mesh.areas
        return volume(mesh, lambda u, v: field(u, v)[1])

    body = integrate(load)
    k = stiffness(mesh)
    a = k[free][:, free].tocsr()
    b = (body - k @ known)[free]
    assembled = perf_counter()
    x0 = s.interpolate(*previous)[free] if previous else np.zeros_like(b)
    initialized = perf_counter()
    row = dict(nodes=len(x), triangles=len(mesh.cells), unknowns=len(b), nnz=a.nnz,
               assembly_s=assembled-start, transfer_s=initialized-assembled)

    def run(device):
        result, stats = _benchmark(a, b, x0, repeats, device)
        v = known.copy()
        v[free] = result
        charge = float((k @ v - body)[~free].sum() + body.sum())
        if not np.isfinite(charge) or abs(charge) > 1e-7:
            raise ArithmeticError(f'charge imbalance {charge:.4g} C/m')
        stats['charge_C_m'] = charge
        return v, stats

    phi, row['cpu'] = run(None)
    error = phi-exact
    row['rms_V'] = float(np.sqrt(np.average(error**2, weights=mesh.areas)))
    row['max_V'] = float(np.max(abs(error)))
    if backend and status['status'] != 'failed':
        try:
            result, stats = run(backend)
            stats['delta_V'] = float(np.max(abs(result-phi)))
            if stats['delta_V'] > 1e-7:
                raise ArithmeticError(f"CPU/GPU voltage mismatch {stats['delta_V']:.4g} V")
            row['gpu'] = stats
        except Exception as exc:
            status.update(status='failed', reason=str(exc), failed_nodes=len(x))
    if audit:
        other = integrate('vertex' if load == 'dual' else 'dual')
        alt, _ = _benchmark(a, (other - k @ known)[free], x0, 1)
        delta = alt-exact[free]
        row['alternate_rms_V'] = float(np.sqrt(mesh.areas[free] @ (delta**2)/mesh.areas.sum()))
    return phi, row


def experiment(base=16, rounds=3, repeats=3, gpu='auto', *, fraction=FRACTION,
               load='dual', audit=False, capture=None):
    """Drive refinement with the boundary solution. Both backends replay each system."""
    if (type(base) is not int or base < 2 or type(rounds) is not int or rounds < 0
            or not 0 < fraction <= 1 or load not in ('dual', 'vertex')
            or type(repeats) is not int or repeats < 1 or gpu not in ('auto','off','required')):
        raise ValueError('請檢查根格數、細分輪數、計時次數與 GPU 模式')
    backend, status = None, {'status': 'off'}
    if gpu != 'off':
        try:
            backend = _cuda()
            status.update(status='available', **backend[2])
        except Exception as exc:
            status.update(status='unavailable', reason=str(exc))
    digest = hashlib.sha256()
    for name in SOURCES:
        digest.update((Path(__file__).resolve().parents[1]/name).read_bytes())
    report = dict(config=dict(base=base, rounds=rounds, repeats=repeats, rtol=RTOL,
                              fraction=fraction, load=load, audit=audit, source_sha256=digest.hexdigest()),
                  cpu=dict(python=platform.python_version(), machine=platform.machine(),
                           numpy=np.__version__, scipy=scipy.__version__,
                           blas_threads=os.getenv('OPENBLAS_NUM_THREADS')), gpu=status, steps=[])
    start = perf_counter()
    tree = QuadTree([['bulk']*(2*base)]*base, 1/base)
    init_s = perf_counter()-start
    previous = {}
    for step in range(rounds+1):
        row = dict(step=step, leaves=len(tree.leaves), init_s=init_s, marked=0, balance=0,
                   refine_s=0.)
        init_s = 0.
        for mode in MODES:
            start = perf_counter()
            s = tree.stitch(mode)
            mesh_s = perf_counter()-start
            phi, result = _solve(s, previous.get(mode), repeats, backend, status, load, audit)
            result['mesh_s'] = mesh_s
            row[mode] = result
            previous[mode] = s, phi
            if capture:
                capture(step, mode, s, phi)
        s, phi = previous['boundary']
        row['seams'] = sum(bool(mask) for mask in s.masks.values())
        if step < rounds:
            start = perf_counter()
            marked = _mark(s, phi, fraction)
            tree = tree.refine(marked)
            row.update(refine_s=perf_counter()-start, marked=len(marked),
                       balance=(len(tree.leaves)-row['leaves'])//3-len(marked))
        for mode in MODES:
            r = row[mode]
            common = r['mesh_s']+r['assembly_s']+r['transfer_s']+row['init_s']+row['refine_s']
            for name in ('cpu','gpu'):
                if name in r:
                    r[name]['total_s'] = common+r[name]['linear_s']
        report['steps'].append(row)
    if status['status'] == 'available':
        status['status'] = 'verified'
    report['totals'] = {}
    for mode in MODES:
        rows = [s[mode] for s in report['steps']]
        cpu = sum(r['cpu']['total_s'] for r in rows)
        shared = sum(r['cpu']['total_s']-r['cpu']['linear_s'] for r in rows)
        totals = dict(cpu_s=cpu, shared_s=shared, ideal_limit=cpu/shared)
        if status['status'] == 'verified':
            for r in rows:
                r['speedup'] = {key: r['cpu'][key]/r['gpu'][key]
                                for key in ('solve_s', 'linear_s', 'total_s')}
            cuda = sum(r['gpu']['total_s'] for r in rows)
            totals.update(gpu_s=cuda, speedup=cpu/cuda)
        report['totals'][mode] = totals
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=int, default=16)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--gpu', choices=('off','auto','required'), default='auto')
    parser.add_argument('--load', choices=('dual','vertex'), default='dual')
    parser.add_argument('--fraction', type=float, default=FRACTION)
    parser.add_argument('--audit', action='store_true', help='compare both loads on each frozen mesh')
    parser.add_argument('--out', type=Path, default=Path('m5-stitch.json'))
    args = parser.parse_args()
    data = experiment(args.base, args.rounds, args.repeats, args.gpu, load=args.load,
                      fraction=args.fraction, audit=args.audit)
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n', encoding='utf8')
    print('GPU', data['gpu'])
    for row in data['steps']:
        for mode in MODES:
            r = row[mode]
            print(row['step'], mode, r['nodes'], 'nodes, RMS', f"{r['rms_V']:.4g} V",
                  'CPU', r['cpu']['iterations'], 'iterations, speedup', r.get('speedup','—'))
    if data['gpu']['status'] == 'failed' or (
            args.gpu == 'required' and data['gpu']['status'] != 'verified'):
        raise SystemExit(2)


if __name__ == '__main__':
    main()
