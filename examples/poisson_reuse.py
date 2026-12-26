"""Compare preconditioner refresh policies, counting work instead of timing it."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from device.mesh import Mesh1D
from device.poisson_krylov import BlockJacobi, ConvergenceError, fgmres, load, product
from device.poisson_scan import LineBatch, defect, scan, verify
from examples.poisson_benchmark import _cuda, _host, cpu_system
from examples.poisson_cuda import Stencil, WIDTH


SCHEDULE = (0., .001, .01, .5, .501, .51)
POLICIES = ('always', 'frozen', 'on_demand')
RTOL = 1e-8
SOURCES = ('device/mesh.py', 'device/poisson_scan.py', 'device/poisson_ghost.cu',
           'device/poisson_krylov.py', 'examples/poisson_cuda.py',
           'examples/poisson_benchmark.py', 'examples/poisson_reuse.py')


def line(edges, alpha):
    """One metre, grounded ends, a 0.25 C/m² sheet at the material interface."""
    if type(edges) is not int or edges < 2 or edges % 2 or not 0 <= alpha <= 1:
        raise ValueError("use even edges >= 2 and 0 <= alpha <= 1")
    x = np.linspace(0., 1., edges+1)
    mid = (x[:-1] + x[1:])/2
    eps = np.where(mid < .5, 1., 4*(1 + alpha*np.sin(2*np.pi*mid)**2))
    rho = 1 + .5*np.sin(6*np.pi*x)
    rho[edges//2] += .25*edges
    return LineBatch(Mesh1D(x), eps, rho[None, :], [[0., 0.]])


def reference(batch):
    """Cross-check the existing scan against a refined banded direct solve."""
    exact = scan(*batch.arrays)
    banded = cpu_system(batch, 'banded')
    raw = banded()
    refined = raw + banded(defect(batch.g, batch.q, raw))
    verify(batch, exact)
    verify(batch, refined)
    if np.max(abs(exact-refined)) > 2e-8:
        raise ValueError("reference solvers disagree")
    return exact


def checks(batch, phi, exact):
    result = verify(batch, phi)
    flux = batch.g * (phi[0, :-1]-phi[0, 1:])
    i = len(flux)//2
    # Recompute from physical fluxes on the host, independently of Arnoldi.
    residual = np.diff(flux) - batch.q[0]
    relative = float(np.linalg.norm(residual)/np.linalg.norm(batch.q[0]))
    if relative > RTOL:
        raise ValueError(f"host relative charge residual {relative:.4g} exceeds tolerance")
    result.update(error_V=float(np.max(abs(phi-exact))),
                  host_relative_residual=relative,
                  interface_error_C_m2=float(abs(residual[i-1])),
                  imbalance_C_m2=float(flux[-1]-flux[0]-np.sum(batch.q)))
    if result['error_V'] > 2e-8 or abs(result['imbalance_C_m2']) > 1e-7:
        raise ValueError("discrete voltage or integrated charge outside tolerance")
    return result


def _operator(g, xp, stencil):
    if stencil is None:
        return lambda x: product(g, x)
    # The existing CUDA kernel computes q-Ax. Both correction contacts are zero.
    padded = xp.zeros((1, g.size+1), dtype=xp.float64)
    zero = xp.zeros((1, g.size-1), dtype=xp.float64)

    def matvec(x):
        padded[0, 1:-1] = x
        return -stencil(g, zero, padded)[0]
    return matvec


def _series(cases, policy, config, xp, stencil):
    width = config['width']
    count = (config['edges']-2)//width + 1
    pre = None
    last = 0
    points = []
    for alpha, batch, exact in cases:
        # Always use the current operator, even if its local inverse is stale.
        g, q, bc = (xp.asarray(a) for a in batch.arrays)
        matvec = _operator(g, xp, stencil)
        b = load(g, q[0], bc[0])
        point = dict(alpha=alpha, attempts=[])
        points.append(point)
        if pre is None:
            setup = 'initial'
        elif policy == 'always':
            setup = 'always'
        elif policy == 'on_demand' and last >= config['threshold']:
            setup = 'threshold'
        else:
            setup = 'reuse'

        while True:
            if setup != 'reuse':
                pre = BlockJacobi(g, width, xp=xp)
            try:
                x, stats = fgmres(matvec, b, pre, xp=xp, restart=config['restart'],
                                   maxiter=config['maxiter'], rtol=config['rtol'])
            except ConvergenceError as exc:
                stats = exc.stats
                reason = str(exc)
            else:
                phi = np.empty_like(exact)
                phi[:, [0, -1]] = batch.contacts
                phi[0, 1:-1] = x if xp is np else xp.asnumpy(x)
                try:
                    point.update(checks(batch, phi, exact))
                except ValueError as exc:
                    reason = str(exc)
                else:
                    last = stats['iterations']
                    point['attempts'].append(dict(setup=setup, status='ok', **stats))
                    break

            point['attempts'].append(dict(setup=setup, status='failed', reason=reason, **stats))
            if setup != 'reuse' or policy != 'on_demand':
                break
            setup = 'retry'

    attempts = [a for p in points for a in p['attempts']]
    totals = {key: sum(a[key] for a in attempts)
              for key in ('iterations', 'matvecs', 'projection_pairs')}
    return dict(points=points, accepted=sum('error_V' in p for p in points),
                builds=sum(a['setup'] != 'reuse' for a in attempts), blocks=count,
                block_solves=count*totals['iterations'], **totals)


def compare(edges=4096, width=256, *, threshold=60, restart=112, maxiter=128,
            schedule=SCHEDULE, gpu='auto'):
    if (gpu not in ('off', 'auto', 'required') or not schedule or
            any(type(v) is not int or v < 1 for v in (width, threshold, restart, maxiter))):
        raise ValueError("invalid experiment options")
    config = dict(edges=edges, width=width, threshold=threshold, restart=restart,
                  maxiter=maxiter, rtol=RTOL, schedule=list(schedule))
    cases = []
    for alpha in schedule:
        batch = line(edges, alpha)
        cases.append((alpha, batch, reference(batch)))
    digest = hashlib.sha256()
    for file in SOURCES:
        digest.update((Path(__file__).resolve().parents[1]/file).read_bytes())
    report = dict(schema=1, config=config, dtype='float64', source_sha256=digest.hexdigest(),
                  host=_host(),
                  cpu={key: _series(cases, key, config, np, None) for key in POLICIES})
    cp, info = (None, dict(status='off')) if gpu == 'off' else _cuda()
    report['gpu'] = info
    if cp is not None:
        try:
            stencil = Stencil(cp, ghost=True)
            report['cuda'] = {key: _series(cases, key, config, cp, stencil) for key in POLICIES}
            ok = all(r['accepted'] == len(cases) for r in report['cuda'].values())
            info.update(status='verified' if ok else 'incomplete', cuda_threads=WIDTH)
        except Exception as exc:
            info.update(status='failed', reason=f"{type(exc).__name__}: {exc}")
    return report


def main():
    parser = argparse.ArgumentParser(description="M5 一維 FGMRES 與分區預條件器的工作量")
    parser.add_argument('--edges', type=int, default=4096, help="偶數段，材料交界在正中央")
    parser.add_argument('--width', type=int, default=256, help="每個數學子區最多幾列")
    parser.add_argument('--threshold', type=int, default=60, help="上次迭代數達此值就重建")
    parser.add_argument('--restart', type=int, default=112)
    parser.add_argument('--maxiter', type=int, default=128)
    parser.add_argument('--gpu', choices=['off', 'auto', 'required'], default='auto')
    parser.add_argument('--out', type=Path, default=Path('m5-reuse.json'))
    options = vars(parser.parse_args())
    path = options.pop('out')
    try:
        report = compare(**options)
    except ValueError as exc:
        parser.error(str(exc))
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+'\n',
                    encoding='utf-8')
    info = report['gpu']
    print('GPU', info['status'], info.get('reason', info.get('name', '')))
    print('backend policy      passed  setups  steps  matvecs  projections  block solves')
    failed = info['status'] == 'failed'
    for backend in ('cpu', 'cuda'):
        for key, run in report.get(backend, {}).items():
            n = len(run['points'])
            failed |= run['accepted'] != n
            print(f"{backend:7s} {key:10s}  {run['accepted']:2d}/{n:<3d} {run['builds']:6d}"
                  f" {run['iterations']:6d} {run['matvecs']:8d} {run['projection_pairs']:12d}"
                  f" {run['block_solves']:13d}")
    if failed:
        return 1
    return 2 if options['gpu'] == 'required' and info['status'] != 'verified' else 0


if __name__ == '__main__':
    raise SystemExit(main())
