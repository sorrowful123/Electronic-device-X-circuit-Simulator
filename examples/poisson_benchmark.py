"""FP64 one-dimensional Poisson comparison on CPU and optional NVIDIA CUDA.

Run python3 -B -m examples.poisson_benchmark --out m5.json
Sizes are (number of edges, number of independent right-hand sides).
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import scipy
from scipy.linalg import solve_banded
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

from device.mesh import Mesh1D
from device.poisson_scan import LineBatch, defect, scan, verify
from examples.poisson_cuda import SOURCE, WIDTH, Stencil, compare_stencils


DEFAULT_CASES = ((65536, 1), (262144, 1), (1048576, 1))
STAGES = ('assemble', 'h2d', 'direct', 'correction', 'solve', 'd2h', 'total')


def manufactured(edges, batch):
    """One metre, epsilon = 1 F/m. First row reproduces the M2 sine solution."""
    if edges < 2 or batch < 1:
        raise ValueError("at least two edges and one independent case required")
    x = np.linspace(0., 1., edges+1)
    index = np.arange(batch, dtype=np.float64)/batch
    contacts = np.column_stack((.2*index, -.1*index))
    rho = (1.+index[:, None]) * (np.pi**2 * np.sin(np.pi*x))
    rho[:, [0, -1]] = 0.
    return Mesh1D(x), np.ones(edges), rho, contacts


def cpu_system(batch, name):
    """Prepare one reduced tridiagonal matrix shared by all columns of the RHS."""
    g, q, contacts = batch.arrays
    main = g[:-1]+g[1:]
    off = -g[1:-1]
    rhs = q.copy()
    rhs[:, 0] += g[0]*contacts[:, 0]
    rhs[:, -1] += g[-1]*contacts[:, 1]
    if name == 'banded':
        bands = np.zeros((3, len(main)))
        bands[0, 1:], bands[1], bands[2, :-1] = off, main, off

        def solve(values):
            return solve_banded((1, 1), bands, values.T, check_finite=False)
    elif name == 'sparse':
        csr = diags((off, main, off), offsets=(-1, 0, 1), format='csr')

        def solve(values):
            return spsolve(csr, values.T)
    else:
        raise ValueError("unknown matrix solver")

    def run(correction=None):
        values = rhs if correction is None else correction
        ends = contacts if correction is None else np.zeros_like(contacts)
        inner = solve(values).reshape(len(main), len(contacts)).T
        return np.column_stack((ends[:, 0], inner, ends[:, 1]))

    return run


def check_solution(data, batch, phi, raw=None):
    """Gate each trial by true residuals and the discrete sine eigenvalue.

    Report continuum error separately so spatial error cannot hide a bad solve.
    """
    checks = verify(batch, phi)
    mesh, _, rho, contacts = data
    n = mesh.n_edges
    x = np.asarray(mesh.x)
    ramp = contacts[:, :1]*(1-x) + contacts[:, 1:]*x
    exact = ramp + rho/(np.pi**2)
    discrete = ramp + rho/(2*n*np.sin(np.pi/(2*n)))**2
    error = float(np.max(np.abs(discrete-phi)))
    if not np.isfinite(error) or error > 2e-8:
        raise ValueError(f"discrete reference error {error:.4g} V exceeds 2e-8 V")
    rms = np.sqrt(np.average((exact-phi)**2, axis=1, weights=mesh.control_lengths))
    raw_error = error if raw is None else float(np.max(np.abs(discrete-raw)))
    return dict(**checks, raw_discrete_error_V=raw_error, max_discrete_error_V=error,
                max_rms_V=float(rms.max()))


def _cuda():
    """Load CUDA only on request. Neither emulation nor a CPU fallback is timed as CUDA."""
    start = perf_counter()
    try:
        import cupy as cp
        runtime = cp.cuda.runtime
        if getattr(runtime, 'is_hip', False) or runtime.getDeviceCount() < 1:
            raise RuntimeError("no NVIDIA CUDA device")
        index = runtime.getDevice()
        props = runtime.getDeviceProperties(index)
        name = props['name']
        cp.cuda.Device(index).synchronize()
        return cp, dict(status='ready', name=name.decode() if isinstance(name, bytes) else name,
                        device=index, memory_bytes=int(props['totalGlobalMem']),
                        compute_capability=cp.cuda.Device(index).compute_capability,
                        driver_api=runtime.driverGetVersion(), runtime=runtime.runtimeGetVersion(),
                        cupy=cp.__version__, init_ms=(perf_counter()-start)*1000)
    except (ImportError, OSError, RuntimeError) as exc:
        return None, dict(status='unavailable', reason=f"{type(exc).__name__}: {exc}")


def _trial(data, name, cp, stencil):
    """Wall-clock stages. Inputs start on the host, final voltages return there."""
    start = perf_counter()
    batch = LineBatch(*data)
    if stencil is not None:
        assembled = perf_counter()
        g, q, bc = (cp.asarray(a) for a in batch.arrays)
        cp.cuda.get_current_stream().synchronize()
        uploaded = perf_counter()
        initial = scan(g, q, bc, xp=cp)
        cp.cuda.get_current_stream().synchronize()
        direct = perf_counter()
        correction = stencil(g, q, initial)
        device_phi = initial + scan(g, correction, cp.zeros_like(bc), xp=cp)
        cp.cuda.get_current_stream().synchronize()
        solved = perf_counter()
        phi = cp.asnumpy(device_phi)
        done = perf_counter()
        raw = cp.asnumpy(initial)  # diagnostics only, outside end-to-end timing
    else:
        if name == 'numpy':
            def solve(correction=None):
                if correction is None:
                    return scan(*batch.arrays)
                return scan(batch.g, correction, np.zeros_like(batch.contacts))
        else:
            solve = cpu_system(batch, name)
        assembled = uploaded = perf_counter()
        raw = solve()
        direct = perf_counter()
        phi = raw + solve(defect(batch.g, batch.q, raw))
        solved = done = perf_counter()
    durations = (assembled-start, uploaded-assembled, direct-uploaded, solved-direct,
                 solved-uploaded, done-solved, done-start)
    times = {k: 1000*t for k, t in zip(STAGES, durations)}
    return phi, times, check_solution(data, batch, phi, raw)


def _measure(data, name, repeats, cp, stencil=None):
    phi, first, checks = _trial(data, name, cp, stencil)
    samples = []
    for _ in range(repeats):
        phi, times, current = _trial(data, name, cp, stencil)
        samples.append(times)
        checks = {k: max(v, current[k]) for k, v in checks.items()}
    median, iqr = {}, {}
    for stage in STAGES:
        lo, mid, hi = np.percentile([s[stage] for s in samples], [25, 50, 75])
        median[stage], iqr[stage] = float(mid), float(hi-lo)
    return phi, dict(**checks, first_ms=first, samples_ms=samples, median_ms=median,
                     iqr_ms=iqr, systems_per_s=1000*len(phi)/median['total'])


def _host():
    cpu = platform.processor() or platform.machine()
    cpuinfo = Path('/proc/cpuinfo')
    if cpuinfo.is_file():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith('model name'):
                cpu = line.partition(':')[2].strip()
                break
    threads = {k: os.environ.get(k) for k in
               ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')}
    return dict(cpu=cpu, logical_cpus=os.cpu_count(), thread_settings=threads,
                system=platform.system(), python=platform.python_version(),
                numpy=np.__version__, scipy=scipy.__version__)


def benchmark(cases=DEFAULT_CASES, *, repeats=7, gpu='auto'):
    """Report only validated measurements. Explicitly distinguish unavailable devices."""
    if gpu not in ('off', 'auto', 'required') or repeats < 1 or not cases:
        raise ValueError("invalid benchmark options")
    cp, info = (None, {'status': 'off'}) if gpu == 'off' else _cuda()
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in (root/'device/mesh.py', root/'device/poisson_scan.py',
                 root/'examples/poisson_cuda.py', SOURCE, Path(__file__)):
        digest.update(path.read_bytes())
    report = dict(schema=1, source_sha256=digest.hexdigest(), dtype='float64', repeats=repeats,
                  block_width=WIDTH, correction_steps=1,
                  host=_host(), gpu=info, cases=[])
    kernels = None
    for edges, count in cases:
        data = manufactured(edges, count)
        solvers = {}
        case = dict(edges=edges, batch=count, interior_dofs=edges-1, interior_nnz=3*edges-5,
                    solvers=solvers, speedup=None)
        report['cases'].append(case)
        for name in ('banded', 'sparse', 'numpy'):
            phi, solvers[name] = _measure(data, name, repeats, None)
            if name == 'banded':
                reference = phi
            else:
                solvers[name]['max_vs_banded_V'] = float(np.max(np.abs(phi-reference)))
        if cp is not None:
            try:
                if kernels is None:
                    kernels = {'cuda': Stencil(cp, False), 'cuda_ghost': Stencil(cp, True)}
                for key, kernel in kernels.items():
                    cuda_phi, timing = _measure(data, key, repeats, cp, kernel)
                    timing['max_vs_numpy_V'] = float(np.max(np.abs(cuda_phi-phi)))
                    timing['max_vs_banded_V'] = float(np.max(np.abs(cuda_phi-reference)))
                    solvers[key] = timing
                case['stencils'] = compare_stencils(cp, kernels, LineBatch(*data), repeats)
                ghost = solvers['cuda_ghost']['median_ms']
                case['speedup'] = {key: {s: stats['median_ms'][s]/ghost[s] for s in ('solve', 'total')}
                                   for key, stats in solvers.items() if key != 'cuda_ghost'}
                info['status'] = 'measured'
            except Exception as exc:
                # Keep the successful runs and workload that triggered the failure for diagnosis.
                info.update(status='failed', reason=f"{type(exc).__name__}: {exc}",
                            failed_edges=edges, failed_batch=count)
                break
    return report


def _size(text):
    n, sep, b = text.lower().partition('x')
    if not sep or not (n.isdecimal() and b.isdecimal()) or int(n) < 2 or int(b) < 1:
        raise argparse.ArgumentTypeError("use EDGESxBATCH, e.g. 4096x16")
    return int(n), int(b)


def main():
    parser = argparse.ArgumentParser(description='一維 Poisson FP64 單例與批次實驗')
    parser.add_argument('--out', type=Path, default=Path('m5.json'))
    parser.add_argument('--case', action='append', type=_size, help='格數x批次，可重複')
    parser.add_argument('--repeats', type=int, default=7)
    parser.add_argument('--gpu', choices=['off', 'auto', 'required'], default='auto')
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    report = benchmark(args.case or DEFAULT_CASES, repeats=args.repeats, gpu=args.gpu)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+'\n',
                        encoding='utf-8')
    info = report['gpu']
    print('GPU', info['status'], info.get('reason', info.get('name', '')))
    print('edges  batch    banded    sparse     numpy    global     ghost    banded/ghost  (median total ms)')
    for case in report['cases']:
        times = ' '.join(f"{case['solvers'][k]['median_ms']['total']:9.4f}"
                         if k in case['solvers'] else '       --'
                         for k in ('banded', 'sparse', 'numpy', 'cuda', 'cuda_ghost'))
        ratio = case['speedup']
        speed = f"{ratio['banded']['total']:9.3f}x" if ratio else '        --'
        print(f"{case['edges']:5}  {case['batch']:5} {times}   {speed}")
    print('Report', args.out)
    if info['status'] == 'failed' or (args.gpu == 'required' and info['status'] != 'measured'):
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
