"""Optional CuPy launches and isolated timings for the M5 Poisson stencil."""

from pathlib import Path

import numpy as np

from device.poisson_scan import defect


SOURCE = Path(__file__).resolve().parents[1]/'device/poisson_ghost.cu'
WIDTH = 256


class Stencil:
    """Same interior rows and arithmetic, with direct or shared-memory loads."""

    def __init__(self, cp, ghost):
        self.cp = cp
        self.ghost = ghost
        self.kernel = cp.RawKernel(SOURCE.read_text(encoding='utf-8'), 'charge_defect',
                                   options=(f'-DGHOST={int(ghost)}', '--fmad=false'))

    def __call__(self, g, q, phi, width=WIDTH, out=None):
        count, rows = q.shape
        if not all(x.dtype == np.float64 and x.flags.c_contiguous for x in (g, q, phi)):
            raise ValueError("expected contiguous FP64 inputs")
        if g.shape != (rows+1,) or phi.shape != (count, rows+2) or not 1 <= rows < 2**31-1024:
            raise ValueError("invalid CUDA stencil dimensions")
        if out is None:
            out = self.cp.empty_like(q)
        if out.shape != q.shape or out.dtype != q.dtype or not out.flags.c_contiguous:
            raise ValueError("invalid CUDA output")
        self.kernel(((rows+width-1)//width, count), (width,), (g, q, phi, out, np.int32(rows)),
                    shared_mem=(width+2)*8 if self.ghost else 0)
        return out


def compare_stencils(cp, kernels, batch, repeats):
    """Time only the local operation. Reuse buffers and validate all rows before timing."""
    g, q, contacts = batch.arrays
    # Use a nontrivial trial independent of the initial Poisson solution.
    x = np.linspace(0., 1., g.size+1)
    trial = contacts[:, :1]+(contacts[:, 1:]-contacts[:, :1])*x + x*(1-x)*(1+x)
    args = tuple(cp.asarray(a) for a in (g, q, trial))
    out = cp.empty_like(args[1])
    reference = defect(g, q, trial)
    timings = []
    for width in (128, 256, 512):
        rows = q.shape[1]
        blocks = (rows+width-1)//width
        entry = dict(width=width, blocks=blocks, last_active=(rows-1)%width+1,
                     shared_bytes=(width+2)*8, trials={})
        if not np.array_equal(reference, defect(g, q, trial, width)):
            raise ValueError(f"CPU tile mismatch at width {width}")
        for name, kernel in kernels.items():
            # An unwritten tail must not inherit a correct value from the previous launch.
            out.fill(np.nan)
            kernel(*args, width, out)
            values = cp.asnumpy(out)
            if not np.array_equal(reference, values):
                raise ValueError(f"CUDA {name} flux mismatch at width {width}")
        # CUDA events include any launch gaps on this stream. Alternate order to
        # avoid always measuring the shared version second.
        groups = {name: [] for name in kernels}
        for i in range(repeats):
            for name in list(kernels)[::1 if i % 2 == 0 else -1]:
                start, end = cp.cuda.Event(), cp.cuda.Event()
                start.record()
                for _ in range(32):
                    kernels[name](*args, width, out)
                end.record()
                end.synchronize()
                groups[name].append(cp.cuda.get_elapsed_time(start, end)/32)
        for name, samples in groups.items():
            entry['trials'][name] = dict(median_ms=float(np.median(samples)), samples_ms=samples)
        timings.append(entry)
    return timings
