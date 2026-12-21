"""Shared inputs and assertions for the two derivative representations."""
import math

from ADEngine import ADContext, DenseADVar, SparseADVar

MODES = ((ADContext("dense", 2), DenseADVar), (ADContext("sparse"), SparseADVar))
SMALL = (0., 1e-8, math.nextafter(0.01, 0.), 0.01, math.nextafter(0.01, 1.), 1.)
# In the subnormal tail, values and slopes can round to different magnitudes.
LARGE = (400., 710., 744., 747.9, 748., 749., 750.5, 751.755, 752.449, 1000.)


def check_pair(case, result, value, slope):
    # Absolute tolerances would hide an incorrect zero at large biases.
    for actual, target in ((result.getVal(), value), (result.getDeriv(0), slope)):
        case.assertTrue(math.isclose(actual, float(target), rel_tol=1e-10),
                        f"{actual!r} differs from {float(target)!r}")
