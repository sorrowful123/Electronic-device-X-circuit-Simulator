import math
import unittest
from decimal import Decimal, localcontext

from .ad_cases import LARGE, MODES, SMALL, check_pair


def reference(x):
    if x == 0:
        return (1., 0.), (0.5, -0.25)
    with localcontext() as ctx:
        ctx.prec = 80
        t = Decimal.from_float(x)
        e = t.exp()
        s, c = (e - 1/e)/2, (e + 1/e)/2
        return (t/s, (s - t*c)/s**2), (1/(1+e), -e/(1+e)**2)


class TestAuxiliary(unittest.TestCase):
    def check_points(self, points):
        for a in points:
            for x in (a, -a):
                expected = reference(x)
                for ctx, mod in MODES:
                    for fn, pair in zip((mod.aux1, mod.aux2), expected):
                        with self.subTest(mode=ctx.mode, fn=fn.__name__, x=x):
                            try:
                                result = fn(ctx.Var(x, 0))
                            except (OverflowError, RuntimeWarning) as exc:
                                self.fail(f"finite result expected: {exc}")
                            check_pair(self, result, *pair)

    def test_zero_and_seams(self):
        self.check_points(SMALL)

    def test_large_inputs(self):
        self.check_points(LARGE)

    def test_non_unit_seed(self):
        for ctx, mod in MODES:
            for fn, (_, slope) in zip((mod.aux1, mod.aux2), reference(400.)):
                with self.subTest(mode=ctx.mode, fn=fn.__name__):
                    result = fn(400. - 3*ctx.Var(0., 1))
                    self.assertTrue(math.isclose(result.getDeriv(1), -3*float(slope),
                                                 rel_tol=1e-12))
                    self.assertEqual(result.getDeriv(0), 0.)

    def test_positive_tail(self):
        for ctx, mod in MODES:
            with self.subTest(mode=ctx.mode):
                d = mod.aux2(ctx.Var(400., 0)).getDeriv(0)
                self.assertTrue(math.isclose(d, -1.9151695967140057e-174, rel_tol=1e-12))
