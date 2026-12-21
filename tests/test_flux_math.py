import math
import unittest
from decimal import Decimal, localcontext

from .ad_cases import LARGE, MODES, SMALL, check_pair


def bernoulli_reference(x):
    if x == 0:
        return 1., -0.5
    with localcontext() as ctx:
        ctx.prec = 80
        t = Decimal.from_float(x)
        e = t.exp()
        return t/(e - 1), (e - 1 - t*e)/(e - 1)**2


class TestFluxMath(unittest.TestCase):
    def test_bernoulli_limits(self):
        for ctx, mod in MODES:
            with self.subTest(mode=ctx.mode):
                b = mod.bernoulli(ctx.Var(0., 0))
                self.assertEqual((b.getVal(), b.getDeriv(0)), (1., -0.5))
                for x in SMALL + LARGE:
                    with self.subTest(x=x):
                        pos = mod.bernoulli(ctx.Var(x, 0))
                        neg = mod.bernoulli(ctx.Var(-x, 0))
                        check_pair(self, pos, *bernoulli_reference(x))
                        check_pair(self, neg, *bernoulli_reference(-x))
                        self.assertTrue(math.isclose(neg.getVal(), pos.getVal() + x,
                                                     rel_tol=1e-14))

    def test_expm1_small_and_negative(self):
        for ctx, mod in MODES:
            with self.subTest(mode=ctx.mode):
                for x in (0., 1e-18, -1e-18, -40., 0.5):
                    result = mod.expm1(ctx.Var(x, 0))
                    check_pair(self, result, math.expm1(x), math.exp(x))

    def test_non_unit_seed(self):
        for ctx, mod in MODES:
            with self.subTest(mode=ctx.mode):
                x = 0.7 - 3*ctx.Var(0., 1)
                for result, slope in ((mod.bernoulli(x), float(bernoulli_reference(0.7)[1])),
                                      (mod.expm1(x), math.exp(0.7))):
                    self.assertEqual(result.getDeriv(0), 0.)
                    self.assertTrue(math.isclose(result.getDeriv(1), -3*slope,
                                                 rel_tol=1e-12))

    def test_flux_direction(self):
        def flux(d, a):
            return d / math.expm1(d) * math.expm1(a)

        d, a, h = 0.7, -0.2, 1e-6
        fd = (flux(d + 2*h, a - 3*h) - flux(d - 2*h, a + 3*h)) / (2*h)
        for ctx, mod in MODES:
            with self.subTest(mode=ctx.mode):
                f = mod.bernoulli(ctx.Var(d, 0)) * mod.expm1(ctx.Var(a, 1))
                self.assertTrue(math.isclose(f.getVal(), flux(d, a), rel_tol=1e-12))
                jv = 2*f.getDeriv(0) - 3*f.getDeriv(1)
                self.assertLessEqual(abs(jv - fd) / max(1., abs(fd)), 1e-5)
