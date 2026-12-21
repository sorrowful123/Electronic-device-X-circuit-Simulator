import math
import operator
import unittest

from ADEngine import ADContext, DenseADVar
from .ad_cases import MODES


class TestComparison(unittest.TestCase):
    def test_zero_and_derivative_scale(self):
        for ctx, _ in MODES:
            z = ctx.Var(0., 0)
            with self.subTest(ctx=ctx, case="zero"):
                self.assertTrue(z.derivApproxEq(z))
                self.assertTrue(z.derivApproxEq(z, tol=0))
            with self.subTest(ctx=ctx, case="large offset"):
                self.assertFalse((z + 1e12).derivApproxEq(2*z + 1e12))
            with self.subTest(ctx=ctx, case="large derivative"):
                self.assertTrue((1e9*z + 1).derivApproxEq((1e9 + 1)*z + 1))

    def test_absolute_tolerance_on_value_and_derivative(self):
        for ctx, _ in MODES:
            with self.subTest(ctx=ctx):
                z = ctx.Var(0., 0)
                delta = ctx.Var(0., 1)*1e-12
                self.assertFalse(z.derivApproxEq(z + 1e-13))
                self.assertTrue(z.derivApproxEq(z + 1e-13, atol=1e-12))
                self.assertFalse(z.derivApproxEq(z + delta))
                self.assertTrue(z.derivApproxEq(z + delta, atol=1e-12))
                self.assertTrue((z + delta).derivApproxEq(z, atol=1e-12))
                self.assertFalse(z.derivApproxEq(z + 2*delta, atol=1e-12))

    def test_relative_tolerance_is_symmetric_and_inclusive(self):
        for ctx, _ in MODES:
            with self.subTest(ctx=ctx):
                x = ctx.Var(1., 0)
                self.assertTrue(x.derivApproxEq(2*x, 0.5))
                self.assertTrue((2*x).derivApproxEq(x, 0.5))
                self.assertFalse(x.derivApproxEq(2*x, 0.49))
                self.assertFalse(x.derivApproxEq(x + 1e-8, tol=0))

    def test_nan_is_never_close(self):
        for ctx, _ in MODES:
            with self.subTest(ctx=ctx):
                nan = ctx.Var(float('nan'), 0)
                self.assertFalse(nan.derivApproxEq(nan))


class TestDimensions(unittest.TestCase):
    def test_seed_must_be_a_vector(self):
        with self.assertRaises(ValueError):
            DenseADVar.ADVar(1., deriv=[[1.], [0.]])

    def test_size_cannot_seed_a_matrix(self):
        with self.assertRaises(ValueError):
            DenseADVar.ADVar(1., size=(1, 2), idx=0)

    def test_incompatible_dimensions(self):
        x = ADContext("dense", 1).Var(1., 0)
        y = ADContext("dense", 2).Var(1., 1)
        for op in (operator.add, operator.sub, operator.mul, operator.truediv):
            for left, right in ((x, y), (y, x)):
                with self.subTest(op=op, size=len(left.deriv)):
                    with self.assertRaises(ValueError):
                        op(left, right)

    def test_comparison_rejects_broadcasting(self):
        a = ADContext("dense", 1).Var(0.)
        b = ADContext("dense", 2).Var(0.)
        self.assertFalse((a + 1.).derivApproxEq(b + 1.))

    def test_unseeded_scalar(self):
        c = DenseADVar.ADVar(3.)
        x = ADContext("dense", 2).Var(2., 1)
        for op in (operator.add, operator.sub, operator.mul, operator.truediv):
            with self.subTest(op=op):
                self.assertTrue(op(c, x).derivEq(op(3., x)))
                self.assertTrue(op(x, c).derivEq(op(x, 3.)))
                self.assertEqual(op(c, c).getDeriv().size, 0)


class TestCalculus(unittest.TestCase):
    def test_derivatives_at_regular_inputs(self):
        for ctx, module in MODES:
            x, y = ctx.Var(2., 0), ctx.Var(3., 1)
            erf_slope = 2 * math.exp(-4.) / math.sqrt(math.pi)
            cases = [
                (x+y, 5., 1., 1.), (x-y, -1., 1., -1.),
                (x*y, 6., 3., 2.), (x/y, 2/3, 1/3, -2/9),
                (3+x, 5., 1., 0.), (3-x, 1., -1., 0.),
                (3*x, 6., 3., 0.), (3/x, 1.5, -0.75, 0.),
                (x**3, 8., 12., 0.),
                (module.exp(x), math.exp(2), math.exp(2), 0.),
                (module.log(x), math.log(2), 0.5, 0.),
                (module.sqrt(x), math.sqrt(2), 0.5/math.sqrt(2), 0.),
                (module.sin(x), math.sin(2), math.cos(2), 0.),
                (module.cos(x), math.cos(2), -math.sin(2), 0.),
                (module.erf(x), math.erf(2), erf_slope, 0.),
                (module.erfc(x), math.erfc(2), -erf_slope, 0.),
            ]
            for result, val, dx, dy in cases:
                with self.subTest(ctx=ctx, result=result):
                    self.assertAlmostEqual(result.getVal(), val, places=13)
                    self.assertAlmostEqual(result.getDeriv(0), dx, places=13)
                    self.assertAlmostEqual(result.getDeriv(1), dy, places=13)
