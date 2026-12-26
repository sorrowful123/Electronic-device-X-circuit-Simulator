"""Four-terminal checks for the isolated separated-transport candidate."""
from itertools import product
import unittest

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq

from ADEngine import ADContext
from examples.bsim3_compare import body_study as load, separated as sep


def variables(v, mode="dense"):
    ctx = ADContext(mode, 4) if mode == "dense" else ADContext(mode)
    return [ctx.Var(x, i) for i, x in enumerate(v)]


def gradient(x):
    return np.array([x.getDeriv(i) for i in range(4)])


class TransportTests(unittest.TestCase):
    def test_current_and_slopes_against_direct_integration(self):
        # Independent 144-node quadrature in sqrt(psi), including p_j and p_b.
        # For the off state, use five-point differences of that integral
        # (0.1 mV) for gmb and gs to avoid cancellation of potential slopes.
        # SI units. Columns are I, gm, gds, gmb, gs. F=1.
        cases = [
            (4.7, (3.25, 1.81, 0., 0.),
             [1.1510168338864e-3, 7.325622881974e-4, 9.249545926232e-5,
              2.745205171867e-4, -1.0995782646464e-3]),
            (.55, (3., 1.81, -2., 0.),
             [3.284599610753e-3, 2.995493501886e-3, 9.42399035078e-6,
              6.232293327568e-4, -3.628146824994e-3]),
            (4.7, (3.25, 0., 0., 0.),
             [0., 0., 1.121048186467e-3, 0., -1.121048186467e-3]),
            (.55, (0., 3., -2., 0.),
             [2.035212682920e-24, 6.354249538024e-23, 1.999191708928e-25,
              1.51459517759e-23, -7.88883663269e-23]),
        ]
        for mode in ("dense", "sparse"):
            for length, v, expected in cases:
                with self.subTest(mode=mode, length=length, v=v):
                    state = sep.transport(*variables(v, mode), length=length*1e-6)
                    np.testing.assert_allclose([float(state.id), *gradient(state.id)],
                                               expected, rtol=3e-10, atol=0.)

    def test_near_zero_and_invalid_parameters(self):
        for d in (-1e-14, 1e-14):
            state = sep.transport(3.25, d, 0., 0.)
            self.assertAlmostEqual(state.id/d, 1.121048186467e-3, places=13)
        for kwargs in (dict(length=0.), dict(vsat=-1.), dict(length=np.nan)):
            with self.assertRaises(ValueError):
                sep.transport(3., 1., 0., 0., **kwargs)

    def test_curvature_across_former_saturation_boundary(self):
        # j = hd + b required a branch in the old law. Check approach of the
        # left and right estimates of the second drain derivative here.
        def gap(vd):
            s = sep.transport(3.25, vd, 0., 0.)
            return s.j - (s.hd + s.b)

        def slopes(vd):
            s = sep.transport(*variables([3.25, vd, 0., 0.]))
            return np.array([x.getDeriv(1) for x in (s.id, *sep.charges(s))])

        d = brentq(gap, 1.5, 2.)
        middle = slopes(d)
        errors = []
        for eps in (1e-4, 1e-5):
            left = (middle - slopes(d-eps))/eps
            right = (slopes(d+eps) - middle)/eps
            errors.append(abs(right-left))
        self.assertLess(errors[1][0], 5e-8)  # A/V²
        self.assertLess(max(errors[1][1:]), 2e-17)  # C/V²
        self.assertTrue(np.all(errors[1] <= .2*errors[0]))

    def test_drift_bound_and_diffusion_limit(self):
        for factor in (.12025, 1.):
            # Artificial slow corner exercises safeguarded Newton steps.
            s = sep.transport(3.3, 3.3, 0., 0., length=.55e-6, vsat=factor*sep.VSAT)
            for h in (s.hs, .5*(s.hs+s.hd), s.hd):
                p, r = sep._p(h, s.b, s.j)
                self.assertLess(s.j/r, 1.)
                self.assertAlmostEqual(h*s.j/r + s.b*s.j/p, s.j, places=12)
        # In deep subthreshold, p tends to b, h(x) is linear and hd << hs.
        s = sep.transport(*variables([0., 3., -2., 0.]), length=.55e-6)
        _, qd, _, qs = sep.charges(s)
        self.assertLess(float(qd), 0.)
        self.assertAlmostEqual(float(qd/(qd+qs)), 1/3, places=12)
        np.testing.assert_allclose(gradient(qs), 2*gradient(qd), rtol=1e-11, atol=0.)


def direct_channel(state, *, local_j=None, rho_d=1.):
    """Independent shooting check in x/L with the local velocity law (351)."""

    j = state.j if local_j is None else local_j

    def y(h):
        return (np.sqrt(sep.GAMMA**2 + 4*(state.k-h)) - sep.GAMMA)/2

    # Independently integrate D-Avg over h. h dv = -(h/n(h) + UT) dh.
    def weight(h):
        return h/(1 + sep.GAMMA/(2*y(h))) + sep.UT

    num = quad(lambda h: weight(h)*(sep.GAMMA*y(h) + h/2), state.hd, state.hs)[0]
    den = quad(weight, state.hd, state.hs)[0]
    uc = sep.VSAT*state.length*(1 + .7048746518*num/den)/.0662325092

    def rhs(x, values):
        h = values[0]
        nu = state.b/sep.UT if local_j is None else 1 + sep.GAMMA/(2*y(h))
        b = nu*sep.UT

        def residual(e):
            ratio = rho_d + (1-rho_d)/np.hypot(1., e)
            return h*e/np.hypot(1., e) + b*ratio*e - j

        e = brentq(residual, 0., 2*j/(rho_d*b), xtol=1e-15)
        return [-nu*uc*e, state.k-y(h)**2, -x*h, -sep.GAMMA*y(h), -(1-x)*h]

    result = solve_ivp(rhs, (0., 1.), [state.hs, 0., 0., 0., 0.], method="DOP853",
                       rtol=2e-12, atol=2e-14)
    if not result.success:
        raise ArithmeticError(result.message)
    return result.y[0, -1], result.y[1:, -1]*state.length*sep.WIDTH*sep.COX


class ChargeTests(unittest.TestCase):
    def test_independent_spatial_integration(self):
        for length, g, d, b in [(4.7, 3.25, 1.81, 0.), (.55, 3., 1.81, -2.),
                                (1., .9, .1, 0.), (.55, 3.3, 3.3, 0.)]:
            state = sep.transport(g, d, b, 0., length=length*1e-6)
            h_end, q = direct_channel(state)
            self.assertAlmostEqual(h_end, state.hd, delta=3e-9)
            np.testing.assert_allclose(sep.charges(state), q, rtol=2e-9, atol=1e-26)

    def test_zero_bias_partition_and_limit_of_derivatives(self):
        for mode in ("dense", "sparse"):
            state = sep.transport(*variables([3.25, 0., 0., 0.], mode))
            _, qd, _, qs = sep.charges(state)
            scale = state.length*sep.WIDTH*sep.COX
            h = float(state.hs)
            nu = float(state.b)/sep.UT
            slope = nu*h/(h + float(state.b))
            for q, divisor in [(qd, 3), (qs, 6)]:
                self.assertAlmostEqual(float(q)/scale, -h/2, places=12)
                self.assertAlmostEqual(q.getDeriv(1)/scale, slope/divisor, places=12)

    def test_charge_matrix_current_reversal_and_gauge(self):
        swap = [0, 3, 2, 1]
        cases = [(4.7, [3.25, 1.81, 0., 0.]), (.55, [3., 1.81, -2., 0.]),
                 (1., [.9, .1, 0., 0.]), (.55, [.1, .3, -.5, 0.]),
                 (4.7, [3.25, 0., 0., 0.]), (1., [2.2, .1, -.2, 1.2])]
        for length, v in cases:
            def evaluate(v):
                state = sep.transport(*v, length=length*1e-6)
                return (state.id, *sep.charges(state))

            eps = 1e-5
            fd = np.array([(np.array(evaluate(v+dv)) - evaluate(v-dv))/(2*eps)
                           for dv in np.eye(4)*eps]).T
            for mode in ("dense", "sparse"):
                with self.subTest(v=v, mode=mode):
                    out = evaluate(variables(v, mode))
                    rev = evaluate(variables([v[i]+.25 for i in swap], mode))
                    jac = np.array([gradient(x) for x in out])
                    q = np.array(list(map(float, out[1:])))
                    np.testing.assert_allclose(jac[0], fd[0], rtol=3e-6, atol=3e-12)
                    np.testing.assert_allclose(jac[1:], fd[1:], rtol=3e-6, atol=3e-21)
                    np.testing.assert_allclose(jac[1:].sum(0), 0., atol=1e-26)
                    np.testing.assert_allclose(jac[1:].sum(1), 0., atol=1e-26)
                    self.assertAlmostEqual(jac[0].sum(), 0., delta=1e-16)
                    self.assertAlmostEqual(q.sum(), 0., delta=1e-26)
                    self.assertAlmostEqual(float(rev[0]), -float(out[0]), delta=1e-15)
                    np.testing.assert_allclose(gradient(rev[0]), -jac[0, swap], atol=1e-15)
                    np.testing.assert_allclose(list(map(float, rev[1:])), q[swap], atol=1e-25)
                    np.testing.assert_allclose([gradient(x) for x in rev[1:]],
                                               jac[1:][swap][:, swap], atol=1e-25)


class LoadLineTests(unittest.TestCase):
    def test_resistive_load(self):
        cases = product(load.LENGTHS, load.BULKS, load.GATES, load.RESISTANCES)
        for length, vb, vg, r in cases:
            def residual(vd):
                return vd - load.VDD + r*sep.transport(vg, vd, vb, 0., length=length).id

            root = brentq(residual, 0., load.VDD)
            for initial in (0., load.VDD):
                with self.subTest(length=length, vb=vb, vg=vg, r=r, initial=initial):
                    vd, count = load_newton(residual, initial)
                    self.assertLessEqual(count, 40)
                    self.assertLessEqual(abs(residual(vd)), load.TOL)
                    self.assertAlmostEqual(vd, root, delta=1e-8)


def load_newton(residual, initial):
    """Same bracket and tolerances as body_study, with an AD Jacobian."""
    ctx = ADContext("dense", 1)
    low, high = 0., load.VDD
    v = initial
    for count in range(41):
        value = residual(ctx.Var(v, 0))
        f, jac = float(value), value.getDeriv(0)
        if not (np.isfinite(f) and np.isfinite(jac)):
            raise ArithmeticError("Nonfinite load-line evaluation")
        if abs(f) <= load.TOL:
            return v, count
        if f < 0:
            low = v
        else:
            high = v
        step = v - f/jac if jac else v
        v = step if low <= step <= high and step != v else .5*(low + high)
    raise ArithmeticError("Load-line iteration limit exceeded")
