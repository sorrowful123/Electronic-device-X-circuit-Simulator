"""Physical limits and terminal derivatives of the compact MOS examples."""
from dataclasses import replace
import unittest

import numpy as np

from ADEngine import ADContext
from examples.bsim3_compare import local_slope, separated
from examples.bsim3_compare.compact import MOS


def evaluate(m, v, mode="dense"):
    ctx = ADContext(mode, len(v))
    r = m.evaluate(*(ctx.Var(x, k) for k, x in enumerate(v)))
    values = (*r.currents, *r.charges)
    return (np.array(list(map(float, values))),
            np.array([[x.getDeriv(k) for k in range(len(v))] for x in values]))


def check_derivatives(m, v):
    v = np.array(v)
    n = len(v)
    def f(x):
        r = m.evaluate(*x)
        return np.array([*r.currents, *r.charges])

    h = 2e-5
    fd = np.array([(f(v-2*d)-8*f(v-d)+8*f(v+d)-f(v+2*d))/(12*h)
                   for d in h*np.eye(n)]).T
    for mode in ("dense", "sparse"):
        y, jac = evaluate(m, v, mode)
        np.testing.assert_allclose(y, f(v), rtol=1e-11, atol=1e-27)
        np.testing.assert_allclose(jac[:n], fd[:n], rtol=5e-6, atol=1e-11)
        np.testing.assert_allclose(jac[n:], fd[n:], rtol=5e-6, atol=2e-22)
        for start, tol in ((0, 1e-15), (n, 1e-25)):
            a = jac[start:start+n]
            np.testing.assert_allclose(a.sum(0), 0., atol=tol)
            np.testing.assert_allclose(a.sum(1), 0., atol=tol)
            np.testing.assert_allclose(y[start:start+n].sum(), 0., atol=tol)


class CoreTests(unittest.TestCase):
    def test_disabled_clm_matches_local_model(self):
        for length in (.55e-6, 4.7e-6):
            m = MOS("n", length=length, clm=0.)
            for v in ((3., 1.81, -2., 0.), (.35, .05, 0., 0.), (3., 0., 0., 0.)):
                r = m.evaluate(*v)
                i, q, _ = local_slope.evaluate(*v, length=length)
                np.testing.assert_allclose(r.currents, (0., i, 0., -i), rtol=1e-11, atol=0.)
                np.testing.assert_allclose(r.charges, q, rtol=1e-10, atol=1e-28)
                self.assertEqual(float(r.shortening), 0.)

    def test_dibl_and_clm_separate(self):
        v = (3., 2.5, -2., 0.)
        m = MOS("n", length=.55e-6)
        a = m.evaluate(*v)
        b = replace(m, clm=0.).evaluate(*v)
        c = replace(m, dibl=0.).evaluate(*v)
        self.assertGreater(a.shortening, 0.)
        self.assertLess(a.shortening, .3)
        self.assertGreater(a.currents[1], b.currents[1])
        self.assertGreater(a.currents[1], c.currents[1])
        self.assertLess(a.charges[0]+a.charges[2], b.charges[0]+b.charges[2])
        for d in (0., 1e-16, -1e-16):
            y, a = evaluate(m, (3., d, -2., 0.))
            _, base = evaluate(replace(m, clm=0., dibl=0.), (3., 0., -2., 0.))
            self.assertAlmostEqual(a[1, 1], base[1, 1], delta=1e-15)
            if d:
                self.assertAlmostEqual(y[1]/d, base[1, 1], delta=1e-15)
            else:
                self.assertEqual(y[1], 0.)

    def test_symmetry_and_scaling(self):
        m = MOS("n", length=.8e-6)
        v = np.array([2., 1.3, -.4, 0.])
        y, a = evaluate(m, v)
        indices = [0, 3, 2, 1]
        rev, ar = evaluate(m, v[indices]+.25)
        perm = indices+[i+4 for i in indices]
        np.testing.assert_allclose(y, rev[perm], rtol=1e-10, atol=1e-28)
        np.testing.assert_allclose(a, ar[perm][:, indices], rtol=2e-8, atol=1e-26)
        twice, _ = evaluate(replace(m, width=m.width*2), v)
        np.testing.assert_allclose(twice, 2*y, rtol=1e-12)
        mirror = MOS("p", length=m.length, mobility=.0662325092, vsat=separated.VSAT)
        p, ap = evaluate(mirror, -v)
        np.testing.assert_allclose(p, -y, rtol=1e-12)
        np.testing.assert_allclose(ap, a, rtol=1e-12)

    def test_four_terminal_derivatives(self):
        for kind in ("n", "p"):
            for t in (260., 300.15, 380.):
                m = MOS(kind, length=.55e-6, temperature=t)
                for v in ([3., 1.81, -2., 0.], [1., 0., 0., 0.], [.8, .02, -.3, 0.]):
                    check_derivatives(m, np.array(v)*(1 if kind=="n" else -1))

    def test_invalid_inputs(self):
        for arg in (dict(kind="x"), dict(length=0.), dict(width=np.inf), dict(clm=-1.),
                    dict(temperature=0.), dict(dibl=np.nan), dict(mobility=0.)):
            with self.assertRaises(ValueError):
                MOS(**arg)
        with self.assertRaises(ValueError):
            MOS().evaluate(2., np.nan, 0., 0.)

    def test_temperature_low_field_analytic(self):
        from examples.bsim3_compare import reference
        for t in (260., 380.):
            m = MOS(temperature=t)
            ratio = t/reference.TEMP
            hs, _, _, _, _, uc = separated._inputs(
                2., 0., 0., 0., m.length, m.speed/ratio**.5,
                ut=separated.UT*ratio, mobility=m.mu0*ratio**-1.5,
                reference=m.reference-.0015*(t-reference.TEMP))
            expected = separated.COX*m.width*m.speed*hs/(ratio**.5*uc)
            _, a = evaluate(m, [2., 0., 0., 0.])
            self.assertAlmostEqual(a[1, 1]/expected, 1., delta=1e-12)

    def test_smooth_clm_at_known_tail_counterexamples(self):
        for l, g, d in ((1.8, 3., 2.1), (2.8, 3.25, 3.3)):
            m = MOS(length=l*1e-6)
            y, a = evaluate(m, [g, d, 0., 0.])
            self.assertGreater(a[1, 1], 0.)
            self.assertGreater(y[1], 0.)
            check_derivatives(m, [g, d, 0., 0.])

    def test_current_and_charge_moments_independent_quadrature(self):
        # Integrate the continuous transport coordinate directly with SciPy.
        # Check both temperature scaling and remapping of the shortened channel.
        from scipy.integrate import quad
        m = MOS(length=.55e-6, temperature=365.)
        v = (3., 2.1, -.4, 0.)
        r = m.evaluate(*v)
        ratio = m.temperature/300.15
        ut = separated.UT*ratio
        speed = m.speed/np.sqrt(ratio)
        hs, hd, dh, k, nu, uc = separated._inputs(
            *v, m.length, speed, ut=ut, mobility=m.mu0*ratio**-1.5,
            reference=m.reference-.0015*(m.temperature-300.15))
        j = r.currents[1]/(m.width*separated.COX*speed)
        gamma = separated.GAMMA

        def y(h):
            return (np.sqrt(gamma*gamma+4*(k-h))-gamma)/2

        def dx(h):
            n = 1+gamma/(2*y(h))
            return separated._p(h, n*ut, j)[0]/(n*uc*j)

        def integral(f, lo=hd):
            return quad(f, lo, hs, epsabs=1e-12)[0]

        u = r.shortening
        d = .5*u*(1+v[1]/np.hypot(v[1], ut))
        s = u-d
        self.assertAlmostEqual(integral(dx), 1-u, delta=1e-11)
        area = m.length*m.width*separated.COX
        mobile = s*hs+d*hd+integral(lambda h: h*dx(h))
        drain = .5*s*s*hs+d*(1-.5*d)*hd+integral(lambda h: (s+integral(dx, h))*h*dx(h))
        body = gamma*(s*y(hs)+d*y(hd)+integral(lambda h: y(h)*dx(h)))
        expected = area*np.array([mobile+body, -drain, -body, drain-mobile])
        np.testing.assert_allclose(r.charges, expected, rtol=1e-9, atol=0.)

class ExtrinsicTests(unittest.TestCase):
    def test_extrinsic_conservation_and_derivatives(self):
        from examples.bsim3_compare.compact import Extrinsic
        for sign, kind in ((1, "n"), (-1, "p")):
            m = MOS(kind, extrinsic=Extrinsic())
            for v in ((2., 1.4, -.5, 0.), (1., -.4, 0., 0.), (2., .2, 0., .2)):
                check_derivatives(m, np.array(v)*sign)

    def test_zero_and_reversed_junction(self):
        from examples.bsim3_compare.compact import Extrinsic
        m = MOS(extrinsic=Extrinsic())
        y, jac = evaluate(m, [0., 0., 0., 0.])
        np.testing.assert_array_equal(y[:4], 0.)
        _, base = evaluate(replace(m, extrinsic=None), [0.]*4)
        self.assertGreater(jac[4, 0], base[4, 0])
        self.assertGreater(jac[6, 2], base[6, 2])
        self.assertLess(m.evaluate(0., 1., 0., 0.).currents[2], 0.)
        self.assertGreater(m.evaluate(0., 0., .4, 0.).currents[2], 0.)
        self.assertGreater(m.evaluate(3., 0., 0., 0.).currents[0], 0.)
        hot = replace(m, temperature=370.)
        self.assertGreater(hot.evaluate(0., 0., .2, 0.).currents[2],
                           m.evaluate(0., 0., .2, 0.).currents[2])

    def test_leakage_paths_reversal_and_switches(self):
        from examples.bsim3_compare.compact import Extrinsic
        v = np.array([2., 3., -.2, 0.])
        ext = Extrinsic()
        m = MOS(extrinsic=ext)
        y, a = evaluate(m, v)
        rev, ar = evaluate(m, v[[0, 3, 2, 1]])
        np.testing.assert_allclose(y, rev[[0, 3, 2, 1, 4, 7, 6, 5]], rtol=1e-10, atol=1e-27)
        quiet = replace(ext, isat=0., gate_a=0., impact=0., overlap=0., junction=0.)
        off = replace(m, extrinsic=quiet)
        np.testing.assert_allclose(evaluate(off, v)[0], evaluate(replace(m, extrinsic=None), v)[0])
        self.assertLess(y[2], replace(m, extrinsic=replace(ext, impact=0.)).evaluate(*v).currents[2])
        with self.assertRaises(ValueError):
            replace(ext, resistance=-1.)

class ComparisonTests(unittest.TestCase):
    def test_pmos_deck_inverts_all_drives(self):
        from examples.bsim3_compare import reference
        from examples.bsim3_compare.compact_report import _deck
        n = reference.Sweep("n0", 1e-6, "vd", 3.)
        self.assertEqual(_deck(n), reference.deck(n))
        lines = _deck(replace(n, name="p0"))
        self.assertIn("study pmos", "\n".join(lines))
        self.assertIn("vth0=-0.7", "\n".join(lines))
        for k in "gdb":
            self.assertIn(f"e{k} p{k} 0 {k} 0 -1", lines)

    def test_gate_shift_separates_length_and_barrier(self):
        from examples.bsim3_compare.compact_report import shift_mv
        m = MOS(length=.55e-6)
        shift = np.array([[shift_mv(replace(m, clm=c, dibl=d)) for c in (0., m.clm)]
                          for d in (0., 1.)])
        self.assertLess(abs(np.diff(shift, axis=1)[1, 0]), 1.)
        self.assertGreater(shift[1, 0]-shift[0, 0], 5.)
        self.assertLess(abs(shift[1, 1]-shift[1, 0]-shift[0, 1]+shift[0, 0]), 1e-5)
