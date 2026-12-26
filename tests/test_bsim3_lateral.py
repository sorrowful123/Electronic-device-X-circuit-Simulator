"""Checks of the isolated lateral-flux reference, SI units, order G,D,B,S."""
import unittest

import numpy as np
from scipy.integrate import simpson

from examples.bsim3_compare import access, lateral, local_slope as local, separated as sep
from tests.test_bsim3_separated import variables, gradient

CASES = [(4.7e-6, (3.25, 1.81, 0., 0.)), (4.7e-6, (3.25, 2.1, 0., 0.)),
         (.55e-6, (3., 1.81, -2., 0.)), (.55e-6, (3., .412, -2., 0.))]


class LateralTests(unittest.TestCase):
    def test_samples_retain_tiny_boundary_charge(self):
        v = (.47095610266551374, 1.807772955112159, -.3240005576983094, 0.)
        length = .6658019783874959e-6
        r = lateral.solve(*v, length=length)
        hs, hd, *_ = sep._inputs(*v, length, sep.VSAT)
        np.testing.assert_allclose(r.sample([0.,1.])[1], [hs,hd], rtol=1e-12, atol=0.)
        for x in (-.01, 1.01, np.nan):
            with self.assertRaises(ValueError):
                r.sample(x)

    def test_zero_field_linear_response(self):
        for length, (g, _, b, s) in CASES:
            ref = local.dc(*variables([g, 0., b, s]), length=length).getDeriv(1)
            for d in (0., -1e-14, 1e-14):
                run = lateral.solve(g, d, b, s, length=length)
                if d:
                    self.assertAlmostEqual(run.current/d, ref, delta=1e-14)
                else:
                    self.assertEqual(run.current, 0.)
                    np.testing.assert_array_equal(run.sample(np.linspace(0., 1., 7))[2], 0.)

    def test_physical_equations_and_fixed_contacts(self):
        # Recover the DC current and electric flux balance from physical samples.
        for length, v in CASES:
            hs, hd, _, k, _, uc = sep._inputs(*v, length, sep.VSAT)
            run = lateral.solve(*v, length=length)
            x = np.linspace(0., length, 16001)
            psi, h, field = run.sample(x/length)
            np.testing.assert_allclose(h[[0, -1]], [hs, hd], atol=1e-13)
            np.testing.assert_allclose((psi+sep.GAMMA*np.sqrt(psi)+h)[[0,-1]], k, atol=1e-12, rtol=0.)
            e = length*field/uc
            j = run.current/(sep.WIDTH*sep.COX*sep.VSAT)
            drift = simpson(h*e/np.hypot(1., e), x=x)/length
            self.assertAlmostEqual(drift+sep.UT*(hs-hd)/uc, j, delta=1e-8)
            flux = (1.03594e-10/sep.COX)**2*np.sqrt(psi)*field/sep.GAMMA
            area = simpson(psi+sep.GAMMA*np.sqrt(psi)+h-k, x=x)
            self.assertAlmostEqual((flux[-1]-flux[0]-area)/length, 0., delta=1e-8)
            self.assertGreaterEqual(h.min(), -1e-10)
            self.assertGreater(field.min(), 0.)

    def test_gate_and_end_flux_charges(self):
        for length, v in CASES:
            run = lateral.solve(*v, length=length)
            t = np.linspace(0., 1., 8001)
            psi, h, field = run.sample(t)
            k = sep._inputs(*v, length, sep.VSAT)[3]
            area = sep.WIDTH*sep.COX*length
            qg, qd, qb, qs = run.charges
            flux = (1.03594e-10/sep.COX)**2*np.sqrt(psi)*field/(length*sep.GAMMA)
            self.assertAlmostEqual(qg/area, simpson(k-psi, x=t), delta=2e-8)
            self.assertAlmostEqual(qd/area, flux[-1]-simpson(t*h, x=t), delta=2e-8)
            self.assertAlmostEqual(qs/area, -flux[0]-simpson((1-t)*h, x=t), delta=2e-8)
            self.assertAlmostEqual(run.mobile/area, simpson(h, x=t), delta=2e-8)
            self.assertLess(abs(sum(run.charges)), 1e-26)

    def test_implicit_terminal_derivatives(self):
        def values(v):
            r = lateral.solve(*v, length=length, tol=1e-7)
            return r.current, *r.charges, r.mobile

        for length, v in CASES + [(.55e-6, (3., 0., -2., 0.))]:
            def fd(d):
                def f(factor):
                    return np.array(values(v+factor*d))
                return (f(-2)-8*f(-1)+8*f(1)-f(2))/(12*step)

            step = 1e-4
            ref = np.array([fd(d) for d in np.eye(4)*step]).T
            for mode in ("dense", "sparse"):
                a = np.array([gradient(x) for x in values(variables(v, mode))])
                np.testing.assert_allclose(a[0], ref[0], rtol=2e-5, atol=3e-10)
                np.testing.assert_allclose(a[1:], ref[1:], rtol=2e-5, atol=3e-20)
                np.testing.assert_allclose(a[1:5].sum(0), 0., atol=1e-26)
                np.testing.assert_allclose(a[1:].sum(1), 0., atol=1e-26)
                self.assertLess(abs(a[0].sum()), 1e-15)

    def test_reversal_and_tolerance(self):
        for length, (g,d,b,s) in CASES:
            f = lateral.solve(g,d,b,s,length=length)
            r = lateral.solve(g,s,b,d,length=length,tol=1e-8)
            self.assertAlmostEqual(f.current, -r.current, delta=3e-11)
            qg, qd, qb, qs = r.charges
            np.testing.assert_allclose(f.charges, (qg,qs,qb,qd), rtol=0., atol=3e-21)

    def test_extra_drain_potential_at_fixed_quasi_fermi_level(self):
        for length, v in CASES[:3]:
            def probe(delta):
                return lateral.solve(*v, length=length, tol=1e-7, drain_shift=delta)

            step = 1e-5
            p, m = probe(step), probe(-step)
            self.assertAlmostEqual(p.sample(1.)[0]-m.sample(1.)[0], 2*step, delta=1e-13)
            hd = sep._inputs(*v, length, sep.VSAT)[1]
            self.assertAlmostEqual(p.sample(1.)[1]/hd, np.exp(step/sep.UT), delta=1e-7)
            a = probe(variables((0., 0., 0., 0.))[0])
            for key in ("current", "mobile"):
                fd = (getattr(p,key)-getattr(m,key))/(2*step)
                np.testing.assert_allclose(getattr(a,key).getDeriv(0), fd, rtol=2e-6)
        with self.assertRaises(ValueError):
            lateral.solve(3.,0.,0.,0.,length=1e-6,drain_shift=.001)

    def test_saturation_with_gate_shift_removed(self):
        length, v = CASES[2]
        slope = sep._inputs(*variables(v),length,sep.VSAT)[3].getDeriv(1)
        g,d,b,s = variables(v)
        r = lateral.solve(g-slope*sep._d(d),d,b,s,length=length)
        self.assertLess(abs(r.current.getDeriv(1)), 3e-10)  # S at case C
        self.assertGreater(r.current.getDeriv(0), 3e-3)


class AccessTests(unittest.TestCase):
    def test_zero_resistance_and_mobility_input(self):
        for length, v in CASES:
            z = variables(v)
            i = local.dc(*z, length=length)
            a = access.dc(*z, length=length)
            frozen = access.dc(*z, length=length, mobility_body=v[2])
            self.assertEqual(float(i), float(a))
            self.assertEqual(float(i), float(frozen))
            np.testing.assert_allclose(gradient(i), gradient(a), rtol=1e-12)
            np.testing.assert_allclose(gradient(i)[[0,1,3]], gradient(frozen)[[0,1,3]], rtol=1e-12)
            self.assertNotEqual(i.getDeriv(2), frozen.getDeriv(2))

    def test_contact_drop_and_implicit_jacobian(self):
        for length, v in CASES:
            for mode in ("dense", "sparse"):
                r = 5.
                z = variables(v, mode)
                i = access.dc(*z, length=length, resistance=r)
                g,d,b,s = v
                core = local.dc(*variables((g,d-r*float(i),b,s+r*float(i)),mode),length=length)
                self.assertAlmostEqual(float(i), float(core), delta=1e-15)
                fac = 1+r*(core.getDeriv(1)-core.getDeriv(3))
                np.testing.assert_allclose(gradient(i), gradient(core)/fac, atol=1e-16)
                rev = access.dc(z[0], z[3], z[2], z[1], length=length, resistance=r)
                np.testing.assert_allclose(gradient(i), -gradient(rev), atol=1e-15)
                self.assertAlmostEqual(float(rev), -float(i), delta=1e-15)

    def test_series_resistance_at_zero_bias(self):
        v = variables((3.,0.,-2.,0.))
        for length in (.55e-6,4.7e-6):
            ref = local.dc(*v,length=length).getDeriv(1)
            for r in (1.,5.,100.):
                a = access.dc(*v,length=length,resistance=r)
                self.assertEqual(float(a), 0.)
                self.assertAlmostEqual(1/a.getDeriv(1)-1/ref, 2*r, delta=1e-10)
                for d in (-1e-14,1e-14):
                    i = access.dc(3.,d,-2.,0.,length=length,resistance=r)
                    self.assertAlmostEqual(i/d, a.getDeriv(1), delta=1e-15)

    def test_invalid_resistance(self):
        for r in (-1., np.nan, np.inf):
            with self.assertRaises(ValueError):
                access.dc(3.,1.,0.,0., length=1e-6, resistance=r)
