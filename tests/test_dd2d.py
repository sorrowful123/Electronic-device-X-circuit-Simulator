"""Independent checks of the steady silicon Box equations."""

import unittest

import numpy as np

from assembly import solve_linear
from device.dd2d import Silicon2D
from device.plane import Mesh2D
from device.pn import Junction, LENGTH, MU_N, MU_P, NI, Q, VT
from device.pn_solver import ConvergenceError, equilibrium, solve_bias


def slab(nx=20, ny=4, *, half=False, triangles=False, srh=True):
    x = np.linspace(0, LENGTH, nx+1)
    y = np.linspace(0, 1e-6, ny+1)
    m = Mesh2D.rectangles(x, y, [["P"]*(nx//2)+["N"]*(nx//2)]*ny)
    if triangles:
        cells = [t for a, b, c, d in m.cells for t in [(a, b, c), (a, c, d)]]
        m = Mesh2D(m.points, cells, np.repeat(m.regions, 2))
    left = m.edge_chain((0., 0.), (0., y[ny//2] if half else y[-1]))
    right = m.edge_chain((x[-1], 0.), (x[-1], y[-1]))
    return Silicon2D(m, {"P": -1e21, "N": 1e21}, left, right, srh=srh)


class DriftDiffusionTests(unittest.TestCase):
    def test_zero_bias_and_control_area(self):
        d = slab(half=True, triangles=True)
        eq = d.equilibrium()
        self.assertAlmostEqual(np.ptp(eq.psi), 2*VT*np.arcsinh(1e21/(2*NI)), places=10)
        np.testing.assert_allclose(eq.n*eq.p, NI**2, rtol=1e-13)
        for x in (eq.jn, eq.jp, eq.recombination, eq.currents):
            np.testing.assert_array_equal(x, 0.)
        np.testing.assert_allclose(d.doping.reshape(5, 21)[:, 10]/1e21, 0., atol=1e-14)
        self.assertLess(eq.residual, 1e-10)

    def test_full_contacts_reproduce_one_dimensional_solution(self):
        for srh, tri in [(False, False), (True, True)]:
            j = Junction(20, srh=srh)
            d = slab(triangles=tri, srh=srh)
            ref, result = equilibrium(j), d.equilibrium()
            for bias in (-.05, 0., .05, .1, .15, .2):
                with self.subTest(bias=bias, srh=srh):
                    ref = solve_bias(j, ref, bias)
                    result = d.solve_bias(result, bias)
                    for key in ("psi", "n", "p"):
                        np.testing.assert_allclose(getattr(result, key),
                                                   np.tile(getattr(ref, key), 5),
                                                   rtol=1e-7, atol=1e-10)
                    np.testing.assert_allclose(np.array(result.currents)/1e-6,
                                               [ref.density, -ref.density],
                                               atol=1e-8, rtol=1e-6)

    def test_partial_contact_has_transverse_flow_and_conserved_cuts(self):
        d = slab(half=True)
        p = d.equilibrium()
        for v in (.05, .1, .15, .2):
            p = d.solve_bias(p, v)
        i, j = d.edges.T
        x, y = np.asarray(d.mesh.points).T
        total = p.jn+p.jp
        self.assertGreater(np.max(abs(total[y[i] != y[j]])), .01)
        self.assertGreater(p.currents[0], 0)
        self.assertAlmostEqual(sum(p.currents), 0., delta=1e-14)
        for cut in (np.arange(20)+.5)*LENGTH/20:
            sign = (x[i]<cut).astype(int) - (x[j]<cut).astype(int)
            self.assertAlmostEqual(sign @ (total*d.faces), p.currents[0], delta=1e-14)

    def test_oblique_edges_on_uniform_resistor(self):
        # A square with a centre vertex. All four nonzero fluxes are diagonal.
        xy = 1e-6*np.array([(0, 0), (1, 0), (1, 1), (0, 1), (.5, .5)])
        m = Mesh2D(xy, [(i, (i+1) % 4, 4) for i in range(4)], ["Si"]*4)
        d = Silicon2D(m, {"Si": 1e21}, [0, 3], [1, 2], srh=True)
        p = d.solve_bias(d.equilibrium(), .02)
        self.assertEqual(len(d.edges), 4)
        self.assertTrue(np.all(np.abs(p.jn) > 0))
        np.testing.assert_allclose(p.psi-p.psi[1], .02*(1-xy[:, 0]/1e-6), atol=1e-12)
        n = .5e21 + np.hypot(.5e21, NI)
        expected = .02*Q*(MU_N*n+MU_P*NI**2/n)
        np.testing.assert_allclose(p.currents, [expected, -expected], rtol=1e-10)

    def test_nonuniform_grid_integrates_the_two_sides_of_the_junction(self):
        m = Mesh2D.rectangles([0, 1e-6, 4e-6], [0, 1e-6], [["P", "N"]])
        d = Silicon2D(m, {"P": -2e21, "N": 1e21}, [0, 3], [2, 5])
        np.testing.assert_allclose(d.doping[[1, 4]], .25e21, rtol=1e-14)
        self.assertAlmostEqual(d.doping @ m.areas / 1e9, 1., places=12)

    def test_directional_jacobian_with_srh(self):
        dev = slab(8, 2, half=True)
        rng = np.random.default_rng(42)
        z = dev.equilibrium().state + rng.normal(0., .4, 3*len(dev.free))
        direction = rng.normal(size=z.size)
        r, jac = dev.assemble(z, .01)
        np.testing.assert_allclose(r, dev.residual(z, .01), rtol=1e-12)
        h = 1e-6
        fd = (dev.residual(z+h*direction, .01)-dev.residual(z-h*direction, .01))/(2*h)
        np.testing.assert_allclose(jac@direction, fd, atol=1e-9, rtol=2e-6)

    def test_sparse_ad_cross_checks_analytic_blocks_and_biased_solve(self):
        d = slab(8, 2, half=True)
        p = d.equilibrium()
        z = p.state + np.random.default_rng(44).normal(0., .17, p.state.size)
        r, jac = d.assemble(z, .04)
        ref, derivative = d.assemble(z, .04, mode="sparse")
        np.testing.assert_allclose(r, ref, atol=1e-14, rtol=1e-11)
        np.testing.assert_allclose(jac.toarray(), derivative.toarray(), atol=1e-14, rtol=1e-11)
        check = d.solve_bias(p, .05, mode="sparse")
        np.testing.assert_allclose(check.currents, d.solve_bias(p, .05).currents, rtol=1e-9)
        with self.assertRaises(ValueError):
            d.solve_bias(p, 0., mode="unknown")

    def test_bad_contacts_and_doping(self):
        d = slab(8, 2)
        for left, right in [([0], [8, 17]), ([0, 10], [8, 17]),
                            ([0, 9], [9, 18]), ([1, 10], [8, 17])]:
            with self.assertRaises(ValueError):
                Silicon2D(d.mesh, {"P": -1e21, "N": 1e21}, left, right)
        for doping in ({"P": -1e21}, {"P": np.nan, "N": 1e21}):
            with self.assertRaises(ValueError):
                Silicon2D(d.mesh, doping, [0, 9], [8, 17])

    def test_failed_step_and_solver_choice(self):
        d = slab(8, 2)
        p = d.equilibrium()
        old = p.state.copy()
        with self.assertRaises(ConvergenceError):
            d.solve_bias(p, .05, max_iterations=0)
        np.testing.assert_array_equal(old, p.state)
        calls = []
        def custom(a, b):
            calls.append(a.shape)
            return solve_linear(a, b)
        self.assertGreater(d.solve_bias(p, .05, linear_solver=custom).currents[0], 0.)
        self.assertIn((len(old), len(old)), calls)

    def test_reject_invalid_iterations_and_foreign_state(self):
        d = slab(8, 2)
        p = d.equilibrium()
        with self.assertRaises(ValueError):
            slab(8, 2, half=True).solve_bias(p, .05)
        for count in (True, -1, 2.5):
            with self.assertRaises(ValueError):
                d.equilibrium(max_iterations=count)
            with self.assertRaises(ValueError):
                d.solve_bias(p, .05, max_iterations=count)
