"""Vertical reduction, interface control volumes and finite-gate reactions."""

import unittest

import numpy as np

from device.mos import MOSCapacitor, NA
from device.mos2d import MOS2D
from device.plane import Mesh2D
from device.pn import EPS, NI, Q
from device.pn_solver import ConvergenceError


def stack(partial=False, triangles=False, depth=2e-6):
    line = MOSCapacitor(64, oxide_cells=3, depth=depth)
    x = np.array([-500, -300, -250, -220, -100, 0, 100, 220, 250, 300, 500])*1e-9
    mesh = Mesh2D.rectangles(x, line.mesh.x, [[r]*(len(x)-1) for r in line.mesh.regions])
    if triangles:
        cells = [t for a, b, c, d in mesh.cells for t in ((a, b, c), (a, c, d))]
        mesh = Mesh2D(mesh.points, cells, np.repeat(mesh.regions, 2))
    gate = list(range(len(x)))
    back = list(range(len(mesh.points)-len(x), len(mesh.points)))
    return line, MOS2D(mesh, gate[2:-2] if partial else gate, back), x


class MOS2DTests(unittest.TestCase):
    def test_whole_gate_matches_each_vertical_line(self):
        for triangles in (False, True):
            line, slab, x = stack(triangles=triangles)
            width = x[-1]-x[0]
            self.assertEqual(slab.gate_length, width)
            for bias in (0., -.5, .4, .8, 1.2):
                p = slab.solve(bias)
                ref = line.solve(bias)
                for name in ("psi", "n", "p"):
                    target = getattr(ref, name)
                    got = getattr(p, name).reshape(-1, len(x))
                    np.testing.assert_allclose(got, np.tile(target[:, None], (1, len(x))),
                                               rtol=1e-9, atol=1e-12)
                for name in ("charge", "silicon_charge", "back_charge", "capacitance"):
                    self.assertAlmostEqual(getattr(p, name)/width, getattr(ref, name), delta=1e-11)

    def test_interface_excludes_oxide_and_back_closes_balance(self):
        line, slab, x = stack(depth=1e-7)
        dx = np.diff(x)
        widths = np.r_[dx, 0.]/2 + np.r_[0., dx]/2
        areas = slab.silicon_area.reshape(-1, len(x))
        np.testing.assert_array_equal(areas[:3], 0.)
        np.testing.assert_allclose(areas[3], widths*line.mesh.x[4]/2, rtol=1e-14)
        self.assertAlmostEqual(areas.sum()/slab.gate_length, 1e-7, delta=1e-20)
        pt = slab.solve(.55)
        self.assertLess(pt.back_charge/slab.gate_length, -1e-5)
        self.assertAlmostEqual(pt.charge+pt.back_charge+pt.silicon_charge, 0., delta=1e-19)
        np.testing.assert_allclose(pt.n*pt.p, NI**2, rtol=2e-15)
        rho = Q*(pt.p-pt.n-NA)
        self.assertAlmostEqual(pt.silicon_charge, rho @ areas[3:].ravel(), delta=1e-20)
        # Gate and back are normal-flux reactions when both sides are fully covered.
        grad = np.diff(pt.psi.reshape(-1, len(x)), axis=0)/np.diff(line.mesh.x)[:, None]
        self.assertAlmostEqual(pt.back_charge, EPS*(grad[-1] @ widths), delta=1e-20)

    def test_partial_gate_has_lateral_fields_and_fringe_capacitance(self):
        line, slab, x = stack(partial=True)
        self.assertEqual(slab.gate_length, x[-3]-x[2])
        prev = None
        for bias in (-.4, 0., .4, .9):
            point = slab.solve(bias, prev)
            psi = point.psi.reshape(-1, len(x))
            np.testing.assert_allclose(psi, psi[:, ::-1], atol=1e-10)
            np.testing.assert_array_equal(psi[0, 2:-2], bias)
            np.testing.assert_array_equal(psi[-1], 0.)
            if bias:
                self.assertGreater(point.charge*bias, 0.)
                self.assertLess(abs(psi[3, 0]), abs(psi[3, 5]))
                self.assertGreater(np.max(abs(np.diff(psi[3]))), 1e-3)
            self.assertLess(abs(point.charge+point.silicon_charge+point.back_charge), 1e-19)
            delta = 1e-5
            plus, minus = (slab.solve(v, point) for v in (bias+delta, bias-delta))
            slope = (plus.charge-minus.charge)/(2*delta)
            self.assertAlmostEqual(slope/point.capacitance, 1., delta=1e-6)
            if not bias:
                self.assertGreater(point.capacitance/slab.gate_length, line.solve(0.).capacitance)
            prev = point

    def test_validation_and_trial_isolation(self):
        _, slab, _ = stack()
        for gate, back in (([0], slab.back), ([0, 2], slab.back), (slab.back, slab.gate),
                           ([0, 1, 0], slab.back), (slab.gate, slab.gate)):
            with self.assertRaises(ValueError):
                MOS2D(slab.mesh, gate, back)
        with self.assertRaises(ValueError):
            slab.solve(np.nan)
        with self.assertRaises(ValueError):
            slab.solve(0., stack()[1].solve(0.))
        flat = slab.solve(0.)
        with self.assertRaises(ConvergenceError):
            slab.solve(.2, flat, max_iterations=0)
        with self.assertRaisesRegex(ConvergenceError, "sensitivity"):
            slab.solve(0., flat, linear_solver=lambda a, b: np.zeros_like(b))
        np.testing.assert_array_equal(flat.psi, 0.)
        tiny = slab.solve(-1e-19, slab.solve(.025))
        self.assertAlmostEqual(tiny.charge/tiny.gate/flat.capacitance, 1., delta=1e-8)
