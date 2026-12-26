"""Checks against bulk neutrality, the first integral and Gauss's law."""

import unittest

import numpy as np
from scipy.sparse.linalg import cg

from device.mos import COX, EPS_OX, MOSCapacitor, NA, TOX, reference
from device.pn import EPS, NI, Q
from device.pn_solver import ConvergenceError


class ReferenceTests(unittest.TestCase):
    def test_flatband_and_tiny_gate(self):
        flat = reference(0.)
        self.assertEqual((flat.surface, flat.charge), (0., 0.))
        self.assertAlmostEqual(flat.capacitance, .0018537146, places=10)
        for gate in (-1e-10, 1e-10, -1e-35, 1e-35):
            point = reference(gate)
            self.assertGreater(point.charge*gate, 0.)
            self.assertAlmostEqual(point.charge/gate, flat.capacitance, delta=1e-11)
            self.assertAlmostEqual(point.capacitance, flat.capacitance, delta=1e-11)

    def test_accumulation_depletion_and_inversion(self):
        acc, dep, inv = map(reference, (-.5, .5, 1.2))
        self.assertLess(acc.charge, 0.)
        self.assertLess(-.5, acc.surface)
        self.assertLess(acc.surface, 0.)
        self.assertLess(dep.capacitance, reference(0.).capacitance)
        self.assertGreater(acc.capacitance, dep.capacitance)
        self.assertGreater(inv.capacitance, dep.capacitance)
        # At twice the Fermi potential the mobile populations swap.
        threshold = reference(.7848253632)
        self.assertAlmostEqual(threshold.surface, .714317152, places=8)
        self.assertAlmostEqual(threshold.charge, .0004869484972, places=12)

    def test_invalid_gate(self):
        for gate in (True, "0", float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                reference(gate)


class MOSSolveTests(unittest.TestCase):
    def test_flat_and_microscopic_bias(self):
        device = MOSCapacitor()
        flat = device.solve(0.)
        np.testing.assert_array_equal(flat.psi, 0.)
        np.testing.assert_array_equal(flat.field, 0.)
        np.testing.assert_allclose(flat.p-flat.n, NA, rtol=1e-15)
        self.assertAlmostEqual(flat.capacitance, reference(0.).capacitance, delta=1e-7)
        for gate in (-1e-14, 1e-14):
            point = device.solve(gate, flat)
            self.assertAlmostEqual(point.charge/gate, flat.capacitance, delta=1e-12)

    def test_return_to_flatband_from_biased_point(self):
        for cells in (0, 5):
            device = MOSCapacitor(oxide_cells=cells)
            for bias in (-.025, .025):
                previous = device.solve(bias)
                flat = device.solve(0., previous)
                with self.subTest(cells=cells, bias=bias, gate=0.):
                    self.assertEqual((flat.charge, flat.surface), (0., 0.))
                for gate in (-1e-19, -1e-14, 1e-14, 1e-19):
                    with self.subTest(cells=cells, bias=bias, gate=gate):
                        point = device.solve(gate, previous)
                        self.assertAlmostEqual(point.charge/gate, flat.capacitance, delta=1e-12)

    def test_small_gate_with_absolute_linear_tolerance(self):
        def iterative(matrix, rhs):
            step, info = cg(matrix, rhs, rtol=1e-13, atol=1e-10)
            self.assertEqual(info, 0)
            return step

        for cells in (0, 5):
            with self.subTest(cells=cells):
                device = MOSCapacitor(oxide_cells=cells)
                point = device.solve(-1e-14, linear_solver=iterative)
                self.assertAlmostEqual(point.charge/point.gate, point.capacitance, delta=1e-11)

    def test_interface_half_cell_and_fields(self):
        device = MOSCapacitor(256, oxide_cells=5)
        x = np.array(device.mesh.x)
        self.assertEqual((x[0], x[5], x[-1]), (-TOX, 0., 2e-6))
        self.assertEqual(device.mesh.regions, ("oxide",)*5 + ("silicon",)*256)
        for gate in (-.5, 1.2):
            pt = device.solve(gate)
            self.assertEqual(pt.surface, pt.psi[5])
            self.assertEqual((pt.psi[0], pt.psi[-1]), (gate, 0.))
            np.testing.assert_allclose(pt.field, -np.diff(pt.psi)/np.diff(x))
            np.testing.assert_allclose(EPS_OX*pt.field[:5], pt.charge, atol=1e-13)
            self.assertEqual(len(pt.n), 257)
            np.testing.assert_allclose(pt.n*pt.p, NI**2, rtol=2e-15)
            rho = Q*(pt.p - pt.n - NA)
            jump = EPS*pt.field[5] - EPS_OX*pt.field[4]
            self.assertAlmostEqual(jump, rho[0]*x[6]/2, delta=1e-14)
            self.assertLess(pt.silicon_charge*gate, 0.)
            self.assertAlmostEqual(pt.silicon_charge,
                                   np.diff(x[5:]) @ (rho[1:]+rho[:-1])/2, delta=1e-14)

    def test_back_electrode_is_part_of_the_balance(self):
        point = MOSCapacitor(128, depth=100e-9).solve(.55)
        self.assertLess(point.back_charge, -1e-5)
        self.assertAlmostEqual(point.back_charge, -EPS*point.field[-1], delta=1e-14)
        self.assertLess(abs(point.charge + point.silicon_charge + point.back_charge), 1e-11)

    def test_three_models_and_refinement(self):
        for gate in (-.5, .3, .785, 1.2):
            ref = reference(gate)
            full = MOSCapacitor().solve(gate)
            coarse = MOSCapacitor(128).solve(gate)
            for cells in (0, 1, 11):
                device = MOSCapacitor(oxide_cells=cells)
                reduced = device.solve(gate)
                self.assertEqual(reduced.psi.size, device.mesh.n_vertices)
                np.testing.assert_allclose(full.psi[5:], reduced.psi[cells:], atol=1e-9)
                self.assertAlmostEqual(full.surface, reduced.surface, delta=1e-9)
                self.assertAlmostEqual(full.charge, reduced.charge, delta=1e-12)
                self.assertAlmostEqual(full.capacitance, reduced.capacitance, delta=1e-11)
            self.assertLess(abs(full.charge + full.silicon_charge + full.back_charge), 1e-11)
            self.assertLess(abs(full.surface-ref.surface), 5e-5)
            self.assertLess(abs(full.capacitance-ref.capacitance), 5e-4*COX)
            for key in ("surface", "charge", "capacitance"):
                target = getattr(ref, key)
                self.assertLess(abs(getattr(full, key)-target),
                                abs(getattr(coarse, key)-target)/8)

    def test_sensitivity_vs_resolved_charge(self):
        for cells in (0, 5):
            device = MOSCapacitor(256, oxide_cells=cells)
            for gate in (-.5, 0., .5, .85, 1.2):
                full = device.solve(gate)
                self.assertTrue(0 < full.capacitance < COX)
                minus = device.solve(gate-1e-5, full)
                plus = device.solve(gate+1e-5, full)
                self.assertAlmostEqual(full.capacitance, (plus.charge-minus.charge)/2e-5,
                                       delta=1e-8)

    def test_failed_trials(self):
        device = MOSCapacitor(64)
        flat = device.solve(0.)
        with self.assertRaises(ConvergenceError):
            device.solve(1., flat, max_iterations=0)
        with self.assertRaisesRegex(ConvergenceError, "sensitivity"):
            device.solve(0., flat, linear_solver=lambda a, b: np.zeros_like(b))
        np.testing.assert_array_equal(flat.psi, 0.)
        self.assertGreater(device.solve(.1, flat).charge, 0.)
        with self.assertRaises(ValueError):
            MOSCapacitor(64).solve(.2, flat)

    def test_invalid_parameters(self):
        for kw in (dict(segments=True), dict(segments=1), dict(depth=-1.),
                   dict(depth=np.inf), dict(oxide_cells=-1), dict(oxide_cells=2.5)):
            with self.assertRaises(ValueError):
                MOSCapacitor(**kw)
        for limit in (-1, True, 1.2):
            with self.assertRaises(ValueError):
                MOSCapacitor().solve(.4, max_iterations=limit)
        with self.assertRaises(ValueError):
            MOSCapacitor().solve(np.nan)
