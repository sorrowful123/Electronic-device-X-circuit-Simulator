"""Solver selection must leave boundary conditions and time histories intact."""

import math
import unittest

import numpy as np
from scipy.sparse import coo_matrix, csc_matrix, csr_matrix
from scipy.sparse.linalg import LinearOperator, spilu

import assembly
from circuit import Capacitor, Circuit, CircuitError, Resistor, VoltageSource
from device import solve_poisson
from device.plane import solve
from device.pn import Junction
from device.pn_solver import sweep
from device.poisson_krylov import BlockJacobi, fgmres, product
from tests.poisson_cases import fields
from tests.test_plane import EPS, plates, triangulate


class LinearTests(unittest.TestCase):
    def test_direct_solve_preserves_sparse_storage(self):
        # The first row (column in CSC) has duplicate, unsorted entries.
        for fmt in (csr_matrix, csc_matrix):
            a = fmt(([1., 1., 3., 2.], [1, 0, 0, 1], [0, 3, 4]), shape=(2, 2))
            before = a.copy()
            x = assembly.solve_linear(a, np.ones(2))
            np.testing.assert_allclose(before @ x, np.ones(2))
            for key in ("indptr", "indices", "data"):
                np.testing.assert_array_equal(getattr(a, key), getattr(before, key))

    def test_direct_coordinate_matrix(self):
        a = coo_matrix([[2.]])
        np.testing.assert_array_equal(assembly.solve_linear(a, np.ones(1)), [.5])

    def test_unknown_operator_dtype(self):
        class Identity(LinearOperator):
            def _matvec(self, x):
                return x

        op = Identity(None, (2, 2))
        b = np.array([2., -3.])
        np.testing.assert_array_equal(assembly.solve_linear(op, b, solver=lambda a, b: a @ b), b)

    def test_nonfinite_matrix_cannot_return_a_finite_solution(self):
        with self.assertRaises(assembly.LinearSolveError):
            assembly.solve_linear(csr_matrix([[np.inf]]), np.ones(1))

    def test_matrix_free_poisson_requires_a_compatible_solver(self):
        g = np.ones(5)
        operator = LinearOperator((4, 4), matvec=lambda x: product(g, x), dtype=float)
        b = np.array([0., 1., 0., 0.])

        def krylov(a, rhs):
            return fgmres(a.matvec, rhs, BlockJacobi(g, 2))[0]

        with self.assertRaisesRegex(ValueError, "sparse"):
            assembly.solve_linear(operator, b)
        x = assembly.solve_linear(operator, b, solver=krylov)
        np.testing.assert_allclose(x, [.6, 1.2, .8, .4], rtol=1e-12)

    def test_invalid_system_and_singular_direct_solve(self):
        a = csr_matrix([[1., -1.], [-1., 1.]])
        for b in (np.zeros(1), np.zeros((2, 1)), np.array([0., np.inf])):
            with self.subTest(b=b), self.assertRaises(ValueError):
                assembly.solve_linear(a, b)
        with self.assertRaisesRegex(ValueError, "singular"):
            assembly.solve_linear(a, np.ones(2))

    def test_bad_linear_result_cannot_overwrite_field(self):
        for result in (1., np.zeros((3, 1)), np.zeros(3, complex), np.zeros(3)):
            phi, eps, rho = fields()
            with self.subTest(result=result), self.assertRaises(ValueError):
                solve_poisson(phi, eps, rho, (0, 9), mode="dense",
                              linear_solver=lambda a, b: result)
            np.testing.assert_array_equal(phi.values, [2., 0., 4.])

    def test_circuit_rejects_broadcast_and_failed_iterations(self):
        def failed(a, b):
            raise RuntimeError("iteration limit")

        for solver in (failed, lambda a, b: 0.):
            net = Circuit(VoltageSource("V", "a", "0", 1.), linear_solver=solver)
            with self.subTest(solver=solver), self.assertRaises(CircuitError):
                net.dc()


class CrossSolverTests(unittest.TestCase):
    def setUp(self):
        self.sizes = []

    def krylov(self, a, b):
        self.sizes.append(len(b))
        pre = spilu(a.tocsc(), drop_tol=1e-4, fill_factor=8)
        return fgmres(a.dot, b, pre.solve, rtol=1e-10, restart=64, maxiter=128)[0]

    def test_poisson_preserves_contact_rows(self):
        phi, eps, rho = fields()
        solve_poisson(phi, eps, rho, (0, 9), mode="analytic", linear_solver=self.krylov)
        self.assertEqual(self.sizes, [3])
        np.testing.assert_allclose(phi.values, [0, 1, 9], atol=1e-12)

    def test_plane_uses_free_rows_and_retains_electrode_charge(self):
        grid, bc = plates(4)
        for mesh in (grid, triangulate(grid)):
            with self.subTest(vertices=len(mesh.points)):
                self.sizes.clear()
                result = solve(mesh, EPS, bc, linear_solver=self.krylov)
                self.assertEqual(self.sizes, [len(mesh.points)-26])
                exact = 3 / (1 / EPS["L"] + 1 / EPS["H"])
                self.assertAlmostEqual(result.capacitance / exact, 1., delta=1e-8)
                self.assertLess(abs(result.balance), 1e-18)

    def test_pn_sweep_uses_solver_for_equilibrium_and_both_arms(self):
        rows = sweep(Junction(20, srh=True), linear_solver=self.krylov)
        self.assertEqual(set(self.sizes), {21, 63})
        targets = {r.bias: r.point for r in rows if not r.auxiliary}
        self.assertEqual(len(targets), 13)
        self.assertLess(targets[-.2].density, 0)
        self.assertGreater(targets[.4].density, 0)
        for p in targets.values():
            self.assertLessEqual(p.residual, 1e-10)
            self.assertLess(p.spread, 1e-7 + 1e-5*abs(p.density))

    def test_vsvo_includes_rejected_trials_and_output_probes(self):
        elements = (VoltageSource("V", "in", "0", lambda t: t),
                    Resistor("R", "in", "out", 1.), Capacitor("C", "out", "0", 1.))
        times = (0., .17, .34, 1.)
        options = dict(first_step=.25, max_step=.25, rtol=1e-4)
        direct = Circuit(*elements).vsvo(times, **options)
        run = Circuit(*elements, linear_solver=self.krylov).vsvo(times, **options)
        self.assertEqual(len(self.sizes), run.linear_solves)
        self.assertGreater(run.rejected, 0)
        self.assertEqual((run.accepted, run.rejected), (direct.accepted, direct.rejected))
        for t, point, reference in zip(times, run.points, direct.points, strict=True):
            self.assertAlmostEqual(point.voltage["out"], reference.voltage["out"], delta=1e-9)
            self.assertAlmostEqual(point.voltage["out"], t-1+math.exp(-t), delta=.002)
