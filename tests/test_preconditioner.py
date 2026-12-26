"""CPU preconditioner reuse, measured against the current full operator."""

from functools import partial
import unittest

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import LinearOperator, spilu

from assembly import LinearSolveError, PreconditionedSolver, solve_linear, solver_trial
from circuit import Capacitor, Circuit, CircuitError, CurrentSource, Diode, Resistor, VoltageSource
from device import solve_poisson
from device.plane import solve
from device.pn import Junction
from device.pn_solver import ConvergenceError, equilibrium, solve_bias
from device.poisson_krylov import BlockJacobi, fgmres, product
from tests.poisson_cases import fields
from tests.test_plane import EPS, plates


def ilu(a):
    return spilu(a.tocsc()).solve


def reasons(solver):
    return [step.reason for step in solver.last_attempts]


class PreconditionerTests(unittest.TestCase):
    def check_solve(self, solver, a):
        b = np.ones(a.shape[0])
        x = solve_linear(a, b, solver=solver)
        np.testing.assert_allclose(a @ x, b, rtol=0, atol=1e-10)
        return reasons(solver)[0]

    def test_structure(self):
        solver = PreconditionedSolver(fgmres, ilu, policy="frozen")
        a = csr_matrix([[3., 1., 0.], [0., 2., 0.], [0., 0., 1.]])
        first = self.check_solve(solver, a)
        a.indices[1] = 2  # Same shape, nnz and row pointers.
        second = self.check_solve(solver, a)
        self.assertEqual([first, second], ["initial", "structure"])
        self.assertEqual(self.check_solve(solver, a.tocsc()), "reuse")
        self.assertEqual(self.check_solve(solver, diags([1., 3.])), "structure")

    def test_drift(self):
        solver = PreconditionedSolver(fgmres, ilu, policy="on_demand", change_tol=.1)
        a = diags([1., 2., 1000.], format="csr")
        steps = []
        for value in (1., 1.06, 1.12):
            a.data[0] = value
            steps.append(self.check_solve(solver, a))
        self.assertEqual(steps, ["initial", "reuse", "change"])
        self.assertEqual((solver.builds, solver.reuses), (2, 1))

    def test_retry(self):
        solver = PreconditionedSolver(partial(fgmres, maxiter=1), ilu, policy="on_demand")
        self.check_solve(solver, diags([1., 1., 1.]))
        self.check_solve(solver, diags([1., 2., 4.]))
        self.assertEqual(reasons(solver), ["reuse", "retry"])
        self.assertTrue(solver.last_attempts[0].failed)
        self.assertFalse(solver.last_attempts[1].failed)
        self.assertEqual((solver.builds, solver.reuses, solver.iterations), (2, 1, 3))
        self.assertEqual(solver.projection_pairs, 6)
        self.assertEqual(solver.matvecs, 6 + 2)  # Includes two independent checks.

    def test_failed_rebuild_keeps_last_success(self):
        a = diags([2., 3., 4.], format="csr")
        singular = a.copy()
        singular.data[1] = 0.
        for policy, expected in (("on_demand", ["reuse", "retry"]), ("frozen", ["reuse"])):
            solver = PreconditionedSolver(partial(fgmres, maxiter=2), ilu,
                                          policy=policy, threshold=2)
            self.check_solve(solver, a)
            with self.assertRaises(LinearSolveError):
                self.check_solve(solver, singular)
            self.assertEqual(reasons(solver), expected)
            self.assertTrue(all(step.failed for step in solver.last_attempts))
            self.assertEqual(solver.iterations, 3)
            self.assertEqual(self.check_solve(solver, a), "reuse")

    def test_matrix_free(self):
        g = np.ones(5)

        def operator():
            return LinearOperator((4, 4), matvec=lambda x: product(g, x), dtype=float)

        solver = PreconditionedSolver(fgmres, lambda a: BlockJacobi(g, 2), policy="frozen")
        a = operator()
        self.assertEqual(self.check_solve(solver, a), "initial")
        g[1] = 2.
        self.assertEqual(self.check_solve(solver, a), "reuse")
        self.assertEqual(self.check_solve(solver, operator()), "structure")
        solver.invalidate()
        self.assertEqual(self.check_solve(solver, a), "initial")

    def test_policy_and_threshold(self):
        for options, reason in (({}, "always"), (dict(policy="on_demand", threshold=1),
                                                "threshold")):
            solver = PreconditionedSolver(fgmres, ilu, **options)
            a = diags([1., 2.])
            self.check_solve(solver, a)
            self.assertEqual(self.check_solve(solver, a), reason)
        for options in (dict(policy="unknown"), dict(threshold=0), dict(threshold=True),
                        dict(rtol=np.nan), dict(change_tol=-1), dict(change_tol=np.inf)):
            with self.assertRaises(ValueError):
                PreconditionedSolver(fgmres, ilu, **options)

    def test_false_convergence_never_cached(self):
        def inaccurate(matvec, b, apply, *, rtol):
            return np.zeros_like(b), dict(iterations=1, relative_residual=0.)

        solver = PreconditionedSolver(inaccurate, ilu, policy="on_demand")
        for _ in range(2):
            with self.assertRaisesRegex(LinearSolveError, "residual"):
                self.check_solve(solver, diags([1., 2.]))
            self.assertEqual(reasons(solver), ["initial"])

    def test_verify_delivered_precision(self):
        # float32 rounds 3 * (1/3) to 1. The returned FP64 vector fails
        # the requested tolerance. Integer products can also wrap around.
        for a, x, rhs in ((np.float32(3.), np.float32(1/3), 1.),
                          (2, np.iinfo(np.int64).max, -2.)):
            with self.subTest(a=a):
                def low_precision(matvec, b, apply, *, rtol):
                    return np.array([x]), dict(iterations=1)

                solver = PreconditionedSolver(low_precision, ilu)
                with self.assertRaisesRegex(LinearSolveError, "residual"):
                    solve_linear(csr_matrix([[a]]), np.array([rhs]), solver=solver)
                self.assertTrue(solver.last_attempts[0].failed)

    def test_overflowing_norm_cannot_mask_false_convergence(self):
        def zero(matvec, b, apply, *, rtol):
            return np.zeros_like(b), dict(iterations=0)

        solver = PreconditionedSolver(zero, ilu)
        with self.assertRaises(LinearSolveError):
            solve_linear(diags([1., 1.]), np.full(2, 1.5e308), solver=solver)
        self.assertTrue(solver.last_attempts[0].failed)

    def test_overflow_of_reused_factor_retries_once(self):
        solver = PreconditionedSolver(fgmres, ilu, policy="on_demand")
        b = np.array([-2.])
        solve_linear(csr_matrix([[1e-160]]), b, solver=solver)
        a = csr_matrix([[1e160]])
        x = solve_linear(a, b, solver=solver)
        np.testing.assert_allclose(a @ x, b, rtol=1e-10)
        self.assertEqual(reasons(solver), ["reuse", "retry"])
        self.assertTrue(solver.last_attempts[0].failed)


class TrialTests(unittest.TestCase):
    def setUp(self):
        self.solver = PreconditionedSolver(fgmres, ilu, policy="on_demand", change_tol=.01)

    def ramp(self, source=lambda t: t):
        return Circuit(VoltageSource("V", "in", "0", source),
                       Resistor("R", "in", "out", 1.), Capacitor("C", "out", "0", 1.),
                       linear_solver=self.solver)

    def check_cached(self, a):
        solve_linear(a, np.ones(a.shape[0]), solver=self.solver)
        self.assertEqual(reasons(self.solver), ["reuse"])

    def test_failed_bias(self):
        j = Junction(20, srh=True)
        zero = equilibrium(j)

        class BadOutput(Junction):
            # Newton uses the unaltered equations. Introduce a 1 A/m²
            # imbalance only in the independently checked final current.
            residual = j.residual

            def fields(self, state, bias):
                fields = super().fields(state, bias)
                fields[-1][0] += 1.
                return fields

        saved = diags([2., 3.])
        solve_linear(saved, np.ones(2), solver=self.solver)
        for junction, limit, error in ((j, 1, "iteration limit"),
                                       (BadOutput(20, srh=True), 50, "current imbalance")):
            with self.subTest(error=error):
                before = self.solver.iterations
                with self.assertRaisesRegex(ConvergenceError, error):
                    solve_bias(junction, zero, .05, max_iterations=limit, linear_solver=self.solver)
                self.assertGreater(self.solver.iterations, before)
                self.check_cached(saved)
        point = solve_bias(j, zero, .05, linear_solver=self.solver)
        self.assertLessEqual(point.residual, 1e-10)
        self.assertLess(point.spread, 1e-7 + 1e-5 * abs(point.density))

    def test_rejected_step(self):
        net = self.ramp()
        with self.assertRaisesRegex(CircuitError, "max_attempts"):
            net.vsvo((0., 1.), first_step=1., max_step=1., max_attempts=1)
        self.assertGreater(self.solver.iterations, 0)
        self.check_cached(csr_matrix([[1., -1., 1.], [-1., 1., 0.], [1., 0., 0.]]))

    def test_failed_dc(self):
        saved = diags([2., 3.])
        solve_linear(saved, np.ones(2), solver=self.solver)
        net = Circuit(Diode("D", "a", "0"), CurrentSource("I", "0", "a", .01),
                      linear_solver=self.solver)
        with self.assertRaisesRegex(CircuitError, "Newton failed"):
            net.dc(max_iterations=1)
        self.check_cached(saved)

    def test_poisson_physical_rejection_and_plate_balance(self):
        # A loose linear tolerance can pass a correction that violates a
        # contact equation. The failed field must not replace the 2D setup.
        def loose(matvec, b, apply, *, rtol):
            x, stats = fgmres(matvec, b, apply, rtol=rtol)
            if len(b) == 3:
                x[0] += 1e-6
            return x, stats

        solver = PreconditionedSolver(loose, ilu, policy="frozen", rtol=.001)
        grid, bc = plates(1)
        first = solve(grid, EPS, bc, linear_solver=solver)
        phi, eps, rho = fields()
        with self.assertRaisesRegex(ValueError, "residual at row"):
            solve_poisson(phi, eps, rho, (0, 9), mode="analytic", linear_solver=solver)
        np.testing.assert_array_equal(phi.values, [2., 0., 4.])
        second = solve(grid, EPS, bc, linear_solver=solver)
        self.assertEqual(reasons(solver), ["reuse"])
        self.assertLess(abs(second.balance), 1e-18)
        self.assertEqual(first.capacitance, second.capacitance)

    def test_output_probes(self):
        # One accepted 1 s BE step. Its storage conductance is 1 S.
        # The two half steps use 2 S and the probe at .17 s uses 1/.17 S.
        for times in ((0., 1.), (0., .17, 1.)):
            with self.subTest(times=times):
                self.solver.invalidate()
                run = self.ramp().vsvo(times, first_step=1., max_step=1., atol_v=1.)
                self.assertEqual((run.accepted, run.rejected), (1, 0))
                self.check_cached(csr_matrix([[1., -1., 1.], [-1., 2., 0.], [1., 0., 0.]]))

    def test_adaptive_history_independent_of_samples(self):
        options = dict(first_step=.25, max_step=.25, rtol=1e-4)
        coarse = self.ramp().vsvo((0., 1.), **options)
        self.solver.invalidate()
        work = self.solver.builds + self.solver.reuses
        dense = self.ramp().vsvo((0., .17, .34, 1.), **options)
        self.assertGreater(dense.rejected, 0)
        self.assertEqual(dense.attempts, coarse.attempts)
        self.assertEqual(self.solver.builds + self.solver.reuses - work, dense.linear_solves)
        self.assertAlmostEqual(dense.points[-1].voltage["out"], coarse.points[-1].voltage["out"])

    def test_failed_second_stage(self):
        net = self.ramp(lambda t: t if t < 1 else np.nan)
        with self.assertRaises(ValueError):
            net.transient((0., 1.), method="sdirk2")
        self.assertGreater(self.solver.iterations, 0)
        self.check_cached(csr_matrix([[1., -1., 1.], [-1., 1., 0.], [1., 0., 0.]]))

    def test_nested_rollback_includes_iteration_threshold(self):
        solver = PreconditionedSolver(fgmres, ilu, policy="on_demand", threshold=2)
        a = diags([1., 1.])
        solve_linear(a, np.ones(2), solver=solver)
        with solver_trial(solver) as outer:
            solve_linear(diags([1., 2.]), np.ones(2), solver=solver)
            with solver_trial(solver, temporary=True):
                solve_linear(a, np.ones(2), solver=solver)
                self.assertEqual(reasons(solver), ["threshold"])
            solve_linear(diags([1., 2.]), np.ones(2), solver=solver)
            self.assertEqual(reasons(solver), ["threshold"])
            outer.reject()
        self.assertEqual((solver.builds, solver.reuses, solver.iterations), (3, 1, 5))
        solve_linear(a, np.ones(2), solver=solver)
        self.assertEqual(reasons(solver), ["reuse"])
        self.assertEqual(solver.last_attempts[0].iterations, 1)
