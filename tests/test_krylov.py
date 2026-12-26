"""CPU Krylov methods use the same solver contract and rollback as FGMRES."""

import unittest

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import MatrixRankWarning, aslinearoperator

from assembly import (BiCGSTAB, CG, LinearSolveError, PreconditionedSolver,
                      identity, ilu, jacobi, solve_linear, solver_trial)
from device.poisson_krylov import fgmres


class KrylovTests(unittest.TestCase):
    def test_spd_and_matrix_free(self):
        a = csr_matrix([[3., -1., 0.], [-1., 5., -2.], [0., -2., 4.]])
        x = np.array([3., -2., 1.])
        for method in (CG, BiCGSTAB):
            for op, build in ((a, identity), (a, jacobi), (aslinearoperator(a), identity)):
                with self.subTest(method=method, build=build, operator=type(op)):
                    solver = method(build, rtol=1e-11)
                    b = a @ x
                    actual = solve_linear(op, b, solver=solver)
                    np.testing.assert_allclose(actual, x, rtol=1e-10)
                    self.assertLessEqual(np.linalg.norm(b-a@actual), 1e-11*np.linalg.norm(b))
                    self.assertGreater(solver.iterations, 0)
                    self.assertGreater(solver.matvecs, solver.iterations)

    def test_cg_eligibility_even_after_reuse(self):
        solver = CG(jacobi, policy="frozen")
        a = csr_matrix([[3., -1.], [-1., 3.]])
        solve_linear(a, np.ones(2), solver=solver)
        a[1, 0] = -2.
        with self.assertRaisesRegex(LinearSolveError, "symmetric"):
            solve_linear(a, np.ones(2), solver=solver)
        self.assertEqual(solver.last_attempts, ())
        a[1, 0] = -1.
        solve_linear(a, np.ones(2), solver=solver)
        self.assertEqual((solver.builds, solver.reuses), (1, 1))
        with self.assertRaisesRegex(LinearSolveError, "positive"):
            solve_linear(csr_matrix([[1., 2.], [2., 1.]]), np.array([1., -1.]), solver=CG())
        with self.assertRaisesRegex(ValueError, "ILU"):
            CG(ilu)

    def test_bicgstab_nonsymmetric_with_tiny_rhs_and_early_exit(self):
        a = csr_matrix([[3., -2.], [1., -4.]])
        for build in (identity, jacobi, ilu):
            solver = BiCGSTAB(build)
            b = np.array([1., -2.]) * 1e-90
            x = solve_linear(a, b, solver=solver)
            np.testing.assert_allclose(a @ x, b, atol=0., rtol=1e-10)
            if build is ilu:
                self.assertEqual((solver.iterations, solver.applications), (1, 1))

    def test_zero_and_last_allowed_update(self):
        for method in (CG, BiCGSTAB):
            solver = method(jacobi, maxiter=1)
            a = diags([1., 4.])
            np.testing.assert_array_equal(solve_linear(a, np.zeros(2), solver=solver), 0.)
            self.assertEqual((solver.iterations, solver.applications), (0, 0))
            np.testing.assert_allclose(solve_linear(a, np.ones(2), solver=solver), [1., .25])
            self.assertEqual(solver.iterations, 1)
            for limit in (0, 1.5, True):
                with self.assertRaises(ValueError):
                    method(maxiter=limit)

    def test_iteration_limit_and_breakdown_do_not_publish(self):
        for method in (CG, BiCGSTAB):
            solver = method(maxiter=1, policy="frozen")
            with self.assertRaises(LinearSolveError):
                solve_linear(diags([1., 2., 4.]), np.ones(3), solver=solver)
            self.assertEqual(solver.iterations, 1)
            self.assertTrue(solver.last_attempts[0].failed)
            solve_linear(diags([1., 1., 1.]), np.ones(3), solver=solver)
            self.assertEqual(solver.last_attempts[0].reason, "initial")
        solver = BiCGSTAB()
        # e1 is exactly orthogonal to A e1, even after RHS normalization.
        with self.assertRaisesRegex(LinearSolveError, "breakdown"):
            solve_linear(csr_matrix([[0., 1.], [-1., 0.]]), np.array([1., 0.]), solver=solver)
        self.assertEqual((solver.iterations, solver.matvecs, solver.applications), (1, 1, 1))

    def test_failed_preconditioner_still_counts_started_iterations(self):
        for method, steps in ((CG, 3), (BiCGSTAB, 2)):
            for error in (np.linalg.LinAlgError, MatrixRankWarning):
                with self.subTest(method=method, error=error):
                    def build(a):
                        count = 0

                        def apply(r):
                            nonlocal count
                            count += 1
                            if count == 3:
                                raise error("failed apply")
                            return r
                        return apply

                    solver = method(build)
                    with self.assertRaisesRegex(LinearSolveError, "failed apply"):
                        solve_linear(diags([1., 2., 3., 4.]), np.ones(4), solver=solver)
                    self.assertTrue(solver.last_attempts[0].failed)
                    self.assertEqual((solver.iterations, solver.matvecs, solver.applications),
                                     (steps, 2, 3))

    def test_jacobi_snapshot_and_invalid_diagonals(self):
        a = diags([2., -3.], format="csr")
        apply = jacobi(a)
        a.data[:] = 1.
        np.testing.assert_allclose(apply(np.array([2., 3.])), [1., -1.])
        for op in (diags([1., 0.]), diags([1., np.nan]), aslinearoperator(a)):
            with self.assertRaisesRegex(LinearSolveError, "diagonal"):
                jacobi(op)

    def test_reuse_retry_rollback_and_fgmres_work(self):
        a, b = diags([1., 1., 1.]), np.ones(3)
        for solver in (CG(jacobi, policy="on_demand", maxiter=1),
                       BiCGSTAB(jacobi, policy="on_demand", maxiter=1)):
            solve_linear(a, b, solver=solver)
            with solver_trial(solver, temporary=True):
                solve_linear(diags([2., 3., 4.]), b, solver=solver)
                self.assertEqual([s.reason for s in solver.last_attempts], ["reuse", "retry"])
            solve_linear(a, b, solver=solver)
            self.assertEqual([s.reason for s in solver.last_attempts], ["reuse"])
            self.assertEqual((solver.builds, solver.reuses, solver.iterations), (2, 2, 4))
        solver = PreconditionedSolver(fgmres, jacobi)
        solve_linear(a, b, solver=solver)
        self.assertEqual(solver.applications, solver.iterations)
