"""CPU preconditioner reuse, measured against the current full operator."""

from functools import partial
import unittest

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import LinearOperator, spilu

from assembly import LinearSolveError, PreconditionedSolver, solve_linear
from device.poisson_krylov import BlockJacobi, fgmres, product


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
