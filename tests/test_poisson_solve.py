import unittest
from unittest.mock import patch
import warnings

import numpy as np
from scipy.sparse.linalg import MatrixRankWarning, spsolve

from device import assemble_poisson, solve_poisson
from tests.poisson_cases import MODES, fields


class PoissonSolveTests(unittest.TestCase):
    def test_nonzero_initial_state(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                phi, eps, rho = fields()
                initial = phi.values.copy()
                r, j = assemble_poisson(phi, eps, rho, (0, 9), mode=mode)
                np.testing.assert_allclose(r, [2, -1, -5], atol=1e-12, rtol=1e-12)
                with patch("assembly.linear.spsolve", wraps=spsolve) as solver:
                    residual = solve_poisson(phi, eps, rho, (0, 9), mode=mode)
                solver.assert_called_once()
                np.testing.assert_allclose(phi.values, [0, 1, 9], atol=1e-12, rtol=1e-12)
                np.testing.assert_allclose(phi.values - initial, [-2, 1, 5], atol=1e-12, rtol=1e-12)
                np.testing.assert_allclose(j @ (phi.values - initial), -r, atol=1e-12, rtol=1e-12)
                np.testing.assert_allclose(residual, 0, atol=1e-12, rtol=1e-12)
                np.testing.assert_array_equal(eps.values, [1, 1])
                np.testing.assert_array_equal(rho.values, [-2, -2, -2])

    def test_single_edge_only_has_contacts(self):
        for mode in MODES:
            phi, eps, rho = fields((4, 2), (3,), (9, 1), (0, 2))
            r, j = assemble_poisson(phi, eps, rho, (1, -2), mode=mode)
            np.testing.assert_array_equal(j.toarray(), np.eye(2))
            np.testing.assert_array_equal(r, [3, 4])
            np.testing.assert_array_equal(solve_poisson(phi, eps, rho, (1, -2), mode=mode), [0, 0])
            np.testing.assert_array_equal(phi.values, [1, -2])

    def test_discontinuous_permittivity_continuous_flux(self):
        for mode in MODES:
            phi, eps, rho = fields(epsilon=(1, 4), rho=(0, 0, 0))
            solve_poisson(phi, eps, rho, (0, 3), mode=mode)
            np.testing.assert_allclose(phi.values, [0, 2, 3], rtol=1e-12, atol=1e-12)
            flux = -eps.values * np.diff(phi.values) / phi.mesh.edge_lengths
            np.testing.assert_allclose(flux, [-2, -2], rtol=1e-12, atol=1e-12)

    def test_si_length_and_charge(self):
        # φ = 10¹² x² V for x in m. ρ = -2 ε · 10¹² V/m².
        for mode in MODES:
            phi, eps, rho = fields((0, 0, 0), (1.035e-10,) * 2, (-207,) * 3,
                                   (0, 1e-7, 3e-7))
            solve_poisson(phi, eps, rho, (0, .09), mode=mode)
            np.testing.assert_allclose(phi.values, [0, .01, .09], rtol=1e-12, atol=1e-12)

    def test_bad_updates_preserve_initial_field(self):
        phi, eps, rho = fields()
        for delta, message in (([-2, np.nan, 5], "row 1"), ([-2, 1, np.inf], "row 2"),
                               ([-2, 1.25, 5], "row 1"), ([-2 + 1e-9, 1, 5], "row 0")):
            with self.subTest(delta=delta), patch(
                "assembly.linear.spsolve", return_value=np.array(delta)
            ):
                with self.assertRaisesRegex(ValueError, message):
                    solve_poisson(phi, eps, rho, (0, 9), mode="sparse")
                np.testing.assert_array_equal(phi.values, [2, 0, 4])

    def test_rank_warning_preserves_initial_field(self):
        def singular(j, r):
            warnings.warn("singular", MatrixRankWarning)

        phi, eps, rho = fields()
        with patch("assembly.linear.spsolve", side_effect=singular):
            with self.assertRaisesRegex(ValueError, "singular.*potential"):
                solve_poisson(phi, eps, rho, (0, 9), mode="analytic")
        np.testing.assert_array_equal(phi.values, [2, 0, 4])

    def test_ambiguous_boundary_cannot_update_field(self):
        for boundary in ({0: 2, 1: 9}, {2, 9}, frozenset((2, 9))):
            phi, eps, rho = fields()
            with self.subTest(boundary=boundary):
                with self.assertRaisesRegex(ValueError, "boundary"):
                    solve_poisson(phi, eps, rho, boundary, mode="analytic")
                np.testing.assert_array_equal(phi.values, [2, 0, 4])

    def test_row_scale_includes_constant_and_returns_recomputed_values(self):
        # Boundary tolerance is about 2e-4 V, including |R(0)| = 1e6 V.
        phi, eps, rho = fields((0, 0, 0), rho=(0, 0, 0))
        candidate = np.full(3, 1e6 + 1.5e-4)
        with patch("assembly.linear.spsolve", return_value=candidate):
            residual = solve_poisson(phi, eps, rho, (1e6, 1e6), mode="dense")
        np.testing.assert_array_equal(residual, [candidate[0] - 1e6, 0, candidate[2] - 1e6])
        np.testing.assert_array_equal(phi.values, candidate)

    def test_overflowing_scale_cannot_pass_residual_check(self):
        phi, eps, rho = fields((1e308,) * 3, rho=(0, 0, 0))
        with self.assertRaisesRegex(ValueError, "scale.*row 0"):
            solve_poisson(phi, eps, rho, (1e308, 1e308), mode="dense")
        np.testing.assert_array_equal(phi.values, [1e308] * 3)
