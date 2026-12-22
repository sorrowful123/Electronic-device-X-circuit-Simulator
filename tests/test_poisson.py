import unittest

import numpy as np
from scipy.sparse import isspmatrix_csr

from ADEngine import ADEngine
from device import Field, assemble_poisson
from device.poisson import _Poisson1D
from tests.poisson_cases import MODES, fields


class PoissonAssemblyTests(unittest.TestCase):
    def test_nonuniform_rows(self):
        phi, epsilon, rho = fields()
        default = ADEngine._default
        for mode in MODES:
            for middle, expected in ((1, 0), (1.25, .375)):
                with self.subTest(mode=mode, middle=middle):
                    phi.assign([0, middle, 9])
                    r, j = assemble_poisson(phi, epsilon, rho, (0, 9), mode=mode)
                    self.assertTrue(isspmatrix_csr(j))
                    np.testing.assert_allclose(r, [0, expected, 0], atol=1e-12, rtol=1e-12)
                    np.testing.assert_allclose(
                        j.toarray(), [[1, 0, 0], [-1, 1.5, -.5], [0, 0, 1]],
                        atol=1e-12, rtol=1e-12,
                    )
                    np.testing.assert_array_equal(phi.values, [0, middle, 9])
                    self.assertIs(ADEngine._default, default)

    def test_balance_before_dirichlet_replacement(self):
        phi, eps, rho = fields(values=(0, 1, 9), rho=(0, 0, 0))
        for mode in MODES:
            with self.subTest(mode=mode):
                rho.assign([0, 0, 0])
                problem = _Poisson1D(phi, eps, rho, (0, 9), mode)
                r, j = problem.balance(phi.values)
                # F0 = -1, F1 = -4. Each face enters its two rows with opposite signs.
                np.testing.assert_array_equal(r, [-1, -3, 4])
                np.testing.assert_array_equal(j.toarray(), [
                    [1, -1, 0], [-1, 1.5, -.5], [0, -.5, .5],
                ])
                self.assertEqual(sum(r), 0)
                np.testing.assert_array_equal(np.asarray(j.sum(axis=0)), [[0, 0, 0]])
                rho.assign([-2, -2, -2])
                charged = _Poisson1D(phi, eps, rho, (0, 9), mode)
                np.testing.assert_array_equal(charged.balance(phi.values)[0], [0, 0, 6])

    def test_directional_derivative_at_non_solution(self):
        initial = np.array([2., .25, 4.])
        phi, eps, rho = fields(values=initial, epsilon=(1, 4))
        v = np.array([.5, -1.5, 2.])
        h = 1e-6
        for mode in MODES:
            with self.subTest(mode=mode):
                phi.assign(initial)
                _, j = assemble_poisson(phi, eps, rho, (0, 9), mode=mode)
                phi.assign(initial + h * v)
                plus, _ = assemble_poisson(phi, eps, rho, (0, 9), mode=mode)
                phi.assign(initial - h * v)
                minus, _ = assemble_poisson(phi, eps, rho, (0, 9), mode=mode)
                # Numerical SI values normalized by 1 V or 1 C/m² for each row.
                jv = j @ v
                error = np.max(np.abs((plus - minus) / (2 * h) - jv))
                self.assertLessEqual(error / max(1, np.max(np.abs(jv))), 1e-5)

    def test_field_contract(self):
        phi, eps, rho = fields()
        for i, field in enumerate((phi, eps, rho)):
            for key, wrong in (("unit", "1"), ("location", "edge" if i != 1 else "vertex"),
                               ("role", "derived")):
                with self.subTest(field=field.name, key=key):
                    args = [phi, eps, rho]
                    meta = dict(unit=field.unit, location=field.location, role=field.role)
                    meta[key] = wrong
                    size = 2 if meta["location"] == "edge" else 3
                    args[i] = Field(phi.mesh, field.name, values=[1] * size, **meta)
                    with self.assertRaisesRegex(ValueError, field.name):
                        assemble_poisson(*args, (0, 9), mode="dense")
        with self.assertRaisesRegex(ValueError, "same mesh"):
            assemble_poisson(phi, fields()[1], rho, (0, 9), mode="analytic")
        duplicate = Field(phi.mesh, "eps", location="vertex", role="parameter",
                          unit="C/m^3", values=rho.values)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            assemble_poisson(phi, eps, duplicate, (0, 9), mode="analytic")

    def test_invalid_mode_and_boundary(self):
        args = fields()
        with self.assertRaises(TypeError):
            assemble_poisson(*args, (0, 9))
        with self.assertRaisesRegex(ValueError, "mode"):
            assemble_poisson(*args, (0, 9), mode="auto")
        for boundary in ((1,), (0, 1, 2), (np.inf, 0), (0, np.nan), ("1", 9),
                         (True, 9), (0, 1j), (0, np.ma.masked)):
            with self.subTest(boundary=boundary), self.assertRaisesRegex(ValueError, "boundary"):
                assemble_poisson(*args, boundary, mode="sparse")

    def test_invalid_coefficient_and_flux_report_edge(self):
        for epsilon in ((1, 0), (1, -1), (1, 5e-324), (1, 1e308)):
            for mode in MODES:
                with self.subTest(epsilon=epsilon, mode=mode), self.assertRaisesRegex(
                    ValueError, "edge 1"
                ):
                    assemble_poisson(*fields(epsilon=epsilon), (0, 9), mode=mode)

    def test_overflowing_charge_and_boundary_report_row(self):
        with self.assertRaisesRegex(ValueError, "row 1"):
            assemble_poisson(*fields(rho=(0, 1.6e308, 0)), (0, 9), mode="dense")
        with self.assertRaisesRegex(ValueError, "row 0"):
            assemble_poisson(*fields(values=(1e308,) * 3), (-1e308, 9), mode="analytic")
