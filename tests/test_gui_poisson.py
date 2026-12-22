"""The form must run the same M2 problem as the Python API."""

import unittest

import numpy as np

from gui.poisson import InputError, solve_case


CASE = dict(mesh="custom", unit="m", coordinates="0, 1, 3", epsilon="1, 1",
            profile="custom", rho="-2, -2, -2", left="0", right="9",
            initial="2, 0, 4", mode="dense")

PAINT = dict(regions=[dict(epsilon="1", rho="-2"), dict(epsilon="4", rho="4")],
             edges=[0, 1], contacts=["0", "3"], points=[0, 1])


class PoissonFormTests(unittest.TestCase):
    def test_painted_edges_conserve_charge_and_set_contacts(self):
        for mode in ("analytic", "dense", "sparse"):
            result = solve_case(dict(CASE, mode=mode, paint=PAINT))
            self.assertEqual(result["regions"], ["A", "B"])
            self.assertEqual(result["contacts"], ["left:P", "right:Q"])
            self.assertEqual(result["epsilon"], [1, 4])
            self.assertEqual(result["edge_rho"], [-2, 4])
            np.testing.assert_allclose(result["rho"], [-2, 2, 4])
            # Per unit area, before the endpoint rows are replaced.
            self.assertAlmostEqual(np.dot(result["rho"], [0.5, 1.5, 1]), 6)
            # (1+2)*phi_1 = 1*0 + 2*3 + (-2*0.5+4*1).
            np.testing.assert_allclose(result["phi"], [0, 3, 3], atol=1e-12)
            swapped = solve_case(dict(CASE, mode=mode, paint=dict(PAINT, points=[1, 0])))
            np.testing.assert_allclose(swapped["phi"], [3, 2, 0], atol=1e-12)
            same = solve_case(dict(CASE, mode=mode, paint=dict(PAINT, points=[0, 0])))
            np.testing.assert_allclose(same["phi"], [0, 1, 0], atol=1e-12)

    def test_painted_edges_validate_size_indices_and_parameters(self):
        for change in (dict(edges=[1]), dict(edges=[-1, 0]), dict(edges=[True, 0]),
                       dict(edges=[0, 2]), dict(points=[0, 1, 1]), dict(points=[0, -1]),
                       dict(regions=[]), dict(contacts=["0", "NaN"]),
                       dict(regions=[dict(epsilon="0", rho="0")] * 2),
                       dict(regions=[dict(epsilon="1", rho="inf")] * 2)):
            with self.subTest(change=change), self.assertRaises(InputError):
                solve_case(dict(CASE, paint=dict(PAINT, **change)))

    def test_single_painted_edge_has_only_dirichlet_rows(self):
        case = dict(CASE, coordinates="0 2", initial="0", paint=dict(PAINT, edges=[1]))
        result = solve_case(case)
        self.assertEqual(result["rho"], [4, 4])
        self.assertEqual(result["phi"], [0, 3])
        self.assertEqual(result["field"], [-1.5])
        self.assertEqual(result["residual"], [0, 0])

    def test_two_boundary_runs_keep_independent_results(self):
        for mode in ("analytic", "dense", "sparse"):
            original = solve_case(dict(CASE, mode=mode))
            changed = solve_case(dict(CASE, mode=mode, right="12"))
            self.assertEqual(original["x"], [0, 1, 3])
            np.testing.assert_allclose(original["phi"], [0, 1, 9], atol=1e-12)
            np.testing.assert_allclose(original["field"], [-1, -4], atol=1e-12)
            np.testing.assert_allclose(changed["phi"], [0, 2, 12], atol=1e-12)
            np.testing.assert_allclose(changed["residual"], 0, atol=1e-12)

    def test_charge_profiles_and_si_units(self):
        opts = dict(CASE, mesh="uniform", unit="um", length="1", segments="4",
                    epsilon="1.035e-10", profile="sine", rho="1000", initial="0")
        wave = solve_case(opts)
        np.testing.assert_allclose(wave["x"], np.linspace(0, 1e-6, 5))
        np.testing.assert_allclose(wave["rho"], [0, 1000, 0, -1000, 0], atol=1e-12)
        self.assertEqual(wave["epsilon"], [1.035e-10] * 4)
        peak = solve_case(dict(opts, profile="gaussian", center="0.5", sigma="0.25"))
        np.testing.assert_allclose(peak["rho"], 1000 * np.exp(-np.array([4, 1, 0, 1, 4]) / 2))
        for unit, length in (("nm", "1000"), ("mm", "0.001"), ("m", "1e-6")):
            result = solve_case(dict(opts, unit=unit, length=length))
            np.testing.assert_allclose(result["phi"], wave["phi"], atol=1e-12)

    def test_dielectric_interface_and_single_edge(self):
        result = solve_case(dict(CASE, epsilon="1，4", profile="constant", rho="0", right="3"))
        np.testing.assert_allclose(result["phi"], [0, 2, 3], atol=1e-12)
        single = solve_case(dict(CASE, coordinates="0 2", initial="0", epsilon="1",
                                 profile="constant", rho="0"))
        self.assertEqual(single["phi"], [0, 9])
        self.assertEqual(single["field"], [-4.5])

    def test_invalid_form_identifies_field(self):
        for changes, field in (
            ({"coordinates": "0 2 2"}, "coordinates"), ({"coordinates": "0,,3"}, "coordinates"),
            ({"coordinates": "1"}, "coordinates"), ({"unit": "km"}, "unit"),
            ({"mesh": "uniform", "length": "-1", "segments": "3"}, "length"),
            ({"mesh": "uniform", "length": "1", "segments": "2.2"}, "segments"),
            ({"mesh": "uniform", "length": "1", "segments": "99999999"}, "segments"),
            ({"profile": "gaussian", "center": "1", "sigma": "0", "rho": "1"}, "sigma"),
            ({"rho": "0 1"}, "rho"), ({"rho": "nan 1 2"}, "rho"), ({"rho": "1"}, "rho"),
            ({"initial": "1 2"}, "initial"), ({"epsilon": "1 -1"}, "epsilon"),
            ({"left": "1_2"}, "left"), ({"right": "１２"}, "right"),
            ({"epsilon": "1 2 3"}, "epsilon"), ({"mode": "other"}, "mode"),
            ({"left": ""}, "left"), ({"right": "1e400"}, "right"), ({"right": False}, "right"),
        ):
            with self.subTest(changes=changes):
                with self.assertRaises(InputError) as ctx:
                    solve_case(dict(CASE, **changes))
                self.assertEqual(ctx.exception.field, field)
