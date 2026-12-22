"""Physical inputs, mesh regeneration and stopping conditions."""
from math import pi, sqrt
import unittest
from unittest.mock import patch

import numpy as np

from gui.poisson import InputError, solve_case
from tests.test_gui_poisson import CASE, PAINT


def config(method="manual", rows=None, **options):
    settings = dict(start="0", rows=rows or [dict(width="1", count="1", ratio="1")],
                    limit="4096", target="8", minimum="1", power="0.5",
                    seed="manual", threshold="0.3", rounds="8")
    settings.update(options)
    return dict(CASE, mesh=method, meshOptions=settings, epsilon="1", profile="constant",
                rho="0", initial="0", right="1", mode="analytic")


class MeshModes(unittest.TestCase):
    def test_full_width_h1_in_offset_nm_interval(self):
        c = config(rows=[dict(width="4", h1="4")], start="400")
        d = solve_case(dict(c, unit="nm"))
        self.assertEqual(d["meshInfo"]["counts"], [1])
        np.testing.assert_allclose(d["x"], [400e-9, 404e-9])

    def test_hidden_gaussian_rule_does_not_affect_other_profiles(self):
        c = config("rules", resolution="-1")
        self.assertEqual(solve_case(c)["meshInfo"]["counts"], [8])
        with self.assertRaises(InputError):
            solve_case(dict(c, profile="gaussian", center=".5", sigma=".1"))

    def test_manual_interfaces_and_effective_spacing(self):
        case = config(rows=[dict(width="7", count="3", ratio="2"),
                            dict(end="14", h1="4", h2="1")])
        for mode in ("analytic", "dense", "sparse"):
            d = solve_case(dict(case, mode=mode, paint=PAINT))
            np.testing.assert_allclose(d["x"], [0,1,3,7,11,13,14])
            self.assertEqual(d["regions"], list("AAABBB"))
            self.assertEqual(d["contacts"], ["left:P", "right:Q"])
            np.testing.assert_allclose(d["phi"][::6], [0,3], atol=1e-12)
            self.assertAlmostEqual(np.dot(d["rho"], [0.5,1.5,3,4,3,1.5,.5]), 14)
            self.assertEqual(d["meshInfo"]["counts"], [3,3])
            self.assertAlmostEqual(d["meshInfo"]["last"][0], 4)

    def test_rules_nonuniform_allocation_and_units(self):
        rows = [dict(width=str(w)) for w in (400,4,400)]
        case = config("rules", rows, minimum="5", target="105")
        d = solve_case(dict(case, unit="nm", epsilon="1,2,1"))
        self.assertEqual(d["meshInfo"]["counts"], [50,5,50])
        self.assertAlmostEqual(d["x"][55]*1e9, 404)
        self.assertEqual(d["epsilon"][49:56], [1,2,2,2,2,2,1])

    def test_rules_see_hidden_gaussian_and_reintegrate(self):
        case = config("rules", target="2", resolution="2", growth="2")
        d = solve_case(dict(case, profile="gaussian", center=".25", sigma=".01", rho="-5"))
        x = np.array(d["x"])
        self.assertLessEqual(d["meshInfo"]["growth"], 2+1e-10)
        self.assertLessEqual(np.diff(x)[(x[:-1]<.28)&(x[1:]>.22)].max(), .005)
        cv = np.diff(np.r_[0,(x[:-1]+x[1:])/2,1])
        self.assertAlmostEqual(np.dot(d["rho"],cv), -5*.01*sqrt(2*pi), places=13)

    def test_spacing_and_curvature(self):
        d = solve_case(dict(config("rules", target="1", tolerance=".01"), rho="8"))
        self.assertLessEqual(max(np.diff(d["x"])), .1)
        d = solve_case(config("rules", target="1", maxStep=".2"))
        self.assertLessEqual(max(np.diff(d["x"])), .2+1e-12)

    def test_adapt_until_voltage_step_met(self):
        d = solve_case(config("adaptive"))
        self.assertEqual([v["segments"] for v in d["meshInfo"]["history"]], [1,2,4])
        np.testing.assert_allclose(d["phi"], np.linspace(0,1,5))
        self.assertAlmostEqual(d["meshInfo"]["history"][-1]["indicator"], .25)
        d = solve_case(config("adaptive", seed="rules", target="5"))
        self.assertEqual(d["meshInfo"]["counts"], [5])

    def test_equal_endpoints_do_not_hide_charge(self):
        d = solve_case(dict(config("adaptive", threshold=".04"), right="0", rho="1"))
        self.assertGreater(len(d["x"]), 2)
        x = np.asarray(d["x"])
        np.testing.assert_allclose(d["phi"], x*(1-x)/2, atol=1e-12)

    def test_adaptive_preserves_materials_and_charge(self):
        for mode in ("analytic", "dense", "sparse"):
            d = solve_case(dict(config("adaptive", [dict(width="1",count="1"),
                                dict(width="2",count="1")], threshold=".5"), paint=PAINT, mode=mode))
            x = np.array(d["x"])
            self.assertIn(1., x)
            self.assertEqual(d["regions"], ["A" if u < 1 else "B" for u in x[:-1]])
            cv = np.diff(np.r_[0,(x[:-1]+x[1:])/2,3])
            self.assertAlmostEqual(np.dot(cv,d["rho"]), 6)
            self.assertAlmostEqual(d["phi"][d["x"].index(1)], 3.)

    def test_conflict_blocks_before_solve_and_no_unmet_success(self):
        with patch("gui.poisson.solve_poisson") as solve:
            with self.assertRaisesRegex(InputError, "上限"):
                solve_case(config("rules", limit="10", target="8", maxStep=".05"))
            solve.assert_not_called()
        with self.assertRaisesRegex(InputError, "上限"):
            solve_case(config("adaptive", limit="3"))
        with self.assertRaisesRegex(InputError, "輪"):
            solve_case(config("adaptive", rounds="1"))

    def test_invalid_settings_and_unsafe_replay(self):
        for c in (dict(config("adaptive"), profile="custom", rho="1,1"),
                  config("manual", [dict(width="1", count="1", h1=".1")]),
                  config("manual", [dict(width="1", end="2", count="1")]),
                  config("rules", growth="1"), config("rules", target="5.5"),
                  config("manual", limit="16385"), config("adaptive", threshold="0"),
                  config("adaptive", seed="other"), config("adaptive", rows=[None]),
                  dict(config(), meshOptions=None)):
            with self.subTest(case=c), self.assertRaises(InputError):
                solve_case(c)
