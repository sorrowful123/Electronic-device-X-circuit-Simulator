import copy
import unittest

import numpy as np

from examples.nmos import scan, summary
from examples.nmos_compare import check


class SweepTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.case, cls.fields = scan(.5, 1, (0, 900))
        cls.data = summary([cls.case])

    def test_data_and_cross_section(self):
        rows = self.case["points"]
        self.assertEqual(len(rows), 4)
        for k, point in enumerate(rows):
            self.assertEqual(point["status"], "ok")
            self.assertAlmostEqual(self.fields[f"{k}_psi"][self.case["probe"]],
                                   point["center_V"])
            self.assertEqual(point["Vd"], .05*(k%2))
            self.assertLess(abs(point["cut_error"]), 2e-14+1e-6*abs(point["Id"]))
        self.assertGreater(rows[-1]["Id"], 1.)
        self.assertLess(rows[1]["Id"], 1e-9)

    def test_failure_is_not_zero(self):
        case, fields = scan(.5, 1, (0,), limit=0)
        self.assertEqual([p["status"] for p in case["points"]], ["failed", "skipped"])
        self.assertNotIn("Id", case["points"][0])
        self.assertNotIn("0_psi", fields)
        self.assertTrue(check(summary([case]), summary([case])))

    def test_comparison_rejects_incompatible_or_unphysical_data(self):
        self.assertEqual(check(self.data, self.data), [])
        for action in ("Id", "center_V", "missing", "nan", "geometry", "defect", "bias", "constants"):
            other = copy.deepcopy(self.data)
            case = other["cases"][0]
            p = case["points"][-1]
            if action == "missing":
                case["points"].pop()
            elif action == "geometry":
                case["x_m"][1] += 1e-9
            elif action == "constants":
                other["model"]["ND"] *= 2
            elif action == "nan":
                p["Id"] = np.nan
            elif action == "bias":
                p["Vg"] += .01
            elif action == "defect":
                p["imbalance"] = .01
            else:
                p[action] *= 2
            with self.subTest(action=action):
                self.assertTrue(check(self.data, other))
