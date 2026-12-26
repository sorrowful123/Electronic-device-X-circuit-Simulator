import copy
import json
from pathlib import Path
import unittest

import numpy as np
from scipy.sparse.linalg import splu

from examples.nmos import scan, summary
from examples.nmos_compare import check
from examples.nmos_report import _attach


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
        self.assertEqual(case["max_iterations"], 0)
        self.assertEqual([p["status"] for p in case["points"]], ["failed", "skipped"])
        self.assertNotIn("Id", case["points"][0])
        self.assertNotIn("0_psi", fields)
        self.assertTrue(check(summary([case]), summary([case])))

    def test_alternate_solver_overflow_is_logged_per_point(self):
        def overflow(matrix, rhs):
            raise FloatingPointError("overflow")

        case, fields = scan(.5, 1, (0, 500), linear_solver=overflow)
        self.assertEqual([p["status"] for p in case["points"]], ["failed", "skipped"]*2)
        self.assertEqual(case["points"][0]["reason"], "overflow")
        self.assertNotIn("0_psi", fields)

    def test_report_rejects_mismatched_fields(self):
        raw = self.fields.copy()
        raw["3_psi"] = raw["1_psi"]
        with self.assertRaisesRegex(ValueError, "mismatch"):
            _attach(copy.deepcopy(self.case), raw)

    def test_split_back_current_has_its_own_tolerance(self):
        other = copy.deepcopy(self.data)
        p = other["cases"][0]["points"][-1]
        p["back_right"] += 1.e-7
        p["cut_error"] -= 1.e-7
        self.assertTrue(check(self.data, other))

    def test_alternate_ordering_matches_saved_points(self):
        def reordered(matrix, rhs):
            return splu(matrix.tocsc(), permc_spec="MMD_AT_PLUS_A").solve(rhs)

        case, _ = scan(.5, 1, (0, 900), linear_solver=reordered)
        saved = Path(__file__).parent/"data"/"nmos-v1.json"
        reference = json.loads(saved.read_text(encoding="utf-8"))
        ref = next(c for c in reference["cases"] if c["length_um"] == .5 and c["level"] == 1)
        ref["points"] = [p for p in ref["points"] if p["Vg"] in (0., .9)]
        reference["cases"] = [ref]
        self.assertEqual(check(reference, summary([case], method="SuperLU MMD")), [])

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
