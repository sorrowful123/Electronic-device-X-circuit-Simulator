"""The CPU comparison must distinguish incompatible methods from failed solves."""

import json
import unittest

from examples import krylov_compare as bench


class ComparisonTests(unittest.TestCase):
    def test_plates_include_a_genuinely_two_dimensional_field(self):
        for partial in (False, True):
            rows = bench.plate(4, partial_top=partial)
            json.dumps(rows, allow_nan=False)
            self.assertEqual(len(rows), 10)
            self.assertEqual(rows["cg/ilu"]["status"], "skipped")
            self.assertNotIn("work", rows["cg/ilu"])
            self.assertIsNone(rows["direct"]["work"])
            for key in ("direct", "cg/identity", "cg/jacobi", "fgmres/ilu", "bicgstab/ilu"):
                with self.subTest(key=key, partial=partial):
                    row = rows[key]
                    self.assertEqual(row["status"], "ok", row)
                    self.assertLess(row["cap_relative_error"], 1e-7)
                    self.assertLess(row["max_voltage_error_V"], 1e-7)
                    self.assertLess(abs(row["balance_C_m"]), 1e-18)
                    if partial:
                        self.assertGreater(row["interface_range_V"], .01)
                    else:
                        self.assertLess(row["interface_range_V"], 1e-7)
                    if key != "direct":
                        self.assertGreater(row["work"]["matvecs"], 0)

    def test_nonlinear_sweep_covers_both_bias_arms_and_excludes_cg(self):
        rows = bench.pn(12)
        json.dumps(rows, allow_nan=False)
        for key in ("cg/identity", "cg/jacobi", "cg/ilu"):
            self.assertEqual(rows[key]["status"], "skipped")
        for key in ("direct", "bicgstab/ilu", "fgmres/ilu"):
            row = rows[key]
            self.assertEqual(row["status"], "ok", row)
            self.assertEqual(row["accepted_targets"], 13)
            self.assertLessEqual(row["max_residual"], 1e-10)
            self.assertLess(row["max_current_error_A_m2"], 1e-7)
            self.assertLess(row["max_voltage_error_V"], 1e-7)

    def test_failure_has_cost_and_never_falls_back_to_direct(self):
        rows = bench.plate(4, partial_top=True, maxiter=1)
        for key in ("cg/identity", "bicgstab/jacobi", "fgmres/identity"):
            row = rows[key]
            self.assertEqual(row["status"], "failed")
            self.assertTrue(row["failure"])
            self.assertEqual(row["work"]["iterations"], 1)
            self.assertNotIn("capacitance_F_m", row)
        pn = bench.pn(12, maxiter=1)["bicgstab/identity"]
        self.assertEqual(pn["status"], "failed")
        self.assertLess(pn["accepted_targets"], 13)
        self.assertTrue(pn["failed_targets"])
        self.assertGreater(pn["work"]["matvecs"], 0)
        json.dumps(pn, allow_nan=False)
