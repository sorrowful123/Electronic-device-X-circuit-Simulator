"""Report contracts and finite-gate observables."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from examples.mos2d import scan, main, refinement


class MOSReportTests(unittest.TestCase):
    def test_common_mesh_and_bias_order(self):
        data, maps = scan(2)
        self.assertEqual(len(maps), 3*69)
        self.assertEqual(len(data["cases"]), 3)
        for case, length in zip(data["cases"], (2e-6, 1e-6, .5e-6)):
            self.assertAlmostEqual(case["length"], length, delta=1e-20)
            self.assertEqual([r["gate"] for r in case["rows"]], [i/40 for i in range(-20, 49)])
            for r in case["rows"]:
                self.assertEqual(r["status"], "ok")
                self.assertLess(r["imbalance"], 1e-18)
                v = maps[r["key"]]
                self.assertEqual(v.shape, (len(data["y"]), len(data["x"])))
                if length == 2e-6:
                    self.assertLess(r["max_dpsi"], 1e-10)
                    self.assertAlmostEqual(r["capacitance"]/length, r["line_cap"], delta=1e-11)
            self.assertLess(case["rows"][0]["charge"], 0.)
        self.assertGreater(data["cases"][-1]["rows"][56]["lateral"], 1e5)
        self.assertGreater(data["cases"][-1]["rows"][20]["capacitance"]/.5e-6,
                           data["cases"][0]["rows"][20]["capacitance"]/2e-6)

    def test_degenerate_and_failed_report(self):
        with self.assertRaises(ValueError):
            scan(3)
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(main([d, "--resolution", "2", "--max-iterations", "0"]), 1)
            data = json.loads((Path(d)/"mos2d.json").read_text())
            with np.load(Path(d)/"profiles.npz") as maps:
                self.assertEqual(len(maps.files), 3)
            for case in data["cases"]:
                for i, row in enumerate(case["rows"]):
                    if i != 20:
                        self.assertEqual(set(row), {"gate", "reason", "status"})
                        self.assertEqual(row["status"], "failed" if i in (19, 21) else "skipped")
            html = (Path(d)/"mos2d.html").read_text()
            self.assertNotIn("fetch(", html)
            self.assertNotIn("@DATA@", html)
            self.assertNotIn("@MAPS@", html)

    def test_identify_which_solve_stopped_the_pair(self):
        data, maps = scan(2, max_iterations=4)
        for case, source in zip(data["cases"], ("2D", "2D", "1D")):
            failed = case["rows"][54]
            self.assertEqual(failed["gate"], .85)
            self.assertEqual(failed["status"], "failed")
            self.assertTrue(failed["reason"].startswith(source), failed["reason"])
            self.assertTrue(all(r["status"] == "skipped" for r in case["rows"][55:]))
            self.assertIn(case["rows"][53]["key"], maps)

    def test_edge_observables_are_distinct(self):
        levels = refinement((2, 4))
        self.assertEqual(len(levels), 2)
        for row in levels:
            self.assertEqual(row["status"], "ok")
            self.assertGreater(row["peak"], row["lateral"])
            self.assertGreater(row["capacitance"], 0.)
        self.assertGreater(levels[1]["peak"], levels[0]["peak"])
