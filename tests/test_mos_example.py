"""Acceptance tests for the offline ideal MOS experiment."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from examples.mos import main, scan


class MOSExperimentTests(unittest.TestCase):
    def test_arms_and_profiles(self):
        rows = scan(128)
        self.assertEqual(len(rows), 69)
        self.assertEqual([r["gate"] for r in rows], [i/40 for i in range(-20, 49)])
        self.assertLess(rows[0]["charge"], 0.)
        self.assertEqual(rows[20]["surface"], 0.)
        self.assertGreater(rows[-1]["n"][0], rows[-1]["p"][0])
        self.assertTrue(all(r["status"] == "ok" for r in rows))
        self.assertTrue(np.all(np.diff([r["charge"] for r in rows]) > 0))
        for row in rows:
            self.assertEqual(len(row["psi"]), 134)
            self.assertEqual(len(row["field"]), 133)
            self.assertEqual(len(row["p"]), 129)
            self.assertEqual(row["surface"], row["psi"][5])
            self.assertAlmostEqual(row["charge"], row["reduced"]["charge"], delta=1e-12)
            self.assertAlmostEqual(row["capacitance"], row["reference"]["capacitance"],
                                   delta=5e-6)

    def test_failed_arms_and_partial_report(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(main([td, "--max-iterations", "0"]), 1)
            data = json.loads((Path(td)/"mos.json").read_text())
            rows = data["rows"]
            self.assertEqual(len(rows), 69)
            self.assertEqual(rows[20]["status"], "ok")
            for i, row in enumerate(rows):
                if i == 20:
                    continue
                self.assertEqual(row["status"], "failed" if i in (19, 21) else "skipped")
                self.assertTrue(row["reason"])
                self.assertEqual(set(row), {"gate", "status", "reason"})
            self.assertTrue((Path(td)/"mos.html").exists())
            self.assertTrue(all("capacitance" not in r for r in data["refinement"]))

    def test_reproducible_standalone_report(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(main([td]), 0)
            data = json.loads((Path(td)/"mos.json").read_text())
            self.assertEqual(data["x"][5], 0.)
            self.assertEqual(len(data["x"]), 518)
            levels = data["refinement"]
            self.assertEqual([r["segments"] for r in levels], [128, 256, 512, 1024])
            for a, b in zip(levels, levels[1:]):
                self.assertEqual(b["ok"], 69)
                self.assertLess(b["capacitance"], a["capacitance"]/3.8)
            page = (Path(td)/"mos.html").read_text()
            payload = page.split('<script type="application/json" id="data">')[1].split('</script>')[0]
            self.assertEqual(json.loads(payload), data)
            self.assertNotIn("<script src=", page)
            self.assertNotIn("fetch(", page)
