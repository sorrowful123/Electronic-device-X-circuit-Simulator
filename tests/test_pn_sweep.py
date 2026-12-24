"""Independent conservation, continuation, and report checks."""

import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from xml.etree import ElementTree
from unittest.mock import patch

import numpy as np

from device.pn import Junction, NI, Q
from device.pn_solver import ConvergenceError, solve_bias, sweep


class SweepTests(unittest.TestCase):
    def test_reverse_current_fits_in_offline_plot(self):
        from device.pn_data import report
        from examples.pn import _iv
        j = Junction(8, na=1e17, nd=1e17)
        rows = report(j, sweep(j))["points"]
        self.assertLess(rows[0]["current"], -2.)
        svg = ElementTree.fromstring(_iv(rows))
        markers = svg.findall(".//{*}circle")
        self.assertEqual(len(markers), len(rows))
        for dot in markers:
            self.assertTrue(36 <= float(dot.get("cy")) <= 425, dot.attrib)

    def test_minority_carriers_refine_past_poisson_roundoff(self):
        from device.pn_solver import equilibrium
        j = Junction(200)
        p = equilibrium(j)
        for bias in (-.05, -.1, -.15, -.2):
            p = solve_bias(j, p, bias)
            self.assertLessEqual(p.update, 1e-8)
            self.assertLessEqual(p.residual, 1e-10)
            self.assertLess(p.spread, 1e-9)
            self.assertLess(p.density, 0.)

    def test_polarity_recombination_and_conservation(self):
        for enabled in (False, True):
            j = Junction(40, srh=enabled)
            rows = sweep(j)
            self.assertEqual(sorted(s.bias for s in rows if not s.auxiliary),
                             [k/20 for k in range(-4, 9)])
            for s in rows:
                p = s.point
                self.assertIsNotNone(p, s)
                self.assertLessEqual(p.update, 1e-8)
                self.assertLessEqual(p.residual, 1e-10)
                self.assertLessEqual(np.max(abs(j.assemble(p.state, p.bias)[0])), 1e-10)
                self.assertGreater(min(p.n.min(), p.p.min()), 0.)
                self.assertAlmostEqual(p.psi[-1]-p.psi[0], .59526429333-s.bias, places=9)
                self.assertLessEqual(p.spread, 1e-7+1e-5*max(abs(p.jn+p.jp)))
                self.assertEqual(np.sign(p.density), np.sign(s.bias))
                change = Q * j.dx[1:-1] * p.recombination[1:-1]
                np.testing.assert_allclose(np.diff(p.jn), change, atol=1e-7, rtol=1e-5)
                np.testing.assert_allclose(np.diff(p.jp), -change, atol=1e-7, rtol=1e-5)
                if enabled and p.bias:
                    self.assertGreater(p.bias * np.sum(change), 0.)
                else:
                    self.assertEqual(max(abs(p.recombination)), 0.)
            if enabled:
                reverse = next(s.point for s in rows if s.bias == -.2)
                self.assertLess(reverse.density, -1e-5)

    def test_asymmetric_doping_and_refinement(self):
        for count in (40, 80):
            j = Junction(count, na=2e21, nd=7e20, srh=True)
            rows = sweep(j)
            p = next(r.point for r in rows if r.bias == .4)
            np.testing.assert_allclose((p.n-p.p)[[0,-1]], [-j.na, j.nd], rtol=1e-10)
            np.testing.assert_allclose((p.n*p.p)[[0,-1]], NI**2, rtol=1e-10)
            if count == 40:
                coarse = p.density
            else:
                self.assertAlmostEqual(coarse/p.density, 1., delta=.05)

    def test_retry_from_last_good_and_independent_arms(self):
        seen = []
        def limited(j, prev, bias, **kwargs):
            seen.append((prev.bias, bias))
            if bias == -.05 and prev.bias == 0.:
                raise ConvergenceError("forced")
            return solve_bias(j, prev, bias, **kwargs)
        with patch("device.pn_solver.solve_bias", side_effect=limited):
            rows = sweep(Junction(20))
        self.assertEqual(seen[:3], [(0., -.05), (0., -.025), (-.025, -.05)])
        self.assertIn((0., .05), seen)
        self.assertTrue(rows[1].auxiliary)
        self.assertIn("forced", str(rows[1].retries))
        self.assertIsNotNone(rows[-1].point)

    def test_failure_cannot_publish_a_fake_current(self):
        with patch("device.pn_solver.solve_bias", side_effect=ConvergenceError("forced")) as f:
            rows = sweep(Junction(20))
        self.assertTrue(all(s.point is None and s.message for s in rows[1:]))
        self.assertEqual(len(rows), 13)
        self.assertTrue(0 < f.call_count < 30)
        self.assertTrue(all(abs(c.args[2]) >= 1e-4 for c in f.call_args_list))
        for limit in (-1, True, 1.5):
            with self.assertRaises(ValueError):
                sweep(Junction(20), max_iterations=limit)

    def test_cli_output_and_failure(self):
        for limit in (0, 50):
            with tempfile.TemporaryDirectory() as dest:
                out = Path(dest)
                result = subprocess.run([sys.executable, "-B", "-W", "error", "-m", "examples.pn",
                                         dest, "--segments", "24", "--max-iterations", str(limit)],
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, int(not limit), result.stderr)
                doc = json.loads((out/"pn.json").read_text())
                self.assertEqual(doc["parameters"]["segments"], 24)
                with (out/"scan.csv").open() as f:
                    data = list(csv.DictReader(f))
                self.assertEqual(len([r for r in data if r["kind"]=="target"]), 13)
                if limit:
                    self.assertTrue((out/"iv.svg").is_file())
                    self.assertEqual(len((out/"vertices.csv").read_text().splitlines()), 25*len(data)+1)
                    self.assertEqual(len((out/"edges.csv").read_text().splitlines()), 24*len(data)+1)
                    self.assertTrue(all(r["current_A_m2"] for r in data))
                else:
                    self.assertTrue(all(not r["current_A_m2"] for r in data))
                    self.assertTrue(all(r["message"] for r in data))
                    self.assertNotIn("jn", doc["points"][0])
