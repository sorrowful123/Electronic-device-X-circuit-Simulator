"""Mirror-charge checks at fixed physical coordinates, lengths in μm."""

import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from scipy.constants import epsilon_0

from examples import image_plane as bench


class ImagePlaneTests(unittest.TestCase):
    def test_circle_and_ground_are_equipotentials(self):
        theta = np.arange(80) * (math.pi / 40)
        phi = bench.potential(0.75*np.cos(theta), 1.25+0.75*np.sin(theta))
        np.testing.assert_allclose(phi, 1., rtol=0, atol=1e-14)
        np.testing.assert_array_equal(bench.potential(np.arange(-4, 5), 0.), 0.)
        self.assertAlmostEqual(bench.potential(0., 4.), math.log(5/3)/math.log(3))
        self.assertAlmostEqual(bench.C_INF * 1e12, 197.492, delta=0.001)
        self.assertAlmostEqual(bench.E_INF, -32 / (15*math.log(3)), delta=1e-12)

    def test_fixed_frame_solves_different_interior_problems(self):
        case = bench.compare(8)
        line, wire = case.line, case.wire
        # Vertex (0, 1) carries all λ. The four fluxes around it must sum to λ.
        i, j = 32, 8
        u = line.phi
        around = u[j-1, i]+u[j+1, i]+u[j, i-1]+u[j, i+1]
        self.assertAlmostEqual(3.9*epsilon_0*(4*u[j,i]-around)*1e12, 197.492, delta=0.001)
        self.assertGreater(u[j,i], 1)
        self.assertEqual(wire.phi[j,i], 1.)
        self.assertAlmostEqual(wire.charge * 1e12, 185.588, delta=0.001)
        for result in (line, wire):
            self.assertEqual(result.phi.shape, (33, 65))
            np.testing.assert_array_equal(result.phi[0], 0.)
            self.assertAlmostEqual(result.phi[-1, i], math.log(5/3)/math.log(3))
            self.assertAlmostEqual(result.phi[8, 0], math.log(20/16)/(2*math.log(3)))
            np.testing.assert_allclose(result.phi, result.phi[:, ::-1], atol=1e-12)
            self.assertLess(result.residual, 1e-22)
            self.assertLess(result.balance, 1e-21)
            self.assertAlmostEqual(result.field, (result.phi[1,i]-result.phi[3,i]) / 0.25)

    def test_refinement_measures_exterior_and_gap_field(self):
        coarse, fine = bench.compare(8), bench.compare(16)
        # Same exterior as the pilot run. Including the singularity breaks this bound.
        self.assertAlmostEqual(coarse.line.error, 0.005098118, delta=1e-8)
        self.assertAlmostEqual(fine.line.error, 0.001096461, delta=1e-8)
        self.assertLess(fine.wire.error, coarse.wire.error)
        self.assertLess(abs(fine.wire.charge-bench.C_INF), abs(coarse.wire.charge-bench.C_INF))
        self.assertLess(abs(fine.line.field-bench.E_INF), abs(coarse.line.field-bench.E_INF))
        # Independent five-point Kronecker-sum solution. The staircase shifts the
        # local field non-monotonically, even as the charge estimate improves.
        self.assertAlmostEqual(coarse.wire.field, -1.86600619719, delta=1e-9)
        self.assertAlmostEqual(fine.wire.field, -1.83738429152, delta=1e-9)

    def test_moving_frame_preserves_core_and_changes_only_outer_voltage(self):
        small = bench.compare(8, radii=5)
        large = bench.compare(8, radii=100)
        for case, length in ((small, 3.75), (large, 75.)):
            core = np.arange(25)/8
            np.testing.assert_array_equal(case.x[np.abs(case.x) <= 3], np.arange(-24,25)/8)
            np.testing.assert_array_equal(case.y[:25], core)
            np.testing.assert_array_equal(case.x[[0,-1]], [-length, length])
            self.assertEqual(case.y[-1], length)
            self.assertLess(len(case.y), 100)
            dy = np.diff(case.y)
            self.assertLessEqual(np.max(dy[1:]/dy[:-1]), 1.11)
            for reference, grounded in ((case.line, case.ground_line), (case.wire, case.ground_wire)):
                np.testing.assert_array_equal(grounded.phi[[0, -1], :], 0.)
                np.testing.assert_array_equal(grounded.phi[:, [0, -1]], 0.)
                self.assertGreater(reference.phi[-1, len(case.x)//2], 0.)
                self.assertEqual(reference.phi.shape, grounded.phi.shape)
                self.assertLess(grounded.balance, 1e-21)
                self.assertLess(grounded.residual, 1e-22)
            self.assertEqual(case.ground_line.charge, case.line.charge)
            self.assertEqual(case.ground_wire.phi[10, len(case.x)//2], 1.)
            self.assertGreater(case.ground_wire.charge, case.wire.charge)
        self.assertGreater((small.ground_wire.charge-small.wire.charge)/bench.C_INF, 0.05)
        self.assertLess((large.ground_wire.charge-large.wire.charge)/bench.C_INF, 0.001)
        self.assertLess(abs(large.ground_line.field-large.line.field), 0.001)
        self.assertLess(abs(large.ground_wire.field-large.wire.field), 0.001)

    def test_reject_grids_missing_the_probe_or_cutting_into_the_core(self):
        for n, radii in ((3, None), (0, 5), (8, 3), (8, -5), (8, math.inf)):
            with self.subTest(n=n, radii=radii), self.assertRaises(ValueError):
                bench.compare(n, radii=radii)

    def test_summary_keeps_the_matched_control_and_fixed_window(self):
        case = bench.compare(8, radii=10)
        row = bench.summarize(case)
        self.assertEqual(row["length"], 7.5)
        self.assertEqual(row["step"], 0.125)
        self.assertEqual(row["nx"], len(case.x)-1)
        self.assertNotEqual(row["wire"]["charge"], row["ground_wire"]["charge"])
        self.assertAlmostEqual(row["ground_wire"]["charge"]*1e12, case.ground_wire.charge*1e12)
        self.assertEqual(row["line"]["field"], case.line.field)
        # Display data is cropped in physical space and quantized in units of 0.1 mV.
        u = np.array(row["ground_line"]["map"])/10000
        self.assertEqual(u.shape, (25, 49))
        center = len(case.x)//2
        np.testing.assert_allclose(u, case.ground_line.phi[:25,center-24:center+25], atol=5e-5)
        x, y = np.meshgrid(np.arange(-24,25)/8, np.arange(25)/8)
        outside = x*x+(y-1.25)**2 >= 0.75**2
        ref = np.log((x[outside]**2+(y[outside]+1)**2) / (x[outside]**2+(y[outside]-1)**2))
        self.assertAlmostEqual(row["ground_line"]["error"],
                               np.max(abs(u[outside]-ref/(2*math.log(3)))), delta=5e-5)

    def test_report_and_console_distinguish_frame_shift_from_total_error(self):
        rows = [bench.summarize(bench.compare(8)), bench.summarize(bench.compare(8, radii=5))]
        table = bench.table(rows)
        wire = rows[1]["ground_wire"]["charge"]
        relative = (wire / bench.C_INF - 1)*100
        shift = (wire-rows[1]["wire"]["charge"])/bench.C_INF*100
        self.assertIn(f"{relative:+.4f}%", table)
        self.assertIn(f"{shift:+.4f}%", table)
        page = bench.report(rows)
        payload, _ = json.JSONDecoder().raw_decode(page.split("const data=")[1])
        self.assertEqual(payload["rows"], rows)
        self.assertAlmostEqual(payload["cap"]*1e12, 197.492, delta=0.001)
        self.assertAlmostEqual(payload["field"], -1.94184368)

    def test_cli_rejects_non_html_without_overwriting(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"input.json"
            path.write_text("keep", encoding="utf-8")
            proc = subprocess.run([sys.executable, "-B", "-m", "examples.image_plane",
                                   "--report", str(path)], capture_output=True)
            self.assertEqual(proc.returncode, 2)
            self.assertEqual(path.read_text(encoding="utf-8"), "keep")
