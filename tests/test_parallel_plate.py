"""Two-layer electrostatic benchmark, including the Device Lab file contract."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from scipy.constants import epsilon_0

from examples.parallel_plate import DEFAULT_MESH, assemble, read_plate, report, solve


class ParallelPlateTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(DEFAULT_MESH.read_text(encoding="utf-8"))

    def test_signed_sheets_and_electrode_balance(self):
        for sigma in (0.0, 2e-5, -2e-5, 1e-4):
            with self.subTest(sigma=sigma):
                self.data["boundaries"][2]["value"] = sigma
                plate = read_plate(self.data)
                result = solve(plate)
                # D1*d1/eps1 + (D1+sigma)*d2/eps2 = V0-V1.
                a = 1e-6 / (3.9 * epsilon_0)
                b = 1e-6 / (7.5 * epsilon_0)
                d1 = (-1 - sigma*b) / (a+b)
                self.assertEqual(result.phi.shape, (17, 25))
                np.testing.assert_allclose(result.phi[8], -d1*a, atol=1e-12, rtol=0)
                np.testing.assert_allclose(result.displacement[:8], d1, atol=1e-15, rtol=0)
                np.testing.assert_allclose(result.displacement[8:], d1+sigma, atol=1e-15, rtol=0)
                np.testing.assert_allclose(result.charges, [3e-6*d1, -3e-6*(d1+sigma)],
                                           atol=1e-21, rtol=0)
                self.assertLess(result.errors["balance"], 1e-21)
                self.assertLess(result.errors["jump"], 1e-15)
                self.assertLess(result.errors["tangent"], 1e-6)

    def test_nonuniform_grid_with_five_nm_layer_and_no_sheet(self):
        self.data["boundaries"].pop()
        self.data["x"][1] = 0.02
        self.data["y"] = [-0.005, -0.001] + list(np.linspace(0.0, 1.0, 15))
        self.data["cells"] = [self.data["cells"][0]]*2 + [self.data["cells"][-1]]*14
        self.data["boundaries"][0]["points"] = [[0, -0.005], [3, -0.005]]
        result = solve(read_plate(self.data))
        self.assertAlmostEqual(result.phi[2, 0], (0.005/3.9)/(0.005/3.9+1/7.5), delta=1e-12)
        self.assertLess(result.errors["potential"], 1e-11)
        self.assertLess(result.errors["jump"], 1e-14)

    def test_common_bias_does_not_create_a_field_in_thin_layer(self):
        self.data["y"] = [-0.005, -0.004, -0.003, -0.002, -0.001] + self.data["y"][8:]
        self.data["cells"] = self.data["cells"][3:]
        lo, hi, sheet = self.data["boundaries"]
        lo["points"] = [[0,-0.005], [3,-0.005]]
        hi["grid"]["index"] = 13
        sheet["grid"]["index"] = 5
        lo["value"] = hi["value"] = 10
        sheet["value"] = 0
        result = solve(read_plate(self.data))
        np.testing.assert_array_equal(result.phi, 10)
        np.testing.assert_array_equal(result.field, 0)
        self.assertEqual(result.charges, (0, 0))
        hi["value"] = 11
        biased = solve(read_plate(self.data))
        lo["value"], hi["value"] = 0, 1
        reference = solve(read_plate(self.data))
        np.testing.assert_allclose(biased.field, reference.field, rtol=1e-12)
        np.testing.assert_allclose(biased.phi, reference.phi+10, rtol=1e-12)

    def test_vertical_and_reversed_lines(self):
        original = solve(read_plate(self.data))
        self.data["x"], self.data["y"] = self.data["y"], self.data["x"]
        self.data["cells"] = np.transpose(self.data["cells"]).tolist()
        for edge in self.data["boundaries"]:
            edge["grid"]["axis"] = "x"
            edge["points"] = [[y, x] for x, y in reversed(edge["points"])]
        self.data["boundaries"].reverse()
        plate = read_plate(self.data)
        self.assertEqual(plate.axis, "x")
        rotated = solve(plate)
        np.testing.assert_allclose(rotated.phi, original.phi, atol=1e-14, rtol=0)
        output = report(plate, rotated).split("const data=")[1]
        payload, _ = json.JSONDecoder().raw_decode(output)
        self.assertEqual((payload["nx"], payload["ny"]), (16, 24))

    def test_box_couples_both_axes_and_integrates_half_width_endpoints(self):
        self.data["x"][1] = 0.025
        plate = read_plate(self.data)
        matrix, rhs = assemble(plate)
        self.assertEqual(matrix.shape, (425, 425))
        expected = -epsilon_0*3.9
        self.assertAlmostEqual(matrix[25, 26], expected*0.125/0.025, delta=1e-24)
        self.assertAlmostEqual(matrix[25, 50], expected*0.025/(2*0.125), delta=1e-24)
        np.testing.assert_allclose(matrix @ np.ones(425), 0, atol=1e-24)
        self.assertEqual((matrix-matrix.T).nnz, 0)
        self.assertAlmostEqual(rhs[8*25], 2e-5*0.025e-6/2, delta=1e-25)
        self.assertAlmostEqual(rhs.sum(), 2e-5*3e-6, delta=1e-24)

    def test_reject_incompatible_geometry_or_units(self):
        for key, value in (("unit","m"), ("curved",True), ("sampled",True),
                           ("order","top down"), ("source",{"kind":"gaussian","amp":0.5}),
                           ("cells",[[0]]), ("x",[0,0]), ("regions",{})):
            with self.subTest(key=key), self.assertRaises(ValueError):
                read_plate({**self.data, key:value})
        for bad in (False, 0, 4, 3.1, 5):
            with self.subTest(cell=bad), self.assertRaises(ValueError):
                self.data["cells"][0][0] = bad
                read_plate(self.data)
        self.data["cells"][0][0] = 3
        self.data["regions"]["3"]["material"] = "Cu"
        with self.assertRaises(ValueError):
            read_plate(self.data)

    def test_reject_inconsistent_or_missing_conditions(self):
        lo, hi, sheet = self.data["boundaries"]
        for patch in ({"grid":None}, {"unit":"C/m³"}, {"value":float("inf")}, {"value":True},
                      {"points":[[0,0],[2,0]]}, {"kind":"potential"},
                      {"points":[[False,0],[3,0]]},
                      {"grid":{**sheet["grid"],"first":1}}, {"grid":{**sheet["grid"],"index":2}}):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                read_plate({**self.data, "boundaries":[lo,hi,{**sheet, **patch}]})
        for edges in ([hi, sheet], [lo,lo,hi], [lo,hi,sheet,sheet]):
            with self.assertRaises(ValueError):
                read_plate({**self.data, "boundaries":edges})

    def test_cli_writes_report_and_refuses_bad_input(self):
        with tempfile.TemporaryDirectory() as name:
            report = Path(name, "check.html")
            cmd = [sys.executable, "-B", "-W", "error", "-m", "examples.parallel_plate",
                   "--report", str(report)]
            run = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertIn("0.856037 V", run.stdout)
            html = report.read_text(encoding="utf-8")
            self.assertIn("Si₃N₄", html)
            self.assertNotIn("__PLATE_DATA__", html)
            bad = Path(name, "bad.json")
            bad.write_text("{}", encoding="utf-8")
            run = subprocess.run(cmd + [str(bad)], capture_output=True, text=True)
            self.assertNotEqual(run.returncode, 0)
            self.assertNotIn("Traceback", run.stderr)
            self.assertEqual(html, report.read_text(encoding="utf-8"))
