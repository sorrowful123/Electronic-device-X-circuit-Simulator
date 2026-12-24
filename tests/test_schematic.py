from copy import deepcopy
import math
import unittest

from gui.schematic import solve_schematic


def part(name, value=None, **kw):
    return dict(id=name, type=name[0], value=value, **kw)


def divider():
    body = dict(parts=[part("P1", pin="IN"), part("P2", pin="REF"), part("P3", pin="OUT"),
                       part("R1", 1e3), part("R2", 1e3)],
                wires=[["P1:0", "R1:0"], ["R1:1", "R2:0"], ["P3:0", "R1:1"],
                       ["R2:1", "P2:0"]])
    model = dict(id="M1", label="分壓", source="sub", ref="", pins=["IN", "REF", "OUT"], body=body)
    return dict(version=1, parts=[part("V1", 1.), part("G1"), part("X1", model="M1"),
                                  part("X2", model="M1"), part("R1", 1e3)],
                wires=[["V1:0", "X1:0"], ["X1:1", "G1:0"], ["V1:1", "G1:0"],
                       ["X1:2", "X2:0"], ["X2:1", "G1:0"], ["X2:2", "R1:0"], ["R1:1", "G1:0"]],
                models=[model], analysis=dict(mode="dc"))


class SchematicTests(unittest.TestCase):
    def test_vsvo_user_cap_cannot_skip_entire_sine_cycles(self):
        case = dict(version=1, models=[], analysis=dict(mode="tran", method="vsvo",
                    stop=.04, step=.001, max_step=.02),
                    parts=[part("V1", 1., wave="sin", frequency=50, offset=0.),
                           part("R1", 1000.), part("C1", 1e-5), part("G1")],
                    wires=[["V1:0", "R1:0"], ["R1:1", "C1:0"],
                           ["V1:1", "G1:0"], ["C1:1", "G1:0"]])
        result = solve_schematic(case)
        out = result["nodes"]["C1:0"]
        # After two periods, omega*RC = pi and t/RC = 4.
        exact = -math.pi * (1. - math.exp(-4)) / (1. + math.pi**2)
        self.assertAlmostEqual(result["voltage"][out][-1], exact, delta=.001)
        self.assertAlmostEqual(result["vsvo"]["max_step"], 1/1200)

    def test_vsvo_api_time_grid_attempts_and_limits(self):
        case = divider()
        case["parts"][0].update(wave="sin", frequency=1000., offset=.1)
        case["analysis"] = dict(mode="tran", method="vsvo", stop=.002, step=.0002)
        data = solve_schematic(case)
        self.assertEqual(len(data["time"]), 11)
        history = data["vsvo"]
        self.assertAlmostEqual(history["max_step"], min(.002/128, 1/24000))
        self.assertEqual(len(history["attempts"]), 128)
        self.assertEqual(data["linear_solves"], sum(a["linear_solves"] for a in history["attempts"])
                         + history["output_solves"])
        for invalid in (0, True, "1e-5", 1e-16, float("inf")):
            case["analysis"]["rtol"] = invalid
            with self.subTest(rtol=invalid), self.assertRaises(ValueError):
                solve_schematic(case)
        case["analysis"].update(rtol=1e-5, max_step=1e-25)
        with self.assertRaisesRegex(ValueError, "步"):
            solve_schematic(case)

    def test_analysis_method_controls_the_actual_waveform(self):
        case = dict(version=1, models=[], analysis=dict(mode="tran", stop=.002, step=.001),
                    parts=[part("V1", 1., wave="sin", frequency=250, offset=0.),
                           part("R1", 1000.), part("C1", 1e-6), part("G1")],
                    wires=[["V1:0", "R1:0"], ["R1:1", "C1:0"],
                           ["V1:1", "G1:0"], ["C1:1", "G1:0"]])
        legacy = solve_schematic(case)
        out = legacy["nodes"]["C1:0"]
        self.assertAlmostEqual(legacy["voltage"][out][-1], .25)
        for method, expected in (("be", .25), ("trap", 4/9), ("bdf2", .4)):
            case["analysis"]["method"] = method
            result = solve_schematic(case)
            self.assertAlmostEqual(result["voltage"][out][-1], expected)
            self.assertEqual(result["linear_solves"], 5)
        case["analysis"]["method"] = "sdirk2"
        self.assertEqual(solve_schematic(case)["linear_solves"], 9)
        for invalid in (None, [], "bogus"):
            case["analysis"]["method"] = invalid
            with self.assertRaises(ValueError):
                solve_schematic(case)

    def test_hidden_nodes_and_shared_ground_do_not_mix_instances(self):
        case = divider()
        body = case["models"][0]["body"]
        body["parts"] = [part("P1", pin="IN"), part("G1"), part("R1",1000.), part("R2",1000.)]
        body["wires"] = [["P1:0","R1:0"],["R1:1","R2:0"],["R2:1","G1:0"]]
        case["models"][0]["pins"] = ["IN"]
        case["parts"][-1] = part("V2",2.)
        case["wires"] = [["V1:0","X1:0"],["V2:0","X2:0"],["V1:1","G1:0"],["V2:1","G1:0"]]
        result = solve_schematic(case)
        self.assertAlmostEqual(result["current"]["X1/R2"][0], .0005)
        self.assertAlmostEqual(result["current"]["X2/R2"][0], .001)

    def test_isolated_wiring_has_no_computable_voltage(self):
        for nested in (False, True):
            case = divider()
            g = case["models"][0]["body"] if nested else case
            g["parts"].extend([part("J1"), part("J2")])
            g["wires"].append(["J1:0", "J2:0"])
            with self.subTest(nested=nested), self.assertRaises(ValueError):
                solve_schematic(case)
        with self.assertRaises(ValueError):
            solve_schematic(dict(divider(), version=True))

    def test_reused_subcircuits_have_independent_nodes(self):
        case = divider()
        case["parts"][-1] = part("C1", 1e-6)
        case["wires"][-2][1], case["wires"][-1][0] = "C1:0", "C1:1"
        # Add a buffer so the second divider does not load the first.
        case["parts"].append(part("A1", 1.))
        case["wires"][3][1] = "A1:0"
        case["wires"].extend([["A1:1", "G1:0"], ["A1:2", "X2:0"]])
        result = solve_schematic(case)
        self.assertAlmostEqual(result["voltage"][result["nodes"]["X1:2"]][0], .5)
        self.assertAlmostEqual(result["voltage"][result["nodes"]["X2:2"]][0], .25)
        self.assertAlmostEqual(result["current"]["X1/R1"][0], 5e-4)
        self.assertAlmostEqual(result["current"]["X2/R1"][0], 2.5e-4)

    def test_external_model_and_bad_connectivity_never_silently_solve(self):
        case = divider()
        case["models"][0].update(source="nn", ref="network/test")
        with self.assertRaisesRegex(ValueError, "X1"):
            solve_schematic(case)
        for bad in ("missing:0", "R1:2", None):
            case = divider()
            case["wires"][0][0] = bad
            with self.assertRaises(ValueError):
                solve_schematic(case)
        case = divider()
        case["wires"].pop()
        with self.assertRaises(ValueError):
            solve_schematic(case)
        case = divider()
        case["models"][0]["body"]["parts"].append(part("X3", model="M1"))
        with self.assertRaises(ValueError):
            solve_schematic(case)

    def test_waveform_and_timing_limits(self):
        case = divider()
        case["analysis"] = dict(mode="tran", stop=.01, step=.001)
        case["parts"][0].update(wave="sin", frequency=50, offset=.2)
        result = solve_schematic(case)
        self.assertEqual(len(result["time"]), 11)
        self.assertAlmostEqual(result["voltage"][result["nodes"]["V1:0"]][5], 1.2)
        for invalid in [0., True, float("nan"), 1e-12]:
            bad = deepcopy(case)
            bad["analysis"]["step"] = invalid
            with self.assertRaises(ValueError):
                solve_schematic(bad)
        for invalid in (None, 4, {"version":1}, {"parts":[None]}):
            with self.assertRaises(ValueError):
                solve_schematic(invalid)
