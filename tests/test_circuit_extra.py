import unittest

from circuit import (Amplifier, Circuit, CircuitError, Inductor, Resistor,
                     VoltageSource)


class AdditionalBranches(unittest.TestCase):
    def test_rl_current_history_and_dc_short(self):
        net = Circuit(VoltageSource("V", "a", "0", lambda t: float(t > 0)),
                      Resistor("R", "a", "b", 1.), Inductor("L", "b", "0", 1.))
        p = net.dc_sweep("V", [3])[0]
        self.assertAlmostEqual(p.current["L"], 3.)
        self.assertAlmostEqual(p.voltage["b"], 0.)
        _, p, q = net.transient([0, 1, 3])
        self.assertAlmostEqual(p.current["L"], .5)
        self.assertAlmostEqual(q.current["L"], 5/6)
        self.assertAlmostEqual(q.voltage["b"], 1/6)

    def test_inductor_dc_loop_detected(self):
        with self.assertRaises(CircuitError):
            Circuit(Inductor("L", "a", "0", .1), VoltageSource("V", "a", "0", 2)).dc()
        with self.assertRaises(ValueError):
            Inductor("L", "a", "0", -1)

    def test_gain_and_isolated_inputs(self):
        net = Circuit(Amplifier("A", "out", "0", "p", "n", 2.5),
                      VoltageSource("Vp", "p", "0", 1.), VoltageSource("Vn", "n", "0", .8),
                      Resistor("R", "out", "0", 1e3))
        p = net.dc()
        self.assertAlmostEqual(p.voltage["out"], .5)
        self.assertAlmostEqual(p.current["A"], -.0005)
        self.assertEqual(p.current["Vp"], 0.)
        self.assertEqual(p.current["Vn"], 0.)

    def test_voltage_follower_and_invalid_controls(self):
        net = Circuit(VoltageSource("V", "a", "0", 1.),
                      Amplifier("A", "b", "0", "a", "b", 99.))
        self.assertAlmostEqual(net.dc().voltage["b"], .99)
        with self.assertRaises(CircuitError):
            Circuit(Amplifier("A", "out", "0", "float", "0", 10.)).dc()
        with self.assertRaises(ValueError):
            Amplifier("A", "out", "0", "", "0", 10.)
