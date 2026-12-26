"""Checks against bulk neutrality, the first integral and Gauss's law."""

import unittest

from device.mos import reference


class ReferenceTests(unittest.TestCase):
    def test_flatband_and_tiny_gate(self):
        flat = reference(0.)
        self.assertEqual((flat.surface, flat.charge), (0., 0.))
        self.assertAlmostEqual(flat.capacitance, .0018537146, places=10)
        for gate in (-1e-10, 1e-10):
            point = reference(gate)
            self.assertGreater(point.charge*gate, 0.)
            self.assertAlmostEqual(point.charge/gate, flat.capacitance, delta=1e-11)
            self.assertAlmostEqual(point.capacitance, flat.capacitance, delta=1e-11)

    def test_accumulation_depletion_and_inversion(self):
        acc, dep, inv = map(reference, (-.5, .5, 1.2))
        self.assertLess(acc.charge, 0.)
        self.assertLess(-.5, acc.surface)
        self.assertLess(acc.surface, 0.)
        self.assertLess(dep.capacitance, reference(0.).capacitance)
        self.assertGreater(acc.capacitance, dep.capacitance)
        self.assertGreater(inv.capacitance, dep.capacitance)
        # At twice the Fermi potential the mobile populations swap.
        threshold = reference(.7848253632)
        self.assertAlmostEqual(threshold.surface, .714317152, places=8)
        self.assertAlmostEqual(threshold.charge, .0004869484972, places=12)

    def test_invalid_gate(self):
        for gate in (True, "0", float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                reference(gate)
