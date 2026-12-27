"""One free drain, fixed gate and grounded S/B. SI units."""
import math
import unittest

from circuit import CircuitError
from device.nmos import NMOS
from device.nmos_dc import conductance
from examples.nmos_load import load_line, solve_load, tcad


class LoadTests(unittest.TestCase):
    def test_linear_current_and_exact_first_newton_step(self):
        # 20 kΩ feeding 5 kΩ gives 10 mV. Plain fixed-point iteration diverges.
        trace = solve_load(lambda v: (2e-4*v, 2e-4), 20e3)
        self.assertEqual(len(trace), 2)
        self.assertAlmostEqual(trace[0].load_voltage, .05)
        self.assertAlmostEqual(trace[0].update, .01)
        self.assertAlmostEqual(trace[-1].drain, .01)
        self.assertAlmostEqual(trace[-1].current, 2e-6)
        self.assertLess(abs(trace[-1].kcl), 1e-18)

    def test_signed_slope_and_independent_load_line(self):
        # A negative local slope can still give a unique stable load intersection.
        def current(v):
            return 1.5e-6 - 1.e-5*v
        trace = solve_load(lambda v: (current(v), -1e-5), 20e3, initial=.05)
        self.assertAlmostEqual(trace[-1].drain, .025)
        self.assertAlmostEqual(load_line(current, 20e3), .025)

    def test_safeguard_and_no_out_of_range_trials(self):
        def evaluate(v):
            self.assertTrue(0 <= v <= .05)
            return 1e-5*(1-math.exp(-v/.005)), .002*math.exp(-v/.005)
        trace = solve_load(evaluate, 20e3, initial=.05)
        self.assertEqual(trace[0].mode, "bisect")
        ref = load_line(lambda v: evaluate(v)[0], 20e3)
        self.assertAlmostEqual(trace[-1].drain, ref, delta=1e-11)
        self.assertLess(abs(trace[-1].kcl), 1e-16)

    def test_validation_failure_and_no_stale_return(self):
        for kwargs in (dict(initial=-.01), dict(initial=.051), dict(max_iterations=0)):
            with self.assertRaises(ValueError):
                solve_load(lambda v: (0., 0.), 1e3, **kwargs)
        for bad in (0., -1., math.inf):
            with self.assertRaises(ValueError):
                load_line(lambda v: 0., bad)
        for pair in ((math.nan, 0.), (0., math.inf)):
            with self.assertRaises(ValueError):
                solve_load(lambda v: pair, 1e3)
        with self.assertRaises(CircuitError):
            solve_load(lambda v: (v*v, 2*v), 1e3, max_iterations=1)
        with self.assertRaises(ValueError):
            load_line(lambda v: -1e-3, 1e3)

    def test_nearly_cancelled_load_slope_needs_small_voltage_correction(self):
        # The voltage residual is already below 1 pV at the wrong endpoint.
        def shallow(v):
            return (.05-v)+1e-11*(v-.025), -1.+1e-11
        answer = solve_load(shallow, 1.)
        self.assertAlmostEqual(answer[-1].drain, .025, delta=1e-6)

    def test_two_cycle_on_bracket_endpoints_forces_progress(self):
        # Vd + R*Id - VDD maps 0 and VDD onto each other under Newton.
        def curve(v):
            x = v/.05
            return .05*(3*x*x-2*x**3), 6*x*(1-x)
        trace = solve_load(curve, 1., max_iterations=5)
        self.assertAlmostEqual(trace[-1].drain, .025, delta=1e-12)

    def test_rounded_zero_residual_with_unresolved_tangent_is_not_a_solution(self):
        # At this cancellation level the circuit and device voltages can round
        # to the same number many mV away from the exact intersection.
        r = 20e3

        def evaluate(v):
            return (.05-v+2e-16*(v-.025))/r, (-1.+2e-16)/r

        with self.assertRaisesRegex(CircuitError, "slope"):
            solve_load(evaluate, r)

    def test_tcad_scaling_state_and_independent_reference(self):
        d = NMOS(.5, 1)
        eq = d.equilibrium(.9)
        width, r = 2e-6, 10e3
        trace = tcad(eq, width, r)
        last = trace[-1]
        self.assertGreater(last.drain, .01)
        self.assertLess(last.drain, .03)
        self.assertLess(abs(last.kcl), 1e-16)
        fresh = d.solve(eq, .9, last.drain)
        self.assertAlmostEqual(last.current, width*fresh.currents[0], delta=1e-16)
        self.assertAlmostEqual(last.gds, width*conductance(fresh)[0,0], delta=1e-13)
        ref = load_line(lambda v: width*d.solve(eq, .9, v).currents[0], r)
        self.assertAlmostEqual(last.drain, ref, delta=1e-11)
        self.assertEqual(eq.currents, (0.,)*4)
        with self.assertRaises(ValueError):
            tcad(eq, 0., r)
        with self.assertRaises(ValueError):
            tcad(fresh, width, r)

    def test_equilibrium_seed_resolves_high_load_from_supply(self):
        # The drain is only ~117 pV. Continuation from high bias can leave a
        # current error large enough to stall the 1 TΩ voltage check.
        d = NMOS(.5, 1)
        eq = d.equilibrium(1.2)
        trace = tcad(eq, 1e-6, 1e12, initial=.05, seed="equilibrium")
        self.assertAlmostEqual(trace[-1].current, 5e-14, delta=2e-22)
        self.assertLess(abs(trace[-1].kcl)*1e12, 1e-12)
        # The zero-bias slope is an independent small-signal check here.
        linear = .05/(1.+1e6*conductance(eq)[0, 0])
        self.assertAlmostEqual(trace[-1].drain, linear, delta=1e-17)
        with self.assertRaises(ValueError):
            tcad(eq, 1e-6, 20e3, seed="other")
