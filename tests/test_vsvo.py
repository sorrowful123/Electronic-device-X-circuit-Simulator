"""Accuracy, state isolation and cost of the adaptive circuit driver."""

import math
import unittest
from unittest.mock import patch

from scipy.sparse.linalg import spsolve

from circuit import (Capacitor, Circuit, CircuitError, CurrentSource, Diode,
                     Inductor, Resistor, VoltageSource)


def ladder(storage=Capacitor, drive=lambda t: t):
    # A unit RC or RL circuit. Both state variables solve y' = drive - y.
    return Circuit(VoltageSource("V", "in", "0", drive),
                   Resistor("R", "in", "out", 1.), storage("X", "out", "0", 1.))


class AdaptiveTests(unittest.TestCase):
    def test_roundoff_does_not_spend_an_extra_attempt(self):
        net = ladder(drive=0.)
        for start, count, h in [(0., 214, 1/214), (1., 10, 1e-6)]:
            stop = start + count*h
            with self.subTest(start=start):
                run = net.vsvo([start, stop], max_step=h, max_attempts=count)
                self.assertEqual(run.accepted, count)
                self.assertEqual(run.points[-1].time, stop)

    def test_restart_resolves_fast_charging_even_if_both_endpoint_estimates_agree(self):
        net = Circuit(VoltageSource("V", "in", "0", lambda t: float(t > .5)),
                      Resistor("R", "in", "out", 1000.), Capacitor("C", "out", "0", 1e-11))
        run = net.vsvo([0., .5, .50000001, .5000001, 1.], breakpoints=[.5])
        for p, tau in zip(run.points[2:4], (1, 10)):
            self.assertAlmostEqual(p.voltage["out"], 1.-math.exp(-tau), delta=5e-4)
        self.assertTrue(any(a.start == .5 and a.reason == "lte" for a in run.attempts))

    def test_probe_just_after_restart_uses_new_drive_and_preserves_state(self):
        edge = .1
        near = math.nextafter(edge, 1.)
        for kind in (Capacitor, Inductor):
            net = ladder(kind, drive=lambda t: t + (1. if t > edge else 0.))
            options = dict(breakpoints=[edge], max_step=.1, rtol=.1, atol_v=.1, atol_i=.1)
            baseline = net.vsvo([0., edge, 1.], **options)
            run = net.vsvo([0., edge, near, 1.], **options)
            self.assertEqual(run.attempts, baseline.attempts)
            probe = run.points[2]
            self.assertEqual(probe.time, near)
            self.assertEqual(probe.voltage["in"], 1.+near)
            self.assertLess(probe.kcl_error, 1e-11)
            self.assertLess(probe.voltage_error, 1e-11)
            def state(p):
                return p.voltage["out"] if kind is Capacitor else p.current["X"]

            self.assertAlmostEqual(state(probe), state(run.points[1]), places=13)
            self.assertAlmostEqual(probe.voltage["out"] + probe.current["X"], 1.+near)

    def test_min_step_reserves_a_feasible_tail_and_reports_impossible_edges(self):
        net = ladder(drive=0.)
        opts = dict(min_step=.3, max_step=.4)
        for stop in (1., 1.2, 1.5):
            run = net.vsvo([0., stop], **opts)
            self.assertEqual(run.attempts[-1].end, stop)
            self.assertTrue(all(.3-1e-14 <= a.step <= .4+1e-14 for a in run.attempts))
        for edge in (.2, .55, .95):
            with self.assertRaisesRegex(CircuitError, "min_step"):
                net.vsvo([0., 1.], breakpoints=[edge], **opts)

    def test_near_coincident_probes_and_exact_final_step(self):
        for h in (.1, .01):
            times = [k*h for k in range(11)]
            net = ladder()
            run = net.vsvo(times, max_step=h, rtol=.1, atol_v=.1)
            self.assertEqual(run.accepted, 10)
            self.assertEqual(run.attempts, net.vsvo([0.,10*h], max_step=h,
                                                     rtol=.1, atol_v=.1).attempts)
            self.assertEqual(times, [p.time for p in run.points])
            for p in run.points:
                self.assertEqual(p.voltage["in"], p.time)
                self.assertLess(p.kcl_error, 1e-11)

    def test_order_recovers_after_a_sharp_change(self):
        net = ladder(drive=lambda t: min(10*t, 1.) + (.5 if t > .45 else 0.))
        run = net.vsvo([0., 1.], max_step=.02)
        orders = [s.order for s in run.attempts if s.accepted]
        self.assertIn(1, orders[orders.index(2):])
        self.assertEqual(orders[-1], 2)

    def test_output_spacing_does_not_steer_history_or_hide_work(self):
        net = ladder()
        options = dict(first_step=.25, max_step=.25, rtol=1e-4)
        times = [k / 500 for k in range(501)]
        with patch("assembly.linear.spsolve", wraps=spsolve) as counter:
            run = net.vsvo(times, **options)
            self.assertEqual(run.linear_solves, counter.call_count)
        self.assertEqual(sum(p.linear_solves for p in run.points), run.linear_solves)
        coarse = net.vsvo([0., .5, 1.], **options)
        self.assertEqual(run.attempts, coarse.attempts)
        self.assertEqual(run.points[-1].voltage, coarse.points[-1].voltage)
        self.assertEqual(coarse.points, net.transient([0., .5, 1.], method="vsvo", **options))
        self.assertEqual(times, [p.time for p in run.points])
        self.assertLess(run.accepted, 500)
        self.assertGreater(run.rejected, 0)
        self.assertEqual(run.accepted + run.rejected, len(run.attempts))
        self.assertLess(max(abs(p.voltage["out"] - (p.time-1+math.exp(-p.time)))
                            for p in run.points), .002)

    def test_ramp_rc_rl_and_tolerances(self):
        for storage in (Capacitor, Inductor):
            net = ladder(storage)
            errors = []
            for tol in (1e-3, 1e-6):
                run = net.vsvo([0., 1.], rtol=tol, atol_v=tol/100, atol_i=tol/100,
                               max_step=.25)
                p = run.points[-1]
                y = p.voltage["out"] if storage is Capacitor else p.current["X"]
                errors.append(abs(y - math.exp(-1)))
                self.assertLess(p.kcl_error, 1e-10)
                self.assertEqual({s.order for s in run.attempts if s.accepted}, {1, 2})
            self.assertLess(errors[1], errors[0]/8)
            self.assertLess(errors[1], 5e-5)

    def test_rejected_trial_never_advances_or_overwrites_history(self):
        net = ladder()
        run = net.vsvo([0., 1.], max_step=.5, rtol=1e-5)
        start = 0.
        last_h = 0.
        times = [0.]
        self.assertFalse(run.attempts[0].accepted)
        for a in run.attempts:
            self.assertEqual(a.start, start)
            if a.accepted:
                self.assertLessEqual(a.error, 1.)
                if last_h:
                    self.assertLessEqual(a.step, 2.000001 * last_h)
                start, last_h = a.end, a.step
                times.append(start)
            else:
                self.assertGreater(a.error, 1.)
        self.assertEqual(start, 1.)
        self.assertGreater(max(s.step for s in run.attempts if s.accepted), 5*times[1])
        # Replay accepted trials only with the public fixed formulas.
        x, y, old = 0., 0., None
        for a in run.attempts:
            if not a.accepted:
                continue
            h = a.step
            w = h/(a.end-old) if a.order == 2 else 0.
            rate = (x-y)/(a.start-old) if w else 0.
            old, y, x = a.start, x, (a.end+(1+w)*x/h+w*rate)/(1+(1+w)/h)
        self.assertAlmostEqual(run.points[-1].voltage["out"], x, places=11)

    def test_breakpoint_lands_and_restarts_without_extra_samples(self):
        net = ladder(drive=lambda t: float(t > .37))
        run = net.vsvo([0., .2, .5, 1.], breakpoints=[.37], max_step=.1)
        accepted = [s for s in run.attempts if s.accepted]
        edge = next(k for k,s in enumerate(accepted) if s.end == .37)
        self.assertEqual(accepted[edge].order, 2)
        self.assertEqual(accepted[edge+1].order, 1)
        self.assertEqual(accepted[-1].order, 2)
        self.assertEqual([p.time for p in run.points], [0., .2, .5, 1.])
        self.assertAlmostEqual(run.points[-1].voltage["out"], 1-math.exp(-.63), delta=4e-4)

    def test_failures_are_bounded_and_not_silently_accepted(self):
        net = ladder()
        for opt in (dict(rtol=0.), dict(atol_v=math.nan), dict(atol_i=True),
                    dict(max_step=-.1), dict(first_step=math.inf), dict(min_step=-.1),
                    dict(min_step=.2, max_step=.1), dict(max_attempts=True),
                    dict(breakpoints=[.3,.1]), dict(breakpoints=[.3,.3]),
                    dict(breakpoints=[1.1])):
            with self.subTest(opt=opt), self.assertRaises((TypeError, ValueError)):
                net.vsvo([0.,1.], **opt)
        with self.assertRaisesRegex(CircuitError, "min_step"):
            net.vsvo([0.,1.], min_step=.1, max_step=.5, rtol=1e-10)
        with self.assertRaisesRegex(CircuitError, "max_attempts"):
            net.vsvo([0.,1.], max_attempts=2)
        with self.assertRaisesRegex(CircuitError, "time"):
            net.vsvo([1., math.nextafter(1., 2.)])
        with self.assertRaises((TypeError, ValueError)):
            net.transient([0.,1.], method="be", rtol=.01)

    def test_retry_newton_and_count_failures(self):
        net = Circuit(VoltageSource("V", "a", "0", lambda t: t),
                      Resistor("R", "a", "b", 100.), Diode("D", "b", "0"),
                      Capacitor("C", "b", "0", 1e-3))
        with patch("assembly.linear.spsolve", wraps=spsolve) as counter:
            run = net.vsvo([0., 1.], max_step=1., first_step=1., max_iterations=5)
        self.assertEqual(counter.call_count, run.linear_solves)
        self.assertTrue(any(s.reason == "newton" for s in run.attempts))
        self.assertLess(run.points[-1].kcl_error, 1e-10)
        self.assertTrue(.5 < run.points[-1].voltage["b"] < .7)

    def test_static_circuit_and_microcharge(self):
        static = Circuit(VoltageSource("V","a","0",lambda t: t*t), Resistor("R","a","0",1.))
        run = static.vsvo([0., .233, .8, 1.], max_step=.5)
        self.assertAlmostEqual(run.points[1].current["R"], .233**2)
        net = Circuit(CurrentSource("I", "0", "b", lambda t: 5e-13 if t else 0.),
                      Resistor("R","b","0",1e9), Capacitor("C","b","0",1e-10))
        end = net.transient([0.,1e-5], method="vsvo")[-1]
        self.assertAlmostEqual(end.voltage["b"], 49.9975e-9, delta=1e-13)


class AdaptiveExamples(unittest.TestCase):
    def test_rectifier_reference_and_diode_kcl(self):
        from examples.vsvo import rectifier_run, rectifier_errors
        errors = []
        for tol in (1e-4, 1e-5):
            run = rectifier_run(tol, cycles=2)
            self.assertEqual(len(run.points), 401)
            self.assertGreater(run.rejected, 0)
            self.assertLess(run.kcl_error, 1e-10)
            for p in run.points:
                i = p.current
                self.assertAlmostEqual(i["D1"], i["R2"] + i["C1"], delta=1e-10)
            dv, di = rectifier_errors(run)
            errors.append(dv)
            self.assertLess(di, 1e-4)
        self.assertLess(errors[1], .001)
        self.assertLess(errors[1], errors[0])

    def test_lc_oscillation(self):
        from examples.vsvo import tank_run
        from examples.transient_methods import lc_metrics
        run = tank_run(1e-5)
        m = lc_metrics(run.points)
        self.assertEqual(len(run.points), 441)
        self.assertAlmostEqual(m["energy"], 1., delta=.01)
        self.assertLess(abs(m["lag"]), 3.)
