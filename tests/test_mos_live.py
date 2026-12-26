"""Run the exact standalone JavaScript kernel and compare to the Python Box model."""

import json
import shutil
import subprocess
import unittest

import numpy as np

from examples.mos2d import stack, _device
from examples.mos_live import page
from device.plane import Mesh2D


def reference_grid(s, length):
    x, y, line, mesh = stack(s)
    if length == .75:
        # Reflect each adjacent interval to cluster its vertices at the tip.
        for start in (5*s, 6*s):
            part = x[start:start+s+1]
            part[1:-1] = part[0]+part[-1]-part[-2:0:-1]
        x[:4*s] = -x[:4*s:-1]
        mesh = Mesh2D.rectangles(x, y, [[r]*(len(x)-1) for r in line.mesh.regions])
    return x, y, mesh


def run(js):
    html = page()
    source = html.split('<script id="core">')[1].split('</script>')[0]
    result = subprocess.run(["node"], input=source+"\n"+js, text=True,
                            capture_output=True, timeout=60)
    if result.returncode:
        raise AssertionError(result.stderr)
    return json.loads(result.stdout)


@unittest.skipUnless(shutil.which("node"), "requires Node.js for offline JS verification")
class LiveSolverTests(unittest.TestCase):
    def test_field_charge_and_derivative(self):
        for s, length, margin in [(4, 2, 0), (6, 1, 6), (8, .75, 16), (12, .5, 36)]:
            x, y, mesh = reference_grid(s, length)
            device = _device(mesh, len(x), margin)
            results = run(f"const mesh = build({s},{length});" + """
                console.log(JSON.stringify([-.5,0,.003,.693,.9,1.2].map(gate=>{
                    const p=solve(mesh,gate);
                    return [gate,Array.from(p.frames.at(-1).v),p.charge,p.cap,p.body,p.back,
                            p.frames.map(f=>[f.err,f.update,f.alpha])];
                })));
            """)
            for v, psi, charge, cap, body, back, trace in results:
                with self.subTest(s=s, v=v):
                    ref = device.solve(v)
                    np.testing.assert_allclose(psi, ref.psi, rtol=0, atol=1e-9)
                    self.assertAlmostEqual(cap/ref.capacitance, 1., delta=1e-8)
                    for a, b in [(charge, ref.charge), (body, ref.silicon_charge),
                                 (back, ref.back_charge)]:
                        self.assertAlmostEqual(a, b, delta=1e-18)
                    self.assertLess(abs(charge+body+back), 1e-18)
                    self.assertLessEqual(trace[-1][0], 1e-10)
                    self.assertLessEqual(trace[-1][1], 1e-8)
                    for a, b in zip(trace, trace[1:]):
                        self.assertTrue(0 < b[2] <= 1)
                        self.assertLessEqual(b[0], max(a[0], 1e-10))

    def test_short_gate_resolves_both_sides_of_its_tips(self):
        levels = run("""
          console.log(JSON.stringify([6,12].map(s=>{
            const d=build(s,.75), i=d.margin;
            return [d.x[i]-d.x[i-1],d.x[i+1]-d.x[i],solve(d,.9).cap/d.width];
          })));
        """)
        for left, right, cap in levels:
            self.assertLess(max(left, right), 2.3e-9)
        self.assertLess(abs(levels[0][2]/levels[1][2]-1), .002)

    def test_gate_sensitivity_and_charge_check(self):
        cases = run("""
          const d=build(6,.5);
          console.log(JSON.stringify([-.35,0,.917,1.2].map(v=>{
            const p=solve(d,v), check=verify(d,v);
            return [p.cap,check,p.slope[d.center],
                    (solve(d,v+1e-5).frames.at(-1).v[d.center]-
                     solve(d,v-1e-5).frames.at(-1).v[d.center])/2e-5];
          })));
        """)
        for cap, check, slope, diff in cases:
            self.assertAlmostEqual(cap/check, 1., delta=1e-6)
            self.assertAlmostEqual(slope, diff, delta=1e-6)

    def test_invalid_parameters_and_unconverged_trials(self):
        outcomes = run("""
          console.log(JSON.stringify([()=>build(3,.5),()=>build(6,.2),()=>solve(build(4,1),NaN),
              ()=>solve(build(4,1),.9,0)].map(f=>{
            try {f();return false;} catch {return true;}
          })));
        """)
        self.assertEqual(outcomes, [True]*4)

    def test_replay_contains_actual_backtracking(self):
        frames = run("""
          const p=solve(build(6,.5),1.1);
          console.log(JSON.stringify(p.frames.map(({err,alpha,trials})=>[err,alpha,trials])));
        """)
        self.assertTrue(any(0 < alpha < 1 for _,alpha,_ in frames))
        for (_, alpha, trials), (before, _, _) in zip(frames[1:], frames):
            self.assertEqual(alpha, 2**(1-len(trials)))
            self.assertTrue(all(e >= before for e in trials[:-1]))
            self.assertLessEqual(trials[-1], max(before, 1e-10))
