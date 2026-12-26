"""Extended check of the offline JavaScript solver against 224 Python points."""

import unittest

import numpy as np

from examples.mos2d import _device
from tests.test_mos_live import reference_grid, run


class Comparison(unittest.TestCase):
    def test_all_controls(self):
        differences = []
        for s in (4, 6, 8, 12):
            for offset, length in enumerate((2, 1, .75, .5)):
                x, y, mesh = reference_grid(s, length)
                device = _device(mesh, len(x), offset*s)
                self.assertAlmostEqual(device.gate_length*1e6, length, places=12)
                records = run(f"const d=build({s},{length});" + """
                  const mV=d.s===6 ? Array.from({length:35},(_,j)=>50*j-500) :
                                     [-500,0,1,675,900,1100,1200];
                  console.log(JSON.stringify(mV.map(v=>{
                    const p=solve(d,v/1000);
                    return [v/1000,p.charge,p.cap,p.frames.at(-1).v[d.center]];
                  })));
                """)
                for bias, charge, cap, center in records:
                    ref = device.solve(bias)
                    mid = ref.psi.reshape(len(y), len(x))[s//2, len(x)//2]
                    differences.append([abs(charge-ref.charge), abs(cap/ref.capacitance-1),
                                        abs(center-mid)])
        self.assertEqual(len(differences), 224)
        errors = np.max(differences, axis=0)
        print("max |ΔQ| (C/m), relative C difference, |Δψ_center| (V)", errors)
        self.assertTrue((errors < [1e-18, 1e-8, 1e-9]).all())


if __name__ == "__main__":
    unittest.main()
