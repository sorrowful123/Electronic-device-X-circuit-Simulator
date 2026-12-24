"""Slow integration check. Run python3 -m tests.pn_convergence [new_directory]."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from xml.etree import ElementTree

OUTPUT = None


class PNConvergence(unittest.TestCase):
    def test_both_bias_arms_with_and_without_srh(self):
        if OUTPUT is None:
            tmp = tempfile.TemporaryDirectory()
            self.addCleanup(tmp.cleanup)
            folder = Path(tmp.name)
        else:
            folder = OUTPUT
            folder.mkdir(parents=True, exist_ok=False)
        for mode in ("off", "on"):
            for count in (200, 400, 800):
                dest = folder/f"{count}-{mode}"
                cmd = [sys.executable, "-B", "-W", "error", "-m", "examples.pn",
                       str(dest), "--segments", str(count)]
                if mode == "on":
                    cmd.append("--srh")
                result = subprocess.run(cmd, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
                ElementTree.parse(dest/"iv.svg")
                doc = json.loads((dest/"pn.json").read_text())
                self.assertEqual(doc["parameters"]["srh"], mode == "on")
                self.assertEqual(doc["doping"][count//2], 0.)
                rows = doc["points"]
                self.assertEqual([p["bias"] for p in rows if p["kind"] == "target"],
                                 [k/20 for k in range(-4, 9)])
                for p in rows:
                    self.assertEqual(p["status"], "ok")
                    self.assertLessEqual(p["residual"], 1e-10)
                    self.assertLessEqual(p["update"], 1e-8)
                    self.assertGreater(min(p["n"]+p["p"]), 0.)
                    total = [a+b for a, b in zip(p["jn"], p["jp"], strict=True)]
                    self.assertEqual(len(total), count)
                    self.assertEqual(p["current"], total[0])
                    self.assertLessEqual(max(total)-min(total), 1e-7+1e-5*max(map(abs, total)))
                    if p["bias"]:
                        self.assertGreater(p["bias"]*total[0], 0.)
                    else:
                        self.assertEqual(max(map(abs, total)), 0.)
                ends = [rows[i]["current"] for i in (0, -1)]
                print(f"SRH {mode}  {count} segments  J(-0.2 V), J(+0.4 V) {ends} A/m²  "
                      f"max spread {max(p['spread'] for p in rows):.5g} A/m²", flush=True)
                if count == 400:
                    coarse = ends
                elif count == 800:
                    for c, f in zip(coarse, ends):
                        self.assertLessEqual(abs(c-f), 1e-7+.02*abs(f))


if __name__ == "__main__":
    if len(sys.argv) == 2 and not sys.argv[1].startswith("-"):
        OUTPUT = Path(sys.argv.pop())
    unittest.main()
