"""Offline acceptance. Run after generation with python3 -m tests.nmos_browser DIR."""
import json
from pathlib import Path
import sys
import unittest

from playwright.sync_api import sync_playwright

from examples.nmos_report import write


class Lab(unittest.TestCase):
    def test_report(self):
        write(folder)
        data = json.loads((folder/"nmos.json").read_text())
        errors = []
        with sync_playwright() as pw:
            b = pw.chromium.launch(executable_path="/usr/bin/chromium")
            page = b.new_page(offline=True, viewport={"width":1280,"height":960})
            page.on("pageerror", lambda exc: errors.append(str(exc)))
            page.on("request", lambda r: errors.append(r.url) if r.url.startswith("http") else None)
            page.set_content((folder/"nmos.html").read_text(), timeout=60000)
            page.screenshot(path=str(folder/"nmos.png"), full_page=True)
            for c in data["cases"]:
                page.select_option("#level", str(c["level"]))
                page.select_option("#length", str(c["length_um"]))
                for d in ("0", "0.05"):
                    page.select_option("#drain", d)
                    for i, p in enumerate(q for q in c["points"] if q["Vd"] == float(d)):
                        page.locator("#gate").fill(str(i))
                        if p["status"] == "ok":
                            self.assertAlmostEqual(float(page.inner_text("#id")), p["Id"],
                                                   delta=1e-18+abs(p["Id"])*1e-4)
                            self.assertIn(f'{p["center_V"]:.5f}', page.inner_text("#psi"))
                        else:
                            self.assertEqual(page.inner_text("#id"), "—")
            for field in ("n", "p", "jx", "jy", "psi"):
                page.select_option("#field",field)
            page.check("#full")
            page.check("#mesh")
            page.locator("#line").click(position={"x": 20, "y": 65})
            self.assertEqual(page.locator("#gate").input_value(), "0")
            page.uncheck("#log")
            page.set_input_files("#compare", str(folder/"nmos.json"))
            page.wait_for_function('document.querySelector("#diff").textContent.includes("0.00%")')
            for w in (320,390,768,1100):
                page.set_viewport_size({"width":w,"height":860})
                self.assertLessEqual(page.evaluate("document.documentElement.scrollWidth"),w)
            self.assertEqual(errors, [])
            b.close()


if __name__ == "__main__":
    folder = Path(sys.argv.pop(1))
    unittest.main()
