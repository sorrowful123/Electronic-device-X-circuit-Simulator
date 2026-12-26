"""Offline checks for the interactive figure accompanying MOSFET notes, volume 2."""

import csv
from itertools import product
from pathlib import Path
from shutil import which
import unittest

import numpy as np
from playwright.sync_api import sync_playwright
from scipy.integrate import quad
from scipy.special import wrightomega


PAGE = (Path(__file__).resolve().parents[1] / "參考用" / "other"
        / "MOSFET-compact-model-interactive.html")


class CompactFigureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pw = sync_playwright().start()
        cls.addClassCleanup(pw.stop)
        cls.browser = pw.chromium.launch(executable_path=which("chromium"))
        cls.addClassCleanup(cls.browser.close)

    def setUp(self):
        self.page = self.browser.new_page(locale="zh-TW", offline=True)
        self.addCleanup(self.page.close)
        issues = []
        self.page.on("request", lambda req: issues.append(req.url))
        self.page.on("pageerror", lambda err: issues.append(str(err)))
        self.addCleanup(self.assertEqual, issues, [])
        self.page.set_content(PAGE.read_text(encoding="utf-8"))

    def test_book_example(self):
        p = self.page.evaluate("model(volts)")
        self.assertAlmostEqual(p["ids"] * 1e6, 1.486403, delta=5e-7)
        self.assertAlmostEqual(p["gm"] * 1e6, 9.20415, delta=5e-6)
        self.assertAlmostEqual(p["gds"] * 1e6, .01957, delta=5e-6)
        self.assertAlmostEqual(p["vp"], .269867, delta=5e-7)
        np.testing.assert_allclose(
            np.array(p["charges"]) * 1e15,
            [33.18173, -5.61631, -8.89804, -18.66738], atol=5e-6, rtol=0,
        )
        self.assertEqual(self.page.inner_text("#ratioD"), "38.7%")
        self.assertEqual(self.page.inner_text("#ratioS"), "61.3%")
        self.page.click("summary")
        self.assertTrue(self.page.is_visible("#charges"))
        self.assertEqual(self.page.locator("#charges strong").count(), 4)

    def test_sweep_against_quadrature_and_differences(self):
        # Page 19. Integrate over channel potential and x/L independently of
        # the JavaScript endpoint current and closed-form charge moments.
        points = [[g, d, s, b] for g, b, (d, s) in product(
            [.3, .5, .8, 1.1], [0, -.1], [(0, 0), (.01, 0), (.4, 0), (0, .01), (0, .4)]
        )]
        step = 1e-6
        cases = self.page.evaluate("""([points,h]) => points.map(v => {
            const [g,d,s,b] = v;
            const slopes = [0,1].map(i => {
                const l=v.slice(), r=v.slice();
                l[i]-=h; r[i]+=h;
                return (model(r).ids-model(l).ids)/(2*h);
            });
            return [model(v),model([g,s,d,b]),model(v.map(x=>x+.37)),slopes];
        })""", [points, step])
        self.assertEqual(len(cases), 40)
        n, ut = 1.1116607063416881, .0259
        for v, (p, rev, shift, slopes) in zip(points, cases):
            with self.subTest(bias=v):
                vg, vd, vs, vb = v
                vp = (vg - vb - .5) / n

                def q(x):
                    return wrightomega(1 + (vp - x + vb) / ut)

                current = .045 * .1 * n * .0086 * ut * quad(q, vs, vd)[0]
                self.assertAlmostEqual(p["ids"], current, delta=1e-17)
                np.testing.assert_allclose([p["qs"], p["qd"]], [q(vs), q(vd)], rtol=1e-12)
                np.testing.assert_allclose(slopes, [p["gm"], p["gds"]], atol=1e-13, rtol=0)
                self.assertAlmostEqual(rev["ids"], -p["ids"], delta=1e-20)
                self.assertAlmostEqual(shift["ids"], p["ids"], delta=1e-18)
                self.assertLess(abs(sum(p["charges"])), 1e-27)
                np.testing.assert_allclose(rev["charges"], np.array(p["charges"])[[0,2,1,3]],
                                           rtol=0, atol=1e-27)
                np.testing.assert_allclose(shift["charges"], p["charges"], rtol=0, atol=1e-27)
                a, b = (1+q(vs))**2, (1+q(vd))**2

                def profile(x):
                    return np.sqrt((1-x)*a + x*b) - 1

                total = quad(profile, 0, 1, epsabs=1e-13, epsrel=1e-12)[0]
                drain = quad(lambda x: x*profile(x), 0, 1, epsabs=1e-13, epsrel=1e-12)[0]
                self.assertAlmostEqual(p["drain"], drain / total, delta=1e-10)
                np.testing.assert_allclose(p["charges"][1:3],
                                           -86e-15*n*ut*np.array([drain,total-drain]),
                                           rtol=0, atol=1e-26)

    def test_channel_profile_from_weak_to_strong_inversion(self):
        # Use f(q) instead of subtracting nearly equal numbers in weak inversion.
        for qs, qd in [(1e-15, 1e-15), (.001, 1e-10), (1, 8), (15, .0001)]:
            with self.subTest(qs=qs, qd=qd):
                x = np.linspace(0, 1, 161)
                profile = np.array(self.page.evaluate(
                    "([s,d,x]) => x.map(t=>localCharge(s,d,t))", [qs, qd, x.tolist()]
                ))
                expected = (1-x)*qs*(qs+2) + x*qd*(qd+2)
                np.testing.assert_allclose(profile*(profile+2), expected, rtol=1e-14)

    def test_bias_controls_and_plot(self):
        page = self.page
        page.click("#swap")
        self.assertIn("−1.486", page.inner_text("#ids"))
        self.assertEqual(page.inner_text("#ratioD"), "61.3%")
        page.click("#transfer")
        self.assertIn("對數軸", page.inner_text("#legend"))
        page.get_by_role("button", name="零汲源電壓").click()
        self.assertIn("電流為零", page.inner_text("#legend"))
        self.assertEqual(page.inner_text("#ratioD"), "50.0%")
        page.get_by_role("button", name="弱反轉").click()
        self.assertIn("pA", page.inner_text("#ids"))
        page.get_by_role("button", name="小汲壓").click()
        self.assertEqual(page.input_value("#voltageD"), "0.02")
        page.click("#reset")
        page.locator("#sliderG").press("ArrowRight")
        self.assertEqual(page.input_value("#voltageG"), "0.81")
        page.fill("#voltageB", "-0.20")
        page.press("#voltageB", "Enter")
        self.assertEqual(page.input_value("#sliderB"), "-0.2")
        for selector, field, expected in [("#out","D","0.30"), ("#transfer","G","0.70")]:
            page.click(selector)
            x = page.evaluate("(axis.left + axis.right) / 2")
            page.locator("#plot").click(position={"x": x, "y": 80})
            self.assertEqual(page.input_value("#voltage"+field), expected)

    def test_csv_and_mobile(self):
        page = self.page
        page.set_viewport_size({"width": 360, "height": 800})
        for mode, count in [("#out",244), ("#transfer",101)]:
            page.click(mode)
            self.assertTrue(page.evaluate("document.documentElement.scrollWidth <= innerWidth"))
            self.assertFalse(page.evaluate("/NaN|Infinity/.test(document.querySelector('#plot').innerHTML)"))
            with page.expect_download() as event:
                page.click("#save")
            with event.value.path().open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), count)
            point, = [r for r in rows if float(r["VG_V"]) == .8 and float(r["VD_V"]) == .4]
            self.assertAlmostEqual(float(point["ID_A"]), 1.48640318e-6, delta=1e-14)
            for row in rows:
                self.assertLess(abs(sum(float(row[f"Q{t}_C"]) for t in "GDSB")), 1e-27)


if __name__ == "__main__":
    unittest.main()
