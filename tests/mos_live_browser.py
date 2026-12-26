"""Offline check of the bundled MOS solver. Run python3 -B -m tests.mos_live_browser."""

import json
from pathlib import Path
from shutil import which
import tempfile
import unittest

from playwright.sync_api import sync_playwright, expect

from examples.mos_live import page


class BrowserTests(unittest.TestCase):
    def setUp(self):
        pw = sync_playwright().start()
        self.addCleanup(pw.stop)
        browser = pw.chromium.launch(executable_path=which("chromium"))
        self.addCleanup(browser.close)
        self.p = browser.new_page(offline=True, viewport={"width": 1280, "height": 980})
        errors = []
        self.p.on("pageerror", lambda exc: errors.append(str(exc)))
        self.p.on("request", lambda req: errors.append(req.url)
                  if req.url.startswith(("http:", "https:")) else None)
        self.addCleanup(self.assertEqual, errors, [])
        self.p.set_content(page())
        self.ready()

    def ready(self):
        expect(self.p.locator("#status")).to_contain_text("已收斂", timeout=15000)

    def test_map_picks_only_visible_vertices(self):
        p = self.p
        p.locator("#zoom").select_option(label="右端放大")
        width = p.locator("#map").bounding_box()["width"]
        for left in (50, width-24):
            with self.subTest(x=left):
                p.locator("#map").click(position={"x": left, "y": 100})
                selected = float(p.locator("#readout").text_content().split()[2])
                self.assertTrue(150 <= selected <= 350, selected)

    def test_flatband_explains_zero_updates(self):
        p = self.p
        p.locator("#flat").click()
        self.ready()
        p.locator("#chapters button").filter(has_text="修正電位").click()
        expect(p.locator("#next")).to_be_disabled()
        self.assertIn("初值已收斂", p.locator("#worked").text_content())

    def test_main_thread_fallback_finishes_sweep(self):
        p = self.p
        p.goto("about:blank")
        p.evaluate("window.Worker=undefined")
        p.set_content(page())
        self.ready()
        expect(p.locator("#sweepInfo")).to_contain_text("35 / 35", timeout=30000)
        self.assertTrue(p.locator("#progress").is_hidden())
        self.assertEqual(p.locator("#sweep").text_content(), "掃描 35 點")

    def test_replay_probe_code_and_verification(self):
        p = self.p
        expect(p.locator("#sweepInfo")).to_contain_text("35 / 35", timeout=30000)
        p.locator("#play").click()
        expect(p.locator("#current")).to_contain_text("0 /")
        p.locator("#play").click()
        p.locator("#frame").fill("2")
        expect(p.locator("#alpha")).to_have_text("0.25")
        p.locator("#chapters button").filter(has_text="修正電位").click()
        expect(p.locator("#worked")).to_contain_text("退回")
        p.locator("#zoom").select_option(label="右端放大")
        expect(p.locator("#readout")).to_contain_text("250.0 nm")
        p.locator("#mesh").check()
        p.locator("#chapters button").filter(has_text="矩陣").click(timeout=2000)
        expect(p.locator("#worked")).to_contain_text("主對角")
        p.locator("summary").click()
        expect(p.locator("#snippet")).to_contain_text("function jacobian")
        p.locator("#source").click()
        expect(p.locator("#allCode")).to_contain_text("function linear")
        p.locator("#close").click()
        p.locator("#field button").last.click()
        expect(p.locator("#stepLabel")).to_have_text("最終解")
        p.locator("#check").click()
        expect(p.locator("#checkResult")).to_contain_text("相對差")
        with p.expect_download() as download:
            p.locator("#download").click()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"result.json"
            download.value.save_as(path)
            data = json.loads(path.read_text())
        self.assertEqual(len(data["psi_V"]), 49*64)
        self.assertEqual(len(data["sweep"]), 35)
        self.assertAlmostEqual(data["C_F_m"]/data["check_F_m"], 1., delta=1e-6)

    def test_new_settings_replace_pending_work(self):
        p = self.p
        p.locator("#level").select_option("12")
        p.locator("#length button").nth(1).click()
        p.locator("#bias").fill("693")
        p.locator("#level").select_option("4")
        self.ready()
        expect(p.locator("#biasText")).to_contain_text("0.693 V")
        expect(p.locator("#sweepInfo")).to_contain_text("按「掃描")
        p.locator("#sweep").click()
        p.locator("#sweep").click()
        expect(p.locator("#sweep")).to_have_text("掃描 35 點")
        p.locator("#bias").fill("0")
        self.ready()
        expect(p.locator("#steps")).to_have_text("0")
        expect(p.locator("#charge")).to_have_text("0.00000")
        self.assertGreater(float(p.locator("#cap").text_content()), 0.)
        p.locator("#demo").click()
        self.ready()
        expect(p.locator("#alpha")).to_have_text("0.25", timeout=1500)
        expect(p.locator("#worked")).to_contain_text("退回")
        for width in (1024, 768, 390, 320):
            p.set_viewport_size({"width": width, "height": 840})
            self.assertLessEqual(p.evaluate("document.documentElement.scrollWidth"), width)


if __name__ == "__main__":
    unittest.main()
