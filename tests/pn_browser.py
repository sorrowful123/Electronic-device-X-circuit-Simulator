"""Interactive PN lab in headless Chromium."""
import json
from shutil import which
from threading import Thread
import unittest

from playwright.sync_api import sync_playwright, expect

from gui.server import create_server


class PNBrowser(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        server = create_server("127.0.0.1", 0)
        cls.url = f"http://127.0.0.1:{server.server_port}"
        t = Thread(target=server.serve_forever, daemon=True)
        t.start()
        cls.addClassCleanup(server.server_close)
        cls.addClassCleanup(t.join)
        cls.addClassCleanup(server.shutdown)
        pw = sync_playwright().start()
        cls.addClassCleanup(pw.stop)
        cls.browser = pw.chromium.launch(executable_path=which("chromium"))
        cls.addClassCleanup(cls.browser.close)

    def setUp(self):
        self.p = self.browser.new_page(viewport={"width": 1360, "height": 900})
        self.addCleanup(self.p.close)
        errors = []
        self.p.on("pageerror", lambda e: errors.append(str(e)))
        self.addCleanup(self.assertEqual, errors, [])

    def test_run_inspect_and_download(self):
        p = self.p
        p.goto(self.url)
        p.locator('a[href="/pn"]').first.click()
        expect(p.locator("#results")).to_be_visible(timeout=35000)
        expect(p.locator("#potential")).to_contain_text("0.59526")
        self.assertEqual(p.locator("#iv [data-bias]").count(), 13)
        p.locator('#iv [data-bias="-0.2"]').click()
        expect(p.locator("#bias")).to_have_value("-0.2")
        before = p.locator("#density").text_content()
        self.assertLess(float(before), 0.)
        for _ in range(3):
            p.select_option("#profile", "field")
            self.assertIn(p.inner_text("#position"), ["1.99 µm", "2.01 µm"])
            p.select_option("#profile", "carriers")
            self.assertEqual(p.inner_text("#position"), "2 µm")
        p.select_option("#profile", "current")
        self.assertEqual(p.locator("#fieldPlot polyline").count(), 3)
        p.locator("#probe").press("ArrowRight")
        expect(p.locator("#position")).to_contain_text("µm")
        p.check("#srh")
        expect(p.locator("#results")).to_be_hidden()
        expect(p.locator("#csv")).to_be_disabled()
        p.select_option("#segments", "50")
        p.click("#run")
        expect(p.locator("#results")).to_be_visible(timeout=20000)
        self.assertLess(float(p.locator("#density").text_content()), float(before)*3)
        p.select_option("#bias", "0.4")
        self.assertGreater(float(p.locator("#density").text_content()), 200.)
        with p.expect_download() as dl:
            p.click("#csv")
        rows = dl.value.path().read_text().splitlines()
        self.assertEqual(len(rows), 14)
        self.assertIn("spread_A_m2", rows[0])
        with p.expect_download() as dl:
            p.click("#json")
        data = json.loads(dl.value.path().read_text())
        self.assertTrue(data["parameters"]["srh"])
        p.set_viewport_size({"width": 390, "height": 844})
        for mode in ["carriers", "potential", "field", "doping", "rate", "current"]:
            p.select_option("#profile", mode)
            self.assertGreater(p.locator("#fieldPlot polyline").count(), 0)
            self.assertTrue(p.evaluate("document.documentElement.scrollWidth<=innerWidth"))
        p.fill("#na", "-1")
        expect(p.locator("#results")).to_be_hidden()

    def test_failure_report_and_input_errors(self):
        p = self.p
        self.assertEqual(p.request.post(self.url+"/api/pn", data={"segments":0}).status, 422)
        data = {"parameters":{"srh":False,"segments":200}, "points":[
            {"bias":0., "status":"failed", "kind":"target", "retries":[], "message":"iteration limit"}]}
        p.route("**/api/pn", lambda route:route.fulfill(json=data))
        p.goto(self.url+"/pn")
        expect(p.locator("#diagnostics")).to_contain_text("iteration limit")
        expect(p.locator("#results")).to_be_hidden()
        self.assertEqual(p.locator("#iv [data-bias]").count(), 0)
        expect(p.locator("#csv")).to_be_enabled()
