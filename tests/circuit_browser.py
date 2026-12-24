"""Run separately with Chromium and Playwright installed."""

import csv
from pathlib import Path
from shutil import which
from tempfile import TemporaryDirectory
import unittest

from playwright.sync_api import sync_playwright

from examples import circuit_demo


class ReportTests(unittest.TestCase):
    def test_offline_inspection_step_selection_and_export(self):
        with TemporaryDirectory() as tmp, sync_playwright() as pw:
            report = Path(tmp) / "demo.html"
            circuit_demo.write_report(circuit_demo.experiments(), report)
            browser = pw.chromium.launch(executable_path=which("chromium"))
            page = browser.new_page(offline=True, locale="zh-TW")
            page.set_default_timeout(5000)
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.set_content(report.read_text(encoding="utf-8"))
            self.assertIn("0.51693", page.locator("#out").inner_text())
            page.get_by_role("button", name="RC 充放電").click()
            page.locator("#dt").select_option("10")
            page.locator("#probe").press("End")
            self.assertIn("8.00", page.locator("#at").inner_text())
            page.locator("#probe").press("Home")
            self.assertIn("0.00000", page.locator("#out").inner_text())
            page.get_by_role("button", name="二極體限幅").click()
            page.locator("#dt").select_option("50")
            self.assertIn("0.00 ms", page.locator("#at").inner_text())
            chart = page.locator("#chart")
            chart.click(position=dict(x=46 + (chart.bounding_box()["width"] - 64) / 2, y=100))
            self.assertIn("4.00 ms", page.locator("#at").inner_text())
            with page.expect_download() as download:
                page.get_by_role("button", name="匯出 CSV").click()
            rows = list(csv.DictReader(download.value.path().read_text().splitlines()))
            self.assertEqual(len(rows), 161)
            self.assertAlmostEqual(float(rows[80]["Vout_V"]), .51692820758, delta=1e-7)
            self.assertEqual(float(rows[-1]["time_s"]), .008)
            page.set_viewport_size(dict(width=375, height=800))
            self.assertTrue(page.evaluate("document.documentElement.scrollWidth <= innerWidth"))
            self.assertEqual(errors, [])
            browser.close()
