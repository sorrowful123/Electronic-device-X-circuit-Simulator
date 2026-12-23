"""Offline browser checks for the 2D region-domain demonstration."""

import math
import unittest
from pathlib import Path
from shutil import which

from playwright.sync_api import sync_playwright


PAGE = Path(__file__).resolve().parents[1] / "prototypes" / "Device-Lab-regions.html"


class RegionDomainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pw = sync_playwright().start()
        cls.addClassCleanup(pw.stop)
        cls.browser = pw.chromium.launch(executable_path=which("chromium"))
        cls.addClassCleanup(cls.browser.close)

    def setUp(self):
        self.assertTrue(PAGE.is_file(), "Missing standalone region editor")
        self.page = self.browser.new_page(locale="zh-TW", has_touch=True)
        self.addCleanup(self.page.close)
        self.page.set_default_timeout(3000)
        issues = []
        self.addCleanup(self.assertEqual, issues, [])
        self.page.on("pageerror", lambda error: issues.append(str(error)))
        self.page.on("request", lambda request: issues.append(request.url))
        self.page.set_content(PAGE.read_text(encoding="utf-8"))
        self.canvas = self.page.locator("#field")

    def click(self, name):
        self.page.get_by_role("button", name=name, exact=True).click()

    def sample(self, x, y):
        return self.page.evaluate("([x,y]) => sample(x,y)", [x, y])

    def pixel(self, x, y):
        return self.canvas.evaluate("""(canvas, [x, y]) => {
            const i = Math.round(x / 12 * (canvas.width - 1));
            const j = Math.round((8 - y) / 8 * (canvas.height - 1));
            return [...canvas.getContext('2d').getImageData(i, j, 1, 1).data];
        }""", [x, y])

    def position(self, x, y):
        self.canvas.scroll_into_view_if_needed()
        rect = self.canvas.bounding_box()
        return rect["x"] + rect["width"] * x/12, rect["y"] + rect["height"] * (1-y/8)

    def test_same_color_regions_do_not_share_a_domain(self):
        self.click("區域 A")
        self.assertEqual([self.sample(x, y) for x, y in [(4, 4), (9, 4), (0, 0)]],
                         [1, None, None])
        self.assertAlmostEqual(self.sample(5, 4), math.exp(-1/8))
        heat, material = self.pixel(4, 4), self.pixel(9, 4)
        self.assertNotEqual(heat, material)
        self.page.locator("#layer").uncheck()
        self.assertEqual(self.pixel(4, 4), material)
        self.assertEqual(self.sample(4, 4), 1)
        self.page.locator("#layer").check()
        self.click("區域 B")
        self.assertIsNone(self.sample(4, 4))
        self.assertAlmostEqual(self.sample(9, 4), math.exp(-25/8))
        self.assertEqual(self.pixel(4, 4), material)
        self.assertNotEqual(self.pixel(9, 4), material)
        self.click("不限區域")
        self.assertAlmostEqual(self.sample(0, 0), math.exp(-4))
        self.assertEqual(self.pixel(4, 4), heat)

    def test_zero_is_a_value_and_material_does_not_replace_formula_bounds(self):
        self.page.locator("#amp").fill("0")
        self.assertEqual(self.sample(4, 4), 0)
        self.assertEqual(self.page.locator("#value").inner_text(), "0")
        self.assertIsNone(self.sample(9, 4))
        self.page.locator("#amp").fill("1")
        self.page.locator("#xGate").check()
        self.page.locator("#xmin").fill("5")
        self.assertIsNone(self.sample(4, 4))
        self.assertEqual(self.page.locator("#value").inner_text(), "未作用")
        self.assertAlmostEqual(self.sample(5, 4), math.exp(-1/8))
        self.assertIsNone(self.sample(9, 4))
        self.click("不限區域")
        self.assertIsNone(self.sample(4, 4))
        self.assertAlmostEqual(self.sample(9, 4), math.exp(-25/8))
        self.page.locator("#xGate").uncheck()
        self.assertEqual(self.sample(4, 4), 1)

    def test_hole_undo_and_redo_refresh_both_readout_and_pixels(self):
        before = self.pixel(4, 4)
        self.click("橡皮擦")
        self.page.mouse.click(*self.position(4, 4))
        self.assertIsNone(self.sample(4, 4))
        self.assertAlmostEqual(self.sample(5, 4), math.exp(-1/8))
        self.assertNotEqual(self.pixel(4, 4), before)
        self.assertEqual(self.page.locator("#value").inner_text(), "未作用")
        self.click("復原")
        self.assertEqual(self.sample(4, 4), 1)
        self.assertEqual(self.pixel(4, 4), before)
        self.assertAlmostEqual(float(self.page.locator("#value").inner_text()), 1, delta=.001)
        self.click("重做")
        self.assertIsNone(self.sample(4, 4))
        self.click("區域 B")
        self.click("復原")
        self.assertIsNone(self.sample(4, 4))  # Geometry history preserves the choice of source.

    def test_draw_one_continuous_stroke_and_overpaint_by_region(self):
        self.click("畫筆")
        self.page.mouse.move(*self.position(1, 1))
        self.page.mouse.down()
        self.page.mouse.move(*self.position(10, 1))
        self.page.mouse.up()
        self.assertAlmostEqual(self.sample(6, 1), math.exp(-13/8))
        self.assertIsNone(self.sample(6, 7))
        self.page.locator("#target").select_option("B")
        self.page.mouse.click(*self.position(6, 1))
        self.assertIsNone(self.sample(6, 1))
        self.click("區域 B")
        self.assertAlmostEqual(self.sample(6, 1), math.exp(-13/8))
        self.click("復原")
        self.click("區域 A")
        self.assertIsNotNone(self.sample(6, 1))
        self.click("復原")
        self.assertIsNone(self.sample(6, 1))

    def test_parameters_change_distribution_without_moving_the_material(self):
        self.page.locator("#cx").fill("5")
        self.page.locator("#cy").fill("3")
        self.page.locator("#sigma").fill("1")
        self.assertEqual(self.sample(5, 3), 1)
        self.assertAlmostEqual(self.sample(4, 4), math.exp(-1))
        self.assertIsNone(self.sample(7, 4))
        self.page.get_by_role("slider", name="中心 x").press("ArrowRight")
        self.assertLess(self.sample(5, 3), 1)
        self.page.locator("#sigma").fill("0")
        self.page.locator("#sigma").blur()
        self.assertTrue(math.isfinite(self.sample(4, 4)))
        self.click("重設範例")
        self.assertEqual(self.sample(4, 4), 1)
        self.assertIsNone(self.sample(9, 4))

    def test_touch_on_narrow_screen_uses_the_same_physical_coordinates(self):
        self.page.set_viewport_size({"width": 390, "height": 844})
        self.assertTrue(self.page.evaluate("document.documentElement.scrollWidth <= innerWidth"))
        before = self.pixel(4, 4)
        self.click("橡皮擦")
        self.page.touchscreen.tap(*self.position(4, 4))
        self.assertIsNone(self.sample(4, 4))
        self.assertNotEqual(self.pixel(4, 4), before)
        self.click("復原")
        self.assertEqual(self.pixel(4, 4), before)
        self.click("畫筆")
        self.page.touchscreen.tap(*self.position(2, 7))
        self.assertAlmostEqual(self.sample(2, 7), math.exp(-13/8))
        self.assertIsNone(self.sample(2, 1))
        self.assertTrue(self.page.evaluate("document.documentElement.scrollWidth <= innerWidth"))

    def test_formula_fits_its_panel_at_different_layout_widths(self):
        for width in (320, 390, 761, 1024, 1101, 1360):
            with self.subTest(width=width):
                self.page.set_viewport_size({"width": width, "height": 844})
                self.assertTrue(self.page.locator("math").evaluate("""m => {
                    const box = m.getBoundingClientRect();
                    const panel = m.parentElement.getBoundingClientRect();
                    return box.left >= panel.left && box.right <= panel.right
                        && document.documentElement.scrollWidth <= innerWidth;
                }"""))

    def test_sampling_inclusive_x_limit_agrees_with_displayed_coordinate(self):
        self.page.set_viewport_size({"width": 1280, "height": 844})
        self.page.locator("#xGate").check()
        self.page.mouse.click(*self.position(5, 4))
        value = self.page.locator("#value")
        self.assertEqual(self.page.locator("#coords").inner_text(), "(5.00, 4.00)")
        self.assertEqual(value.inner_text(), "0.882497")
        self.canvas.press("ArrowLeft")
        self.assertEqual(value.inner_text(), "未作用")
        self.click("(5, 4)")
        self.assertEqual(value.inner_text(), "0.882497")

    def test_arrow_keys_only_move_one_axis_preserving_hundredths(self):
        self.page.set_viewport_size({"width": 390, "height": 844})
        self.page.locator("#xGate").check()
        self.page.mouse.click(*self.position(4.96, 4.04))
        coords = self.page.locator("#coords")
        self.assertEqual(coords.inner_text(), "(4.96, 4.04)")
        self.canvas.press("ArrowUp")
        self.assertEqual(coords.inner_text(), "(4.96, 4.14)")
        self.assertEqual(self.page.locator("#value").inner_text(), "未作用")
        self.canvas.press("ArrowRight")
        self.assertEqual(coords.inner_text(), "(5.06, 4.14)")
        self.assertNotEqual(self.page.locator("#value").inner_text(), "未作用")

    def test_captured_stroke_outside_does_not_paint_along_the_edge(self):
        self.page.set_viewport_size({"width": 390, "height": 844})
        self.click("畫筆")
        mouse = self.page.mouse
        mouse.move(*self.position(1, 7))
        mouse.down()
        mouse.move(*self.position(1, 9))
        mouse.move(*self.position(8, 9))
        mouse.move(*self.position(8, 7))
        mouse.up()
        self.assertIsNotNone(self.sample(1, 7.75))
        self.assertIsNone(self.sample(6, 7.75))
        self.assertIsNotNone(self.sample(8, 7.75))
        self.click("復原")
        self.assertIsNone(self.sample(1, 7.75))
        self.assertIsNone(self.sample(8, 7.75))


if __name__ == "__main__":
    unittest.main()
