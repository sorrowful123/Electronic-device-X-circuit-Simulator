"""Offline browser checks for the 2D region-domain demonstration."""

import base64
import json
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
        self.open_page()

    def open_page(self, **options):
        self.page = self.browser.new_page(locale="zh-TW", has_touch=True, **options)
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

    def example(self, name):
        self.click("範例")
        self.click(name)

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

    def drag(self, start, end):
        mouse = self.page.mouse
        mouse.move(*self.position(*start))
        mouse.down()
        mouse.move(*self.position(*end), steps=3)
        mouse.up()

    def start_move(self):
        button = self.page.get_by_role("button", name="移動", exact=True)
        self.assertTrue(button.is_visible(), "缺少移動工具")
        button.click()

    def test_move_fixed_preserves_source_and_moves_only_grabbed_region(self):
        self.start_move()
        self.drag((4, 4), (4, 5))
        self.assertAlmostEqual(self.sample(4, 5), math.exp(-1/8))
        self.assertEqual(self.sample(4, 4), 1)
        self.assertIsNone(self.sample(4, 2.5))
        self.assertIsNotNone(self.sample(4, 6.5))
        self.assertIsNone(self.sample(9, 4))
        self.click("區域 B")
        self.assertIsNotNone(self.sample(9, 2.5))
        self.drag((9, 4), (9, 3))
        self.assertIsNone(self.sample(9, 5.5))
        self.assertIsNotNone(self.sample(9, 1.5))
        self.assertEqual(self.page.locator("#target").input_value(), "B")
        self.click("復原")
        self.assertIsNotNone(self.sample(9, 5.5))
        self.click("區域 A")
        self.assertIsNotNone(self.sample(4, 6.5))
        self.click("復原")
        self.assertIsNone(self.sample(4, 6.5))
        self.assertTrue(self.page.locator("#undo").is_disabled())
        self.click("重做")
        self.assertIsNotNone(self.sample(4, 6.5))

    def test_move_fixed_keeps_holes_and_disjoint_pieces(self):
        self.click("橡皮擦")
        self.page.mouse.click(*self.position(4, 4))
        self.click("畫筆")
        self.page.mouse.click(*self.position(1, 1))
        self.start_move()
        self.drag((4, 4), (4, 5))  # The hole is empty.
        self.assertIsNotNone(self.sample(1, 1))
        self.drag((4, 3), (4, 4))
        self.assertIsNone(self.sample(4, 5))
        self.assertIsNotNone(self.sample(4, 4))
        self.assertIsNone(self.sample(1, 1))
        self.assertIsNotNone(self.sample(1, 2))

    def test_move_fixed_rejections_and_escape_preserve_redo(self):
        self.start_move()
        self.drag((4, 4), (5, 4))  # Already touching B.
        self.drag((5, 4), (5, 5))
        self.click("復原")
        original = self.canvas.evaluate("c => c.toDataURL()")
        for end in [(6, 4), (5.02, 4)]:
            self.drag((5, 4), end)
            self.assertTrue(self.canvas.evaluate("(c, img) => c.toDataURL() === img", original))
            self.assertTrue(self.page.locator("#redo").is_enabled())
        mouse = self.page.mouse
        mouse.move(*self.position(5, 4))
        mouse.down()
        mouse.move(*self.position(5, 3))
        self.assertIsNotNone(self.sample(5, 1.5))
        self.page.keyboard.press("Escape")
        mouse.up()
        self.assertTrue(self.canvas.evaluate("(c, img) => c.toDataURL() === img", original))
        self.click("重做")
        self.assertIsNotNone(self.sample(5, 6.5))

    def test_move_fixed_aborted_drag_keeps_next_stroke_in_original_region(self):
        for action, end in [("escape", (9, 5)), ("overlap", (7, 4)),
                            ("tap", (9, 4))]:
            with self.subTest(action=action):
                self.example("重設範例")
                self.start_move()
                if action == "overlap":
                    self.drag((4, 4), (5, 4))  # No available travel for B to the left.
                mouse = self.page.mouse
                mouse.move(*self.position(9, 4))  # B and A have the same colour.
                mouse.down()
                mouse.move(*self.position(*end))
                if action == "escape":
                    self.page.keyboard.press("Escape")
                mouse.up()
                self.click("畫筆")
                mouse.click(*self.position(1, 1))
                self.assertIsNotNone(self.sample(1, 1))
                self.click("區域 B")
                self.assertIsNone(self.sample(1, 1))

    def test_contact_live_circle_slide_reverse_and_cancel(self):
        self.follow_region()
        self.start_move()
        mouse = self.page.mouse
        mouse.move(*self.position(4, 4))
        mouse.down()
        mouse.move(*self.position(4.8, 4))
        self.assertEqual(self.sample(4.8, 4), 1)
        mouse.move(*self.position(8, 4))
        self.assertEqual(self.sample(5, 4), 1)
        self.assertEqual(self.page.evaluate("scene[1].x"), 9)
        mouse.move(*self.position(8, 5))
        cx, cy = self.page.evaluate("[parameters.cx,parameters.cy]")
        self.assertEqual(cy, 5)
        self.assertAlmostEqual(math.hypot(9-cx, 4-cy), 4, delta=1e-10)
        mouse.move(*self.position(4.6, 5))
        self.assertEqual(self.sample(4.6, 5), 1)
        mouse.move(*self.position(8, 5))
        self.page.keyboard.press("Escape")
        mouse.up()
        self.assertEqual(self.sample(4, 4), 1)
        self.assertTrue(self.page.locator("#undo").is_disabled())

    def test_contact_curved_slide_does_not_switch_sides_mid_drag(self):
        self.click("清空畫布")
        for letter, x in [("A", 3), ("B", 6)]:
            self.page.locator("#target").select_option(letter)
            self.draw_points("圓形", (x, 3), (x+1, 3))
            self.draw_points("油漆桶", (x, 3))
        self.start_move()
        mouse = self.page.mouse
        mouse.move(*self.position(3, 3))
        mouse.down()
        for y in [3, 4.5, 4.6, 4.7, 4.2, 3]:
            mouse.move(*self.position(6.5, y))
            cx, cy = self.page.evaluate("[scene[0].x,scene[0].y]")
            self.assertAlmostEqual(cy, y)
            self.assertLess(cx, 6)
            self.assertAlmostEqual(math.hypot(cx-6, cy-3), 2, delta=1e-9)
        mouse.up()
        self.assertAlmostEqual(self.areas(self.mesh(0.1))[1], math.pi, delta=0.08)

    def test_contact_at_large_world_origin_can_be_dragged_again(self):
        self.new_frame(100000, 100012, 0, 8)
        for letter, x in [("A", 2), ("B", 6)]:
            self.page.locator("#target").select_option(letter)
            self.draw_points("圓形", (x, 4), (x+1, 4))
            self.draw_points("油漆桶", (x, 4))
        self.start_move()
        self.drag((2, 4), (5, 4.4))
        contact = 100006 - math.sqrt(4-0.4**2)
        self.assertAlmostEqual(self.page.evaluate("scene[0].x"), contact)
        self.drag((4, 4.4), (3, 4.4))
        self.assertAlmostEqual(self.page.evaluate("scene[0].x"), contact-1)

    def test_contact_thin_wall_blocks_fast_drag_and_allows_sliding(self):
        self.click("清空畫布")
        self.solid("A", 1, 2, 1, 1)
        self.solid("B", 4.003, 0, 0.005, 8)
        self.follow_region()
        self.start_move()
        mouse = self.page.mouse
        mouse.move(*self.position(1.5, 2.5))
        mouse.down()
        mouse.move(*self.position(9, 2.5))  # One event entirely beyond the barrier.
        self.assertEqual(self.page.evaluate("scene[0].x"), 3.003)
        mouse.move(*self.position(9, 4.5))
        mouse.up()
        self.assertEqual(self.page.evaluate("[scene[0].x,scene[0].y]"), [3.003, 4])
        self.assertEqual(self.page.evaluate("[parameters.cx,parameters.cy]"), [6.003, 6])
        self.assertAlmostEqual(self.areas(self.mesh())[2], 0.04)
        self.click("復原")
        self.assertEqual(self.page.evaluate("[scene[0].x,scene[0].y]"), [1, 2])
        self.click("重做")
        self.drag((3.5, 4.5), (2.5, 4.5))
        self.assertEqual(self.page.evaluate("scene[0].x"), 2.003)
        self.assertNotIn("error", self.mesh())

    def test_contact_cad_faces_keep_fill_and_marked_edge_when_separated_again(self):
        self.click("清空畫布")
        for letter, x in [("A", 1), ("B", 6)]:
            self.page.locator("#target").select_option(letter)
            self.draw_points("矩形", (x, 2), (x+2, 5))
            self.draw_points("油漆桶", (x+1, 3))
        self.assign_edge((2, 5), "potential", 0.7)
        self.start_move()
        self.drag((2, 3), (7, 3))
        self.assertEqual(self.page.evaluate("scene[0].x"), 4)
        self.assertEqual(self.page.evaluate("[ownerAt(5,3),ownerAt(7,3)]"), [1, 2])
        self.assertEqual(self.areas(self.mesh())[1:3], [6, 6])
        self.mesh_panel()
        self.assertEqual(self.download_mesh()["boundaries"][0]["points"], [[6, 5], [4, 5]])
        self.drag((5, 3), (7, 4))
        self.assertEqual(self.page.evaluate("scene[0].y"), 3)
        self.drag((7, 3), (9, 3))
        self.assertEqual(self.page.evaluate("[ownerAt(5,4),ownerAt(7,3),ownerAt(9,3)]"), [1, 0, 2])
        self.assertEqual(self.areas(self.mesh())[1:3], [6, 6])

    def test_contact_cutout_can_leave_hole_but_cannot_cross_another_wall(self):
        self.click("清空畫布")
        self.solid("A", 0, 0, 4, 4)
        self.solid("B", 1, 1, 2, 2)
        self.solid("C", 7, 0, 0.2, 8)
        self.start_move()
        mouse = self.page.mouse
        for via in [[], [5.5]]:
            mouse.move(*self.position(2, 2))
            mouse.down()
            for x in via + [9]:
                mouse.move(*self.position(x, 2))
            mouse.up()
            self.assertEqual(self.page.evaluate("[ownerAt(2,2),ownerAt(6,2),ownerAt(7,2)]"), [0,2,3])
            self.click("復原")

    def test_contact_ink_stops_on_last_free_column_and_keeps_both_masks(self):
        self.click("清空畫布")
        self.draw_points("畫筆", (2, 3), (1, 1))
        self.page.locator("#target").select_option("B")
        self.stroke_tool("直線")
        self.drag((5, 0.04), (5, 7.96))
        self.assertEqual(self.page.evaluate("ownerAt(5,3)"), 2)
        self.start_move()
        self.page.evaluate("window.initial = regions.slice()")
        self.drag((2, 3), (9, 5))
        dx, dy = self.page.evaluate("offsets[1]")
        self.assertGreater(dx, 0)
        self.assertEqual(dy, 120)
        self.assertTrue(self.page.evaluate("""([dx,dy])=>{
            const stop=shiftedMap(initial,1,dx,dy);
            return stop.regions.every((id,i)=>id===regions[i]) &&
                !!shiftedMap(initial,1,dx+1,dy).error;
        }""", [dx, dy]))
        self.click("復原")
        self.assertTrue(self.page.evaluate("regions.every((v,i)=>v===initial[i])"))
        self.click("重做")
        self.assertEqual(self.page.evaluate("offsets[1]"), [dx, dy])

    def test_wall_slides_and_follows_actual_translation_even_outside(self):
        self.follow_region()
        self.start_move()
        mouse = self.page.mouse
        mouse.move(*self.position(4, 4))
        mouse.down()
        mouse.move(*self.position(0.5, 4))
        self.assertEqual(self.sample(2, 4), 1)
        self.assertIsNotNone(self.sample(0, 4))
        mouse.move(*self.position(-0.2, 5))
        self.assertEqual(self.sample(2, 5), 1)
        mouse.move(*self.position(0.1, 7.9))
        mouse.up()
        self.assertEqual(self.sample(2, 6), 1)
        self.assertIsNotNone(self.sample(2, 8))
        self.assertIsNone(self.sample(4, 4))
        self.click("復原")
        self.assertEqual(self.sample(4, 4), 1)
        self.click("重做")
        self.assertEqual(self.sample(2, 6), 1)
        self.drag((2, 6), (0.1, 7.5))  # Already at both walls, no history entry.
        self.click("復原")
        self.assertEqual(self.sample(4, 4), 1)

    def test_wall_touch_right_bottom_and_escape(self):
        self.page.set_viewport_size({"width": 390, "height": 844})
        self.click("區域 B")
        self.start_move()
        self.touch_drag((9, 4), (11.8, 0.4))
        self.assertIsNotNone(self.sample(12, 2))
        self.assertIsNotNone(self.sample(10, 0))
        self.assertIsNone(self.sample(9, 5))
        self.page.mouse.move(*self.position(10, 2))
        self.page.mouse.down()
        self.page.mouse.move(*self.position(11.8, 7.9))
        self.assertIsNotNone(self.sample(12, 6))
        self.page.keyboard.press("Escape")
        self.page.mouse.up()
        self.assertIsNotNone(self.sample(12, 2))

    def test_wall_irregular_margin_leaves_no_gap_or_source_drift(self):
        self.click("清空畫布")
        self.stroke_tool("矩形")
        self.drag((2.28, 2), (5, 6))
        self.follow_region()
        self.start_move()
        self.drag((5, 4), (1, 4))
        self.assertIsNotNone(self.sample(0, 4))
        self.assertIsNone(self.sample(5, 4))
        self.assertAlmostEqual(float(self.page.locator("#cx").input_value()), 4 - 134/60, places=5)
        self.click("復原")
        self.assertEqual(self.page.locator("#cx").input_value(), "4")
        self.assertIsNotNone(self.sample(5, 4))

    def test_move_fixed_touch_snaps_and_undoes_once(self):
        self.page.set_viewport_size({"width": 320, "height": 760})
        self.start_move()
        self.touch_drag((4, 4), (4, 4.97))
        self.assertIsNotNone(self.sample(4, 7))
        self.assertIsNone(self.sample(4, 7.03))
        self.assertTrue(self.page.evaluate("document.documentElement.scrollWidth <= innerWidth"))
        self.click("復原")
        self.assertIsNone(self.sample(4, 7))
        self.assertTrue(self.page.locator("#undo").is_disabled())

    def follow_region(self):
        follow = self.page.get_by_role("button", name="跟隨區域", exact=True)
        self.assertTrue(follow.is_visible(), "缺少跟隨區域選項")
        follow.click()
        self.assertEqual(follow.get_attribute("aria-pressed"), "true")

    def test_move_follow_translates_heatmap_and_respects_manual_edits(self):
        peak = self.pixel(4, 4)
        self.follow_region()
        self.start_move()
        self.drag((4, 4), (4, 5))
        self.assertEqual(self.sample(4, 5), 1)
        self.assertEqual(self.pixel(4, 5), peak)
        self.assertAlmostEqual(self.sample(4, 4), math.exp(-1/8))
        self.page.locator("summary", has_text="固定取樣點").click()
        self.assertEqual(self.page.locator("#points tr").first.locator("td").last.inner_text(),
                         "0.882497")
        self.assertEqual(self.page.locator("#cy").input_value(), "5")
        slider = self.page.get_by_role("slider", name="中心 y")
        self.assertEqual(slider.input_value(), "5")
        self.page.locator("#cy").fill("5.3")
        self.page.locator("#amp").fill("0.6")
        self.page.locator("#sigma").fill("1")
        self.click("復原")
        self.assertEqual(slider.input_value(), "4.3")
        self.assertAlmostEqual(self.sample(4, 4), 0.6 * math.exp(-0.3**2/2))
        self.click("重做")
        self.assertEqual(self.sample(4, 5.3), 0.6)
        self.example("重設範例")
        self.assertEqual(self.sample(4, 4), 1)
        self.assertEqual(self.page.get_by_role("button", name="固定位置")
                         .get_attribute("aria-pressed"), "true")

    def test_move_follow_x_limit_and_cancel_restore_the_exact_endpoint(self):
        self.follow_region()
        self.page.locator("#xGate").check()
        self.start_move()
        self.drag((4, 4), (3.7, 4))
        self.assertEqual(self.page.locator("#xmin").input_value(), "4.7")
        self.assertIsNone(self.sample(4.69, 4))
        self.assertAlmostEqual(self.sample(4.7, 4), math.exp(-1/8))
        self.assertIn("x ≥ 4.7", self.page.locator("#bound").inner_text())
        mouse = self.page.mouse
        mouse.move(*self.position(3.7, 4))
        mouse.down()
        mouse.move(*self.position(3, 5))
        self.assertEqual(self.page.locator("#xmin").input_value(), "4")
        self.page.keyboard.press("Escape")
        mouse.up()
        self.assertEqual(self.page.locator("#xmin").input_value(), "4.7")
        self.assertEqual(self.page.locator("#cx").input_value(), "3.7")
        self.assertEqual(self.page.locator("#cy").input_value(), "4")
        self.drag((3.7, 4), (6, 4))
        self.assertEqual(self.page.locator("#cx").input_value(), "5")
        self.assertEqual(self.page.locator("#xmin").input_value(), "6")
        self.click("復原")
        self.assertEqual(self.page.locator("#cx").input_value(), "3.7")
        self.click("復原")
        self.assertAlmostEqual(self.sample(5, 4), math.exp(-1/8))
        self.assertIsNone(self.sample(4.99, 4))

    def test_move_follow_changes_scope_without_jumping_or_moving_other_sources(self):
        self.follow_region()
        self.start_move()
        self.drag((9, 4), (9, 5))
        self.assertEqual(self.sample(4, 4), 1)
        self.drag((4, 4), (4, 3))
        self.assertEqual(self.sample(4, 3), 1)
        self.click("區域 B")
        self.click("復原")  # Moved A. The source now references B.
        self.assertEqual(self.page.locator("#cy").input_value(), "3")
        self.click("固定位置")
        self.click("復原")  # Moved B. The source is fixed.
        self.assertEqual(self.page.locator("#cy").input_value(), "3")
        self.follow_region()
        self.click("重做")
        self.assertEqual(self.page.locator("#cy").input_value(), "4")
        self.click("不限區域")
        self.assertTrue(self.page.get_by_role("button", name="跟隨區域").is_disabled())
        self.drag((9, 5), (9, 4))
        self.assertEqual(self.sample(4, 4), 1)

    def test_move_follow_offscreen_coordinates_do_not_clip_or_overflow(self):
        self.page.set_viewport_size({"width": 320, "height": 760})
        self.follow_region()
        self.page.locator("#cx").fill("0.1")
        self.page.locator("#xGate").check()
        self.page.locator("#xmin").fill("0")
        self.start_move()
        self.touch_drag((4, 4), (3, 4))
        self.assertEqual(self.page.locator("#cx").input_value(), "-0.9")
        self.assertEqual(self.page.get_by_role("slider", name="中心 x").input_value(), "-0.9")
        self.assertEqual(self.page.locator("#xmin").input_value(), "-1")
        self.assertTrue(self.page.locator("#cutoff").is_hidden())
        self.assertAlmostEqual(self.sample(3, 4), math.exp(-3.9**2/8))
        self.assertTrue(self.page.evaluate("document.documentElement.scrollWidth <= innerWidth"))
        self.click("復原")
        self.assertEqual(self.page.locator("#cx").input_value(), "0.1")
        self.assertTrue(self.page.locator("#cutoff").is_visible())

    def dimensions(self):
        button = self.page.get_by_role("button", name="圖形參數", exact=True)
        self.assertTrue(button.is_visible(), "缺少圖形參數")
        if button.get_attribute("aria-expanded") != "true":
            button.click()

    def set_sizes(self, **values):
        for key, value in values.items():
            self.page.locator("#dim-"+key).fill(str(value))

    def test_precise_rect_create_at_edge_edit_and_undo(self):
        self.click("清空畫布")
        self.dimensions()
        self.page.locator("#geomType").select_option("rect")
        self.page.locator("#geomMode").select_option("solid")
        self.set_sizes(x=0, y=0, w=9.125, h=0.2)
        self.assertIsNone(self.sample(2, 0.1))
        self.click("建立圖形")
        self.assertIsNotNone(self.sample(0, 0))
        self.assertIsNotNone(self.sample(9.1, 0.2))
        self.assertIsNone(self.sample(9.15, 0.2))
        self.assertIsNone(self.sample(2, 0.22))
        self.assertEqual(self.page.locator("#dim-w").input_value(), "9.125")
        self.set_sizes(w=13)
        self.click("套用尺寸")
        self.assertIn("畫布", self.page.locator("#geomStatus").inner_text())
        self.assertIsNone(self.sample(10, 0.1))
        self.set_sizes(w=7, h=0.15)
        self.click("套用尺寸")
        self.assertIsNone(self.sample(8, 0.1))
        self.assertIsNone(self.sample(4, 0.2))
        self.click("復原")
        self.assertIsNotNone(self.sample(8, 0.1))
        self.assertEqual(self.page.locator("#dim-w").input_value(), "9.125")
        self.click("重做")
        self.assertIsNone(self.sample(8, 0.1))

    def test_precise_dragged_shapes_keep_numeric_dimensions_across_tools(self):
        self.click("清空畫布")
        self.stroke_tool("圓角矩形")
        self.drag((6, 5), (2, 2))
        self.dimensions()
        self.assertEqual(self.page.locator("#dim-x").input_value(), "2")
        self.assertEqual(self.page.locator("#dim-h").input_value(), "3")
        self.set_sizes(r=2)
        self.click("套用尺寸")
        self.assertIn("半徑", self.page.locator("#geomStatus").inner_text())
        self.set_sizes(r=0.3, w=5)
        self.click("套用尺寸")
        self.assertIsNotNone(self.sample(7, 4))
        self.assertIsNone(self.sample(6, 4))
        self.click("油漆桶")
        self.page.mouse.click(*self.position(4, 3))
        self.stroke_tool("圓形")
        self.drag((9, 4), (10, 4))
        self.set_sizes(r=1.25)
        self.click("套用尺寸")
        self.assertIsNotNone(self.sample(10.25, 4))
        self.assertIsNone(self.sample(10, 4))
        self.page.locator("#objects").select_option(index=1)
        self.set_sizes(w=3)
        self.click("套用尺寸")
        self.assertIsNone(self.sample(6.5, 3))
        self.assertIsNotNone(self.sample(4, 3))
        self.assertIsNotNone(self.sample(10.25, 4))

    def test_precise_line_and_curve_edit_endpoints_and_through_point(self):
        self.click("清空畫布")
        self.stroke_tool("直線")
        self.drag((1, 1), (8, 1.4))
        self.dimensions()
        self.set_sizes(y2=1, thickness=0.2)
        self.click("套用尺寸")
        self.assertIsNotNone(self.sample(8, 1))
        self.assertIsNone(self.sample(8, 1.4))
        self.stroke_tool("曲線")
        self.drag((2, 3), (6, 3))
        self.drag((4, 3), (4, 4))
        self.set_sizes(mx=4, my=5, x2=7)
        self.click("套用尺寸")
        self.assertIsNotNone(self.sample(4, 5))
        self.assertIsNotNone(self.sample(7, 3))
        self.assertIsNone(self.sample(4, 4))
        self.assertIsNotNone(self.sample(8, 1))

    def test_precise_edit_after_move_preserves_freehand_and_other_region(self):
        self.start_move()
        self.drag((4, 4), (4, 5))
        self.click("橡皮擦")
        self.page.mouse.click(*self.position(4, 5))
        self.click("畫筆")
        self.page.mouse.click(*self.position(1, 1))
        self.dimensions()
        self.page.locator("#objects").select_option(index=1)
        self.assertEqual(self.page.locator("#dim-y").input_value(), "5")
        self.set_sizes(r=1)
        self.click("套用尺寸")
        self.assertIsNone(self.sample(4, 5))
        self.assertIsNotNone(self.sample(4.8, 5))
        self.assertIsNone(self.sample(5.5, 5))
        self.assertIsNotNone(self.sample(1, 1))
        self.click("區域 B")
        self.assertIsNotNone(self.sample(9, 4))
        self.click("復原")
        self.click("區域 A")
        self.assertIsNotNone(self.sample(5.5, 5))

    def create_block(self, x=2, w=4):
        self.click("清空畫布")
        self.dimensions()
        self.set_sizes(x=x, y=2, w=w, h=2)
        self.click("建立圖形")

    def test_reedit_after_wall_move_retains_both_ends_of_full_width(self):
        self.create_block()
        self.start_move()
        self.drag((3, 3), (0.3, 3))
        self.set_sizes(x=8)
        self.click("套用尺寸")
        for x in (8, 10, 11, 12):
            self.assertIsNotNone(self.sample(x, 3))
        self.assertIsNone(self.sample(0, 3))
        self.click("復原")
        self.assertIsNotNone(self.sample(0, 3))
        self.click("重做")
        self.assertIsNotNone(self.sample(12, 3))

    def test_reedit_wall_contact_is_a_valid_physical_coordinate(self):
        self.create_block(x=2.28)
        self.start_move()
        self.drag((3, 3), (0.3, 3))
        self.assertEqual(self.page.locator("#dim-x").input_value(), "0")
        self.set_sizes(w=3)
        self.click("套用尺寸")
        self.assertIsNotNone(self.sample(0, 3))
        self.assertIsNotNone(self.sample(3, 3))
        self.assertIsNone(self.sample(3.5, 3))

    def test_reedit_divider_keeps_original_filled_side(self):
        self.click("清空畫布")
        self.stroke_tool("直線")
        self.drag((5, 0.05), (5, 7.95))
        self.page.locator("#target").select_option("C")
        self.click("油漆桶")
        self.page.mouse.click(*self.position(2, 4))
        self.click("區域 C")
        self.dimensions()
        self.set_sizes(x=1, x2=1)
        self.click("套用尺寸")
        self.assertIsNotNone(self.sample(0, 4))
        self.assertIsNone(self.sample(2, 4))
        self.assertIsNone(self.sample(12, 4))
        self.set_sizes(y2=7)
        self.click("套用尺寸")
        self.assertIn("填色", self.page.locator("#geomStatus").inner_text())
        self.assertIsNone(self.sample(12, 4))

    def test_reedit_outline_does_not_swallow_a_bucket_seed(self):
        self.click("清空畫布")
        self.stroke_tool("矩形")
        self.drag((2, 2), (6, 4))
        self.click("油漆桶")
        self.page.mouse.click(*self.position(2.1, 3))
        self.dimensions()
        self.set_sizes(thickness=0.4)
        self.click("套用尺寸")
        self.assertIsNotNone(self.sample(4, 3))
        self.assertIsNotNone(self.sample(1.85, 3))
        self.assertIsNone(self.sample(1, 3))

    def test_reedit_preserves_overlapping_part_of_a_freehand_stroke(self):
        self.create_block(w=2)
        self.click("畫筆")
        self.drag((3, 3), (5.5, 3))
        self.set_sizes(w=0.5)
        self.click("套用尺寸")
        for x in (3, 3.8, 5.5):
            self.assertIsNotNone(self.sample(x, 3))
        self.assertIsNone(self.sample(3.8, 2.2))

    def test_mesh_thin_layer_survives_between_two_sample_rows(self):
        self.click("清空畫布")
        self.dimensions()
        self.set_sizes(x=0, y=2, w=12, h=0.005)
        self.click("建立圖形")
        status = self.page.locator("#geomStatus")
        self.assertIn("小於", status.inner_text())
        self.assertEqual(self.page.locator("#dim-h").input_value(), "0.005")
        self.assertIsNotNone(self.sample(4, 2))
        self.set_sizes(y=2.005)
        self.click("套用尺寸")
        self.assertEqual(self.page.locator("#dim-y").input_value(), "2.005")
        self.assertIn("網格", status.inner_text())
        self.assertIsNone(self.sample(4, 2))
        self.assertIsNotNone(self.sample(4, 2.0075))
        self.assertIsNone(self.sample(4, 2.011))
        self.assertTrue(self.page.locator("#clear").is_enabled())
        self.click("復原")
        self.assertIsNotNone(self.sample(4, 2))
        self.click("復原")
        self.assertIsNone(self.sample(4, 2))
        self.click("重做")
        self.click("重做")
        self.assertIsNotNone(self.sample(4, 2.0075))
        self.click("清空畫布")
        self.assertIsNone(self.sample(4, 2.0075))

    def test_mesh_solid_coverage_does_not_round_to_a_nearby_sample(self):
        self.click("清空畫布")
        self.dimensions()
        self.set_sizes(x=2.003, y=0, w=0.005, h=8)
        self.click("建立圖形")
        self.assertIsNotNone(self.sample(2.005, 3))
        self.assertIsNone(self.sample(2, 3))
        self.assertIsNone(self.sample(2.01, 3))
        self.set_sizes(w=1e-18)
        self.click("套用尺寸")
        self.assertTrue(self.page.locator("#geomStatus.warn").is_visible())
        self.assertIsNotNone(self.sample(2.005, 3))

    def solid(self, letter, x, y, w, h):
        self.dimensions()
        self.page.locator("#target").select_option(letter)
        self.page.locator("#objects").select_option(index=0)
        self.page.locator("#geomType").select_option("rect")
        self.set_sizes(x=x, y=y, w=w, h=h)
        self.click("建立圖形")
        self.assertEqual(self.page.locator("#applySize").inner_text(), "套用尺寸")

    def mesh(self, spacing=1, count=2):
        mesh = self.page.evaluate("""([h,m]) => typeof buildMesh === "function"
            ? buildMesh(geometry,h,m) : null""", [spacing, count])
        self.assertIsNotNone(mesh, "無法從實體座標產生二維網格")
        return mesh

    def areas(self, mesh):
        areas = [0.0]*7
        x, y = mesh["x"], mesh["y"]
        self.assertEqual(len(mesh["cells"]), len(y)-1)
        for j, row in enumerate(mesh["cells"]):
            self.assertEqual(len(row), len(x)-1)
            for i, owner in enumerate(row):
                areas[owner] += (x[i+1]-x[i])*(y[j+1]-y[j])
        return areas

    def test_mesh_interfaces_stay_fixed_when_density_changes(self):
        self.click("清空畫布")
        self.solid("A", 0, 0, 12, 4.003)
        self.solid("C", 0, 4.003, 12, 0.005)
        self.solid("E", 4, 4.008, 4, 1)
        for h, count in [(1, 2), (0.3, 5)]:
            mesh = self.mesh(h, count)
            for axis, length in [("x", 12), ("y", 8)]:
                nodes = mesh[axis]
                self.assertEqual((nodes[0], nodes[-1]), (0, length))
                for a, b in zip(nodes, nodes[1:]):
                    self.assertLess(a, b)
                    self.assertLessEqual(b-a, h+1e-12)
            y = mesh["y"]
            lo, hi = y.index(4.003), y.index(4.008)
            self.assertEqual(hi-lo, count)
            for j in range(lo, hi):
                self.assertEqual(set(mesh["cells"][j]), {3})
                self.assertAlmostEqual(y[j+1]-y[j], 0.005/count, delta=1e-12)
            for area, expected in zip(self.areas(mesh), [43.904,48.036,0,0.06,0,4,0]):
                self.assertAlmostEqual(area, expected, delta=1e-10)

    def test_mesh_vertical_layer_and_overpaint_preserve_same_material_ids(self):
        self.click("清空畫布")
        self.solid("A", 0, 0, 12, 8)
        self.solid("B", 0.1, 0, 0.2, 8)
        self.solid("C", 0.3, 0, 0.005, 8)
        self.solid("B", 0.3, 2, 0.005, 4)
        mesh = self.mesh()
        self.assertEqual(mesh["x"][:7], [0, 0.05, 0.1, 0.2, 0.3, 0.3025, 0.305])
        for area, expected in zip(self.areas(mesh), [0,94.36,1.62,0.02,0,0,0]):
            self.assertAlmostEqual(area, expected)

    def test_mesh_moving_a_cutout_cannot_expose_erased_material(self):
        self.click("清空畫布")
        self.solid("A", 0, 0, 4, 4)
        self.solid("B", 1, 1, 2, 2)
        self.start_move()
        self.drag((2, 2), (7, 2))
        self.assertIsNone(self.sample(2, 2))
        self.assertIn("error", self.mesh())
        self.click("復原")
        self.assertAlmostEqual(self.areas(self.mesh())[1], 12)

    def test_mesh_translation_tracks_world_coordinates_on_undo(self):
        self.create_block(x=2.28, w=3)
        self.start_move()
        self.drag((3, 3), (0.3, 3))
        self.assertEqual(self.mesh()["x"][:4], [0, 1, 2, 3])
        self.click("復原")
        self.assertIn(2.28, self.mesh()["x"])
        self.click("重做")
        self.assertAlmostEqual(self.areas(self.mesh())[1], 6)

    def test_mesh_limits_and_sampled_operations_do_not_return_partial_cells(self):
        self.create_block()
        for h, count in [(0.00001, 2), (0, 2), (1, 1.5), (1, 0)]:
            self.assertIn("error", self.mesh(h, count))
        self.click("橡皮擦")
        self.page.mouse.click(*self.position(3, 3))
        self.assertIn("error", self.mesh())
        self.click("復原")
        self.assertAlmostEqual(self.areas(self.mesh())[1], 8)

    def mesh_panel(self):
        button = self.page.get_by_role("button", name="網格預覽", exact=True)
        self.assertTrue(button.is_visible(), "缺少網格預覽")
        button.click()

    def download_mesh(self):
        with self.page.expect_download() as event:
            self.click("匯出網格")
        return json.loads(event.value.path().read_text(encoding="utf-8"))

    def test_mesh_ui_demo_focus_export_and_undo(self):
        self.mesh_panel()
        self.assertIn("曲", self.page.locator("#meshStatus").inner_text())
        self.example("載入 5 nm 範例")
        metrics = self.page.locator("#bandMetrics")
        self.assertIn("5 nm", metrics.inner_text())
        self.assertIn("5 格", metrics.inner_text())
        self.assertIn("1 nm", metrics.inner_text())
        self.assertTrue(self.page.locator("#meshGrid").is_visible())
        detail = self.page.locator("#meshDetail")
        self.assertEqual(detail.evaluate("""c => [...c.getContext("2d")
            .getImageData(c.width*0.1,c.height*0.5,1,1).data]"""), [144,224,202,255])
        data = self.download_mesh()
        self.assertEqual(data["unit"], "μm")
        self.assertEqual(data["regions"]["3"], {"id": "C", "material": "SiO₂"})
        self.assertAlmostEqual(self.areas(data)[3], 0.06)
        self.assertEqual(data["y"][9:15], [4.003,4.004,4.005,4.006,4.007,4.008])
        self.assertEqual(data["cells"][0][0], 1)
        self.assertEqual(data["cells"][-1][-1], 0)
        self.assertEqual(data["cells"][14][12], 5)
        self.click("復原")
        self.assertIn("曲", self.page.locator("#meshStatus").inner_text())
        self.assertIsNotNone(self.sample(4, 4))
        self.click("重做")
        self.assertIn("5 nm", metrics.inner_text())

    def test_mesh_ui_density_changes_do_not_discard_geometry_or_show_stale_grid(self):
        self.click("清空畫布")
        self.solid("C", 0, 4.003, 12, 0.005)
        self.mesh_panel()
        h = self.page.locator("#meshStep")
        count = self.page.locator("#meshCount")
        h.fill("0.000001")
        self.assertTrue(self.page.locator("#meshGrid").is_hidden())
        self.assertTrue(self.page.locator("#meshSave").is_disabled())
        self.assertIn("過密", self.page.locator("#meshStatus").inner_text())
        h.fill("1")
        count.fill("2")
        self.assertIn("2.5 nm", self.page.locator("#bandMetrics").inner_text())
        self.set_sizes(h=0.008)
        self.click("套用尺寸")
        self.assertIn("8 nm", self.page.locator("#bandMetrics").inner_text())
        self.click("銅")
        self.assertEqual(self.download_mesh()["regions"]["3"]["material"], "Cu")
        self.click("復原")
        self.click("復原")
        self.assertIn("2.5 nm", self.page.locator("#bandMetrics").inner_text())
        self.click("畫筆")
        self.page.mouse.click(*self.position(1, 1))
        self.assertIn("實心", self.page.locator("#meshStatus").inner_text())
        self.assertTrue(self.page.locator("#meshSave").is_disabled())
        self.click("復原")
        self.assertTrue(self.page.locator("#meshSave").is_enabled())
        self.click("清空畫布")
        self.assertTrue(self.page.locator("#meshDetail").is_hidden())

    def test_mesh_ui_vertical_focus_and_small_touch_layout(self):
        self.click("清空畫布")
        self.solid("C", 2.003, 0, 0.005, 8)
        self.click("區域 C")
        self.page.set_viewport_size({"width":320, "height":800})
        self.mesh_panel()
        band = self.page.locator("#meshBand")
        self.assertIn("x", band.locator("option:checked").inner_text())
        self.assertIn("5 nm", self.page.locator("#bandMetrics").inner_text())
        band.select_option(index=0)
        self.assertIn("2003 nm", self.page.locator("#bandMetrics").inner_text())
        self.assertTrue(self.page.evaluate("document.documentElement.scrollWidth<=innerWidth"))
        self.page.locator("#meshToggle").tap()
        self.assertTrue(self.page.locator("#meshGrid").is_hidden())
        self.assertIsNotNone(self.sample(2.005, 3))

    def test_mesh_drag_keeps_plot_still_and_releases_preview_after_collision(self):
        self.mesh_panel()
        self.start_move()
        x, y = self.position(4,4)
        top = self.canvas.bounding_box()["y"]
        mouse = self.page.mouse
        mouse.move(x,y)
        mouse.down()
        mouse.move(*self.position(4,5))
        self.assertAlmostEqual(self.canvas.bounding_box()["y"], top, delta=1)
        self.assertTrue(self.page.locator("#meshSave").is_disabled())
        mouse.up()
        self.assertNotIn("error", self.mesh())
        self.assertEqual(self.sample(4,5), math.exp(-1/8))
        self.drag((4,5), (7,4))
        self.assertTrue(self.page.locator("#meshGrid").is_visible())
        self.assertTrue(self.page.locator("#meshSave").is_enabled())
        self.assertNotIn("error", self.mesh())
        self.click("復原")
        self.assertIsNotNone(self.sample(4,6.5))
        self.click("復原")
        self.assertIsNone(self.sample(4,6.5))

    def test_mesh_detail_samples_true_cell_centres_in_both_orientations(self):
        self.mesh_panel()
        self.example("載入 5 nm 範例")
        self.click("區域 C")
        detail = self.page.locator("#meshDetail")
        detail.tap(position={"x": 9, "y": 45})
        self.assertIn("4.0055", self.page.locator("#coords").inner_text())
        self.assertIn("SiO₂", self.page.locator("#owner").inner_text())
        self.assertNotEqual(self.page.locator("#value").inner_text(), "未作用")
        self.click("清空畫布")
        self.solid("C", 2.003, 0, 0.005, 8)
        self.page.set_viewport_size({"width":390, "height":800})
        detail.tap(position={"x": 9, "y": 45})
        self.assertIn("2.0055", self.page.locator("#coords").inner_text())
        self.assertIn("SiO₂", self.page.locator("#owner").inner_text())

    def test_mesh_wall_limits_include_unsampled_parts_of_the_same_region(self):
        self.click("清空畫布")
        self.solid("A", 2, 2, 1, 1)
        self.solid("A", 10.003, 0, 0.005, 8)
        self.start_move()
        self.drag((2.5,2.5), (6.5,2.5))
        mesh = self.mesh()
        self.assertAlmostEqual(self.areas(mesh)[1], 1.04)
        self.page.locator("#objects").select_option(index=1)
        left = float(self.page.locator("#dim-x").input_value())
        self.page.locator("#objects").select_option(index=2)
        thin = float(self.page.locator("#dim-x").input_value())
        self.assertGreater(left, 3.97)
        self.assertAlmostEqual(thin-left, 8.003)
        self.click("復原")
        self.solid("B", 11, 0, 1, 8)
        self.start_move()
        self.drag((2.5,2.5), (6.5,2.5))
        self.assertAlmostEqual(self.areas(self.mesh())[1], 1.04)
        self.assertIsNone(self.sample(2.5, 2.5))
        self.assertEqual(self.page.evaluate("scene.map(f=>f.x)"), [2.992, 10.995, 11])

    def test_mesh_tiny_circle_uses_physical_radius_at_the_cell_centre(self):
        self.click("清空畫布")
        self.dimensions()
        self.page.locator("#geomType").select_option("circle")
        self.set_sizes(x=3, y=4, r=0.000001)
        self.click("建立圖形")
        self.assertIsNotNone(self.sample(3,4.000001))
        self.assertIsNone(self.sample(3,4.0000012))
        mesh = self.mesh(count=5)
        i, j = mesh["x"].index(2.999999), mesh["y"].index(3.999999)
        self.assertEqual(mesh["cells"][j][i], 0)
        self.assertEqual(mesh["cells"][j+2][i+2], 1)

    def test_mesh_follow_and_undo_keep_a_fractional_wall_displacement(self):
        self.create_block(x=2.00345678, w=3)
        self.follow_region()
        self.start_move()
        self.drag((3,3), (0.2,3))
        self.assertAlmostEqual(self.page.evaluate("parameters.cx"), 1.99654322, delta=1e-11)
        self.click("復原")
        self.assertAlmostEqual(self.page.evaluate("parameters.cx"), 4, delta=1e-11)
        self.assertEqual(self.page.locator("#dim-x").input_value(), "2.00345678")

    def stroke_tool(self, tool):
        self.click(tool)
        self.page.locator("#drawingStyle").select_option("ink")

    def draw_points(self, tool, *points):
        self.click(tool)
        for point in points:
            self.page.mouse.click(*self.position(*point))

    def test_cad_clicks_have_no_material_thickness_and_cancel_cleanly(self):
        self.click("清空畫布")
        self.draw_points("直線", (2, 3))
        self.page.mouse.move(*self.position(7, 3))
        self.assertTrue(self.page.locator("#width").is_hidden())
        self.assertTrue(self.page.locator("#undo").is_enabled())
        self.click("復原")
        self.assertTrue(self.page.locator("#clear").is_disabled())
        self.draw_points("直線", (2, 3), (7, 3))
        self.assertTrue(self.page.locator("#clear").is_enabled())
        self.assertIsNone(self.sample(4, 3))
        self.dimensions()
        self.assertEqual(self.page.locator("#dim-x2").input_value(), "7")
        self.assertTrue(self.page.locator("#dim-thickness").is_hidden())
        mesh = self.mesh()
        self.assertEqual(self.areas(mesh)[1], 0)
        self.assertIn(3, mesh["y"])
        self.click("復原")
        self.assertTrue(self.page.locator("#clear").is_disabled())
        self.click("重做")
        self.assertFalse(self.page.locator("#clear").is_disabled())

    def test_cad_rectangle_fill_follows_edit_and_no_pen_overhang(self):
        self.click("清空畫布")
        self.draw_points("矩形", (6, 5), (2, 2))
        self.assertTrue(self.page.locator("#clear").is_enabled())
        self.assertIsNone(self.sample(4, 5))
        self.draw_points("油漆桶", (4, 3))
        self.assertIsNotNone(self.sample(2.00001, 3))
        self.assertIsNone(self.sample(1.99999, 3))
        self.assertAlmostEqual(self.areas(self.mesh())[1], 12)
        self.dimensions()
        self.set_sizes(x=6, y=4.003, w=5, h=0.005)
        self.click("套用尺寸")
        self.assertIsNotNone(self.sample(7, 4.005))
        self.assertIsNone(self.sample(4, 3))
        self.assertAlmostEqual(self.areas(self.mesh(0.25,5))[1], 0.025)
        self.click("復原")
        self.assertAlmostEqual(self.areas(self.mesh())[1], 12)
        self.click("復原")
        self.assertAlmostEqual(self.areas(self.mesh())[1], 0)
        self.click("重做")
        self.assertIsNotNone(self.sample(4, 3))

    def test_cad_snap_closes_mixed_curve_and_line_loop(self):
        self.click("清空畫布")
        self.draw_points("直線", (2, 2), (8, 2))
        self.draw_points("曲線", (8.05, 2.02), (2.04, 2), (5, 5))
        self.click("油漆桶")
        self.page.locator("#closed").check()
        self.page.mouse.click(*self.position(5, 4))
        self.assertIsNotNone(self.sample(5, 4))
        self.assertIsNone(self.sample(1, 1))
        self.assertIsNone(self.sample(5, 5.01))
        mesh = self.mesh(0.1, 2)
        self.assertTrue(mesh["curved"])
        self.assertAlmostEqual(self.areas(mesh)[1], 12, delta=0.12)
        self.dimensions()
        self.assertEqual(self.page.locator("#dim-x").input_value(), "8")
        self.set_sizes(y2=3)
        self.click("套用尺寸")
        self.assertIn("填色", self.page.locator("#geomStatus").inner_text())
        self.assertIsNotNone(self.sample(5, 4))

    def test_cad_dividers_cross_and_fill_independent_materials_to_frame(self):
        self.click("清空畫布")
        self.draw_points("直線", (3, 0.05), (3, 7.98))
        self.draw_points("直線", (0.05, 5), (11.98, 5))
        self.draw_points("油漆桶", (2, 2))
        self.page.locator("#target").select_option("B")
        self.draw_points("油漆桶", (5, 6))
        self.assertIsNone(self.sample(4, 4))
        self.assertIsNotNone(self.sample(1, 4))
        self.assertIsNone(self.sample(1, 6))
        self.click("區域 B")
        self.assertIsNotNone(self.sample(4, 6))
        mesh = self.mesh()
        for got, want in zip(self.areas(mesh), [54,15,27,0,0,0,0]):
            self.assertAlmostEqual(got, want)

    def test_cad_nested_circles_and_exterior_keep_holes(self):
        self.click("清空畫布")
        self.draw_points("圓形", (6, 4), (9, 4), (6, 4), (7, 4))
        self.draw_points("油漆桶", (8, 4))
        self.assertIsNotNone(self.sample(8, 4))
        self.assertIsNone(self.sample(6, 4))
        self.assertIsNone(self.sample(1, 1))
        self.assertAlmostEqual(self.areas(self.mesh(0.05,2))[1], 8*math.pi, delta=0.12)
        self.page.locator("#target").select_option("C")
        self.draw_points("油漆桶", (1, 1))
        self.click("區域 C")
        self.assertIsNotNone(self.sample(0,0))
        self.assertIsNone(self.sample(6, 4))
        self.click("復原")
        self.assertIsNone(self.sample(0,0))

    def edges_panel(self):
        button = self.page.get_by_role("button", name="邊界條件", exact=True)
        self.assertTrue(button.is_visible(), "缺少邊界條件")
        if button.get_attribute("aria-expanded") != "true":
            button.click()

    def assign_edge(self, point, kind, value):
        self.edges_panel()
        self.page.mouse.click(*self.position(*point))
        self.page.locator("#edgeKind").select_option(kind)
        self.page.locator("#edgeValue").fill(str(value))
        self.click("套用條件")

    def test_cad_edges_select_one_side_and_export_aligned_grid_ranges(self):
        self.click("清空畫布")
        self.draw_points("矩形", (2, 1), (8, 6))
        self.draw_points("油漆桶", (4, 3))
        self.assign_edge((4, 6), "potential", 0)
        self.assign_edge((2, 4), "surfaceCharge", -0.00015)
        self.mesh_panel()
        data = self.download_mesh()
        self.assertAlmostEqual(self.areas(data)[1], 30)
        self.assertEqual(len(data["boundaries"]), 2)
        top, left = data["boundaries"]
        self.assertEqual((top["value"], top["unit"]), (0, "V"))
        self.assertEqual((left["value"], left["unit"]), (-0.00015, "C/m²"))
        for edge, axis, location, lo, hi in [(top, "y", 6, 2, 8), (left, "x", 2, 1, 6)]:
            g = edge["grid"]
            self.assertEqual(g["axis"], axis)
            self.assertEqual(data[axis][g["index"]], location)
            across = data["y" if axis == "x" else "x"]
            self.assertEqual((across[g["first"]], across[g["last"]]), (lo, hi))
        self.click("復原")
        self.assertEqual(self.download_mesh()["boundaries"], [top])
        self.click("重做")
        self.dimensions()
        self.set_sizes(w=7)
        self.click("套用尺寸")
        self.assertEqual(self.download_mesh()["boundaries"][0]["points"], [[9,6],[2,6]])
        self.click("清空畫布")
        self.draw_points("直線", (2, 3), (5, 3))
        self.assertEqual(self.download_mesh()["boundaries"], [])

    def test_cad_edges_diagonal_annotation_and_reject_blanks(self):
        self.click("清空畫布")
        self.draw_points("直線", (1, 1), (5, 5))
        self.assign_edge((3, 3), "potential", 1.2)
        self.mesh_panel()
        self.page.locator("#edgeValue").fill("")
        self.click("套用條件")
        self.assertTrue(self.page.locator("#edgeStatus.warn").is_visible())
        data = self.download_mesh()
        self.assertEqual(data["boundaries"][0]["value"], 1.2)
        self.assertIsNone(data["boundaries"][0]["grid"])
        self.assertEqual(data["boundaries"][0]["points"], [[1,1],[5,5]])
        self.assertEqual(self.areas(data)[1], 0)
        self.page.locator("#edgeKind").select_option("none")
        self.click("套用條件")
        self.assertEqual(self.download_mesh()["boundaries"], [])

    def test_cad_edges_coincident_segments_do_not_get_conflicting_values(self):
        self.click("清空畫布")
        self.draw_points("直線", (2, 1), (7, 1))
        self.draw_points("直線", (5, 1), (9, 1))
        self.assign_edge((3,1), "potential", 0)
        self.assign_edge((8,1), "potential", 1)
        self.assertIn("重疊", self.page.locator("#edgeStatus").inner_text())
        self.mesh_panel()
        self.assertEqual(len(self.download_mesh()["boundaries"]), 1)

    def test_cad_source_aware_grid_follows_narrow_gaussian_and_gate(self):
        self.click("清空畫布")
        self.draw_points("矩形", (1, 1), (9, 7))
        self.draw_points("油漆桶", (4, 3))
        self.mesh_panel()
        initial = self.download_mesh()
        self.page.locator("#sigma").fill("0.1")
        self.page.locator("#cx").fill("3.7")
        self.page.locator("#xGate").check()
        self.page.locator("#xmin").fill("3.6")
        mesh = self.download_mesh()
        self.assertGreater(len(mesh["x"]), len(initial["x"]))
        self.assertIn(3.6, mesh["x"])
        self.assertIn(3.7, mesh["x"])
        self.assertLessEqual(mesh["x"][mesh["x"].index(3.7)+1]-3.7, 0.025000001)
        self.assertAlmostEqual(self.areas(mesh)[1], 48)
        self.assertEqual(mesh["source"]["scope"], "A")
        self.assertEqual(mesh["source"]["xmin"], 3.6)
        self.assertEqual(mesh["source"]["sigma"], 0.1)
        self.page.locator("#layer").uncheck()
        self.assertEqual(self.download_mesh(), mesh)
        self.page.locator("#sourceAware").uncheck()
        self.assertEqual(self.download_mesh()["x"], initial["x"])

    def test_cad_bucket_fills_a_subpixel_gap_from_mesh_detail(self):
        self.click("清空畫布")
        self.draw_points("矩形", (1, 2), (10, 4))
        self.assertTrue(self.page.locator("#clear").is_enabled())
        self.dimensions()
        self.set_sizes(y=2.003, h=0.005)
        self.click("套用尺寸")
        self.mesh_panel()
        self.click("油漆桶")
        self.page.locator("#meshDetail").tap(position={"x": 200,"y": 45})
        self.assertIsNotNone(self.sample(4, 2.005))
        self.assertIsNone(self.sample(4, 2))
        self.assertAlmostEqual(self.areas(self.download_mesh())[1], 0.045)

    def test_cad_painted_bucket_mesh_preserves_sampled_area_and_ids(self):
        self.click("清空畫布")
        self.stroke_tool("矩形")
        self.drag((2, 2), (5, 6))
        self.page.locator("#target").select_option("B")
        self.draw_points("油漆桶", (3, 4))
        self.mesh_panel()
        self.assertTrue(self.page.locator("#meshSave").is_enabled())
        data = self.download_mesh()
        self.assertTrue(data["sampled"])
        self.assertIn("取樣", self.page.locator("#meshStatus").inner_text())
        self.assertTrue(self.page.locator("#meshCount").is_hidden())
        self.assertEqual(data["minimum"], 1)
        counts = self.page.evaluate("[1,2].map(id=>regions.filter(n=>n===id).length)")
        for i, expected in enumerate(counts, start=1):
            self.assertGreater(expected, 0)
            self.assertAlmostEqual(self.areas(data)[i], expected/3600, delta=1e-9)

    def test_cad_mixed_pen_bucket_stays_inside_boundary_with_explicit_sampled_export(self):
        self.click("清空畫布")
        self.draw_points("矩形", (1, 2), (6, 5))
        self.draw_points("畫筆", (10, 4))
        self.page.locator("#target").select_option("C")
        self.draw_points("油漆桶", (4, 3))
        self.click("區域 C")
        self.assertIsNotNone(self.sample(3, 3))
        self.assertIsNone(self.sample(8, 4))
        self.mesh_panel()
        self.assertTrue(self.page.locator("#meshSave").is_disabled())
        self.assertTrue(self.page.locator("#sampleGrid").is_visible())
        self.page.locator("#sampleGrid").check()
        self.assertTrue(self.download_mesh()["sampled"])
        self.click("復原")
        self.click("復原")
        self.assertFalse(self.download_mesh()["sampled"])

    def test_cad_numeric_new_line_is_a_zero_width_boundary(self):
        self.click("清空畫布")
        self.click("直線")
        self.dimensions()
        self.assertTrue(self.page.locator("#dim-thickness").is_hidden())
        self.set_sizes(x=1, y=3, x2=9, y2=3)
        self.click("建立圖形")
        self.assertIsNone(self.sample(5,3))
        self.assertIn(3, self.mesh()["y"])

    def test_cad_move_single_face_keeps_condition_geometry_and_fill_together(self):
        self.click("清空畫布")
        self.draw_points("矩形", (1, 1), (5, 4))
        self.draw_points("油漆桶", (2, 3))
        self.assign_edge((3,4), "potential", 0.7)
        self.start_move()
        self.drag((2,3), (6,5))
        self.assertIsNone(self.sample(2,3))
        self.assertIsNotNone(self.sample(6,5))
        self.assertNotIn("error", self.mesh())
        self.mesh_panel()
        mesh = self.download_mesh()
        self.assertEqual(mesh["boundaries"][0]["points"], [[9,6],[5,6]])
        self.assertAlmostEqual(self.areas(mesh)[1], 12)
        self.click("復原")
        self.assertIsNotNone(self.sample(2,3))
        self.assertEqual(self.download_mesh()["boundaries"][0]["points"], [[5,4],[1,4]])

    def test_cad_diameter_snap_reuses_roundoff_close_junctions(self):
        self.click("清空畫布")
        self.draw_points("圓形", (6,4), (9,4))
        self.draw_points("直線", (3.02,3.68), (8.98,4.32))
        self.draw_points("油漆桶", (6,6))
        self.assertIsNone(self.sample(6,2))
        self.assertIsNotNone(self.sample(6,6))
        self.assertNotIn("error", self.mesh())

    def test_cad_condition_collision_keeps_last_valid_preview(self):
        self.create_block()
        self.assign_edge((4,2), "potential", 0)
        self.assign_edge((4,0.05), "potential", 1)
        self.start_move()
        mouse = self.page.mouse
        mouse.move(*self.position(4,3))
        mouse.down()
        mouse.move(*self.position(4,1.5))
        self.assertEqual(self.page.evaluate("scene[0].y"), 0.5)
        mouse.move(*self.position(4,0.2))
        mouse.up()
        self.assertIn("重疊", self.page.locator("#tip").inner_text())
        self.assertEqual(self.page.evaluate("scene[0].y"), 0.5)
        self.assertEqual(self.page.evaluate("conditions.size"), 2)
        self.click("復原")
        self.assertIsNotNone(self.sample(4,3))
        self.assertIsNone(self.sample(4,1))

    def test_cad_marked_straight_edge_on_rounded_solid_has_grid_range(self):
        self.click("清空畫布")
        self.dimensions()
        self.page.locator("#geomType").select_option("rounded")
        self.set_sizes(x=2,y=2,w=4,h=2,r=0.33)
        self.click("建立圖形")
        self.assign_edge((4,2), "potential", 0.3)
        self.mesh_panel()
        data = self.download_mesh()
        self.assertIn(2.33, data["x"])
        self.assertIn(5.67, data["x"])
        self.assertIsNotNone(data["boundaries"][0]["grid"])

    def test_cad_filled_rectangle_stops_at_wall_without_losing_face(self):
        self.click("清空畫布")
        self.draw_points("矩形", (2, 2), (6, 5))
        self.draw_points("油漆桶", (3, 3))
        self.start_move()
        self.drag((3, 3), (0.2, 4))
        self.assertIsNotNone(self.sample(0.1, 4))
        self.assertIsNone(self.sample(5.5, 4))
        self.assertAlmostEqual(self.areas(self.mesh())[1], 12)

    def test_cad_rounded_corner_touch_and_bucket(self):
        self.open_page(viewport={"width": 375, "height": 812})
        self.click("清空畫布")
        self.click("圓角矩形")
        for xy in [(2, 1), (10, 7)]:
            self.page.touchscreen.tap(*self.position(*xy))
        self.click("油漆桶")
        self.page.locator("#closed").check()
        self.page.touchscreen.tap(*self.position(6, 4))
        self.assertIsNotNone(self.sample(6, 4))
        self.assertIsNone(self.sample(1, 4))
        self.assertTrue(self.mesh()["curved"])

    def open_frame(self):
        toggle = self.page.locator("#domainToggle")
        self.assertEqual(toggle.count(), 1, "缺少畫布範圍")
        if toggle.get_attribute("aria-expanded") != "true":
            toggle.click()

    def new_frame(self, x0, x1, y0, y1):
        self.open_frame()
        for key, value in zip(["X0", "X1", "Y0", "Y1"], [x0, x1, y0, y1]):
            self.page.locator("#extent"+key).fill(str(value))
        self.click("建立空白畫布")

    def test_plate_draw_export_and_solve_from_actual_download(self):
        from examples.parallel_plate import DEFAULT_MESH, read_plate, solve

        self.new_frame(0, 3, -1, 1)
        self.page.locator("#amp").fill("0")
        self.draw_points("直線", (0.03, 4), (11.97, 4))
        for area, y in [("C", 2), ("D", 6)]:
            self.page.locator("#target").select_option(area)
            self.draw_points("油漆桶", (6, y))
        self.assign_edge((6, 0.05), "potential", 0)
        self.assign_edge((6, 7.95), "potential", 1)
        self.assign_edge((6, 4), "surfaceCharge", 2e-5)
        self.mesh_panel()
        data = self.download_mesh()
        self.assertEqual(data, json.loads(DEFAULT_MESH.read_text(encoding="utf-8")))
        plate = read_plate(data)
        result = solve(plate)
        self.assertLess(result.errors["potential"], 1e-12)
        self.assertAlmostEqual(sum(result.charges), -6e-11, delta=1e-21)
        self.page.locator("#meshStep").fill("0.2")
        coarser = read_plate(self.download_mesh())
        self.assertLess(coarser.normal.n_edges, plate.normal.n_edges)
        self.assertAlmostEqual(solve(coarser).phi[coarser.interface, 0],
                               result.phi[plate.interface, 0], delta=1e-12)

    def test_section_gss_range_points_mesh_and_history(self):
        self.open_frame()
        self.example("圖 12.21")
        self.click("建立空白畫布")
        rect = self.canvas.bounding_box()
        self.assertAlmostEqual(rect["width"]/rect["height"], 3, delta=0.002)
        self.assertEqual(self.page.locator("#cy").get_attribute("min"), "-2")
        self.draw_points("直線", (0, 4), (11.98, 4))
        self.draw_points("油漆桶", (4, 6))
        self.assertIsNotNone(self.sample(1, -0.5))
        self.assertIsNone(self.sample(1, -1.5))
        self.assign_edge((3,4), "potential", 0)
        self.mesh_panel()
        data = self.download_mesh()
        self.assertEqual((data["x"][0],data["x"][-1],data["y"][0],data["y"][-1]), (0,6,-2,0))
        self.assertAlmostEqual(self.areas(data)[1], 6)
        self.assertEqual(data["boundaries"][0]["points"], [[0,-1],[6,-1]])
        self.assertEqual(data["y"][data["boundaries"][0]["grid"]["index"]], -1)
        for _ in range(4):
            self.click("復原")
        self.assertIsNotNone(self.sample(4,4))
        self.assertEqual(self.download_mesh()["y"][-1], 8)
        self.click("重做")
        self.assertIsNone(self.sample(4,4))

    def test_section_custom_frame_negative_x_ink_cad_source_and_validation(self):
        self.new_frame(-3, 1, 3, 9)
        self.draw_points("矩形", (3, 2), (9, 6))
        self.draw_points("油漆桶", (6, 4))
        self.assertAlmostEqual(self.areas(self.mesh())[1], 6)
        self.assertIsNotNone(self.sample(-1,6))
        self.page.locator("#cx").fill("-1")
        self.page.locator("#cy").fill("6")
        self.assertEqual(self.sample(-1, 6), 1)
        self.new_frame(5, 5, 0, 6)
        self.assertEqual(self.sample(-1, 6), 1)
        self.assertTrue(self.page.locator("#extentStatus.warn").is_visible())
        self.click("清空畫布")
        self.draw_points("畫筆", (6, 4))
        self.assertIsNotNone(self.sample(-1,6))
        self.mesh_panel()
        data = self.download_mesh()
        self.assertTrue(data["sampled"])
        self.assertEqual([data["x"][0], data["y"][-1]], [-3, 9])
        self.assertAlmostEqual(sum(self.areas(data)), 24)

    def test_section_erase_one_side_and_repair_ring(self):
        self.click("清空畫布")
        self.draw_points("矩形", (2,2), (8,6))
        self.draw_points("油漆桶", (4,3))
        self.assign_edge((4,6), "potential", 1)
        self.assign_edge((2,4), "potential", 0)
        self.assertEqual(self.page.locator('[data-tool="trim"]').count(), 1)
        self.draw_points("擦除 CAD", (4,6))
        self.assertIsNone(self.sample(4,3))
        self.mesh_panel()
        self.assertEqual([c["value"] for c in self.download_mesh()["boundaries"]], [0])
        self.click("復原")
        self.assertAlmostEqual(self.areas(self.mesh())[1], 24)
        self.assertEqual(len(self.download_mesh()["boundaries"]), 2)
        self.click("重做")
        self.draw_points("直線", (2,6), (8,6))
        self.draw_points("油漆桶", (4,3))
        self.assertAlmostEqual(self.areas(self.mesh())[1], 24)

    def test_section_erase_only_cad_and_preserve_other_face(self):
        self.click("清空畫布")
        self.draw_points("直線", (1,2), (5,2))
        self.draw_points("矩形", (6,1), (9,4))
        self.draw_points("油漆桶", (7,2))
        self.assertEqual(self.page.locator('[data-tool="trim"]').count(), 1)
        self.draw_points("擦除 CAD", (3,2), (0.01,4))
        self.assertEqual(self.page.evaluate("paths.filter(e=>e.i>=0).length"), 4)
        self.assertAlmostEqual(self.areas(self.mesh())[1], 9)
        self.click("復原")
        self.assertEqual(self.page.evaluate("paths.filter(e=>e.i>=0).length"), 5)

    def upload_section(self, drawing):
        # PNG fixture produced locally. y increases downwards in the input.
        data = self.page.evaluate("""()=>{
            const canvas=document.createElement('canvas');
            canvas.width=360; canvas.height=240;
            const c=canvas.getContext('2d');
            c.fillStyle='#eee'; c.fillRect(0,0,360,240);
        """+drawing+"""
            return canvas.toDataURL().split(',')[1];
        }""")
        self.assertEqual(self.page.locator("#photoToggle").count(), 1, "缺少剖面影像")
        if self.page.locator("#photoToggle").get_attribute("aria-expanded") != "true":
            self.click("剖面影像")
        self.page.locator("#photoFile").set_input_files({
            "name": "section.png", "mimeType": "image/png", "buffer": base64.b64decode(data)
        })
        self.page.wait_for_function("!document.getElementById('photoClear').disabled")

    def test_section_photo_rectangle_vectorize_fill_trim_and_undo(self):
        self.click("清空畫布")
        self.upload_section("c.fillStyle='#333'; c.fillRect(60,60,240,120);")
        self.assertTrue(self.page.locator("#photoLayer").is_visible())
        self.assertEqual(self.page.evaluate("scene.length"), 0)
        self.click("轉成 CAD")
        self.assertTrue(4 <= self.page.evaluate("scene.length") <= 12)
        self.assertTrue(self.page.evaluate("scene.every(f=>f.boundary && f.kind==='line')"))
        self.assertIsNone(self.sample(6,4))
        self.draw_points("油漆桶", (6,4))
        self.assertIsNone(self.sample(1,1))
        self.assertAlmostEqual(self.areas(self.mesh())[1], 32, delta=1.5)
        self.click("移除底圖")
        self.assertTrue(self.page.locator("#photoLayer").is_hidden())
        self.draw_points("擦除 CAD", (6,6))
        self.assertIsNone(self.sample(6,4))
        self.click("復原")
        self.assertIsNotNone(self.sample(6,4))
        self.click("復原")
        self.click("復原")
        self.assertEqual(self.page.evaluate("scene.length"), 0)
        self.click("重做")
        self.assertTrue(self.page.evaluate("scene.length>=4"))

    def test_section_photo_noisy_layers_world_coordinates_and_threshold(self):
        self.new_frame(-1, 5, -2, 0)
        self.upload_section("""
            c.fillStyle='#555'; c.fillRect(0,0,360,60);
            c.fillStyle='#999'; c.fillRect(0,60,360,90);
            for(let i=0;i<6000;i++){
                c.fillStyle=i%2?'#0002':'#fff2';
                c.fillRect((i*103)%360,(i*67)%240,1,1);
            }
        """)
        self.page.locator("#photoStretch").check()
        self.page.locator("#sensitivity").fill("1")
        self.assertTrue(self.page.locator("#traceApply").is_disabled())
        self.page.locator("#sensitivity").fill("75")
        self.click("轉成 CAD")
        self.assertTrue(self.page.evaluate("scene.length>=2"))
        self.draw_points("油漆桶", (6,5))
        self.assertIsNotNone(self.sample(2,-1))
        self.assertIsNone(self.sample(2,-0.25))
        self.assertIsNone(self.sample(2,-1.5))
        self.assertAlmostEqual(self.areas(self.mesh())[1], 4.5, delta=0.18)
        self.mesh_panel()
        self.assertFalse(self.download_mesh()["sampled"])

    def test_section_photo_blank_and_corrupt_leave_drawing_intact(self):
        self.upload_section("")
        self.assertTrue(self.page.locator("#traceApply").is_disabled())
        self.assertIn("未找到", self.page.locator("#photoStatus").inner_text())
        self.page.locator("#photoFile").set_input_files({
            "name":"bad.png", "mimeType":"image/png", "buffer":b"not PNG"
        })
        self.page.wait_for_function("document.getElementById('photoStatus').innerText.includes('無法讀取')")
        self.assertIsNotNone(self.sample(4,4))
        self.assertTrue(self.page.locator("#traceApply").is_disabled())

    def test_section_erase_inner_edge_never_spreads_outer_material(self):
        self.click("清空畫布")
        self.draw_points("矩形", (1,1), (11,7), (4,3), (8,5))
        self.draw_points("油漆桶", (3,4))
        self.assertAlmostEqual(self.areas(self.mesh())[1], 52)
        self.draw_points("擦除 CAD", (6,5))
        self.assertIsNone(self.sample(6,4))
        self.assertIn("撤回", self.page.locator("#tip").inner_text())
        self.click("復原")
        self.assertAlmostEqual(self.areas(self.mesh())[1], 52)

    def test_section_extreme_frame_snap_and_numeric_display(self):
        self.new_frame(0,6000,-2000,0)
        self.draw_points("直線", (0.02,4), (11.98,4))
        self.draw_points("油漆桶", (6,6))
        self.assertIsNone(self.sample(3000, -1500))
        self.assertIsNotNone(self.sample(3000, -500))
        self.new_frame(0,1e-6,0,1e-6)
        self.assertEqual(float(self.page.locator("#cy").input_value()), 5e-7)

    def test_section_soft_noisy_edge_detected_by_default(self):
        self.click("清空畫布")
        self.upload_section("""
            c.fillStyle='#999'; c.fillRect(0,0,360,240);
            c.filter='blur(5px)';
            c.fillStyle='#666'; c.fillRect(-40,100,440,180);
            const img=c.getImageData(0,0,360,240);
            let seed=42;
            for(let i=0;i<img.data.length;i+=4){
                seed=seed*16807%2147483647;
                const v=18*(seed/2147483647-0.5);
                for(let j=i;j<i+3;j++) img.data[j]+=v;
            }
            c.putImageData(img,0,0);
        """)
        length = self.page.evaluate("candidates.reduce((s,f)=>s+Math.abs(f.x2-f.x),0)")
        self.assertGreater(length, 9)
        self.assertIn("section.png", self.page.locator("#photoPanel").inner_text())

    def test_section_decimal_frame_corners(self):
        self.new_frame(0, 0.3, 0, 0.3)
        self.draw_points("矩形", (4, 2), (11.98, 7.98))
        self.draw_points("油漆桶", (6, 4))
        self.assertIsNone(self.sample(0.05, 0.15))
        self.assertAlmostEqual(self.areas(self.mesh())[1], 0.045)

    def test_section_photo_t_junction_splits_top_half(self):
        self.click("清空畫布")
        self.upload_section("""
            c.fillStyle='#222';c.fillRect(0,80,360,160);
            c.fillStyle='#999';c.fillRect(0,0,180,80);
        """)
        self.click("轉成 CAD")
        self.draw_points("油漆桶", (3, 7))
        self.assertIsNone(self.sample(9, 7))
        self.assertAlmostEqual(self.areas(self.mesh())[1], 16, delta=0.5)

    def test_section_offset_frame_upper_corner_stays_inside(self):
        self.new_frame(100000, 100006, 900000, 900002)
        self.draw_points("油漆桶", (6, 4))
        self.assertIsNotNone(self.sample(100006, 900002))
        self.assertAlmostEqual(self.areas(self.mesh())[1], 12)

    def test_section_photo_ratio_preserves_top_and_no_duplicate_import(self):
        self.new_frame(-1, 5, -2, 0)
        self.upload_section("c.fillStyle='#333'; c.fillRect(60,60,240,120);")
        self.assertEqual(self.page.locator("#photoRatio").count(), 1)
        self.click("依影像比例填入高度")
        self.assertEqual(self.page.locator("#extentY0").input_value(), "-4")
        self.click("建立空白畫布")
        self.click("轉成 CAD")
        n = self.page.evaluate("scene.length")
        self.page.locator("#tracePreview").check()
        self.click("轉成 CAD")
        self.assertEqual(self.page.evaluate("scene.length"), n)
        self.draw_points("油漆桶", (6,4))
        self.assertAlmostEqual(self.areas(self.mesh())[1], 8, delta=0.35)

    def test_section_reduce_dense_mesh_from_import(self):
        self.click("清空畫布")
        self.upload_section("""
            c.fillStyle='#333';
            for(let i=0; i<12; i++) c.fillRect(8+i*28,20,13,200);
        """)
        self.click("轉成 CAD")
        self.mesh_panel()
        self.page.locator("#meshCount").fill("100")
        self.assertTrue(self.page.locator("#meshSave").is_disabled())
        self.assertEqual(self.page.locator("#reduceBands").count(), 1)
        self.click("每區間改為 1 格起")
        self.assertEqual(self.download_mesh()["minimum"], 1)

    def test_section_entirely_negative_extents_have_no_zero_grid_line(self):
        self.new_frame(-8, -2, -4, -1)
        self.draw_points("矩形", (2,2), (10,6))
        self.draw_points("油漆桶", (6,4))
        self.mesh_panel()
        for aware in [False, True]:
            self.page.locator("#sourceAware").set_checked(aware)
            mesh = self.download_mesh()
            self.assertEqual([mesh["x"][-1], mesh["y"][-1]], [-2,-1])
            self.assertAlmostEqual(sum(self.areas(mesh)), 18)
            self.assertAlmostEqual(self.areas(mesh)[1], 6)

    def zoom(self, steps=1):
        self.assertEqual(self.page.locator("#zoomIn").count(), 1, "缺少畫布縮放")
        for _ in range(steps):
            self.click("放大畫布")

    def test_zoom_examples_collapsed_and_fit_independent_of_history(self):
        self.assertTrue(self.page.locator("#meshDemo").is_hidden())
        self.assertTrue(self.page.locator("#reset").is_hidden())
        self.assertTrue(self.page.locator("#points").is_hidden())
        self.zoom()
        self.assertEqual(self.page.locator("#zoomLevel").inner_text(), "200%")
        self.assertTrue(self.page.locator("#undo").is_disabled())
        self.click("清空畫布")
        self.click("復原")
        self.assertEqual(self.page.locator("#zoomLevel").inner_text(), "200%")
        self.click("顯示全圖")
        self.assertTrue(self.page.locator("#zoomOut").is_disabled())
        self.assertTrue(self.page.locator("#redo").is_enabled())
        self.click("重做")
        self.assertIsNone(self.sample(4,4))
        self.click("範例")
        self.click("載入 5 nm 範例")
        self.assertTrue(self.page.locator("#meshDetail").is_visible())
        self.assertTrue(self.page.locator("#meshDemo").is_hidden())

    def test_zoom_wheel_anchors_pointer_and_space_pan_does_not_paint(self):
        self.click("清空畫布")
        self.canvas.scroll_into_view_if_needed()
        # Use a real wheel over an off-centre point.
        anchor = self.position(3, 6)
        self.page.mouse.move(*anchor)
        self.page.mouse.wheel(0, -100)
        self.page.wait_for_function("document.querySelector('#zoomLevel')?.innerText==='200%'")
        self.page.mouse.click(*anchor)
        x, y = self.page.evaluate("probe")
        self.assertAlmostEqual(x, 3, delta=0.025)
        self.assertAlmostEqual(y, 6, delta=0.025)
        self.click("畫筆")
        history = self.page.evaluate("past.length")
        self.page.keyboard.down("Space")
        self.drag((6, 4), (3, 6))
        self.page.keyboard.up("Space")
        self.assertEqual(self.page.evaluate("past.length"), history)
        self.assertTrue(self.page.locator("#clear").is_disabled())
        self.click("取樣")
        self.page.mouse.click(*self.position(6,4))
        x, y = self.page.evaluate("probe")
        self.assertAlmostEqual(x, 6, delta=0.03)
        self.assertAlmostEqual(y, 4, delta=0.03)

    def test_zoom_cad_subpixel_layer_is_visible_fillable_and_editable(self):
        self.click("清空畫布")
        self.zoom(6)
        # x 5.953125…6.046875 and y 4.003…4.008 μm.
        self.draw_points("矩形", (3,4.192), (9,4.512))
        self.draw_points("油漆桶", (6,4.32))
        self.assertIsNotNone(self.sample(6,4.005))
        self.assertIsNone(self.sample(6,4.002))
        self.assertIsNone(self.sample(6,4.009))
        self.page.locator("#layer").uncheck()
        self.assertEqual(self.pixel(6,4.32), [181,219,246,255])
        self.assign_edge((6,4.512), "potential", 1.2)
        self.mesh_panel()
        data = self.download_mesh()
        self.assertAlmostEqual(data["boundaries"][0]["points"][0][1], 4.008, delta=0.00011)
        self.assertAlmostEqual(self.areas(data)[1], 0.09375*0.005, delta=0.000015)
        self.click("顯示全圖")
        self.assertEqual(self.download_mesh(), data)
        self.zoom(6)
        self.draw_points("擦除 CAD", (6,4.192))
        self.assertIsNone(self.sample(6,4.005))
        self.assertEqual(self.download_mesh()["boundaries"], data["boundaries"])

    def test_zoom_pan_boundaries_custom_extent_and_new_canvas(self):
        self.new_frame(0,6,-2,0)
        self.zoom()
        self.click("平移視野")
        self.drag((1,1),(11,7))
        self.click("取樣")
        self.page.mouse.click(*self.position(6,4))
        self.assertEqual(self.page.evaluate("probe"), [1.5,-1.5])
        self.assertEqual(self.page.locator(".xt span").first.inner_text(), "0")
        self.assertEqual(self.page.locator(".yt span").first.inner_text(), "-1")
        self.new_frame(0,6,-2,0)
        self.assertEqual(self.page.locator("#zoomLevel").inner_text(), "100%")

    def test_zoom_during_line_keeps_start_and_clips_off_view_probe(self):
        self.click("清空畫布")
        self.draw_points("直線", (1,1))
        self.zoom()
        self.page.mouse.click(*self.position(6,4))
        self.assertEqual(self.page.evaluate("scene[0] && [scene[0].x,scene[0].y,scene[0].x2,scene[0].y2]"),
                         [1,1,6,4])
        self.click("顯示全圖")
        self.draw_points("取樣", (1,1))
        self.zoom()
        self.assertTrue(self.page.locator("#probe").is_hidden())
        self.click("縮小畫布")
        self.assertTrue(self.page.locator("#probe").is_visible())

    def test_zoom_pinch_during_cad_does_not_commit_the_next_endpoint(self):
        self.click("清空畫布")
        self.draw_points("直線", (2, 2))
        # Chromium touch protocol produces actual concurrent pointers.
        session = self.page.context.new_cdp_session(self.page)
        def fingers(event, xs):
            coords = [self.position(x,4) for x in xs]
            session.send("Input.dispatchTouchEvent", {"type":event, "touchPoints":[
                {"id":i+1,"x":x,"y":y} for i,(x,y) in enumerate(coords)]})
        fingers("touchStart", [5,7])
        fingers("touchMove", [4,8])
        fingers("touchEnd", [])
        self.assertTrue(self.page.locator("#clear").is_disabled())
        self.assertAlmostEqual(self.page.evaluate("view.zoom"), 2, delta=0.04)
        self.page.touchscreen.tap(*self.position(6,4))
        self.assertEqual(self.page.evaluate("scene.length"), 1)
        self.assertAlmostEqual(self.page.evaluate("scene[0].x2"), 6, delta=0.02)
        self.assertEqual(self.page.evaluate("scene[0].x"), 2)

    def test_zoom_space_after_click_does_not_repeat_last_command(self):
        self.zoom()
        self.page.keyboard.down("Space")
        self.drag((6,4),(3,4))
        self.page.keyboard.up("Space")
        self.assertEqual(self.page.evaluate("view.zoom"), 2)
        self.assertTrue(self.page.locator("#undo").is_disabled())

    def test_zoom_photo_preview_tracks_cad_and_edited_mesh_in_pan(self):
        self.click("清空畫布")
        self.upload_section("c.fillStyle='#333'; c.fillRect(120,60,120,120);")
        self.zoom()
        self.assertTrue(self.page.locator("#traceLayer").is_visible())
        def column(layer, x, channel):
            return self.page.locator("#"+layer).evaluate("""(canvas, [x,k])=>
                canvas.getContext('2d').getImageData(
                    Math.round(x*canvas.width/12),canvas.height/2,1,1).data[k]""", [x, channel])
        self.assertGreater(column("photoLayer", 1, 0), 200)
        self.assertLess(column("photoLayer", 3, 0), 80)
        # The extracted side is about half an image pixel inside the source.
        left = self.page.evaluate("Math.min(...candidates.map(f=>f.x))")
        at = (left-3)*2  # 2x view spans x = 3 to 9
        self.assertGreater(column("traceLayer", at, 3), 0)
        self.click("轉成 CAD")
        self.assertGreater(column("cadLines", at, 3), 0)
        self.click("平移視野")
        self.drag((4,4), (6,4))
        self.assertGreater(column("photoLayer", 3, 0), 200)
        self.assertLess(column("photoLayer", 5, 0), 80)
        self.assertGreater(column("cadLines", at+2, 3), 0)
        self.draw_points("油漆桶", (5,4))
        self.assertIsNotNone(self.sample(5,4))
        self.assertIsNone(self.sample(3,4))
        self.mesh_panel()
        self.assertGreater(column("meshGrid", at+2, 3), 0)

    def test_zoom_ink_commit_size_is_independent_of_view(self):
        self.click("清空畫布")
        self.zoom(2)
        self.stroke_tool("直線")
        self.drag((2,4), (10,4))
        self.assertIsNotNone(self.sample(5.1,4))
        self.assertIsNone(self.sample(4.8,4))
        self.assertIsNone(self.sample(6,4.1))
        self.click("顯示全圖")
        self.assertIsNotNone(self.sample(5.1,4))
        self.assertIsNone(self.sample(4.8,4))

    def test_zoom_mobile_controls_stay_on_one_line(self):
        self.page.set_viewport_size({"width":320,"height":740})
        self.zoom(7)
        self.assertLess(self.page.locator("#viewBar").bounding_box()["height"], 43)
        self.assertFalse(self.page.evaluate("document.documentElement.scrollWidth > innerWidth"))

    def test_zoom_move_live_preview_keeps_thin_cad_fill(self):
        self.click("清空畫布")
        self.zoom(6)
        self.draw_points("矩形", (3,4.192), (9,4.512))
        self.draw_points("油漆桶", (6,4.32))
        self.page.locator("#layer").uncheck()
        self.start_move()
        self.page.mouse.move(*self.position(6,4.32))
        self.page.mouse.down()
        self.page.mouse.move(*self.position(6,5.32))
        self.assertEqual(self.pixel(6,5.32), [181,219,246,255])
        self.page.mouse.up()
        self.assertIsNotNone(self.sample(6,4.020625))
        self.click("復原")
        self.assertIsNotNone(self.sample(6,4.005))

    def test_zoom_tiny_frame_does_not_round_a_rectangle_to_zero(self):
        self.new_frame(0, 0.001, -0.001, 0)
        self.zoom(8)
        self.draw_points("矩形", (5.4,4), (6.6,4.6))
        self.assertEqual(self.page.evaluate("paths.length"), 8)
        self.assertAlmostEqual(self.page.evaluate("scene[0].w"), 0.001/256/10, delta=2e-9)
        self.draw_points("油漆桶", (6,4.3))
        self.assertIsNotNone(self.sample(0.0005,-0.00049985))

    def test_zoom_original_photo_keeps_detail_beyond_detection_resolution(self):
        self.upload_section("""
            canvas.width=1800; canvas.height=1200;
            c.fillStyle='white'; c.fillRect(0,0,1800,1200);
            c.fillStyle='black'; c.fillRect(900,0,1,1200);
        """)
        self.zoom(5)
        # A single source pixel projects to 25.6 pixels on the 1440 px overlay.
        value = self.page.locator("#photoLayer").evaluate("""canvas=>
            canvas.getContext('2d').getImageData(733,480,1,1).data[0]""")
        self.assertLess(value, 40)
        self.assertEqual(self.page.evaluate("photo.data.w"), 900)

    def test_zoom_keyboard_and_middle_button_preserve_redo(self):
        self.click("清空畫布")
        self.draw_points("直線", (1,1), (3,3))
        self.canvas.press("=")
        self.click("復原")
        self.page.keyboard.down("Space")
        self.drag((5,4), (6,4))
        self.page.keyboard.up("Space")
        self.assertEqual(self.page.evaluate("[scene.length, future.length]"), [0,1])
        self.page.mouse.move(*self.position(5,4))
        self.page.mouse.down(button="middle")
        self.page.mouse.move(*self.position(4,4))
        self.page.mouse.up(button="middle")
        self.assertAlmostEqual(self.page.evaluate("view.left"), 3, delta=0.02)
        self.canvas.press("0")
        self.click("重做")
        self.assertEqual(self.page.evaluate("[view.zoom,scene.length]"), [1,1])

    def test_line_previews_then_commits_one_undoable_stroke(self):
        self.stroke_tool("直線")
        mouse = self.page.mouse
        mouse.move(*self.position(1, 1))
        mouse.down()
        mouse.move(*self.position(11, 1))
        self.assertIsNone(self.sample(6, 1))
        mouse.up()
        for x in (1, 6, 11):
            self.assertIsNotNone(self.sample(x, 1))
        self.assertIsNone(self.sample(6, 1.5))
        self.click("復原")
        self.assertIsNone(self.sample(6, 1))
        self.click("重做")
        self.assertIsNotNone(self.sample(6, 1))

    def test_curve_bends_after_setting_endpoints_and_can_be_cancelled(self):
        self.click("清空畫布")
        self.stroke_tool("曲線")
        self.drag((2, 2), (10, 2))
        self.page.keyboard.press("Escape")
        self.assertIsNone(self.sample(6, 2))
        self.drag((2, 2), (10, 2))
        self.drag((6, 2), (6, 5))
        for point in ((2, 2), (6, 5), (10, 2)):
            self.assertIsNotNone(self.sample(*point))
        self.assertIsNone(self.sample(6, 2))
        self.click("復原")
        self.assertIsNone(self.sample(6, 5))
        self.assertIsNone(self.sample(2, 2))

    def test_rectangle_and_round_rectangle_have_fillable_interiors(self):
        for tool in ("矩形", "圓角矩形"):
            with self.subTest(tool=tool):
                self.click("清空畫布")
                self.stroke_tool(tool)
                self.drag((10, 7), (2, 1))
                self.assertIsNotNone(self.sample(6, 7))
                self.assertEqual(self.sample(2, 1) is None, tool == "圓角矩形")
                self.assertIsNone(self.sample(6, 4))
                self.click("油漆桶")
                self.page.mouse.click(*self.position(6, 4))
                self.assertIsNotNone(self.sample(6, 4))
                self.assertIsNone(self.sample(11, 4))
                self.click("復原")
                self.assertIsNone(self.sample(6, 4))
                self.assertIsNotNone(self.sample(6, 7))
                self.click("重做")
                self.assertIsNotNone(self.sample(6, 4))

    def test_circle_fill_respects_nested_hole_and_independent_source(self):
        self.click("清空畫布")
        self.stroke_tool("圓形")
        self.drag((6, 4), (6, 7))
        self.drag((6, 4), (7, 4))
        self.assertIsNotNone(self.sample(9, 4))
        self.assertIsNotNone(self.sample(6, 3))
        self.page.locator("#target").select_option("B")
        self.click("油漆桶")
        self.page.mouse.click(*self.position(8, 4))
        self.assertIsNone(self.sample(8, 4))
        self.click("區域 B")
        self.assertIsNotNone(self.sample(4, 4))
        self.assertIsNone(self.sample(6, 4))
        self.assertIsNone(self.sample(1, 4))
        self.assertIsNone(self.sample(7, 4))

    def test_wall_bucket_does_not_wrap_across_rows_and_closes_nearby_line_ends(self):
        self.click("清空畫布")
        self.stroke_tool("直線")
        self.drag((5, 0.08), (5, 7.92))
        self.page.locator("#target").select_option("C")
        self.click("區域 C")
        self.click("油漆桶")
        self.page.mouse.click(*self.position(2, 4))
        for p in [(0, 0), (0, 8), (4, 8), (4, 0), (2, 4)]:
            self.assertIsNotNone(self.sample(*p))
        for p in [(12, 0), (12, 8), (5, 4), (8, 4)]:
            self.assertIsNone(self.sample(*p))
        self.click("復原")
        self.assertIsNone(self.sample(2, 4))
        self.click("重做")
        self.assertIsNotNone(self.sample(2, 4))

    def test_wall_bucket_can_fill_background_to_all_four_corners(self):
        self.page.locator("#target").select_option("C")
        self.click("區域 C")
        self.click("油漆桶")
        self.page.mouse.click(*self.position(1, 4))
        for p in [(0, 0), (0, 8), (12, 8), (12, 0)]:
            self.assertIsNotNone(self.sample(*p))
        self.assertIsNone(self.sample(4, 4))
        self.assertIsNone(self.sample(9, 4))
        self.click("復原")
        self.assertIsNone(self.sample(0, 0))

    def test_open_outline_refuses_fill_without_losing_redo(self):
        self.click("清空畫布")
        self.stroke_tool("直線")
        points = [(2, 2), (10, 2), (6, 6), (2, 2)]
        for start, end in zip(points, points[1:]):
            self.drag(start, end)
        self.click("復原")
        self.click("油漆桶")
        self.page.get_by_role("checkbox", name="只填封閉區").check()
        self.page.mouse.click(*self.position(6, 3))
        self.assertIsNone(self.sample(6, 3))
        self.assertIsNone(self.sample(1, 1))
        self.assertIn("封閉", self.page.locator("#tip").inner_text())
        self.click("重做")
        self.page.mouse.click(*self.position(6, 3))
        self.assertIsNotNone(self.sample(6, 3))
        self.assertIsNone(self.sample(1, 1))

    def test_material_color_belongs_to_region_and_history_preserves_scope(self):
        self.page.locator("#layer").uncheck()
        original = self.pixel(4, 4)
        self.assertEqual(original, self.pixel(9, 4))
        self.click("二氧化矽")
        oxide = self.pixel(4, 4)
        self.assertNotEqual(original, oxide)
        self.assertIn("SiO₂", self.page.locator("#owner").inner_text())
        self.assertEqual(self.pixel(9, 4), original)
        self.page.locator("#target").select_option("B")
        self.click("二氧化矽")
        self.assertEqual(oxide, self.pixel(9, 4))
        self.assertIsNone(self.sample(9, 4))
        self.click("復原")
        self.assertEqual(original, self.pixel(9, 4))
        self.assertEqual(oxide, self.pixel(4, 4))
        self.click("重做")
        self.assertEqual(oxide, self.pixel(9, 4))
        self.example("重設範例")
        self.page.locator("#layer").uncheck()
        self.assertEqual(original, self.pixel(4, 4))

    def touch_drag(self, start, end):
        session = self.page.context.new_cdp_session(self.page)
        for event, point in [("touchStart", start), ("touchMove", end), ("touchEnd", None)]:
            touches = []
            if point:
                x, y = self.position(*point)
                touches.append({"x": x, "y": y})
            session.send("Input.dispatchTouchEvent", {"type": event, "touchPoints": touches})
        session.detach()

    def test_narrow_touch_can_draw_and_fill_a_new_region(self):
        self.page.set_viewport_size({"width": 390, "height": 844})
        self.click("清空畫布")
        self.page.locator("#target").select_option("C")
        self.stroke_tool("矩形")
        self.touch_drag((3, 2), (9, 6))
        self.click("區域 C")
        self.assertIsNotNone(self.sample(6, 2))
        self.assertIsNone(self.sample(6, 4))
        self.click("油漆桶")
        self.page.touchscreen.tap(*self.position(6, 4))
        self.assertIsNotNone(self.sample(6, 4))
        self.assertIsNone(self.sample(1, 1))
        self.assertTrue(self.page.evaluate("document.documentElement.scrollWidth <= innerWidth"))

    def test_mobile_taps_outside_canvas_do_not_fill_the_opposite_edge(self):
        # A mobile browser can dispatch taps near an element to the element itself.
        self.open_page(viewport={"width": 390, "height": 844}, is_mobile=True,
                       device_scale_factor=2)
        self.click("清空畫布")
        self.stroke_tool("矩形")
        self.drag((0.1, 2), (11.9, 6))
        self.click("油漆桶")
        self.page.touchscreen.tap(*self.position(5, 4))
        self.assertIsNotNone(self.sample(5, 4))
        self.click("復原")
        coords = self.page.locator("#coords").inner_text()
        for x in (12.25, -0.25):
            with self.subTest(x=x):
                self.page.touchscreen.tap(*self.position(x, 4))
                self.assertIsNone(self.sample(5, 4))
                self.assertEqual(self.page.locator("#coords").inner_text(), coords)
                self.assertTrue(self.page.locator("#redo").is_enabled())
        self.click("重做")
        self.assertIsNotNone(self.sample(5, 4))

    def test_small_circle_interior_is_visible_when_filling_on_a_phone(self):
        self.page.set_viewport_size({"width": 320, "height": 760})
        self.click("清空畫布")
        self.stroke_tool("圓形")
        self.drag((3, 4), (3.2, 4))
        self.click("油漆桶")
        x, y = self.position(3, 4)
        for selector in ("#tags .tag", "#probe"):
            for item in self.page.locator(selector).all():
                box = item.bounding_box()
                if box:
                    self.assertFalse(box["x"] <= x <= box["x"]+box["width"] and
                                     box["y"] <= y <= box["y"]+box["height"], selector)
        self.page.touchscreen.tap(x, y)
        self.assertIsNotNone(self.sample(3, 4))
        self.assertIsNone(self.sample(4, 4))

    def test_brush_and_eraser_widths_can_be_adjusted_independently(self):
        self.click("畫筆")
        self.page.locator("#width").select_option("0.20")
        self.drag((2, 1), (10, 1))
        self.assertIsNotNone(self.sample(6, 1.05))
        self.assertIsNone(self.sample(6, 1.3))
        self.click("橡皮擦")
        self.page.locator("#width").select_option("0.10")
        self.page.mouse.click(*self.position(4, 4))
        self.assertIsNone(self.sample(4, 4))
        self.assertIsNotNone(self.sample(4.2, 4))
        self.click("畫筆")
        self.page.mouse.click(*self.position(1, 1))
        self.assertIsNotNone(self.sample(1.08, 1))

    def test_undo_of_curve_preview_does_not_undo_previous_geometry(self):
        self.stroke_tool("直線")
        self.drag((1, 1), (11, 1))
        self.stroke_tool("曲線")
        self.drag((2, 7), (10, 7))
        self.click("復原")
        self.assertIsNotNone(self.sample(6, 1))
        self.assertIsNone(self.sample(6, 7))
        self.click("復原")
        self.assertIsNone(self.sample(6, 1))

    def test_thin_round_outline_fills_without_affecting_the_corners(self):
        self.click("清空畫布")
        self.stroke_tool("圓角矩形")
        self.page.locator("#width").select_option("0.05")
        self.page.locator("#radius").select_option("2.00")
        self.drag((2, 1), (10, 7))
        self.click("油漆桶")
        self.page.mouse.click(*self.position(5, 3))
        self.assertIsNotNone(self.sample(5, 3))
        self.assertIsNone(self.sample(2.25, 1.25))
        self.assertIsNotNone(self.sample(3, 2))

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
        self.example("重設範例")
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
        self.page.locator("summary", has_text="固定取樣點").click()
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
