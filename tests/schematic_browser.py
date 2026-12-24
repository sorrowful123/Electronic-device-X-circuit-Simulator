"""End-to-end editor checks. Requires Playwright and Chromium."""

import json
from pathlib import Path
from shutil import which
from threading import Thread
import unittest

from playwright.sync_api import sync_playwright, expect
from gui.server import create_server


class EditorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        server = create_server("127.0.0.1", 0)
        cls.url = f"http://127.0.0.1:{server.server_port}/circuit"
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        cls.addClassCleanup(server.server_close)
        cls.addClassCleanup(thread.join)
        cls.addClassCleanup(server.shutdown)
        pw = sync_playwright().start()
        cls.addClassCleanup(pw.stop)
        cls.browser = pw.chromium.launch(executable_path=which("chromium"))
        cls.addClassCleanup(cls.browser.close)

    def setUp(self):
        self.p = self.browser.new_page(viewport={"width": 1440, "height": 900})
        self.addCleanup(self.p.close)
        errors = []
        self.p.on("pageerror", lambda err: errors.append(str(err)))
        self.addCleanup(self.assertEqual, errors, [])
        self.p.set_default_timeout(5000)
        self.assertEqual(self.p.goto(self.url).status, 200)
        self.p.wait_for_selector("#board")

    def click_point(self, x, y):
        pos = self.p.locator("#board").evaluate(
            "(s,[x,y])=>{let p=new DOMPoint(x,y).matrixTransform(s.getScreenCTM());return [p.x,p.y]}", [x,y])
        self.p.mouse.click(*pos)

    def place(self, kind, x, y):
        self.p.locator(f'[data-place="{kind}"]').click()
        self.click_point(x, y)

    def pin(self, key, dx=0):
        box = self.p.locator(f'[data-pin="{key}"]').bounding_box()
        self.p.mouse.click(box["x"]+box["width"]/2+dx, box["y"]+box["height"]/2)

    def save(self):
        with self.p.expect_download() as dl:
            self.p.click("#save")
        return json.loads(dl.value.path().read_text())

    def test_rectifier_matches_python_then_edit_invalidates(self):
        p = self.p
        p.click("#run")
        expect(p.locator("#results")).to_be_visible(timeout=30000)
        self.assertAlmostEqual(float(p.locator("#ripple").inner_text()), .862975, places=4)
        probe_y = float(p.locator("#plot circle").get_attribute("cy"))
        end_y = p.locator("#plot polyline").evaluate("(l)=>l.points.getItem(l.points.length-1).y")
        self.assertAlmostEqual(probe_y, end_y, places=3)
        p.locator('[data-part="R2"]').click()
        p.fill("#value", "2000")
        p.press("#value", "Enter")
        expect(p.locator("#results")).to_be_hidden()
        self.assertEqual(next(e["value"] for e in self.save()["parts"] if e["id"] == "R2"), 2000)

    def test_integrator_selection_roundtrip_and_legacy(self):
        p = self.p
        self.assertEqual(p.locator("#method option").count(), 5)
        p.fill("#stop", "2")
        p.locator("#stop").blur()
        for method in ("be", "trap", "bdf2", "sdirk2"):
            p.select_option("#method", method)
            if method == "trap":
                expect(p.locator("#methodHint")).to_contain_text("BDF2", timeout=1000)
            expect(p.locator("#results")).to_be_hidden()
            p.click("#run")
            expect(p.locator("#results")).to_be_visible()
            expect(p.locator("#status")).to_contain_text("線性求解")
            self.assertEqual(self.save()["analysis"]["method"], method)
        doc = self.save()
        p.select_option("#mode", "dc")
        expect(p.locator("#method")).to_be_hidden()
        self.load(doc)
        expect(p.locator("#method")).to_be_visible()
        expect(p.locator("#method")).to_have_value("sdirk2")
        del doc["analysis"]["method"]
        self.load(doc)
        expect(p.locator("#method")).to_have_value("be")
        doc["analysis"]["method"] = "bogus"
        self.load(doc)
        expect(p.locator("#status")).to_contain_text("無法")
        expect(p.locator("#method")).to_have_value("be")

    def test_vsvo_diagnostics_and_files(self):
        p = self.p
        p.select_option("#method", "vsvo")
        expect(p.locator("#stepLabel")).to_have_text("輸出間隔 (µs)")
        p.fill("#stop", "10")
        p.locator("#stop").blur()
        p.select_option("#rtol", "0.0001")
        p.fill("#maxStep", "500")
        p.locator("#maxStep").blur()
        doc = self.save()
        self.assertAlmostEqual(doc["analysis"]["max_step"], .0005)
        self.assertEqual(doc["analysis"]["rtol"], .0001)
        p.click("#run")
        expect(p.locator("#vsvoStats")).to_be_visible(timeout=30000)
        expect(p.locator("#vsvoStats")).to_contain_text("BDF2")
        self.assertGreater(p.locator("#stepPlot path").count(), 1)
        for width in (1440, 390):
            p.set_viewport_size({"width": width, "height": 900})
            p.locator("#cursor").press("ArrowLeft")
            p.wait_for_function("""() => {
                const marker = document.querySelector('#stepCursor');
                const dot = document.querySelector('#plot circle');
                return marker && dot && Math.abs(marker.getBoundingClientRect().x -
                    (dot.getBoundingClientRect().x + 5)) < 1;
            }""", timeout=1500)
        with p.expect_download() as dl:
            p.click("#stepCsv")
        attempts = dl.value.path().read_text().splitlines()
        self.assertIn("order", attempts[0])
        self.assertTrue(any("lte" in row for row in attempts))
        self.assertTrue(any("accepted" in row for row in attempts))
        with p.expect_download() as output:
            p.click("#csv")
        self.assertEqual(len(output.value.path().read_text().splitlines()),102)
        p.select_option("#rtol", "0.00001")
        expect(p.locator("#results")).to_be_hidden()
        p.fill("#maxStep", "-1")
        expect(p.locator("#run")).to_be_disabled()
        p.fill("#maxStep", "")
        p.locator("#maxStep").blur()
        self.assertNotIn("max_step", self.save()["analysis"])
        p.select_option("#method", "be")
        expect(p.locator("#maxStep")).to_be_hidden()
        self.load(doc)
        expect(p.locator("#method")).to_have_value("vsvo")
        expect(p.locator("#maxStep")).to_have_value("500")
        expect(p.locator("#rtol")).to_have_value("0.0001")
        doc["analysis"]["rtol"] = 0
        self.load(doc)
        expect(p.locator("#status")).to_contain_text("無法")

    def test_draw_snap_move_rotate_delete_undo_and_import(self):
        p = self.p
        p.click("#clear")
        for i, t in enumerate("RCLADVI"):
            self.place(t, 120 + i%4*180, 120 + i//4*200)
        self.pin("R1:1", 7)
        self.pin("C1:0", -7)
        before = self.save()
        self.assertEqual(before["wires"], [["R1:1", "C1:0"]])
        b = p.locator('[data-part="R1"]').bounding_box()
        x, y = b["x"]+b["width"]/2, b["y"]+b["height"]/2
        p.mouse.move(x,y)
        p.mouse.down()
        p.mouse.move(x+10,y+55,steps=4)
        p.mouse.up()
        p.click("#rotate")
        changed = self.save()
        self.assertNotEqual(changed["parts"][0]["y"], before["parts"][0]["y"])
        self.assertEqual(changed["parts"][0]["angle"], 1)
        self.assertEqual(changed["wires"], before["wires"])
        p.click("#remove")
        self.assertFalse(self.save()["wires"])
        p.click("#undo")
        self.assertEqual(self.save(), changed)
        p.click("#clear")
        self.load(changed)
        self.assertEqual(self.save(), changed)
        self.load({"version":1,"parts":[]})
        expect(p.locator("#status")).to_contain_text("無法")
        self.assertEqual(self.save(), changed)

    def test_pending_values_hide_results_and_block_invalid_run(self):
        p = self.p
        p.fill("#step","50000")
        p.click("#run")
        expect(p.locator("#results")).to_be_visible()
        self.assertEqual(p.locator("#span").input_value(),"0")
        p.locator('[data-part="R2"]').click()
        p.fill("#value","4567")
        self.assertTrue(p.locator("#results").is_hidden())
        for field in ("#value","#step","#stop"):
            p.fill(field,"-7")
            p.locator(field).blur()
            self.assertEqual(p.locator(field).input_value(),"-7")
            self.assertTrue(p.locator("#run").is_disabled())
            self.assertTrue(p.locator("#save").is_disabled())
            p.fill(field,"1")
            p.locator(field).blur()
            self.assertFalse(p.locator("#run").is_disabled())

    def test_branch_on_wire_is_explicit_and_junction_can_move(self):
        p = self.p
        self.place("R", 300,240)
        self.pin("R3:1")
        before = self.save()
        self.click_point(360,360)
        after = self.save()
        self.assertEqual(len(after["wires"]), len(before["wires"])+2)
        self.assertIn(["R3:1", "J3:0"], after["wires"])
        loc = p.locator('[data-pin="J3:0"]').bounding_box()
        x,y = loc["x"] + loc["width"]/2, loc["y"] + loc["height"]/2
        p.mouse.move(x,y)
        p.mouse.down()
        p.mouse.move(x+55,y+55,steps=4)
        p.mouse.up()
        self.assertNotEqual(self.save()["parts"][-1]["x"],360)
        p.click("#remove")
        self.assertNotIn("J3:0", sum(self.save()["wires"], []))
        for _ in range(3):
            p.click("#undo")
        self.assertEqual(self.save(), before)

    def load(self, data):
        self.p.set_input_files("#file", {"name":"check.json", "mimeType":"application/json",
                                        "buffer":json.dumps(data).encode()})

    def test_draw_and_reuse_custom_resistor(self):
        p = self.p
        p.click("#clear")
        p.click("#addModel")
        p.fill("#modelName", "測試電阻")
        p.fill("#pinNames", "IN,OUT")
        p.click("#createModel")
        self.place("R", 400,240)
        self.pin("P1:0")
        self.pin("R1:0")
        self.pin("P2:0")
        self.pin("R1:1")
        p.click("#back")
        self.place("M1", 400,240)
        self.place("V", 120,240)
        self.place("G", 600,360)
        for a,b in [("X1:0","V1:0"), ("X1:1","G1:0"), ("V1:1","G1:0")]:
            self.pin(a)
            self.pin(b)
        p.select_option("#mode","dc")
        p.click("#run")
        expect(p.locator("#results")).to_be_visible()
        self.assertIn("X1/R1", p.locator("#trace").inner_text())
        saved = self.save()
        self.assertEqual(saved["models"][0]["pins"], ["IN","OUT"])
        p.click("#clear")
        self.load(saved)
        self.assertEqual(self.save(), saved)
        collision = json.loads(json.dumps(saved))
        collision["models"][0]["id"] = "R"
        collision["parts"][0]["model"] = "R"
        self.load(collision)
        expect(p.locator("#status")).to_contain_text("無法", timeout=1200)
        self.assertEqual(self.save(), saved)

    def test_external_model_is_editable_but_never_silently_solved(self):
        p = self.p
        p.click("#clear")
        p.click("#addModel")
        p.select_option("#source", "nn")
        p.fill("#modelName", "VAE <n>")
        p.fill("#modelRef", "device-v1")
        p.fill("#pinNames", "G,D,S,B")
        p.click("#createModel")
        self.place("M1",400,240)
        self.assertEqual(p.locator("[data-pin]").count(), 4)
        p.click("#run")
        expect(p.locator("#status")).to_contain_text("尚未綁定")
        self.assertEqual(self.save()["models"][0]["ref"], "device-v1")
        p.set_viewport_size({"width":390, "height":840})
        self.assertTrue(p.evaluate("document.documentElement.scrollWidth<=innerWidth"))
