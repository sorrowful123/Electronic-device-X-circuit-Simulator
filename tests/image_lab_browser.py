"""Offline numerical and interaction checks for the standalone electrostatics lab."""

import csv
from pathlib import Path
from shutil import which
import unittest

import numpy as np
from playwright.sync_api import sync_playwright

from examples import image_plane as ref

PAGE = Path(__file__).resolve().parents[1] / "prototypes" / "Device-Lab-image-lab.html"


class LabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pw = sync_playwright().start()
        cls.addClassCleanup(pw.stop)
        cls.browser = pw.chromium.launch(executable_path=which("chromium"))
        cls.addClassCleanup(cls.browser.close)

    def setUp(self):
        self.assertTrue(PAGE.is_file(), "Missing offline image lab")
        self.page = self.browser.new_page(locale="zh-TW", offline=True)
        self.addCleanup(self.page.close)
        self.page.set_default_timeout(15000)
        issues = []
        self.page.on("request", lambda req: issues.append(req.url))
        self.page.on("pageerror", lambda err: issues.append(str(err)))
        self.addCleanup(self.assertEqual, issues, [])
        self.page.set_content(PAGE.read_text(encoding="utf-8"))

    def test_half_domain_matches_full_python_solver(self):
        # Check every vertex and the field, reaction and exterior norm for all
        # 28 original solves, including the stretched mesh and singular source.
        for n, r in ([(v, 0) for v in ref.RESOLUTIONS] + [(32, v) for v in ref.RADII]):
            expected = ref.compare(n, r or None)
            for model in ("line", "wire"):
                for ground in ([False, True] if r else [False]):
                    with self.subTest(n=n, r=r, model=model, ground=ground):
                        actual = self.page.evaluate("""async options => {
                            const f = await solveField(options);
                            return {...f, axis:[...f.axis], phi:[...f.phi]};
                        }""", dict(n=n, r=r, model=model, volts=1, er=3.9, ground=ground))
                        source = ("ground_" if ground else "") + model
                        wanted = getattr(expected, source)
                        half = wanted.phi[:, len(expected.x)//2:]
                        np.testing.assert_allclose(actual["axis"], expected.y, rtol=1e-13)
                        np.testing.assert_allclose(actual["phi"], half.ravel(), rtol=0, atol=1e-9)
                        self.assertAlmostEqual(actual["charge"], wanted.charge*1e12, delta=1e-6)
                        self.assertAlmostEqual(actual["field"], wanted.field, delta=1e-8)
                        self.assertAlmostEqual(actual["error"], wanted.error, delta=1e-9)
                        self.assertLess(actual["balance"], 1e-19)
                        self.assertLess(actual["residual"], 1e-21)

    def test_circle_matches_full_domain_and_exports_both_methods(self):
        self.done()
        self.click("清空紀錄")
        self.click("線電荷")
        self.assertEqual(self.page.locator("#modes button").count(), 3)
        self.click("圓周比較")
        self.click("跑完整組")
        self.done()
        self.assertIn("8 次求解", self.read("#status"))
        self.assertEqual(self.page.locator("tbody tr").count(), 4)
        self.assertEqual(self.page.locator("#chart polyline").count(), 2)
        with self.page.expect_download() as download:
            self.click("匯出 CSV")
        with download.value.path().open(encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 8)
        for k, n in enumerate(ref.RESOLUTIONS):
            with self.subTest(n=n):
                stair, cut = rows[2*k:2*k+2]
                self.assertEqual([stair["circle_method"], cut["circle_method"]],
                                 ["staircase", "intersection"])
                self.assertEqual(stair["id"], cut["id"])
                self.assertEqual(cut["frame"], "analytic")
                self.assertEqual(cut["frame_shift_pct"], "")
                self.assertEqual(float(cut["mesh_nm"]), 1000/n)
                expected = ref.compare(n, circle=True)
                wanted = expected.intersection
                phi = self.page.evaluate("k => [...records[k].intersection.phi]", k)
                half = wanted.phi[:, len(expected.x)//2:]
                np.testing.assert_allclose(phi, half.ravel(), rtol=0, atol=1e-9)
                self.assertAlmostEqual(float(stair["peak_V"]), expected.wire.error, delta=1e-9)
                self.assertAlmostEqual(float(cut["peak_V"]), wanted.error, delta=1e-9)
                self.assertAlmostEqual(float(cut["charge_pC_m"]), wanted.charge*1e12, delta=1e-6)
                self.assertAlmostEqual(float(cut["Ey_V_um"]), wanted.field, delta=1e-8)
                self.assertLess(float(cut["imbalance_C_m"]), 1e-19)
                self.assertLess(float(cut["residual_C_m"]), 1e-21)
        self.click("電位誤差")
        self.assertIn("0.250", self.read("#peak"))
        scale = self.read("#high")
        self.click("階梯近似")
        self.assertEqual(scale, self.read("#high"))
        self.assertIn("48.832", self.read("#peak"))
        self.click("圓周交點")
        self.assertIn("197.481", self.read("#cap"))
        self.click("加密網格")
        self.click("求解")
        self.done()
        self.assertTrue(self.page.locator("#compare").is_hidden())
        self.assertIn("48.832", self.read("#peak"))
        self.page.set_viewport_size({"width": 360, "height": 820})
        self.page.locator("tbody button").last.click()
        self.assertIn("固定電位", self.read("#pairNote"))
        self.assertIn("6.348", self.read("#peak"))
        self.assertTrue(self.page.evaluate("document.documentElement.scrollWidth <= innerWidth"))

    def test_cancel_during_second_solve_keeps_previous_pair(self):
        self.done()
        self.click("圓周比較")
        # Stop at the second solve's progress message before its first yield
        # resumes. This also works on machines that finish a small grid quickly.
        self.page.evaluate("""() => {
            const observer=new MutationObserver(()=>{
                if($('status').textContent.includes('2 / 2')){
                    observer.disconnect();
                    $('stop').click();
                }
            });
            observer.observe($('status'),{childList:true});
            $('solve').click();
        }""")
        self.done()
        self.assertIn("已停止", self.read("#status"))
        self.assertEqual(self.page.locator("tbody tr").count(), 1)
        self.assertIn("198.922", self.read("#cap"))
        self.assertTrue(self.page.locator("#frames").is_visible())
        self.assertTrue(self.page.locator("#pending").is_hidden())
        self.assertEqual(self.page.locator("#modes [aria-pressed=true]").inner_text(), "放大畫布")

    def test_grid_marks_the_electrode_endpoint_used_for_flux(self):
        self.done()
        self.click("圓周比較")
        self.click("250 nm")
        self.click("求解")
        self.done()
        self.page.get_by_label("顯示網格").check()

        def orange_at_endpoints():
            # Along y=1.5 μm, staircase stops at x=0.5, circle at x=√8/4.
            return self.page.evaluate("""() => {
                const canvas=$('plot'), ctx=canvas.getContext('2d');
                return [.5,Math.sqrt(8)/4].map(x=>{
                    const [r,g,b]=ctx.getImageData(canvas.width/2+x*canvas.height/3,canvas.height/2,1,1).data;
                    return r>150 && g<130 && b<70;
                });
            }""")

        self.assertEqual(orange_at_endpoints(), [False, True])
        self.click("階梯近似")
        self.assertEqual(orange_at_endpoints(), [True, False])
        self.page.get_by_label("顯示網格").uncheck()
        self.assertEqual(orange_at_endpoints(), [False, False])

    def test_custom_settings_preserve_voltage_and_dielectric_scaling(self):
        a, b = self.page.evaluate("""async () => {
            const options={model:'wire',n:12,r:13,ground:true};
            const a=await solveField({...options,volts:1,er:3.9});
            const b=await solveField({...options,volts:2,er:7.8});
            return [a,b].map(f=>[f.axis.at(-1),f.field,f.charge,f.error]);
        }""")
        self.assertEqual(a[0], 9.75)
        np.testing.assert_allclose(b, np.multiply(a,[1,2,4,2]), rtol=1e-10)

    def test_grid_points_exactly_on_circle_are_held_at_electrode_voltage(self):
        # At 50 nm the radius is 15 steps. A 9,12,15 triangle lands on the
        # circle, although (1.85 - 1.25) rounds slightly above 0.6 in JS.
        values = self.page.evaluate("""async () => {
            const f=await solveField({model:'wire',n:20,r:0,volts:1,er:3.9,ground:false});
            const voltage=(x,y)=>f.phi[y*f.axis.length+x];
            return [voltage(9,37),voltage(9,13),voltage(12,34),voltage(12,16),voltage(10,37)];
        }""")
        self.assertEqual(values[:4], [1]*4)
        self.assertLess(values[4], 1)

    def click(self, name):
        self.page.get_by_role("button", name=name, exact=True).click()

    def done(self):
        self.page.wait_for_selector('#lab[data-state=ready]')

    def read(self, selector):
        return self.page.locator(selector).inner_text()

    def test_manual_solve_switch_controls_and_probe(self):
        self.done()
        self.assertIn("198.922", self.read("#cap"))
        self.assertIn("+2.895", self.read("#shift"))
        self.click("解析邊界")
        self.assertIn("193.205", self.read("#cap"))
        self.click("外框接地")
        self.click("20R")
        self.assertTrue(self.page.locator('#pending').is_visible())
        self.click("求解")
        self.done()
        self.assertIn("194.632", self.read("#cap"))
        self.assertIn("+0.697", self.read("#shift"))
        self.click("全畫布")
        self.page.get_by_label("顯示網格").check()
        self.click("電位誤差")
        self.page.locator('canvas').click(position={"x": 40, "y": 45})
        self.assertIn("μm", self.read("#readout"))
        self.click("近場")
        self.click("線電荷")
        self.click("加密網格")
        self.click("125 nm")
        self.click("求解")
        self.done()
        self.assertIn("5.098", self.read("#peak"))
        self.assertIn("197.492", self.read("#cap"))
        self.assertTrue(self.page.get_by_role("button", name="外框接地").is_disabled())
        self.assertEqual(self.page.locator('tbody tr').count(), 3)
        self.page.locator('tbody button').last.click()
        self.assertIn("198.922", self.read("#cap"))
        self.assertEqual(self.page.locator("#radius").input_value(), "10")

    def test_sweep_custom_case_and_csv(self):
        self.done()
        self.click("線電荷")
        self.click("加密網格")
        self.click("跑完整組")
        self.done()
        self.assertEqual(self.page.locator("tbody tr").count(), 5)
        self.assertIn("0.266", self.read("#peak"))
        self.page.locator("#medium summary").click()
        self.page.locator("#volts").fill("2")
        self.page.locator("#er").fill("7.8")
        self.click("求解")
        self.done()
        self.assertIn("789.967", self.read("#cap"))
        with self.page.expect_download() as download:
            self.click("匯出 CSV")
        with download.value.path().open(encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
        # A moving-frame record contains a pair, exported as two separate solves.
        self.assertEqual(len(rows), 7)
        self.assertEqual([r["frame"] for r in rows[:2]], ["analytic", "ground"])
        self.assertAlmostEqual(float(rows[-1]["Ey_V_um"]), -3.88625888, delta=1e-7)
        self.assertEqual(rows[-1]["cap_pF_m"], "")
        self.assertAlmostEqual(float(rows[0]["cap_pF_m"]), 193.2049328, delta=1e-6)
        self.assertAlmostEqual(float(rows[1]["cap_pF_m"]), 198.9223011, delta=1e-6)
        self.page.locator("#volts").fill("0")
        self.click("求解")
        self.assertEqual(self.page.locator("tbody tr").count(), 6)
        self.assertTrue(self.page.locator('#pending').is_visible())
        self.assertTrue(self.page.locator('#status.alert').is_visible())
        self.page.locator("#volts").fill("2")
        self.assertFalse(self.page.locator('#status.alert').is_visible())
        self.assertNotIn("請檢查", self.read("#status"))
        self.assertFalse(self.page.locator('#pending').is_visible())
        self.click("清空紀錄")
        self.assertEqual(self.page.locator("tbody tr").count(), 0)

    def test_replay_stop_and_narrow_view(self):
        self.done()
        self.page.set_viewport_size({"width": 360, "height": 820})
        self.click("清空紀錄")
        # Cancel before the first solve commits, independent of machine speed.
        self.page.evaluate("() => { $('replay').click(); $('stop').click() }")
        self.done()
        self.assertEqual(self.page.locator("tbody tr").count(), 0)
        self.assertTrue(self.page.locator("#clear").is_disabled())
        self.assertTrue(self.page.locator("#csv").is_disabled())
        self.click("重現 28 次求解")
        self.page.wait_for_selector('#lab[data-state=ready]', timeout=60000)
        self.assertEqual(self.page.locator("tbody tr").count(), 18)
        self.assertIn("28", self.read("#status"))
        self.assertIn("193.326", self.read("#cap"))
        self.assertTrue(self.page.evaluate("document.documentElement.scrollWidth <= innerWidth"))

    def test_custom_distance_and_probe_singularity(self):
        self.done()
        self.click("操作說明")
        self.click("關閉")
        self.click("線電荷")
        for _ in range(3):
            self.page.locator("#radius").press("ArrowRight")
        self.click("求解")
        self.done()
        self.assertIn("19.5 × 9.75", self.read("#mapTitle"))
        box = self.page.locator("canvas").bounding_box()
        self.page.mouse.move(box["x"]+box["width"]/2, box["y"]+box["height"]*2/3)
        self.assertIn("源點解析電位發散", self.read("#readout"))
        self.page.mouse.move(box["x"]+box["width"]/2, box["y"]+box["height"]*11/12)
        self.assertIn("(0, 0.25)", self.read("#readout"))
        self.assertIn("解析 0.464974", self.read("#readout"))
