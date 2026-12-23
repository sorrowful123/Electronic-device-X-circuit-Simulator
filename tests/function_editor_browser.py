"""Optional checks for the standalone v4 prototype, independent of the M2 server."""

import unittest
from pathlib import Path
from shutil import which

from playwright.sync_api import sync_playwright


PROTOTYPE = Path(__file__).resolve().parents[1] / "prototypes" / "Device-Lab-v4.html"


class FunctionEditorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        playwright = sync_playwright().start()
        cls.addClassCleanup(playwright.stop)
        cls.browser = playwright.chromium.launch(executable_path=which("chromium"))
        cls.addClassCleanup(cls.browser.close)

    def setUp(self):
        self.page = self.browser.new_page(locale="zh-TW")
        self.addCleanup(self.page.close)
        self.errors = []
        self.page.on("pageerror", lambda error: self.errors.append(str(error)))
        self.page.on("request", lambda request: self.errors.append(request.url))
        self.page.set_content(PROTOTYPE.read_text(encoding="utf-8"))

    def tearDown(self):
        self.assertEqual(self.errors, [])

    def click(self, name):
        self.page.get_by_role("button", name=name, exact=True).click()

    def edit(self, name, expression):
        self.click(f"編輯 {name}")
        self.page.locator("#expr").fill(expression)

    def values(self, name, coordinates):
        # Probe exact x values, including open endpoints between preview samples.
        return self.page.evaluate("""([name, xs]) => xs.map(x => {
            remaining = 1024;
            refBudget = 4096;
            try {
                const y = compiled[names.indexOf(name)].v(x);
                if (!Number.isFinite(y)) throw Error("Non-finite result");
                return y;
            } catch (error) {
                if (error === OUT) return null;
                throw error;
            }
        })""", [name, coordinates])

    def test_compare_domains(self):
        self.assertEqual(self.page.locator("#curve2").get_attribute("d").count("M"), 3)
        for operation, interval in [
            ("f + g", "[1, 9]"), ("f − g", "[1, 9]"), ("f × g", "[4, 6)"),
            ("f ÷ g", "[4, 6)"), ("f(g(x))", "[4, 6)"),
        ]:
            with self.subTest(operation=operation):
                self.click(operation)
                self.assertIn(interval, self.page.locator("#rangeLine span").last.inner_text())
        self.page.get_by_label("a 精確值", exact=True).fill("2.5")
        self.assertEqual(self.page.locator("#curve2").get_attribute("d"), "")
        self.click("f + g")
        self.assertEqual(self.page.locator("#curve2").get_attribute("d").count("M"), 2)

    def test_missing_values_zero_and_composition(self):
        self.edit("f", "2x{1≤x<6}")
        self.edit("g", "x-5{4≤x≤9}")
        xs = [0, 2, 4, 5, 6, 9, 10]
        for expression, expected in [
            ("f(x)+g(x)", [None, 4, 7, 10, 1, 4, None]),
            ("f(x)-g(x)", [None, 4, 9, 10, -1, -4, None]),
            ("f(x)g(x)", [None, None, -8, 0, None, None, None]),
            ("f(x)/g(x)", [None, None, -8, None, None, None, None]),
            ("f(g(x))", [None, None, -2, 0, None, None, None]),
        ]:
            with self.subTest(expression=expression):
                self.edit("h", expression)
                self.assertEqual(self.values("h", xs), expected)
        self.page.locator("#strict").select_option("both")
        self.assertEqual(self.values("h", xs), [None] * len(xs))

    def test_shared_endpoint_and_shifted_terms(self):
        self.edit("f", "2{1≤x≤3}")
        self.edit("g", "4{3≤x≤6}")
        self.assertEqual(self.values("h", [0, 2, 3, 4, 7]), [None, 2, 6, 4, None])
        self.assertEqual(self.page.locator('.end2[data-x="3"][data-closed="false"]').count(), 2)
        self.edit("h", "sum(k,0,1,f(x-3k))")
        self.assertEqual(self.values("h", [1, 3, 3.5, 4, 6]), [2, 2, None, 2, 2])
        self.edit("h", "prod(k,0,1,f(x-k))")
        self.assertEqual(self.values("h", [1, 2, 3, 4]), [None, 4, 4, None])

    def test_keypad_and_integer_slider(self):
        self.page.locator("#preset").select_option("empty")
        for key in ["∑", "數字", "1", "下一格 →", "3", "下一格 →", "常用", "k", "×", "x"]:
            self.click(key)
        self.assertEqual(self.values("f", [2]), [12])
        self.page.locator("#preset").select_option("sum")
        curve = self.page.locator("#curve1")
        before = curve.get_attribute("d")
        self.page.get_by_label("調整 N", exact=True).press("ArrowLeft")
        self.assertNotEqual(curve.get_attribute("d"), before)

    def test_references_and_visibility(self):
        self.page.set_viewport_size({"width": 390, "height": 844})
        self.click("＋ 新增函數")
        self.click("插入 h(x)")
        self.click("顯示 h")
        self.assertEqual(self.values("p", [5]), self.values("h", [5]))
        self.assertTrue(self.page.locator("#curve3").get_attribute("d"))
        self.click("移除 h")
        self.assertIn("正在引用", self.page.locator("#message").inner_text())
        self.edit("h", "p(x)")
        self.assertIn("循環引用", self.page.locator("#message").inner_text())
        self.assertEqual(self.page.locator("#curve3").get_attribute("d"), "")
        self.assertTrue(self.page.evaluate("document.documentElement.scrollWidth <= innerWidth"))
