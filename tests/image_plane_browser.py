"""Offline interaction checks for a generated mirror-charge report."""

from pathlib import Path
from shutil import which
import sys

from playwright.sync_api import sync_playwright


def check(path):
    errors = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=which("chromium"))
        page = browser.new_page(locale="zh-TW")
        page.set_default_timeout(2000)
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.on("request", lambda req: errors.append(req.url))
        page.set_content(path.read_text(encoding="utf-8"))

        def click(label):
            page.get_by_role("button", name=label, exact=True).click()

        def read(selector):
            return page.locator(selector).inner_text()

        def image():
            return page.locator("canvas").evaluate("el => el.toDataURL()")

        for width in (1280, 768, 390, 320):
            page.set_viewport_size({"width": width, "height": 930})
            click("圓柱")
            click("放大畫布")
            click("10R")
            assert "198.922" in read("#value")
            assert "+2.895" in read("#shift")
            assert "0.724" in read("#bias")
            assert "-2.1706%" in read("#insight")
            assert "197.492" in read("#ref")
            # Rightmost point of the dashed circle in the 6 × 3 μm window.
            outline = page.locator("canvas").evaluate("""el => {
                const ctx = el.getContext('2d'), scale = el.height/3;
                const x = el.width/2 + .75*scale, y = el.height - 1.25*scale;
                return ctx.getImageData(x, y+2, 1, 1).data[0];
            }""")
            assert outline < 80, outline
            grounded = image()
            click("解析邊界")
            assert grounded != image()
            click("外框接地")
            assert grounded == image()
            page.locator("input[type=range]").press("End")
            assert "+0.0276" in read("#shift")
            click("間隙電場")
            assert "1.872149" in read("#value")
            click("線電荷")
            assert "1.942785" in read("#value")
            assert page.locator("tbody tr").count() == 5
            click("加密網格")
            click("125 nm")
            assert "5.098" in read("#error")
            assert page.locator("tbody tr").count() == 4
            assert page.locator("body").evaluate("el=>el.scrollWidth<=innerWidth")
            click("圓柱")
            click("每米電容")
            assert "185.588" in read("#value")
            assert page.locator("body").evaluate("el=>el.scrollWidth<=innerWidth")
            assert not errors, errors
        browser.close()


if __name__ == "__main__":
    check(Path(sys.argv[1]))
    print("離線報告的圖表、邊界、滑桿和四種視窗寬度通過")
