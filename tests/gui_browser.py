"""Optional end-to-end smoke test. Run with python3 -m tests.gui_browser."""

import csv
import json
from math import isclose
from pathlib import Path
from shutil import which
from threading import Thread

from playwright.sync_api import expect, sync_playwright

from gui.server import create_server


def check_paint(page):
    # The interface is at 1/3 of the line, not halfway between the endpoints.
    page.locator("#preset").select_option("interface")
    strip = page.locator("#strip")
    line = strip.bounding_box()
    page.locator("#regions button").first.click()
    strip.click(position={"x": line["width"] * .40, "y": 16})
    page.locator("#run").click()
    expect(page.locator("#state")).to_contain_text("已求解 · #02")
    expect(page.locator("#plot .band")).to_have_count(1)
    with page.expect_download() as export:
        page.locator("#csv").click()
    with Path(export.value.path()).open() as f:
        assert [r["right_region"] for r in csv.DictReader(f)] == ["A", "A", ""]
    page.locator("#undo").click()
    expect(page.locator("#state")).to_contain_text("尚未執行")
    expect(page.locator("#plot .band")).to_have_count(1)
    page.locator("#contacts button").nth(1).click()
    page.locator("#leftPoint").click()
    page.locator("#contacts button").first.click()
    page.locator("#rightPoint").click()
    page.locator("#run").click()
    expect(page.locator("#state")).to_contain_text("已求解 · #03")
    bands = page.locator("#plot .band")
    expect(bands).to_have_count(2)
    widths = [float(bar.get_attribute("width")) for bar in bands.all()]
    assert isclose(widths[1]/widths[0], 2, rel_tol=1e-6)
    page.locator('[data-quantity="rho"]').click()
    expect(page.locator("#dots")).to_be_disabled()
    assert " H" in page.locator("#plot .series").first.get_attribute("d")
    with page.expect_download() as export:
        page.locator("#csv").click()
    with Path(export.value.path()).open() as f:
        rows = list(csv.DictReader(f))
    assert [row["contact"] for row in rows] == ["left:Q", "", "right:P"]
    assert [row["right_region"] for row in rows] == ["A", "B", ""]
    assert [float(row["rho_C_per_m3"]) for row in rows] == [-2, 2, 4]
    assert all(isclose(float(r["phi_V"]), v, abs_tol=1e-12) for r, v in zip(rows, [3, 2, 0]))
    with page.expect_download() as settings:
        page.locator("#save").click()
    saved = Path(settings.value.path()).read_bytes()
    page.locator("#reset").click()
    page.locator("#file").set_input_files(
        {"name": "paint.json", "mimeType": "application/json", "buffer": saved})
    expect(page.locator("#leftPoint")).to_contain_text("Q")
    expect(page.locator("#rightPoint")).to_contain_text("P")
    page.locator("#coordinates").fill("0, 1, 2, 3")
    page.locator("#run").click()
    expect(page.locator("#error")).to_contain_text("網格")
    expect(page.locator("#total")).to_have_text("3")
    page.locator("#resetEdges").click()
    page.locator("#addRegion").click()
    page.locator("#paintRho").fill("123")
    line = strip.bounding_box()
    page.mouse.move(line["x"] + 4, line["y"] + 16)
    page.mouse.down()
    page.mouse.move(line["x"] + line["width"] - 4, line["y"] + 16)
    page.mouse.up()
    with page.expect_download() as settings:
        page.locator("#save").click()
    data = json.loads(Path(settings.value.path()).read_bytes())
    assert data["paint"]["edges"] == [2, 2, 2]
    assert data["paint"]["regions"][2]["rho"] == "123"
    page.locator("#regions button").first.click()
    page.locator("#from").fill("2")
    page.locator("#to").fill("2")
    page.locator("#applyRange").click()
    page.locator("#run").click()
    expect(page.locator("#state")).to_contain_text("已求解 · #04")
    expect(page.locator("#plot .band")).to_have_count(3)
    with page.expect_download() as export:
        page.locator("#csv").click()
    with Path(export.value.path()).open() as f:
        values = list(csv.DictReader(f))
    assert [r["right_rho_C_per_m3"] for r in values] == ["123", "-2", "123", ""]


def check(page, url):
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.goto(url)
    rows = page.locator("#history tbody tr")
    expect(rows).to_have_count(1)
    expect(page.locator("#plot circle.vertex")).to_have_count(17)
    check_paint(page)
    page.reload()
    expect(rows).to_have_count(1)
    page.locator("#preset").select_option("three")
    expect(page.locator("#state")).to_contain_text("未執行")
    page.locator("#run").click()
    expect(rows).to_have_count(2)
    points = page.locator("#plot circle.vertex")
    expect(points).to_have_count(3)
    x = [float(el.get_attribute("cx")) for el in points.all()]
    assert abs((x[1] - x[0]) / (x[2] - x[0]) - 1 / 3) < 1e-5
    page.locator("#right").fill("12")
    page.locator("#run").click()
    expect(rows).to_have_count(3)
    expect(page.locator("#plot .series")).to_have_count(2)
    expect(page.locator("#maximum")).to_have_text("12")
    page.locator("#coordinates").fill("0, 0, 3")
    page.locator("#run").click()
    expect(page.locator("#error")).to_contain_text("座標")
    expect(page.locator("#coordinates")).to_be_focused()
    expect(rows).to_have_count(3)
    expect(page.locator("#maximum")).to_have_text("12")
    page.locator("#dataTab").click()
    expect(page.locator("#values tbody tr")).to_have_count(3)
    with page.expect_download() as saved:
        page.locator("#csv").click()
    with Path(saved.value.path()).open(encoding="utf-8-sig") as f:
        values = list(csv.DictReader(f))
    assert [round(float(row["phi_V"]), 10) for row in values] == [0, 2, 12]
    assert [row["residual_unit"] for row in values] == ["V", "C/m^2", "V"]
    page.locator("#historyTab").click()
    rows.nth(1).get_by_role("button", name="載入").click()
    expect(page.locator("#right")).to_have_value("9")
    expect(page.locator("#maximum")).to_have_text("9")
    page.locator('[data-quantity="field"]').click()
    expect(page.locator("#plot")).to_contain_text("V/m")
    page.locator('[data-quantity="rho"]').click()
    expect(page.locator("#plot")).to_contain_text("C/m³")
    with page.expect_download() as settings:
        page.locator("#save").click()
    config = Path(settings.value.path()).read_bytes()
    assert json.loads(config)["right"] == "9"
    page.locator("#reset").click()
    expect(page.locator("#mesh")).to_have_value("uniform")
    page.locator("#file").set_input_files(
        {"name": "case.json", "mimeType": "application/json", "buffer": config})
    expect(page.locator("#coordinates")).to_have_value("0, 1, 3")
    expect(page.locator("#right")).to_have_value("9")
    page.locator("#preset").select_option("sine")
    page.locator("#profile").select_option("constant")
    page.locator("#rho").fill("0")
    page.locator("#segments").fill("128")
    page.locator("#run").click()
    expect(rows).to_have_count(4)
    page.locator('[data-quantity="field"]').click()
    # Zero charge and uniform dielectric give a constant field. Plotting
    # roundoff over the entire y range would suggest a spurious variation.
    labels = page.locator('#plot text[text-anchor="end"]').all_text_contents()
    assert len(labels) == len(set(labels)) >= 2, labels
    assert page.locator("#plot .series").evaluate("e => e.getBBox().height") < 1
    page.locator("#plot").press("ArrowRight")
    expect(page.locator("#plot g")).to_contain_text("第 66 段")
    page.locator("#dataTab").click()
    page.locator("#next").click()
    expect(page.locator("#page")).to_contain_text("51–100 / 129")
    page.locator("#next").click()
    expect(page.locator("#values tbody tr")).to_have_count(29)
    expect(page.locator("#next")).to_be_disabled()
    page.set_viewport_size({"width": 390, "height": 844})
    expect(page.locator("#plot")).to_be_visible()
    page.locator("#run").click()
    expect(rows).to_have_count(5)
    expect(page.locator("#chart .toolbar")).to_be_in_viewport(ratio=0.95)
    assert page.locator("#chart").bounding_box()["y"] >= page.locator(".topbar").bounding_box()["height"]
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.locator("#reset").click()
    page.locator("nav a[href='#painting']").click()
    expect(page.locator("#strip")).to_be_in_viewport(ratio=1)
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert not errors, errors


def check_meshing(page, url):
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.goto(url)
    expect(page.locator("#history tbody tr")).to_have_count(1)
    expect(page.locator('#mesh option[value="manual"]')).to_have_count(1, timeout=1000)
    page.locator("#mesh").select_option("manual")
    intervals = page.locator("#intervals .interval")
    expect(intervals).to_have_count(2)
    intervals.first.locator(".n").fill("3")
    intervals.first.locator(".ratio").fill("2")
    intervals.last.locator(".spacing").select_option("ends")
    intervals.last.locator(".h1").fill("0.05")
    intervals.last.locator(".h2").fill("0.05")
    page.locator("#mesh").select_option("uniform")
    expect(page.locator("#mismatch")).to_be_hidden(timeout=1000)
    page.locator("#mesh").select_option("manual")
    expect(intervals.first.locator(".ratio")).to_have_value("2")
    expect(intervals.last.locator(".h2")).to_have_value("0.05")
    page.locator("#preview").click()
    expect(page.locator("#meshReport")).to_contain_text("預覽")
    expect(page.locator("#meshReport")).to_contain_text("13 段")
    expect(page.locator("#total")).to_have_text("1")
    page.locator("#run").click()
    expect(page.locator("#total")).to_have_text("2")
    expect(page.locator("#plot .band")).to_have_count(2)
    widths = [float(el.get_attribute("width")) for el in page.locator("#plot .band").all()]
    ends = [float(el.get_attribute("cx")) for el in page.locator('#plot circle[cy="33"]').all()]
    assert isclose(sum(widths), ends[1]-ends[0], rel_tol=1e-6), widths
    assert isclose(widths[0], widths[1], rel_tol=1e-6)
    with page.expect_download() as settings:
        page.locator("#save").click()
    saved = Path(settings.value.path()).read_bytes()
    assert json.loads(saved)["paint"]["edges"] == [0, 1]
    page.locator("#reset").click()
    page.locator("#file").set_input_files(
        {"name": "manual.json", "mimeType": "application/json", "buffer": saved})
    expect(intervals.first.locator(".ratio")).to_have_value("2")
    expect(intervals.last.locator(".h2")).to_have_value("0.05")
    page.locator("#mesh").select_option("rules")
    page.locator("#target").fill("16")
    page.locator("#run").click()
    expect(page.locator("#total")).to_have_text("3")
    expect(page.locator("#meshReport")).to_contain_text("16 段")
    page.locator("#limit").fill("8")
    page.locator("#run").click()
    expect(page.locator("#error")).to_contain_text("上限")
    expect(page.locator("#total")).to_have_text("3")
    page.locator("#preset").select_option("adaptive")
    page.locator("#run").click()
    expect(page.locator("#total")).to_have_text("4")
    expect(page.locator("#meshReport")).to_contain_text("達標")
    expect(page.locator("#meshReport")).to_contain_text("第 2 輪")
    page.locator("#preset").select_option("three")
    page.locator("#mesh").select_option("manual")
    expect(intervals).to_have_count(2, timeout=1200)
    expect(intervals.last.locator(".extentValue")).to_have_value("3")
    page.locator("#run").click()
    expect(page.locator("#total")).to_have_text("5")
    expect(page.locator("#maximum")).to_have_text("9")
    page.locator("#preset").select_option("manual")
    intervals.first.locator(".ratio").fill("1.2")
    page.locator("#mesh").select_option("custom")
    page.locator("#mesh").select_option("manual")
    expect(intervals.first.locator(".ratio")).to_have_value("1.2")
    page.locator("#addInterval").click()
    expect(intervals).to_have_count(3)
    intervals.last.locator("button").click()
    expect(intervals).to_have_count(2)
    page.set_viewport_size({"width": 390, "height": 844})
    page.locator("#preview").click()
    expect(page.locator("#meshReport")).to_contain_text("預覽")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert not errors, errors


def main():
    with create_server("127.0.0.1", 0) as server, sync_playwright() as pw:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            browser = pw.chromium.launch(executable_path=which("chromium"))
            check_meshing(browser.new_page(), f"http://127.0.0.1:{server.server_port}/")
            check(browser.new_page(), f"http://127.0.0.1:{server.server_port}/")
            browser.close()
        finally:
            server.shutdown()
            thread.join()
    print("Poisson browser checks passed")


if __name__ == "__main__":
    main()
