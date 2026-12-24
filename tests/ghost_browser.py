"""Check the educational trace on real DOM and independently check its Poisson values."""
from pathlib import Path
from shutil import which
import unittest

from playwright.sync_api import sync_playwright, expect


class GhostBrowser(unittest.TestCase):
    def setUp(self):
        html = Path(__file__).resolve().parents[1]/'prototypes/Device-Lab-ghost.html'
        self.assertTrue(html.is_file())
        pw = sync_playwright().start()
        self.addCleanup(pw.stop)
        browser = pw.chromium.launch(executable_path=which("chromium"))
        self.addCleanup(browser.close)
        p = self.p = browser.new_page(viewport={'width': 1360, 'height': 960})
        errors = []
        p.on('pageerror', lambda exc: errors.append(str(exc)))
        self.addCleanup(self.assertEqual, errors, [])
        p.set_content(html.read_text(encoding="utf-8"))

    def test_first_second_and_short_tile(self):
        p = self.p
        self.assertEqual(p.locator('#tile [data-index]').evaluate_all(
                             'xs => xs.map(x=>+x.dataset.index)'), [0, 1, 2, 3, 4, 5])
        p.click('[data-step="3"]')
        expect(p.locator('#outcome')).to_contain_text('0.2200')
        p.click('[data-block="1"]')
        self.assertEqual(p.locator('#tile [data-index]').evaluate_all(
            'xs=>xs.map(x=>+x.dataset.index)'), [4, 5, 6, 7, 8, 9])
        p.click('#tile [data-index="5"]')
        expect(p.locator('#outcome')).to_contain_text('−0.4400')
        p.click('[data-block="2"]')
        expect(p.locator('#tail')).to_contain_text('2 / 4')
        expect(p.locator('#tile .inactive')).to_have_count(2)
        p.click('[data-step="4"]')
        expect(p.locator('#writes .own')).to_have_count(2)
        p.click('[data-step="5"]')
        expect(p.locator('#finalError')).to_contain_text('0.000000')

    def test_global_adjustment_reaches_other_blocks_and_mobile(self):
        p = self.p
        p.set_viewport_size({'width': 390, 'height': 880})
        p.click('#sourceMode')
        p.click('[data-step="5"]')
        # Unit interval, charge 0.4 at x=5/11. Green function at x=1/11.
        self.assertAlmostEqual(float(p.locator('#writes [data-index="1"]').get_attribute('data-value')),
                               .4*6/121, delta=1e-12)
        for width in ['2', '4', '8']:
            p.select_option('#width', width)
            p.click('[data-step="5"]')
            expect(p.locator('#finalError')).to_contain_text('0.000000')
            self.assertLessEqual(p.evaluate('document.documentElement.scrollWidth'), 390)
