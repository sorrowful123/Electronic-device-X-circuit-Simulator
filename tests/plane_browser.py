"""M4 end-to-end checks with the real CAD page and HTTP solver."""

import json
from shutil import which
from threading import Thread
import unittest

from playwright.sync_api import sync_playwright, expect

from gui.server import create_server
from gui.plane import solve_plane


class PlaneBrowser(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        server = create_server('127.0.0.1', 0)
        cls.url = f'http://127.0.0.1:{server.server_port}'
        t = Thread(target=server.serve_forever, daemon=True)
        t.start()
        cls.addClassCleanup(server.server_close)
        cls.addClassCleanup(t.join)
        cls.addClassCleanup(server.shutdown)
        pw = sync_playwright().start()
        cls.addClassCleanup(pw.stop)
        cls.browser = pw.chromium.launch(executable_path=which('chromium'))
        cls.addClassCleanup(cls.browser.close)

    def setUp(self):
        self.p = self.browser.new_page(viewport={'width': 1360, 'height': 930})
        self.addCleanup(self.p.close)
        errors = []
        self.p.on('pageerror', lambda exc: errors.append(str(exc)))
        self.p.on('console', lambda m: errors.append(m.text) if 'Content Security Policy' in m.text else None)
        self.addCleanup(self.assertEqual, errors, [])
        self.assertEqual(self.p.goto(self.url+'/plane').status, 200)

    def solve(self):
        p = self.p
        with p.expect_response('**/api/plane', timeout=15000) as info:
            p.click('#runPlane')
        r = info.value
        self.assertEqual(r.status, 200, r.text()[:150])
        expect(p.locator('#planeResults')).to_be_visible()
        return r.request.post_data_json, r.json()

    def test_model_roundtrip_and_remesh(self):
        p = self.p
        full, a = self.solve()
        self.assertAlmostEqual(a['capacitance']*1e12, 68.153, delta=.02)
        p.click('#halfPlate')
        expect(p.locator('#planeResults')).to_be_hidden()
        half, b = self.solve()
        self.assertLess(b['capacitance'], a['capacitance'])
        self.assertIn(.75, half['x'])
        p.click('#measure')
        p.select_option('#objects', '3')
        p.fill('#dim-x', '.73')
        p.click('#applySize')
        with p.expect_download() as download:
            p.click('#savePlane')
        saved = json.loads(download.value.path().read_text())
        self.assertNotIn('cells', saved)
        p.click('#clear')
        p.set_input_files('#openPlane', download.value.path())
        expect(p.locator('#planeStatus')).to_contain_text('載入')
        p.select_option('#pitchPlane', '0.03125')
        model, c = self.solve()
        self.assertIn(.73, model['x'])
        self.assertGreater(len(model['x']), len(half['x']))
        self.assertAlmostEqual(c['lengths']['3/直線'], 1.52e-6, delta=1e-18)
        p.locator('#potentialMap').hover()
        expect(p.locator('#probePlane')).to_contain_text('V/m')
        p.set_input_files('#openPlane', dict(name='bad.json', mimeType='application/json',
                                             buffer=b'{"version":1}'))
        expect(p.locator('#planeStatus')).to_contain_text('失敗')
        self.assertEqual(p.evaluate("scene[3].x"), .73)

    def test_lost_overlapping_blank_and_scope(self):
        p = self.p
        p.click('#edgeToggle')
        p.select_option('#edgeMenu', '-1/下邊')
        p.select_option('#edgeKind', 'potential')
        p.click('#edgeApply')
        expect(p.locator('#edgeStatus')).to_contain_text('重疊')
        p.click('[data-tool="trim"]')
        p.locator('#field').click(position={'x': 130, 'y': 1})
        expect(p.locator('#runPlane')).to_be_disabled()
        p.click('#undo')
        p.click('#physics summary')
        p.fill('#sourceScale', '-30')
        p.click('[data-scope="F"]')
        p.click('#runPlane')
        expect(p.locator('#planeStatus')).to_contain_text('區域 F')
        p.click('#clear')
        p.click('#runPlane')
        expect(p.locator('#planeStatus')).to_contain_text('空白')

    def test_draw_fill_and_solve(self):
        p = self.p
        p.click('#clear')
        p.click('[data-tool="line"]')
        width, height = p.locator('#field').evaluate('c=>[c.clientWidth,c.clientHeight]')
        for x in (1, width-1):
            p.locator('#field').click(position={'x': x, 'y': height/2})
        p.click('[data-tool="bucket"]')
        for letter, y in (('A', .75), ('B', .25)):
            p.select_option('#target', letter)
            p.locator('#field').click(position={'x': 100, 'y': height*y})
        p.click('#edgeToggle')
        for key, value in (('-1/下邊', '0'), ('-1/上邊', '1')):
            p.select_option('#edgeMenu', key)
            p.select_option('#edgeKind', 'potential')
            p.fill('#edgeValue', value)
            p.click('#edgeApply')
        data, result = self.solve()
        self.assertEqual(set(sum(data['cells'], [])), {1, 2})
        self.assertGreater(result['capacitance'], 0)

    def test_preserve_electrode_on_resize_and_probe_symmetry(self):
        p = self.p
        p.click('#halfPlate')
        self.solve()
        expect(p.locator('#probePlane')).to_contain_text('E = (0,')
        p.click('#domainToggle')
        p.fill('#extentY1', '1.2')
        p.click('#resizePlane')
        expect(p.locator('#runPlane')).to_be_disabled()
        self.assertEqual(p.evaluate('scene[3].y'), 1)
        p.click('#ackPlane')
        data, _ = self.solve()
        self.assertEqual(data['y'][-1], 1.2)
        self.assertIn(1, data['y'])

    def test_failed_import_rolls_back_pitch_and_probe(self):
        p = self.p
        p.locator('#field').click(position={'x': 240, 'y': 90})
        old = p.evaluate("JSON.stringify([probe, extent, $('meshStep').value, scene])")
        broken = p.evaluate('JSON.parse(PlaneModel.encode())')
        broken['scene'][0]['x'] = -1
        p.set_input_files('#openPlane', dict(name='bad.json', mimeType='application/json',
                                             buffer=json.dumps(broken).encode()))
        expect(p.locator('#planeStatus')).to_contain_text('失敗')
        self.assertEqual(old, p.evaluate("JSON.stringify([probe, extent, $('meshStep').value, scene])"))

    def test_geometry_undo_keeps_later_source_edits(self):
        p = self.p
        p.click('#halfPlate')
        p.click('#physics summary')
        p.fill('#sourceScale', '27')
        p.get_by_label('A 體電荷密度').fill('38')
        p.get_by_label('A 相對介電常數').fill('4.1')
        p.click('#undo')
        expect(p.locator('#fullPlate')).to_have_attribute('aria-pressed', 'true')
        expect(p.locator('#sourceScale')).to_have_value('27')
        expect(p.get_by_label('A 體電荷密度')).to_have_value('38')
        expect(p.get_by_label('A 相對介電常數')).to_have_value('4.1')

    def test_mesh_download_preserves_physics(self):
        p = self.p
        p.click('#physics summary')
        p.fill('#sourceScale', '-10')
        p.get_by_label('A 體電荷密度').fill('178')
        p.get_by_label('A 相對介電常數').fill('4.2')
        p.click('#meshToggle')
        with p.expect_download() as download:
            p.click('#meshSave')
        data = json.loads(download.value.path().read_text())
        request, result = self.solve()
        for key in request:
            self.assertEqual(data[key], request[key], key)
        self.assertAlmostEqual(solve_plane(data)['body'], result['body'], delta=1e-23)
        self.assertGreater(result['body'], 5e-10)
        self.assertIsNone(result['capacitance'])

    def test_solid_converts_to_outline_after_reload(self):
        p = self.p
        p.click('#examples summary')
        p.click('#meshDemo')
        saved = p.evaluate('PlaneModel.encode()')
        p.set_input_files('#openPlane', dict(name='thin.json', mimeType='application/json',
                                             buffer=saved.encode()))
        expect(p.locator('#planeStatus')).to_contain_text('載入')
        p.click('#measure')
        p.select_option('#objects', '0')
        p.select_option('#geomMode', 'outline')
        expect(p.locator('#dim-thickness')).to_have_value('0.1')

    def test_stale_response_and_mobile(self):
        p = self.p
        p.evaluate("""() => {
          const request=window.fetch;
          window.fetch=async (...args)=>{
            const response=await request(...args);
            await new Promise(done=>{
              window.release=done;
              document.body.dataset.waiting='yes';
            });
            window.fetch=request;
            return response;
          };
        }""")
        p.click('#runPlane')
        expect(p.locator('body')).to_have_attribute('data-waiting','yes')
        p.click('#halfPlate')
        p.evaluate('release()')
        expect(p.locator('#runPlane')).to_be_enabled()
        expect(p.locator('#planeResults')).to_be_hidden()
        p.set_viewport_size({'width': 390, 'height': 860})
        self.solve()
        self.assertLessEqual(p.evaluate('document.body.scrollWidth'), 390)
