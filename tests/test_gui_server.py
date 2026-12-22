"""Loopback checks for the browser interface, without a browser dependency."""

from http.client import HTTPConnection
import json
from threading import Thread
import unittest

import numpy as np

from gui.server import create_server
from tests.test_gui_poisson import CASE


class BrowserServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        server = create_server("127.0.0.1", 0)
        cls.address = server.server_address
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        cls.addClassCleanup(server.server_close)
        cls.addClassCleanup(thread.join)
        cls.addClassCleanup(server.shutdown)

    def request(self, path, body=None, mime="application/json", headers=None):
        client = HTTPConnection(*self.address, timeout=10)
        self.addCleanup(client.close)
        client.request("GET" if body is None else "POST", path, body,
                       {"Content-Type": mime, **(headers or {})})
        result = client.getresponse()
        return result.status, result.read().decode()

    def test_assets_are_allowlisted(self):
        for path in ("/", "/app.js", "/plot.js", "/paint.js", "/style.css"):
            status, content = self.request(path)
            self.assertEqual(status, 200, path)
            self.assertTrue(content)
        for path in ("/../README.md", "/device/poisson.py", "/.git/config"):
            self.assertEqual(self.request(path)[0], 404)

    def test_preview_matches_initial_coordinates_without_solving(self):
        from tests.test_mesh_modes import config
        from unittest.mock import patch
        case = config(rows=[dict(width="7", h1="1", h2="4")])
        with patch("gui.poisson.solve_poisson") as solve:
            status, body = self.request("/api/mesh", json.dumps(case))
            self.assertEqual(status, 200)
            solve.assert_not_called()
        preview = json.loads(body)
        self.assertNotIn("phi", preview)
        self.assertEqual(preview["meshInfo"]["counts"], [3])
        status, body = self.request("/api/poisson", json.dumps(case))
        self.assertEqual(status, 200)
        self.assertEqual(preview["x"], json.loads(body)["x"])

    def test_solve_and_invalid_request(self):
        status, body = self.request("/api/poisson", json.dumps(CASE))
        self.assertEqual(status, 200)
        np.testing.assert_allclose(json.loads(body)["phi"], [0, 1, 9], rtol=1e-12, atol=1e-12)
        status, body = self.request("/api/poisson", json.dumps(dict(CASE, right="NaN")))
        self.assertEqual(status, 422)
        self.assertEqual(json.loads(body)["field"], "right")
        self.assertEqual(self.request("/api/poisson", "{")[0], 400)
        self.assertEqual(self.request("/api/poisson", "{}", "text/plain")[0], 415)
        self.assertEqual(self.request("/api/poisson", "{}", headers={
            "Content-Length": "100000000"
        })[0], 413)
        self.assertEqual(self.request("/api/other", "{}")[0], 404)
