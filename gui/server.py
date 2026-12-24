"""Local, stateless HTTP adapter. Serve only the workbench's own assets."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Lock

from .poisson import InputError, solve_case
from .schematic import solve_schematic
from .pn import solve_pn
from .plane import solve_plane
from .cad import editor_assets


ASSETS = {
    "/plane.css": ("plane.css", "text/css"),
    "/plane.js": ("plane.js", "text/javascript"),
    "/plane-model.js": ("plane-model.js", "text/javascript"),
    "/pn": ("pn.html", "text/html"),
    "/pn.css": ("pn.css", "text/css"),
    "/pn.js": ("pn.js", "text/javascript"),
    "/circuit": ("schematic.html", "text/html"),
    "/schematic.css": ("schematic.css", "text/css"),
    "/schematic.js": ("schematic.js", "text/javascript"),
    "/symbols.js": ("symbols.js", "text/javascript"),
    "/schematic-data.js": ("schematic-data.js", "text/javascript"),
    "/traces.js": ("traces.js", "text/javascript"),
    "/": ("index.html", "text/html"),
    "/app.js": ("app.js", "text/javascript"),
    "/plot.js": ("plot.js", "text/javascript"),
    "/paint.js": ("paint.js", "text/javascript"),
    "/meshing.js": ("meshing.js", "text/javascript"),
    "/style.css": ("style.css", "text/css"),
}
MAX_BODY = 2 * 1024 * 1024


class Handler(BaseHTTPRequestHandler):
    timeout = 30

    def _send(self, status, content, mime):
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; img-src 'self' data:; object-src 'none'; base-uri 'none'; "
                         "frame-ancestors 'none'; form-action 'none'")
        self.end_headers()
        self.wfile.write(content)

    def _json(self, status, **data):
        content = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
        self._send(status, content, "application/json")

    def do_GET(self):
        route = self.path.partition("?")[0]
        if route in ("/plane", "/cad.js", "/cad.css"):
            return self._send(200, *editor_assets()[route])
        asset = ASSETS.get(route)
        if not asset:
            return self._json(404, error="找不到頁面。")
        filename, mime = asset
        content = (Path(__file__).parent / "static" / filename).read_bytes()
        self._send(200, content, mime)

    def do_POST(self):
        if self.path not in ("/api/poisson", "/api/mesh", "/api/circuit", "/api/pn", "/api/plane"):
            return self._json(404, error="找不到這項模擬。")
        if self.headers.get_content_type() != "application/json":
            return self._json(415, error="請使用 JSON 格式。")
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= MAX_BODY:
                return self._json(413, error="設定內容須介於 1 byte 至 2 MiB。")
            data = json.loads(self.rfile.read(size).decode("utf-8"))
        except (ValueError, RecursionError):
            return self._json(400, error="無法解析模擬設定。")
        try:
            # Serialize solves so simultaneous tabs cannot overlap warning contexts.
            with self.server.solve_lock:
                if self.path == "/api/circuit":
                    result = solve_schematic(data)
                elif self.path == "/api/pn":
                    result = solve_pn(data)
                elif self.path == "/api/plane":
                    result = solve_plane(data)
                else:
                    result = solve_case(data, preview=self.path == "/api/mesh")
            self._json(200, **result)
        except InputError as exc:
            self._json(422, error=str(exc), field=exc.field)
        except (ValueError, ArithmeticError, RuntimeError) as exc:
            if self.path == "/api/circuit":
                return self._json(422, error=f"無法求解。{exc}")
            self._json(422, error=f"求解失敗，請檢查網格與數值尺度。{exc}")


def create_server(host, port):
    server = ThreadingHTTPServer((host, port), Handler)
    server.solve_lock = Lock()
    return server
