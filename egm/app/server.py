"""EGM Studio: brauzerda ishlaydigan foydalanuvchi interfeysi (faqat Python standart kutubxonasi).

Ishga tushirish:  python -m egm.app   (yoki Windows'da EGM_Studio.bat)
So'ng brauzerda http://127.0.0.1:8765 ochiladi. Server faqat shu kompyuterdan (127.0.0.1) so'rov qabul qiladi.
"""
from __future__ import annotations
import json, pathlib, sys, threading, traceback, webbrowser
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from . import api

STATIC = pathlib.Path(__file__).with_name("static")
ROUTES = {"/api/data": api.data, "/api/identify": api.identify, "/api/solvers": api.solvers,
          "/api/optimize": api.optimize, "/api/forecast": api.forecast}
MAX_BODY = 5 * 1024 * 1024


class Handler(BaseHTTPRequestHandler):
    server_version = "EGMStudio/0.3"

    def log_message(self, fmt, *args):
        sys.stderr.write("[EGM Studio] " + fmt % args + "\n")

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(data)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            return self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
        if path == "/api/data":
            return self._call(api.data, {})
        self._send(404, {"error": "topilmadi"})

    def do_POST(self):
        path = self.path.split("?")[0]
        fn = ROUTES.get(path)
        if fn is None:
            return self._send(404, {"error": "topilmadi"})
        n = int(self.headers.get("Content-Length", 0))
        if n > MAX_BODY:
            return self._send(413, {"error": "fayl juda katta (5 MB gacha)"})
        try:
            args = json.loads(self.rfile.read(n) or b"{}")
        except json.JSONDecodeError:
            return self._send(400, {"error": "noto'g'ri so'rov"})
        if path == "/api/forecast" and not args.get("csv_text") and args.get("rmse") is None:
            args["rmse"] = api.default_rmse()
        self._call(fn, args)

    def _call(self, fn, args):
        try:
            self._send(200, fn(**args))
        except (ValueError, TypeError) as e:
            self._send(400, {"error": str(e)})
        except Exception as e:  # noqa: BLE001
            traceback.print_exc(); self._send(500, {"error": f"ichki xato: {e}"})


def main(port=8765, open_browser=True):
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{port}"
    print(f"EGM Studio ishga tushdi: {url}  (to'xtatish uchun Ctrl+C)")
    if open_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nEGM Studio to'xtatildi.")
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
