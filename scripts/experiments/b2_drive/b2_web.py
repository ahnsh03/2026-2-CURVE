"""Local B2 monitor HTTP endpoints. No scoring, frame selection or recording."""

from http.server import BaseHTTPRequestHandler
import json
from pathlib import Path

from quality_estimation import lane_hud
from streams import HUD_HZ

# Chrome presents the previous part when the next headers arrive.
PART = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"


def monitor_page():
    page = Path(lane_hud.__file__).with_name("lane_monitor.html").read_bytes()
    watcher = Path(__file__).with_name("session.js").read_bytes()
    if page.count(b"<main>") != 1 or page.count(b"</script>") != 1:
        raise ValueError("unexpected lane monitor template")
    return page.replace(b"<main>", b"<main data-buffer-view>").replace(
        b"</script>", b"\n" + watcher + b"\n</script>"
    )


def handler(observer):
    page = monitor_page()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def headers_for(self, content_type, length=None):
            self.send_response(200)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Type", content_type)
            if length is not None:
                self.send_header("Content-Length", str(length))
            self.end_headers()

        def updates(self, interval):
            serial = -1
            while not observer.stop.is_set():
                with observer.display:
                    observer.display.wait_for(
                        lambda: observer.core.scored != serial
                        or observer.stop.is_set(),
                        timeout=interval,
                    )
                    serial = observer.core.scored
                if observer.stop.is_set():
                    break
                yield serial

        def events(self):
            self.headers_for("text/event-stream")
            self.wfile.write(b"retry: 1000\n\n")
            for _ in self.updates(1 / HUD_HZ):
                state = json.dumps(observer.health(), allow_nan=False)
                self.wfile.write(b"data: " + state.encode() + b"\n\n")

        def images(self, debug):
            self.headers_for("multipart/x-mixed-replace; boundary=frame")
            self.wfile.write(PART)
            for _ in self.updates(2 / HUD_HZ):
                self.wfile.write(observer.render(debug) + b"\r\n" + PART)

        def do_GET(self):
            self.connection.settimeout(3)
            try:
                if self.path in ("/", "/debug"):
                    self.headers_for("text/html; charset=utf-8", len(page))
                    self.wfile.write(page)
                elif self.path == "/state":
                    data = json.dumps(observer.snapshot()[2], allow_nan=False).encode()
                    self.headers_for("application/json", len(data))
                    self.wfile.write(data)
                elif self.path == "/session":
                    self.events()
                elif self.path in ("/debug.mjpg", "/stream.mjpg"):
                    self.images(self.path == "/debug.mjpg")
                else:
                    self.send_error(404)
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                pass

    return Handler
