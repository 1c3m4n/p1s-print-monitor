"""Supervisor ingress view and a bounded archive of confirmed incidents."""
import json
import re
import secrets
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import cv2


class Panel:
    def __init__(self, path, api, media=Path("/media/p1s_print_monitor")):
        self.path, self.api, self.media = path, api, media
        for directory in (path, media):
            directory.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.status = {"status": "starting"}
        self.image = b""
        self.camera = None
        self.nonce = secrets.token_urlsafe(24)

    def set_camera(self, entity):
        self.camera = entity

    def clear_frame(self):
        with self.lock:
            self.image = b""

    def set_status(self, data):
        with self.lock:
            self.status = data

    def set_frame(self, frame):
        with self.lock:
            self.image = jpeg(frame)

    def incidents(self):
        with self.lock:
            return sorted(self.path.glob("*.json"), key=lambda f: f.stat().st_mtime, reverse=True)

    def save_incident(self, frame, event):
        incident = uuid.uuid4().hex
        with self.lock:
            record = dict(event, incident_id=incident, feedback=None)
            (self.media / (incident + ".jpg")).write_bytes(jpeg(frame))
            self.write_record(incident, record)
            for file in self.incidents()[20:]:
                (self.media / (file.stem + ".jpg")).unlink(missing_ok=True)
                file.unlink()
        return incident

    def write_record(self, incident, record):
        path = self.path / (incident + ".json")
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record))
        tmp.replace(path)

    def serve(self, host="0.0.0.0", port=8099):
        panel = self
        html = Path(__file__).with_name("panel.html").read_bytes()
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def reply(self, body, mime, status=200):
                self.send_response(status)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                self.wfile.write(body)

            def authorized(self):
                if self.client_address[0] in {"172.30.32.2", "127.0.0.1", "::1"}:
                    return True
                self.send_error(403)
                return False

            def do_GET(self):
                if not self.authorized():
                    return
                route = urlsplit(self.path).path
                if route in ("", "/"):
                    self.reply(html, "text/html; charset=utf-8")
                elif route == "/status":
                    with panel.lock:
                        payload = dict(panel.status, incidents=[json.loads(p.read_text()) for p in panel.incidents()],
                                       csrf=panel.nonce, has_frame=bool(panel.image))
                    self.reply(json.dumps(payload).encode(), "application/json")
                elif route == "/frame.jpg" and panel.image:
                    self.reply(panel.image, "image/jpeg")
                elif route == "/calibration.jpg" and panel.camera:
                    try:
                        self.reply(panel.api.frame(panel.camera), "image/jpeg")
                    except OSError:
                        self.send_error(503)
                elif m := re.fullmatch(r"/incident/([a-f0-9]{32})\.jpg", route):
                    path = panel.media / (m[1] + ".jpg")
                    try:
                        self.reply(path.read_bytes(), "image/jpeg")
                    except FileNotFoundError:
                        self.send_error(404)
                else:
                    self.send_error(404)

            def do_POST(self):
                if not self.authorized():
                    return
                if self.headers.get("X-Panel-Token") != panel.nonce:
                    self.send_error(403)
                    return
                route = re.fullmatch(r"/feedback/([a-f0-9]{32})/(real|false_alarm)", urlsplit(self.path).path)
                if route is None:
                    self.send_error(404)
                    return
                with panel.lock:
                    path = panel.path / (route[1] + ".json")
                    if not path.is_file():
                        self.send_error(404)
                        return
                    record = json.loads(path.read_text())
                    record["feedback"] = route[2]
                    panel.write_record(route[1], record)
                self.reply(b"{}", "application/json")

        server = ThreadingHTTPServer((host, port), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server


def jpeg(frame):
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError("Could not encode the annotated camera image")
    return encoded.tobytes()
