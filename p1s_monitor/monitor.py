"""One local worker per printer. Home Assistant receives observations and alerts."""
import hashlib
import json
import logging
import os
import signal
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from detector import SpaghettiDetector
from geometry import CameraCalibration, GeometryError, GeometryMonitor, parse_gcode
from homeassistant import HomeAssistant, MISSING
from panel import Panel

LOG = logging.getLogger("monitor")
STOP = threading.Event()
STATUS = "sensor.p1s_print_monitor_status"
PROBLEM = "binary_sensor.p1s_print_monitor_problem"
EVENT = "p1s_print_monitor_alert"


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def calibration(options):
    raw = options.get("bed_corners", "").strip()
    if not raw:
        return None
    def pair(text):
        x, y = text.split(",")
        return float(x), float(y)
    return CameraCalibration(corners=tuple(pair(point) for point in raw.split(";")),
                             z_shift_per_mm=pair(options["bed_shift_per_mm"]),
                             reference_xy_mm=tuple(pair(point) for point in options["reference_xy_mm"].split(";")))


class Confirmation:
    def __init__(self, count):
        self.count = count
        self.streaks = {}
        self.active = set()
        self.absences = {}

    def reset(self):
        self.streaks.clear()
        self.active.clear()
        self.absences.clear()

    def uncertain(self):
        self.streaks.clear()
        self.absences.clear()

    def update(self, candidates, assessable):
        for key in set(self.streaks) - candidates:
            self.streaks.pop(key)
        for key in candidates:
            self.streaks[key] = min(self.streaks.get(key, 0) + 1, self.count)
        confirmed = {key for key, n in self.streaks.items() if n >= self.count}
        new = confirmed - self.active
        for key in self.active.copy():
            if key in candidates or key not in assessable:
                self.absences.pop(key, None)
            else:
                self.absences[key] = self.absences.get(key, 0) + 1
                if self.absences[key] >= self.count:
                    self.active.remove(key)
                    self.absences.pop(key)
        self.active.update(confirmed)
        return new


class Monitor:
    def __init__(self, options, api, detector, panel):
        self.options, self.api, self.detector, self.panel = options, api, detector, panel
        self.camera = None
        self.fields = None
        self.job = None
        self.last_digest = None
        self.geometry = None
        self.geometry_error = None
        self.geometry_key = None
        self.future = None
        self.retry_after = 0
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.confirm = Confirmation(options["confirmation_frames"])
        self.pending = {}
        self.cal_error = None
        try:
            self.cal = calibration(options)
        except ValueError as exc:
            self.cal = None
            self.cal_error = "Invalid calibration: " + str(exc)
            LOG.warning(self.cal_error)

    def reset(self, job):
        self.job = job
        self.confirm.reset()
        self.pending.clear()
        self.last_digest = None
        self.geometry = self.geometry_key = self.geometry_error = None
        self.retry_after = 0
        self.panel.clear_frame()

    def invalidate(self):
        self.confirm.uncertain()

    def load_geometry(self, serial, name, job_file):
        with self.api.gcode(serial, name, job_file) as lines:
            return GeometryMonitor(parse_gcode(lines), self.cal)

    def geometry_state(self, t):
        if self.cal is None:
            return self.cal_error or "needs_calibration"
        key = (self.job, t.get("gcode_file_downloaded", ""), t.get("gcode_filename", ""))
        if self.geometry_key != key:
            self.geometry_key, self.geometry, self.geometry_error = key, None, None
            self.retry_after = 0
            self.confirm.uncertain()
        if self.future and self.future.done():
            try:
                monitor = self.future.result()
                if self.future_key == key:
                    self.geometry = monitor
            except Exception as exc:
                if self.future_key == key:
                    self.geometry_error = str(exc)[:180]
                    self.retry_after = time.monotonic() + 180
            self.future = None
        if not self.geometry and self.future is None and time.monotonic() >= self.retry_after:
            self.future_key = key
            self.future = self.pool.submit(self.load_geometry, self.serial, key[1], key[2])
            self.geometry_error = None
        return "ready" if self.geometry else (self.geometry_error or "loading")

    def publish(self, status, attrs, problem):
        data = {"status": status, "observed_at": timestamp(), **attrs}
        self.panel.set_status(data)
        self.api.state(STATUS, status, {"friendly_name": "P1S Print Monitor status", **data})
        self.api.state(PROBLEM, problem, {"friendly_name": "P1S Print Monitor problem",
                                         "device_class": "problem", **data})
        for key, event in list(self.pending.items()):
            self.api.event(EVENT, event)
            del self.pending[key]
        return status

    def sample(self):
        if self.fields is None:
            self.camera, self.serial, self.fields = self.api.discover(self.options["camera_entity"])
            self.panel.set_camera(self.camera)
        t = self.api.telemetry(self.fields)
        status = t.get("print_status", "unknown").lower()
        stage = t.get("current_stage", "unknown").lower()
        job = (t.get("start_time"), t.get("task_name"), t.get("gcode_filename"))
        layer = int(t["current_layer"]) if str(t.get("current_layer", "")).isdigit() else 0
        attrs = {"camera_entity": self.camera, "task": t.get("task_name"), "layer": layer,
                 "print_status": status, "print_stage": stage}
        if status in MISSING or status == "offline":
            self.invalidate()
            return self.publish("unavailable", attrs, "unavailable")
        if job != self.job:
            self.reset(job)
        if status != "running" or stage != "printing":
            self.invalidate()
            idle = status in {"idle", "finish", "finished", "failed"}
            if idle:
                self.reset(None)
            return self.publish("idle" if idle else "waiting_for_printing", attrs, "off" if idle else "unavailable")

        raw = self.api.frame(self.camera)
        digest = hashlib.sha256(raw).digest()
        frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Camera returned an unreadable image")
        # A cached JPEG cannot independently confirm a failure.
        if self.last_digest == digest:
            self.invalidate()
            return self.publish("stale_frame", attrs, "unavailable")
        self.last_digest = digest
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if float(gray.mean()) < 12 or float(gray.std()) < 5:
            self.invalidate()
            return self.publish("poor_visibility", attrs, "unavailable")
        geometry_status = self.geometry_state(t)
        score, boxes = self.detector.predict(frame, self.options["spaghetti_threshold"])
        keys, assessable, observations = set(), {"spaghetti"}, []
        if boxes:
            keys.add("spaghetti")
        names = t.get("printable_objects_ids") or {}
        skipped = t.get("skipped_objects_ids")
        result = None
        if self.geometry and layer > 0 and isinstance(skipped, (list, dict)):
            try:
                result = self.geometry.observe(frame, layer, excluded_object_ids=tuple(map(str, skipped)))
            except (GeometryError, cv2.error) as exc:
                geometry_status = "Comparison unavailable: " + str(exc)[:140]
        elif self.geometry:
            geometry_status = "waiting_for_layer_or_skipped_objects"
        if result is not None:
            frame = result.annotated_frame
            for obj in result.objects:
                object_id = str(obj.object_id)
                item = {"id": object_id, "name": names.get(object_id, obj.label) if isinstance(names, dict) else obj.label,
                        "status": obj.status, "score": round(float(obj.score), 3) if obj.score is not None else None}
                observations.append(item)
                if obj in result.issues:
                    keys.add("object_" + object_id)
                if obj.status in ("stable", "missing", "shifted", "excluded"):
                    assessable.add("object_" + object_id)
        for confidence, (x, y, w, h) in boxes:
            cv2.rectangle(frame, (x,y), (x+w,y+h), (30,60,255), 3)
            cv2.putText(frame, f"spaghetti {confidence:.0%}", (x,max(18,y-5)), cv2.FONT_HERSHEY_SIMPLEX, .6, (30,60,255), 2)
        new = self.confirm.update(keys, assessable)
        attrs.update(geometry=geometry_status, spaghetti_score=round(score, 4), objects=observations,
                     candidates=sorted(keys), confirmed=sorted(self.confirm.active))
        self.panel.set_frame(frame)
        if new:
            event = {"observed_at": timestamp(), "camera_entity": self.camera, "task": attrs["task"],
                     "layer": layer, "spaghetti_score": attrs["spaghetti_score"], "issues": sorted(new),
                     "objects": [o for o in observations if "object_" + o["id"] in new]}
            event["reason"] = ", ".join((["spaghetti"] if "spaghetti" in new else []) + [
                f"{o['status']} {o['name']} (#{o['id']})" for o in event["objects"]
            ])
            event["incident_id"] = self.panel.save_incident(frame, event)
            event["image"] = "/media/local/p1s_print_monitor/" + event["incident_id"] + ".jpg"
            self.pending[event["incident_id"]] = event
        state = "problem" if self.confirm.active else ("suspected" if keys else "monitoring")
        return self.publish(state, attrs, "on" if self.confirm.active else "off")

    def run(self):
        while not STOP.is_set():
            started = time.monotonic()
            try:
                status = self.sample()
            except Exception as exc:
                self.invalidate()
                LOG.warning("Assessment unavailable: %s", exc)
                try:
                    self.publish("unavailable", {"detail": str(exc)[:180]}, "unavailable")
                except Exception as output_error:
                    LOG.warning("Home Assistant publication unavailable: %s", output_error)
                status = "unavailable"
            interval = self.options["interval_seconds"]
            if status == "suspected":
                interval = min(5, interval)
            STOP.wait(max(1, interval - (time.monotonic() - started)))
        try:
            self.publish("offline", {}, "unavailable")
        finally:
            self.pool.shutdown(wait=False, cancel_futures=True)


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: STOP.set())
    options = json.loads(Path("/data/options.json").read_text())
    api = HomeAssistant("http://supervisor/core/api", os.environ["SUPERVISOR_TOKEN"])
    detector = SpaghettiDetector(Path(__file__).with_name("model.onnx"))
    panel = Panel(Path("/data/incidents"), api)
    monitor = Monitor(options, api, detector, panel)
    panel.serve()
    monitor.run()


if __name__ == "__main__":
    main()
