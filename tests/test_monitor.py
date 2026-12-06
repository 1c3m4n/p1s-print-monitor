import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import Mock
from urllib import request

import cv2
import numpy as np
from monitor import Confirmation, Monitor, PROBLEM
from panel import Panel


class TestConfirmation(unittest.TestCase):
    def test_requires_independent_evidence_for_same_object(self):
        c = Confirmation(2)
        self.assertFalse(c.update({"object_1"}, {"object_1"}))
        self.assertFalse(c.update({"object_2"}, {"object_2"}))
        c.uncertain()
        self.assertFalse(c.update({"object_2"}, {"object_2"}))
        self.assertEqual(c.update({"object_2"}, {"object_2"}), {"object_2"})
        self.assertFalse(c.update({"object_2"}, {"object_2"}))
        c.update(set(), set())
        c.update(set(), set())
        self.assertIn("object_2", c.active)
        c.update(set(), {"object_2"})
        c.update(set(), {"object_2"})
        self.assertFalse(c.active)


class TestMonitor(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.api = Mock()
        self.api.discover.return_value = ("camera.demo", "test", {"print_status": "sensor.demo"})
        self.t = {"print_status":"running", "current_stage":"printing", "current_layer":"9",
                  "start_time":"start", "task_name":"test plate", "gcode_filename":"parts.3mf"}
        self.api.telemetry.return_value = self.t
        self.detector = Mock()
        self.detector.predict.return_value = (.78, [(.78, (2, 4, 6, 8))])
        self.panel = Panel(root / "incidents", self.api, root / "media")
        self.monitor = Monitor({"spaghetti_threshold":.45, "confirmation_frames":2,
                                "camera_entity":"auto"}, self.api, self.detector, self.panel)
        self.addCleanup(self.monitor.pool.shutdown)
        self.rng = np.random.default_rng(42)

    def fresh(self):
        frame = self.rng.integers(30, 200, (80, 120, 3), dtype=np.uint8)
        self.api.frame.return_value = cv2.imencode(".jpg", frame)[1].tobytes()

    def test_confirm_then_alert_once_with_archived_evidence_and_feedback(self):
        self.fresh()
        self.assertEqual(self.monitor.sample(), "suspected")
        self.assertEqual(self.monitor.sample(), "stale_frame")
        self.api.event.assert_not_called()
        self.fresh()
        self.assertEqual(self.monitor.sample(), "suspected")
        self.fresh()
        self.assertEqual(self.monitor.sample(), "problem")
        _, data = self.api.event.call_args.args
        self.assertEqual(data["issues"], ["spaghetti"])
        self.assertEqual(data["reason"], "spaghetti")
        self.assertEqual(data["layer"], 9)
        self.assertTrue((self.panel.media / Path(data["image"]).name).is_file())
        self.fresh()
        self.monitor.sample()
        self.api.event.assert_called_once()
        server = self.panel.serve("127.0.0.1", 0)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        url = "http://127.0.0.1:" + str(server.server_port)
        with request.urlopen(url + "/status") as response:
            status = json.load(response)
        incident = status["incidents"][0]["incident_id"]
        with request.urlopen(request.Request(url + "/feedback/" + incident + "/real", data=b"",
                                             headers={"X-Panel-Token":status["csrf"]})):
            pass
        self.assertEqual(json.loads(self.panel.incidents()[0].read_text())["feedback"], "real")

    def test_pause_idle_dark_or_new_job_cannot_confirm_old_frame(self):
        self.fresh()
        self.monitor.sample()
        self.t["current_stage"] = "bed_leveling"
        self.assertEqual(self.monitor.sample(), "waiting_for_printing")
        self.t["current_stage"] = "printing"
        self.api.frame.return_value = cv2.imencode(".jpg", np.zeros((24,32,3), np.uint8))[1].tobytes()
        self.assertEqual(self.monitor.sample(), "poor_visibility")
        self.fresh()
        self.assertEqual(self.monitor.sample(), "suspected")
        self.t["start_time"] = "a new job"
        self.fresh()
        self.assertEqual(self.monitor.sample(), "suspected")
        self.t["print_status"] = "finish"
        self.assertEqual(self.monitor.sample(), "idle")
        self.api.event.assert_not_called()
        entity, state, _ = self.api.state.call_args.args
        self.assertEqual((entity, state), (PROBLEM, "off"))
