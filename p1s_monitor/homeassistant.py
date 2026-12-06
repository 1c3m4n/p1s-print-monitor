"""Use only the Supervisor's authenticated Home Assistant Core proxy."""
import json
import re
from contextlib import contextmanager
from pathlib import PurePosixPath
from urllib import parse, request
from urllib.error import HTTPError

MISSING = {"", "unknown", "unavailable", "none"}
FIELDS = ("print_status", "current_stage", "current_layer", "start_time", "task_name",
          "gcode_filename", "gcode_file_downloaded", "skipped_objects", "printable_objects")


class NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise ValueError("Unexpected Home Assistant redirect")


class HomeAssistant:
    def __init__(self, url, token):
        self.url = url.rstrip("/")
        self.token = token
        self.opener = request.build_opener(NoRedirect)

    def open(self, path, data=None, timeout=15):
        body = json.dumps(data).encode() if data is not None else None
        headers = {"Authorization": "Bearer " + self.token, "Content-Type": "application/json"}
        return self.opener.open(request.Request(self.url + path, body, headers), timeout=timeout)

    def json(self, path, data=None):
        with self.open(path, data) as response:
            return json.load(response)

    def discover(self, configured):
        # Query only Bambu entities. This also handles camera and sensor ID renames
        # when the suffix is still recognizable. Labels and serials stay local.
        expr = """{% set ns = namespace(rows=[]) %}
{% for e in integration_entities('bambu_lab') %}
{% set d = device_id(e) %}
{% if d %}{% set ns.rows = ns.rows + [[e,d,device_attr(d,'identifiers')|list]] %}{% endif %}
{% endfor %}{{ ns.rows | to_json }}"""
        rows = self.json("/template", {"template": expr})
        cameras = [(e, d, ids) for e, d, ids in rows if e.startswith("camera.") and configured in ("auto", e)]
        if len(cameras) != 1:
            raise ValueError("Select exactly one Bambu camera in the app configuration")
        camera, device, identifiers = cameras[0]
        serial = next((v for k, v in identifiers if k == "bambu_lab"), "")
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", serial):
            raise ValueError("Bambu printer identifier unavailable")
        sensors = [e for e, d, _ in rows if d == device and e.startswith("sensor.")]
        fields = {k: next((e for e in sensors if e.endswith("_" + k)), "") for k in FIELDS}
        if not fields["print_status"]:
            raise ValueError("Bambu print status sensor missing")
        return camera, serial, fields

    def telemetry(self, fields):
        pairs = [repr(k) + ":states(" + repr(e) + ")" for k, e in fields.items() if e]
        for field in ("skipped_objects", "printable_objects"):
            pairs.append(repr(field + "_ids") + ":state_attr(" + repr(fields[field]) + ",'objects')" if fields[field] else repr(field + "_ids") + ":none")
        return self.json("/template", {"template": "{{ {" + ",".join(pairs) + "} | to_json }}"})

    def frame(self, camera):
        with self.open("/camera_proxy/" + parse.quote(camera, safe=".")) as res:
            data = res.read(8_000_001)
        if not 0 < len(data) <= 8_000_000:
            raise ValueError("Camera image exceeds size limit or is empty")
        return data

    @contextmanager
    def gcode(self, serial, downloaded, job_file):
        # Use the exact active download and its directory from print history.
        # The integration may store two jobs with the same filename in different folders.
        name = PurePosixPath(downloaded)
        active = PurePosixPath(job_file).name
        if name.name != downloaded or name.suffix.lower() != ".gcode" or not active:
            raise ValueError("Waiting for the active sliced file")
        if re.sub(r"^\d+-", "", name.stem) != PurePosixPath(active).stem:
            raise ValueError("Waiting for a G-code file matching this job")
        history = self.json("/bambu_lab/print_history?serial=" + parse.quote(serial))
        paths = {PurePosixPath(item["path"]).with_suffix(".gcode") for item in history["files"]
                 if item.get("printer_serial") == serial and PurePosixPath(item["filename"]).stem == name.stem}
        if len(paths) != 1:
            raise ValueError("No unique matching file in Bambu print history")
        path = paths.pop()
        if path.parts[:2] != (serial, "prints") or ".." in path.parts or path.name != name.name:
            raise ValueError("Unexpected print cache path")
        with self.open("/bambu_lab/file_cache/" + parse.quote(str(path)), timeout=30) as res:
            if int(res.headers.get("Content-Length", 0)) > 256_000_000:
                raise ValueError("G-code exceeds 256 MB")
            def lines():
                size = 0
                while line := res.readline(262145):
                    size += len(line)
                    if len(line) > 262144 or size > 256_000_000:
                        raise ValueError("G-code exceeds parser limits")
                    yield line.decode("utf-8", errors="replace")
            yield lines()

    def state(self, entity, state, attrs):
        self.json("/states/" + entity, {"state": state, "attributes": attrs})

    def event(self, event_type, payload):
        self.json("/events/" + event_type, payload)
