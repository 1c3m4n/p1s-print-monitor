"""Conservative, camera-calibrated comparison to a Bambu sliced toolpath."""

from dataclasses import dataclass, replace
from io import StringIO
import math
import re
from typing import Iterable

import cv2
import numpy as np


class GeometryError(ValueError):
    """The toolpath or camera calibration cannot be compared safely."""


@dataclass(frozen=True)
class LayerFootprint:
    object_id: str
    x: int
    y: int
    width: int
    height: int
    bits: bytes

    def unpack(self) -> np.ndarray:
        data = np.frombuffer(self.bits, dtype=np.uint8)
        return np.unpackbits(data, count=self.width * self.height).reshape(
            self.height, self.width
        )


@dataclass(frozen=True)
class PrintLayer:
    z_mm: float
    footprints: tuple[LayerFootprint, ...]


@dataclass(frozen=True)
class PrintObject:
    object_id: str
    label: str


@dataclass(frozen=True)
class PrintPlan:
    layers: tuple[PrintLayer, ...]
    objects: tuple[PrintObject, ...]
    bed_size_mm: tuple[float, float]
    resolution_mm: float

    @property
    def total_layers(self) -> int:
        return len(self.layers)


_MAX_LAYERS = 4096
_MAX_OBJECTS = 64
_MAX_MASKS = 20_000
_MAX_MASK_BYTES = 48 * 1024 * 1024
_MAX_GCODE_CHARS = 256 * 1024 * 1024
_MAX_ANALYSIS_SIDE = 512
_MIN_OBJECT_PIXELS = 32
_LAYER_PROGRESS = re.compile(r"layer\s+num\s*/\s*total_layer_count\s*:\s*(\d+)\s*/\s*(\d+)", re.I)
_LAYER_Z = re.compile(r"(?:Z_HEIGHT|Z)\s*:\s*([0-9.]+)\s*$", re.I)
_LAYER_NUMBER = re.compile(r"LAYER\s*:\s*(\d+)\s*$", re.I)
_OBJECT_ID = re.compile(r"(start|stop) printing object,\s*unique label id\s*:\s*(\d+)", re.I)
_OBJECT_NAME = re.compile(r"(?:start )?printing object\s+(.+?)\s+id\s*:\s*(\d+)(?:\s+copy\s+(\d+))?\s*$", re.I)
_FEATURE = re.compile(r"(?:FEATURE|TYPE)\s*:\s*(.*)", re.I)
_WORD = re.compile(r"([A-Z])([+\-]?(?:\d+(?:\.\d*)?|\.\d+))", re.I)
_CHECKSUM = re.compile(r"\*\d+$")
_EXCLUDED_FEATURES = (
    "support", "brim", "skirt", "raft", "prime tower", "wipe tower",
    "purge", "custom", "ooze shield",
)


def _line_words(line: str) -> list[tuple[str, float]]:
    words = _WORD.findall(line)
    return [(letter.upper(), float(number)) for letter, number in words]


def _arc_points(
    start: tuple[float, float], end: tuple[float, float],
    words: dict[str, float], clockwise: bool, relative_center: bool,
    resolution: float,
) -> list[tuple[float, float]]:
    x0, y0 = start
    x1, y1 = end
    direction = -1 if clockwise else 1
    if "R" in words and ("I" in words or "J" in words):
        raise GeometryError("Arc combines radius and center offsets")
    if "R" in words:
        radius = abs(words["R"])
        dx, dy = x1 - x0, y1 - y0
        chord = math.hypot(dx, dy)
        if chord < 1e-8 or chord > 2 * radius + 1e-4:
            raise GeometryError("Invalid radius-format toolpath arc")
        offset = math.sqrt(max(radius * radius - chord * chord / 4, 0))
        side = direction if words["R"] >= 0 else -direction
        center_x = (x0 + x1) / 2 - side * dy * offset / chord
        center_y = (y0 + y1) / 2 + side * dx * offset / chord
    elif "I" in words or "J" in words:
        center_x = x0 + words.get("I", 0) if relative_center else words.get("I", x0)
        center_y = y0 + words.get("J", 0) if relative_center else words.get("J", y0)
        radius = math.hypot(x0 - center_x, y0 - center_y)
        end_radius = math.hypot(x1 - center_x, y1 - center_y)
        if abs(end_radius - radius) > max(0.06, radius * 0.002):
            raise GeometryError("Toolpath arc endpoints have different radii")
    else:
        raise GeometryError("Toolpath arc has no center or radius")
    if not 0 < radius < 4096:
        raise GeometryError("Toolpath arc radius is outside the supported range")

    start_angle = math.atan2(y0 - center_y, x0 - center_x)
    end_angle = math.atan2(y1 - center_y, x1 - center_x)
    sweep = (direction * (end_angle - start_angle)) % math.tau
    if math.hypot(x1 - x0, y1 - y0) < 1e-8:
        sweep = math.tau
    count = max(1, math.ceil(sweep * max(radius / (4 * resolution), 8)))
    if count > 16_384:
        raise GeometryError("Toolpath arc exceeds the supported complexity")
    points = []
    for index in range(count):
        angle = start_angle + direction * sweep * index / count
        points.append((center_x + radius * math.cos(angle), center_y + radius * math.sin(angle)))
    points.append(end)
    return points


class _GcodeParser:
    def __init__(self, bed_size_mm: tuple[float, float], resolution_mm: float):
        self.bed_size = bed_size_mm
        self.resolution = resolution_mm
        self.width = math.ceil(bed_size_mm[0] / resolution_mm) + 1
        self.height = math.ceil(bed_size_mm[1] / resolution_mm) + 1
        self.layers: list[PrintLayer] = []
        self.labels: dict[str, str] = {}
        self.masks: dict[str, np.ndarray] = {}
        self.used_objects: set[str] = set()
        self.layer_z: float | None = None
        self.expected_layers: int | None = None
        self.in_layer = False
        self.explicit_layer_number: int | None = None
        self.marker_kind: str | None = None
        self.mask_count = 0
        self.mask_bytes = 0
        self.named_object: tuple[str, str] | None = None
        self.active_id: str | None = None
        self.feature = ""
        self.position: list[float | None] = [None, None, None]
        self.e = 0.0
        self.retracted = 0.0
        self.relative_position = False
        self.relative_extrusion = False
        self.relative_arc_center = True
        self.arc_plane = 17
        self.tool: float | None = None

    def _finish_layer(self) -> None:
        if not self.in_layer:
            return
        if self.layer_z is None:
            raise GeometryError("Layer is missing its sliced Z height")
        if not 0 < self.layer_z <= 256:
            raise GeometryError("Layer is outside the P1S build volume")
        if self.layers and self.layer_z <= self.layers[-1].z_mm:
            raise GeometryError("Only toolpaths printed in increasing layer order are supported")
        if len(self.layers) >= _MAX_LAYERS:
            raise GeometryError("Toolpath has too many layers to compare")
        footprints = []
        for object_id, mask in self.masks.items():
            x, y, width, height = cv2.boundingRect(mask)
            bits = np.packbits(mask[y:y + height, x:x + width]).tobytes()
            self.mask_count += 1
            self.mask_bytes += len(bits)
            if self.mask_count > _MAX_MASKS or self.mask_bytes > _MAX_MASK_BYTES:
                raise GeometryError("Toolpath exceeds the bounded footprint storage")
            footprints.append(LayerFootprint(object_id, x, y, width, height, bits))
            self.used_objects.add(object_id)
        self.layers.append(PrintLayer(self.layer_z, tuple(footprints)))
        self.masks.clear()

    def _new_layer(self, kind: str) -> None:
        if self.marker_kind is not None and kind != self.marker_kind:
            # Slicers can emit numbered metadata alongside their change markers.
            if kind == "numbered":
                return
            if self.marker_kind == "numbered" and not self.masks and self.layer_z is None:
                self.marker_kind = kind
                return
            raise GeometryError("Mixed layer delimiter formats are unsupported")
        self._finish_layer()
        self.marker_kind = kind
        self.in_layer = True
        self.layer_z = None
        self.feature = ""

    def _progress(self, number: int, total: int) -> None:
        if not 1 <= number <= total <= _MAX_LAYERS:
            raise GeometryError("Invalid sliced layer numbers")
        if self.expected_layers is not None and total != self.expected_layers:
            raise GeometryError("Inconsistent sliced layer count")
        self.expected_layers = total
        if not self.in_layer or number != len(self.layers) + 1:
            raise GeometryError("Sliced progress disagrees with layer delimiters")

    def _comment(self, comment: str) -> None:
        if comment.upper() in {"CHANGE_LAYER", "LAYER_CHANGE"}:
            self._new_layer("change")
            return
        if match := _LAYER_NUMBER.fullmatch(comment):
            number = int(match[1])
            if self.explicit_layer_number is not None and number != self.explicit_layer_number + 1:
                raise GeometryError("Sliced layer numbers are out of sequence")
            self.explicit_layer_number = number
            self._new_layer("numbered")
            return
        if match := _LAYER_PROGRESS.fullmatch(comment):
            self._progress(int(match[1]), int(match[2]))
            return
        if match := _LAYER_Z.fullmatch(comment):
            if self.in_layer:
                self.layer_z = float(match[1])
            return
        if match := _OBJECT_ID.fullmatch(comment):
            object_id = str(int(match[2]))
            if match[1].lower() == "start":
                if self.active_id is not None and self.active_id != object_id:
                    raise GeometryError("Nested object IDs in the toolpath")
                self.active_id = object_id
            elif self.active_id == object_id:
                self.active_id = None
            else:
                raise GeometryError("Toolpath stops a different object than it started")
            return
        if match := _OBJECT_NAME.fullmatch(comment):
            name = match[1]
            copy = int(match[3] or 0)
            if copy:
                name = f"{name} (copy {copy + 1})"
            self.named_object = (f"model:{match[2]}:{copy}", name)
            return
        if comment.lower().startswith("stop printing object"):
            self.named_object = None
            return
        if match := _FEATURE.fullmatch(comment):
            self.feature = match[1].lower()

    def _object(self) -> tuple[str, str] | None:
        if self.active_id is not None:
            name = self.named_object[1] if self.named_object else f"Object {self.active_id}"
            return self.active_id, name
        return self.named_object

    def _deposit(self, points: list[tuple[float, float]], unretract_fraction: float) -> None:
        obj = self._object()
        if obj is None or self.feature.startswith(_EXCLUDED_FEATURES):
            return
        if not self.in_layer or self.layer_z is None:
            raise GeometryError("Object extrusion has no sliced layer metadata")
        if self.position[2] is not None and abs(self.position[2] - self.layer_z) > 0.12:
            raise GeometryError("Nonplanar or offset-Z object extrusion is unsupported")
        object_id, name = obj
        if object_id not in self.labels:
            if len(self.labels) >= _MAX_OBJECTS:
                raise GeometryError("Toolpath has too many objects to compare")
            self.labels[object_id] = name
        elif self.labels[object_id] == f"Object {object_id}":
            self.labels[object_id] = name

        mask = self.masks.get(object_id)
        if mask is None:
            mask = np.zeros((self.height, self.width), dtype=np.uint8)
            self.masks[object_id] = mask
        trim = unretract_fraction * (len(points) - 1)
        if trim:
            index = min(int(trim), len(points) - 2)
            fraction = trim - index
            x0, y0 = points[index]
            x1, y1 = points[index + 1]
            points = [(x0 + fraction * (x1 - x0), y0 + fraction * (y1 - y0))] + points[index + 1:]
        vertices = []
        for x, y in points:
            if not (-1 <= x <= self.bed_size[0] + 1 and -1 <= y <= self.bed_size[1] + 1):
                raise GeometryError("Object toolpath leaves the calibrated bed bounds")
            vertices.append((round(x / self.resolution), round(y / self.resolution)))
        polyline = np.asarray(vertices, dtype=np.int32)
        cv2.polylines(mask, [polyline], False, 1, 1, lineType=cv2.LINE_8)

    def _move(self, code: float, words: dict[str, float]) -> None:
        before = self.position.copy()
        for index, axis in enumerate("XYZ"):
            if axis in words:
                if self.relative_position:
                    if before[index] is not None:
                        self.position[index] = before[index] + words[axis]
                else:
                    self.position[index] = words[axis]

        if "E" not in words:
            return
        new_e = self.e + words["E"] if self.relative_extrusion else words["E"]
        delta_e = new_e - self.e
        self.e = new_e
        if delta_e < 0:
            self.retracted -= delta_e
            return
        if delta_e <= 1e-8:
            return
        repaid = min(self.retracted, delta_e)
        self.retracted -= repaid
        if delta_e - repaid <= 1e-8:
            return
        planar_motion = "X" in words or "Y" in words or code in (2, 3)
        if not planar_motion or self.feature.startswith(_EXCLUDED_FEATURES):
            return
        if self._object() is None:
            if self.in_layer:
                raise GeometryError("Sliced layer contains extrusion outside a tagged object or auxiliary feature")
            return
        x0, y0 = before[:2]
        x1, y1 = self.position[:2]
        if x0 is None or y0 is None or x1 is None or y1 is None:
            raise GeometryError("Object extrusion begins from unknown XY coordinates")
        if code in (2, 3):
            if self.arc_plane != 17:
                raise GeometryError("Only XY-plane object arcs are supported")
            points = _arc_points(
                (x0, y0), (x1, y1), words, code == 2, self.relative_arc_center,
                self.resolution,
            )
        elif (x0, y0) != (x1, y1):
            points = [(x0, y0), (x1, y1)]
        else:
            return
        self._deposit(points, repaid / delta_e)

    def _command(self, command: str) -> None:
        if not command:
            return
        tokens = _line_words(command)
        if not tokens:
            return
        if tokens[0][0] == "N":
            tokens = tokens[1:]
        if not tokens:
            return
        family, code = tokens[0]
        words = dict(tokens[1:])
        if not all(math.isfinite(value) for _, value in tokens):
            raise GeometryError("Toolpath contains non-finite motion values")
        if family == "T":
            if self.tool != code:
                self.retracted = 0
                self.tool = code
            return
        if family == "M":
            if code in (82, 83):
                self.relative_extrusion = code == 83
            return
        if family != "G":
            return
        if code in (0, 1, 2, 3):
            remainder = _WORD.sub("", _CHECKSUM.sub("", command)).strip()
            if remainder or len(words) != len(tokens) - 1 or "G" in words or "M" in words:
                raise GeometryError("Malformed or unsupported movement arguments")
            self._move(code, words)
        elif code in (90, 91):
            self.relative_position = code == 91
        elif code in (90.1, 91.1):
            self.relative_arc_center = code == 91.1
        elif code in (17, 18, 19):
            self.arc_plane = int(code)
        elif code == 92:
            if "E" in words:
                self.e = words["E"]
            if any(axis in words for axis in "XYZ"):
                raise GeometryError("Toolpath uses unsupported coordinate offsets")
        elif code == 28:
            for index, axis in enumerate("XYZ"):
                if not words or axis in command.upper():
                    self.position[index] = None
        elif code in (20, 53, 54, 55, 56, 57, 58, 59, 68, 69, 92.1, 92.2, 92.3):
            raise GeometryError("Toolpath uses unsupported units or coordinate transforms")
        elif self.in_layer and (code in (5, 6, 10, 11) or "E" in words):
            raise GeometryError(f"Unsupported motion G{code:g} in sliced layers")

    def read(self, lines: Iterable[str]) -> PrintPlan:
        chars = 0
        try:
            for line in lines:
                if not isinstance(line, str) or "\x00" in line:
                    raise GeometryError("Expected decoded sliced G-code text")
                chars += len(line)
                if chars > _MAX_GCODE_CHARS or len(line) > 65_536:
                    raise GeometryError("Sliced G-code exceeds the parser limits")
                command, _, comment = line.partition(";")
                self._command(command.strip())
                if comment:
                    self._comment(comment.strip())
            self._finish_layer()
        except (OverflowError, cv2.error, ValueError) as error:
            if isinstance(error, GeometryError):
                raise
            raise GeometryError("Malformed numeric value or toolpath geometry") from error
        if self.expected_layers is not None and self.expected_layers != len(self.layers):
            raise GeometryError("Sliced G-code is truncated or has inconsistent layer counts")
        if self.active_id is not None:
            raise GeometryError("Sliced G-code ends inside a tagged object")
        if not self.layers or not self.used_objects:
            raise GeometryError("No comparable layer and object toolpaths found")
        objects = tuple(
            PrintObject(object_id, self.labels[object_id]) for object_id in self.labels
            if object_id in self.used_objects
        )
        return PrintPlan(tuple(self.layers), objects, self.bed_size, self.resolution)


def parse_gcode(
    lines: Iterable[str], *, bed_size_mm: tuple[float, float] = (256.0, 256.0),
    resolution_mm: float = 1.0,
) -> PrintPlan:
    """Parse decoded Bambu/Orca layer and object metadata into bounded toolpath masks.

    An iterable of text lines or a string containing the entire G-code is accepted.
    Object support, brim, purge and other auxiliary feature paths are omitted when
    the slicer marks their feature types.
    """
    if len(bed_size_mm) != 2 or not all(1 <= side <= 320 for side in bed_size_mm):
        raise GeometryError("Bed dimensions are outside the supported range")
    if not 0.5 <= resolution_mm <= 2:
        raise GeometryError("Footprint resolution must be between 0.5 and 2 mm")
    if isinstance(lines, str):
        lines = StringIO(lines)
    return _GcodeParser(tuple(bed_size_mm), resolution_mm).read(lines)


@dataclass(frozen=True)
class CameraCalibration:
    """Four reference points in image fractions.

    With no reference_xy_mm the points are bed corners in order 0/0, X/0,
    X/Y, 0/Y. Supply corresponding slicer XY landmarks if corners are clipped.

    The signed per-mm shift is given in image fractions with +x right and +y
    down. On the P1S, the bed lowers while the nozzle stays at a fixed height.
    The shift describes how a deposited layer moves per millimeter the bed
    lowers past that layer.
    """

    corners: tuple[tuple[float, float], ...]
    z_shift_per_mm: tuple[float, float]
    bed_size_mm: tuple[float, float] = (256.0, 256.0)
    reference_xy_mm: tuple[tuple[float, float], ...] | None = None

    def __post_init__(self) -> None:
        try:
            corners = np.asarray(self.corners, dtype=np.float32)
            shift = np.asarray(self.z_shift_per_mm, dtype=np.float64)
            bed_size = np.asarray(self.bed_size_mm, dtype=np.float32)
            source = (None if self.reference_xy_mm is None
                      else np.asarray(self.reference_xy_mm, dtype=np.float32))
        except (TypeError, ValueError, OverflowError) as error:
            raise GeometryError("Calibration coordinates must be numbers") from error
        if (
            corners.shape != (4, 2)
            or not np.isfinite(corners).all()
            or np.any((corners < 0) | (corners > 1))
            or not cv2.isContourConvex(corners)
            or cv2.contourArea(corners) < 0.015
        ):
            raise GeometryError("Four ordered, convex reference points in image fractions are required")
        if shift.shape != (2,) or not np.isfinite(shift).all() or np.any(np.abs(shift) > 0.05):
            raise GeometryError("Layer shift must be a finite pair of image fractions per millimeter")
        if bed_size.shape != (2,) or not np.isfinite(bed_size).all() or np.any((bed_size < 1) | (bed_size > 320)):
            raise GeometryError("Bed dimensions are outside the supported range")
        if source is not None and (
            source.shape != (4, 2)
            or not np.isfinite(source).all()
            or np.any((source < 0) | (source > bed_size))
            or not cv2.isContourConvex(source)
            or cv2.contourArea(source) < bed_size.prod() * 0.06
        ):
            raise GeometryError("Reference XY points must cover a convex area on the slicer bed")
        object.__setattr__(self, "corners", tuple(tuple(float(v) for v in point) for point in corners))
        object.__setattr__(self, "z_shift_per_mm", tuple(float(v) for v in shift))
        object.__setattr__(self, "bed_size_mm", tuple(float(v) for v in bed_size))
        if source is not None:
            object.__setattr__(self, "reference_xy_mm", tuple(tuple(float(v) for v in point) for point in source))
        transform = self._normalized_transform()
        bed_homogeneous = np.column_stack((self._bed_corners(), np.ones(4)))
        projected = bed_homogeneous @ transform.T
        divisors = projected[:, 2]
        if (
            not np.isfinite(projected).all()
            or not (np.all(divisors > 0) or np.all(divisors < 0))
            or np.min(np.abs(divisors)) < np.max(np.abs(divisors)) * 0.03
            or np.any(np.abs(projected[:, :2] / divisors[:, None]) > 16)
        ):
            raise GeometryError("Calibration produces an unstable projection across the slicer bed")

    def _bed_corners(self) -> np.ndarray:
        bed_x, bed_y = self.bed_size_mm
        return np.array(((0, 0), (bed_x, 0), (bed_x, bed_y), (0, bed_y)), dtype=np.float32)

    def _normalized_transform(self) -> np.ndarray:
        source = (self._bed_corners() if self.reference_xy_mm is None
                  else np.asarray(self.reference_xy_mm, dtype=np.float32))
        return cv2.getPerspectiveTransform(source, np.asarray(self.corners, dtype=np.float32))

    def project(
        self, xy_mm: Iterable[tuple[float, float]], z_mm: float = 0, *,
        active_z_mm: float = 0,
    ) -> np.ndarray:
        """Map a deposited layer to image fractions at the active layer's bed depth."""
        points = np.asarray(tuple(xy_mm), dtype=np.float64).reshape(-1, 1, 2)
        if not len(points):
            return np.empty((0, 2), dtype=np.float64)
        projected = cv2.perspectiveTransform(points, self._normalized_transform())[:, 0]
        return projected + (active_z_mm - z_mm) * np.asarray(self.z_shift_per_mm)


@dataclass(frozen=True)
class ObjectObservation:
    object_id: str
    label: str
    status: str
    score: float | None = None
    detail: str = ""


@dataclass(frozen=True)
class GeometryObservation:
    annotated_frame: np.ndarray
    objects: tuple[ObjectObservation, ...]

    @property
    def issues(self) -> tuple[ObjectObservation, ...]:
        """Single-frame candidates. A caller must confirm their persistence."""
        return tuple(obj for obj in self.objects if obj.status in {"missing", "shifted"})


@dataclass
class _Appearance:
    layer: int
    bed_shift: tuple[int, int]
    window: tuple[slice, slice]
    core: np.ndarray
    ring: np.ndarray
    ring_colors: np.ndarray
    foreground: np.ndarray
    background: np.ndarray
    foreground_tolerance: float
    background_tolerance: float


def _window(mask: np.ndarray, margin: int) -> tuple[slice, slice]:
    x, y, width, height = cv2.boundingRect(mask)
    return (
        slice(max(0, y - margin), min(mask.shape[0], y + height + margin)),
        slice(max(0, x - margin), min(mask.shape[1], x + width + margin)),
    )


def _lab_distance(pixels: np.ndarray, color: np.ndarray) -> np.ndarray:
    delta = pixels - color
    return np.sqrt(np.einsum("...i,...i->...", delta, delta))


def _core_and_ring(mask: np.ndarray, others: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    eroded = cv2.erode(mask, np.ones((3, 3), dtype=np.uint8))
    if np.count_nonzero(eroded) < max(_MIN_OBJECT_PIXELS, np.count_nonzero(mask) * 0.40):
        eroded = mask
    distance = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 3)
    return (eroded != 0) & (~others), (distance >= 4) & (distance <= 12) & (~others)


def _learn(
    lab: np.ndarray, mask: np.ndarray, others: np.ndarray, completed: int,
    bed_shift: tuple[int, int],
) -> _Appearance | None:
    window = _window(mask, 14)
    core, ring = _core_and_ring(mask[window], others[window])
    if core.sum() < _MIN_OBJECT_PIXELS or ring.sum() < _MIN_OBJECT_PIXELS * 2:
        return None
    patch = lab[window]
    ring_colors = patch[ring]
    background = np.median(ring_colors, axis=0)
    ring_noise = float(np.quantile(_lab_distance(ring_colors, background), 0.80))
    if ring_noise > 24:
        return None
    core_colors = patch[core]
    distinct = _lab_distance(core_colors, background) >= max(18, ring_noise + 10)
    if np.mean(distinct) < 0.72:
        return None
    foreground = np.median(core_colors[distinct], axis=0)
    spread = float(np.quantile(_lab_distance(core_colors[distinct], foreground), 0.85))
    foreground_tolerance = float(np.clip(spread + 8, 12, 32))
    background_tolerance = max(13, ring_noise + 8)
    if _lab_distance(foreground, background) < foreground_tolerance + background_tolerance + 4:
        return None
    observed = _lab_distance(core_colors, foreground) <= foreground_tolerance
    if np.mean(observed) < 0.72:
        return None
    if np.mean(_lab_distance(ring_colors, foreground) <= foreground_tolerance) > 0.18:
        return None
    core[core] = observed
    return _Appearance(
        completed, bed_shift, window, core, ring, ring_colors, foreground, background,
        foreground_tolerance, background_tolerance,
    )


def _match_shift(
    lab: np.ndarray, mask: np.ndarray, others: np.ndarray, appearance: _Appearance,
    original_score: float,
) -> tuple[tuple[int, int], float] | None:
    y_slice, x_slice = appearance.window
    padding = int(np.clip(round(min(lab.shape[:2]) * 0.10), 8, 50))
    y_start, y_stop = max(0, y_slice.start - padding), min(lab.shape[0], y_slice.stop + padding)
    x_start, x_stop = max(0, x_slice.start - padding), min(lab.shape[1], x_slice.stop + padding)
    search = np.s_[y_start:y_stop, x_start:x_stop]
    field = (
        (_lab_distance(lab[search], appearance.foreground) <= appearance.foreground_tolerance)
        & (~others[search])
    ).astype(np.float32)
    template = appearance.core.astype(np.float32)
    core_scores = cv2.matchTemplate(field, template, cv2.TM_CCORR) / appearance.core.sum()
    expected_scores = cv2.matchTemplate(mask[search].astype(np.float32), template, cv2.TM_CCORR)
    expected_scores /= appearance.core.sum()
    ring_scores = cv2.matchTemplate(field, appearance.ring.astype(np.float32), cv2.TM_CCORR)
    ring_scores /= appearance.ring.sum()
    y_offsets, x_offsets = np.ogrid[:core_scores.shape[0], :core_scores.shape[1]]
    y_offsets = y_offsets + y_start - y_slice.start
    x_offsets = x_offsets + x_start - x_slice.start
    min_shift = max(4, round(math.sqrt(appearance.core.sum()) * 0.12))
    accepted = (
        (core_scores >= max(0.80, original_score + 0.44))
        & (expected_scores <= 0.48)
        & (ring_scores <= 0.30)
        & (y_offsets ** 2 + x_offsets ** 2 >= min_shift ** 2)
    )
    if not np.any(accepted):
        return None
    quality = np.where(accepted, core_scores - ring_scores, -np.inf)
    iy, ix = np.unravel_index(np.argmax(quality), quality.shape)
    return (int(x_offsets[0, ix]), int(y_offsets[iy, 0])), min(1.0, float(core_scores[iy, ix]))


def _compare(
    lab: np.ndarray, mask: np.ndarray, others: np.ndarray, appearance: _Appearance,
) -> tuple[str, float | None, str, tuple[int, int] | None]:
    window = appearance.window
    patch = lab[window]
    clear = ~others[window]
    core = appearance.core & clear
    ring = appearance.ring & clear
    if core.sum() < appearance.core.sum() * 0.72 or ring.sum() < appearance.ring.sum() * 0.64:
        return "occluded", None, "Projected regions overlap", None

    ring_delta = _lab_distance(patch[ring], appearance.ring_colors[clear[appearance.ring]])
    changed_ring = float(np.mean(ring_delta > 20))
    if np.median(ring_delta) > 13 or changed_ring > 0.40:
        return "occluded", None, "The area around the part has changed", None

    core_colors = patch[core]
    aligned = float(np.mean(_lab_distance(core_colors, appearance.foreground) <= appearance.foreground_tolerance))
    if aligned >= 0.67:
        return "stable", aligned, "Appearance remains aligned with the toolpath", None

    background = float(np.mean(_lab_distance(core_colors, appearance.background) <= appearance.background_tolerance))
    if aligned > 0.30 or background < 0.78:
        return "occluded", None, "Part or camera view has changed without a clear background match", None

    shifted = _match_shift(lab, mask, others, appearance, aligned)
    if shifted is not None:
        displacement, match = shifted
        return "shifted", match, "A similar shape is visible away from its expected position", displacement

    expected_region = (mask != 0) & (~others)
    expected_background = np.mean(
        _lab_distance(lab[expected_region], appearance.background) <= appearance.background_tolerance
    )
    if background >= 0.88 and expected_background >= 0.77 and changed_ring <= 0.24:
        return "missing", min(background, float(expected_background)), "The expected region resembles the clear bed", None
    return "occluded", None, "Part appearance is inconclusive", None


_STATUS_COLORS = {
    "stable": (96, 220, 90),
    "shifted": (38, 156, 255),
    "missing": (68, 61, 255),
    "learning": (246, 184, 70),
    "occluded": (192, 161, 106),
    "excluded": (145, 145, 145),
}


class GeometryMonitor:
    """Retain one reliable comparison per object and project completed layers."""

    def __init__(self, plan: PrintPlan, calibration: CameraCalibration):
        if not np.allclose(plan.bed_size_mm, calibration.bed_size_mm, rtol=0, atol=1e-4):
            raise GeometryError("Toolpath and camera calibration use different bed dimensions")
        self.plan = plan
        self.calibration = calibration
        self._masks: dict[str, np.ndarray] = {}
        self._appearances: dict[str, _Appearance] = {}
        self._shape: tuple[int, int] | None = None
        self._completed = 0
        self._bed_shift = (0, 0)
        self._bed_transform = calibration._normalized_transform()
        bed_image = calibration.project(calibration._bed_corners())
        direction = np.asarray(calibration.z_shift_per_mm)
        self._moves_in_view = bool(np.any(
            ((bed_image.min(axis=0) < 0) & (direction > 0))
            | ((bed_image.max(axis=0) > 1) & (direction < 0))
        ))

    def _project_layer(self, layer: PrintLayer, shape: tuple[int, int], active_z: float) -> None:
        height, width = shape
        resolution = self.plan.resolution_mm
        offset_x, offset_y = (active_z - layer.z_mm) * np.asarray(self.calibration.z_shift_per_mm)
        to_frame = np.array(((width - 1, 0, offset_x * (width - 1)),
                             (0, height - 1, offset_y * (height - 1)), (0, 0, 1)))
        transform = to_frame @ self._bed_transform
        for footprint in layer.footprints:
            raster = footprint.unpack()
            raster = cv2.copyMakeBorder(raster, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
            raster = cv2.dilate(raster, np.ones((3, 3), dtype=np.uint8))
            from_raster = np.array(((resolution, 0, (footprint.x - 1) * resolution),
                                    (0, resolution, (footprint.y - 1) * resolution), (0, 0, 1)))
            matrix = transform @ from_raster
            raster_h, raster_w = raster.shape
            corners = np.array((((0, 0), (raster_w, 0), (raster_w, raster_h), (0, raster_h)),), dtype=np.float64)
            projected = cv2.perspectiveTransform(corners, matrix)[0]
            x0, y0 = np.floor(projected.min(axis=0)).astype(int)
            x1, y1 = np.ceil(projected.max(axis=0)).astype(int) + 1
            x0, x1 = max(0, x0), min(width, x1)
            y0, y1 = max(0, y0), min(height, y1)
            if x1 <= x0 or y1 <= y0:
                continue
            cropped = np.array(((1, 0, -x0), (0, 1, -y0), (0, 0, 1))) @ matrix
            projected_mask = cv2.warpPerspective(raster, cropped, (x1 - x0, y1 - y0), flags=cv2.INTER_NEAREST)
            if footprint.object_id not in self._masks:
                self._masks[footprint.object_id] = np.zeros(shape, dtype=np.uint8)
            self._masks[footprint.object_id][y0:y1, x0:x1] |= projected_mask

    def _update_projection(self, shape: tuple[int, int], completed: int) -> None:
        if shape != self._shape:
            self._shape = shape
            self._masks.clear()
            self._appearances.clear()
            self._completed = 0
            self._bed_shift = (0, 0)
        active_z = self.plan.layers[min(completed, self.plan.total_layers - 1)].z_mm
        height, width = shape
        dx, dy = self.calibration.z_shift_per_mm
        bed_shift = (round(dx * active_z * (width - 1)), round(dy * active_z * (height - 1)))
        x_change, y_change = (now - old for now, old in zip(bed_shift, self._bed_shift))
        if (x_change, y_change) != (0, 0):
            if self._moves_in_view:
                # Previously clipped footprints can enter the view as the bed lowers.
                self._masks.clear()
                self._completed = 0
            elif self._masks:
                translate = np.array(((1, 0, x_change), (0, 1, y_change)), dtype=np.float64)
                for object_id, mask in self._masks.items():
                    self._masks[object_id] = cv2.warpAffine(
                        mask, translate, (width, height), flags=cv2.INTER_NEAREST
                    )
        for layer in self.plan.layers[self._completed:completed]:
            self._project_layer(layer, shape, active_z)
        self._completed = completed
        self._bed_shift = bed_shift

    def _translated_appearance(self, appearance: _Appearance) -> _Appearance | None:
        dx, dy = (now - old for now, old in zip(self._bed_shift, appearance.bed_shift))
        if (dx, dy) == (0, 0):
            return appearance
        y, x = appearance.window
        y = slice(y.start + dy, y.stop + dy)
        x = slice(x.start + dx, x.stop + dx)
        height, width = self._shape
        if x.start < 0 or y.start < 0 or x.stop > width or y.stop > height:
            return None
        return replace(appearance, window=(y, x), bed_shift=self._bed_shift)

    def _annotate(
        self, image: np.ndarray, mask: np.ndarray, observation: ObjectObservation,
        displacement: tuple[int, int] | None,
    ) -> None:
        color = _STATUS_COLORS.get(observation.status)
        if color is None or not np.any(mask):
            return
        scale = np.array((image.shape[1] / mask.shape[1], image.shape[0] / mask.shape[0]))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = [np.rint(contour * scale).astype(np.int32) for contour in contours]
        cv2.polylines(image, contours, True, color, 2, cv2.LINE_AA)
        x, y, width, height = cv2.boundingRect(mask)
        if displacement is not None:
            center = np.array((x + width / 2, y + height / 2))
            start = tuple(np.rint(center * scale).astype(int))
            end = tuple(np.rint((center + displacement) * scale).astype(int))
            cv2.arrowedLine(image, start, end, color, 2, cv2.LINE_AA, tipLength=0.25)
        label = f"{observation.label[:30]} {observation.status}"
        font_scale = min(0.65, max(0.38, image.shape[1] / 1600))
        (label_w, label_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        label_x = max(0, min(int(x * scale[0]), image.shape[1] - label_w - 3))
        label_y = max(label_h + 2, int(y * scale[1]) - 3)
        cv2.rectangle(image, (label_x, label_y - label_h - 2),
                      (label_x + label_w + 2, label_y + baseline), (12, 12, 12), cv2.FILLED)
        cv2.putText(image, label, (label_x + 1, label_y), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, color, 1, cv2.LINE_AA)

    def observe(
        self, frame: np.ndarray, current_layer: int | None, *,
        excluded_object_ids: Iterable[str | int] = (), comparable: bool = True,
    ) -> GeometryObservation:
        """Compare a uint8 BGR frame using the printer's one-based active layer.

        Layer N means that only layers 1 through N-1 may be used. Suppressed,
        unavailable and inconclusive comparisons generate no issue candidates.
        """
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8 or min(frame.shape[:2]) < 32:
            raise GeometryError("Camera comparison requires a uint8 BGR image")
        annotated = frame.copy()
        excluded = {str(object_id) for object_id in excluded_object_ids}
        completed = current_layer - 1 if isinstance(current_layer, (int, np.integer)) else -1
        if completed < self._completed or not 0 <= completed <= self.plan.total_layers:
            objects = tuple(
                ObjectObservation(obj.object_id, obj.label, "unavailable", detail="Layer progress is unavailable")
                for obj in self.plan.objects
            )
            return GeometryObservation(annotated, objects)

        scale = min(1.0, _MAX_ANALYSIS_SIDE / max(frame.shape[:2]))
        width, height = (max(1, round(dimension * scale)) for dimension in frame.shape[1::-1])
        self._update_projection((height, width), completed)
        analysis = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA) if scale < 1 else frame
        lab = cv2.cvtColor(analysis, cv2.COLOR_BGR2LAB).astype(np.float32)
        occupied = np.zeros((height, width), dtype=np.uint8)
        for mask in self._masks.values():
            occupied += mask

        objects = []
        for obj in self.plan.objects:
            mask = self._masks.get(obj.object_id)
            displacement = None
            if obj.object_id in excluded:
                observation = ObjectObservation(obj.object_id, obj.label, "excluded", detail="Object was skipped")
            elif mask is None:
                observation = ObjectObservation(obj.object_id, obj.label, "not_started", detail="No completed visible layer")
            elif np.count_nonzero(mask) < _MIN_OBJECT_PIXELS:
                observation = ObjectObservation(obj.object_id, obj.label, "unavailable", detail="Projected region is too small")
            elif not comparable:
                observation = ObjectObservation(obj.object_id, obj.label, "occluded", detail="Camera view is temporarily incomparable")
            else:
                others = cv2.dilate(occupied - mask, np.ones((5, 5), dtype=np.uint8)) != 0
                previous = self._appearances.get(obj.object_id)
                appearance = self._translated_appearance(previous) if previous is not None else None
                if appearance is None:
                    learned = _learn(lab, mask, others, completed, self._bed_shift)
                    if learned is not None:
                        self._appearances[obj.object_id] = learned
                    detail = "Reference captured" if learned is not None else "Waiting for a clear, distinct part"
                    observation = ObjectObservation(obj.object_id, obj.label, "learning", detail=detail)
                else:
                    status, score, detail, displacement = _compare(lab, mask, others, appearance)
                    if status == "stable" and completed > appearance.layer:
                        learned = _learn(lab, mask, others, completed, self._bed_shift)
                        if learned is not None:
                            self._appearances[obj.object_id] = learned
                    observation = ObjectObservation(obj.object_id, obj.label, status, score, detail)
            objects.append(observation)
            if mask is not None:
                self._annotate(annotated, mask, observation, displacement)
        return GeometryObservation(annotated, tuple(objects))
