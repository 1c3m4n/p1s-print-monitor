import unittest

import cv2
import numpy as np

from geometry import CameraCalibration, GeometryError, GeometryMonitor, parse_gcode


def layer(number, total, z, paths):
    return [
        "; CHANGE_LAYER",
        f"; Z_HEIGHT: {z}",
        f"; layer num/total_layer_count: {number}/{total}",
        f"G0 Z{z}",
        *paths,
    ]


def rectangle(object_id, x, y, width, height):
    commands = [
        f"; start printing object, unique label id: {object_id}",
        "M624 ACAAAAAAAAA=",
        "; FEATURE: Outer wall",
    ]
    for row in range(y, y + height + 1):
        commands += [f"G0 X{x} Y{row}", f"G1 X{x + width} Y{row} E0.5"]
    return [
        *commands,
        f"; stop printing object, unique label id: {object_id}",
        "M625",
    ]


def make_plan():
    commands = [
        "G90",
        "M83",
        *layer(1, 3, 0.2, rectangle(816, 21, 28, 12, 12)),
        *layer(2, 3, 0.4, rectangle(816, 21, 28, 12, 12) + rectangle(576, 59, 58, 12, 12)),
        *layer(3, 3, 0.6, rectangle(816, 21, 28, 12, 12) + rectangle(576, 59, 58, 12, 12)),
    ]
    return parse_gcode(commands, bed_size_mm=(100, 100))


class GcodeTests(unittest.TestCase):
    def test_bambu_tags_and_positive_deposition(self):
        commands = [
            "M82",
            *layer(1, 1, 0.2, [
                "; printing object Box.stl id:0 copy 0",
                "; start printing object, unique label id: 816",
                "; FEATURE: Outer wall",
                "G92 E0",
                "G0 X20 Y20",
                "G1 X25 Y20 E1",
                "G0 X30 Y20",
                "G1 E0",
                "G1 X35 Y20 E1",
                "G1 X40 Y20 E2",
                "; FEATURE: Brim",
                "G1 X90 Y90 E3",
                "; stop printing object, unique label id: 816",
                "; stop printing object Box.stl id:0 copy 0",
            ]),
        ]
        plan = parse_gcode("\n".join(commands))
        self.assertEqual([(obj.object_id, obj.label) for obj in plan.objects], [("816", "Box.stl")])
        self.assertEqual(plan.total_layers, 1)
        footprint = plan.layers[0].footprints[0]
        self.assertEqual((footprint.x, footprint.y, footprint.width, footprint.height), (20, 20, 21, 1))
        self.assertEqual(np.flatnonzero(footprint.unpack()[0]).tolist(), [0, 1, 2, 3, 4, 5, 15, 16, 17, 18, 19, 20])

    def test_relative_movement_and_arc(self):
        commands = [
            "G90",
            "M83",
            *layer(1, 1, 0.2, [
                "; start printing object, unique label id: 1",
                "G0 X30 Y20",
                "G3 X20 Y30 I-10 J0 E1",
                "G91",
                "G1 X-3 Y0 E0.2",
                "G90",
                "; stop printing object, unique label id: 1",
            ]),
        ]
        footprint = parse_gcode(commands).layers[0].footprints[0]
        self.assertEqual((footprint.x, footprint.y, footprint.width, footprint.height), (17, 20, 14, 11))
        self.assertEqual(footprint.unpack()[0, 13], 1)
        self.assertEqual(footprint.unpack()[10, 0], 1)

    def test_fails_closed_for_unsupported_or_incomplete_toolpaths(self):
        base = ["M83", *layer(1, 1, 0.2, rectangle(1, 30, 30, 10, 10))]
        invalid = {
            "missing object labels": ["G0 Z0.2 X20 Y20", "G1 X21 E3"],
            "unsupported inches": ["G20", *base],
            "unsupported coordinate offsets": ["G92 X10", *base],
            "missing Z metadata": [line for line in base if not line.startswith("; Z_HEIGHT")],
            "truncated progress": [line.replace("1/1", "1/2") for line in base],
            "malformed movement": [*base, "G1 X[variable] Y75 E0.3"],
            "untagged extrusion": [*base, "G1 X80 Y75 E0.3"],
            "outside bed": ["M83", *layer(1, 1, 0.2, rectangle(1, 260, 20, 10, 10))],
            "unterminated object": base[:-2],
            "sequential objects": [*base, "; CHANGE_LAYER", "; Z_HEIGHT: 0.1"],
            "binary input": [b"G0 Z0.2"],
        }
        for name, commands in invalid.items():
            with self.subTest(name=name), self.assertRaises(GeometryError):
                parse_gcode(commands)


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.plan = make_plan()
        self.corners = ((0.09, 0.10), (0.90, 0.10), (0.90, 0.91), (0.09, 0.91))
        self.calibration = CameraCalibration(self.corners, (0, 0), (100, 100))
        self.monitor = GeometryMonitor(self.plan, self.calibration)
        self.empty = np.full((400, 400, 3), (51, 49, 48), dtype=np.uint8)
        self.filament = (38, 124, 224)

    def frame(self, positions, color=None):
        frame = self.empty.copy()
        for x, y, dx, dy in positions:
            corners = self.calibration.project(((x, y), (x + 12, y + 12)))
            (left, top), (right, bottom) = np.rint(corners * 399).astype(int)
            cv2.rectangle(frame, (left + dx, top + dy), (right + dx, bottom + dy),
                          color or self.filament, cv2.FILLED)
        return frame

    def observe(self, frame, layer_number, **kwargs):
        observation = self.monitor.observe(frame, layer_number, **kwargs)
        return observation, {item.object_id: item.status for item in observation.objects}

    def test_calibration_validates_corners_and_applies_p1s_bed_motion(self):
        calibration = CameraCalibration(self.corners, (0.0005, 0.002), (100, 100))
        reference = calibration.project(((0, 0), (100, 100)))
        np.testing.assert_allclose(reference, [self.corners[0], self.corners[2]], atol=1e-6)
        lowered = calibration.project(((0, 0), (100, 100)), 10, active_z_mm=30)
        np.testing.assert_allclose(lowered - reference, [[0.01, 0.04], [0.01, 0.04]])
        with self.assertRaises(GeometryError):
            CameraCalibration((self.corners[0], self.corners[2], self.corners[1], self.corners[3]), (0, 0))

    def test_partial_bed_landmarks_allow_clipped_corners_without_a_horizon(self):
        landmarks = ((25, 25), (75, 25), (75, 75), (25, 75))
        image = ((0.22, 0.30), (0.78, 0.30), (0.78, 0.70), (0.22, 0.70))
        calibration = CameraCalibration(image, (0, 0), (100, 100), landmarks)
        np.testing.assert_allclose(calibration.project(landmarks), image, atol=1e-6)
        np.testing.assert_allclose(
            calibration.project(((0, 0), (100, 100))), ((-0.06, 0.10), (1.06, 0.90)), atol=1e-6
        )
        with self.assertRaisesRegex(GeometryError, "unstable projection"):
            CameraCalibration(((0.4, 0.3), (0.6, 0.3), (0.96, 0.7), (0.04, 0.7)),
                              (0, 0), (100, 100), landmarks)
        with self.assertRaisesRegex(GeometryError, "convex area"):
            CameraCalibration(image, (0, 0), (100, 100),
                              ((36, 36), (40, 36), (40, 40), (36, 40)))

    def test_layers_distinguish_partial_and_completed_objects(self):
        frame = self.frame([(21, 28, 0, 0), (59, 58, 0, 0)])
        self.assertEqual(self.observe(frame, 1)[1], {"816": "not_started", "576": "not_started"})
        self.assertEqual(self.observe(frame, 2)[1], {"816": "learning", "576": "not_started"})
        current, statuses = self.observe(frame, 2)
        self.assertEqual(statuses, {"816": "stable", "576": "not_started"})
        self.assertFalse(np.array_equal(current.annotated_frame, frame))
        self.assertEqual(self.observe(frame, 3)[1], {"816": "stable", "576": "learning"})
        self.assertEqual(self.observe(frame, 3)[1], {"816": "stable", "576": "stable"})
        self.assertEqual(self.observe(frame, 2)[1], {"816": "unavailable", "576": "unavailable"})
        self.assertEqual(self.observe(frame, None)[1], {"816": "unavailable", "576": "unavailable"})

    def test_missing_requires_clear_prior_reference(self):
        self.assertEqual(self.observe(self.empty, 2)[1]["816"], "learning")
        self.assertEqual(self.observe(self.empty, 2)[0].issues, ())
        clear = self.frame([(21, 28, 0, 0)])
        self.assertEqual(self.observe(clear, 2)[1]["816"], "learning")
        observed, statuses = self.observe(self.empty, 2)
        self.assertEqual(statuses["816"], "missing")
        self.assertEqual([(item.object_id, item.status) for item in observed.issues], [("816", "missing")])
        self.assertEqual(self.observe(clear, 2)[1]["816"], "stable")

    def test_shifted_shape_matches_prior_alignment(self):
        clear = self.frame([(21, 28, 0, 0)])
        moved = self.frame([(21, 28, 37, 0)])
        self.observe(clear, 2)
        self.assertEqual(self.observe(moved, 2)[1]["816"], "shifted")

    def test_low_contrast_and_occlusion_do_not_generate_candidates(self):
        clear = self.frame([(21, 28, 0, 0)])
        low_contrast = self.frame([(21, 28, 0, 0)], color=(57, 55, 55))
        self.assertEqual(self.observe(low_contrast, 2)[1]["816"], "learning")
        self.assertEqual(self.observe(clear, 2, comparable=False)[1]["816"], "occluded")
        self.assertEqual(self.observe(self.empty, 2)[0].issues, ())
        self.observe(clear, 2)
        blocked = self.frame([(21, 28, 0, 0)], color=(219, 224, 232))
        result, statuses = self.observe(blocked, 2)
        self.assertEqual(statuses["816"], "occluded")
        self.assertEqual(result.issues, ())
        self.assertEqual(self.observe(self.empty, 2, comparable=False)[0].issues, ())
        self.assertEqual(self.observe(self.empty, 2, excluded_object_ids=(816,))[1]["816"], "excluded")
        self.assertEqual(self.observe(np.full_like(clear, 90), 2)[1]["816"], "occluded")

    def test_bed_motion_moves_already_projected_layers(self):
        calibration = CameraCalibration(self.corners, (0, 0.015), (100, 100))
        self.monitor = GeometryMonitor(self.plan, calibration)
        self.observe(self.frame([(21, 28, 0, 1)]), 2)
        self.assertEqual(self.observe(self.frame([(21, 28, 0, 2)]), 3)[1]["816"], "stable")

    def test_completed_footprint_can_enter_view_with_the_bed(self):
        layers = [
            "M83",
            *layer(1, 3, 0.2, rectangle(816, 21, 1, 12, 3)),
            *layer(2, 3, 0.4, []),
            *layer(3, 3, 5.2, []),
        ]
        plan = parse_gcode(layers, bed_size_mm=(100, 100))
        landmarks = ((20, 25), (80, 25), (80, 75), (20, 75))
        points = ((0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8))
        self.monitor = GeometryMonitor(plan, CameraCalibration(points, (0, 0.02), (100, 100), landmarks))
        self.assertEqual(self.observe(self.empty, 2)[1]["816"], "not_started")
        self.assertEqual(self.observe(self.empty, 3)[1]["816"], "learning")


if __name__ == "__main__":
    unittest.main()
