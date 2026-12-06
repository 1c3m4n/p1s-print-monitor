"""Local inference with the pinned Obico single-class ONNX model."""
import cv2
import numpy as np
import onnxruntime as ort


class SpaghettiDetector:
    def __init__(self, path):
        settings = ort.SessionOptions()
        settings.intra_op_num_threads = 2
        settings.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), settings, providers=["CPUExecutionProvider"])
        input_spec = self.session.get_inputs()[0]
        self.input_name = input_spec.name
        self.size = tuple(reversed(input_spec.shape[2:]))

    def predict(self, frame, threshold):
        rgb = cv2.dnn.blobFromImage(frame, 1 / 255, self.size, swapRB=True)
        boxes, scores = self.session.run(["boxes", "confs"], {self.input_name: rgb})
        scores = scores[0, :, 0]
        selected = np.flatnonzero(scores >= threshold)
        height, width = frame.shape[:2]
        bounds = np.array([width, height, width, height])
        pixels = (boxes[0, selected, 0].clip(0, 1) * bounds).astype(int)
        rects = [(int(x), int(y), int(r-x), int(b-y)) for x, y, r, b in pixels]
        kept = cv2.dnn.NMSBoxes(rects, scores[selected].tolist(), 0.0, 0.45) if rects else []
        detections = [(float(scores[selected[i]]), rects[i]) for i in np.asarray(kept, dtype=int).ravel()]
        return float(scores.max()), detections
