"""Run in the install image with the public Obico example supplied on stdin."""
import sys
import cv2
import numpy as np
from detector import SpaghettiDetector

image = cv2.imdecode(np.frombuffer(sys.stdin.buffer.read(), np.uint8), cv2.IMREAD_COLOR)
score, boxes = SpaghettiDetector("model.onnx").predict(image, 0.45)
assert score > 0.45 and boxes, (score, boxes)
print(f"Verified Obico example: {len(boxes)} detection(s), score {score:.3f}")
