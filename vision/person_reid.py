"""CPU OSNet appearance embedding, shared by person association stages in a frame."""
from pathlib import Path

import cv2
import numpy as np


MODEL = Path(__file__).with_name("models") / "osnet_x0_25_msmt17.onnx"


class PersonReID:
    def __init__(self):
        self.net = cv2.dnn.readNetFromONNX(str(MODEL))
        self.frame = None
        self.features = {}

    def begin(self, frame):
        self.frame = frame
        self.features.clear()

    def __call__(self, frame, box):
        if frame is not self.frame:
            self.begin(frame)
        height, width = frame.shape[:2]
        left, top, right, bottom = np.rint(box).astype(int)
        bounds = max(0, left), max(0, top), min(width, right), min(height, bottom)
        if bounds not in self.features:
            left, top, right, bottom = bounds
            feature = None
            if right - left >= 12 and bottom - top >= 24:
                crop = frame[top:bottom, left:right]
                rgb = cv2.resize(crop, (128, 256))[:, :, ::-1].astype(np.float32) / 255.
                rgb -= np.float32([.485, .456, .406])
                rgb /= np.float32([.229, .224, .225])
                blob = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])
                self.net.setInput(blob)
                vector = self.net.forward().reshape(-1)
                norm = np.linalg.norm(vector)
                if np.isfinite(norm) and norm > 1e-6:
                    feature = vector / norm
            self.features[bounds] = feature
        return self.features[bounds]
