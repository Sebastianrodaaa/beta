"""Climber hand detection with MediaPipe Hand Landmarker."""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
CONTACT_IDS = [0, 4, 5, 8, 9, 12, 13, 16, 17, 20]  # wrist, knuckles and fingertips


@dataclass
class Hand:
    side: str            # "left" or "right"
    points: np.ndarray   # 21x2 pixel coordinates in the frame passed to detect()
    score: float

    @property
    def palm(self):
        return self.points[[0, 5, 9, 13, 17]].mean(0)


class HandDetector:
    def __init__(self, model_path, fps=30.0, min_conf=0.3):
        import mediapipe as mp
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision
        if not Path(model_path).exists():
            raise FileNotFoundError(f"{model_path} missing; download it from {MODEL_URL}")
        self.mp = mp
        opts = vision.HandLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO, num_hands=2,
            min_hand_detection_confidence=min_conf, min_hand_presence_confidence=min_conf,
            min_tracking_confidence=min_conf)
        self.det = vision.HandLandmarker.create_from_options(opts)
        self.dt_ms = 1000.0 / fps
        self.t_ms = 0.0

    def close(self):
        self.det.close()

    def detect(self, bgr):
        h, w = bgr.shape[:2]
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        res = self.det.detect_for_video(img, int(self.t_ms))
        self.t_ms += self.dt_ms
        hands = []
        for cat, lms in zip(res.handedness, res.hand_landmarks):
            pts = np.array([[p.x * w, p.y * h] for p in lms], np.float32)
            hands.append(Hand(cat[0].category_name.lower(), pts, float(cat[0].score)))
        if len(hands) == 2 and hands[0].side == hands[1].side:
            # First-person arms enter from their own side of the view.
            hands.sort(key=lambda hd: hd.palm[0])
            hands[0].side, hands[1].side = "left", "right"
        return hands


def on_hold(hand, mask, scale=1.0, min_points=3):
    """True when enough hand landmarks lie on the hold mask (mask resolution = frame * scale)."""
    pts = (hand.points[CONTACT_IDS] * scale).astype(int)
    h, w = mask.shape
    ok = (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
    pts = pts[ok]
    return int(mask[pts[:, 1], pts[:, 0]].sum()) >= min_points
