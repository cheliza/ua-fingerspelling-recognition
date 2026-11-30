"""Обгортка над MediaPipe HandLandmarker (Tasks API)."""
import time

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from .config import HAND_MODEL_PATH
from .features import HAND_CONNECTIONS, landmarks_to_array


class HandDetector:
    def __init__(self, mode: str = "video", num_hands: int = 1,
                 model_path=HAND_MODEL_PATH, min_conf: float = 0.5):
        if not model_path.exists():
            raise FileNotFoundError(
                f"Немає {model_path}. Запустіть: python download_model.py")
        running_mode = {
            "video": vision.RunningMode.VIDEO,
            "image": vision.RunningMode.IMAGE,
        }[mode]
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=running_mode,
            num_hands=num_hands,
            min_hand_detection_confidence=min_conf,
            min_hand_presence_confidence=min_conf,
            min_tracking_confidence=min_conf,
        )
        self.mode = mode
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_ts = -1

    def detect(self, frame_bgr):
        """Повертає список (points[21,3], handedness, score) для кожної кисті."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        if self.mode == "video":
            ts = int(time.monotonic() * 1000)
            ts = max(ts, self._last_ts + 1)  # мітки часу мають строго зростати
            self._last_ts = ts
            result = self.landmarker.detect_for_video(image, ts)
        else:
            result = self.landmarker.detect(image)

        hands = []
        for lms, handed in zip(result.hand_landmarks, result.handedness):
            hands.append((landmarks_to_array(lms),
                          handed[0].category_name,
                          handed[0].score))
        return hands

    def close(self):
        self.landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def draw_hand(frame, points, color=(0, 255, 0)):
    h, w = frame.shape[:2]
    px = [(int(x * w), int(y * h)) for x, y, _ in points]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, px[a], px[b], color, 2)
    for i, p in enumerate(px):
        cv2.circle(frame, p, 5 if i in (4, 8, 12, 16, 20) else 3, (0, 0, 255), -1)
