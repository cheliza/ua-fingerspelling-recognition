"""Завантаження навченої моделі і передбачення літери.

Модель = форма кисті (один кадр) + за наявності модель руху (останні ~1 с кадрів),
яка відрізняє динамічні літери (Ґ, Ї, Й, Щ) від статичних з тією самою формою.
"""
import joblib
import numpy as np

from .config import CLASSIFIER_PATH
from .features import feature_vector, normalize
from .motion import MIN_FRAMES, combine, features_for, output_classes


class LetterPredictor:
    def __init__(self, path=CLASSIFIER_PATH):
        if not path.exists():
            raise FileNotFoundError(
                f"Немає {path}. Спершу навчіть модель: 3_train.bat")
        bundle = joblib.load(path)
        self.model = bundle["model"]
        self.name = bundle["name"]
        self.shape_classes = list(bundle["classes"])
        self.motion = bundle.get("motion")
        self.dyn_map = bundle.get("dyn_map", {}) if self.motion is not None else {}
        self.window_s = bundle.get("window_s", 1.0)
        self.classes = np.array(output_classes(self.shape_classes, self.dyn_map))

    @property
    def has_motion(self):
        return bool(self.dyn_map)

    def motion_prob(self, history):
        """history: список (t_секунди, точки (21,3), handedness) за останні кадри."""
        if not self.has_motion or not history:
            return 0.0
        t_end = history[-1][0]
        h = [x for x in history if t_end - x[0] <= self.window_s]
        if len(h) < MIN_FRAMES or h[-1][0] - h[0][0] < 0.4 * self.window_s:
            return 0.0
        t = np.array([x[0] for x in h])
        raw = np.array([x[1] for x in h], np.float32)
        left = np.array([x[2] == "Left" for x in h])
        return float(self.motion.predict_proba(features_for(t, raw, left)[None])[0, 1])

    def proba(self, points, handedness="Right", history=None) -> np.ndarray:
        """points: (21, 3) координати MediaPipe (0..1). Повертає ймовірності для self.classes."""
        feats = feature_vector(normalize(np.asarray(points, np.float32), handedness))[None]
        p_shape = self.model.predict_proba(feats)[0]
        _, p = combine(p_shape, self.shape_classes, self.motion_prob(history), self.dyn_map)
        return p[0]

    def top(self, points, handedness="Right", k=3, history=None):
        p = self.proba(points, handedness, history)
        idx = np.argsort(p)[::-1][:k]
        return [(str(self.classes[i]), float(p[i])) for i in idx]
