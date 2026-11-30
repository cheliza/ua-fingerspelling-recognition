"""Нормалізація ключових точок кисті та побудова вектора ознак.

Нумерація точок MediaPipe:
 0 зап'ястя; 1-4 великий; 5-8 вказівний; 9-12 середній; 13-16 безіменний; 17-20 мізинець.
"""
import numpy as np

from .config import NUM_LANDMARKS

FINGERS = [
    [0, 1, 2, 3, 4],
    [0, 5, 6, 7, 8],
    [0, 9, 10, 11, 12],
    [0, 13, 14, 15, 16],
    [0, 17, 18, 19, 20],
]
TIPS = [4, 8, 12, 16, 20]

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]


def landmarks_to_array(landmarks) -> np.ndarray:
    """Список NormalizedLandmark (MediaPipe) -> масив (21, 3)."""
    return np.array([[p.x, p.y, p.z] for p in landmarks], dtype=np.float32)


def normalize(points: np.ndarray, handedness: str = "Right") -> np.ndarray:
    """Інваріантність до положення, масштабу і руки (ліва/права).

    1) переносимо початок координат у зап'ястя;
    2) дзеркалимо ліву руку, щоб вона виглядала як права;
    3) ділимо на довжину долоні (зап'ястя -> основа середнього пальця).
    Поворот НЕ нормалізуємо: орієнтація кисті розрізняє деякі літери.
    """
    pts = np.asarray(points, dtype=np.float32).reshape(NUM_LANDMARKS, 3).copy()
    pts -= pts[0]
    if handedness == "Left":
        pts[:, 0] *= -1.0
    scale = float(np.linalg.norm(pts[9, :2]))
    if scale < 1e-6:
        scale = 1.0
    return pts / scale


def _angle(a, b, c) -> float:
    """Кут у точці b (радіани)."""
    v1, v2 = a - b, c - b
    cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
    return float(np.arccos(np.clip(cos, -1.0, 1.0)))


def feature_vector(norm_pts: np.ndarray) -> np.ndarray:
    """88 ознак: 63 координати + 10 відстаней між кінчиками + 15 кутів суглобів."""
    pts = norm_pts.reshape(NUM_LANDMARKS, 3)
    coords = pts.flatten()
    dists = [
        np.linalg.norm(pts[a] - pts[b])
        for i, a in enumerate(TIPS) for b in TIPS[i + 1:]
    ]
    angles = [
        _angle(pts[ch[j - 1]], pts[ch[j]], pts[ch[j + 1]])
        for ch in FINGERS for j in range(1, 4)
    ]
    return np.concatenate([coords, dists, angles]).astype(np.float32)


def batch_features(norm_pts_batch: np.ndarray) -> np.ndarray:
    return np.stack([feature_vector(p) for p in norm_pts_batch])


def augment(norm_pts: np.ndarray, rng: np.random.Generator, n: int = 3) -> list:
    """Аугментація нормалізованих точок: малий поворот, масштаб, шум."""
    out = []
    for _ in range(n):
        p = norm_pts.reshape(NUM_LANDMARKS, 3).copy()
        theta = np.deg2rad(rng.uniform(-12, 12))
        rot = np.array([[np.cos(theta), -np.sin(theta), 0],
                        [np.sin(theta), np.cos(theta), 0],
                        [0, 0, 1]], dtype=np.float32)
        p = p @ rot.T
        p *= rng.uniform(0.92, 1.08)
        p += rng.normal(0, 0.015, p.shape).astype(np.float32)
        p -= p[0]
        out.append(p)
    return out
