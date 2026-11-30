"""Ознаки РУХУ кисті за коротке вікно часу (~1 с) — для динамічних літер Ґ, Ї, Й, Щ.

Ідея: форму кисті вже визначає статична модель (Г, І, И, Ш…). Тут ми лише відповідаємо
на питання «рухалася кисть так, як у динамічній літері, чи ні».
Ознаки не залежать від положення в кадрі й відстані до камери (усе ділиться на розмір долоні).
"""
import numpy as np

from .features import TIPS, batch_features, normalize

WINDOW_S = 1.0   # тривалість вікна, с
STEPS = 12       # до скількох кадрів перерівнюємо вікно
MIN_FRAMES = 4   # менше кадрів — рух не оцінюємо


def mirror_left(raw: np.ndarray, left) -> np.ndarray:
    """Ліву руку віддзеркалюємо, щоб напрямок руху був однаковий для обох рук."""
    pts = np.array(raw, np.float32, copy=True)
    left = np.broadcast_to(np.asarray(left, bool), pts.shape[:1])
    pts[left, :, 0] *= -1
    return pts


def resample(times, seq, steps=STEPS):
    """Нерівномірні кадри → рівно `steps` кадрів через лінійну інтерполяцію."""
    times = np.asarray(times, np.float64)
    seq = np.asarray(seq, np.float32)
    if len(seq) == 1:
        return np.repeat(seq, steps, axis=0)
    grid = np.linspace(times[0], times[-1], steps)
    flat = seq.reshape(len(seq), -1)
    out = np.stack([np.interp(grid, times, flat[:, j]) for j in range(flat.shape[1])], axis=1)
    return out.reshape(steps, 21, 3).astype(np.float32)


def _traj(tr):
    steps = np.linalg.norm(np.diff(tr, axis=0), axis=1)
    return [steps.sum(), tr[-1, 0], tr[-1, 1], np.abs(tr).max(),
            tr[:, 0].std(), tr[:, 1].std(), np.ptp(tr[:, 0]), np.ptp(tr[:, 1])]


def motion_features(seq: np.ndarray) -> np.ndarray:
    """seq: (STEPS, 21, 3) сирі координати MediaPipe (ліва рука вже віддзеркалена)."""
    palm = np.linalg.norm(seq[:, 9, :2] - seq[:, 0, :2], axis=1)
    s = float(np.median(palm)) + 1e-6
    wrist = (seq[:, 0, :2] - seq[0, 0, :2]) / s
    centre = (seq[:, :, :2].mean(1) - seq[0, :, :2].mean(0)) / s
    v = seq[:, 9, :2] - seq[:, 0, :2]
    theta = np.unwrap(np.arctan2(v[:, 1], v[:, 0]))
    log_s = np.log((palm + 1e-6) / s)

    norm_seq = np.stack([normalize(p, "Right") for p in seq])
    tips = norm_seq[:, TIPS, :2]
    tip_path = np.linalg.norm(np.diff(tips, axis=0), axis=2).sum(0)
    tip_net = (tips[-1] - tips[0]).ravel()
    angles = batch_features(norm_seq)[:, -15:]

    feats = (_traj(wrist) + _traj(centre)
             + [theta[-1] - theta[0], np.ptp(theta), theta.std()]
             + [log_s[-1] - log_s[0], log_s.std()]
             + list(tip_path) + list(tip_net)
             + [norm_seq.std(0).mean()]
             + list(np.ptp(angles, axis=0)))
    return np.nan_to_num(np.asarray(feats, np.float32))


def windows(times, n_frames, window_s=WINDOW_S, step_s=0.25):
    """Індекси кадрів для ковзних вікон по одному відео."""
    times = np.asarray(times)
    if n_frames < MIN_FRAMES:
        return []
    if times[-1] - times[0] <= window_s:
        return [np.arange(n_frames)]
    out = []
    start = times[0]
    while start + window_s <= times[-1] + 1e-6:
        idx = np.where((times >= start) & (times <= start + window_s))[0]
        if len(idx) >= MIN_FRAMES:
            out.append(idx)
        start += step_s
    return out or [np.arange(n_frames)]


def features_for(times, raw, left):
    """Ознаки руху для одного вікна (сирі дані з MediaPipe)."""
    return motion_features(resample(times, mirror_left(raw, left)))


def output_classes(shape_classes, dyn_map):
    """Класи на виході системи: форми + динамічні літери, чия базова форма є в моделі."""
    shape_classes = list(shape_classes)
    extra = [d for b, d in dyn_map.items() if b in shape_classes and d not in shape_classes]
    return shape_classes + extra


def combine(p_shape, shape_classes, p_dyn, dyn_map):
    """Ймовірності форми (N, C) + ймовірність руху (N,) → ймовірності літер (N, C + D).
    Для пари Г/Ґ: P(Ґ) = P(форма Г) · P(рух), P(Г) = P(форма Г) · (1 − P(рух))."""
    p_shape = np.atleast_2d(np.asarray(p_shape, np.float64))
    p_dyn = np.broadcast_to(np.asarray(p_dyn, np.float64).reshape(-1), p_shape.shape[:1])
    classes = output_classes(shape_classes, dyn_map)
    out = np.zeros((len(p_shape), len(classes)))
    out[:, :p_shape.shape[1]] = p_shape
    idx = {c: i for i, c in enumerate(classes)}
    for base, dyn in dyn_map.items():
        if base in idx and dyn in idx:
            pb = p_shape[:, idx[base]]
            out[:, idx[base]] = pb * (1 - p_dyn)
            out[:, idx[dyn]] = pb * p_dyn
    return classes, out
