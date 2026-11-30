"""Тести ознак руху та об'єднання «форма + рух»."""
import numpy as np

from src.motion import combine, features_for, output_classes

rng = np.random.default_rng(0)
HAND = rng.uniform(0.3, 0.6, (21, 3)).astype(np.float32)
T = np.linspace(0, 1, 15)


def seq(move):
    s = np.repeat(HAND[None], len(T), 0).copy()
    s[:, :, 0] += move * T[:, None]
    return s


def test_motion_features_translation_and_scale_invariant():
    a = features_for(T, seq(0.2), False)
    shifted = seq(0.2)
    shifted[:, :, :2] += 0.1
    b = features_for(T, shifted, False)
    scaled = seq(0.2) * 1.5
    c = features_for(T, scaled, False)
    assert np.allclose(a, b, atol=1e-4)
    assert np.allclose(a, c, atol=1e-3)


def test_still_hand_has_no_motion():
    f = features_for(T, seq(0.0), False)
    assert abs(f[0]) < 1e-5          # шлях зап'ястя = 0


def test_combine_keeps_probability_sum():
    classes, p = combine([0.7, 0.3], ["Г", "А"], 0.8, {"Г": "Ґ"})
    assert classes == ["Г", "А", "Ґ"]
    assert np.isclose(p.sum(), 1.0)
    assert np.isclose(p[0, 2], 0.56) and np.isclose(p[0, 0], 0.14)


def test_output_classes_only_for_known_bases():
    assert output_classes(["А", "И"], {"Г": "Ґ", "И": "Й"}) == ["А", "И", "Й"]
