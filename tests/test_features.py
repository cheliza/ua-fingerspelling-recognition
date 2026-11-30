"""pytest tests/ — перевірка інваріантності ознак."""
import numpy as np

from src.features import augment, feature_vector, normalize

rng = np.random.default_rng(0)
PTS = rng.uniform(0.2, 0.8, (21, 3)).astype(np.float32)


def test_shape():
    assert feature_vector(normalize(PTS)).shape == (88,)


def test_translation_and_scale_invariance():
    moved = (PTS - PTS[0]) * 1.7 + PTS[0] + np.array([0.1, -0.05, 0.0], np.float32)
    assert np.allclose(normalize(PTS), normalize(moved), atol=1e-5)


def test_left_hand_mirrors_to_right():
    left = PTS.copy()
    left[:, 0] = 1.0 - left[:, 0]
    assert np.allclose(normalize(PTS, "Right"), normalize(left, "Left"), atol=1e-5)


def test_augment_keeps_wrist_at_origin():
    for p in augment(normalize(PTS), rng, 5):
        assert np.allclose(p[0], 0)
