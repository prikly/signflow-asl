"""Tests for deterministic 88-dim landmark feature extraction and augmentations."""

from __future__ import annotations

import numpy as np

from ml.features import augment_landmarks, extract_features, extract_features_batch, mirror_landmarks


def _synthetic_hand(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pts = rng.uniform(0.1, 0.9, size=(21, 3)).astype(np.float32)
    pts[0] = np.array([0.5, 0.8, 0.0], dtype=np.float32)
    return pts


def test_feature_shape_and_finiteness() -> None:
    lm = _synthetic_hand(1)
    feat = extract_features(lm)
    assert feat.shape == (88,)
    assert feat.dtype == np.float32
    assert np.all(np.isfinite(feat))
    # Angles in [-1, 1]
    assert np.all(feat[63:78] >= -1.0) and np.all(feat[63:78] <= 1.0)
    # Distances non-negative
    assert np.all(feat[78:88] >= 0.0)


def test_translation_and_scale_invariance() -> None:
    lm = _synthetic_hand(2)
    base = extract_features(lm)
    shifted = lm + np.array([12.5, -4.3, 0.7], dtype=np.float32)
    scaled = lm * 3.7
    assert np.allclose(base, extract_features(shifted), atol=1e-5)
    assert np.allclose(base, extract_features(scaled), atol=1e-5)


def test_batch_matches_single() -> None:
    batch = np.stack([_synthetic_hand(i) for i in range(6)], axis=0)
    batched_feats = extract_features_batch(batch)
    assert batched_feats.shape == (6, 88)
    for i in range(6):
        assert np.allclose(batched_feats[i], extract_features(batch[i]), atol=1e-5)


def test_mirror_keeps_wrist_and_flips_x() -> None:
    lm = _synthetic_hand(3)
    mir = mirror_landmarks(lm)
    assert np.isclose(mir[0, 0], lm[0, 0])
    assert np.allclose(mir[:, 1:], lm[:, 1:])
    assert np.allclose(mir[:, 0] - lm[0, 0], -(lm[:, 0] - lm[0, 0]))


def test_augment_landmarks_valid() -> None:
    lm = _synthetic_hand(4)
    rng = np.random.default_rng(123)
    aug = augment_landmarks(lm, rng)
    assert aug.shape == (21, 3)
    assert np.all(np.isfinite(aug))
