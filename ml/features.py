"""Deterministic 88-dim hand landmark feature engineering and augmentations.

This module is mirrored identically in ``frontend/src/ml/features.ts``.
Any change here must be replicated in TypeScript and verified against
``tests/parity_fixture.json``.
"""

from __future__ import annotations

import numpy as np

# 15 finger joint angle triples (a, b, c) where b is the vertex joint.
JOINT_ANGLE_TRIPLES: tuple[tuple[int, int, int], ...] = (
    (0, 1, 2), (1, 2, 3), (2, 3, 4),        # Thumb
    (0, 5, 6), (5, 6, 7), (6, 7, 8),        # Index
    (0, 9, 10), (9, 10, 11), (10, 11, 12),  # Middle
    (0, 13, 14), (13, 14, 15), (14, 15, 16),# Ring
    (0, 17, 18), (17, 18, 19), (18, 19, 20),# Pinky
)

# 10 normalized pairwise landmark distances (tips-to-wrist + fingertip spreads).
DISTANCE_PAIRS: tuple[tuple[int, int], ...] = (
    (4, 0), (8, 0), (12, 0), (16, 0), (20, 0),
    (4, 8), (4, 12), (4, 16), (4, 20),
    (8, 12),
)

EPS = 1e-6


def normalize_landmarks(landmarks: np.ndarray) -> np.ndarray:
    """Translate wrist (0) to origin and scale by max radial landmark distance."""
    lm = np.asarray(landmarks, dtype=np.float32)
    if lm.shape != (21, 3):
        raise ValueError(f"Expected landmarks shape (21, 3), got {lm.shape}")
    rel = lm - lm[0]
    dists = np.linalg.norm(rel, axis=1)
    scale = float(np.max(dists))
    if scale < EPS:
        scale = EPS
    return rel / scale


def extract_features(landmarks: np.ndarray) -> np.ndarray:
    """Extract 88-dim translation- and scale-invariant hand features.

    Layout:
      - [0:63]  wrist-centered, max-radius-normalized (x, y, z) coordinates
      - [63:78] 15 finger joint flexion cosine similarities in [-1, 1]
      - [78:88] 10 normalized pairwise distances
    """
    norm = normalize_landmarks(landmarks)
    coords = norm.reshape(-1)  # (63,)

    angles = np.empty(len(JOINT_ANGLE_TRIPLES), dtype=np.float32)
    for idx, (a, b, c) in enumerate(JOINT_ANGLE_TRIPLES):
        v1 = norm[a] - norm[b]
        v2 = norm[c] - norm[b]
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        cos_val = float(np.dot(v1, v2)) / (n1 * n2 + EPS)
        angles[idx] = np.clip(cos_val, -1.0, 1.0)

    distances = np.empty(len(DISTANCE_PAIRS), dtype=np.float32)
    for idx, (i, j) in enumerate(DISTANCE_PAIRS):
        distances[idx] = float(np.linalg.norm(norm[i] - norm[j]))

    return np.concatenate([coords, angles, distances]).astype(np.float32)


def extract_features_batch(landmarks_batch: np.ndarray) -> np.ndarray:
    """Vectorized batch wrapper around extract_features returning (N, 88)."""
    lm = np.asarray(landmarks_batch, dtype=np.float32)
    if lm.ndim != 3 or lm.shape[1:] != (21, 3):
        raise ValueError(f"Expected (N, 21, 3), got {lm.shape}")

    rel = lm - lm[:, :1, :]
    scales = np.max(np.linalg.norm(rel, axis=2), axis=1, keepdims=True)
    scales = np.maximum(scales, EPS)[:, :, None]
    norm = rel / scales
    coords = norm.reshape(lm.shape[0], 63)

    angles = np.empty((lm.shape[0], len(JOINT_ANGLE_TRIPLES)), dtype=np.float32)
    for idx, (a, b, c) in enumerate(JOINT_ANGLE_TRIPLES):
        v1 = norm[:, a, :] - norm[:, b, :]
        v2 = norm[:, c, :] - norm[:, b, :]
        dot = np.sum(v1 * v2, axis=1)
        denom = np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + EPS
        angles[:, idx] = np.clip(dot / denom, -1.0, 1.0)

    distances = np.empty((lm.shape[0], len(DISTANCE_PAIRS)), dtype=np.float32)
    for idx, (i, j) in enumerate(DISTANCE_PAIRS):
        distances[:, idx] = np.linalg.norm(norm[:, i, :] - norm[:, j, :], axis=1)

    return np.concatenate([coords, angles, distances], axis=1).astype(np.float32)


def mirror_landmarks(landmarks: np.ndarray) -> np.ndarray:
    """Mirror landmarks horizontally around wrist x-coordinate (ambidextrous hand)."""
    lm = np.asarray(landmarks, dtype=np.float32).copy()
    wrist_x = lm[0, 0]
    lm[:, 0] = 2.0 * wrist_x - lm[:, 0]
    return lm


def augment_landmarks(landmarks: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply realistic 3D hand pose augmentation for landmark generalization."""
    lm = np.asarray(landmarks, dtype=np.float32).copy()
    if rng.random() < 0.5:
        lm = mirror_landmarks(lm)

    wrist = lm[0:1, :].copy()
    rel = lm - wrist

    # Random 3D Euler rotations: ±15° roll (Z), ±10° yaw (Y), ±10° pitch (X)
    ax = rng.uniform(-np.deg2rad(10.0), np.deg2rad(10.0))
    ay = rng.uniform(-np.deg2rad(10.0), np.deg2rad(10.0))
    az = rng.uniform(-np.deg2rad(15.0), np.deg2rad(15.0))

    cx, sx = np.cos(ax), np.sin(ax)
    cy, sy = np.cos(ay), np.sin(ay)
    cz, sz = np.cos(az), np.sin(az)

    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)
    rot = (rz @ ry @ rx).astype(np.float32)

    scale = float(rng.uniform(0.95, 1.05))
    rel = (rel @ rot.T) * scale

    # Gaussian landmark jitter proportional to hand span
    span = max(float(np.max(np.linalg.norm(rel, axis=1))), EPS)
    noise = rng.normal(0.0, 0.008 * span, size=rel.shape).astype(np.float32)
    return rel + noise + wrist
