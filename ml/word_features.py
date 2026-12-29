"""Aspect-invariant temporal feature extraction for conversational ASL sequences.

Mirrored 1:1 in TypeScript (`frontend/src/ml/wordFeatures.ts`) and strictly verified
against `tests/word_parity_fixture.json`.
"""

from __future__ import annotations

import numpy as np

from ml.word_config import (
    BODY_POS_DIM,
    NUM_HAND,
    NUM_POSE,
    POSE_MIRROR_PAIRS,
    SEQ_LEN,
    WORD_FEATURE_DIM,
)


def _median_1d(vals: np.ndarray) -> float:
    s = np.sort(vals)
    n = s.size
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2 == 1:
        return float(s[mid])
    return float(0.5 * (s[mid - 1] + s[mid]))


def resample_sequence(
    pose_11: np.ndarray,
    lh_21: np.ndarray,
    rh_21: np.ndarray,
    lh_present: np.ndarray,
    rh_present: np.ndarray,
    target_len: int = SEQ_LEN,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Resample variable-length pose + 2-hand sequence to fixed `target_len` frames."""
    t_in = int(pose_11.shape[0])
    if t_in <= 0:
        raise ValueError("Cannot resample empty sequence.")
    if t_in == 1:
        return (
            np.repeat(pose_11.astype(np.float32), target_len, axis=0),
            np.repeat(lh_21.astype(np.float32), target_len, axis=0),
            np.repeat(rh_21.astype(np.float32), target_len, axis=0),
            np.repeat((lh_present >= 0.5).astype(np.float32), target_len, axis=0),
            np.repeat((rh_present >= 0.5).astype(np.float32), target_len, axis=0),
        )
    if t_in == target_len:
        return (
            pose_11.astype(np.float32).copy(),
            lh_21.astype(np.float32).copy(),
            rh_21.astype(np.float32).copy(),
            (lh_present >= 0.5).astype(np.float32).copy(),
            (rh_present >= 0.5).astype(np.float32).copy(),
        )

    xs = np.linspace(0.0, float(t_in - 1), target_len, dtype=np.float64)
    pose_out = np.zeros((target_len, NUM_POSE, 2), dtype=np.float32)
    lh_out = np.zeros((target_len, NUM_HAND, 2), dtype=np.float32)
    rh_out = np.zeros((target_len, NUM_HAND, 2), dtype=np.float32)
    lh_p_out = np.zeros((target_len,), dtype=np.float32)
    rh_p_out = np.zeros((target_len,), dtype=np.float32)

    for k in range(target_len):
        x = xs[k]
        i0 = int(np.floor(x))
        i1 = min(i0 + 1, t_in - 1)
        w = float(x - i0)
        nearest = int(np.round(x))
        pose_out[k] = (1.0 - w) * pose_11[i0] + w * pose_11[i1]

        if lh_present[i0] >= 0.5 and lh_present[i1] >= 0.5:
            lh_out[k] = (1.0 - w) * lh_21[i0] + w * lh_21[i1]
            lh_p_out[k] = 1.0
        elif lh_present[nearest] >= 0.5:
            lh_out[k] = lh_21[nearest]
            lh_p_out[k] = 1.0

        if rh_present[i0] >= 0.5 and rh_present[i1] >= 0.5:
            rh_out[k] = (1.0 - w) * rh_21[i0] + w * rh_21[i1]
            rh_p_out[k] = 1.0
        elif rh_present[nearest] >= 0.5:
            rh_out[k] = rh_21[nearest]
            rh_p_out[k] = 1.0

    return pose_out, lh_out, rh_out, lh_p_out, rh_p_out


def mirror_raw_sequence(
    pose_11: np.ndarray,
    lh_21: np.ndarray,
    rh_21: np.ndarray,
    lh_present: np.ndarray,
    rh_present: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Horizontally mirror a raw sequence and swap anatomical left/right landmarks."""
    p = pose_11.astype(np.float32).copy()
    l = lh_21.astype(np.float32).copy()
    r = rh_21.astype(np.float32).copy()
    lp = lh_present.astype(np.float32).copy()
    rp = rh_present.astype(np.float32).copy()

    # Negate X (offset cancels out during shoulder-center subtraction)
    p[:, :, 0] = -p[:, :, 0]
    l[:, :, 0] = -l[:, :, 0]
    r[:, :, 0] = -r[:, :, 0]

    # Swap anatomical left/right pairs in pose
    for a, b in POSE_MIRROR_PAIRS:
        tmp = p[:, a, :].copy()
        p[:, a, :] = p[:, b, :]
        p[:, b, :] = tmp

    # Swap hands + presence flags
    return p, r, l, rp, lp


def extract_word_sequence_features(
    pose_11: np.ndarray,
    lh_21: np.ndarray,
    rh_21: np.ndarray,
    lh_present: np.ndarray,
    rh_present: np.ndarray,
    seq_len: int = SEQ_LEN,
) -> np.ndarray:
    """Compute (seq_len, 298) float32 feature tensor from raw aspect-corrected coords.

    Coordinates must be aspect-preserving (x = x_norm * width / height, y = y_norm).
    """
    p, l, r, lp, rp = resample_sequence(pose_11, lh_21, rh_21, lh_present, rh_present, seq_len)

    # Median reference torso anchor across frames where shoulders are non-zero
    sh_l = p[:, 5, :]
    sh_r = p[:, 6, :]
    mid_x = 0.5 * (sh_l[:, 0] + sh_r[:, 0])
    mid_y = 0.5 * (sh_l[:, 1] + sh_r[:, 1])
    sh_w = np.hypot(sh_l[:, 0] - sh_r[:, 0], sh_l[:, 1] - sh_r[:, 1])
    valid_sh = sh_w > 1e-4

    if np.any(valid_sh):
        ref_cx = _median_1d(mid_x[valid_sh])
        ref_cy = _median_1d(mid_y[valid_sh])
        ref_scale = max(_median_1d(sh_w[valid_sh]), 1e-4)
    else:
        ref_cx, ref_cy, ref_scale = 0.5, 0.5, 0.25

    feats = np.zeros((seq_len, WORD_FEATURE_DIM), dtype=np.float32)
    body_pos = np.zeros((seq_len, BODY_POS_DIM), dtype=np.float32)

    for t in range(seq_len):
        # 1. Pose normalized to torso anchor (22)
        p_norm_x = np.clip((p[t, :, 0] - ref_cx) / ref_scale, -5.0, 5.0)
        p_norm_y = np.clip((p[t, :, 1] - ref_cy) / ref_scale, -5.0, 5.0)
        for i in range(NUM_POSE):
            body_pos[t, 2 * i] = p_norm_x[i]
            body_pos[t, 2 * i + 1] = p_norm_y[i]

        # 2. Left hand in body frame (42) & wrist-centered shape (42)
        lh_ok = lp[t] >= 0.5
        lh_shape_off = BODY_POS_DIM
        if lh_ok:
            lh_w_x = float(l[t, 0, 0])
            lh_w_y = float(l[t, 0, 1])
            lh_palm = max(
                float(np.hypot(l[t, 9, 0] - lh_w_x, l[t, 9, 1] - lh_w_y)),
                1e-4,
            )
            base_b = NUM_POSE * 2
            for i in range(NUM_HAND):
                body_pos[t, base_b + 2 * i] = float(np.clip((l[t, i, 0] - ref_cx) / ref_scale, -5.0, 5.0))
                body_pos[t, base_b + 2 * i + 1] = float(np.clip((l[t, i, 1] - ref_cy) / ref_scale, -5.0, 5.0))
                feats[t, lh_shape_off + 2 * i] = float(np.clip((l[t, i, 0] - lh_w_x) / lh_palm, -4.0, 4.0))
                feats[t, lh_shape_off + 2 * i + 1] = float(np.clip((l[t, i, 1] - lh_w_y) / lh_palm, -4.0, 4.0))

        # 3. Right hand in body frame (42) & wrist-centered shape (42)
        rh_ok = rp[t] >= 0.5
        rh_shape_off = BODY_POS_DIM + NUM_HAND * 2
        if rh_ok:
            rh_w_x = float(r[t, 0, 0])
            rh_w_y = float(r[t, 0, 1])
            rh_palm = max(
                float(np.hypot(r[t, 9, 0] - rh_w_x, r[t, 9, 1] - rh_w_y)),
                1e-4,
            )
            base_b = (NUM_POSE + NUM_HAND) * 2
            for i in range(NUM_HAND):
                body_pos[t, base_b + 2 * i] = float(np.clip((r[t, i, 0] - ref_cx) / ref_scale, -5.0, 5.0))
                body_pos[t, base_b + 2 * i + 1] = float(np.clip((r[t, i, 1] - ref_cy) / ref_scale, -5.0, 5.0))
                feats[t, rh_shape_off + 2 * i] = float(np.clip((r[t, i, 0] - rh_w_x) / rh_palm, -4.0, 4.0))
                feats[t, rh_shape_off + 2 * i + 1] = float(np.clip((r[t, i, 1] - rh_w_y) / rh_palm, -4.0, 4.0))

        # Copy body_pos into [0:106]
        feats[t, :BODY_POS_DIM] = body_pos[t]

        # 4. Presence flags [190:192]
        pres_off = BODY_POS_DIM + NUM_HAND * 4
        feats[t, pres_off] = 1.0 if lh_ok else 0.0
        feats[t, pres_off + 1] = 1.0 if rh_ok else 0.0

        # 5. Velocity [192:298] (zeroed on hand enter/exit transitions)
        if t > 0:
            vel_off = pres_off + 2
            pose_dim = NUM_POSE * 2
            feats[t, vel_off : vel_off + pose_dim] = body_pos[t, :pose_dim] - body_pos[t - 1, :pose_dim]
            if lh_ok and lp[t - 1] >= 0.5:
                s = pose_dim
                e = pose_dim + NUM_HAND * 2
                feats[t, vel_off + s : vel_off + e] = body_pos[t, s:e] - body_pos[t - 1, s:e]
            if rh_ok and rp[t - 1] >= 0.5:
                s = pose_dim + NUM_HAND * 2
                e = BODY_POS_DIM
                feats[t, vel_off + s : vel_off + e] = body_pos[t, s:e] - body_pos[t - 1, s:e]

    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
