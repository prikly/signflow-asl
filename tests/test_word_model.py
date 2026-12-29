"""Tests for conversational ASL sequence feature extractor, ONNX model & parity."""

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest

from ml.word_config import (
    CONVERSATIONAL_SIGNS,
    NUM_HAND,
    NUM_POSE,
    SEQ_LEN,
    WORD_FEATURE_DIM,
    WORD_ONNX_PATH,
)
from ml.word_features import extract_word_sequence_features, mirror_raw_sequence

FIXTURE_PATH = Path(__file__).resolve().parent / "word_parity_fixture.json"


def _synthetic_seq(t_len: int = 20):
    rng = np.random.default_rng(123)
    pose = np.zeros((t_len, NUM_POSE, 2), dtype=np.float32)
    pose[:, 0] = [0.5, 0.25]  # nose
    pose[:, 5] = [0.65, 0.5]  # left shoulder
    pose[:, 6] = [0.35, 0.5]  # right shoulder
    lh = 0.5 + rng.normal(0, 0.05, size=(t_len, NUM_HAND, 2)).astype(np.float32)
    rh = 0.4 + rng.normal(0, 0.05, size=(t_len, NUM_HAND, 2)).astype(np.float32)
    lp = np.ones((t_len,), dtype=np.float32)
    rp = np.ones((t_len,), dtype=np.float32)
    return pose, lh, rh, lp, rp


def test_word_features_shape_and_finite():
    p, l, r, lp, rp = _synthetic_seq(18)
    feats = extract_word_sequence_features(p, l, r, lp, rp, SEQ_LEN)
    assert feats.shape == (SEQ_LEN, WORD_FEATURE_DIM)
    assert np.all(np.isfinite(feats))


def test_word_features_translation_and_scale_invariance():
    p, l, r, lp, rp = _synthetic_seq(24)
    f1 = extract_word_sequence_features(p, l, r, lp, rp, SEQ_LEN)
    p2 = (p + 0.35) * 1.4
    l2 = (l + 0.35) * 1.4
    r2 = (r + 0.35) * 1.4
    f2 = extract_word_sequence_features(p2, l2, r2, lp, rp, SEQ_LEN)
    assert np.max(np.abs(f1 - f2)) < 1e-4


def test_mirror_swaps_hands_and_preserves_shape():
    p, l, r, lp, rp = _synthetic_seq(16)
    lp[:] = 1.0
    rp[:] = 0.0
    pm, lm, rm, lpm, rpm = mirror_raw_sequence(p, l, r, lp, rp)
    assert pm.shape == p.shape
    assert np.all(lpm == 0.0)
    assert np.all(rpm == 1.0)
    assert np.allclose(pm[:, 5, 0], -p[:, 6, 0])


@pytest.mark.skipif(not WORD_ONNX_PATH.exists(), reason="Conversational ONNX model not trained yet")
def test_word_onnx_single_file_and_inference():
    assert not Path(str(WORD_ONNX_PATH) + ".data").exists()
    sess = ort.InferenceSession(str(WORD_ONNX_PATH), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    p, l, r, lp, rp = _synthetic_seq(24)
    feat = extract_word_sequence_features(p, l, r, lp, rp, SEQ_LEN)
    logits = sess.run(None, {in_name: feat[None, :, :]})[0]
    assert logits.shape == (1, len(CONVERSATIONAL_SIGNS))
    assert np.all(np.isfinite(logits))


@pytest.mark.skipif(not FIXTURE_PATH.exists(), reason="Parity fixture not generated yet")
def test_word_parity_fixture():
    fixtures = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    assert len(fixtures) >= 5
    sess = ort.InferenceSession(str(WORD_ONNX_PATH), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    for item in fixtures:
        feat = extract_word_sequence_features(
            np.asarray(item["pose"], dtype=np.float32),
            np.asarray(item["lh"], dtype=np.float32),
            np.asarray(item["rh"], dtype=np.float32),
            np.asarray(item["lp"], dtype=np.float32),
            np.asarray(item["rp"], dtype=np.float32),
            SEQ_LEN,
        )
        expected = np.asarray(item["expected_features"], dtype=np.float32)
        assert np.max(np.abs(feat - expected)) < 1e-4
        logits = sess.run(None, {in_name: feat[None, :, :]})[0][0]
        assert CONVERSATIONAL_SIGNS[int(np.argmax(logits))] == item["expected_top_sign"]
