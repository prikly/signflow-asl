"""Tests for PyTorch <-> ONNX parity, accuracy gate, and inference latency."""

from __future__ import annotations

import json
import time

import numpy as np
import onnx
import onnxruntime as ort
import torch

from ml.config import MODEL_METADATA_PATH, ONNX_MODEL_PATH, PARITY_FIXTURE_PATH, PYTORCH_MODEL_PATH
from ml.features import extract_features_batch
from ml.model import ASLResNetMLP


def test_onnx_model_exists_and_self_contained() -> None:
    assert ONNX_MODEL_PATH.exists()
    assert not ONNX_MODEL_PATH.with_suffix(".onnx.data").exists()
    model = onnx.load(str(ONNX_MODEL_PATH))
    onnx.checker.check_model(model)


def test_pytorch_onnx_parity_and_latency() -> None:
    assert PARITY_FIXTURE_PATH.exists()
    fixture = json.loads(PARITY_FIXTURE_PATH.read_text(encoding="utf-8"))
    lms = np.array([s["landmarks"] for s in fixture["samples"]], dtype=np.float32)
    feats = extract_features_batch(lms)

    ckpt = torch.load(PYTORCH_MODEL_PATH, map_location="cpu", weights_only=True)
    pt = ASLResNetMLP(
        in_features=ckpt["in_features"],
        num_classes=ckpt["num_classes"],
        hidden_dim=ckpt["hidden_dim"],
        dropout=ckpt["dropout"],
    )
    pt.load_state_dict(ckpt["state_dict"])
    pt.eval()
    with torch.no_grad():
        pt_logits = pt(torch.from_numpy(feats)).numpy()

    session = ort.InferenceSession(str(ONNX_MODEL_PATH), providers=["CPUExecutionProvider"])
    in_name = session.get_inputs()[0].name
    ort_logits = session.run(None, {in_name: feats.astype(np.float32)})[0]

    max_diff = float(np.max(np.abs(pt_logits - ort_logits)))
    assert max_diff < 1e-4, f"PyTorch vs ONNX max diff too high: {max_diff}"

    # Single-frame latency check (< 10ms)
    single = feats[:1].astype(np.float32)
    session.run(None, {in_name: single})
    t0 = time.perf_counter()
    for _ in range(100):
        session.run(None, {in_name: single})
    avg_ms = ((time.perf_counter() - t0) / 100.0) * 1000.0
    assert avg_ms < 10.0, f"Inference latency too slow: {avg_ms:.2f}ms"


def test_accuracy_quality_gate() -> None:
    assert MODEL_METADATA_PATH.exists()
    meta = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
    assert meta["accuracy"] >= 0.90, f"Test accuracy below 90%: {meta['accuracy']}"
    assert meta["macro_f1"] >= 0.88, f"Macro F1 below 88%: {meta['macro_f1']}"
