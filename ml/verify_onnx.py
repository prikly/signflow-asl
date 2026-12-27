"""Verify numerical parity between PyTorch checkpoint and exported ONNX graph."""

from __future__ import annotations

import time

import numpy as np
import onnx
import onnxruntime as ort
import torch

from ml.config import ONNX_MODEL_PATH, PYTORCH_MODEL_PATH, SPLITS_PATH
from ml.features import extract_features_batch
from ml.model import ASLResNetMLP


def main() -> None:
    # Structural ONNX check
    onnx_model = onnx.load(str(ONNX_MODEL_PATH))
    onnx.checker.check_model(onnx_model)
    print("[ok] ONNX structural check passed.")

    # Load PyTorch model
    ckpt = torch.load(PYTORCH_MODEL_PATH, map_location="cpu", weights_only=True)
    pt_model = ASLResNetMLP(
        in_features=ckpt["in_features"],
        num_classes=ckpt["num_classes"],
        hidden_dim=ckpt["hidden_dim"],
        dropout=ckpt["dropout"],
    )
    pt_model.load_state_dict(ckpt["state_dict"])
    pt_model.eval()

    # Load test features
    data = np.load(SPLITS_PATH, allow_pickle=True)
    X_test = extract_features_batch(data["X_test_lm"]).astype(np.float32)

    with torch.no_grad():
        pt_logits = pt_model(torch.from_numpy(X_test)).numpy()

    session = ort.InferenceSession(str(ONNX_MODEL_PATH), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    ort_logits = session.run(None, {input_name: X_test})[0]

    max_diff = float(np.max(np.abs(pt_logits - ort_logits)))
    mean_diff = float(np.mean(np.abs(pt_logits - ort_logits)))
    agree = float(np.mean(np.argmax(pt_logits, axis=1) == np.argmax(ort_logits, axis=1)))

    # Latency benchmark
    single = X_test[:1]
    for _ in range(20):
        session.run(None, {input_name: single})
    t0 = time.perf_counter()
    for _ in range(500):
        session.run(None, {input_name: single})
    latency_ms = ((time.perf_counter() - t0) / 500.0) * 1000.0

    print(f"[parity] max_abs_diff={max_diff:.2e} | mean_abs_diff={mean_diff:.2e} | argmax_agree={agree*100:.2f}%")
    print(f"[perf]   ONNX CPU single-frame latency={latency_ms:.3f} ms")
    assert max_diff < 1e-4, f"ONNX parity failed: max_diff={max_diff}"
    assert agree == 1.0, f"Argmax mismatch between PyTorch and ONNX: {agree}"
    print("[ok] PyTorch <-> ONNX parity verified.")


if __name__ == "__main__":
    main()
