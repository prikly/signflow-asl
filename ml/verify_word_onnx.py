"""Verify PyTorch <-> ONNX parity, latency, and emit TS feature parity fixture."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from ml.word_config import (
    CONVERSATIONAL_SIGNS,
    DEMO_WORD_SEQUENCES_PATH,
    SEQ_LEN,
    WORD_FEATURE_DIM,
    WORD_METADATA_PATH,
    WORD_ONNX_PATH,
    WORD_PT_PATH,
)
from ml.word_features import extract_word_sequence_features
from ml.word_model import ASLConversationNet

PARITY_FIXTURE_PATH = Path(__file__).resolve().parent.parent / "tests" / "word_parity_fixture.json"


def verify() -> dict:
    assert WORD_ONNX_PATH.exists(), f"Missing {WORD_ONNX_PATH}"
    sidecar = Path(str(WORD_ONNX_PATH) + ".data")
    assert not sidecar.exists(), f"Unexpected ONNX sidecar file: {sidecar}"

    ckpt = torch.load(WORD_PT_PATH, map_location="cpu", weights_only=False)
    model = ASLConversationNet(
        in_features=ckpt["in_features"],
        num_classes=len(ckpt["signs"]),
        seq_len=ckpt["seq_len"],
        d_model=ckpt.get("d_model", 192),
        n_heads=ckpt.get("n_heads", 4),
        n_layers=ckpt.get("n_layers", 2),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    sess = ort.InferenceSession(str(WORD_ONNX_PATH), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    # Load real held-out demo sequences
    demos = json.loads(DEMO_WORD_SEQUENCES_PATH.read_text(encoding="utf-8"))
    sample_signs = ["HELLO", "THANK YOU", "PLEASE", "HELP", "HOW", "YOU", "ME", "HUNGRY", "EAT", "GOOD"]
    sample_signs = [s for s in sample_signs if s in demos][:10]

    max_diff = 0.0
    agree = 0
    fixtures = []
    latencies = []

    for sign in sample_signs:
        entry = demos[sign]
        pose = np.asarray(entry["pose"], dtype=np.float32)
        lh = np.asarray(entry["lh"], dtype=np.float32)
        rh = np.asarray(entry["rh"], dtype=np.float32)
        lp = np.asarray(entry["lp"], dtype=np.float32)
        rp = np.asarray(entry["rp"], dtype=np.float32)

        feat = extract_word_sequence_features(pose, lh, rh, lp, rp, SEQ_LEN)
        batch = feat[None, :, :]
        with torch.no_grad():
            pt_logits = model(torch.from_numpy(batch)).numpy()[0]

        t0 = time.perf_counter()
        ort_logits = sess.run(None, {in_name: batch})[0][0]
        latencies.append((time.perf_counter() - t0) * 1000.0)

        diff = float(np.max(np.abs(pt_logits - ort_logits)))
        max_diff = max(max_diff, diff)
        pt_top = int(np.argmax(pt_logits))
        ort_top = int(np.argmax(ort_logits))
        if pt_top == ort_top:
            agree += 1

        fixtures.append(
            {
                "sign": sign,
                "pose": entry["pose"],
                "lh": entry["lh"],
                "rh": entry["rh"],
                "lp": entry["lp"],
                "rp": entry["rp"],
                "expected_features": np.round(feat, 6).tolist(),
                "expected_top_sign": CONVERSATIONAL_SIGNS[ort_top],
            }
        )

    # Extra random batch check for full shape coverage
    rand_x = np.random.default_rng(7).normal(0, 0.5, size=(8, SEQ_LEN, WORD_FEATURE_DIM)).astype(np.float32)
    with torch.no_grad():
        pt_r = model(torch.from_numpy(rand_x)).numpy()
    ort_r = sess.run(None, {in_name: rand_x})[0]
    max_diff = max(max_diff, float(np.max(np.abs(pt_r - ort_r))))

    # Warm latency benchmark
    for _ in range(30):
        t0 = time.perf_counter()
        sess.run(None, {in_name: rand_x[:1]})
        latencies.append((time.perf_counter() - t0) * 1000.0)

    median_ms = float(np.median(latencies))
    report = {
        "max_logit_diff": round(max_diff, 8),
        "top1_agreement": f"{agree}/{len(sample_signs)}",
        "median_cpu_latency_ms": round(median_ms, 3),
        "onnx_size_mb": round(WORD_ONNX_PATH.stat().st_size / 1e6, 2),
        "single_file": not sidecar.exists(),
    }
    print("ONNX verification:", json.dumps(report, indent=2))
    assert max_diff < 1e-4, f"PyTorch<->ONNX logit drift too high: {max_diff}"
    assert agree == len(sample_signs), "PyTorch<->ONNX top-1 mismatch!"

    PARITY_FIXTURE_PATH.write_text(json.dumps(fixtures, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote parity fixture ({len(fixtures)} sequences) -> {PARITY_FIXTURE_PATH}")

    # Inject measured latency into metadata
    if WORD_METADATA_PATH.exists():
        meta = json.loads(WORD_METADATA_PATH.read_text(encoding="utf-8"))
        meta["onnx_cpu_latency_ms"] = round(median_ms, 3)
        WORD_METADATA_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return report


if __name__ == "__main__":
    verify()
