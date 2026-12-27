"""Evaluate trained ASLResNetMLP / ONNX model, generate confusion matrix & metadata."""

from __future__ import annotations

import json
import shutil
import time
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from ml.config import (
    CLASSES,
    CLEANING_REPORT_PATH,
    CONFUSION_MATRIX_PATH,
    EVAL_SUMMARY_PATH,
    FEATURE_DIM,
    FRONTEND_PUBLIC_MODELS,
    MODEL_METADATA_PATH,
    MODELS_DIR,
    NUM_CLASSES,
    ONNX_MODEL_PATH,
    PARITY_FIXTURE_PATH,
    REPORTS_DIR,
    SPLITS_PATH,
)
from ml.features import extract_features_batch, mirror_landmarks


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def top_k_accuracy(probs: np.ndarray, labels: np.ndarray, k: int = 3) -> float:
    topk = np.argsort(probs, axis=1)[:, -k:]
    hits = [labels[i] in topk[i] for i in range(len(labels))]
    return float(np.mean(hits))


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    data = np.load(SPLITS_PATH, allow_pickle=True)
    X_test_lm = data["X_test_lm"]
    y_test = data["y_test"]
    src_test = data["src_test"]

    X_test = extract_features_batch(X_test_lm)
    X_test_mir = extract_features_batch(
        np.stack([mirror_landmarks(x) for x in X_test_lm], axis=0)
    )

    session = ort.InferenceSession(
        str(ONNX_MODEL_PATH), providers=["CPUExecutionProvider"]
    )
    input_name = session.get_inputs()[0].name

    logits = session.run(None, {input_name: X_test.astype(np.float32)})[0]
    probs = softmax(logits)
    preds = np.argmax(probs, axis=1)

    logits_mir = session.run(None, {input_name: X_test_mir.astype(np.float32)})[0]
    preds_mir = np.argmax(softmax(logits_mir), axis=1)

    acc = float(accuracy_score(y_test, preds))
    top3_acc = top_k_accuracy(probs, y_test, k=3)
    macro_f1 = float(f1_score(y_test, preds, average="macro", zero_division=0))
    mir_acc = float(accuracy_score(y_test, preds_mir))
    mir_f1 = float(f1_score(y_test, preds_mir, average="macro", zero_division=0))

    # Per-source metrics
    per_source: dict[str, dict] = {}
    for src in sorted(set(src_test.tolist())):
        mask = src_test == src
        per_source[src] = {
            "count": int(np.sum(mask)),
            "accuracy": round(float(accuracy_score(y_test[mask], preds[mask])), 4),
            "macro_f1": round(
                float(f1_score(y_test[mask], preds[mask], average="macro", zero_division=0)), 4
            ),
        }

    # Per-class report
    cls_report = classification_report(
        y_test, preds, labels=list(range(NUM_CLASSES)), target_names=CLASSES, output_dict=True, zero_division=0
    )
    per_class = {
        letter: {
            "precision": round(float(cls_report[letter]["precision"]), 4),
            "recall": round(float(cls_report[letter]["recall"]), 4),
            "f1": round(float(cls_report[letter]["f1-score"]), 4),
            "support": int(cls_report[letter]["support"]),
        }
        for letter in CLASSES
    }

    # Confusion matrix & top confusable pairs
    cm = confusion_matrix(y_test, preds, labels=list(range(NUM_CLASSES)))
    pairs = []
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            if i != j and cm[i, j] > 0:
                pairs.append({"true": CLASSES[i], "predicted": CLASSES[j], "count": int(cm[i, j])})
    pairs.sort(key=lambda d: d["count"], reverse=True)
    top_confusions = pairs[:10]

    # Plot high-res confusion matrix
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASSES,
        yticklabels=CLASSES,
        cbar=True,
        square=True,
        ax=ax,
        annot_kws={"size": 7},
    )
    ax.set_xlabel("Predicted Letter", fontsize=12, fontweight="bold")
    ax.set_ylabel("True Letter", fontsize=12, fontweight="bold")
    ax.set_title(
        f"SignFlow ASL Confusion Matrix — Accuracy {acc*100:.2f}% | Macro F1 {macro_f1*100:.2f}%",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_PATH, dpi=180)
    plt.close(fig)

    # Single-frame latency benchmark (ONNX CPU)
    single = X_test[:1].astype(np.float32)
    for _ in range(25):
        session.run(None, {input_name: single})
    t0 = time.perf_counter()
    iters = 500
    for _ in range(iters):
        session.run(None, {input_name: single})
    latency_ms = ((time.perf_counter() - t0) / iters) * 1000.0

    # Load cleaning report if available
    cleaning = {}
    if CLEANING_REPORT_PATH.exists():
        cleaning = json.loads(CLEANING_REPORT_PATH.read_text(encoding="utf-8"))

    # Training elapsed time if available
    train_elapsed = None
    hist_path = MODELS_DIR / "training_history.json"
    if hist_path.exists():
        train_elapsed = json.loads(hist_path.read_text(encoding="utf-8")).get("elapsed_seconds")

    onnx_size_kb = round(ONNX_MODEL_PATH.stat().st_size / 1024.0, 1)

    summary = {
        "model_name": "SignFlow ASLResNetMLP",
        "architecture": "Residual MLP (LayerNorm + SiLU, baked-in standardization)",
        "classes": CLASSES,
        "num_classes": NUM_CLASSES,
        "feature_dim": FEATURE_DIM,
        "onnx_file": ONNX_MODEL_PATH.name,
        "onnx_size_kb": onnx_size_kb,
        "test_samples": int(len(y_test)),
        "accuracy": round(acc, 4),
        "top3_accuracy": round(top3_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "mirrored_test_accuracy": round(mir_acc, 4),
        "mirrored_test_macro_f1": round(mir_f1, 4),
        "inference_latency_ms": round(latency_ms, 3),
        "training_elapsed_seconds": train_elapsed,
        "per_source": per_source,
        "per_class": per_class,
        "top_confusions": top_confusions,
        "dataset": {
            "sources": ["sid220/asl-now-fingerspelling", "Marxulia/asl_sign_languages_alphabets_v03"],
            "retained_samples": cleaning.get("retained_samples"),
            "dropped_duplicates": cleaning.get("dropped_duplicates"),
            "splits": cleaning.get("splits"),
            "per_source_retained": cleaning.get("per_source_retained"),
        },
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
    }

    EVAL_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    MODEL_METADATA_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    FRONTEND_PUBLIC_MODELS.mkdir(parents=True, exist_ok=True)
    shutil.copy2(MODEL_METADATA_PATH, FRONTEND_PUBLIC_MODELS / MODEL_METADATA_PATH.name)

    # Golden parity fixture for Python <-> TypeScript feature extraction verification
    fixture_indices = np.linspace(0, len(X_test_lm) - 1, num=5, dtype=int)
    fixtures = []
    for idx in fixture_indices:
        i = int(idx)
        fixtures.append({
            "label": CLASSES[int(y_test[i])],
            "landmarks": [[float(x), float(y), float(z)] for x, y, z in X_test_lm[i]],
            "features": [float(v) for v in X_test[i]],
            "logits": [float(v) for v in logits[i]],
            "predicted": CLASSES[int(preds[i])],
        })
    PARITY_FIXTURE_PATH.write_text(json.dumps({"samples": fixtures}, indent=2), encoding="utf-8")

    print(
        f"[eval] Test Accuracy={acc*100:.2f}% | Top-3={top3_acc*100:.2f}% | Macro F1={macro_f1*100:.2f}%"
    )
    print(f"[eval] Mirrored Hand Accuracy={mir_acc*100:.2f}% | Latency={latency_ms:.3f} ms/frame")
    print(f"[eval] Per-source: {per_source}")
    print(f"[eval] Top confusions: {top_confusions[:5]}")
    print(f"[ok] Saved {EVAL_SUMMARY_PATH}, {MODEL_METADATA_PATH}, {CONFUSION_MATRIX_PATH}, {PARITY_FIXTURE_PATH}")


if __name__ == "__main__":
    main()
