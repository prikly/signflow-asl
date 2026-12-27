"""Extract hand landmarks from raw datasets, clean, deduplicate, and split."""

from __future__ import annotations

import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

import mediapipe as mp
import numpy as np
import pandas as pd
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from ml.config import (
    CLASS_TO_IDX,
    CLASSES,
    CLEANING_REPORT_PATH,
    DATA_PROCESSED,
    DATA_RAW,
    FRONTEND_SAMPLE_LANDMARKS,
    HAND_LANDMARKER_PATH,
    MARXULIA_PARQUET_FILE,
    SEED,
    SPLITS_PATH,
)
from ml.features import extract_features, extract_features_batch, normalize_landmarks


def _is_valid_landmarks(lm: np.ndarray) -> bool:
    if lm.shape != (21, 3):
        return False
    if not np.all(np.isfinite(lm)):
        return False
    span = float(np.max(np.linalg.norm(lm - lm[0], axis=1)))
    if span < 0.04:
        return False
    return True


def load_sid220_landmarks() -> tuple[list[np.ndarray], list[int], list[str], dict]:
    root = DATA_RAW / "sid220"
    lms: list[np.ndarray] = []
    labels: list[int] = []
    sources: list[str] = []
    stats = {"raw_files": 0, "valid": 0, "invalid": 0}

    for letter in CLASSES:
        folder = root / letter
        if not folder.exists():
            continue
        cls_idx = CLASS_TO_IDX[letter]
        for json_path in sorted(folder.glob("*.json")):
            stats["raw_files"] += 1
            try:
                raw = json.loads(json_path.read_text(encoding="utf-8"))
                if isinstance(raw, list) and len(raw) == 21 and isinstance(raw[0], dict):
                    arr = np.array(
                        [[p["x"], p["y"], p.get("z", 0.0)] for p in raw],
                        dtype=np.float32,
                    )
                else:
                    stats["invalid"] += 1
                    continue
                if not _is_valid_landmarks(arr):
                    stats["invalid"] += 1
                    continue
                lms.append(arr)
                labels.append(cls_idx)
                sources.append("sid220")
                stats["valid"] += 1
            except Exception:
                stats["invalid"] += 1

    print(f"[sid220] raw={stats['raw_files']} valid={stats['valid']} invalid={stats['invalid']}")
    return lms, labels, sources, stats


def _decode_pil_image(cell) -> Image.Image:
    if isinstance(cell, dict):
        if cell.get("bytes") is not None:
            return Image.open(io.BytesIO(cell["bytes"])).convert("RGB")
        if cell.get("path") is not None:
            return Image.open(cell["path"]).convert("RGB")
    if isinstance(cell, (bytes, bytearray)):
        return Image.open(io.BytesIO(cell)).convert("RGB")
    raise ValueError(f"Unsupported image cell type: {type(cell)}")


def extract_marxulia_landmarks() -> tuple[list[np.ndarray], list[int], list[str], dict]:
    parquet_path = DATA_RAW / "marxulia" / MARXULIA_PARQUET_FILE
    df = pd.read_parquet(parquet_path)
    print(f"[marxulia] Loaded {len(df)} rows; columns={list(df.columns)}")
    unique_labels = sorted(set(df["label"].tolist()))
    print(f"[marxulia] Label range: min={min(unique_labels)}, max={max(unique_labels)}, count={len(unique_labels)}")

    base_options = mp_python.BaseOptions(model_asset_path=str(HAND_LANDMARKER_PATH))
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.35,
        min_hand_presence_confidence=0.35,
    )

    lms: list[np.ndarray] = []
    labels: list[int] = []
    sources: list[str] = []
    stats = {
        "raw_images": len(df),
        "detected_original": 0,
        "detected_flipped": 0,
        "no_hand": 0,
        "invalid": 0,
    }

    with vision.HandLandmarker.create_from_options(options) as detector:
        for row in tqdm(df.itertuples(index=False), total=len(df), desc="Extracting Marxulia"):
            try:
                raw_label = int(row.label)
                if raw_label < 0 or raw_label >= len(CLASSES):
                    stats["invalid"] += 1
                    continue
                img = _decode_pil_image(row.image)
                arr_rgb = np.ascontiguousarray(np.array(img, dtype=np.uint8))

                # Try original orientation first
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=arr_rgb)
                result = detector.detect(mp_img)
                found_flipped = False

                # Fallback: horizontally flipped (improves recall on some images & adds ambidextrous data)
                if not result.hand_landmarks:
                    arr_flip = np.ascontiguousarray(arr_rgb[:, ::-1, :])
                    mp_img_flip = mp.Image(image_format=mp.ImageFormat.SRGB, data=arr_flip)
                    result = detector.detect(mp_img_flip)
                    found_flipped = True

                if not result.hand_landmarks:
                    stats["no_hand"] += 1
                    continue

                hand = result.hand_landmarks[0]
                pts = np.array([[p.x, p.y, p.z] for p in hand], dtype=np.float32)
                if not _is_valid_landmarks(pts):
                    stats["invalid"] += 1
                    continue

                lms.append(pts)
                labels.append(raw_label)
                sources.append("marxulia")
                if found_flipped:
                    stats["detected_flipped"] += 1
                else:
                    stats["detected_original"] += 1
            except Exception:
                stats["invalid"] += 1

    total_ok = stats["detected_original"] + stats["detected_flipped"]
    rate = (100.0 * total_ok / max(stats["raw_images"], 1))
    print(
        f"[marxulia] ok={total_ok} ({rate:.1f}%) "
        f"[orig={stats['detected_original']}, flip={stats['detected_flipped']}] "
        f"no_hand={stats['no_hand']} invalid={stats['invalid']}"
    )
    return lms, labels, sources, stats


def deduplicate_samples(
    landmarks: np.ndarray,
    labels: np.ndarray,
    sources: np.ndarray,
    near_dup_threshold: float = 0.015,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Remove exact and near-duplicate samples within the same class to prevent leakage."""
    feats = extract_features_batch(landmarks)
    seen_hashes: dict[int, set[str]] = defaultdict(set)
    kept_feats_by_cls: dict[int, list[np.ndarray]] = defaultdict(list)
    keep_indices: list[int] = []
    dropped = 0

    for i in range(len(landmarks)):
        cls = int(labels[i])
        norm = normalize_landmarks(landmarks[i])
        # Exact/quantized hash check
        q_bytes = np.round(norm, decimals=2).tobytes()
        h = hashlib.md5(q_bytes).hexdigest()
        if h in seen_hashes[cls]:
            dropped += 1
            continue

        # Fast near-duplicate check against class neighbors
        f = feats[i]
        cls_list = kept_feats_by_cls[cls]
        is_dup = False
        if cls_list:
            # Check in matrix chunks for speed
            mat = np.asarray(cls_list, dtype=np.float32)
            dists = np.linalg.norm(mat - f, axis=1)
            if float(np.min(dists)) < near_dup_threshold:
                is_dup = True

        if is_dup:
            dropped += 1
            continue

        seen_hashes[cls].add(h)
        cls_list.append(f)
        keep_indices.append(i)

    idx_arr = np.array(keep_indices, dtype=np.int64)
    return landmarks[idx_arr], labels[idx_arr], sources[idx_arr], dropped


def export_sample_landmarks(
    X_test_lm: np.ndarray, y_test: np.ndarray, src_test: np.ndarray
) -> None:
    """Export one real held-out test landmark per letter A-Z for zero-camera demo mode."""
    samples: dict[str, list[list[float]]] = {}
    for cls_idx, letter in enumerate(CLASSES):
        # Prefer sid220 webcam samples first for realism, fallback to marxulia
        candidates = np.where((y_test == cls_idx) & (src_test == "sid220"))[0]
        if len(candidates) == 0:
            candidates = np.where(y_test == cls_idx)[0]
        if len(candidates) == 0:
            continue
        lm = X_test_lm[int(candidates[0])]
        samples[letter] = [[round(float(x), 5), round(float(y), 5), round(float(z), 5)] for x, y, z in lm]

    FRONTEND_SAMPLE_LANDMARKS.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(samples, separators=(",", ":"))
    ts_content = (
        "// Auto-generated from held-out test split by ml/extract_and_clean.py\n"
        "// Real MediaPipe 21-point hand landmarks for interactive demo & simulation.\n\n"
        "export type LandmarkPoint = [number, number, number];\n\n"
        f"export const SAMPLE_LANDMARKS: Record<string, LandmarkPoint[]> = {payload};\n\n"
        'export const DEMO_SEQUENCE_WORDS: string[] = ["HELLO", "SIGNFLOW", "WORKS"];\n'
    )
    FRONTEND_SAMPLE_LANDMARKS.write_text(ts_content, encoding="utf-8")
    print(f"[ok] Exported {len(samples)} real test samples to {FRONTEND_SAMPLE_LANDMARKS}")


def main() -> None:
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

    s_lm, s_y, s_src, s_stats = load_sid220_landmarks()
    m_lm, m_y, m_src, m_stats = extract_marxulia_landmarks()

    all_lm = np.stack(s_lm + m_lm, axis=0).astype(np.float32)
    all_y = np.array(s_y + m_y, dtype=np.int64)
    all_src = np.array(s_src + m_src)
    before_dedup = len(all_lm)

    # Shuffle deterministically before dedup so source preference is balanced
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(all_lm))
    all_lm, all_y, all_src = all_lm[perm], all_y[perm], all_src[perm]

    clean_lm, clean_y, clean_src, dropped_dups = deduplicate_samples(
        all_lm, all_y, all_src, near_dup_threshold=0.015
    )
    print(
        f"[clean] total_extracted={before_dedup} dropped_duplicates={dropped_dups} "
        f"retained={len(clean_lm)}"
    )

    # Stratify on (source, label); fall back to label-only if a stratum has < 3 samples
    strat_key = np.array([f"{src}_{int(lbl)}" for src, lbl in zip(clean_src, clean_y)])
    key_counts = Counter(strat_key.tolist())
    if min(key_counts.values()) < 3:
        print("[warn] Small (source, label) stratum detected; stratifying on label only.")
        strat_key = clean_y

    idx = np.arange(len(clean_lm))
    idx_train, idx_tmp = train_test_split(
        idx, test_size=0.30, random_state=SEED, stratify=strat_key
    )
    strat_tmp = strat_key[idx_tmp]
    tmp_counts = Counter(strat_tmp.tolist())
    if min(tmp_counts.values()) < 2:
        strat_tmp = clean_y[idx_tmp]
    idx_val, idx_test = train_test_split(
        idx_tmp, test_size=0.50, random_state=SEED, stratify=strat_tmp
    )

    np.savez_compressed(
        SPLITS_PATH,
        X_train_lm=clean_lm[idx_train],
        y_train=clean_y[idx_train],
        src_train=clean_src[idx_train],
        X_val_lm=clean_lm[idx_val],
        y_val=clean_y[idx_val],
        src_val=clean_src[idx_val],
        X_test_lm=clean_lm[idx_test],
        y_test=clean_y[idx_test],
        src_test=clean_src[idx_test],
    )

    per_class = {
        CLASSES[c]: int(np.sum(clean_y == c)) for c in range(len(CLASSES))
    }
    per_source = {
        src: int(np.sum(clean_src == src)) for src in sorted(set(clean_src.tolist()))
    }
    report = {
        "sid220": s_stats,
        "marxulia": m_stats,
        "total_extracted": int(before_dedup),
        "dropped_duplicates": int(dropped_dups),
        "retained_samples": int(len(clean_lm)),
        "splits": {
            "train": int(len(idx_train)),
            "val": int(len(idx_val)),
            "test": int(len(idx_test)),
        },
        "per_source_retained": per_source,
        "per_class_retained": per_class,
        "min_class_count": int(min(per_class.values())),
        "max_class_count": int(max(per_class.values())),
    }
    CLEANING_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[ok] Saved splits to {SPLITS_PATH}")
    print(f"[ok] Saved cleaning report to {CLEANING_REPORT_PATH}")
    print(f"[stats] Per-source: {per_source} | min_cls={report['min_class_count']} max_cls={report['max_class_count']}")

    # Quick sanity check on feature extraction
    sample_feat = extract_features(clean_lm[0])
    assert sample_feat.shape == (88,) and np.all(np.isfinite(sample_feat))

    export_sample_landmarks(clean_lm[idx_test], clean_y[idx_test], clean_src[idx_test])


if __name__ == "__main__":
    main()
