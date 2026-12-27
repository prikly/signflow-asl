"""Download MediaPipe hand landmarker task and multi-source ASL datasets."""

from __future__ import annotations

import urllib.request
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

from ml.config import (
    DATA_RAW,
    HAND_LANDMARKER_PATH,
    MARXULIA_PARQUET_FILE,
    MARXULIA_REPO_ID,
    MEDIAPIPE_HAND_MODEL_URL,
    MODELS_DIR,
    SID220_REPO_ID,
)


def download_mediapipe_model() -> Path:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if HAND_LANDMARKER_PATH.exists() and HAND_LANDMARKER_PATH.stat().st_size > 1_000_000:
        print(f"[skip] MediaPipe model already exists: {HAND_LANDMARKER_PATH}")
        return HAND_LANDMARKER_PATH

    print(f"[download] Fetching MediaPipe hand_landmarker.task ...")
    urllib.request.urlretrieve(MEDIAPIPE_HAND_MODEL_URL, HAND_LANDMARKER_PATH)
    size_mb = HAND_LANDMARKER_PATH.stat().st_size / (1024 * 1024)
    print(f"[ok] Saved {HAND_LANDMARKER_PATH} ({size_mb:.2f} MB)")
    return HAND_LANDMARKER_PATH


def download_sid220() -> Path:
    dest = DATA_RAW / "sid220"
    if dest.exists() and any((dest / "A").glob("*.json")):
        print(f"[skip] sid220 dataset already exists: {dest}")
        return dest

    dest.mkdir(parents=True, exist_ok=True)
    print(f"[download] Fetching {SID220_REPO_ID} ...")
    snapshot_download(
        repo_id=SID220_REPO_ID,
        repo_type="dataset",
        local_dir=str(dest),
        ignore_patterns=["*.gitattributes"],
    )
    json_count = sum(1 for _ in dest.rglob("*.json"))
    print(f"[ok] sid220 downloaded ({json_count} JSON landmark files)")
    return dest


def download_marxulia() -> Path:
    dest_dir = DATA_RAW / "marxulia"
    dest_dir.mkdir(parents=True, exist_ok=True)
    expected = dest_dir / MARXULIA_PARQUET_FILE
    if expected.exists() and expected.stat().st_size > 10_000_000:
        print(f"[skip] Marxulia parquet already exists: {expected}")
        return expected

    print(f"[download] Fetching {MARXULIA_REPO_ID}/{MARXULIA_PARQUET_FILE} ...")
    path = hf_hub_download(
        repo_id=MARXULIA_REPO_ID,
        filename=MARXULIA_PARQUET_FILE,
        repo_type="dataset",
        local_dir=str(dest_dir),
    )
    size_mb = Path(path).stat().st_size / (1024 * 1024)
    print(f"[ok] Marxulia parquet downloaded ({size_mb:.2f} MB)")
    return Path(path)


def main() -> None:
    download_mediapipe_model()
    download_sid220()
    download_marxulia()
    print("[done] All assets downloaded successfully.")


if __name__ == "__main__":
    main()
