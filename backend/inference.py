"""ONNX runtime & optional MediaPipe image inference wrapper for FastAPI."""

from __future__ import annotations

import io
import json
import time

import mediapipe as mp
import numpy as np
import onnxruntime as ort
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from PIL import Image

from ml.config import (
    CLASSES,
    HAND_LANDMARKER_PATH,
    MODEL_METADATA_PATH,
    ONNX_MODEL_PATH,
)
from ml.features import extract_features


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


class ASLInferenceService:
    def __init__(self) -> None:
        self.session: ort.InferenceSession | None = None
        self.input_name: str = "features"
        self.metadata: dict = {}
        self._hand_landmarker = None

    def load(self) -> None:
        if ONNX_MODEL_PATH.exists():
            self.session = ort.InferenceSession(
                str(ONNX_MODEL_PATH), providers=["CPUExecutionProvider"]
            )
            self.input_name = self.session.get_inputs()[0].name
        if MODEL_METADATA_PATH.exists():
            self.metadata = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))

    @property
    def is_ready(self) -> bool:
        return self.session is not None

    def _get_landmarker(self):
        if self._hand_landmarker is None:
            if not HAND_LANDMARKER_PATH.exists():
                raise RuntimeError("MediaPipe hand_landmarker.task not found.")
            opts = vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(HAND_LANDMARKER_PATH)),
                running_mode=vision.RunningMode.IMAGE,
                num_hands=1,
                min_hand_detection_confidence=0.35,
                min_hand_presence_confidence=0.35,
            )
            self._hand_landmarker = vision.HandLandmarker.create_from_options(opts)
        return self._hand_landmarker

    def predict_landmarks(self, landmarks: list[list[float]]) -> dict:
        if self.session is None:
            raise RuntimeError("ONNX model is not loaded.")
        arr = np.asarray(landmarks, dtype=np.float32)
        if arr.shape != (21, 3):
            raise ValueError(f"Expected 21x3 landmarks, got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Landmarks contain non-finite values.")

        t0 = time.perf_counter()
        feat = extract_features(arr).reshape(1, -1).astype(np.float32)
        logits = self.session.run(None, {self.input_name: feat})[0][0]
        probs = _softmax(logits)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        top_indices = np.argsort(probs)[::-1][:5]
        top_predictions = [
            {"letter": CLASSES[int(i)], "confidence": round(float(probs[int(i)]), 4)}
            for i in top_indices
        ]
        return {
            "letter": top_predictions[0]["letter"],
            "confidence": top_predictions[0]["confidence"],
            "top_predictions": top_predictions,
            "latency_ms": round(latency_ms, 3),
        }

    def predict_image_bytes(self, image_bytes: bytes) -> dict:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        arr_rgb = np.ascontiguousarray(np.array(img, dtype=np.uint8))
        detector = self._get_landmarker()
        result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=arr_rgb))
        if not result.hand_landmarks:
            return {"hand_detected": False, "landmarks": None, "prediction": None}

        hand = result.hand_landmarks[0]
        lm = [[float(p.x), float(p.y), float(p.z)] for p in hand]
        pred = self.predict_landmarks(lm)
        return {"hand_detected": True, "landmarks": lm, "prediction": pred}
