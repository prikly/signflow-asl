"""Tests for SignFlow FastAPI endpoints."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from backend.main import app
from ml.config import PARITY_FIXTURE_PATH


def test_api_health_and_model_info() -> None:
    with TestClient(app) as client:
        r = client.get("/api/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True

        info = client.get("/api/model/info")
        assert info.status_code == 200
        meta = info.json()
        assert meta["num_classes"] == 26
        assert meta["feature_dim"] == 88


def test_api_predict_landmarks_and_validation() -> None:
    fixture = json.loads(PARITY_FIXTURE_PATH.read_text(encoding="utf-8"))
    sample = fixture["samples"][0]

    with TestClient(app) as client:
        r = client.post("/api/predict/landmarks", json={"landmarks": sample["landmarks"]})
        assert r.status_code == 200
        pred = r.json()
        assert pred["letter"] == sample["predicted"]
        assert 0.0 <= pred["confidence"] <= 1.0
        assert len(pred["top_predictions"]) == 5

        bad = client.post("/api/predict/landmarks", json={"landmarks": [[0.1, 0.2, 0.3]]})
        assert bad.status_code == 400


def test_api_sentence_polish() -> None:
    with TestClient(app) as client:
        r = client.post(
            "/api/sentence/polish",
            json={"words": ["IM", "HAPPY"], "current_word": "", "finalize": True},
        )
        assert r.status_code == 200
        assert r.json()["polished_sentence"] == "I'm happy."


def test_api_translate_gloss() -> None:
    with TestClient(app) as client:
        r = client.post(
            "/api/translate/gloss",
            json={"glosses": ["HELLO", "MY", "NAME", "ALEX"], "finalize": True},
        )
        assert r.status_code == 200
        body = r.json()
        assert body["translation"] == "Hello! My name is Alex."
        assert body["is_question"] is False


def test_api_predict_sequence_validation() -> None:
    with TestClient(app) as client:
        r = client.post(
            "/api/predict/sequence",
            json={"pose": [], "lh": [], "rh": [], "lp": [], "rp": []},
        )
        # Either 400 (validation) when model is loaded or 503 when not yet trained
        assert r.status_code in (400, 503)


def test_zero_addr_redirects_to_localhost_with_camera_policy() -> None:
    with TestClient(app) as client:
        r = client.get("/", headers={"host": "0.0.0.0:8000"}, follow_redirects=False)
        assert r.status_code == 307
        assert r.headers["location"] == "http://localhost:8000/"
        assert r.headers.get("permissions-policy") == "camera=(self)"

        health = client.get("/api/health")
        assert health.headers.get("permissions-policy") == "camera=(self)"
