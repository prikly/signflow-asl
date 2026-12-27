# SignFlow — Real-Time ASL to Sentence Studio

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/prikly/signflow-asl/blob/main/notebooks/train_asl_colab.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-indigo.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](requirements.txt)
[![ONNX Runtime](https://img.shields.io/badge/ONNX-1.75%20MB%20%7C%200.04ms-emerald.svg)](models/asl_landmark_net.onnx)

A production-grade computer vision application that converts **American Sign Language (ASL)** hand signs into **Letters → Words → Sentences** in real time using your webcam. Built for speed, privacy, and ease of use: all live inference runs **100% locally in your browser** via MediaPipe Hand Landmarker + ONNX Runtime Web, backed by an optional FastAPI service and a 1-click **Google Colab GPU** training notebook.

---

## Highlights & Measured Performance

| Metric | Result |
| --- | --- |
| **Held-Out Test Accuracy (26 classes, A–Z)** | **95.69%** |
| **Top-3 Accuracy** | **97.91%** |
| **Macro F1 Score** | **95.65%** |
| **Mirrored Hand (Left + Right) Accuracy** | **95.93%** |
| **Real Webcam Data Accuracy (`sid220`)** | **97.17%** |
| **Photo Dataset Accuracy (`Marxulia`)** | **95.33%** |
| **Single-Frame Inference Latency (ONNX CPU)** | **0.041 ms** |
| **PyTorch ↔ ONNX Max Logit Diff** | `5.25e-06` (100% agreement) |
| **Cleaned Dataset Size** | **10,818** hand landmarks (357–473 / letter) |
| **Model Bundle Size** | **1,789 KB** (single-file ONNX, baked-in scaler) |

![SignFlow Confusion Matrix](reports/confusion_matrix.png)

---

## Key Features

- **Live Letter → Word → Sentence Pipeline**: Hold each ASL handshape steady to fill the stability ring and commit the letter. Lower your hand briefly for automatic word spacing.
- **Smart ASL-Aware Language Engine**: Prefix autocomplete, typo correction weighted by visually confusable ASL handshape pairs (`M/N`, `A/S/T`, `U/V/R`, `G/H`, `D/F`), contraction expansion (`IM → I'm`, `DONT → don't`), capitalization, and automatic `?` / `.` punctuation.
- **Zero-Camera Interactive Demo & Photo Upload**: Test all 26 letters immediately using real held-out test landmarks or upload any hand-sign image.
- **Text-to-Speech & Transcript History**: Built-in Web Speech TTS with optional Auto-Speak, one-click copy, and `.txt` transcript export.
- **Ambidextrous Hand Support**: Trained with online 3D Euler rotation, jitter, and horizontal mirroring — achieves **95.93%** accuracy on mirrored hands.
- **100% Self-Hosted Assets**: WASM runtimes (`@mediapipe/tasks-vision`, `onnxruntime-web`) and ONNX weights are bundled locally with zero CDN flakiness.
- **1-Click Google Colab GPU Retraining**: Use [`notebooks/train_asl_colab.ipynb`](notebooks/train_asl_colab.ipynb) to retrain on T4 GPU (with an optional hook for the 87k Kaggle ASL Alphabet dataset).

---

## Architecture

```mermaid
flowchart LR
    A[Webcam / Photo] --> B[MediaPipe Hand Landmarker<br/>21 3D landmarks]
    B --> C[88-Dim Feature Extractor<br/>63 norm coords + 15 joint cosines + 10 distances]
    C --> D[ASLResNetMLP ONNX<br/>Baked-in z-score + 3 ResBlocks]
    D --> E[EMA Smoothing + Motion Boost<br/>Dynamic J & Z]
    E --> F[Dwell-Hold & Auto-Space<br/>State Machine]
    F --> G[ASL-Aware Sentence Engine<br/>Spell-fix + Grammar + Punctuation]
    G --> H[UI Output & Speech TTS<br/>Letter → Word → Sentence]
```

---

## Quick Start

### 1. Clone & run (one command)
`./scripts/start.sh` automatically sets up Python `.venv`, installs any missing runtime/npm dependencies (skipping anything already satisfied), downloads MediaPipe's `hand_landmarker.task` if absent, builds the UI only when changed, and starts the server:
```bash
git clone https://github.com/prikly/signflow-asl.git
cd signflow-asl
./scripts/start.sh
```
Then open **http://localhost:8000** in your browser and click **Start Camera** (or **Try Demo (No Camera)**).

Optional flags:
- `./scripts/start.sh --setup-only` — prepare dependencies & build without starting the server.
- `./scripts/start.sh --full` — also install training & testing dependencies from `requirements.txt`.

### 2. Development mode (hot reload)
```bash
# Terminal 1 — FastAPI backend
.venv/bin/python -m uvicorn backend.main:app --reload --port 8000

# Terminal 2 — React + Vite frontend
cd frontend && npm run dev
```

### 3. Train / Retrain
- **Google Colab GPU (recommended for large datasets):** Open [`notebooks/train_asl_colab.ipynb`](notebooks/train_asl_colab.ipynb) in Colab, select **T4 GPU**, and run all cells.
- **Local (Apple Silicon MPS / CUDA / CPU):**
  ```bash
  make pipeline   # downloads datasets, extracts landmarks, cleans, trains, evaluates & verifies ONNX
  ```

### 4. Run Tests
```bash
make test
```

---

## Repository Structure

```
├── .github/workflows/ci.yml     # Automated pytest + frontend build CI
├── backend/                     # FastAPI API & ASL-aware sentence engine
│   ├── main.py
│   ├── inference.py
│   └── sentence_engine.py
├── frontend/                    # React + TypeScript + Tailwind live-camera studio
│   ├── scripts/copy-assets.mjs  # Copies WASM + ONNX assets for self-hosting
│   └── src/
│       ├── components/          # Header, CameraStage, TranscriptPanel, Modals
│       ├── ml/                  # features.ts, onnxPredictor.ts, handTracker.ts
│       └── nlp/                 # dictionary.ts, sentenceBuilder.ts
├── ml/                          # End-to-end dataset, training & evaluation pipeline
│   ├── download_data.py
│   ├── extract_and_clean.py
│   ├── features.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   └── verify_onnx.py
├── models/                      # Trained PyTorch checkpoint, ONNX graph & metadata
├── notebooks/
│   └── train_asl_colab.ipynb    # Self-contained Google Colab GPU training notebook
├── reports/                     # Confusion matrix plot & evaluation JSON
├── scripts/start.sh             # One-command production launcher
└── tests/                       # Feature, ONNX parity, NLP, and API test suite
```

---

## Datasets & Attribution

- **[`sid220/asl-now-fingerspelling`](https://huggingface.co/datasets/sid220/asl-now-fingerspelling)** — Real multi-participant MediaPipe webcam landmarks (MIT License).
- **[`Marxulia/asl_sign_languages_alphabets_v03`](https://huggingface.co/datasets/Marxulia/asl_sign_languages_alphabets_v03)** — 10,873 labeled ASL alphabet images across A–Z.
- **[Google MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)** — Official 21-point hand tracking model.

## License

Released under the [MIT License](LICENSE).
