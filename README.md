# SignFlow — Real-Time Conversational ASL to Natural English Studio

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/prikly/signflow-asl/blob/main/notebooks/train_asl_colab.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-indigo.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](requirements.txt)
[![ONNX Conversational](https://img.shields.io/badge/75%20Signs-93.4%25%20Top--1%20%7C%2098.2%25%20Top--3-cyan.svg)](models/asl_word_net.onnx)
[![ONNX A–Z](https://img.shields.io/badge/A–Z%20Fingerspell-95.7%25%20acc-emerald.svg)](models/asl_landmark_net.onnx)

A full-fledged computer vision product that translates **American Sign Language (ASL)** into **natural conversational English sentences** in real time using your webcam. SignFlow combines **multi-frame dynamic conversational sign recognition (75 everyday signs)** with **seamless A–Z fingerspelling** for names and custom words, plus an **ASL-gloss-to-natural-English grammar translator** — running **100% privately in your browser** via MediaPipe (Pose + Dual Hands) and ONNX Runtime Web, backed by a FastAPI API.

---

## Highlights & Measured Performance

### Conversational ASL Model (`ASLConversationNet` — 75 Signs)
| Metric | Result |
| --- | --- |
| **Held-Out Test Top-1 Accuracy (75 signs)** | **93.43%** |
| **Top-3 Accuracy** | **98.23%** |
| **Top-5 Accuracy** | **98.99%** |
| **Macro F1 Score** | **93.59%** |
| **Mirrored Signer (Left/Right) Accuracy** | **91.92%** (98.23% top-3) |
| **Sequence Inference Latency (ONNX CPU)** | **0.553 ms** |
| **PyTorch ↔ ONNX Max Logit Diff** | `3.34e-06` (`10/10` exact agreement) |
| **Dataset (`SorensenAI/asl-citizen-poses`)** | **2,634** cleaned clips (27–63 / sign, 0% download error) |
| **Model Size** | **5.38 MB** (single-file ONNX, baked-in scaler) |

### Fingerspelling Model (`ASLResNetMLP` — A–Z)
| Metric | Result |
| --- | --- |
| **Held-Out Test Accuracy (26 letters)** | **95.69%** |
| **Top-3 Accuracy** | **97.91%** |
| **Macro F1 Score** | **95.65%** |
| **Mirrored Hand Accuracy** | **95.93%** |
| **Single-Frame Inference Latency (ONNX CPU)** | **0.041 ms** |
| **Model Size** | **1.79 MB** (single-file ONNX, baked-in scaler) |

![SignFlow Conversational ASL Confusion Matrix](reports/word_confusion_matrix.png)

---

## Key Features

- **Seamless Conversational ASL (75 Everyday Signs)**: Tracks both hands + upper-body posture (`PoseLandmarker` + dual `HandLandmarker`) across sliding temporal windows to recognize full dynamic words and phrases across 6 categories:
  - *Greetings & Social*: `HELLO`, `BYE`, `THANK YOU`, `PLEASE`, `SORRY`, `WELCOME`, `YES`, `NO`, `FINE`, `MAYBE`, `NICE`, `MEET`
  - *Pronouns & People*: `ME`, `YOU`, `MY`, `WE`, `FRIEND`, `FAMILY`, `MOTHER`, `FATHER`, `DOCTOR`, `TEACHER`
  - *Questions*: `WHAT`, `WHERE`, `WHO`, `WHEN`, `WHY`, `HOW`
  - *Actions & Verbs*: `HELP`, `WANT`, `NEED`, `LIKE`, `LOVE`, `GO`, `COME`, `EAT`, `DRINK`, `SLEEP`, `WORK`, `WAIT`, `STOP`, `FINISH`, `KNOW`, `UNDERSTAND`, `SEE`, `GIVE`
  - *Places & Things*: `NAME`, `WATER`, `COFFEE`, `HOME`, `SCHOOL`, `HOSPITAL`, `BATHROOM`, `TIME`, `BOOK`, `PHONE`, `DEAF`, `SIGN`
  - *Feelings, States & Time*: `GOOD`, `BAD`, `HAPPY`, `SAD`, `TIRED`, `SICK`, `HUNGRY`, `NOT`, `MORE`, `AGAIN`, `MORNING`, `NIGHT`, `TODAY`, `TOMORROW`, `YESTERDAY`, `NOW`, `LATER`
- **ASL Gloss → Natural English Translator**: Converts ASL topic-comment gloss streams into fluent English sentences with copula insertion, pronoun case, negation, tense markers, articles, prepositions, and punctuation:
  - `HELLO HOW YOU` → *"Hello! How are you?"*
  - `HELLO MY NAME ALEX` (blended with A–Z fingerspelling!) → *"Hello! My name is Alex."*
  - `ME HUNGRY WANT EAT` → *"I am hungry and want to eat."*
  - `YESTERDAY ME GO SCHOOL` → *"Yesterday, I went to school."*
  - `WHERE BATHROOM` → *"Where is the bathroom?"*
  - `PLEASE HELP ME THANK YOU` → *"Please help me. Thank you!"*
- **Effortless Mode Blending (`Tab` or `+ Spell Name`)**: Drop into A–Z fingerspelling anytime for names or custom words and auto-return to Conversation mode seamlessly.
- **Interactive Zero-Camera Conversational Demo**: Click **Try Demo (No Camera)** to watch real held-out ASL Citizen test sequences run live through the ONNX model and translate into English sentences.
- **Searchable 75-Sign Guide & Simulator**: Browse signs by category and click any sign or letter to play a real test sample.
- **Speech TTS, Conversation History & `.txt` Export**: Auto-Speak toggle, replay, copy, and full transcript export.
- **100% Private & Self-Hosted**: All ONNX graphs, MediaPipe `.task` models, and WASM runtimes run locally in your browser.

---

## Architecture

```mermaid
flowchart LR
    A["Webcam (2 Hands + Upper Body)"] --> B["MediaPipe HandLandmarker (x2)<br/>+ PoseLandmarker Lite"]
    B --> C["298-Dim Aspect-Invariant<br/>Sequence Extractor (T=32)"]
    C --> D["ASLConversationNet ONNX<br/>Conv1D + 2-Layer Transformer"]
    D --> E["Sliding-Window Commit Gate<br/>+ Clickable Top-3 Chips"]
    F["Fingerspell Mode (A–Z)<br/>ASLResNetMLP ONNX"] --> E
    E --> G["Editable ASL Gloss Stream"]
    G --> H["ASL Gloss → Natural English<br/>Grammar & Tense Translator"]
    H --> I["Live English Sentence + TTS"]
```

---

## Quick Start

### One-command clone & run
`./scripts/start.sh` automatically creates `.venv`, installs missing Python/npm dependencies (skipping anything already satisfied), downloads `hand_landmarker.task` and `pose_landmarker_lite.task` once, builds the frontend only when changed, and starts the server at **http://localhost:8000**:

```bash
git clone https://github.com/prikly/signflow-asl.git
cd signflow-asl
./scripts/start.sh
```

Then open **http://localhost:8000** in your browser and click **Start Camera** (or **Try Demo (No Camera)**).

Optional flags:
- `./scripts/start.sh --setup-only` — install/verify dependencies & build without starting the server.
- `./scripts/start.sh --full` — also install training & testing dependencies from `requirements.txt`.

### Train / Retrain
- **Google Colab GPU:** Open [`notebooks/train_asl_colab.ipynb`](notebooks/train_asl_colab.ipynb) and select **T4 GPU**.
- **Local (MPS / CUDA / CPU):**
  ```bash
  .venv/bin/python -m ml.download_word_data
  .venv/bin/python -m ml.train_word
  .venv/bin/python -m ml.verify_word_onnx
  ```

### Run Tests
```bash
.venv/bin/pytest -v
```

---

## Repository Structure

```
├── .github/workflows/ci.yml       # Automated pytest + frontend build CI
├── backend/                       # FastAPI API, translator & sentence engine
│   ├── main.py
│   ├── inference.py
│   ├── translator.py
│   └── sentence_engine.py
├── frontend/                      # React + TypeScript + Tailwind live studio
│   ├── scripts/copy-assets.mjs    # Copies WASM + ONNX + .task assets locally
│   └── src/
│       ├── components/            # Header, CameraStage, TranscriptPanel, Modals
│       ├── ml/                    # wordFeatures.ts, wordOnnxPredictor.ts, handTracker.ts
│       └── nlp/                   # glossTranslator.ts, dictionary.ts, sentenceBuilder.ts
├── ml/                            # Dual-model dataset, training & verification pipelines
│   ├── word_config.py             # 75-sign vocabulary & upper-body pose schema
│   ├── download_word_data.py      # Concurrent .pose v0.20 downloader/parser
│   ├── word_features.py           # 298-dim aspect-invariant sequence features
│   ├── word_model.py              # ASLConversationNet (Conv1D + Transformer)
│   ├── train_word.py              # Augmented MPS/CUDA training + ONNX export
│   ├── verify_word_onnx.py        # PyTorch <-> ONNX parity & latency benchmark
│   └── ...                        # A–Z fingerspelling pipeline
├── models/                        # Single-file ONNX models, metadata & demo clips
├── notebooks/
│   └── train_asl_colab.ipynb      # 1-click Colab GPU training (A–Z + 75-sign)
├── reports/                       # Confusion matrices & evaluation summaries
├── scripts/start.sh               # Idempotent one-command setup & launcher
└── tests/                         # Feature, ONNX parity, translator & API tests
```

---

## Datasets & Attribution

- **[`SorensenAI/asl-citizen-poses`](https://huggingface.co/datasets/SorensenAI/asl-citizen-poses)** — MediaPipe Holistic `.pose` sequences from ASL Citizen (Microsoft Research).
- **[`sid220/asl-now-fingerspelling`](https://huggingface.co/datasets/sid220/asl-now-fingerspelling)** — Multi-participant MediaPipe webcam landmarks (MIT License).
- **[`Marxulia/asl_sign_languages_alphabets_v03`](https://huggingface.co/datasets/Marxulia/asl_sign_languages_alphabets_v03)** — Labeled A–Z ASL alphabet images.
- **[Google MediaPipe Hand & Pose Landmarkers](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker)** — Official real-time tracking models.

## License

Released under the [MIT License](LICENSE).
