#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

SETUP_ONLY=false
FULL_INSTALL=false
for arg in "$@"; do
  case "$arg" in
    --setup-only) SETUP_ONLY=true ;;
    --full) FULL_INSTALL=true ;;
    -h|--help)
      echo "Usage: ./scripts/start.sh [--setup-only] [--full]"
      echo "  --setup-only  Install/verify dependencies and build frontend without starting server"
      echo "  --full        Install full training/testing dependencies (requirements.txt)"
      exit 0
      ;;
    *)
      echo "Unknown option: $arg (use --help for usage)"
      exit 1
      ;;
  esac
done

sha256_file() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  else
    shasum -a 256 "$1" | awk '{print $1}'
  fi
}

sha256_stdin() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum | awk '{print $1}'
  else
    shasum -a 256 | awk '{print $1}'
  fi
}

find_python() {
  local candidates=("python3.11" "python3.12" "python3.10" "python3.13" "/opt/homebrew/bin/python3.11" "/usr/local/bin/python3.11" "python3")
  for cmd in "${candidates[@]}"; do
    if command -v "$cmd" >/dev/null 2>&1; then
      if "$cmd" -c "import sys; raise SystemExit(0 if (3,10) <= sys.version_info[:2] <= (3,13) else 1)" >/dev/null 2>&1; then
        command -v "$cmd"
        return 0
      fi
    fi
  done
  return 1
}

# 1. Verify system tools
if ! command -v node >/dev/null 2>&1 || ! command -v npm >/dev/null 2>&1; then
  echo "[error] Node.js and npm are required. Install Node 18+ from https://nodejs.org/ and re-run."
  exit 1
fi

VENV_DIR="$ROOT_DIR/.venv"
VENV_PY="$VENV_DIR/bin/python"
if [ -x "$VENV_PY" ]; then
  echo "[skip] Python virtual environment already exists (.venv)"
else
  BASE_PY="$(find_python || true)"
  if [ -z "$BASE_PY" ]; then
    echo "[error] Python 3.10-3.13 is required (MediaPipe/ONNX wheels are not yet available for Python 3.14+)."
    echo "        Install with: brew install python@3.11"
    exit 1
  fi
  echo "[setup] Creating virtual environment with $BASE_PY..."
  "$BASE_PY" -m venv "$VENV_DIR"
fi

# 2. Idempotent Python dependencies
if [ "$FULL_INSTALL" = true ]; then
  REQ_FILE="$ROOT_DIR/requirements.txt"
  STAMP_FILE="$VENV_DIR/.deps-full.sha256"
  CHECK_IMPORTS="import fastapi, uvicorn, multipart, pydantic, numpy, PIL, mediapipe, onnxruntime, torch, sklearn, pytest"
else
  REQ_FILE="$ROOT_DIR/requirements-runtime.txt"
  STAMP_FILE="$VENV_DIR/.deps.sha256"
  CHECK_IMPORTS="import fastapi, uvicorn, multipart, pydantic, numpy, PIL, mediapipe, onnxruntime"
fi

REQ_HASH="$(sha256_file "$REQ_FILE")"
INSTALLED_HASH=""
if [ -f "$STAMP_FILE" ]; then
  INSTALLED_HASH="$(cat "$STAMP_FILE")"
fi

if [ "$REQ_HASH" = "$INSTALLED_HASH" ]; then
  echo "[skip] Python dependencies already satisfied ($(basename "$REQ_FILE"))"
elif "$VENV_PY" -c "$CHECK_IMPORTS" >/dev/null 2>&1; then
  echo "$REQ_HASH" > "$STAMP_FILE"
  echo "[skip] Python dependencies already satisfied (verified imports)"
else
  echo "[setup] Installing Python dependencies from $(basename "$REQ_FILE")..."
  "$VENV_PY" -m pip install --upgrade pip >/dev/null
  "$VENV_PY" -m pip install -r "$REQ_FILE"
  echo "$REQ_HASH" > "$STAMP_FILE"
  echo "[ok] Python dependencies installed"
fi

# 3. Idempotent MediaPipe hand_landmarker.task & pose_landmarker_lite.task downloads
MP_MODEL="$ROOT_DIR/models/hand_landmarker.task"
MP_URL="https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
if [ -f "$MP_MODEL" ] && [ "$(wc -c < "$MP_MODEL")" -gt 1000000 ]; then
  echo "[skip] MediaPipe hand_landmarker.task already present"
else
  mkdir -p "$ROOT_DIR/models"
  echo "[setup] Downloading MediaPipe hand_landmarker.task (~7.5 MB)..."
  "$VENV_PY" -c "import urllib.request; urllib.request.urlretrieve('$MP_URL', '$MP_MODEL')"
  echo "[ok] Downloaded models/hand_landmarker.task"
fi

POSE_MODEL="$ROOT_DIR/models/pose_landmarker_lite.task"
POSE_URL="https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
if [ -f "$POSE_MODEL" ] && [ "$(wc -c < "$POSE_MODEL")" -gt 1000000 ]; then
  echo "[skip] MediaPipe pose_landmarker_lite.task already present"
else
  mkdir -p "$ROOT_DIR/models"
  echo "[setup] Downloading MediaPipe pose_landmarker_lite.task (~5.8 MB)..."
  "$VENV_PY" -c "import urllib.request; urllib.request.urlretrieve('$POSE_URL', '$POSE_MODEL')"
  echo "[ok] Downloaded models/pose_landmarker_lite.task"
fi

# 4. Idempotent Frontend npm dependencies
FE_DIR="$ROOT_DIR/frontend"
if [ -f "$FE_DIR/package-lock.json" ]; then
  FE_REQ_HASH="$(sha256_file "$FE_DIR/package-lock.json")"
else
  FE_REQ_HASH="$(sha256_file "$FE_DIR/package.json")"
fi
FE_STAMP="$FE_DIR/node_modules/.deps.sha256"
FE_INSTALLED_HASH=""
if [ -f "$FE_STAMP" ]; then
  FE_INSTALLED_HASH="$(cat "$FE_STAMP")"
fi

if [ -d "$FE_DIR/node_modules" ] && [ "$FE_REQ_HASH" = "$FE_INSTALLED_HASH" ]; then
  echo "[skip] Frontend npm packages already satisfied"
elif [ -d "$FE_DIR/node_modules/vite" ] && [ -d "$FE_DIR/node_modules/onnxruntime-web" ] && [ -d "$FE_DIR/node_modules/@mediapipe/tasks-vision" ]; then
  echo "$FE_REQ_HASH" > "$FE_STAMP"
  echo "[skip] Frontend npm packages already satisfied (verified node_modules)"
else
  echo "[setup] Installing frontend npm dependencies..."
  if [ -f "$FE_DIR/package-lock.json" ]; then
    (cd "$FE_DIR" && npm ci --ignore-scripts)
  else
    (cd "$FE_DIR" && npm install --ignore-scripts)
  fi
  echo "$FE_REQ_HASH" > "$FE_STAMP"
  echo "[ok] Frontend dependencies installed"
fi

# 5. Idempotent Frontend production build
compute_build_hash() {
  {
    find "$FE_DIR/src" -type f | sort | while read -r f; do
      echo "$f $(sha256_file "$f")"
    done
    for f in \
      "$FE_DIR/index.html" \
      "$FE_DIR/package.json" \
      "$FE_DIR/vite.config.ts" \
      "$FE_DIR/scripts/copy-assets.mjs" \
      "$ROOT_DIR/models/asl_landmark_net.onnx" \
      "$ROOT_DIR/models/model_metadata.json" \
      "$ROOT_DIR/models/hand_landmarker.task" \
      "$ROOT_DIR/models/asl_word_net.onnx" \
      "$ROOT_DIR/models/word_model_metadata.json" \
      "$ROOT_DIR/models/demo_word_sequences.json" \
      "$ROOT_DIR/models/pose_landmarker_lite.task"
    do
      if [ -f "$f" ]; then
        echo "$f $(sha256_file "$f")"
      fi
    done
  } | sha256_stdin
}

BUILD_HASH="$(compute_build_hash)"
BUILD_STAMP="$FE_DIR/dist/.build.sha256"
CURRENT_BUILD_HASH=""
if [ -f "$BUILD_STAMP" ]; then
  CURRENT_BUILD_HASH="$(cat "$BUILD_STAMP")"
fi

if [ "$BUILD_HASH" = "$CURRENT_BUILD_HASH" ] \
  && [ -f "$FE_DIR/dist/index.html" ] \
  && [ -f "$FE_DIR/dist/models/asl_landmark_net.onnx" ] \
  && [ -f "$FE_DIR/dist/models/hand_landmarker.task" ] \
  && [ -f "$FE_DIR/dist/models/asl_word_net.onnx" ] \
  && [ -f "$FE_DIR/dist/models/pose_landmarker_lite.task" ] \
  && [ -f "$FE_DIR/dist/models/demo_word_sequences.json" ] \
  && [ -d "$FE_DIR/dist/ort" ]; then
  echo "[skip] Frontend production bundle already up to date"
else
  echo "[setup] Building frontend production bundle..."
  (cd "$FE_DIR" && npm run build)
  echo "$BUILD_HASH" > "$BUILD_STAMP"
  echo "[ok] Frontend build ready"
fi

if [ "$SETUP_ONLY" = true ]; then
  echo "[done] All dependencies and build artifacts are ready."
  exit 0
fi

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
echo ""
echo "Starting SignFlow at http://localhost:${PORT} (listening on ${HOST}:${PORT})"
echo "Open http://localhost:${PORT} in your browser to allow camera access."
exec "$VENV_PY" -m uvicorn backend.main:app --host "$HOST" --port "$PORT"
