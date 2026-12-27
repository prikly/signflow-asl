"""SignFlow FastAPI application — serves API endpoints and built frontend bundle."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.inference import ASLInferenceService
from backend.sentence_engine import polish_sentence

inference_service = ASLInferenceService()
ROOT_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIST = ROOT_DIR / "frontend" / "dist"


@asynccontextmanager
async def lifespan(app: FastAPI):
    inference_service.load()
    yield


app = FastAPI(
    title="SignFlow ASL-to-Sentence API",
    version="1.0.0",
    description="Real-time American Sign Language fingerspelling to English sentence API.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def camera_origin_middleware(request: Request, call_next):
    host = request.headers.get("host", "")
    # Browsers hide navigator.mediaDevices on http://0.0.0.0; redirect to localhost.
    if (
        request.method == "GET"
        and not request.url.path.startswith("/api/")
        and host.startswith("0.0.0.0")
    ):
        port_part = f":{host.split(':', 1)[1]}" if ":" in host else ""
        query = f"?{request.url.query}" if request.url.query else ""
        target = f"http://localhost{port_part}{request.url.path}{query}"
        resp = RedirectResponse(url=target, status_code=307)
        resp.headers["Permissions-Policy"] = "camera=(self)"
        return resp

    response = await call_next(request)
    response.headers.setdefault("Permissions-Policy", "camera=(self)")
    return response


class LandmarksRequest(BaseModel):
    landmarks: list[list[float]] = Field(..., description="21 hand landmarks as [x, y, z]")


class PolishRequest(BaseModel):
    words: list[str] = Field(default_factory=list)
    current_word: str = ""
    finalize: bool = False


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "model_loaded": inference_service.is_ready,
        "version": "1.0.0",
    }


@app.get("/api/model/info")
def model_info() -> dict:
    if not inference_service.metadata:
        raise HTTPException(status_code=404, detail="Model metadata not found.")
    return inference_service.metadata


@app.post("/api/predict/landmarks")
def predict_landmarks(req: LandmarksRequest) -> dict:
    try:
        return inference_service.predict_landmarks(req.landmarks)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/predict/image")
async def predict_image(file: UploadFile = File(...)) -> dict:
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty image upload.")
    try:
        return inference_service.predict_image_bytes(data)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image: {exc}") from exc


@app.post("/api/sentence/polish")
def sentence_polish(req: PolishRequest) -> dict:
    return polish_sentence(req.words, req.current_word, finalize=req.finalize)


# Serve production frontend build when available
if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")
    for sub in ("models", "ort", "mediapipe"):
        sub_dir = FRONTEND_DIST / sub
        if sub_dir.exists():
            app.mount(f"/{sub}", StaticFiles(directory=str(sub_dir)), name=sub)

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="Not found")
        target = FRONTEND_DIST / full_path
        if full_path and target.is_file():
            return FileResponse(str(target))
        index_file = FRONTEND_DIST / "index.html"
        if index_file.exists():
            return FileResponse(str(index_file))
        raise HTTPException(status_code=404, detail="Frontend build not found.")
