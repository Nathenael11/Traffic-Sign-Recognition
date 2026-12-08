import hashlib
import io
import json
import mimetypes
import os
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from onnx_detector import CLASS_NAMES, GTSDBDetector, TRAFFIC_LIGHT_START_ID

mimetypes.add_type("application/javascript", ".mjs")
mimetypes.add_type("application/wasm", ".wasm")
mimetypes.add_type("application/octet-stream", ".onnx")

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(PROJECT_DIR, "models")
MODEL_PATH = os.path.join(MODELS_DIR, "best.onnx")
METRICS_PATH = os.path.join(MODELS_DIR, "model_metrics.json")
FRONTEND_DIST_DIR = os.path.join(PROJECT_DIR, "frontend", "dist")

app = FastAPI(
    title="Traffic Sign & Traffic Light Live Scanner API",
    description="Lightweight real-time Traffic Sign & Traffic Light detection API built with YOLO26, FastAPI, and ONNX Runtime",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_cache_headers(request: Request, call_next):
    response = await call_next(request)
    path = request.url.path
    if path == "/" or path.endswith(".html"):
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    elif path.startswith("/models/") or path.startswith("/ort-wasm/") or path.startswith("/assets/"):
        response.headers["Cache-Control"] = "public, max-age=604800"
    return response

detector = GTSDBDetector(model_path=MODEL_PATH, metrics_path=METRICS_PATH)


def _compute_model_version(path: str) -> str:
    if not os.path.exists(path):
        return "0"
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()[:12]


MODEL_VERSION = _compute_model_version(MODEL_PATH)


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "Traffic Sign & Traffic Light Live Scanner API",
        "onnx_model_loaded": detector.session is not None,
        "nms_free": detector.nms_free,
        "output_shape": list(detector.output_shape) if detector.output_shape else None,
        "active_class_count": len(detector.active_classes),
        "target_class_count": len(CLASS_NAMES),
        "author": "Nathenael Ermias"
    }


@app.get("/api/info")
def get_model_info():
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            metrics_data = json.load(f)
    else:
        metrics_data = {
            "author": "Nathenael Ermias",
            "dataset": "StreetSignSet (63 Traffic Signs) + LISA & TLoNY Traffic Lights (4 States)",
            "model_architecture": "YOLO26s",
            "map50": 0.0,
            "map50_95": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "latency_ms": 18.5,
            "fps": 54.0,
            "onnx_exported": True,
            "class_count": len(CLASS_NAMES),
            "classes": CLASS_NAMES,
            "per_class_metrics": {}
        }

    metrics_data["model_url"] = "/models/best.onnx"
    metrics_data["model_version"] = MODEL_VERSION
    metrics_data["nms_free"] = detector.nms_free
    metrics_data["runtime_output_shape"] = list(detector.output_shape) if detector.output_shape else None
    metrics_data["active_classes"] = detector.active_classes
    metrics_data["supported_classes"] = CLASS_NAMES
    metrics_data["traffic_light_classes"] = CLASS_NAMES[TRAFFIC_LIGHT_START_ID:]
    return metrics_data


@app.post("/api/predict/frame")
async def predict_frame(
    file: UploadFile = File(...),
    confidence: float = Query(0.15, ge=0.05, le=0.95),
    include_image: bool = Query(False),
    view_scale: float = Query(1.0, ge=0.25, le=1.0),
):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Invalid frame type. Expected image/*.")

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        return detector.predict(
            image,
            conf_thresh=confidence,
            include_image=include_image,
            view_scale=view_scale,
        )
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Corrupted or unreadable video frame.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Frame inference error: {str(e)}")


# Expose /models so browser onnxruntime-web can download best.onnx directly for zero-upload local scanning
if os.path.exists(MODELS_DIR):
    app.mount("/models", StaticFiles(directory=MODELS_DIR), name="models")

# Mount static frontend build
if os.path.exists(FRONTEND_DIST_DIR):
    app.mount("/", StaticFiles(directory=FRONTEND_DIST_DIR, html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
