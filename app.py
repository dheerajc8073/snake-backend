from __future__ import annotations

import asyncio
import contextlib
import importlib
import io
import math
import os
import tempfile
import time
from typing import Annotated, Any

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image, UnidentifiedImageError

DEFAULT_MODEL_PATH = "snake_model.pt"
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


def _parse_confidence_threshold(raw: str | None) -> float:
    if raw is None or not raw.strip():
        return 0.40
    try:
        val = float(raw)
    except ValueError:
        return 0.40
    return val if math.isfinite(val) and 0.0 <= val <= 1.0 else 0.40


def _parse_max_upload_mb(raw: str | None) -> int:
    if raw is None or not raw.strip():
        return 25
    try:
        val = int(raw)
    except ValueError:
        return 25
    return max(1, val)


CONFIDENCE_THRESHOLD = _parse_confidence_threshold(os.getenv("CONFIDENCE_THRESHOLD"))
MAX_UPLOAD_MB = _parse_max_upload_mb(os.getenv("MAX_UPLOAD_MB"))

app = FastAPI(title="YOLOv8 Snake Detection API", version="1.0")


def _allowed_origins() -> list[str]:
    raw = os.getenv("ALLOWED_ORIGINS", "*").strip()
    if not raw or raw == "*":
        return ["*"]
    origins = [origin.strip() for origin in raw.split(",") if origin.strip()]
    return origins or ["*"]


_origins = _allowed_origins()
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_credentials=_origins != ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_model() -> Any:
    """Return a cached YOLO model instance, loading lazily on first use."""
    cached = getattr(app.state, "model", None)
    if cached is not None:
        return cached

    model_path = os.getenv("SNAKE_MODEL_PATH", DEFAULT_MODEL_PATH)
    if not os.path.isfile(model_path):
        raise RuntimeError(f"Model file not found: {model_path}")

    ultralytics = importlib.import_module("ultralytics")
    loaded = ultralytics.YOLO(model_path)
    app.state.model = loaded
    return loaded


def _gpu_available() -> bool:
    try:
        torch = importlib.import_module("torch")
        return bool(torch.cuda.is_available())
    except (ImportError, AttributeError, RuntimeError, OSError):
        return False


def _max_upload_bytes() -> int:
    return MAX_UPLOAD_MB * 1024 * 1024


@app.get("/")
def root():
    return {"message": "YOLOv8 Snake Detection API Running"}


def _extract_classes(active_model: Any) -> list[Any]:
    names = getattr(active_model, "names", None)
    if isinstance(names, dict):
        return list(names.values())
    if isinstance(names, (list, tuple, set)):
        return list(names)
    return []


def _resolve_class_label(names: Any, cls_id: int) -> str:
    if isinstance(names, dict):
        if cls_id in names:
            return str(names[cls_id])
        str_key = str(cls_id)
        if str_key in names:
            return str(names[str_key])
        return "snake"
    if isinstance(names, (list, tuple)) and 0 <= cls_id < len(names):
        return str(names[cls_id])
    return "snake"


@app.get("/health")
def health():
    try:
        active_model = get_model()
    except RuntimeError as exc:
        return JSONResponse(
            status_code=503,
            content={
                "status": "degraded",
                "ready": False,
                "classes": [],
                "error": str(exc),
            },
        )
    return {
        "status": "ok",
        "ready": True,
        "classes": _extract_classes(active_model),
    }


@app.get("/model/info")
def model_info():
    try:
        active_model = get_model()
    except RuntimeError as exc:
        return JSONResponse(status_code=503, content={"status": "degraded", "error": str(exc)})
    return {
        "name": "YOLOv8 Snake Detector",
        "version": "1.0",
        "classes": _extract_classes(active_model),
        "inputSize": 640,
        "gpu": _gpu_available(),
    }


def _validate_upload(file: UploadFile, *, prefix: str, allowed_exts: set[str], label: str) -> str:
    media_type = (file.content_type or "").split(";", 1)[0].strip().lower()
    if not media_type.startswith(prefix) or len(media_type) <= len(prefix):
        raise HTTPException(status_code=400, detail=f"Uploaded file must be a {label}")
    default_ext = ".jpg" if label == "image" else ".mp4"
    filename = (file.filename or "").strip()
    suffix = os.path.splitext(filename)[1].lower()
    if suffix and suffix not in allowed_exts:
        raise HTTPException(status_code=400, detail=f"Unsupported {label} extension: {suffix}")
    return suffix or default_ext


def _scalar(value: Any) -> float:
    return float(value.item()) if hasattr(value, "item") else float(value)


def run_detection(
    pil_image: Image.Image,
    active_model: Any | None = None,
    conf_threshold: float | None = None,
) -> dict[str, Any]:
    """Run YOLO inference on a PIL image and return frontend-compatible detections."""
    active_model = active_model or get_model()
    effective_conf = CONFIDENCE_THRESHOLD if conf_threshold is None else conf_threshold
    if (
        isinstance(effective_conf, bool)
        or not isinstance(effective_conf, (int, float))
        or not math.isfinite(effective_conf)
        or not (0.0 <= effective_conf <= 1.0)
    ):
        raise ValueError(f"conf_threshold must be between 0.0 and 1.0, got {effective_conf}")
    rgb_image = pil_image.convert("RGB")
    results = active_model(rgb_image, conf=effective_conf, verbose=False)

    detections = []
    snake_detected = False
    best_confidence = -1.0
    best_label = "No Snake"
    names = getattr(active_model, "names", {})

    for result in results or []:
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            continue
        for box in boxes:
            conf_attr = getattr(box, "conf", None)
            xyxy_attr = getattr(box, "xyxy", None)
            if conf_attr is None or xyxy_attr is None or len(conf_attr) == 0 or len(xyxy_attr) == 0:
                continue
            conf = _scalar(conf_attr[0])
            if not math.isfinite(conf) or conf < effective_conf:
                continue
            coords = xyxy_attr[0]
            raw_vals = coords.tolist() if hasattr(coords, "tolist") else coords
            if not isinstance(raw_vals, (list, tuple)) or len(raw_vals) < 4:
                continue
            scalar_vals = [_scalar(v) for v in raw_vals[:4]]
            if not all(math.isfinite(v) for v in scalar_vals):
                continue
            x1, y1, x2, y2 = scalar_vals
            x_min, x_max = sorted((x1, x2))
            y_min, y_max = sorted((y1, y2))

            cls_attr = getattr(box, "cls", None)
            cls_id = 0
            if cls_attr is not None and len(cls_attr) > 0:
                raw_cls = _scalar(cls_attr[0])
                if math.isfinite(raw_cls):
                    cls_id = int(raw_cls)
            label = _resolve_class_label(names, cls_id)

            detections.append(
                {
                    "label": label,
                    "confidence": round(conf, 4),
                    "x": round(x_min),
                    "y": round(y_min),
                    "width": round(x_max - x_min),
                    "height": round(y_max - y_min),
                }
            )
            if conf > best_confidence:
                best_confidence = conf
                best_label = label
                snake_detected = True

    reported_confidence = round(max(best_confidence, 0.0), 4)
    return {
        "detected": snake_detected,
        "confidence": reported_confidence,
        "label": best_label,
        "boxes": detections,
        "timestamp": int(time.time()),
    }


def _decode_image(contents: bytes) -> Image.Image:
    try:
        pil_image = Image.open(io.BytesIO(contents))
        pil_image.load()
        return pil_image
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Could not read image: {exc}") from exc


async def _read_bounded_upload(file: UploadFile, *, label: str) -> bytes:
    max_bytes = _max_upload_bytes()
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(min(1024 * 1024, max_bytes - total + 1))
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds maximum size of {MAX_UPLOAD_MB} MB",
            )
        chunks.append(chunk)
    contents = b"".join(chunks)
    if not contents:
        raise HTTPException(status_code=400, detail=f"Uploaded {label} is empty")
    return contents


@app.post("/detect/image")
async def detect_image(
    file: Annotated[UploadFile, File(...)],
    conf: float | None = Query(default=None, ge=0.0, le=1.0),
):
    if conf is not None and not math.isfinite(conf):
        raise HTTPException(status_code=400, detail="conf must be a finite number between 0.0 and 1.0")
    _validate_upload(file, prefix="image/", allowed_exts=ALLOWED_IMAGE_EXTENSIONS, label="image")
    contents = await _read_bounded_upload(file, label="image")

    pil_image = _decode_image(contents)
    try:
        return await asyncio.to_thread(run_detection, pil_image, conf_threshold=conf)
    except HTTPException:
        raise
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Detection failed: {exc}") from exc


def _process_video_file(
    tmp_path: str, active_model: Any, conf_threshold: float | None = None
) -> dict[str, Any]:
    cv2 = importlib.import_module("cv2")
    cap = cv2.VideoCapture(tmp_path)
    try:
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="Could not read uploaded video")

        raw_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        total_frames = int(raw_frames) if math.isfinite(raw_frames) and raw_frames > 0 else 0
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            fps = 30.0

        sample_count = min(10, max(1, total_frames))
        frame_indices = [
            int(i * total_frames / sample_count) for i in range(sample_count)
        ]

        detections = []
        overall_detected = False
        best_confidence = 0.0
        best_label = "No Snake"

        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret or frame is None or getattr(frame, "size", 1) == 0:
                continue

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_frame = Image.fromarray(frame_rgb)
            detection = run_detection(
                pil_frame, active_model=active_model, conf_threshold=conf_threshold
            )
            detections.append(
                {
                    "frame": idx,
                    "time": round(idx / fps, 2),
                    **detection,
                }
            )

            if detection["detected"]:
                overall_detected = True
                if detection["confidence"] > best_confidence:
                    best_confidence = detection["confidence"]
                    best_label = detection["label"]

        return {
            "detected": overall_detected,
            "confidence": best_confidence,
            "label": best_label,
            "framesAnalyzed": len(detections),
            "results": detections,
            "timestamp": int(time.time()),
        }
    finally:
        cap.release()


@app.post("/detect/video")
async def detect_video(
    file: Annotated[UploadFile, File(...)],
    conf: float | None = Query(default=None, ge=0.0, le=1.0),
):
    if conf is not None and not math.isfinite(conf):
        raise HTTPException(status_code=400, detail="conf must be a finite number between 0.0 and 1.0")
    suffix = _validate_upload(file, prefix="video/", allowed_exts=ALLOWED_VIDEO_EXTENSIONS, label="video")
    contents = await _read_bounded_upload(file, label="video")

    tmp_path = ""
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(contents)
            tmp_path = tmp.name

        active_model = get_model()
        return await asyncio.to_thread(_process_video_file, tmp_path, active_model, conf)
    except HTTPException:
        raise
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Video detection failed: {exc}") from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
        reload=os.getenv("RELOAD", "false").lower() == "true",
    )
