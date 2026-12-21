"""FastAPI backend for the AI-Powered Cat Detection System."""

from __future__ import annotations

import logging
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from config import (
    ALLOWED_ORIGINS,
    APP_TITLE,
    APP_VERSION,
    CONFIDENCE_THRESHOLD,
    DEFAULT_HISTORY_LIMIT,
    FRONTEND_DIR,
    MAX_CONFIDENCE_THRESHOLD,
    MAX_HISTORY_LIMIT,
    MAX_UPLOAD_SIZE_BYTES,
    MAX_UPLOAD_SIZE_MB,
    MIN_CONFIDENCE_THRESHOLD,
    UPLOADS_DIR,
)
from database import (
    delete_history_entry,
    get_history,
    get_history_by_id,
    init_db,
    save_history_entry,
)
from detector import CatDetector, CatDetectorError
from image_processing import (
    ImageValidationError,
    cleanup_temp_file,
    draw_cat_detections,
    sanitize_filename,
    save_result_image,
    validate_and_decode_image,
    validate_result_filename,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("cat_detection_api")

detector = CatDetector()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize SQLite storage and preload the YOLO26n model at startup."""
    init_db()
    logger.info("SQLite detection history database initialized.")
    try:
        detector.load_model()
    except CatDetectorError:
        logger.warning(
            "Model could not be preloaded at startup; /health will report degraded status."
        )
    yield


app = FastAPI(
    title=APP_TITLE,
    version=APP_VERSION,
    description=(
        "REST API for detecting cats in uploaded images using Ultralytics YOLO26n "
        "(COCO class ID 15), OpenCV, and SQLite detection history."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Accept"],
)

# Mount frontend assets for convenient single-server hosting at /app
if FRONTEND_DIR.exists():
    app.mount("/app", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")


class HistoryCreateRequest(BaseModel):
    """Payload accepted by POST /history."""

    image_name: str = Field(..., min_length=1, max_length=200)
    cat_present: bool
    total_cats: int = Field(..., ge=0, le=500)
    confidence_scores: list[float] = Field(default_factory=list, max_length=500)
    processed_image: str | None = Field(default=None, max_length=150)
    confidence_threshold: float = Field(
        default=CONFIDENCE_THRESHOLD,
        ge=MIN_CONFIDENCE_THRESHOLD,
        le=MAX_CONFIDENCE_THRESHOLD,
    )
    detection_result: str | None = Field(default=None, max_length=50)
    timestamp: str | None = Field(default=None, max_length=64)


@app.exception_handler(Exception)
async def global_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
    """Prevent leaking internal stack traces or server paths in unexpected errors."""
    logger.exception("Unhandled server exception: %s", exc)
    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "error": "An unexpected server error occurred. Please try again.",
        },
    )


async def _read_upload_with_limit(upload: UploadFile, max_bytes: int) -> bytes:
    """Read an uploaded file in chunks while enforcing a strict maximum size."""
    chunks: list[bytes] = []
    total_read = 0
    chunk_size = 1024 * 1024  # 1 MB chunks

    while True:
        chunk = await upload.read(chunk_size)
        if not chunk:
            break
        total_read += len(chunk)
        if total_read > max_bytes:
            raise ImageValidationError(
                f"Image exceeds the maximum allowed size of {MAX_UPLOAD_SIZE_MB} MB."
            )
        chunks.append(chunk)

    return b"".join(chunks)


@app.get("/")
def root_status() -> dict[str, Any]:
    """Check backend status."""
    return {
        "success": True,
        "status": "online",
        "service": APP_TITLE,
        "version": APP_VERSION,
        "model_loaded": detector.is_loaded,
        "ui_url": "/app/",
        "docs_url": "/docs",
    }


@app.get("/health")
def health_check(response: Response) -> dict[str, Any]:
    """Check application and AI model health status."""
    model_status = detector.get_status()
    overall = "healthy" if model_status["loaded"] else "degraded"
    response.status_code = 200 if model_status["loaded"] else 503
    return {
        "success": model_status["loaded"],
        "status": overall,
        "application": APP_TITLE,
        "version": APP_VERSION,
        "model": model_status,
        "database": "ready",
        "limits": {
            "max_upload_size_mb": MAX_UPLOAD_SIZE_MB,
            "allowed_formats": ["jpg", "jpeg", "png"],
            "min_confidence": MIN_CONFIDENCE_THRESHOLD,
            "max_confidence": MAX_CONFIDENCE_THRESHOLD,
        },
    }


@app.post("/detect")
async def detect_cat(
    file: UploadFile = File(..., description="Image file (JPG, JPEG, or PNG)."),
    confidence: float | None = Form(
        default=None,
        description="Optional confidence threshold between 0.05 and 0.95.",
    ),
) -> dict[str, Any]:
    """Analyze an uploaded image with YOLO26n and return cat-only detection results."""
    if confidence is not None:
        if confidence < MIN_CONFIDENCE_THRESHOLD or confidence > MAX_CONFIDENCE_THRESHOLD:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Confidence threshold must be between "
                    f"{MIN_CONFIDENCE_THRESHOLD} and {MAX_CONFIDENCE_THRESHOLD}."
                ),
            )

    temp_upload_path: Path | None = None
    try:
        file_bytes = await _read_upload_with_limit(file, MAX_UPLOAD_SIZE_BYTES)
        image_bgr, safe_original_name, out_ext = validate_and_decode_image(
            data=file_bytes,
            filename=file.filename,
            content_type=file.content_type,
        )

        # Write a temporary staging file in uploads/ and guarantee cleanup afterwards
        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        temp_upload_path = UPLOADS_DIR / f"tmp_{uuid.uuid4().hex}{out_ext}"
        temp_upload_path.write_bytes(file_bytes)

        detection_data = detector.detect_cats(
            image_bgr=image_bgr,
            confidence_threshold=confidence,
        )

        cat_present = detection_data["cat_present"]
        total_cats = detection_data["total_cats"]
        detections = detection_data["detections"]
        max_conf_pct = detection_data["max_confidence"] * 100.0
        threshold_pct = detection_data["confidence_threshold"] * 100.0

        if cat_present:
            annotated_image = draw_cat_detections(image_bgr, detections)
            processed_filename = save_result_image(
                annotated_image, prefix="detected", ext=out_ext
            )
            status_label = "CAT DETECTED"
            noun = "cat" if total_cats == 1 else "cats"
            message = (
                f"{total_cats} {noun} detected above the {threshold_pct:.0f}% confidence threshold "
                f"(highest confidence: {max_conf_pct:.1f}%)."
            )
        else:
            # Save the clean unmodified image so side-by-side and history previews work
            processed_filename = save_result_image(
                image_bgr, prefix="original", ext=out_ext
            )
            status_label = "NO CAT DETECTED"
            message = (
                f"No cat was detected above the {threshold_pct:.0f}% confidence threshold. "
                "Note: Automated detection cannot guarantee a cat is absent—poor lighting, "
                "occlusion, unusual poses, blur, or very small subjects may prevent detection."
            )

        return {
            "success": True,
            "cat_present": cat_present,
            "total_cats": total_cats,
            "status": status_label,
            "message": message,
            "max_confidence": detection_data["max_confidence"],
            "average_confidence": detection_data["average_confidence"],
            "confidence_threshold": detection_data["confidence_threshold"],
            "inference_time_ms": detection_data["inference_time_ms"],
            "image_width": detection_data["image_width"],
            "image_height": detection_data["image_height"],
            "detections": detections,
            "original_image": safe_original_name,
            "processed_image": processed_filename,
        }
    except ImageValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except CatDetectorError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    finally:
        await file.close()
        cleanup_temp_file(temp_upload_path)


@app.get("/results/{filename}")
def get_result_image(filename: str) -> FileResponse:
    """Return a processed image stored in the results directory."""
    try:
        file_path = validate_result_filename(filename)
    except ImageValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not file_path.exists() or not file_path.is_file():
        raise HTTPException(status_code=404, detail="Requested result image was not found.")

    media_type = "image/png" if file_path.suffix.lower() == ".png" else "image/jpeg"
    return FileResponse(path=str(file_path), media_type=media_type, filename=filename)


@app.post("/history", status_code=201)
def create_history_record(payload: HistoryCreateRequest) -> dict[str, Any]:
    """Save a detection result entry in SQLite."""
    safe_name = sanitize_filename(payload.image_name)

    safe_processed: str | None = None
    if payload.processed_image:
        try:
            validate_result_filename(payload.processed_image)
            safe_processed = payload.processed_image
        except ImageValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    expected_result = "CAT DETECTED" if payload.cat_present else "NO CAT DETECTED"
    entry = save_history_entry(
        image_name=safe_name,
        cat_present=payload.cat_present,
        total_cats=payload.total_cats,
        confidence_scores=payload.confidence_scores,
        processed_image=safe_processed,
        confidence_threshold=payload.confidence_threshold,
        detection_result=expected_result,
        timestamp=payload.timestamp,
    )
    return {"success": True, "entry": entry}


@app.get("/history")
def list_history_records(
    limit: int = Query(default=DEFAULT_HISTORY_LIMIT, ge=1, le=MAX_HISTORY_LIMIT),
) -> dict[str, Any]:
    """Retrieve detection history from SQLite."""
    entries = get_history(limit=limit)
    return {
        "success": True,
        "count": len(entries),
        "history": entries,
    }


@app.get("/history/{record_id}")
def get_history_record(record_id: int) -> dict[str, Any]:
    """Retrieve a single detection history entry."""
    entry = get_history_by_id(record_id)
    if not entry:
        raise HTTPException(status_code=404, detail="History record not found.")
    return {"success": True, "entry": entry}


@app.delete("/history/{record_id}")
def remove_history_record(record_id: int) -> dict[str, Any]:
    """Delete a detection history entry and its associated result file if present."""
    deleted = delete_history_entry(record_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="History record not found.")

    processed_name = deleted.get("processed_image")
    if processed_name:
        try:
            result_path = validate_result_filename(processed_name)
            cleanup_temp_file(result_path)
        except ImageValidationError:
            pass

    return {"success": True, "deleted_id": record_id}
