"""YOLO26n cat detection engine using Ultralytics."""

from __future__ import annotations

import logging
import shutil
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from config import (
    CAT_CLASS_ID,
    CONFIDENCE_THRESHOLD,
    IOU_THRESHOLD,
    MAX_CONFIDENCE_THRESHOLD,
    MIN_CONFIDENCE_THRESHOLD,
    MODEL_NAME,
    MODEL_PATH,
    MODELS_DIR,
)

logger = logging.getLogger(__name__)


class CatDetectorError(RuntimeError):
    """Raised when the YOLO model cannot be loaded or inference fails."""


class CatDetector:
    """Thread-safe wrapper around the pretrained Ultralytics YOLO26n model."""

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        model_name: str = MODEL_NAME,
        cat_class_id: int = CAT_CLASS_ID,
        default_confidence: float = CONFIDENCE_THRESHOLD,
        iou_threshold: float = IOU_THRESHOLD,
    ) -> None:
        self.model_path = Path(model_path)
        self.model_name = model_name
        self.cat_class_id = cat_class_id
        self.default_confidence = default_confidence
        self.iou_threshold = iou_threshold

        self._model = None
        self._device = "cpu"
        self._loaded = False
        self._load_error: str | None = None
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        """Return True if the YOLO model is loaded and ready for inference."""
        return self._loaded and self._model is not None

    @property
    def device(self) -> str:
        """Return the compute device currently used by the model."""
        return self._device

    @property
    def last_error(self) -> str | None:
        """Return a safe description of the last model loading error, if any."""
        return self._load_error

    def load_model(self) -> None:
        """Load the pretrained YOLO26n weights, downloading them automatically if absent."""
        with self._lock:
            if self._loaded and self._model is not None:
                return

            try:
                import torch
                from ultralytics import YOLO

                MODELS_DIR.mkdir(parents=True, exist_ok=True)
                self._device = "cuda" if torch.cuda.is_available() else "cpu"

                if self.model_path.exists():
                    logger.info("Loading local YOLO weights: %s", self.model_path.name)
                    model = YOLO(str(self.model_path))
                else:
                    logger.info(
                        "Weights '%s' not found locally; downloading automatically...",
                        self.model_name,
                    )
                    # Passing the target path lets Ultralytics place weights inside models/
                    model = YOLO(str(self.model_path))

                    # Fallback in case Ultralytics downloaded weights into the working directory
                    cwd_weights = Path.cwd() / self.model_name
                    if not self.model_path.exists() and cwd_weights.exists():
                        shutil.move(str(cwd_weights), str(self.model_path))

                # Validate that class ID 15 maps to "cat"
                names = getattr(model, "names", {})
                detected_label = str(names.get(self.cat_class_id, "")).lower()
                if detected_label and detected_label != "cat":
                    raise CatDetectorError(
                        f"Unexpected COCO class mapping for ID {self.cat_class_id}."
                    )

                self._model = model
                self._loaded = True
                self._load_error = None
                logger.info(
                    "YOLO model '%s' ready on device '%s'.",
                    self.model_name,
                    self._device,
                )
            except Exception as exc:
                self._model = None
                self._loaded = False
                self._load_error = (
                    "AI model could not be loaded. Check that dependencies are installed "
                    "and model weights are accessible."
                )
                logger.exception("Failed to initialize YOLO model: %s", exc)
                raise CatDetectorError(self._load_error) from exc

    def detect_cats(
        self,
        image_bgr: np.ndarray,
        confidence_threshold: float | None = None,
    ) -> dict[str, Any]:
        """Run YOLO inference on a BGR image and return cat-only detections."""
        if not self.is_loaded:
            self.load_model()

        threshold = (
            self.default_confidence
            if confidence_threshold is None
            else float(confidence_threshold)
        )
        threshold = max(MIN_CONFIDENCE_THRESHOLD, min(MAX_CONFIDENCE_THRESHOLD, threshold))

        height, width = image_bgr.shape[:2]
        start_time = time.perf_counter()

        try:
            with self._lock:
                results = self._model.predict(
                    source=image_bgr,
                    classes=[self.cat_class_id],
                    conf=threshold,
                    iou=self.iou_threshold,
                    device=self._device,
                    verbose=False,
                )
        except Exception as exc:
            logger.exception("YOLO inference error: %s", exc)
            raise CatDetectorError("Model inference failed while analysing the image.") from exc

        inference_time_ms = round((time.perf_counter() - start_time) * 1000.0, 2)

        detections: list[dict[str, Any]] = []
        if results:
            result = results[0]
            boxes = getattr(result, "boxes", None)
            if boxes is not None and len(boxes) > 0:
                for box in boxes:
                    cls_id = int(box.cls[0].item())
                    conf = float(box.conf[0].item())

                    # Strictly enforce cat-only filtering and threshold
                    if cls_id != self.cat_class_id or conf < threshold:
                        continue

                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    ix1 = max(0, min(width - 1, int(round(x1))))
                    iy1 = max(0, min(height - 1, int(round(y1))))
                    ix2 = max(0, min(width, int(round(x2))))
                    iy2 = max(0, min(height, int(round(y2))))

                    if ix2 <= ix1 or iy2 <= iy1:
                        continue

                    detections.append(
                        {
                            "class_id": self.cat_class_id,
                            "class_name": "cat",
                            "confidence": round(conf, 4),
                            "bounding_box": {
                                "x1": ix1,
                                "y1": iy1,
                                "x2": ix2,
                                "y2": iy2,
                            },
                        }
                    )

        # Sort highest confidence first
        detections.sort(key=lambda item: item["confidence"], reverse=True)

        total_cats = len(detections)
        cat_present = total_cats > 0
        confidences = [d["confidence"] for d in detections]
        max_confidence = round(max(confidences), 4) if confidences else 0.0
        average_confidence = (
            round(sum(confidences) / total_cats, 4) if cat_present else 0.0
        )

        return {
            "cat_present": cat_present,
            "total_cats": total_cats,
            "detections": detections,
            "max_confidence": max_confidence,
            "average_confidence": average_confidence,
            "confidence_threshold": round(threshold, 4),
            "inference_time_ms": inference_time_ms,
            "image_width": width,
            "image_height": height,
        }

    def get_status(self) -> dict[str, Any]:
        """Return safe diagnostic status metadata for the health endpoint."""
        return {
            "model_name": self.model_name,
            "target_class": "cat",
            "target_class_id": self.cat_class_id,
            "loaded": self.is_loaded,
            "device": self._device,
            "default_confidence_threshold": self.default_confidence,
            "weights_present": self.model_path.exists(),
            "error": self._load_error,
        }
