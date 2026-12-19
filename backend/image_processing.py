"""Image validation, decoding, bounding-box annotation, and safe file helpers."""

from __future__ import annotations

import io
import re
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from config import (
    ALLOWED_EXTENSIONS,
    ALLOWED_MIME_TYPES,
    MAX_IMAGE_DIMENSION,
    MAX_IMAGE_PIXELS,
    MAX_UPLOAD_SIZE_BYTES,
    MAX_UPLOAD_SIZE_MB,
    RESULTS_DIR,
)

# Guard Pillow against decompression bombs
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
_pillow_image_open = Image.open

# Allow only safe filenames when serving results (no traversal or separators)
SAFE_RESULT_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,120}\.(jpg|jpeg|png)$")


class ImageValidationError(ValueError):
    """Raised when an uploaded image fails security or format validation."""


def sanitize_filename(filename: str | None) -> str:
    """Strip directory components and unsafe characters from an uploaded filename."""
    if not filename:
        return "uploaded_image.jpg"

    # Keep only the final filename component across POSIX and Windows paths
    basename = filename.replace("\\", "/").split("/")[-1].strip()
    if not basename:
        return "uploaded_image.jpg"

    stem = Path(basename).stem
    ext = Path(basename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        ext = ".jpg"

    clean_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-")
    if not clean_stem:
        clean_stem = "uploaded_image"
    clean_stem = clean_stem[:80]

    return f"{clean_stem}{ext}"


def validate_result_filename(filename: str) -> Path:
    """Validate a requested result filename and return its resolved path inside RESULTS_DIR."""
    if not filename or not SAFE_RESULT_FILENAME_RE.match(filename):
        raise ImageValidationError("Invalid result image filename.")

    results_root = RESULTS_DIR.resolve()
    target_path = (results_root / filename).resolve()

    if target_path.parent != results_root:
        raise ImageValidationError("Invalid result image path.")

    return target_path


def validate_and_decode_image(
    data: bytes,
    filename: str | None,
    content_type: str | None,
) -> tuple[np.ndarray, str, str]:
    """Validate uploaded bytes and decode them into an upright OpenCV BGR image.

    Returns:
        (bgr_image, safe_original_filename, output_extension)
    """
    if not data:
        raise ImageValidationError("The uploaded file is empty.")

    if len(data) > MAX_UPLOAD_SIZE_BYTES:
        raise ImageValidationError(
            f"Image exceeds the maximum allowed size of {MAX_UPLOAD_SIZE_MB} MB."
        )

    raw_name = (filename or "").replace("\\", "/").split("/")[-1].strip()
    ext = Path(raw_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ImageValidationError(
            "Unsupported image format. Please upload a JPG, JPEG, or PNG file."
        )

    if content_type:
        mime = content_type.split(";")[0].strip().lower()
        if mime and mime not in ALLOWED_MIME_TYPES:
            raise ImageValidationError(
                "Unsupported file MIME type. Only JPG, JPEG, and PNG images are allowed."
            )

    # First pass: verify integrity and real image header via Pillow
    try:
        with _pillow_image_open(io.BytesIO(data)) as verify_img:
            actual_format = (verify_img.format or "").upper()
            if actual_format not in {"JPEG", "PNG"}:
                raise ImageValidationError(
                    "File content does not match a valid JPG or PNG image."
                )
            width, height = verify_img.size
            if width <= 0 or height <= 0:
                raise ImageValidationError("Image has invalid dimensions.")
            if width > MAX_IMAGE_DIMENSION or height > MAX_IMAGE_DIMENSION:
                raise ImageValidationError(
                    f"Image dimensions exceed the maximum allowed limit ({MAX_IMAGE_DIMENSION}x{MAX_IMAGE_DIMENSION} px)."
                )
            if width * height > MAX_IMAGE_PIXELS:
                raise ImageValidationError("Image resolution is too large to process safely.")
            verify_img.verify()
    except ImageValidationError:
        raise
    except Image.DecompressionBombError as exc:
        raise ImageValidationError("Image resolution is too large to process safely.") from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ImageValidationError(
            "The uploaded image appears to be corrupted or unreadable."
        ) from exc

    # Second pass: fully decode pixels, apply EXIF orientation, and convert to BGR
    try:
        with _pillow_image_open(io.BytesIO(data)) as img:
            img = ImageOps.exif_transpose(img)
            if img.mode == "RGBA" or (img.mode == "P" and "transparency" in img.info):
                # Composite transparency cleanly onto a white background
                rgba = img.convert("RGBA")
                background = Image.new("RGB", rgba.size, (255, 255, 255))
                background.paste(rgba, mask=rgba.split()[3])
                rgb_img = background
            else:
                rgb_img = img.convert("RGB")
            rgb_array = np.asarray(rgb_img, dtype=np.uint8)
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ImageValidationError(
            "Failed to decode image pixels. The file may be corrupted or truncated."
        ) from exc

    if rgb_array.size == 0 or rgb_array.ndim != 3:
        raise ImageValidationError("Decoded image data is empty or invalid.")

    bgr_image = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
    safe_name = sanitize_filename(raw_name)
    out_ext = ".png" if actual_format == "PNG" else ".jpg"
    return bgr_image, safe_name, out_ext


def draw_cat_detections(
    image_bgr: np.ndarray,
    detections: list[dict[str, Any]],
) -> np.ndarray:
    """Draw clean, resolution-aware bounding boxes and confidence labels for detected cats."""
    annotated = image_bgr.copy()
    height, width = annotated.shape[:2]
    scale_base = max(width, height)

    # Adaptive visual sizing so boxes remain legible across thumbnails and 4K images
    box_thickness = max(2, int(round(scale_base / 320)))
    corner_len = max(14, int(round(scale_base / 35)))
    font_scale = max(0.5, min(1.3, scale_base / 1200))
    text_thickness = max(1, int(round(font_scale * 2.0)))

    # Palette in BGR matching the dashboard's blue/purple gradient aesthetic
    primary_color = (235, 99, 37)     # Royal Blue (#2563eb)
    accent_color = (237, 58, 124)     # Vivid Purple (#7c3aed)
    label_text_color = (255, 255, 255)

    for idx, det in enumerate(detections, start=1):
        bbox = det["bounding_box"]
        x1 = max(0, min(width - 1, int(bbox["x1"])))
        y1 = max(0, min(height - 1, int(bbox["y1"])))
        x2 = max(0, min(width - 1, int(bbox["x2"])))
        y2 = max(0, min(height - 1, int(bbox["y2"])))
        confidence = float(det["confidence"])

        if x2 <= x1 or y2 <= y1:
            continue

        # Subtle translucent tinted overlay inside the detected box
        overlay = annotated.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), primary_color, -1)
        cv2.addWeighted(overlay, 0.08, annotated, 0.92, 0, annotated)

        # Main bounding box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), primary_color, box_thickness, cv2.LINE_AA)

        # Highlighted corner brackets
        cl = min(corner_len, (x2 - x1) // 3, (y2 - y1) // 3)
        if cl >= 6:
            ct = box_thickness + 2
            # Top-left
            cv2.line(annotated, (x1, y1), (x1 + cl, y1), accent_color, ct, cv2.LINE_AA)
            cv2.line(annotated, (x1, y1), (x1, y1 + cl), accent_color, ct, cv2.LINE_AA)
            # Top-right
            cv2.line(annotated, (x2, y1), (x2 - cl, y1), accent_color, ct, cv2.LINE_AA)
            cv2.line(annotated, (x2, y1), (x2, y1 + cl), accent_color, ct, cv2.LINE_AA)
            # Bottom-left
            cv2.line(annotated, (x1, y2), (x1 + cl, y2), accent_color, ct, cv2.LINE_AA)
            cv2.line(annotated, (x1, y2), (x1, y2 - cl), accent_color, ct, cv2.LINE_AA)
            # Bottom-right
            cv2.line(annotated, (x2, y2), (x2 - cl, y2), accent_color, ct, cv2.LINE_AA)
            cv2.line(annotated, (x2, y2), (x2, y2 - cl), accent_color, ct, cv2.LINE_AA)

        # Label badge
        label = f"Cat #{idx}  {confidence * 100:.1f}%"
        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_thickness
        )
        pad_x = max(8, int(round(font_scale * 12)))
        pad_y = max(6, int(round(font_scale * 9)))
        badge_h = text_h + baseline + pad_y * 2
        badge_w = text_w + pad_x * 2

        badge_x1 = x1
        badge_x2 = min(width, badge_x1 + badge_w)
        if badge_x2 - badge_x1 < badge_w:
            badge_x1 = max(0, width - badge_w)
            badge_x2 = width

        # Place above the box when space allows, otherwise neatly inside the top edge
        if y1 - badge_h >= 0:
            badge_y1 = y1 - badge_h
            badge_y2 = y1
        else:
            badge_y1 = y1
            badge_y2 = min(height, y1 + badge_h)

        # Solid rounded-feel label background
        cv2.rectangle(
            annotated,
            (badge_x1, badge_y1),
            (badge_x2, badge_y2),
            accent_color,
            -1,
        )
        text_x = badge_x1 + pad_x
        text_y = badge_y2 - pad_y - baseline
        cv2.putText(
            annotated,
            label,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            label_text_color,
            text_thickness,
            cv2.LINE_AA,
        )

    return annotated


def save_result_image(
    image_bgr: np.ndarray,
    prefix: str = "detected",
    ext: str = ".jpg",
) -> str:
    """Save a processed image to RESULTS_DIR with a unique safe filename."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    safe_ext = ext.lower() if ext.lower() in {".jpg", ".png"} else ".jpg"
    safe_prefix = re.sub(r"[^a-z0-9_]", "", prefix.lower()) or "result"
    filename = f"{safe_prefix}_{uuid.uuid4().hex}{safe_ext}"
    output_path = RESULTS_DIR / filename

    if safe_ext == ".png":
        success = cv2.imwrite(str(output_path), image_bgr, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    else:
        success = cv2.imwrite(str(output_path), image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])

    if not success:
        raise RuntimeError("Failed to save processed image.")

    return filename


def cleanup_temp_file(path: Path | None) -> None:
    """Safely remove a temporary file if it exists."""
    if path is None:
        return
    try:
        if path.exists() and path.is_file():
            path.unlink()
    except OSError:
        pass
