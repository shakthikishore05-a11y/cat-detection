"""Configuration settings for the AI-Powered Cat Detection System."""

from pathlib import Path
import os


# Base directories
BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent

def _project_path(value: str | Path) -> Path:
    """Resolve relative configuration paths from the repository root."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


UPLOADS_DIR = _project_path(os.getenv("UPLOADS_DIR", str(PROJECT_ROOT / "uploads")))
RESULTS_DIR = _project_path(os.getenv("RESULTS_DIR", str(PROJECT_ROOT / "results")))
MODELS_DIR = _project_path(os.getenv("MODELS_DIR", str(PROJECT_ROOT / "models")))
FRONTEND_DIR = PROJECT_ROOT / "frontend"

# Ensure required runtime directories exist
for _directory in (UPLOADS_DIR, RESULTS_DIR, MODELS_DIR):
    _directory.mkdir(parents=True, exist_ok=True)

# AI Model settings
MODEL_NAME = os.getenv("YOLO_MODEL_NAME", "yolo26n.pt")
MODEL_PATH = _project_path(os.getenv("YOLO_MODEL_PATH", str(MODELS_DIR / MODEL_NAME)))
CAT_CLASS_ID = 15  # COCO class ID for "cat"
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.25"))
MIN_CONFIDENCE_THRESHOLD = 0.05
MAX_CONFIDENCE_THRESHOLD = 0.95
IOU_THRESHOLD = float(os.getenv("IOU_THRESHOLD", "0.45"))

# Image upload & security limits
MAX_UPLOAD_SIZE_MB = int(os.getenv("MAX_UPLOAD_SIZE_MB", "10"))
MAX_UPLOAD_SIZE_BYTES = MAX_UPLOAD_SIZE_MB * 1024 * 1024
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
ALLOWED_MIME_TYPES = {"image/jpeg", "image/jpg", "image/png"}
MAX_IMAGE_DIMENSION = 10000  # pixels
MAX_IMAGE_PIXELS = 40_000_000  # ~40 MP guard against decompression bombs

# Database settings
DATABASE_PATH = Path(
    os.getenv("DATABASE_PATH", str(BACKEND_DIR / "cat_detection.db"))
)

# API & Server settings
APP_TITLE = "AI-Powered Cat Detection System"
APP_VERSION = "1.0.0"
APP_HOST = os.getenv("APP_HOST", "127.0.0.1")
APP_PORT = int(os.getenv("PORT", os.getenv("APP_PORT", "8000")))

# CORS origins (restrict in production via ALLOWED_ORIGINS env var)
_raw_origins = os.getenv(
    "ALLOWED_ORIGINS",
    "http://127.0.0.1:8000,http://localhost:8000,"
    "http://127.0.0.1:5500,http://localhost:5500,"
    "http://127.0.0.1:3000,http://localhost:3000",
)
ALLOWED_ORIGINS = [o.strip() for o in _raw_origins.split(",") if o.strip()]

# History pagination limits
DEFAULT_HISTORY_LIMIT = 100
MAX_HISTORY_LIMIT = 500
