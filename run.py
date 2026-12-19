"""Convenience launcher for the FastAPI app from the project root."""

from __future__ import annotations

import sys
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
BACKEND_DIR = PROJECT_ROOT / "backend"

load_dotenv(PROJECT_ROOT / ".env")

# Existing backend modules use imports relative to backend/ for direct Uvicorn use.
sys.path.insert(0, str(BACKEND_DIR))

import uvicorn  # noqa: E402

from config import APP_HOST, APP_PORT  # noqa: E402


if __name__ == "__main__":
    uvicorn.run("main:app", host=APP_HOST, port=APP_PORT, app_dir=str(BACKEND_DIR))
