"""SQLite database management for detection history."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Generator

from config import DATABASE_PATH, DEFAULT_HISTORY_LIMIT, MAX_HISTORY_LIMIT


def _utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def get_connection(db_path: Path = DATABASE_PATH) -> Generator[sqlite3.Connection, None, None]:
    """Yield a configured SQLite connection and close it safely."""
    conn = sqlite3.connect(str(db_path), timeout=15.0)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path = DATABASE_PATH) -> None:
    """Create database tables if they do not already exist."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS detection_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                image_name TEXT NOT NULL,
                cat_present INTEGER NOT NULL CHECK (cat_present IN (0, 1)),
                detection_result TEXT NOT NULL,
                total_cats INTEGER NOT NULL CHECK (total_cats >= 0),
                confidence_scores TEXT NOT NULL,
                max_confidence REAL NOT NULL DEFAULT 0.0,
                processed_image TEXT,
                confidence_threshold REAL NOT NULL DEFAULT 0.25,
                timestamp TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_history_timestamp
            ON detection_history (timestamp DESC)
            """
        )


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    """Convert a SQLite row into an API-friendly dictionary."""
    try:
        scores = json.loads(row["confidence_scores"])
        if not isinstance(scores, list):
            scores = []
    except (TypeError, ValueError):
        scores = []

    return {
        "id": row["id"],
        "image_name": row["image_name"],
        "cat_present": bool(row["cat_present"]),
        "detection_result": row["detection_result"],
        "total_cats": int(row["total_cats"]),
        "confidence_scores": [round(float(s), 4) for s in scores],
        "max_confidence": round(float(row["max_confidence"]), 4),
        "processed_image": row["processed_image"],
        "confidence_threshold": round(float(row["confidence_threshold"]), 4),
        "timestamp": row["timestamp"],
    }


def save_history_entry(
    image_name: str,
    cat_present: bool,
    total_cats: int,
    confidence_scores: list[float],
    processed_image: str | None = None,
    confidence_threshold: float = 0.25,
    detection_result: str | None = None,
    timestamp: str | None = None,
    db_path: Path = DATABASE_PATH,
) -> dict[str, Any]:
    """Insert a detection record into SQLite and return the saved entry."""
    clean_scores = [round(max(0.0, min(1.0, float(s))), 4) for s in confidence_scores]
    max_conf = max(clean_scores) if clean_scores else 0.0
    result_label = (
        detection_result
        if detection_result
        else ("CAT DETECTED" if cat_present else "NO CAT DETECTED")
    )
    entry_timestamp = timestamp or _utc_now_iso()

    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO detection_history (
                image_name,
                cat_present,
                detection_result,
                total_cats,
                confidence_scores,
                max_confidence,
                processed_image,
                confidence_threshold,
                timestamp
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                image_name,
                1 if cat_present else 0,
                result_label,
                max(0, int(total_cats)),
                json.dumps(clean_scores),
                max_conf,
                processed_image,
                float(confidence_threshold),
                entry_timestamp,
            ),
        )
        new_id = cursor.lastrowid
        row = conn.execute(
            "SELECT * FROM detection_history WHERE id = ?", (new_id,)
        ).fetchone()

    return _row_to_dict(row)


def get_history(
    limit: int = DEFAULT_HISTORY_LIMIT,
    db_path: Path = DATABASE_PATH,
) -> list[dict[str, Any]]:
    """Retrieve detection history records ordered from newest to oldest."""
    safe_limit = max(1, min(int(limit), MAX_HISTORY_LIMIT))
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM detection_history ORDER BY id DESC LIMIT ?",
            (safe_limit,),
        ).fetchall()
    return [_row_to_dict(row) for row in rows]


def get_history_by_id(
    record_id: int,
    db_path: Path = DATABASE_PATH,
) -> dict[str, Any] | None:
    """Retrieve a single detection history entry by ID."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM detection_history WHERE id = ?",
            (record_id,),
        ).fetchone()
    return _row_to_dict(row) if row else None


def delete_history_entry(
    record_id: int,
    db_path: Path = DATABASE_PATH,
) -> dict[str, Any] | None:
    """Delete a detection history entry and return the deleted record if found."""
    existing = get_history_by_id(record_id, db_path=db_path)
    if not existing:
        return None
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM detection_history WHERE id = ?", (record_id,))
    return existing
