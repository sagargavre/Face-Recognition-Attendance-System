"""
SQLite database schema setup and initial admin seeding.
Safe to run multiple times (idempotent).
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from config import DB_PATH, DEFAULT_ADMIN_PASSWORD, DEFAULT_ADMIN_USERNAME
from database.db_connection import db_session
from modules.security import hash_password

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS Students (
    student_id        TEXT PRIMARY KEY,
    name              TEXT NOT NULL,
    roll_number       TEXT NOT NULL UNIQUE,
    department        TEXT NOT NULL,
    class_name        TEXT NOT NULL,
    email             TEXT NOT NULL UNIQUE,
    photo_path        TEXT,
    registration_date TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS Face_Embeddings (
    embedding_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id     TEXT NOT NULL,
    face_embedding BLOB NOT NULL,
    image_path     TEXT,
    created_at     TEXT NOT NULL,
    FOREIGN KEY (student_id) REFERENCES Students(student_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS Attendance (
    attendance_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id      TEXT NOT NULL,
    attendance_date TEXT NOT NULL,
    attendance_time TEXT NOT NULL,
    status          TEXT NOT NULL DEFAULT 'Present'
                    CHECK (status IN ('Present', 'Absent', 'Late')),
    confidence      REAL,
    UNIQUE (student_id, attendance_date),
    FOREIGN KEY (student_id) REFERENCES Students(student_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS Admins (
    admin_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    username      TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    full_name     TEXT NOT NULL,
    created_at    TEXT NOT NULL,
    last_login    TEXT
);

CREATE INDEX IF NOT EXISTS idx_embeddings_student_id
    ON Face_Embeddings(student_id);

CREATE INDEX IF NOT EXISTS idx_attendance_date
    ON Attendance(attendance_date);

CREATE INDEX IF NOT EXISTS idx_attendance_student_date
    ON Attendance(student_id, attendance_date);
"""


def initialize_database(db_path: Optional[Path | str] = None) -> Path:
    """Create all tables, indexes, and ensure at least one admin account exists."""
    target_path = Path(db_path) if db_path else DB_PATH
    with db_session(target_path) as conn:
        conn.executescript(SCHEMA_SQL)

        existing_admin = conn.execute(
            "SELECT COUNT(*) AS cnt FROM Admins"
        ).fetchone()["cnt"]

        if existing_admin == 0:
            now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            conn.execute(
                """
                INSERT INTO Admins (username, password_hash, full_name, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (
                    DEFAULT_ADMIN_USERNAME,
                    hash_password(DEFAULT_ADMIN_PASSWORD),
                    "System Administrator",
                    now_str,
                ),
            )
    return target_path


if __name__ == "__main__":
    path = initialize_database()
    print(f"Database initialized successfully at: {path}")
