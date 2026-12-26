"""
Configuration and runtime settings management for the
AI-Based Face Recognition Student Attendance Management System.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict

# Ensure TensorFlow/DeepFace uses legacy Keras 2 compatibility layer on Python 3.12+
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = BASE_DIR / "data"
STUDENTS_IMAGE_DIR: Path = DATA_DIR / "students"
EMBEDDINGS_CACHE_DIR: Path = DATA_DIR / "embeddings"
EXPORTS_DIR: Path = BASE_DIR / "exports"
DB_PATH: Path = DATA_DIR / "attendance.db"
SETTINGS_PATH: Path = DATA_DIR / "settings.json"

# Ensure required directories exist
for _directory in (DATA_DIR, STUDENTS_IMAGE_DIR, EMBEDDINGS_CACHE_DIR, EXPORTS_DIR):
    _directory.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Application Metadata
# ---------------------------------------------------------------------------
APP_NAME: str = "AI Face Recognition Attendance System"
APP_SHORT_NAME: str = "FaceAttend AI"
APP_VERSION: str = "1.0.0"

# Default initial admin credentials (admin is encouraged to change after login)
DEFAULT_ADMIN_USERNAME: str = "admin"
DEFAULT_ADMIN_PASSWORD: str = "admin123"

# ---------------------------------------------------------------------------
# Face Recognition & Camera Defaults
# ---------------------------------------------------------------------------
MODEL_NAME: str = "Facenet512"
DISTANCE_METRIC: str = "cosine"  # "cosine" | "euclidean" | "euclidean_l2"

# Cosine distance thresholds for FaceNet512:
#   DeepFace default cosine threshold for Facenet512 is 0.30.
#   Values <= threshold are accepted as a match.
#   Slightly more lenient range (0.30 - 0.40) helps under varied laptop lighting.
DEFAULT_SETTINGS: Dict[str, Any] = {
    "recognition_threshold": 0.35,      # Max cosine distance for a valid match
    "distance_metric": "cosine",        # cosine | euclidean_l2
    "cooldown_seconds": 30,             # Avoid re-recognizing the same student repeatedly
    "camera_index": 0,                  # 0 = built-in laptop webcam
    "frame_width": 640,
    "frame_height": 480,
    "recognition_interval_ms": 900,     # Run embedding extraction every ~0.9s for smooth FPS
    "min_registration_photos": 3,
    "max_registration_photos": 5,
    "detector_backend": "opencv",       # Fast real-time detection
    "enable_sound_alert": True,         # Soft beep on successful attendance marking
    "default_department": "Computer Science",
    "default_class": "Year 1",
    "appearance_mode": "light",         # "light" | "dark"
}

DEPARTMENTS = [
    "Computer Science",
    "Information Technology",
    "Artificial Intelligence & ML",
    "Data Science",
    "Electronics & Communication",
    "Electrical Engineering",
    "Mechanical Engineering",
    "Civil Engineering",
    "Business Administration",
    "Other",
]

CLASSES = [
    "Year 1",
    "Year 2",
    "Year 3",
    "Year 4",
    "M.Tech Year 1",
    "M.Tech Year 2",
    "MCA Year 1",
    "MCA Year 2",
]


def load_settings() -> Dict[str, Any]:
    """Load persisted settings from JSON, falling back cleanly to defaults."""
    settings = DEFAULT_SETTINGS.copy()
    if SETTINGS_PATH.exists():
        try:
            with SETTINGS_PATH.open("r", encoding="utf-8") as fh:
                stored = json.load(fh)
            if isinstance(stored, dict):
                for key, value in stored.items():
                    if key in DEFAULT_SETTINGS:
                        settings[key] = value
        except (OSError, json.JSONDecodeError):
            # Corrupt settings file should not crash the app
            pass
    return settings


def save_settings(updates: Dict[str, Any]) -> Dict[str, Any]:
    """Validate, merge, and persist user settings to JSON."""
    current = load_settings()
    for key, value in updates.items():
        if key in DEFAULT_SETTINGS:
            current[key] = value

    # Clamp numerical ranges for safety
    current["recognition_threshold"] = round(
        max(0.10, min(1.50, float(current["recognition_threshold"]))), 3
    )
    current["cooldown_seconds"] = max(5, min(600, int(current["cooldown_seconds"])))
    current["camera_index"] = max(0, min(10, int(current["camera_index"])))
    current["recognition_interval_ms"] = max(
        300, min(5000, int(current["recognition_interval_ms"]))
    )
    current["min_registration_photos"] = max(
        3, min(5, int(current["min_registration_photos"]))
    )
    current["max_registration_photos"] = max(
        current["min_registration_photos"], min(5, int(current["max_registration_photos"]))
    )
    if current["distance_metric"] not in ("cosine", "euclidean_l2"):
        current["distance_metric"] = "cosine"
    if current["appearance_mode"] not in ("light", "dark"):
        current["appearance_mode"] = "light"

    SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SETTINGS_PATH.open("w", encoding="utf-8") as fh:
        json.dump(current, fh, indent=2)
    return current


def get_student_photo_dir(student_id: str) -> Path:
    """Return the directory path holding face photos for a given student_id."""
    safe_id = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in student_id.strip())
    return STUDENTS_IMAGE_DIR / safe_id
