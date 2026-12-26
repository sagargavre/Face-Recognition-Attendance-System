"""
Student registration workflow:
- Input validation
- Duplicate prevention (Student ID, Roll Number, Email)
- Face detection & quality validation on 3–5 images
- FaceNet512 embedding generation
- Atomic persistence to SQLite + disk photo storage (with rollback on error)
"""

from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np

from config import EMBEDDINGS_CACHE_DIR, get_student_photo_dir, load_settings
from database.db_connection import DatabaseError, db_session
from modules.face_engine import (
    FaceEngine,
    FaceEngineError,
    get_shared_face_engine,
    serialize_embedding,
)
from modules.security import sanitize_filename, validate_student_fields


class StudentRegistrationService:
    """Handles end-to-end student registration and embedding generation."""

    def __init__(
        self,
        db_path: Optional[Path | str] = None,
        face_engine: Optional[FaceEngine] = None,
    ) -> None:
        self.db_path = db_path
        self.face_engine = face_engine or get_shared_face_engine()

    def check_duplicate(
        self,
        student_id: str,
        roll_number: str,
        email: str,
        exclude_student_id: Optional[str] = None,
    ) -> Optional[str]:
        """Return an error message if ID, roll number, or email already exists."""
        with db_session(self.db_path) as conn:
            if exclude_student_id is None:
                row = conn.execute(
                    "SELECT 1 FROM Students WHERE student_id = ?", (student_id,)
                ).fetchone()
                if row:
                    return f"A student with ID '{student_id}' is already registered."

            row_roll = conn.execute(
                "SELECT student_id FROM Students WHERE LOWER(roll_number) = LOWER(?)",
                (roll_number,),
            ).fetchone()
            if row_roll and row_roll["student_id"] != exclude_student_id:
                return f"Roll Number '{roll_number}' is already registered."

            row_email = conn.execute(
                "SELECT student_id FROM Students WHERE LOWER(email) = LOWER(?)",
                (email,),
            ).fetchone()
            if row_email and row_email["student_id"] != exclude_student_id:
                return f"Email '{email}' is already registered."

        return None

    def register_student(
        self,
        student_id: str,
        name: str,
        roll_number: str,
        department: str,
        class_name: str,
        email: str,
        face_frames: List[np.ndarray],
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> Tuple[bool, str]:
        """
        Register a new student with 3–5 validated webcam face images.
        """
        settings = load_settings()
        min_photos = int(settings.get("min_registration_photos", 3))
        max_photos = int(settings.get("max_registration_photos", 5))

        sid = (student_id or "").strip()
        full_name = (name or "").strip()
        roll = (roll_number or "").strip()
        dept = (department or "").strip()
        cls = (class_name or "").strip()
        mail = (email or "").strip().lower()

        # 1. Validate text fields
        ok, err = validate_student_fields(sid, full_name, roll, dept, cls, mail)
        if not ok:
            return False, err

        # 2. Validate photo count
        if not face_frames or len(face_frames) < min_photos:
            return (
                False,
                f"Please capture at least {min_photos} face images (currently {len(face_frames)}).",
            )
        frames_to_use = face_frames[:max_photos]

        # 3. Duplicate check
        dup_err = self.check_duplicate(sid, roll, mail)
        if dup_err:
            return False, dup_err

        # 4. Validate faces and extract FaceNet512 embeddings
        extracted: List[Tuple[np.ndarray, np.ndarray]] = []  # (full_frame, embedding)
        if progress_callback:
            progress_callback("Loading FaceNet512 model and validating photos...")

        for idx, frame in enumerate(frames_to_use, start=1):
            if progress_callback:
                progress_callback(f"Processing face image {idx}/{len(frames_to_use)}...")
            valid, msg, bbox = self.face_engine.validate_single_face(
                frame, min_face_size=75, min_sharpness=20.0
            )
            if not valid or bbox is None:
                return False, f"Image #{idx} rejected: {msg}"

            crop = self.face_engine.crop_face_with_margin(frame, bbox, margin_ratio=0.22)
            try:
                embedding = self.face_engine.extract_embedding(
                    crop, enforce_detection=False, detector_backend="skip"
                )
            except FaceEngineError as exc:
                return False, f"Failed to generate face embedding for image #{idx}: {exc}"

            extracted.append((frame, embedding))

        # 5. Persist images to disk and record everything atomically in SQLite
        photo_dir = get_student_photo_dir(sid)
        created_dir = False
        try:
            if photo_dir.exists():
                shutil.rmtree(photo_dir)
            photo_dir.mkdir(parents=True, exist_ok=True)
            created_dir = True

            saved_paths: List[str] = []
            for idx, (frame, _emb) in enumerate(extracted, start=1):
                img_file = photo_dir / f"{sanitize_filename(sid)}_{idx}.jpg"
                cv2.imwrite(str(img_file), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                saved_paths.append(str(img_file))

            # Also save average embedding snapshot in data/embeddings/ for transparency/backup
            mean_emb = np.mean([emb for _f, emb in extracted], axis=0).astype(np.float32)
            cache_file = EMBEDDINGS_CACHE_DIR / f"{sanitize_filename(sid)}.npy"
            np.save(str(cache_file), mean_emb)

            now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            primary_photo = saved_paths[0] if saved_paths else ""

            with db_session(self.db_path) as conn:
                conn.execute(
                    """
                    INSERT INTO Students
                        (student_id, name, roll_number, department, class_name, email, photo_path, registration_date)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (sid, full_name, roll, dept, cls, mail, primary_photo, now_str),
                )
                for img_path, (_frame, emb) in zip(saved_paths, extracted):
                    conn.execute(
                        """
                        INSERT INTO Face_Embeddings (student_id, face_embedding, image_path, created_at)
                        VALUES (?, ?, ?, ?)
                        """,
                        (sid, serialize_embedding(emb), img_path, now_str),
                    )

            if progress_callback:
                progress_callback("Student registered successfully!")
            return (
                True,
                f"Student '{full_name}' ({sid}) registered with {len(extracted)} face embeddings.",
            )

        except (DatabaseError, OSError) as exc:
            # Clean up any files written before failure
            if created_dir and photo_dir.exists():
                shutil.rmtree(photo_dir, ignore_errors=True)
            cache_file = EMBEDDINGS_CACHE_DIR / f"{sanitize_filename(sid)}.npy"
            if cache_file.exists():
                cache_file.unlink(missing_ok=True)
            return False, f"Registration failed and was rolled back: {exc}"
