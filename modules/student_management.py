"""
Student management service:
- View & search registered students
- Retrieve detailed student profile (including photo paths & embedding count)
- Update student metadata
- Replace/update student face images and regenerate FaceNet512 embeddings
- Delete student cleanly (database cascade + image files + embedding cache)
"""

from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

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
from modules.student_registration import StudentRegistrationService


class StudentManagementService:
    """CRUD and face-data update operations for registered students."""

    def __init__(
        self,
        db_path: Optional[Path | str] = None,
        face_engine: Optional[FaceEngine] = None,
    ) -> None:
        self.db_path = db_path
        self.face_engine = face_engine or get_shared_face_engine()
        self._reg_service = StudentRegistrationService(db_path=db_path, face_engine=self.face_engine)

    def get_all_students(
        self,
        search_query: str = "",
        department: str = "",
        class_name: str = "",
    ) -> List[Dict[str, Any]]:
        """List students with embedding count and optional search/filters."""
        clauses: List[str] = []
        params: List[Any] = []

        if search_query and search_query.strip():
            like = f"%{search_query.strip()}%"
            clauses.append("(s.name LIKE ? OR s.student_id LIKE ? OR s.roll_number LIKE ? OR s.email LIKE ?)")
            params.extend([like, like, like, like])

        if department and department != "All":
            clauses.append("s.department = ?")
            params.append(department)

        if class_name and class_name != "All":
            clauses.append("s.class_name = ?")
            params.append(class_name)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT
                s.student_id,
                s.name,
                s.roll_number,
                s.department,
                s.class_name,
                s.email,
                s.photo_path,
                s.registration_date,
                COUNT(e.embedding_id) AS embedding_count
            FROM Students s
            LEFT JOIN Face_Embeddings e ON e.student_id = s.student_id
            {where_sql}
            GROUP BY s.student_id
            ORDER BY s.name ASC
        """
        with db_session(self.db_path) as conn:
            rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def get_student_details(self, student_id: str) -> Optional[Dict[str, Any]]:
        """Return full student record along with photo paths and attendance summary."""
        with db_session(self.db_path) as conn:
            student = conn.execute(
                "SELECT * FROM Students WHERE student_id = ?", (student_id,)
            ).fetchone()
            if not student:
                return None

            emb_rows = conn.execute(
                "SELECT embedding_id, image_path, created_at FROM Face_Embeddings WHERE student_id = ? ORDER BY embedding_id",
                (student_id,),
            ).fetchall()

            att_count = conn.execute(
                "SELECT COUNT(*) AS c FROM Attendance WHERE student_id = ? AND status IN ('Present', 'Late')",
                (student_id,),
            ).fetchone()["c"]

            total_days = conn.execute(
                "SELECT COUNT(DISTINCT attendance_date) AS c FROM Attendance"
            ).fetchone()["c"]

        details = dict(student)
        details["photo_paths"] = [r["image_path"] for r in emb_rows if r["image_path"]]
        details["embedding_count"] = len(emb_rows)
        details["days_present"] = int(att_count)
        details["total_recorded_days"] = int(total_days)
        details["attendance_percentage"] = (
            round((att_count / total_days) * 100.0, 1) if total_days > 0 else 0.0
        )
        return details

    def update_student_info(
        self,
        student_id: str,
        name: str,
        roll_number: str,
        department: str,
        class_name: str,
        email: str,
    ) -> Tuple[bool, str]:
        """Update a student's demographic/academic information."""
        sid = (student_id or "").strip()
        full_name = (name or "").strip()
        roll = (roll_number or "").strip()
        dept = (department or "").strip()
        cls = (class_name or "").strip()
        mail = (email or "").strip().lower()

        ok, err = validate_student_fields(sid, full_name, roll, dept, cls, mail)
        if not ok:
            return False, err

        dup_err = self._reg_service.check_duplicate(sid, roll, mail, exclude_student_id=sid)
        if dup_err:
            return False, dup_err

        try:
            with db_session(self.db_path) as conn:
                cur = conn.execute(
                    """
                    UPDATE Students
                    SET name = ?, roll_number = ?, department = ?, class_name = ?, email = ?
                    WHERE student_id = ?
                    """,
                    (full_name, roll, dept, cls, mail, sid),
                )
                if cur.rowcount == 0:
                    return False, f"Student '{sid}' not found."
            return True, f"Student '{full_name}' updated successfully."
        except DatabaseError as exc:
            return False, f"Failed to update student: {exc}"

    def update_student_faces(
        self,
        student_id: str,
        face_frames: List[np.ndarray],
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> Tuple[bool, str]:
        """
        Replace a student's stored face images and regenerate FaceNet512 embeddings.
        """
        settings = load_settings()
        min_photos = int(settings.get("min_registration_photos", 3))
        max_photos = int(settings.get("max_registration_photos", 5))

        if len(face_frames) < min_photos:
            return False, f"Please capture at least {min_photos} clear face photos."
        frames_to_use = face_frames[:max_photos]

        # Ensure student exists
        with db_session(self.db_path) as conn:
            row = conn.execute(
                "SELECT name FROM Students WHERE student_id = ?", (student_id,)
            ).fetchone()
            if not row:
                return False, f"Student '{student_id}' not found."
            student_name = row["name"]

        # Validate and extract embeddings BEFORE touching existing data
        extracted: List[Tuple[np.ndarray, np.ndarray]] = []
        for idx, frame in enumerate(frames_to_use, start=1):
            if progress_callback:
                progress_callback(f"Validating & encoding photo {idx}/{len(frames_to_use)}...")
            valid, msg, bbox = self.face_engine.validate_single_face(
                frame, min_face_size=75, min_sharpness=20.0
            )
            if not valid or bbox is None:
                return False, f"Photo #{idx} rejected: {msg}"

            crop = self.face_engine.crop_face_with_margin(frame, bbox, margin_ratio=0.22)
            try:
                emb = self.face_engine.extract_embedding(
                    crop, enforce_detection=False, detector_backend="skip"
                )
            except FaceEngineError as exc:
                return False, f"Embedding extraction failed for photo #{idx}: {exc}"
            extracted.append((frame, emb))

        # Write new photos safely, then replace DB rows atomically
        photo_dir = get_student_photo_dir(student_id)
        backup_dir = photo_dir.with_name(f"{photo_dir.name}_bak")
        try:
            if backup_dir.exists():
                shutil.rmtree(backup_dir, ignore_errors=True)
            if photo_dir.exists():
                photo_dir.rename(backup_dir)

            photo_dir.mkdir(parents=True, exist_ok=True)
            saved_paths: List[str] = []
            for idx, (frame, _emb) in enumerate(extracted, start=1):
                img_path = photo_dir / f"{sanitize_filename(student_id)}_{idx}.jpg"
                cv2.imwrite(str(img_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                saved_paths.append(str(img_path))

            mean_emb = np.mean([emb for _f, emb in extracted], axis=0).astype(np.float32)
            cache_file = EMBEDDINGS_CACHE_DIR / f"{sanitize_filename(student_id)}.npy"
            np.save(str(cache_file), mean_emb)

            now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            with db_session(self.db_path) as conn:
                conn.execute("DELETE FROM Face_Embeddings WHERE student_id = ?", (student_id,))
                for img_path, (_frame, emb) in zip(saved_paths, extracted):
                    conn.execute(
                        """
                        INSERT INTO Face_Embeddings (student_id, face_embedding, image_path, created_at)
                        VALUES (?, ?, ?, ?)
                        """,
                        (student_id, serialize_embedding(emb), img_path, now_str),
                    )
                conn.execute(
                    "UPDATE Students SET photo_path = ? WHERE student_id = ?",
                    (saved_paths[0], student_id),
                )

            if backup_dir.exists():
                shutil.rmtree(backup_dir, ignore_errors=True)
            return True, f"Updated {len(extracted)} face images & embeddings for {student_name}."
        except Exception as exc:
            # Restore backup photos if anything fails
            if photo_dir.exists():
                shutil.rmtree(photo_dir, ignore_errors=True)
            if backup_dir.exists():
                backup_dir.rename(photo_dir)
            return False, f"Failed to update face images: {exc}"

    def delete_student(self, student_id: str) -> Tuple[bool, str]:
        """
        Delete a student and all associated face embeddings, attendance records,
        stored photo files, and cached embedding file.
        """
        try:
            with db_session(self.db_path) as conn:
                row = conn.execute(
                    "SELECT name, photo_path FROM Students WHERE student_id = ?",
                    (student_id,),
                ).fetchone()
                if not row:
                    return False, f"Student '{student_id}' not found."
                name = row["name"]

                # ON DELETE CASCADE removes Face_Embeddings and Attendance rows automatically
                conn.execute("DELETE FROM Students WHERE student_id = ?", (student_id,))

            # Remove stored face photos
            photo_dir = get_student_photo_dir(student_id)
            if photo_dir.exists():
                shutil.rmtree(photo_dir, ignore_errors=True)

            # Remove cached embedding vector
            cache_file = EMBEDDINGS_CACHE_DIR / f"{sanitize_filename(student_id)}.npy"
            if cache_file.exists():
                cache_file.unlink(missing_ok=True)

            return True, f"Deleted student '{name}' ({student_id}) and all associated face data."
        except (DatabaseError, OSError) as exc:
            return False, f"Failed to delete student: {exc}"
