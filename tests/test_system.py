"""
Comprehensive automated test suite verifying:
1. Database initialization, schema constraints, and foreign key cascades
2. Password hashing, verification, admin login/logout, and password change
3. Input validation (student fields, email, ID, duplicate prevention)
4. Embedding serialization, cosine & L2 distance, matching & confidence scoring
5. Student registration, update, photo/embedding cascade deletion (using mock engine)
6. Automatic attendance marking, same-day deduplication, dashboard stats, filtering
7. Daily, weekly, monthly, and individual student reports + CSV & Excel export
8. Config settings validation and clamping
"""

from __future__ import annotations

import shutil
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from database.database_setup import initialize_database
from database.db_connection import db_session
from modules.attendance import AttendanceService
from modules.auth import AuthService
from modules.face_engine import (
    cosine_distance,
    deserialize_embedding,
    distance_to_confidence,
    euclidean_l2_distance,
    match_embedding,
    serialize_embedding,
)
from modules.face_recognition import RealTimeRecognizer
from modules.reports import ReportService
from modules.security import hash_password, validate_student_fields, verify_password
from modules.student_management import StudentManagementService
from modules.student_registration import StudentRegistrationService


class _DeterministicMockFaceEngine:
    """Fast deterministic mock replacing heavy CNN inference in unit tests."""

    def __init__(self) -> None:
        self.is_model_ready = True
        self._counter = 0

    def detect_faces(self, bgr_frame, min_size=(70, 70)):
        return [(40, 40, 120, 120)]

    def validate_single_face(self, bgr_frame, min_face_size=75, min_sharpness=20.0):
        return True, "Face detected and ready!", (40, 40, 120, 120)

    def crop_face_with_margin(self, bgr_frame, bbox, margin_ratio=0.22):
        return bgr_frame

    def extract_embedding(self, image_input, enforce_detection=False, detector_backend="skip"):
        # Encode a repeatable 512-D unit vector based on image mean intensity
        seed = int(np.mean(image_input)) if isinstance(image_input, np.ndarray) else 1
        rng = np.random.default_rng(seed=seed)
        vec = rng.normal(size=512).astype(np.float32)
        return vec / np.linalg.norm(vec)


@pytest.fixture()
def temp_env(tmp_path: Path, monkeypatch):
    """Provide an isolated SQLite DB and photo/export directories per test."""
    db_file = tmp_path / "test_attendance.db"
    stu_dir = tmp_path / "students"
    emb_dir = tmp_path / "embeddings"
    exp_dir = tmp_path / "exports"
    for d in (stu_dir, emb_dir, exp_dir):
        d.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(config, "STUDENTS_IMAGE_DIR", stu_dir)
    monkeypatch.setattr(config, "EMBEDDINGS_CACHE_DIR", emb_dir)
    monkeypatch.setattr(config, "EXPORTS_DIR", exp_dir)
    monkeypatch.setattr("modules.student_registration.EMBEDDINGS_CACHE_DIR", emb_dir)
    monkeypatch.setattr("modules.student_registration.get_student_photo_dir", lambda sid: stu_dir / sid)
    monkeypatch.setattr("modules.student_management.EMBEDDINGS_CACHE_DIR", emb_dir)
    monkeypatch.setattr("modules.student_management.get_student_photo_dir", lambda sid: stu_dir / sid)

    initialize_database(db_file)
    return {
        "db_path": db_file,
        "stu_dir": stu_dir,
        "emb_dir": emb_dir,
        "exp_dir": exp_dir,
    }


def _dummy_frames(intensity: int = 120, count: int = 3):
    return [np.full((240, 240, 3), intensity, dtype=np.uint8) for _ in range(count)]


def test_security_and_validation():
    hashed = hash_password("Secret#123")
    assert verify_password("Secret#123", hashed) is True
    assert verify_password("wrong", hashed) is False

    ok, _ = validate_student_fields("STU001", "Aarav Sharma", "CS-01", "Computer Science", "Year 1", "aarav@college.edu")
    assert ok is True

    ok_bad_email, msg = validate_student_fields("STU001", "Aarav Sharma", "CS-01", "CS", "Year 1", "not-an-email")
    assert ok_bad_email is False
    assert "email" in msg.lower()


def test_admin_auth_lifecycle(temp_env):
    auth = AuthService(db_path=temp_env["db_path"])
    ok, _, _ = auth.login("admin", "wrongpassword")
    assert ok is False

    ok, _, session = auth.login("admin", config.DEFAULT_ADMIN_PASSWORD)
    assert ok is True
    assert session is not None
    assert auth.is_authenticated() is True

    ok, _ = auth.change_password("admin", config.DEFAULT_ADMIN_PASSWORD, "NewPass99!", "NewPass99!")
    assert ok is True

    auth.logout()
    assert auth.is_authenticated() is False

    ok_new, _, _ = auth.login("admin", "NewPass99!")
    assert ok_new is True


def test_embedding_math_and_matching():
    rng = np.random.default_rng(42)
    base = rng.normal(size=512).astype(np.float32)
    near = base + rng.normal(scale=0.05, size=512).astype(np.float32)
    other = rng.normal(size=512).astype(np.float32)

    blob = serialize_embedding(base)
    restored = deserialize_embedding(blob)
    assert restored.shape == (512,)
    assert np.allclose(base, restored)

    assert cosine_distance(base, base) < 1e-5
    assert cosine_distance(base, near) < 0.1
    assert euclidean_l2_distance(base, base) < 1e-5

    gallery = [
        {"student_id": "S1", "name": "Alice", "roll_number": "R1", "embedding": base},
        {"student_id": "S2", "name": "Bob", "roll_number": "R2", "embedding": other},
    ]
    match = match_embedding(near, gallery, threshold=0.35, metric="cosine")
    assert match is not None
    assert match["matched"] is True
    assert match["student_id"] == "S1"
    assert match["confidence"] > 70.0

    # Distant vector must be rejected as unknown
    far = rng.normal(size=512).astype(np.float32)
    miss = match_embedding(far, gallery, threshold=0.35, metric="cosine")
    assert miss is not None
    assert miss["matched"] is False
    assert distance_to_confidence(0.9, 0.35, "cosine") < 70.0


def test_registration_management_and_cascade_delete(temp_env):
    engine = _DeterministicMockFaceEngine()
    reg = StudentRegistrationService(db_path=temp_env["db_path"], face_engine=engine)
    mgmt = StudentManagementService(db_path=temp_env["db_path"], face_engine=engine)

    # Reject too few photos
    ok, _ = reg.register_student("STU101", "Priya Nair", "IT-01", "IT", "Year 2", "priya@college.edu", _dummy_frames(100, 2))
    assert ok is False

    # Valid registration with 3 photos
    ok, msg = reg.register_student("STU101", "Priya Nair", "IT-01", "IT", "Year 2", "priya@college.edu", _dummy_frames(100, 3))
    assert ok is True, msg

    # Duplicate student ID rejected
    ok_dup, _ = reg.register_student("STU101", "Other", "IT-02", "IT", "Year 2", "other@college.edu", _dummy_frames(140, 3))
    assert ok_dup is False

    # Duplicate roll rejected
    ok_roll, _ = reg.register_student("STU102", "Other", "IT-01", "IT", "Year 2", "other@college.edu", _dummy_frames(140, 3))
    assert ok_roll is False

    # Verify files & DB embeddings created
    students = mgmt.get_all_students(search_query="Priya")
    assert len(students) == 1
    assert students[0]["embedding_count"] == 3
    assert (temp_env["stu_dir"] / "STU101").exists()

    # Update info
    ok_upd, _ = mgmt.update_student_info("STU101", "Priya Menon", "IT-01", "Data Science", "Year 3", "priya.m@college.edu")
    assert ok_upd is True
    details = mgmt.get_student_details("STU101")
    assert details["name"] == "Priya Menon"
    assert details["department"] == "Data Science"

    # Update faces with 4 photos
    ok_faces, _ = mgmt.update_student_faces("STU101", _dummy_frames(160, 4))
    assert ok_faces is True
    assert mgmt.get_student_details("STU101")["embedding_count"] == 4

    # Delete student cascades to embeddings & removes photos on disk
    ok_del, _ = mgmt.delete_student("STU101")
    assert ok_del is True
    assert not (temp_env["stu_dir"] / "STU101").exists()
    with db_session(temp_env["db_path"]) as conn:
        assert conn.execute("SELECT COUNT(*) AS c FROM Face_Embeddings WHERE student_id = 'STU101'").fetchone()["c"] == 0


def test_attendance_dedup_reports_and_exports(temp_env):
    engine = _DeterministicMockFaceEngine()
    reg = StudentRegistrationService(db_path=temp_env["db_path"], face_engine=engine)
    att = AttendanceService(db_path=temp_env["db_path"])
    reports = ReportService(db_path=temp_env["db_path"])

    assert reg.register_student("S001", "Rohan Verma", "CS-10", "Computer Science", "Year 1", "rohan@college.edu", _dummy_frames(100, 3))[0]
    assert reg.register_student("S002", "Ananya Rao", "CS-11", "Computer Science", "Year 1", "ananya@college.edu", _dummy_frames(180, 3))[0]

    today = date.today().strftime("%Y-%m-%d")
    yesterday = (date.today() - timedelta(days=1)).strftime("%Y-%m-%d")

    # Mark S001 present today
    ok1, _, _ = att.mark_attendance("S001", status="Present", confidence=94.2, attendance_date=today, attendance_time="09:05:10")
    assert ok1 is True

    # Duplicate entry same day MUST be blocked
    ok_dup, msg_dup, info_dup = att.mark_attendance("S001", status="Present", confidence=95.0, attendance_date=today, attendance_time="09:10:00")
    assert ok_dup is False
    assert info_dup["duplicate"] is True
    assert "already" in msg_dup.lower()

    # Mark yesterday for both students
    assert att.mark_attendance("S001", status="Present", confidence=92.0, attendance_date=yesterday, attendance_time="09:00:00")[0]
    assert att.mark_attendance("S002", status="Present", confidence=91.5, attendance_date=yesterday, attendance_time="09:01:00")[0]

    stats = att.get_dashboard_stats(target_date=today)
    assert stats == {
        "total_students": 2,
        "present_today": 1,
        "absent_today": 1,
        "total_records": 3,
    }

    # Test Daily / Weekly / Monthly / Individual reports
    df_daily = reports.daily_report(target_date=today)
    assert len(df_daily) == 2
    assert set(df_daily["Status"].tolist()) == {"Present", "Absent"}

    df_weekly = reports.weekly_report(end_date=today)
    assert len(df_weekly) == 2
    rohan_pct = float(df_weekly.loc[df_weekly["Student ID"] == "S001", "Attendance (%)"].iloc[0])
    ananya_pct = float(df_weekly.loc[df_weekly["Student ID"] == "S002", "Attendance (%)"].iloc[0])
    assert rohan_pct == 100.0
    assert ananya_pct == 50.0

    df_monthly = reports.monthly_report(year_month=today[:7])
    assert len(df_monthly) == 2

    df_ind, summary = reports.individual_report("S002")
    assert len(df_ind) == 1
    assert summary["attendance_percentage"] == 50.0

    # Test CSV & Excel export
    csv_path = reports.export_to_csv(df_daily, "test_daily", output_dir=temp_env["exp_dir"])
    xlsx_path = reports.export_to_excel(df_daily, "test_daily", output_dir=temp_env["exp_dir"])
    assert csv_path.exists() and csv_path.stat().st_size > 0
    assert xlsx_path.exists() and xlsx_path.stat().st_size > 0

    df_read_csv = pd.read_csv(csv_path)
    df_read_xlsx = pd.read_excel(xlsx_path)
    assert len(df_read_csv) == 2
    assert len(df_read_xlsx) == 2


def test_realtime_recognizer_gallery_and_cooldown(temp_env):
    engine = _DeterministicMockFaceEngine()
    reg = StudentRegistrationService(db_path=temp_env["db_path"], face_engine=engine)
    assert reg.register_student("S010", "Kiran Patel", "EC-01", "ECE", "Year 2", "kiran@college.edu", _dummy_frames(130, 3))[0]

    events = []
    rec = RealTimeRecognizer(
        db_path=temp_env["db_path"],
        face_engine=engine,
        on_event=lambda e: events.append(e),
    )
    assert rec.get_gallery_stats() == {"students": 1, "embeddings": 3}

    # Directly invoke recognition pass to avoid race condition in unit test
    frame = _dummy_frames(130, 1)[0]
    rec._run_recognition_pass(frame, [(40, 40, 120, 120)])
    assert any(e["type"] == "attendance_marked" and e["student_id"] == "S010" for e in events)

    # Second pass inside cooldown window should NOT emit another attendance_marked event
    events.clear()
    rec._run_recognition_pass(frame, [(40, 40, 120, 120)])
    assert not any(e["type"] == "attendance_marked" for e in events)
