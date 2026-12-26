"""
Attendance management module:
- Automatic attendance marking with duplicate prevention (1 entry per student per day)
- Dashboard KPI summary statistics
- Filtered daily / monthly / search queries
"""

from __future__ import annotations

import sqlite3
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from database.db_connection import DatabaseError, db_session


class AttendanceService:
    """Handles attendance recording, deduplication, and querying."""

    def __init__(self, db_path: Optional[Path | str] = None) -> None:
        self.db_path = db_path

    def mark_attendance(
        self,
        student_id: str,
        status: str = "Present",
        confidence: Optional[float] = None,
        attendance_date: Optional[str] = None,
        attendance_time: Optional[str] = None,
    ) -> Tuple[bool, str, Dict[str, Any]]:
        """
        Mark attendance for a student (at most once per calendar day).

        Returns:
            (newly_marked, message, info_dict)
            `newly_marked` is True only if a new record was inserted today.
            If already marked today, returns (False, "Already marked ...", info).
        """
        now = datetime.now()
        att_date = attendance_date or now.strftime("%Y-%m-%d")
        att_time = attendance_time or now.strftime("%H:%M:%S")
        valid_status = status if status in ("Present", "Absent", "Late") else "Present"

        with db_session(self.db_path) as conn:
            student = conn.execute(
                "SELECT student_id, name, roll_number, department, class_name FROM Students WHERE student_id = ?",
                (student_id,),
            ).fetchone()
            if not student:
                return False, f"Student ID '{student_id}' not found.", {}

            existing = conn.execute(
                """
                SELECT attendance_id, attendance_time, status
                FROM Attendance
                WHERE student_id = ? AND attendance_date = ?
                """,
                (student_id, att_date),
            ).fetchone()

            if existing:
                info = {
                    "student_id": student["student_id"],
                    "name": student["name"],
                    "roll_number": student["roll_number"],
                    "date": att_date,
                    "time": existing["attendance_time"],
                    "status": existing["status"],
                    "duplicate": True,
                }
                return (
                    False,
                    f"Attendance already marked today for {student['name']} at {existing['attendance_time']}.",
                    info,
                )

            try:
                cursor = conn.execute(
                    """
                    INSERT INTO Attendance (student_id, attendance_date, attendance_time, status, confidence)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        student_id,
                        att_date,
                        att_time,
                        valid_status,
                        round(float(confidence), 2) if confidence is not None else None,
                    ),
                )
            except sqlite3.IntegrityError:
                return (
                    False,
                    f"Attendance already marked today for {student['name']}.",
                    {"student_id": student_id, "name": student["name"], "duplicate": True},
                )

            info = {
                "attendance_id": cursor.lastrowid,
                "student_id": student["student_id"],
                "name": student["name"],
                "roll_number": student["roll_number"],
                "department": student["department"],
                "class_name": student["class_name"],
                "date": att_date,
                "time": att_time,
                "status": valid_status,
                "confidence": confidence,
                "duplicate": False,
            }
            return (
                True,
                f"Attendance marked for {student['name']} ({student['student_id']}) at {att_time}.",
                info,
            )

    def get_dashboard_stats(self, target_date: Optional[str] = None) -> Dict[str, int]:
        """Return KPI card statistics for the main dashboard."""
        day = target_date or date.today().strftime("%Y-%m-%d")
        with db_session(self.db_path) as conn:
            total_students = conn.execute("SELECT COUNT(*) AS c FROM Students").fetchone()["c"]
            present_today = conn.execute(
                """
                SELECT COUNT(DISTINCT student_id) AS c
                FROM Attendance
                WHERE attendance_date = ? AND status IN ('Present', 'Late')
                """,
                (day,),
            ).fetchone()["c"]
            total_records = conn.execute("SELECT COUNT(*) AS c FROM Attendance").fetchone()["c"]

        absent_today = max(0, int(total_students) - int(present_today))
        return {
            "total_students": int(total_students),
            "present_today": int(present_today),
            "absent_today": int(absent_today),
            "total_records": int(total_records),
        }

    def get_attendance_records(
        self,
        search_query: str = "",
        exact_date: str = "",
        month: str = "",
        class_name: str = "",
        department: str = "",
        start_date: str = "",
        end_date: str = "",
        limit: int = 500,
    ) -> List[Dict[str, Any]]:
        """Query joined attendance + student records with flexible filters."""
        clauses: List[str] = []
        params: List[Any] = []

        if search_query and search_query.strip():
            like = f"%{search_query.strip()}%"
            clauses.append("(s.name LIKE ? OR s.student_id LIKE ? OR s.roll_number LIKE ?)")
            params.extend([like, like, like])

        if exact_date and exact_date.strip():
            clauses.append("a.attendance_date = ?")
            params.append(exact_date.strip())

        if month and month.strip():
            # Expected YYYY-MM
            clauses.append("a.attendance_date LIKE ?")
            params.append(f"{month.strip()}%")

        if start_date and start_date.strip():
            clauses.append("a.attendance_date >= ?")
            params.append(start_date.strip())

        if end_date and end_date.strip():
            clauses.append("a.attendance_date <= ?")
            params.append(end_date.strip())

        if class_name and class_name != "All":
            clauses.append("s.class_name = ?")
            params.append(class_name)

        if department and department != "All":
            clauses.append("s.department = ?")
            params.append(department)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT
                a.attendance_id,
                s.student_id,
                s.name,
                s.roll_number,
                s.department,
                s.class_name,
                a.attendance_date,
                a.attendance_time,
                a.status,
                a.confidence
            FROM Attendance a
            INNER JOIN Students s ON s.student_id = a.student_id
            {where_sql}
            ORDER BY a.attendance_date DESC, a.attendance_time DESC
            LIMIT ?
        """
        params.append(int(limit))

        with db_session(self.db_path) as conn:
            rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def get_recent_attendance(self, limit: int = 8) -> List[Dict[str, Any]]:
        """Return the most recent attendance check-ins for the dashboard feed."""
        return self.get_attendance_records(limit=limit)

    def get_distinct_classes(self) -> List[str]:
        """Return distinct class names currently present in the Students table."""
        with db_session(self.db_path) as conn:
            rows = conn.execute(
                "SELECT DISTINCT class_name FROM Students ORDER BY class_name"
            ).fetchall()
        return [r["class_name"] for r in rows if r["class_name"]]

    def get_distinct_months(self) -> List[str]:
        """Return distinct YYYY-MM months present in the Attendance table."""
        with db_session(self.db_path) as conn:
            rows = conn.execute(
                "SELECT DISTINCT SUBSTR(attendance_date, 1, 7) AS m FROM Attendance ORDER BY m DESC"
            ).fetchall()
        return [r["m"] for r in rows if r["m"]]

    def delete_attendance_record(self, attendance_id: int) -> Tuple[bool, str]:
        """Delete a single attendance entry by ID (for admin corrections)."""
        try:
            with db_session(self.db_path) as conn:
                cur = conn.execute(
                    "DELETE FROM Attendance WHERE attendance_id = ?", (int(attendance_id),)
                )
                if cur.rowcount == 0:
                    return False, "Attendance record not found."
            return True, "Attendance record deleted."
        except DatabaseError as exc:
            return False, f"Failed to delete record: {exc}"
