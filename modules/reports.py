"""
Reporting and export module:
- Daily attendance report
- Weekly attendance report
- Monthly attendance report (with attendance percentage per student)
- Individual student attendance report (with attendance percentage)
- Clean CSV and formatted Excel (.xlsx) export using Pandas & OpenPyXL
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd

from config import EXPORTS_DIR
from database.db_connection import db_session
from modules.security import sanitize_filename


class ReportService:
    """Generates attendance DataFrames and exports them to CSV or Excel."""

    def __init__(self, db_path: Optional[Path | str] = None) -> None:
        self.db_path = db_path

    def daily_report(
        self,
        target_date: Optional[str] = None,
        class_name: str = "All",
    ) -> pd.DataFrame:
        """
        Daily attendance roster showing EVERY registered student as Present, Late, or Absent.
        """
        day = (target_date or date.today().strftime("%Y-%m-%d")).strip()
        params = [day]
        where_cls = ""
        if class_name and class_name != "All":
            where_cls = "WHERE s.class_name = ?"
            params.append(class_name)

        sql = f"""
            SELECT
                s.student_id       AS "Student ID",
                s.name             AS "Student Name",
                s.roll_number      AS "Roll Number",
                s.department       AS "Department",
                s.class_name       AS "Class/Year",
                ?                  AS "Date",
                COALESCE(a.attendance_time, '-') AS "Time",
                COALESCE(a.status, 'Absent')     AS "Status",
                ROUND(COALESCE(a.confidence, 0), 1) AS "Confidence (%)"
            FROM Students s
            LEFT JOIN Attendance a
                ON a.student_id = s.student_id AND a.attendance_date = ?
            {where_cls}
            ORDER BY s.name ASC
        """
        query_params = [day, day] + (params[1:] if len(params) > 1 else [])
        with db_session(self.db_path) as conn:
            df = pd.read_sql_query(sql, conn, params=query_params)
        return df

    def weekly_report(
        self,
        end_date: Optional[str] = None,
        class_name: str = "All",
    ) -> pd.DataFrame:
        """7-day attendance summary ending on `end_date` with attendance %."""
        end_dt = (
            datetime.strptime(end_date, "%Y-%m-%d").date()
            if end_date
            else date.today()
        )
        start_dt = end_dt - timedelta(days=6)
        return self._range_summary_report(
            start_dt.strftime("%Y-%m-%d"),
            end_dt.strftime("%Y-%m-%d"),
            class_name=class_name,
        )

    def monthly_report(
        self,
        year_month: Optional[str] = None,
        class_name: str = "All",
    ) -> pd.DataFrame:
        """Monthly attendance summary (YYYY-MM) with attendance % per student."""
        ym = (year_month or date.today().strftime("%Y-%m")).strip()
        year, month = int(ym[:4]), int(ym[5:7])
        start_dt = date(year, month, 1)
        if month == 12:
            end_dt = date(year + 1, 1, 1) - timedelta(days=1)
        else:
            end_dt = date(year, month + 1, 1) - timedelta(days=1)

        return self._range_summary_report(
            start_dt.strftime("%Y-%m-%d"),
            end_dt.strftime("%Y-%m-%d"),
            class_name=class_name,
        )

    def _range_summary_report(
        self,
        start_date: str,
        end_date: str,
        class_name: str = "All",
    ) -> pd.DataFrame:
        with db_session(self.db_path) as conn:
            total_days_row = conn.execute(
                """
                SELECT COUNT(DISTINCT attendance_date) AS days
                FROM Attendance
                WHERE attendance_date BETWEEN ? AND ?
                """,
                (start_date, end_date),
            ).fetchone()
            total_days = int(total_days_row["days"]) if total_days_row else 0

            params = [start_date, end_date]
            where_cls = ""
            if class_name and class_name != "All":
                where_cls = "WHERE s.class_name = ?"
                params.append(class_name)

            sql = f"""
                SELECT
                    s.student_id  AS "Student ID",
                    s.name        AS "Student Name",
                    s.roll_number AS "Roll Number",
                    s.department  AS "Department",
                    s.class_name  AS "Class/Year",
                    COUNT(DISTINCT CASE WHEN a.status IN ('Present', 'Late')
                                        THEN a.attendance_date END) AS "Days Present"
                FROM Students s
                LEFT JOIN Attendance a
                    ON a.student_id = s.student_id
                    AND a.attendance_date BETWEEN ? AND ?
                {where_cls}
                GROUP BY s.student_id
                ORDER BY s.name ASC
            """
            df = pd.read_sql_query(sql, conn, params=params)

        df["Total Recorded Days"] = total_days
        df["Days Absent"] = (total_days - df["Days Present"]).clip(lower=0)
        if total_days > 0:
            df["Attendance (%)"] = ((df["Days Present"] / total_days) * 100.0).round(2)
        else:
            df["Attendance (%)"] = 0.0
        df["Period"] = f"{start_date} to {end_date}"
        return df

    def individual_report(self, student_id: str) -> Tuple[pd.DataFrame, dict]:
        """
        Return full attendance history DataFrame and summary dict for one student.
        """
        with db_session(self.db_path) as conn:
            student = conn.execute(
                "SELECT student_id, name, roll_number, department, class_name, email FROM Students WHERE student_id = ?",
                (student_id,),
            ).fetchone()
            if not student:
                return pd.DataFrame(), {}

            total_days = int(
                conn.execute("SELECT COUNT(DISTINCT attendance_date) AS c FROM Attendance").fetchone()["c"]
            )
            df = pd.read_sql_query(
                """
                SELECT
                    s.student_id       AS "Student ID",
                    s.name             AS "Student Name",
                    s.roll_number      AS "Roll Number",
                    a.attendance_date  AS "Date",
                    a.attendance_time  AS "Time",
                    a.status           AS "Status",
                    ROUND(COALESCE(a.confidence, 0), 1) AS "Confidence (%)"
                FROM Attendance a
                INNER JOIN Students s ON s.student_id = a.student_id
                WHERE a.student_id = ?
                ORDER BY a.attendance_date DESC, a.attendance_time DESC
                """,
                conn,
                params=[student_id],
            )

        present_days = int((df["Status"].isin(["Present", "Late"])).sum()) if not df.empty else 0
        absent_days = max(0, total_days - present_days)
        pct = round((present_days / total_days) * 100.0, 2) if total_days > 0 else 0.0

        summary = {
            **dict(student),
            "days_present": present_days,
            "days_absent": absent_days,
            "total_recorded_days": total_days,
            "attendance_percentage": pct,
        }
        return df, summary

    @staticmethod
    def export_to_csv(
        df: pd.DataFrame,
        filename_prefix: str = "attendance_report",
        output_dir: Optional[Path] = None,
    ) -> Path:
        """Export a DataFrame to UTF-8 CSV inside the exports/ directory."""
        target_dir = Path(output_dir) if output_dir else EXPORTS_DIR
        target_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = target_dir / f"{sanitize_filename(filename_prefix)}_{timestamp}.csv"
        df.to_csv(filepath, index=False, encoding="utf-8-sig")
        return filepath

    @staticmethod
    def export_to_excel(
        df: pd.DataFrame,
        filename_prefix: str = "attendance_report",
        sheet_name: str = "Attendance Report",
        output_dir: Optional[Path] = None,
    ) -> Path:
        """Export a DataFrame to a cleanly styled Excel (.xlsx) workbook."""
        from openpyxl.styles import Alignment, Font, PatternFill
        from openpyxl.utils import get_column_letter

        target_dir = Path(output_dir) if output_dir else EXPORTS_DIR
        target_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = target_dir / f"{sanitize_filename(filename_prefix)}_{timestamp}.xlsx"
        safe_sheet = sheet_name[:31] or "Report"

        with pd.ExcelWriter(filepath, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name=safe_sheet)
            ws = writer.sheets[safe_sheet]

            header_fill = PatternFill(start_color="1E3A8A", end_color="1E3A8A", fill_type="solid")
            header_font = Font(color="FFFFFF", bold=True, size=11)
            for col_idx, col_name in enumerate(df.columns, start=1):
                cell = ws.cell(row=1, column=col_idx)
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = Alignment(horizontal="center", vertical="center")

                # Auto-fit column widths
                series_str = df[col_name].astype(str) if not df.empty else pd.Series([], dtype=str)
                max_len = max([len(str(col_name))] + [len(s) for s in series_str.tolist()])
                ws.column_dimensions[get_column_letter(col_idx)].width = min(40, max(14, max_len + 4))

            ws.row_dimensions[1].height = 24
            ws.freeze_panes = "A2"

        return filepath
