"""
Attendance Records Page:
- View Student ID, Name, Roll Number, Date, Time, Status, Confidence
- Search by student name / ID / roll number
- Filter by exact date, month (YYYY-MM), or class
- Quick view toggles: All Records / Daily Attendance / Monthly Attendance
- Delete mistaken entry (admin correction)
- Prevents duplicate entries via backend DB constraint
"""

from __future__ import annotations

from datetime import date
from tkinter import messagebox
from typing import Callable, Optional

import customtkinter as ctk

from config import CLASSES
from gui.styles import COLORS, font
from gui.widgets import DataTable, PageHeader, StatusBanner
from modules.attendance import AttendanceService
from modules.student_management import StudentManagementService


class AttendancePage(ctk.CTkFrame):
    """Attendance log viewer and filter dashboard."""

    def __init__(
        self,
        master: ctk.CTkBaseClass,
        attendance_service: AttendanceService,
        mgmt_service: StudentManagementService,
        on_data_changed: Optional[Callable[[], None]] = None,
    ) -> None:
        super().__init__(master, fg_color="transparent")
        self.attendance_service = attendance_service
        self.mgmt_service = mgmt_service
        self.on_data_changed = on_data_changed
        self._mode = "daily"  # "daily" | "monthly" | "all"
        self._build_ui()

    def _build_ui(self) -> None:
        self.grid_rowconfigure(3, weight=1)
        self.grid_columnconfigure(0, weight=1)

        header = PageHeader(
            self,
            title="Attendance Records",
            subtitle="Search and filter daily, monthly, and historical student attendance.",
        )
        header.grid(row=0, column=0, sticky="ew", pady=(0, 10))

        # Mode segmented buttons
        self.mode_seg = ctk.CTkSegmentedButton(
            header.actions_frame,
            values=["Daily", "Monthly", "All Records"],
            command=self._on_mode_change,
            font=font(12, "bold"),
            height=36,
        )
        self.mode_seg.set("Daily")
        self.mode_seg.pack(side="left", padx=(0, 8))

        ctk.CTkButton(
            header.actions_frame,
            text="↻  Refresh",
            height=36,
            width=100,
            corner_radius=9,
            font=font(12, "bold"),
            fg_color=COLORS["card_bg"],
            text_color=COLORS["text_primary"],
            border_width=1,
            border_color=COLORS["border"],
            command=self.refresh,
        ).pack(side="left")

        banner_wrap = ctk.CTkFrame(self, fg_color="transparent")
        banner_wrap.grid(row=1, column=0, sticky="ew")
        self.banner = StatusBanner(banner_wrap)

        # Filter Toolbar
        toolbar = ctk.CTkFrame(
            self,
            fg_color=COLORS["card_bg"],
            corner_radius=12,
            border_width=1,
            border_color=COLORS["border"],
        )
        toolbar.grid(row=2, column=0, sticky="ew", pady=(0, 10))

        self.search_entry = ctk.CTkEntry(
            toolbar,
            placeholder_text="Search student name, ID, or roll...",
            height=36,
            width=250,
            corner_radius=8,
            font=font(12),
        )
        self.search_entry.pack(side="left", padx=(12, 8), pady=10)
        self.search_entry.bind("<KeyRelease>", lambda _e: self.refresh())

        self.date_label = ctk.CTkLabel(toolbar, text="Date:", font=font(12, "bold"), text_color=COLORS["text_secondary"])
        self.date_label.pack(side="left", padx=(6, 4))

        self.date_entry = ctk.CTkEntry(
            toolbar,
            placeholder_text="YYYY-MM-DD",
            height=36,
            width=125,
            corner_radius=8,
            font=font(12),
        )
        self.date_entry.insert(0, date.today().strftime("%Y-%m-%d"))
        self.date_entry.pack(side="left", padx=(0, 8), pady=10)
        self.date_entry.bind("<Return>", lambda _e: self.refresh())

        ctk.CTkLabel(toolbar, text="Class:", font=font(12, "bold"), text_color=COLORS["text_secondary"]).pack(side="left", padx=(6, 4))
        self.class_filter = ctk.CTkComboBox(
            toolbar,
            values=["All"] + CLASSES,
            height=36,
            width=130,
            corner_radius=8,
            command=lambda _v: self.refresh(),
        )
        self.class_filter.set("All")
        self.class_filter.pack(side="left", padx=(0, 8), pady=10)

        ctk.CTkButton(
            toolbar,
            text="Apply",
            height=36,
            width=76,
            corner_radius=8,
            font=font(12, "bold"),
            fg_color=COLORS["primary"],
            command=self.refresh,
        ).pack(side="left", padx=4)

        self.count_label = ctk.CTkLabel(
            toolbar,
            text="0 records",
            font=font(12, "bold"),
            text_color=COLORS["text_secondary"],
        )
        self.count_label.pack(side="right", padx=14)

        # Table
        columns = [
            ("student_id", "Student ID", 115, "w"),
            ("name", "Student Name", 180, "w"),
            ("roll_number", "Roll Number", 120, "center"),
            ("class_name", "Class/Year", 100, "center"),
            ("attendance_date", "Date", 110, "center"),
            ("attendance_time", "Time", 95, "center"),
            ("status", "Status", 95, "center"),
            ("confidence", "Match %", 85, "center"),
        ]
        self.table = DataTable(
            self,
            columns=columns,
            on_select=lambda r: self.del_btn.configure(state="normal" if r else "disabled"),
        )
        self.table.grid(row=3, column=0, sticky="nsew", pady=(0, 10))

        # Bottom Action Row
        bottom = ctk.CTkFrame(self, fg_color="transparent")
        bottom.grid(row=4, column=0, sticky="ew")

        ctk.CTkButton(
            bottom,
            text="+ Manual Check-In",
            height=36,
            corner_radius=9,
            font=font(12, "bold"),
            fg_color=COLORS["success"],
            hover_color=COLORS["success_hover"],
            command=self._open_manual_mark_dialog,
        ).pack(side="left")

        self.del_btn = ctk.CTkButton(
            bottom,
            text="Delete Selected Entry",
            height=36,
            corner_radius=9,
            font=font(12, "bold"),
            fg_color=COLORS["danger"],
            hover_color=COLORS["danger_hover"],
            state="disabled",
            command=self._delete_selected,
        )
        self.del_btn.pack(side="right")

    def on_show(self) -> None:
        self.refresh()

    def on_hide(self) -> None:
        pass

    def _on_mode_change(self, value: str) -> None:
        if value == "Daily":
            self._mode = "daily"
            self.date_label.configure(text="Date:")
            self.date_entry.configure(state="normal", placeholder_text="YYYY-MM-DD")
            self.date_entry.delete(0, "end")
            self.date_entry.insert(0, date.today().strftime("%Y-%m-%d"))
        elif value == "Monthly":
            self._mode = "monthly"
            self.date_label.configure(text="Month:")
            self.date_entry.configure(state="normal", placeholder_text="YYYY-MM")
            self.date_entry.delete(0, "end")
            self.date_entry.insert(0, date.today().strftime("%Y-%m"))
        else:
            self._mode = "all"
            self.date_label.configure(text="Filter:")
            self.date_entry.delete(0, "end")
            self.date_entry.configure(state="disabled")
        self.refresh()

    def refresh(self) -> None:
        search = self.search_entry.get().strip()
        cls = self.class_filter.get()
        filter_val = self.date_entry.get().strip()

        exact_date = filter_val if self._mode == "daily" else ""
        month = filter_val if self._mode == "monthly" else ""

        rows = self.attendance_service.get_attendance_records(
            search_query=search,
            exact_date=exact_date,
            month=month,
            class_name=cls,
            limit=1000,
        )
        # Format confidence cleanly
        for r in rows:
            conf = r.get("confidence")
            r["confidence"] = f"{float(conf):.1f}%" if conf is not None else "Manual"

        self.table.set_rows(rows)
        self.count_label.configure(text=f"{len(rows)} record{'s' if len(rows) != 1 else ''}")
        self.del_btn.configure(state="disabled")

    def _delete_selected(self) -> None:
        row = self.table.get_selected_row()
        if not row:
            return
        if not messagebox.askyesno(
            "Delete Attendance Record",
            f"Remove attendance entry for {row['name']} on {row['attendance_date']}?",
            parent=self,
        ):
            return
        ok, msg = self.attendance_service.delete_attendance_record(int(row["attendance_id"]))
        self.banner.show(msg, "success" if ok else "error")
        self.refresh()
        if ok and self.on_data_changed:
            self.on_data_changed()

    def _open_manual_mark_dialog(self) -> None:
        students = self.mgmt_service.get_all_students()
        if not students:
            self.banner.show("No registered students found. Register a student first.", "warning")
            return

        dlg = ctk.CTkToplevel(self)
        dlg.title("Manual Attendance Check-In")
        dlg.geometry("420x320")
        dlg.resizable(False, False)
        dlg.grab_set()

        card = ctk.CTkFrame(dlg, fg_color=COLORS["card_bg"], corner_radius=14)
        card.pack(fill="both", expand=True, padx=14, pady=14)

        ctk.CTkLabel(card, text="Mark Attendance Manually", font=font(17, "bold"), text_color=COLORS["text_primary"]).pack(pady=(16, 12))

        student_map = {f"{s['name']} ({s['student_id']})": s["student_id"] for s in students}
        ctk.CTkLabel(card, text="Student", font=font(12, "bold"), anchor="w").pack(fill="x", padx=20)
        stu_combo = ctk.CTkComboBox(card, values=list(student_map.keys()), height=36)
        stu_combo.pack(fill="x", padx=20, pady=(2, 10))

        ctk.CTkLabel(card, text="Date (YYYY-MM-DD)", font=font(12, "bold"), anchor="w").pack(fill="x", padx=20)
        dt_entry = ctk.CTkEntry(card, height=36)
        dt_entry.insert(0, date.today().strftime("%Y-%m-%d"))
        dt_entry.pack(fill="x", padx=20, pady=(2, 10))

        ctk.CTkLabel(card, text="Status", font=font(12, "bold"), anchor="w").pack(fill="x", padx=20)
        st_combo = ctk.CTkComboBox(card, values=["Present", "Late", "Absent"], height=36)
        st_combo.set("Present")
        st_combo.pack(fill="x", padx=20, pady=(2, 14))

        def submit():
            sid = student_map[stu_combo.get()]
            ok, msg, _info = self.attendance_service.mark_attendance(
                student_id=sid,
                status=st_combo.get(),
                confidence=None,
                attendance_date=dt_entry.get().strip(),
            )
            dlg.destroy()
            self.banner.show(msg, "success" if ok else "warning")
            self.refresh()
            if ok and self.on_data_changed:
                self.on_data_changed()

        ctk.CTkButton(card, text="Save Attendance", height=38, fg_color=COLORS["success"], command=submit).pack(fill="x", padx=20)
