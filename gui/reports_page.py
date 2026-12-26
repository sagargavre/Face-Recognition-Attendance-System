"""
Reports & Export Page:
- Generate Daily, Weekly, Monthly, and Individual Student reports
- Attendance percentage calculation
- Live preview table
- Export to CSV and formatted Excel (.xlsx)
- Open exports folder directly in Windows File Explorer
"""

from __future__ import annotations

import os
import platform
import subprocess
from datetime import date
from typing import Dict, List, Optional

import customtkinter as ctk
import pandas as pd

from config import CLASSES, EXPORTS_DIR
from gui.styles import COLORS, font
from gui.widgets import DataTable, PageHeader, StatusBanner
from modules.reports import ReportService
from modules.student_management import StudentManagementService


class ReportsPage(ctk.CTkFrame):
    """Analytics and CSV/Excel export page."""

    def __init__(
        self,
        master: ctk.CTkBaseClass,
        report_service: ReportService,
        mgmt_service: StudentManagementService,
    ) -> None:
        super().__init__(master, fg_color="transparent")
        self.report_service = report_service
        self.mgmt_service = mgmt_service
        self._current_df: pd.DataFrame = pd.DataFrame()
        self._student_map: Dict[str, str] = {}
        self._active_table: Optional[DataTable] = None
        self._build_ui()

    def _build_ui(self) -> None:
        self.grid_rowconfigure(4, weight=1)
        self.grid_columnconfigure(0, weight=1)

        header = PageHeader(
            self,
            title="Reports & Export",
            subtitle="Generate daily, weekly, monthly, and individual attendance reports and export to CSV or Excel.",
        )
        header.grid(row=0, column=0, sticky="ew", pady=(0, 10))

        ctk.CTkButton(
            header.actions_frame,
            text="Open Exports Folder",
            height=36,
            corner_radius=9,
            font=font(12, "bold"),
            fg_color=COLORS["card_bg"],
            text_color=COLORS["text_primary"],
            border_width=1,
            border_color=COLORS["border"],
            command=self._open_exports_folder,
        ).pack(side="left")

        banner_wrap = ctk.CTkFrame(self, fg_color="transparent")
        banner_wrap.grid(row=1, column=0, sticky="ew")
        self.banner = StatusBanner(banner_wrap)

        # Report Controls Card
        controls = ctk.CTkFrame(
            self,
            fg_color=COLORS["card_bg"],
            corner_radius=12,
            border_width=1,
            border_color=COLORS["border"],
        )
        controls.grid(row=2, column=0, sticky="ew", pady=(0, 10))

        self.type_combo = ctk.CTkComboBox(
            controls,
            values=["Daily Report", "Weekly Report", "Monthly Report", "Individual Student"],
            width=185,
            height=38,
            corner_radius=9,
            font=font(12, "bold"),
            command=lambda _v: self._update_param_controls(),
        )
        self.type_combo.set("Daily Report")
        self.type_combo.pack(side="left", padx=(12, 8), pady=12)

        self.param_label = ctk.CTkLabel(controls, text="Date:", font=font(12, "bold"), text_color=COLORS["text_secondary"])
        self.param_label.pack(side="left", padx=(4, 4))

        self.param_entry = ctk.CTkEntry(controls, width=130, height=38, corner_radius=9, font=font(12))
        self.param_entry.insert(0, date.today().strftime("%Y-%m-%d"))
        self.param_entry.pack(side="left", padx=(0, 8), pady=12)

        self.student_combo = ctk.CTkComboBox(controls, values=["(No students)"], width=220, height=38, corner_radius=9)

        self.class_combo = ctk.CTkComboBox(controls, values=["All"] + CLASSES, width=130, height=38, corner_radius=9)
        self.class_combo.set("All")
        self.class_combo.pack(side="left", padx=(0, 8), pady=12)

        ctk.CTkButton(
            controls,
            text="Generate Report",
            height=38,
            corner_radius=9,
            font=font(12, "bold"),
            fg_color=COLORS["primary"],
            hover_color=COLORS["primary_hover"],
            command=self._generate_report,
        ).pack(side="left", padx=6)

        # Summary Strip
        self.summary_label = ctk.CTkLabel(
            self,
            text="Select report parameters and click 'Generate Report'.",
            font=font(12, "bold"),
            text_color=COLORS["text_secondary"],
            anchor="w",
        )
        self.summary_label.grid(row=3, column=0, sticky="ew", pady=(0, 6))

        # Dynamic Table Container
        self.table_container = ctk.CTkFrame(self, fg_color="transparent")
        self.table_container.grid(row=4, column=0, sticky="nsew", pady=(0, 10))
        self.table_container.grid_rowconfigure(0, weight=1)
        self.table_container.grid_columnconfigure(0, weight=1)

        # Export Buttons Row
        export_row = ctk.CTkFrame(self, fg_color="transparent")
        export_row.grid(row=5, column=0, sticky="ew")

        self.csv_btn = ctk.CTkButton(
            export_row,
            text="⬇  Export to CSV",
            height=40,
            width=165,
            corner_radius=9,
            font=font(13, "bold"),
            fg_color=COLORS["success"],
            hover_color=COLORS["success_hover"],
            state="disabled",
            command=self._export_csv,
        )
        self.csv_btn.pack(side="left", padx=(0, 10))

        self.excel_btn = ctk.CTkButton(
            export_row,
            text="⬇  Export to Excel (.xlsx)",
            height=40,
            width=210,
            corner_radius=9,
            font=font(13, "bold"),
            fg_color=COLORS["purple"],
            state="disabled",
            command=self._export_excel,
        )
        self.excel_btn.pack(side="left")

    def on_show(self) -> None:
        self._reload_students_dropdown()
        self._generate_report()

    def on_hide(self) -> None:
        pass

    def _reload_students_dropdown(self) -> None:
        students = self.mgmt_service.get_all_students()
        self._student_map = {f"{s['name']} ({s['student_id']})": s["student_id"] for s in students}
        labels = list(self._student_map.keys()) or ["(No students)"]
        self.student_combo.configure(values=labels)
        if self.student_combo.get() not in labels:
            self.student_combo.set(labels[0])

    def _update_param_controls(self) -> None:
        rtype = self.type_combo.get()
        if rtype == "Individual Student":
            self._reload_students_dropdown()
            self.param_entry.pack_forget()
            self.class_combo.pack_forget()
            self.param_label.configure(text="Student:")
            self.student_combo.pack(side="left", padx=(0, 8), pady=12, after=self.param_label)
        else:
            self.student_combo.pack_forget()
            if not self.param_entry.winfo_ismapped():
                self.param_entry.pack(side="left", padx=(0, 8), pady=12, after=self.param_label)
            if not self.class_combo.winfo_ismapped():
                self.class_combo.pack(side="left", padx=(0, 8), pady=12, after=self.param_entry)

            self.param_entry.delete(0, "end")
            if rtype == "Monthly Report":
                self.param_label.configure(text="Month:")
                self.param_entry.insert(0, date.today().strftime("%Y-%m"))
            else:
                self.param_label.configure(text="End Date:" if rtype == "Weekly Report" else "Date:")
                self.param_entry.insert(0, date.today().strftime("%Y-%m-%d"))

    def _generate_report(self) -> None:
        rtype = self.type_combo.get()
        cls = self.class_combo.get()
        param = self.param_entry.get().strip()

        try:
            if rtype == "Daily Report":
                df = self.report_service.daily_report(target_date=param or None, class_name=cls)
                present = int((df["Status"].isin(["Present", "Late"])).sum()) if not df.empty else 0
                total = len(df)
                pct = (present / total * 100.0) if total > 0 else 0.0
                self.summary_label.configure(
                    text=f"Daily Report ({param})  •  Present: {present} / {total}  •  Attendance Rate: {pct:.1f}%"
                )
            elif rtype == "Weekly Report":
                df = self.report_service.weekly_report(end_date=param or None, class_name=cls)
                avg_pct = float(df["Attendance (%)"].mean()) if not df.empty else 0.0
                self.summary_label.configure(
                    text=f"Weekly Report (ending {param})  •  Students: {len(df)}  •  Avg Attendance: {avg_pct:.1f}%"
                )
            elif rtype == "Monthly Report":
                df = self.report_service.monthly_report(year_month=param or None, class_name=cls)
                avg_pct = float(df["Attendance (%)"].mean()) if not df.empty else 0.0
                self.summary_label.configure(
                    text=f"Monthly Report ({param})  •  Students: {len(df)}  •  Avg Attendance: {avg_pct:.1f}%"
                )
            else:
                label = self.student_combo.get()
                sid = self._student_map.get(label)
                if not sid:
                    self._current_df = pd.DataFrame()
                    self.summary_label.configure(text="No registered student selected.")
                    self._render_dataframe(self._current_df)
                    return
                df, summary = self.report_service.individual_report(sid)
                self.summary_label.configure(
                    text=(
                        f"{summary.get('name', sid)}  •  Present: {summary.get('days_present', 0)} days  •  "
                        f"Absent: {summary.get('days_absent', 0)} days  •  "
                        f"Attendance: {summary.get('attendance_percentage', 0.0):.1f}%"
                    )
                )

            self._current_df = df
            self._render_dataframe(df)
            has_rows = not df.empty
            self.csv_btn.configure(state="normal" if has_rows else "disabled")
            self.excel_btn.configure(state="normal" if has_rows else "disabled")
            self.banner.clear()
        except ValueError as exc:
            self.banner.show(f"Invalid date format ({exc}). Use YYYY-MM-DD or YYYY-MM.", "error")

    def _render_dataframe(self, df: pd.DataFrame) -> None:
        for child in self.table_container.winfo_children():
            child.destroy()

        if df.empty:
            empty_card = ctk.CTkFrame(self.table_container, fg_color=COLORS["card_bg"], corner_radius=12)
            empty_card.grid(row=0, column=0, sticky="nsew")
            ctk.CTkLabel(
                empty_card,
                text="No records match this report criteria.",
                font=font(13),
                text_color=COLORS["text_muted"],
            ).pack(expand=True, pady=60)
            return

        cols: List[tuple] = []
        for col in df.columns:
            width = 160 if "Name" in col or "Department" in col or "Period" in col else 110
            anchor = "w" if col in ("Student Name", "Department", "Student ID", "Period") else "center"
            cols.append((col, col, width, anchor))

        table = DataTable(self.table_container, columns=cols)
        table.grid(row=0, column=0, sticky="nsew")
        table.set_rows(df.to_dict(orient="records"))
        self._active_table = table

    def _export_prefix(self) -> str:
        return self.type_combo.get().lower().replace(" ", "_")

    def _export_csv(self) -> None:
        if self._current_df.empty:
            return
        try:
            path = self.report_service.export_to_csv(self._current_df, filename_prefix=self._export_prefix())
            self.banner.show(f"CSV report saved to: {path}", "success")
        except Exception as exc:
            self.banner.show(f"CSV export failed: {exc}", "error")

    def _export_excel(self) -> None:
        if self._current_df.empty:
            return
        try:
            path = self.report_service.export_to_excel(
                self._current_df,
                filename_prefix=self._export_prefix(),
                sheet_name=self.type_combo.get(),
            )
            self.banner.show(f"Excel report saved to: {path}", "success")
        except Exception as exc:
            self.banner.show(f"Excel export failed: {exc}", "error")

    @staticmethod
    def _open_exports_folder() -> None:
        EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
        if platform.system() == "Windows":
            os.startfile(str(EXPORTS_DIR))  # type: ignore[attr-defined]
        elif platform.system() == "Darwin":
            subprocess.Popen(["open", str(EXPORTS_DIR)])
        else:
            subprocess.Popen(["xdg-open", str(EXPORTS_DIR)])
