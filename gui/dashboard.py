"""
Main Dashboard Window & Sidebar Navigation Shell.
Integrates all pages:
- Dashboard (4 KPI cards + quick actions + recent attendance table)
- Register Student
- Face Recognition
- Manage Students
- Attendance Records
- Reports
- Settings
- Logout / Exit
"""

from __future__ import annotations

from datetime import datetime
from typing import Callable, Dict, Optional

import customtkinter as ctk

from config import APP_SHORT_NAME, APP_VERSION
from gui.attendance_page import AttendancePage
from gui.recognition_page import RecognitionPage
from gui.registration_page import RegistrationPage
from gui.reports_page import ReportsPage
from gui.settings_page import SettingsPage
from gui.students_page import StudentsPage
from gui.styles import COLORS, configure_treeview_theme, font
from gui.widgets import DataTable, PageHeader, StatCard
from modules.attendance import AttendanceService
from modules.auth import AdminSession, AuthService
from modules.face_recognition import RealTimeRecognizer
from modules.reports import ReportService
from modules.student_management import StudentManagementService
from modules.student_registration import StudentRegistrationService


class DashboardHomePage(ctk.CTkFrame):
    """Overview landing page showing live KPI cards and recent check-ins."""

    def __init__(
        self,
        master: ctk.CTkBaseClass,
        attendance_service: AttendanceService,
        navigate_to: Callable[[str], None],
        admin_name: str,
    ) -> None:
        super().__init__(master, fg_color="transparent")
        self.attendance_service = attendance_service
        self.navigate_to = navigate_to
        self.admin_name = admin_name
        self._build_ui()

    def _build_ui(self) -> None:
        self.grid_rowconfigure(3, weight=1)
        self.grid_columnconfigure(0, weight=1)

        header = PageHeader(
            self,
            title=f"Welcome back, {self.admin_name}",
            subtitle=datetime.now().strftime("Today is %A, %B %d, %Y"),
        )
        header.grid(row=0, column=0, sticky="ew", pady=(0, 14))

        ctk.CTkButton(
            header.actions_frame,
            text="▶  Start Face Recognition",
            height=40,
            corner_radius=10,
            font=font(13, "bold"),
            fg_color=COLORS["success"],
            hover_color=COLORS["success_hover"],
            command=lambda: self.navigate_to("recognition"),
        ).pack(side="left", padx=(0, 8))

        ctk.CTkButton(
            header.actions_frame,
            text="+ Register Student",
            height=40,
            corner_radius=10,
            font=font(13, "bold"),
            fg_color=COLORS["primary"],
            hover_color=COLORS["primary_hover"],
            command=lambda: self.navigate_to("register"),
        ).pack(side="left")

        # 4 KPI Cards
        kpi_grid = ctk.CTkFrame(self, fg_color="transparent")
        kpi_grid.grid(row=1, column=0, sticky="ew", pady=(0, 16))
        for col in range(4):
            kpi_grid.grid_columnconfigure(col, weight=1, uniform="kpi")

        self.card_total = StatCard(
            kpi_grid,
            title="TOTAL REGISTERED STUDENTS",
            value="0",
            caption="Enrolled with FaceNet512",
            icon_text="👥",
            accent_color=COLORS["primary"],
            soft_bg=COLORS["info_soft"],
        )
        self.card_total.grid(row=0, column=0, sticky="ew", padx=(0, 8))

        self.card_present = StatCard(
            kpi_grid,
            title="ATTENDANCE TODAY",
            value="0",
            caption="Marked present today",
            icon_text="✓",
            accent_color=COLORS["success"],
            soft_bg=COLORS["success_soft"],
        )
        self.card_present.grid(row=0, column=1, sticky="ew", padx=8)

        self.card_absent = StatCard(
            kpi_grid,
            title="ABSENT STUDENTS TODAY",
            value="0",
            caption="Not yet checked in",
            icon_text="✕",
            accent_color=COLORS["danger"],
            soft_bg=COLORS["danger_soft"],
        )
        self.card_absent.grid(row=0, column=2, sticky="ew", padx=8)

        self.card_records = StatCard(
            kpi_grid,
            title="TOTAL ATTENDANCE RECORDS",
            value="0",
            caption="Stored in SQLite database",
            icon_text="📊",
            accent_color=COLORS["purple"],
            soft_bg=COLORS["purple_soft"],
        )
        self.card_records.grid(row=0, column=3, sticky="ew", padx=(8, 0))

        # Quick Navigation Banner
        quick_card = ctk.CTkFrame(
            self,
            fg_color=COLORS["card_bg"],
            corner_radius=12,
            border_width=1,
            border_color=COLORS["border"],
        )
        quick_card.grid(row=2, column=0, sticky="ew", pady=(0, 14))

        ctk.CTkLabel(
            quick_card,
            text="Quick Actions",
            font=font(13, "bold"),
            text_color=COLORS["text_primary"],
        ).pack(side="left", padx=(16, 14), pady=12)

        for label, target in (
            ("Manage Students", "students"),
            ("Attendance Log", "attendance"),
            ("Export Reports", "reports"),
            ("Camera & Threshold Settings", "settings"),
        ):
            ctk.CTkButton(
                quick_card,
                text=label,
                height=34,
                corner_radius=8,
                font=font(12, "bold"),
                fg_color=COLORS["card_alt"],
                text_color=COLORS["text_primary"],
                hover_color=COLORS["border"],
                command=lambda t=target: self.navigate_to(t),
            ).pack(side="left", padx=5, pady=10)

        # Recent Attendance Table
        recent_wrap = ctk.CTkFrame(self, fg_color="transparent")
        recent_wrap.grid(row=3, column=0, sticky="nsew")
        recent_wrap.grid_rowconfigure(1, weight=1)
        recent_wrap.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            recent_wrap,
            text="Recent Attendance Check-Ins",
            font=font(15, "bold"),
            text_color=COLORS["text_primary"],
            anchor="w",
        ).grid(row=0, column=0, sticky="w", pady=(0, 6))

        columns = [
            ("student_id", "Student ID", 120, "w"),
            ("name", "Student Name", 200, "w"),
            ("roll_number", "Roll Number", 120, "center"),
            ("class_name", "Class/Year", 110, "center"),
            ("attendance_date", "Date", 110, "center"),
            ("attendance_time", "Time", 95, "center"),
            ("status", "Status", 95, "center"),
        ]
        self.recent_table = DataTable(recent_wrap, columns=columns, height=8)
        self.recent_table.grid(row=1, column=0, sticky="nsew")

    def on_show(self) -> None:
        self.refresh()

    def on_hide(self) -> None:
        pass

    def refresh(self) -> None:
        stats = self.attendance_service.get_dashboard_stats()
        total = stats["total_students"]
        present = stats["present_today"]
        pct = (present / total * 100.0) if total > 0 else 0.0

        self.card_total.set_value(str(total), "Enrolled with FaceNet512")
        self.card_present.set_value(str(present), f"{pct:.1f}% attendance rate today")
        self.card_absent.set_value(str(stats["absent_today"]), "Not yet checked in today")
        self.card_records.set_value(str(stats["total_records"]), "All-time SQLite records")

        recent = self.attendance_service.get_recent_attendance(limit=12)
        self.recent_table.set_rows(recent)


class DashboardShell(ctk.CTkFrame):
    """Main desktop application shell holding sidebar navigation and all feature pages."""

    NAV_ITEMS = [
        ("dashboard", "🏠   Dashboard"),
        ("register", "➕   Register Student"),
        ("recognition", "📷   Face Recognition"),
        ("students", "👥   Manage Students"),
        ("attendance", "📋   Attendance Records"),
        ("reports", "📊   Reports"),
        ("settings", "⚙   Settings"),
    ]

    def __init__(
        self,
        master: ctk.CTk,
        auth_service: AuthService,
        session: AdminSession,
        on_logout: Callable[[], None],
        on_exit: Callable[[], None],
    ) -> None:
        super().__init__(master, fg_color=COLORS["bg_main"])
        self.auth_service = auth_service
        self.session = session
        self.on_logout = on_logout
        self.on_exit = on_exit

        # Shared Backend Services
        self.attendance_service = AttendanceService()
        self.reg_service = StudentRegistrationService()
        self.mgmt_service = StudentManagementService()
        self.report_service = ReportService()
        self.recognizer = RealTimeRecognizer(attendance_service=self.attendance_service)

        self._nav_buttons: Dict[str, ctk.CTkButton] = {}
        self._pages: Dict[str, ctk.CTkFrame] = {}
        self._current_key: Optional[str] = None

        self._build_layout()
        self.show_page("dashboard")

    def _build_layout(self) -> None:
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=1)

        # Sidebar
        sidebar = ctk.CTkFrame(self, width=238, corner_radius=0, fg_color=COLORS["sidebar_bg"])
        sidebar.grid(row=0, column=0, sticky="nsew")
        sidebar.grid_propagate(False)

        brand = ctk.CTkFrame(sidebar, fg_color="transparent")
        brand.pack(fill="x", padx=18, pady=(22, 18))
        ctk.CTkLabel(brand, text="🎓", font=font(28, "bold"), text_color="#FFFFFF").pack(side="left", padx=(0, 8))
        brand_text = ctk.CTkFrame(brand, fg_color="transparent")
        brand_text.pack(side="left", fill="x")
        ctk.CTkLabel(brand_text, text=APP_SHORT_NAME, font=font(16, "bold"), text_color="#FFFFFF", anchor="w").pack(anchor="w")
        ctk.CTkLabel(brand_text, text=f"v{APP_VERSION} • FaceNet512", font=font(10), text_color="#94A3B8", anchor="w").pack(anchor="w")

        ctk.CTkFrame(sidebar, height=1, fg_color="#1E293B").pack(fill="x", padx=14, pady=(0, 12))

        for key, label in self.NAV_ITEMS:
            btn = ctk.CTkButton(
                sidebar,
                text=label,
                anchor="w",
                height=42,
                corner_radius=10,
                font=font(13, "bold"),
                fg_color="transparent",
                text_color=COLORS["sidebar_text"],
                hover_color=COLORS["sidebar_hover"],
                command=lambda k=key: self.show_page(k),
            )
            btn.pack(fill="x", padx=12, pady=3)
            self._nav_buttons[key] = btn

        # Bottom Admin & Exit Controls
        bottom = ctk.CTkFrame(sidebar, fg_color="transparent")
        bottom.pack(side="bottom", fill="x", padx=12, pady=16)

        ctk.CTkFrame(bottom, height=1, fg_color="#1E293B").pack(fill="x", pady=(0, 10))
        ctk.CTkLabel(
            bottom,
            text=f"Signed in as: {self.session.username}",
            font=font(11),
            text_color="#94A3B8",
            anchor="w",
        ).pack(fill="x", padx=6, pady=(0, 8))

        ctk.CTkButton(
            bottom,
            text="↪   Logout",
            anchor="w",
            height=38,
            corner_radius=9,
            font=font(12, "bold"),
            fg_color="#1E293B",
            text_color="#E2E8F0",
            hover_color="#334155",
            command=self._handle_logout,
        ).pack(fill="x", pady=(0, 6))

        ctk.CTkButton(
            bottom,
            text="⏻   Exit",
            anchor="w",
            height=38,
            corner_radius=9,
            font=font(12, "bold"),
            fg_color="#450A0A",
            text_color="#FCA5A5",
            hover_color="#7F1D1D",
            command=self._handle_exit,
        ).pack(fill="x")

        # Main Content Area
        self.content = ctk.CTkFrame(self, fg_color="transparent")
        self.content.grid(row=0, column=1, sticky="nsew", padx=22, pady=18)
        self.content.grid_rowconfigure(0, weight=1)
        self.content.grid_columnconfigure(0, weight=1)

        # Instantiate All Pages
        self._pages["dashboard"] = DashboardHomePage(
            self.content,
            attendance_service=self.attendance_service,
            navigate_to=self.show_page,
            admin_name=self.session.full_name,
        )
        self._pages["register"] = RegistrationPage(
            self.content,
            reg_service=self.reg_service,
            on_student_registered=self._on_data_mutated,
        )
        self._pages["recognition"] = RecognitionPage(
            self.content,
            recognizer=self.recognizer,
            on_attendance_marked=self._on_data_mutated,
        )
        self._pages["students"] = StudentsPage(
            self.content,
            mgmt_service=self.mgmt_service,
            on_data_changed=self._on_data_mutated,
        )
        self._pages["attendance"] = AttendancePage(
            self.content,
            attendance_service=self.attendance_service,
            mgmt_service=self.mgmt_service,
            on_data_changed=self._on_data_mutated,
        )
        self._pages["reports"] = ReportsPage(
            self.content,
            report_service=self.report_service,
            mgmt_service=self.mgmt_service,
        )
        self._pages["settings"] = SettingsPage(
            self.content,
            auth_service=self.auth_service,
            on_settings_saved=lambda: self.recognizer.refresh_settings(),
            on_theme_changed=self._apply_theme,
        )

    def show_page(self, key: str) -> None:
        if key not in self._pages:
            return
        if self._current_key and self._current_key in self._pages:
            prev_page = self._pages[self._current_key]
            if hasattr(prev_page, "on_hide"):
                prev_page.on_hide()
            prev_page.grid_forget()

        self._current_key = key
        for nav_key, btn in self._nav_buttons.items():
            if nav_key == key:
                btn.configure(fg_color=COLORS["sidebar_active"], text_color=COLORS["sidebar_text_active"])
            else:
                btn.configure(fg_color="transparent", text_color=COLORS["sidebar_text"])

        page = self._pages[key]
        page.grid(row=0, column=0, sticky="nsew")
        if hasattr(page, "on_show"):
            page.on_show()

    def _on_data_mutated(self) -> None:
        self.recognizer.reload_gallery()
        dash = self._pages.get("dashboard")
        if isinstance(dash, DashboardHomePage) and self._current_key == "dashboard":
            dash.refresh()

    def _apply_theme(self, mode: str) -> None:
        ctk.set_appearance_mode(mode)
        configure_treeview_theme(mode)
        # Re-tint active stripe tags inside visible tables
        dash = self._pages.get("dashboard")
        if isinstance(dash, DashboardHomePage):
            dash.recent_table.refresh_theme()
        stu = self._pages.get("students")
        if isinstance(stu, StudentsPage):
            stu.table.refresh_theme()
        att = self._pages.get("attendance")
        if isinstance(att, AttendancePage):
            att.table.refresh_theme()

    def shutdown_resources(self) -> None:
        """Guarantee webcam threads stop cleanly before destroying window."""
        for page in self._pages.values():
            if hasattr(page, "on_hide"):
                try:
                    page.on_hide()
                except Exception:
                    pass

    def _handle_logout(self) -> None:
        self.shutdown_resources()
        self.auth_service.logout()
        self.on_logout()

    def _handle_exit(self) -> None:
        self.shutdown_resources()
        self.on_exit()
