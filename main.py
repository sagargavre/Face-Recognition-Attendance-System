"""
Entry point for the AI-Based Face Recognition Student Attendance Management System.

Run with:
    python main.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Ensure project root is always importable regardless of current working directory
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Configure TensorFlow/Keras compatibility before any AI module imports
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import customtkinter as ctk

from config import APP_NAME, load_settings
from database.database_setup import initialize_database
from gui.dashboard import DashboardShell
from gui.login_page import LoginFrame
from gui.styles import configure_treeview_theme
from modules.auth import AdminSession, AuthService


class AttendanceApp(ctk.CTk):
    """Top-level desktop window managing Login <-> Dashboard lifecycle."""

    def __init__(self) -> None:
        super().__init__()

        settings = load_settings()
        appearance = settings.get("appearance_mode", "light")
        ctk.set_appearance_mode(appearance)
        ctk.set_default_color_theme("blue")
        configure_treeview_theme(appearance)

        self.title(APP_NAME)
        self.geometry("1260x760")
        self.minsize(1060, 660)

        self.auth_service = AuthService()
        self._active_shell: DashboardShell | None = None
        self._active_login: LoginFrame | None = None

        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=1)

        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self._show_login()

    def _clear_screen(self) -> None:
        if self._active_shell is not None:
            self._active_shell.shutdown_resources()
            self._active_shell.destroy()
            self._active_shell = None
        if self._active_login is not None:
            self._active_login.destroy()
            self._active_login = None

    def _show_login(self) -> None:
        self._clear_screen()
        self._active_login = LoginFrame(
            self,
            auth_service=self.auth_service,
            on_login_success=self._show_dashboard,
        )
        self._active_login.grid(row=0, column=0, sticky="nsew")

    def _show_dashboard(self, session: AdminSession) -> None:
        self._clear_screen()
        self._active_shell = DashboardShell(
            self,
            auth_service=self.auth_service,
            session=session,
            on_logout=self._show_login,
            on_exit=self._on_close,
        )
        self._active_shell.grid(row=0, column=0, sticky="nsew")

    def _on_close(self) -> None:
        if self._active_shell is not None:
            self._active_shell.shutdown_resources()
        self.destroy()


def main() -> None:
    """Initialize SQLite database and launch the GUI."""
    initialize_database()
    app = AttendanceApp()
    app.mainloop()


if __name__ == "__main__":
    main()
