"""
Administrator Login Screen displayed before launching the main dashboard.
"""

from __future__ import annotations

from typing import Callable

import customtkinter as ctk

from config import APP_NAME, APP_SHORT_NAME, APP_VERSION, DEFAULT_ADMIN_PASSWORD, DEFAULT_ADMIN_USERNAME
from gui.styles import COLORS, font
from modules.auth import AdminSession, AuthService


class LoginFrame(ctk.CTkFrame):
    """Clean split-panel login interface for administrators."""

    def __init__(
        self,
        master: ctk.CTk,
        auth_service: AuthService,
        on_login_success: Callable[[AdminSession], None],
    ) -> None:
        super().__init__(master, fg_color=COLORS["bg_main"])
        self.auth_service = auth_service
        self.on_login_success = on_login_success

        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=1)

        card = ctk.CTkFrame(
            self,
            fg_color=COLORS["card_bg"],
            corner_radius=20,
            border_width=1,
            border_color=COLORS["border"],
            width=820,
            height=480,
        )
        card.grid(row=0, column=0, padx=24, pady=24)
        card.grid_propagate(False)
        card.grid_rowconfigure(0, weight=1)
        card.grid_columnconfigure(0, weight=5)
        card.grid_columnconfigure(1, weight=6)

        # Left Brand Panel
        left = ctk.CTkFrame(card, fg_color=COLORS["sidebar_bg"], corner_radius=20)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 8))

        ctk.CTkLabel(
            left,
            text="🎓",
            font=font(54, "bold"),
            text_color="#FFFFFF",
        ).pack(pady=(72, 10))

        ctk.CTkLabel(
            left,
            text=APP_SHORT_NAME,
            font=font(26, "bold"),
            text_color="#FFFFFF",
        ).pack()

        ctk.CTkLabel(
            left,
            text="AI-Based Face Recognition\nStudent Attendance System",
            font=font(13),
            text_color="#94A3B8",
            justify="center",
        ).pack(pady=(8, 22))

        features = [
            "✓  Real-time FaceNet512 Recognition",
            "✓  Automatic Daily Attendance",
            "✓  SQLite Database & Security",
            "✓  CSV & Excel Analytics Export",
        ]
        for feat in features:
            ctk.CTkLabel(
                left,
                text=feat,
                font=font(12),
                text_color="#CBD5E1",
                anchor="w",
            ).pack(fill="x", padx=44, pady=4)

        ctk.CTkLabel(
            left,
            text=f"Version {APP_VERSION}",
            font=font(11),
            text_color="#64748B",
        ).pack(side="bottom", pady=20)

        # Right Login Form
        right = ctk.CTkFrame(card, fg_color="transparent")
        right.grid(row=0, column=1, sticky="nsew", padx=36, pady=36)

        ctk.CTkLabel(
            right,
            text="Administrator Login",
            font=font(24, "bold"),
            text_color=COLORS["text_primary"],
            anchor="w",
        ).pack(fill="x", pady=(18, 4))

        ctk.CTkLabel(
            right,
            text=f"Sign in to manage {APP_NAME}",
            font=font(12),
            text_color=COLORS["text_secondary"],
            anchor="w",
        ).pack(fill="x", pady=(0, 26))

        ctk.CTkLabel(
            right,
            text="Username",
            font=font(12, "bold"),
            text_color=COLORS["text_primary"],
            anchor="w",
        ).pack(fill="x", pady=(0, 4))
        self.username_entry = ctk.CTkEntry(
            right,
            height=42,
            corner_radius=10,
            placeholder_text="Enter admin username",
            font=font(13),
        )
        self.username_entry.pack(fill="x", pady=(0, 14))
        self.username_entry.insert(0, DEFAULT_ADMIN_USERNAME)

        ctk.CTkLabel(
            right,
            text="Password",
            font=font(12, "bold"),
            text_color=COLORS["text_primary"],
            anchor="w",
        ).pack(fill="x", pady=(0, 4))
        self.password_entry = ctk.CTkEntry(
            right,
            height=42,
            corner_radius=10,
            placeholder_text="Enter password",
            show="•",
            font=font(13),
        )
        self.password_entry.pack(fill="x", pady=(0, 8))
        self.password_entry.bind("<Return>", lambda _e: self._attempt_login())

        self.show_pwd_var = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(
            right,
            text="Show password",
            variable=self.show_pwd_var,
            command=self._toggle_password,
            font=font(11),
            checkbox_width=18,
            checkbox_height=18,
        ).pack(anchor="w", pady=(0, 12))

        self.error_label = ctk.CTkLabel(
            right,
            text="",
            font=font(12, "bold"),
            text_color=COLORS["danger"],
            anchor="w",
            wraplength=360,
        )
        self.error_label.pack(fill="x", pady=(0, 8))

        self.login_btn = ctk.CTkButton(
            right,
            text="Sign In to Dashboard",
            height=44,
            corner_radius=10,
            font=font(14, "bold"),
            fg_color=COLORS["primary"],
            hover_color=COLORS["primary_hover"],
            command=self._attempt_login,
        )
        self.login_btn.pack(fill="x", pady=(4, 16))

        # Helpful hint for first-time college demo users
        hint = ctk.CTkFrame(
            right,
            fg_color=COLORS["info_soft"],
            corner_radius=10,
            border_width=1,
            border_color=COLORS["border"],
        )
        hint.pack(fill="x", pady=(4, 0))
        ctk.CTkLabel(
            hint,
            text=f"Default Login:  {DEFAULT_ADMIN_USERNAME}  /  {DEFAULT_ADMIN_PASSWORD}\nYou can change this password anytime in Settings.",
            font=font(11),
            text_color=COLORS["text_secondary"],
            justify="center",
        ).pack(padx=12, pady=8)

        self.after(200, lambda: self.password_entry.focus_set())

    def _toggle_password(self) -> None:
        self.password_entry.configure(show="" if self.show_pwd_var.get() else "•")

    def _attempt_login(self) -> None:
        username = self.username_entry.get().strip()
        password = self.password_entry.get()
        ok, msg, session = self.auth_service.login(username, password)
        if not ok or session is None:
            self.error_label.configure(text=msg)
            self.password_entry.delete(0, "end")
            return
        self.error_label.configure(text="")
        self.on_login_success(session)
