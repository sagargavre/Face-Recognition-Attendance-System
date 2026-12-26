"""
Settings Page:
- Configure FaceNet512 matching threshold & distance metric
- Configure recognition cooldown and inference interval
- Select & probe laptop webcam index
- Toggle sound alerts and Light/Dark appearance mode
- Change administrator password securely
"""

from __future__ import annotations

import threading
from typing import Callable, Optional

import customtkinter as ctk

from config import load_settings, save_settings
from gui.styles import COLORS, font
from gui.widgets import PageHeader, StatusBanner
from modules.auth import AuthService
from modules.camera import CameraManager, list_available_cameras


class SettingsPage(ctk.CTkFrame):
    """Application settings and administrator security controls."""

    def __init__(
        self,
        master: ctk.CTkBaseClass,
        auth_service: AuthService,
        on_settings_saved: Optional[Callable[[], None]] = None,
        on_theme_changed: Optional[Callable[[str], None]] = None,
    ) -> None:
        super().__init__(master, fg_color="transparent")
        self.auth_service = auth_service
        self.on_settings_saved = on_settings_saved
        self.on_theme_changed = on_theme_changed
        self._build_ui()

    def _build_ui(self) -> None:
        self.grid_rowconfigure(2, weight=1)
        self.grid_columnconfigure(0, weight=1)

        header = PageHeader(
            self,
            title="Settings",
            subtitle="Configure face recognition threshold, webcam device, appearance, and admin password.",
        )
        header.grid(row=0, column=0, sticky="ew", pady=(0, 10))

        banner_wrap = ctk.CTkFrame(self, fg_color="transparent")
        banner_wrap.grid(row=1, column=0, sticky="ew")
        self.banner = StatusBanner(banner_wrap)

        scroll = ctk.CTkScrollableFrame(self, fg_color="transparent")
        scroll.grid(row=2, column=0, sticky="nsew")
        scroll.grid_columnconfigure(0, weight=1)
        scroll.grid_columnconfigure(1, weight=1)

        # Card 1: Face Recognition Parameters
        rec_card = ctk.CTkFrame(scroll, fg_color=COLORS["card_bg"], corner_radius=14, border_width=1, border_color=COLORS["border"])
        rec_card.grid(row=0, column=0, sticky="nsew", padx=(0, 8), pady=(0, 12))

        ctk.CTkLabel(rec_card, text="Face Recognition Engine (FaceNet512)", font=font(15, "bold"), text_color=COLORS["text_primary"], anchor="w").pack(fill="x", padx=20, pady=(18, 12))

        self.threshold_val_lbl = ctk.CTkLabel(rec_card, text="Matching Threshold: 0.35 (lower = stricter)", font=font(12, "bold"), anchor="w")
        self.threshold_val_lbl.pack(fill="x", padx=20)
        self.threshold_slider = ctk.CTkSlider(
            rec_card, from_=0.18, to=0.90, number_of_steps=72,
            command=lambda v: self.threshold_val_lbl.configure(text=f"Matching Threshold: {v:.2f} (lower = stricter)"),
        )
        self.threshold_slider.pack(fill="x", padx=20, pady=(4, 12))

        ctk.CTkLabel(rec_card, text="Distance Metric", font=font(12, "bold"), anchor="w").pack(fill="x", padx=20)
        self.metric_combo = ctk.CTkComboBox(rec_card, values=["cosine", "euclidean_l2"], height=36)
        self.metric_combo.pack(fill="x", padx=20, pady=(4, 12))

        ctk.CTkLabel(rec_card, text="Recognition Cooldown (seconds)", font=font(12, "bold"), anchor="w").pack(fill="x", padx=20)
        self.cooldown_entry = ctk.CTkEntry(rec_card, height=36)
        self.cooldown_entry.pack(fill="x", padx=20, pady=(4, 12))

        ctk.CTkLabel(rec_card, text="Inference Interval (ms, lower = faster checks)", font=font(12, "bold"), anchor="w").pack(fill="x", padx=20)
        self.interval_entry = ctk.CTkEntry(rec_card, height=36)
        self.interval_entry.pack(fill="x", padx=20, pady=(4, 12))

        self.sound_var = ctk.BooleanVar(value=True)
        ctk.CTkSwitch(rec_card, text="Play soft beep when attendance is marked", variable=self.sound_var, font=font(12)).pack(anchor="w", padx=20, pady=(4, 16))

        # Card 2: Webcam & Appearance
        cam_card = ctk.CTkFrame(scroll, fg_color=COLORS["card_bg"], corner_radius=14, border_width=1, border_color=COLORS["border"])
        cam_card.grid(row=0, column=1, sticky="nsew", padx=(8, 0), pady=(0, 12))

        ctk.CTkLabel(cam_card, text="Webcam & Appearance", font=font(15, "bold"), text_color=COLORS["text_primary"], anchor="w").pack(fill="x", padx=20, pady=(18, 12))

        ctk.CTkLabel(cam_card, text="Camera Index (0 = Built-in Laptop Webcam)", font=font(12, "bold"), anchor="w").pack(fill="x", padx=20)
        cam_row = ctk.CTkFrame(cam_card, fg_color="transparent")
        cam_row.pack(fill="x", padx=20, pady=(4, 10))
        self.cam_entry = ctk.CTkEntry(cam_row, width=80, height=36)
        self.cam_entry.pack(side="left", padx=(0, 8))
        ctk.CTkButton(cam_row, text="Detect Cameras", height=36, width=130, command=self._detect_cameras).pack(side="left", padx=(0, 8))
        ctk.CTkButton(cam_row, text="Test Webcam", height=36, width=120, fg_color=COLORS["info"], command=self._test_camera).pack(side="left")

        self.cam_status_lbl = ctk.CTkLabel(cam_card, text="", font=font(11), text_color=COLORS["text_secondary"], anchor="w", wraplength=340)
        self.cam_status_lbl.pack(fill="x", padx=20, pady=(0, 12))

        ctk.CTkLabel(cam_card, text="Theme Appearance", font=font(12, "bold"), anchor="w").pack(fill="x", padx=20)
        self.theme_seg = ctk.CTkSegmentedButton(cam_card, values=["Light", "Dark"], height=36, command=self._on_theme_pick)
        self.theme_seg.pack(fill="x", padx=20, pady=(4, 18))

        ctk.CTkButton(
            cam_card,
            text="Save Recognition & Camera Settings",
            height=42,
            corner_radius=10,
            font=font(13, "bold"),
            fg_color=COLORS["primary"],
            hover_color=COLORS["primary_hover"],
            command=self._save_settings,
        ).pack(fill="x", padx=20, pady=(8, 18))

        # Card 3: Admin Password Change (Full Width)
        sec_card = ctk.CTkFrame(scroll, fg_color=COLORS["card_bg"], corner_radius=14, border_width=1, border_color=COLORS["border"])
        sec_card.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(4, 12))

        ctk.CTkLabel(sec_card, text="Administrator Security — Change Password", font=font(15, "bold"), text_color=COLORS["text_primary"], anchor="w").pack(fill="x", padx=20, pady=(16, 10))

        pwd_grid = ctk.CTkFrame(sec_card, fg_color="transparent")
        pwd_grid.pack(fill="x", padx=20, pady=(0, 16))
        self.cur_pwd = ctk.CTkEntry(pwd_grid, placeholder_text="Current password", show="•", height=38, width=210)
        self.cur_pwd.pack(side="left", padx=(0, 8))
        self.new_pwd = ctk.CTkEntry(pwd_grid, placeholder_text="New password (min 6 chars)", show="•", height=38, width=220)
        self.new_pwd.pack(side="left", padx=(0, 8))
        self.cfm_pwd = ctk.CTkEntry(pwd_grid, placeholder_text="Confirm new password", show="•", height=38, width=210)
        self.cfm_pwd.pack(side="left", padx=(0, 10))
        ctk.CTkButton(pwd_grid, text="Update Password", height=38, fg_color=COLORS["success"], hover_color=COLORS["success_hover"], command=self._change_password).pack(side="left")

        # Note about Liveness Detection
        note_card = ctk.CTkFrame(scroll, fg_color=COLORS["warning_soft"], corner_radius=12, border_width=1, border_color=COLORS["warning"])
        note_card.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(0, 12))
        ctk.CTkLabel(
            note_card,
            text=(
                "Optional Enhancement Note — Liveness Detection:\n"
                "This application uses OpenCV + DeepFace (FaceNet512) for 2D face recognition. "
                "Standard 2D face embeddings do not inherently protect against spoofing (such as printed photos or phone screens). "
                "Anti-spoofing / blink-based liveness detection can be added later as an optional module."
            ),
            font=font(11),
            text_color=COLORS["text_primary"],
            justify="left",
            anchor="w",
            wraplength=880,
        ).pack(fill="x", padx=16, pady=12)

    def on_show(self) -> None:
        s = load_settings()
        thresh = float(s.get("recognition_threshold", 0.35))
        self.threshold_slider.set(thresh)
        self.threshold_val_lbl.configure(text=f"Matching Threshold: {thresh:.2f} (lower = stricter)")
        self.metric_combo.set(str(s.get("distance_metric", "cosine")))
        self.cooldown_entry.delete(0, "end")
        self.cooldown_entry.insert(0, str(s.get("cooldown_seconds", 30)))
        self.interval_entry.delete(0, "end")
        self.interval_entry.insert(0, str(s.get("recognition_interval_ms", 900)))
        self.cam_entry.delete(0, "end")
        self.cam_entry.insert(0, str(s.get("camera_index", 0)))
        self.sound_var.set(bool(s.get("enable_sound_alert", True)))
        self.theme_seg.set("Dark" if s.get("appearance_mode", "light") == "dark" else "Light")

    def on_hide(self) -> None:
        pass

    def _on_theme_pick(self, val: str) -> None:
        mode = val.lower()
        save_settings({"appearance_mode": mode})
        if self.on_theme_changed:
            self.on_theme_changed(mode)

    def _detect_cameras(self) -> None:
        self.cam_status_lbl.configure(text="Scanning available camera devices...", text_color=COLORS["info"])

        def worker():
            found = list_available_cameras(max_index=4)
            msg = f"Available camera indices: {found}" if found else "No working webcams detected."
            self.after(0, lambda: self.cam_status_lbl.configure(text=msg, text_color=COLORS["success"] if found else COLORS["danger"]))

        threading.Thread(target=worker, daemon=True).start()

    def _test_camera(self) -> None:
        try:
            idx = int(self.cam_entry.get().strip())
        except ValueError:
            self.cam_status_lbl.configure(text="Enter a valid integer camera index (e.g., 0).", text_color=COLORS["danger"])
            return
        self.cam_status_lbl.configure(text=f"Testing camera index {idx}...", text_color=COLORS["info"])

        def worker():
            cam = CameraManager(camera_index=idx)
            ok, msg = cam.open()
            cam.release()
            self.after(0, lambda: self.cam_status_lbl.configure(text=msg, text_color=COLORS["success"] if ok else COLORS["danger"]))

        threading.Thread(target=worker, daemon=True).start()

    def _save_settings(self) -> None:
        try:
            updates = {
                "recognition_threshold": round(float(self.threshold_slider.get()), 3),
                "distance_metric": self.metric_combo.get(),
                "cooldown_seconds": int(self.cooldown_entry.get().strip()),
                "recognition_interval_ms": int(self.interval_entry.get().strip()),
                "camera_index": int(self.cam_entry.get().strip()),
                "enable_sound_alert": bool(self.sound_var.get()),
            }
        except ValueError:
            self.banner.show("Please enter valid whole numbers for cooldown, interval, and camera index.", "error")
            return

        save_settings(updates)
        self.banner.show("Settings saved successfully!", "success")
        if self.on_settings_saved:
            self.on_settings_saved()

    def _change_password(self) -> None:
        session = self.auth_service.current_session
        if not session:
            self.banner.show("No active admin session.", "error")
            return
        ok, msg = self.auth_service.change_password(
            username=session.username,
            current_password=self.cur_pwd.get(),
            new_password=self.new_pwd.get(),
            confirm_password=self.cfm_pwd.get(),
        )
        self.banner.show(msg, "success" if ok else "error")
        if ok:
            for e in (self.cur_pwd, self.new_pwd, self.cfm_pwd):
                e.delete(0, "end")
