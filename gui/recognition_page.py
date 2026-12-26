"""
Real-Time Face Recognition Page:
- Live webcam feed with green (recognized) / red (unknown) bounding boxes
- Confidence / similarity percentage overlay
- Automatic attendance marking with instant toast banner & optional soft beep
- Live session recognition log panel
- Background FaceNet512 model warm-up so UI never freezes
"""

from __future__ import annotations

import platform
import threading
from datetime import datetime
from typing import Any, Callable, Dict, Optional

import cv2
import customtkinter as ctk
from PIL import Image

from config import load_settings
from gui.styles import COLORS, font
from gui.widgets import PageHeader, StatusBanner
from modules.camera import CameraManager
from modules.face_engine import get_shared_face_engine
from modules.face_recognition import RealTimeRecognizer


class RecognitionPage(ctk.CTkFrame):
    """Live webcam face recognition and automatic attendance page."""

    def __init__(
        self,
        master: ctk.CTkBaseClass,
        recognizer: RealTimeRecognizer,
        on_attendance_marked: Optional[Callable[[], None]] = None,
    ) -> None:
        super().__init__(master, fg_color="transparent")
        self.recognizer = recognizer
        self.recognizer.on_event = self._handle_recognition_event_threadsafe
        self.on_attendance_marked = on_attendance_marked
        self.face_engine = get_shared_face_engine()

        self.camera: Optional[CameraManager] = None
        self._running = False
        self._after_id: Optional[str] = None
        self._live_ctk_image: Optional[ctk.CTkImage] = None
        self._session_marked_count = 0

        self._build_ui()

    def _build_ui(self) -> None:
        self.grid_rowconfigure(2, weight=1)
        self.grid_columnconfigure(0, weight=1)

        header = PageHeader(
            self,
            title="Live Face Recognition",
            subtitle="Automatically detects students using OpenCV + FaceNet512 and marks daily attendance.",
        )
        header.grid(row=0, column=0, sticky="ew", pady=(0, 10))

        self.start_btn = ctk.CTkButton(
            header.actions_frame,
            text="▶  Start Recognition",
            height=40,
            corner_radius=10,
            font=font(13, "bold"),
            fg_color=COLORS["success"],
            hover_color=COLORS["success_hover"],
            command=self._toggle_recognition,
        )
        self.start_btn.pack(side="left", padx=(0, 8))

        ctk.CTkButton(
            header.actions_frame,
            text="Reload Faces",
            height=40,
            corner_radius=10,
            font=font(12, "bold"),
            fg_color=COLORS["card_bg"],
            text_color=COLORS["text_primary"],
            border_width=1,
            border_color=COLORS["border"],
            hover_color=COLORS["card_alt"],
            command=self._reload_gallery,
        ).pack(side="left")

        banner_wrap = ctk.CTkFrame(self, fg_color="transparent")
        banner_wrap.grid(row=1, column=0, sticky="ew")
        self.banner = StatusBanner(banner_wrap)

        content = ctk.CTkFrame(self, fg_color="transparent")
        content.grid(row=2, column=0, sticky="nsew")
        content.grid_rowconfigure(0, weight=1)
        content.grid_columnconfigure(0, weight=7)
        content.grid_columnconfigure(1, weight=3)

        # Left: Live Camera Panel
        cam_card = ctk.CTkFrame(
            content,
            fg_color=COLORS["card_bg"],
            corner_radius=14,
            border_width=1,
            border_color=COLORS["border"],
        )
        cam_card.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        cam_card.grid_rowconfigure(0, weight=1)
        cam_card.grid_columnconfigure(0, weight=1)

        self.video_label = ctk.CTkLabel(
            cam_card,
            text="📷\n\nWebcam is standing by.\nClick 'Start Recognition' to begin marking attendance automatically.",
            fg_color=COLORS["sidebar_bg"],
            text_color="#CBD5E1",
            corner_radius=12,
            font=font(14),
        )
        self.video_label.grid(row=0, column=0, sticky="nsew", padx=14, pady=(14, 8))

        status_strip = ctk.CTkFrame(cam_card, fg_color="transparent")
        status_strip.grid(row=1, column=0, sticky="ew", padx=16, pady=(0, 12))

        self.model_status_label = ctk.CTkLabel(
            status_strip,
            text="Model: FaceNet512 (not loaded yet)",
            font=font(11, "bold"),
            text_color=COLORS["text_secondary"],
        )
        self.model_status_label.pack(side="left")

        self.gallery_label = ctk.CTkLabel(
            status_strip,
            text="Registered: 0 students (0 embeddings)",
            font=font(11, "bold"),
            text_color=COLORS["primary"],
        )
        self.gallery_label.pack(side="right")

        # Right: Legend + Live Attendance Feed
        side_card = ctk.CTkFrame(
            content,
            fg_color=COLORS["card_bg"],
            corner_radius=14,
            border_width=1,
            border_color=COLORS["border"],
        )
        side_card.grid(row=0, column=1, sticky="nsew", padx=(10, 0))
        side_card.grid_rowconfigure(3, weight=1)
        side_card.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            side_card,
            text="Live Activity Log",
            font=font(15, "bold"),
            text_color=COLORS["text_primary"],
            anchor="w",
        ).grid(row=0, column=0, sticky="ew", padx=16, pady=(16, 4))

        self.session_count_label = ctk.CTkLabel(
            side_card,
            text="Marked this session: 0",
            font=font(12, "bold"),
            text_color=COLORS["success"],
            anchor="w",
        )
        self.session_count_label.grid(row=1, column=0, sticky="ew", padx=16, pady=(0, 8))

        # Color legend
        legend = ctk.CTkFrame(side_card, fg_color=COLORS["card_alt"], corner_radius=9)
        legend.grid(row=2, column=0, sticky="ew", padx=14, pady=(0, 8))
        ctk.CTkLabel(
            legend,
            text="● Green Box: Recognized Student\n● Red Box: Unknown Person\n● Amber Box: Analyzing Face",
            font=font(11),
            text_color=COLORS["text_secondary"],
            justify="left",
        ).pack(anchor="w", padx=12, pady=8)

        self.log_scroll = ctk.CTkScrollableFrame(side_card, fg_color="transparent")
        self.log_scroll.grid(row=3, column=0, sticky="nsew", padx=8, pady=(0, 8))

        ctk.CTkButton(
            side_card,
            text="Clear Log & Cooldowns",
            height=34,
            corner_radius=8,
            font=font(11, "bold"),
            fg_color=COLORS["card_alt"],
            text_color=COLORS["text_primary"],
            hover_color=COLORS["border"],
            command=self._clear_log,
        ).grid(row=4, column=0, sticky="ew", padx=14, pady=(0, 14))

        # Security note reminding users about optional liveness
        ctk.CTkLabel(
            self,
            text="Note: Basic 2D face recognition does not include anti-spoofing / liveness detection. Use supervised classroom check-ins.",
            font=font(10),
            text_color=COLORS["text_muted"],
            anchor="w",
        ).grid(row=3, column=0, sticky="ew", pady=(6, 0))

    def on_show(self) -> None:
        self._reload_gallery(quiet=True)
        self._update_model_badge()

    def on_hide(self) -> None:
        self.stop_recognition()

    def _update_model_badge(self) -> None:
        if self.face_engine.is_model_ready:
            self.model_status_label.configure(
                text=f"Model: FaceNet512 Ready (Threshold ≤ {self.recognizer.threshold:.2f})",
                text_color=COLORS["success"],
            )
        else:
            self.model_status_label.configure(
                text="Model: FaceNet512 (loads on Start)",
                text_color=COLORS["text_secondary"],
            )

    def _reload_gallery(self, quiet: bool = False) -> None:
        self.recognizer.refresh_settings()
        self.recognizer.reload_gallery()
        stats = self.recognizer.get_gallery_stats()
        self.gallery_label.configure(
            text=f"Registered: {stats['students']} students ({stats['embeddings']} embeddings)"
        )
        self._update_model_badge()
        if not quiet:
            self.banner.show(
                f"Loaded {stats['embeddings']} face embeddings for {stats['students']} students.",
                "info",
            )

    def _toggle_recognition(self) -> None:
        if self._running:
            self.stop_recognition()
        else:
            self.start_recognition()

    def start_recognition(self) -> None:
        if self._running:
            return
        self._reload_gallery(quiet=True)
        stats = self.recognizer.get_gallery_stats()
        if stats["students"] == 0:
            self.banner.show(
                "No students are registered yet. Faces will appear as 'Unknown Person' until you register students.",
                "warning",
            )
        else:
            self.banner.clear()

        settings = load_settings()
        self.camera = CameraManager(
            camera_index=int(settings.get("camera_index", 0)),
            frame_width=int(settings.get("frame_width", 640)),
            frame_height=int(settings.get("frame_height", 480)),
        )
        ok, msg = self.camera.open()
        if not ok:
            self.banner.show(msg, "error")
            self.camera = None
            return

        self._running = True
        self.start_btn.configure(
            text="■  Stop Recognition",
            fg_color=COLORS["danger"],
            hover_color=COLORS["danger_hover"],
        )

        # Warm up FaceNet512 asynchronously so webcam opens instantaneously
        if not self.face_engine.is_model_ready:
            self.model_status_label.configure(
                text="Model: Loading FaceNet512 weights...",
                text_color=COLORS["warning"],
            )

            def _load():
                ok_load = self.face_engine.load_model(
                    progress_callback=lambda m: self.after(
                        0, lambda txt=m: self.model_status_label.configure(text=txt)
                    )
                )
                self.after(0, lambda: self._on_model_loaded(ok_load))

            threading.Thread(target=_load, daemon=True).start()

        self._update_frame()

    def _on_model_loaded(self, ok: bool) -> None:
        if ok:
            self._update_model_badge()
        else:
            err = self.face_engine.last_error or "Unknown error"
            self.model_status_label.configure(
                text="Model: Failed to load",
                text_color=COLORS["danger"],
            )
            self.banner.show(f"DeepFace FaceNet512 load failed: {err}", "error")

    def stop_recognition(self) -> None:
        self._running = False
        if self._after_id is not None:
            try:
                self.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None
        if self.camera is not None:
            self.camera.release()
            self.camera = None
        self.start_btn.configure(
            text="▶  Start Recognition",
            fg_color=COLORS["success"],
            hover_color=COLORS["success_hover"],
        )
        self.video_label.configure(
            image="",
            text="📷\n\nRecognition stopped.\nClick 'Start Recognition' to resume.",
        )

    def _update_frame(self) -> None:
        if not self._running or self.camera is None:
            return
        ok, frame = self.camera.read_frame(mirror=True)
        if ok and frame is not None:
            annotated = self.recognizer.process_frame(frame)
            rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            target_w = max(420, self.video_label.winfo_width() - 10)
            target_h = max(300, self.video_label.winfo_height() - 10)
            pil_img.thumbnail((target_w, target_h), Image.Resampling.LANCZOS)
            self._live_ctk_image = ctk.CTkImage(
                light_image=pil_img, dark_image=pil_img, size=pil_img.size
            )
            self.video_label.configure(image=self._live_ctk_image, text="")

        self._after_id = self.after(30, self._update_frame)

    def _handle_recognition_event_threadsafe(self, event: Dict[str, Any]) -> None:
        self.after(0, lambda ev=event: self._process_event_on_ui(ev))

    def _process_event_on_ui(self, event: Dict[str, Any]) -> None:
        ev_type = event.get("type")
        ts = datetime.now().strftime("%H:%M:%S")

        if ev_type == "attendance_marked":
            self._session_marked_count += 1
            self.session_count_label.configure(
                text=f"Marked this session: {self._session_marked_count}"
            )
            name = event.get("name", "")
            sid = event.get("student_id", "")
            conf = event.get("confidence", 0.0)
            self.banner.show(
                f"✓ Attendance marked for {name} ({sid}) at {event.get('time', ts)} — {conf:.1f}% match",
                "success",
            )
            self._append_log_item(f"✓ {name} ({sid})", f"{ts} • Present ({conf:.1f}%)", "success")
            self._play_sound()
            if self.on_attendance_marked:
                self.on_attendance_marked()

        elif ev_type == "already_marked":
            name = event.get("name", "")
            sid = event.get("student_id", "")
            self.banner.show(event.get("message", f"{name} already marked today."), "info")
            self._append_log_item(f"ℹ {name} ({sid})", f"{ts} • Already marked today", "info")

        elif ev_type == "unknown":
            conf = event.get("confidence", 0.0)
            self._append_log_item("⚠ Unknown Person", f"{ts} • Similarity {conf:.1f}%", "danger")

    def _append_log_item(self, title: str, subtitle: str, level: str) -> None:
        # Cap log items at 25 to keep UI snappy
        children = self.log_scroll.winfo_children()
        if len(children) >= 25:
            children[-1].destroy()

        bg_map = {
            "success": COLORS["success_soft"],
            "info": COLORS["info_soft"],
            "danger": COLORS["danger_soft"],
        }
        fg_map = {
            "success": COLORS["success"],
            "info": COLORS["info"],
            "danger": COLORS["danger"],
        }
        item = ctk.CTkFrame(
            self.log_scroll,
            fg_color=bg_map.get(level, COLORS["card_alt"]),
            corner_radius=8,
        )
        # Insert newest at top
        first_child = self.log_scroll.winfo_children()
        if first_child and first_child[0] is not item:
            item.pack(fill="x", pady=3, padx=2, before=first_child[0])
        else:
            item.pack(fill="x", pady=3, padx=2)

        ctk.CTkLabel(
            item,
            text=title,
            font=font(12, "bold"),
            text_color=fg_map.get(level, COLORS["text_primary"]),
            anchor="w",
        ).pack(fill="x", padx=10, pady=(6, 0))
        ctk.CTkLabel(
            item,
            text=subtitle,
            font=font(10),
            text_color=COLORS["text_secondary"],
            anchor="w",
        ).pack(fill="x", padx=10, pady=(0, 6))

    def _play_sound(self) -> None:
        if not load_settings().get("enable_sound_alert", True):
            return
        if platform.system() == "Windows":
            try:
                import winsound
                threading.Thread(
                    target=lambda: winsound.Beep(950, 140), daemon=True
                ).start()
            except Exception:
                pass

    def _clear_log(self) -> None:
        for child in self.log_scroll.winfo_children():
            child.destroy()
        self.recognizer.clear_cooldowns()
        self.banner.show("Activity log and cooldown timers cleared.", "info")
