"""
Student Registration Page:
- Clean form with validation (ID, Name, Roll No, Department, Class/Year, Email)
- Live laptop webcam preview with real-time face quality feedback
- Capture 3–5 face images with thumbnail strip and delete/retake
- Background FaceNet512 embedding generation & SQLite persistence
"""

from __future__ import annotations

import threading
from typing import Callable, List, Optional

import cv2
import customtkinter as ctk
import numpy as np
from PIL import Image

from config import CLASSES, DEPARTMENTS, load_settings
from gui.styles import COLORS, font
from gui.widgets import PageHeader, StatusBanner
from modules.camera import CameraManager
from modules.face_engine import get_shared_face_engine
from modules.student_registration import StudentRegistrationService


class RegistrationPage(ctk.CTkFrame):
    """GUI page for registering new students with webcam face capture."""

    def __init__(
        self,
        master: ctk.CTkBaseClass,
        reg_service: StudentRegistrationService,
        on_student_registered: Optional[Callable[[], None]] = None,
    ) -> None:
        super().__init__(master, fg_color="transparent")
        self.reg_service = reg_service
        self.on_student_registered = on_student_registered
        self.face_engine = get_shared_face_engine()

        self.camera: Optional[CameraManager] = None
        self._cam_running = False
        self._after_id: Optional[str] = None
        self._latest_frame: Optional[np.ndarray] = None
        self._captured_frames: List[np.ndarray] = []
        self._thumb_images: List[ctk.CTkImage] = []
        self._live_ctk_image: Optional[ctk.CTkImage] = None
        self._is_saving = False

        self.settings = load_settings()
        self.min_photos = int(self.settings.get("min_registration_photos", 3))
        self.max_photos = int(self.settings.get("max_registration_photos", 5))

        self._build_ui()

    def _build_ui(self) -> None:
        self.grid_rowconfigure(2, weight=1)
        self.grid_columnconfigure(0, weight=1)

        header = PageHeader(
            self,
            title="Register Student",
            subtitle=f"Capture {self.min_photos}–{self.max_photos} clear webcam photos to generate FaceNet512 embeddings.",
        )
        header.grid(row=0, column=0, sticky="ew", pady=(0, 10))

        self.banner_container = ctk.CTkFrame(self, fg_color="transparent")
        self.banner_container.grid(row=1, column=0, sticky="ew")
        self.banner = StatusBanner(self.banner_container)

        body = ctk.CTkFrame(self, fg_color="transparent")
        body.grid(row=2, column=0, sticky="nsew")
        body.grid_rowconfigure(0, weight=1)
        body.grid_columnconfigure(0, weight=5)
        body.grid_columnconfigure(1, weight=6)

        # Left Card: Student Details Form
        form_card = ctk.CTkFrame(
            body,
            fg_color=COLORS["card_bg"],
            corner_radius=14,
            border_width=1,
            border_color=COLORS["border"],
        )
        form_card.grid(row=0, column=0, sticky="nsew", padx=(0, 10))

        ctk.CTkLabel(
            form_card,
            text="Student Information",
            font=font(15, "bold"),
            text_color=COLORS["text_primary"],
            anchor="w",
        ).pack(fill="x", padx=20, pady=(18, 12))

        scroll_form = ctk.CTkScrollableFrame(form_card, fg_color="transparent")
        scroll_form.pack(fill="both", expand=True, padx=14, pady=(0, 10))

        self.sid_entry = self._add_field(scroll_form, "Student ID *", "e.g., STU2026001")
        self.name_entry = self._add_field(scroll_form, "Full Name *", "e.g., Aarav Sharma")
        self.roll_entry = self._add_field(scroll_form, "Roll Number *", "e.g., CS-2026-042")

        ctk.CTkLabel(
            scroll_form,
            text="Department *",
            font=font(12, "bold"),
            text_color=COLORS["text_primary"],
            anchor="w",
        ).pack(fill="x", padx=6, pady=(8, 3))
        self.dept_combo = ctk.CTkComboBox(
            scroll_form,
            values=DEPARTMENTS,
            height=38,
            corner_radius=9,
            font=font(13),
        )
        self.dept_combo.set(self.settings.get("default_department", DEPARTMENTS[0]))
        self.dept_combo.pack(fill="x", padx=6, pady=(0, 4))

        ctk.CTkLabel(
            scroll_form,
            text="Class / Year *",
            font=font(12, "bold"),
            text_color=COLORS["text_primary"],
            anchor="w",
        ).pack(fill="x", padx=6, pady=(8, 3))
        self.class_combo = ctk.CTkComboBox(
            scroll_form,
            values=CLASSES,
            height=38,
            corner_radius=9,
            font=font(13),
        )
        self.class_combo.set(self.settings.get("default_class", CLASSES[0]))
        self.class_combo.pack(fill="x", padx=6, pady=(0, 4))

        self.email_entry = self._add_field(scroll_form, "Email Address *", "e.g., aarav@college.edu")

        # Form Buttons
        btn_row = ctk.CTkFrame(form_card, fg_color="transparent")
        btn_row.pack(fill="x", padx=20, pady=(4, 18))

        self.register_btn = ctk.CTkButton(
            btn_row,
            text="Register Student",
            height=42,
            corner_radius=10,
            font=font(13, "bold"),
            fg_color=COLORS["success"],
            hover_color=COLORS["success_hover"],
            command=self._submit_registration,
        )
        self.register_btn.pack(side="left", expand=True, fill="x", padx=(0, 8))

        ctk.CTkButton(
            btn_row,
            text="Clear Form",
            height=42,
            width=110,
            corner_radius=10,
            font=font(12, "bold"),
            fg_color=COLORS["card_alt"],
            text_color=COLORS["text_primary"],
            hover_color=COLORS["border"],
            command=self._clear_all,
        ).pack(side="right")

        # Right Card: Webcam Capture & Thumbnails
        cam_card = ctk.CTkFrame(
            body,
            fg_color=COLORS["card_bg"],
            corner_radius=14,
            border_width=1,
            border_color=COLORS["border"],
        )
        cam_card.grid(row=0, column=1, sticky="nsew", padx=(10, 0))
        cam_card.grid_rowconfigure(1, weight=1)
        cam_card.grid_columnconfigure(0, weight=1)

        top_cam = ctk.CTkFrame(cam_card, fg_color="transparent")
        top_cam.grid(row=0, column=0, sticky="ew", padx=18, pady=(16, 8))
        top_cam.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            top_cam,
            text="Webcam Face Capture",
            font=font(15, "bold"),
            text_color=COLORS["text_primary"],
            anchor="w",
        ).grid(row=0, column=0, sticky="w")

        self.photo_count_label = ctk.CTkLabel(
            top_cam,
            text=f"Captured: 0 / {self.max_photos} (min {self.min_photos})",
            font=font(12, "bold"),
            text_color=COLORS["primary"],
        )
        self.photo_count_label.grid(row=0, column=1, sticky="e")

        # Preview Box
        self.preview_label = ctk.CTkLabel(
            cam_card,
            text="Click 'Start Camera' to capture student face photos.\nLook straight at the webcam in good lighting.",
            fg_color=COLORS["sidebar_bg"],
            text_color="#CBD5E1",
            corner_radius=12,
            font=font(13),
            width=480,
            height=290,
        )
        self.preview_label.grid(row=1, column=0, sticky="nsew", padx=18, pady=(0, 8))

        self.face_feedback_label = ctk.CTkLabel(
            cam_card,
            text="Camera is off.",
            font=font(12),
            text_color=COLORS["text_secondary"],
            anchor="w",
        )
        self.face_feedback_label.grid(row=2, column=0, sticky="ew", padx=18, pady=(0, 8))

        # Camera Controls
        ctrl_row = ctk.CTkFrame(cam_card, fg_color="transparent")
        ctrl_row.grid(row=3, column=0, sticky="ew", padx=18, pady=(0, 10))

        self.cam_toggle_btn = ctk.CTkButton(
            ctrl_row,
            text="Start Camera",
            height=38,
            corner_radius=9,
            font=font(12, "bold"),
            fg_color=COLORS["primary"],
            hover_color=COLORS["primary_hover"],
            command=self._toggle_camera,
        )
        self.cam_toggle_btn.pack(side="left", padx=(0, 8))

        self.capture_btn = ctk.CTkButton(
            ctrl_row,
            text="Capture Photo",
            height=38,
            corner_radius=9,
            font=font(12, "bold"),
            fg_color=COLORS["success"],
            hover_color=COLORS["success_hover"],
            state="disabled",
            command=self._capture_photo,
        )
        self.capture_btn.pack(side="left", padx=(0, 8))

        self.clear_photos_btn = ctk.CTkButton(
            ctrl_row,
            text="Clear Photos",
            height=38,
            corner_radius=9,
            font=font(12, "bold"),
            fg_color=COLORS["danger"],
            hover_color=COLORS["danger_hover"],
            command=self._clear_photos,
        )
        self.clear_photos_btn.pack(side="right")

        # Thumbnail Strip
        self.thumbs_frame = ctk.CTkFrame(
            cam_card,
            fg_color=COLORS["card_alt"],
            corner_radius=10,
            height=96,
        )
        self.thumbs_frame.grid(row=4, column=0, sticky="ew", padx=18, pady=(0, 16))
        self.thumbs_frame.grid_propagate(False)
        self._refresh_thumbnails()

    def _add_field(self, parent: ctk.CTkBaseClass, label: str, placeholder: str) -> ctk.CTkEntry:
        ctk.CTkLabel(
            parent,
            text=label,
            font=font(12, "bold"),
            text_color=COLORS["text_primary"],
            anchor="w",
        ).pack(fill="x", padx=6, pady=(8, 3))
        entry = ctk.CTkEntry(
            parent,
            height=38,
            corner_radius=9,
            placeholder_text=placeholder,
            font=font(13),
        )
        entry.pack(fill="x", padx=6, pady=(0, 4))
        return entry

    def on_show(self) -> None:
        self.settings = load_settings()
        self.min_photos = int(self.settings.get("min_registration_photos", 3))
        self.max_photos = int(self.settings.get("max_registration_photos", 5))
        self._update_count_label()

    def on_hide(self) -> None:
        self.stop_camera()

    def _toggle_camera(self) -> None:
        if self._cam_running:
            self.stop_camera()
        else:
            self.start_camera()

    def start_camera(self) -> None:
        if self._cam_running:
            return
        self.settings = load_settings()
        cam_idx = int(self.settings.get("camera_index", 0))
        self.camera = CameraManager(
            camera_index=cam_idx,
            frame_width=int(self.settings.get("frame_width", 640)),
            frame_height=int(self.settings.get("frame_height", 480)),
        )
        ok, msg = self.camera.open()
        if not ok:
            self.banner.show(msg, "error")
            self.camera = None
            return

        self.banner.clear()
        self._cam_running = True
        self.cam_toggle_btn.configure(text="Stop Camera", fg_color=COLORS["warning"])
        self.capture_btn.configure(state="normal")
        self._update_frame()

    def stop_camera(self) -> None:
        self._cam_running = False
        if self._after_id is not None:
            try:
                self.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None
        if self.camera is not None:
            self.camera.release()
            self.camera = None
        self.cam_toggle_btn.configure(text="Start Camera", fg_color=COLORS["primary"])
        self.capture_btn.configure(state="disabled")
        self.preview_label.configure(
            image="",
            text="Camera stopped.\nClick 'Start Camera' to continue capturing.",
        )
        self.face_feedback_label.configure(text="Camera is off.", text_color=COLORS["text_secondary"])

    def _update_frame(self) -> None:
        if not self._cam_running or self.camera is None:
            return
        ok, frame = self.camera.read_frame(mirror=True)
        if ok and frame is not None:
            self._latest_frame = frame.copy()
            display = frame.copy()

            valid, feedback, bbox = self.face_engine.validate_single_face(
                frame, min_face_size=75, min_sharpness=20.0
            )
            if bbox is not None:
                x, y, w, h = bbox
                box_color = (72, 187, 82) if valid else (45, 165, 240)
                cv2.rectangle(display, (x, y), (x + w, y + h), box_color, 2)

            self.face_feedback_label.configure(
                text=feedback,
                text_color=COLORS["success"] if valid else COLORS["warning"],
            )

            rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            # Fit cleanly into preview area
            target_w = max(360, self.preview_label.winfo_width() - 8)
            target_h = max(240, self.preview_label.winfo_height() - 8)
            pil_img.thumbnail((target_w, target_h), Image.Resampling.LANCZOS)
            self._live_ctk_image = ctk.CTkImage(
                light_image=pil_img, dark_image=pil_img, size=pil_img.size
            )
            self.preview_label.configure(image=self._live_ctk_image, text="")

        self._after_id = self.after(35, self._update_frame)

    def _capture_photo(self) -> None:
        if self._latest_frame is None:
            self.banner.show("No webcam frame available yet.", "warning")
            return
        if len(self._captured_frames) >= self.max_photos:
            self.banner.show(f"Maximum of {self.max_photos} photos already captured.", "info")
            return

        valid, msg, _bbox = self.face_engine.validate_single_face(
            self._latest_frame, min_face_size=75, min_sharpness=20.0
        )
        if not valid:
            self.banner.show(f"Photo not captured: {msg}", "warning")
            return

        self._captured_frames.append(self._latest_frame.copy())
        self._update_count_label()
        self._refresh_thumbnails()
        self.banner.show(
            f"Photo {len(self._captured_frames)}/{self.max_photos} captured! "
            "Slightly turn your head or adjust angle for better accuracy.",
            "success",
        )

    def _remove_photo(self, index: int) -> None:
        if 0 <= index < len(self._captured_frames):
            self._captured_frames.pop(index)
            self._update_count_label()
            self._refresh_thumbnails()

    def _clear_photos(self) -> None:
        self._captured_frames.clear()
        self._update_count_label()
        self._refresh_thumbnails()

    def _update_count_label(self) -> None:
        cnt = len(self._captured_frames)
        color = COLORS["success"] if cnt >= self.min_photos else COLORS["primary"]
        self.photo_count_label.configure(
            text=f"Captured: {cnt} / {self.max_photos} (min {self.min_photos})",
            text_color=color,
        )

    def _refresh_thumbnails(self) -> None:
        for w in self.thumbs_frame.winfo_children():
            w.destroy()
        self._thumb_images.clear()

        if not self._captured_frames:
            ctk.CTkLabel(
                self.thumbs_frame,
                text="Captured photos will appear here (click a thumbnail × to remove)",
                font=font(11),
                text_color=COLORS["text_muted"],
            ).pack(expand=True, pady=30)
            return

        for idx, bgr in enumerate(self._captured_frames):
            cell = ctk.CTkFrame(self.thumbs_frame, fg_color="transparent")
            cell.pack(side="left", padx=8, pady=6)

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)
            img.thumbnail((82, 62), Image.Resampling.LANCZOS)
            ctk_img = ctk.CTkImage(light_image=img, dark_image=img, size=img.size)
            self._thumb_images.append(ctk_img)

            ctk.CTkLabel(cell, image=ctk_img, text="").pack()
            ctk.CTkButton(
                cell,
                text=f"#{idx + 1} ×",
                width=58,
                height=18,
                corner_radius=4,
                font=font(10, "bold"),
                fg_color=COLORS["danger"],
                hover_color=COLORS["danger_hover"],
                command=lambda i=idx: self._remove_photo(i),
            ).pack(pady=(2, 0))

    def _clear_all(self) -> None:
        for entry in (self.sid_entry, self.name_entry, self.roll_entry, self.email_entry):
            entry.delete(0, "end")
        self._clear_photos()
        self.banner.clear()

    def _submit_registration(self) -> None:
        if self._is_saving:
            return
        sid = self.sid_entry.get().strip()
        name = self.name_entry.get().strip()
        roll = self.roll_entry.get().strip()
        dept = self.dept_combo.get().strip()
        cls = self.class_combo.get().strip()
        email = self.email_entry.get().strip()
        frames = [f.copy() for f in self._captured_frames]

        self._is_saving = True
        self.register_btn.configure(state="disabled", text="Generating Embeddings...")
        self.banner.show("Validating photos & generating FaceNet512 embeddings (may take a few seconds)...", "info")

        def worker():
            ok, msg = self.reg_service.register_student(
                student_id=sid,
                name=name,
                roll_number=roll,
                department=dept,
                class_name=cls,
                email=email,
                face_frames=frames,
                progress_callback=lambda m: self.after(0, lambda text=m: self.banner.show(text, "info")),
            )
            self.after(0, lambda: self._finish_registration(ok, msg))

        threading.Thread(target=worker, daemon=True).start()

    def _finish_registration(self, ok: bool, msg: str) -> None:
        self._is_saving = False
        self.register_btn.configure(state="normal", text="Register Student")
        if ok:
            self._clear_all()
            self.banner.show(msg, "success")
            if self.on_student_registered:
                self.on_student_registered()
        else:
            self.banner.show(msg, "error")
