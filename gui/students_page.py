"""
Manage Students Page:
- View all registered students in a sortable table
- Search by name, student ID, roll number, or email
- Filter by department and class
- View student profile details (photos, embeddings, attendance %)
- Edit student details
- Update student face photos via live webcam
- Delete student + cascaded embeddings + disk photos
"""

from __future__ import annotations

import threading
from pathlib import Path
from tkinter import messagebox
from typing import Any, Callable, Dict, List, Optional

import cv2
import customtkinter as ctk
import numpy as np
from PIL import Image

from config import CLASSES, DEPARTMENTS, load_settings
from gui.styles import COLORS, font
from gui.widgets import DataTable, PageHeader, StatusBanner
from modules.camera import CameraManager
from modules.face_engine import get_shared_face_engine
from modules.student_management import StudentManagementService


class StudentsPage(ctk.CTkFrame):
    """Administrator page for viewing, searching, updating, and deleting students."""

    def __init__(
        self,
        master: ctk.CTkBaseClass,
        mgmt_service: StudentManagementService,
        on_data_changed: Optional[Callable[[], None]] = None,
    ) -> None:
        super().__init__(master, fg_color="transparent")
        self.mgmt_service = mgmt_service
        self.on_data_changed = on_data_changed
        self._build_ui()

    def _build_ui(self) -> None:
        self.grid_rowconfigure(3, weight=1)
        self.grid_columnconfigure(0, weight=1)

        header = PageHeader(
            self,
            title="Manage Students",
            subtitle="Search, view profiles, update academic details or face photos, and delete records.",
        )
        header.grid(row=0, column=0, sticky="ew", pady=(0, 10))

        ctk.CTkButton(
            header.actions_frame,
            text="↻  Refresh",
            height=38,
            width=110,
            corner_radius=9,
            font=font(12, "bold"),
            fg_color=COLORS["card_bg"],
            text_color=COLORS["text_primary"],
            border_width=1,
            border_color=COLORS["border"],
            hover_color=COLORS["card_alt"],
            command=self.refresh,
        ).pack(side="left")

        banner_wrap = ctk.CTkFrame(self, fg_color="transparent")
        banner_wrap.grid(row=1, column=0, sticky="ew")
        self.banner = StatusBanner(banner_wrap)

        # Search & Filter Toolbar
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
            placeholder_text="Search by name, Student ID, roll number, or email...",
            height=38,
            width=320,
            corner_radius=9,
            font=font(12),
        )
        self.search_entry.pack(side="left", padx=(12, 8), pady=10)
        self.search_entry.bind("<KeyRelease>", lambda _e: self.refresh())

        self.dept_filter = ctk.CTkComboBox(
            toolbar,
            values=["All"] + DEPARTMENTS,
            height=38,
            width=200,
            corner_radius=9,
            command=lambda _v: self.refresh(),
        )
        self.dept_filter.set("All")
        self.dept_filter.pack(side="left", padx=6, pady=10)

        self.class_filter = ctk.CTkComboBox(
            toolbar,
            values=["All"] + CLASSES,
            height=38,
            width=140,
            corner_radius=9,
            command=lambda _v: self.refresh(),
        )
        self.class_filter.set("All")
        self.class_filter.pack(side="left", padx=6, pady=10)

        self.count_label = ctk.CTkLabel(
            toolbar,
            text="0 students",
            font=font(12, "bold"),
            text_color=COLORS["text_secondary"],
        )
        self.count_label.pack(side="right", padx=16)

        # Students Table
        columns = [
            ("student_id", "Student ID", 120, "w"),
            ("name", "Full Name", 180, "w"),
            ("roll_number", "Roll Number", 120, "center"),
            ("department", "Department", 170, "w"),
            ("class_name", "Class/Year", 100, "center"),
            ("email", "Email", 200, "w"),
            ("embedding_count", "Faces", 65, "center"),
        ]
        self.table = DataTable(
            self,
            columns=columns,
            on_select=lambda _r: self._sync_action_buttons(),
            on_double_click=lambda _r: self._view_selected_details(),
        )
        self.table.grid(row=3, column=0, sticky="nsew", pady=(0, 10))

        # Action Bar
        actions = ctk.CTkFrame(self, fg_color="transparent")
        actions.grid(row=4, column=0, sticky="ew")

        self.view_btn = ctk.CTkButton(
            actions,
            text="View Details",
            height=38,
            corner_radius=9,
            font=font(12, "bold"),
            fg_color=COLORS["info"],
            state="disabled",
            command=self._view_selected_details,
        )
        self.view_btn.pack(side="left", padx=(0, 8))

        self.edit_btn = ctk.CTkButton(
            actions,
            text="Edit Info",
            height=38,
            corner_radius=9,
            font=font(12, "bold"),
            fg_color=COLORS["primary"],
            hover_color=COLORS["primary_hover"],
            state="disabled",
            command=self._edit_selected_student,
        )
        self.edit_btn.pack(side="left", padx=(0, 8))

        self.faces_btn = ctk.CTkButton(
            actions,
            text="Update Face Images",
            height=38,
            corner_radius=9,
            font=font(12, "bold"),
            fg_color=COLORS["purple"],
            state="disabled",
            command=self._update_selected_faces,
        )
        self.faces_btn.pack(side="left", padx=(0, 8))

        self.delete_btn = ctk.CTkButton(
            actions,
            text="Delete Student",
            height=38,
            corner_radius=9,
            font=font(12, "bold"),
            fg_color=COLORS["danger"],
            hover_color=COLORS["danger_hover"],
            state="disabled",
            command=self._delete_selected_student,
        )
        self.delete_btn.pack(side="right")

    def on_show(self) -> None:
        self.refresh()

    def on_hide(self) -> None:
        pass

    def refresh(self) -> None:
        rows = self.mgmt_service.get_all_students(
            search_query=self.search_entry.get().strip(),
            department=self.dept_filter.get(),
            class_name=self.class_filter.get(),
        )
        self.table.set_rows(rows)
        self.count_label.configure(text=f"{len(rows)} student{'s' if len(rows) != 1 else ''}")
        self._sync_action_buttons()

    def _sync_action_buttons(self) -> None:
        state = "normal" if self.table.get_selected_row() else "disabled"
        for btn in (self.view_btn, self.edit_btn, self.faces_btn, self.delete_btn):
            btn.configure(state=state)

    def _view_selected_details(self) -> None:
        row = self.table.get_selected_row()
        if not row:
            return
        details = self.mgmt_service.get_student_details(row["student_id"])
        if not details:
            self.banner.show("Student record no longer exists.", "error")
            self.refresh()
            return
        StudentDetailsDialog(self, details)

    def _edit_selected_student(self) -> None:
        row = self.table.get_selected_row()
        if not row:
            return
        details = self.mgmt_service.get_student_details(row["student_id"])
        if not details:
            return

        def on_saved(msg: str):
            self.banner.show(msg, "success")
            self.refresh()
            if self.on_data_changed:
                self.on_data_changed()

        EditStudentDialog(self, self.mgmt_service, details, on_saved)

    def _update_selected_faces(self) -> None:
        row = self.table.get_selected_row()
        if not row:
            return

        def on_updated(msg: str):
            self.banner.show(msg, "success")
            self.refresh()
            if self.on_data_changed:
                self.on_data_changed()

        UpdateFacesDialog(self, self.mgmt_service, row, on_updated)

    def _delete_selected_student(self) -> None:
        row = self.table.get_selected_row()
        if not row:
            return
        confirm = messagebox.askyesno(
            "Confirm Delete",
            f"Delete student '{row['name']}' ({row['student_id']})?\n\n"
            "This will permanently remove:\n"
            "• Student profile\n"
            "• All stored face images & embeddings\n"
            "• All attendance records for this student",
            parent=self,
        )
        if not confirm:
            return

        ok, msg = self.mgmt_service.delete_student(row["student_id"])
        self.banner.show(msg, "success" if ok else "error")
        self.refresh()
        if ok and self.on_data_changed:
            self.on_data_changed()


class StudentDetailsDialog(ctk.CTkToplevel):
    """Modal displaying complete student profile, stats, and stored face thumbnails."""

    def __init__(self, master: Any, details: Dict[str, Any]) -> None:
        super().__init__(master)
        self.title(f"Student Profile — {details['name']}")
        self.geometry("620x520")
        self.resizable(False, False)
        self.grab_set()
        self._thumbs: List[ctk.CTkImage] = []

        container = ctk.CTkFrame(self, fg_color=COLORS["card_bg"], corner_radius=14)
        container.pack(fill="both", expand=True, padx=16, pady=16)

        ctk.CTkLabel(
            container,
            text=details["name"],
            font=font(22, "bold"),
            text_color=COLORS["text_primary"],
            anchor="w",
        ).pack(fill="x", padx=22, pady=(20, 2))
        ctk.CTkLabel(
            container,
            text=f"ID: {details['student_id']}  •  Roll: {details['roll_number']}",
            font=font(13),
            text_color=COLORS["primary"],
            anchor="w",
        ).pack(fill="x", padx=22, pady=(0, 14))

        info_grid = ctk.CTkFrame(container, fg_color=COLORS["card_alt"], corner_radius=10)
        info_grid.pack(fill="x", padx=20, pady=(0, 14))

        fields = [
            ("Department", details["department"]),
            ("Class / Year", details["class_name"]),
            ("Email", details["email"]),
            ("Registered On", details["registration_date"]),
            ("Stored Face Embeddings", str(details["embedding_count"])),
            (
                "Attendance Rate",
                f"{details['attendance_percentage']:.1f}% ({details['days_present']}/{details['total_recorded_days']} days)",
            ),
        ]
        for idx, (label, val) in enumerate(fields):
            r = ctk.CTkFrame(info_grid, fg_color="transparent")
            r.pack(fill="x", padx=14, pady=4)
            ctk.CTkLabel(r, text=f"{label}:", width=180, anchor="w", font=font(12, "bold"), text_color=COLORS["text_secondary"]).pack(side="left")
            ctk.CTkLabel(r, text=val, anchor="w", font=font(12), text_color=COLORS["text_primary"]).pack(side="left", fill="x", expand=True)

        ctk.CTkLabel(
            container,
            text="Registered Face Photos",
            font=font(13, "bold"),
            text_color=COLORS["text_primary"],
            anchor="w",
        ).pack(fill="x", padx=22, pady=(4, 6))

        photos_row = ctk.CTkFrame(container, fg_color=COLORS["card_alt"], corner_radius=10, height=110)
        photos_row.pack(fill="x", padx=20, pady=(0, 14))
        photos_row.pack_propagate(False)

        photo_paths = details.get("photo_paths", [])
        shown = 0
        for p_str in photo_paths[:5]:
            p = Path(p_str)
            if p.exists():
                try:
                    img = Image.open(p)
                    img.thumbnail((96, 86), Image.Resampling.LANCZOS)
                    ctk_img = ctk.CTkImage(light_image=img, dark_image=img, size=img.size)
                    self._thumbs.append(ctk_img)
                    ctk.CTkLabel(photos_row, image=ctk_img, text="").pack(side="left", padx=8, pady=10)
                    shown += 1
                except Exception:
                    pass
        if shown == 0:
            ctk.CTkLabel(photos_row, text="No face photo files found on disk.", text_color=COLORS["text_muted"]).pack(expand=True, pady=38)

        ctk.CTkButton(
            container,
            text="Close",
            height=38,
            width=120,
            corner_radius=9,
            font=font(12, "bold"),
            command=self.destroy,
        ).pack(pady=(0, 16))


class EditStudentDialog(ctk.CTkToplevel):
    """Modal dialog for updating a student's academic details."""

    def __init__(
        self,
        master: Any,
        mgmt_service: StudentManagementService,
        details: Dict[str, Any],
        on_saved: Callable[[str], None],
    ) -> None:
        super().__init__(master)
        self.mgmt_service = mgmt_service
        self.details = details
        self.on_saved = on_saved

        self.title(f"Edit Student — {details['student_id']}")
        self.geometry("460x500")
        self.resizable(False, False)
        self.grab_set()

        card = ctk.CTkFrame(self, fg_color=COLORS["card_bg"], corner_radius=14)
        card.pack(fill="both", expand=True, padx=16, pady=16)

        ctk.CTkLabel(
            card,
            text=f"Update Info: {details['student_id']}",
            font=font(18, "bold"),
            text_color=COLORS["text_primary"],
            anchor="w",
        ).pack(fill="x", padx=22, pady=(18, 12))

        self.name_entry = self._field(card, "Full Name", details["name"])
        self.roll_entry = self._field(card, "Roll Number", details["roll_number"])

        ctk.CTkLabel(card, text="Department", font=font(12, "bold"), anchor="w").pack(fill="x", padx=22, pady=(8, 2))
        self.dept_combo = ctk.CTkComboBox(card, values=DEPARTMENTS, height=36, corner_radius=8)
        self.dept_combo.set(details["department"])
        self.dept_combo.pack(fill="x", padx=22)

        ctk.CTkLabel(card, text="Class / Year", font=font(12, "bold"), anchor="w").pack(fill="x", padx=22, pady=(8, 2))
        self.class_combo = ctk.CTkComboBox(card, values=CLASSES, height=36, corner_radius=8)
        self.class_combo.set(details["class_name"])
        self.class_combo.pack(fill="x", padx=22)

        self.email_entry = self._field(card, "Email Address", details["email"])

        self.err_label = ctk.CTkLabel(card, text="", font=font(11, "bold"), text_color=COLORS["danger"], wraplength=390)
        self.err_label.pack(fill="x", padx=22, pady=(10, 4))

        btn_row = ctk.CTkFrame(card, fg_color="transparent")
        btn_row.pack(fill="x", padx=22, pady=(8, 16))
        ctk.CTkButton(btn_row, text="Save Changes", height=38, corner_radius=9, fg_color=COLORS["success"], hover_color=COLORS["success_hover"], command=self._save).pack(side="left", expand=True, fill="x", padx=(0, 8))
        ctk.CTkButton(btn_row, text="Cancel", height=38, width=100, corner_radius=9, fg_color=COLORS["card_alt"], text_color=COLORS["text_primary"], command=self.destroy).pack(side="right")

    def _field(self, parent: Any, label: str, initial: str) -> ctk.CTkEntry:
        ctk.CTkLabel(parent, text=label, font=font(12, "bold"), anchor="w").pack(fill="x", padx=22, pady=(8, 2))
        e = ctk.CTkEntry(parent, height=36, corner_radius=8)
        e.insert(0, initial)
        e.pack(fill="x", padx=22)
        return e

    def _save(self) -> None:
        ok, msg = self.mgmt_service.update_student_info(
            student_id=self.details["student_id"],
            name=self.name_entry.get().strip(),
            roll_number=self.roll_entry.get().strip(),
            department=self.dept_combo.get().strip(),
            class_name=self.class_combo.get().strip(),
            email=self.email_entry.get().strip(),
        )
        if not ok:
            self.err_label.configure(text=msg)
            return
        self.destroy()
        self.on_saved(msg)


class UpdateFacesDialog(ctk.CTkToplevel):
    """Modal dialog to re-capture 3–5 webcam face images and regenerate embeddings."""

    def __init__(
        self,
        master: Any,
        mgmt_service: StudentManagementService,
        student: Dict[str, Any],
        on_updated: Callable[[str], None],
    ) -> None:
        super().__init__(master)
        self.mgmt_service = mgmt_service
        self.student = student
        self.on_updated = on_updated
        self.face_engine = get_shared_face_engine()
        settings = load_settings()
        self.min_photos = int(settings.get("min_registration_photos", 3))
        self.max_photos = int(settings.get("max_registration_photos", 5))
        self.camera = CameraManager(camera_index=int(settings.get("camera_index", 0)))
        self._running = False
        self._after_id: Optional[str] = None
        self._latest_frame: Optional[np.ndarray] = None
        self._frames: List[np.ndarray] = []
        self._live_img: Optional[ctk.CTkImage] = None

        self.title(f"Update Face Images — {student['name']}")
        self.geometry("620x540")
        self.resizable(False, False)
        self.grab_set()
        self.protocol("WM_DELETE_WINDOW", self._close)

        card = ctk.CTkFrame(self, fg_color=COLORS["card_bg"], corner_radius=14)
        card.pack(fill="both", expand=True, padx=14, pady=14)

        self.header_lbl = ctk.CTkLabel(
            card,
            text=f"Recapture {self.min_photos}–{self.max_photos} photos for {student['name']} (0/{self.max_photos})",
            font=font(15, "bold"),
            text_color=COLORS["text_primary"],
        )
        self.header_lbl.pack(pady=(14, 6))

        self.video_lbl = ctk.CTkLabel(card, text="Starting webcam...", width=560, height=340, fg_color=COLORS["sidebar_bg"], corner_radius=10, text_color="#FFFFFF")
        self.video_lbl.pack(padx=16, pady=(0, 8))

        self.status_lbl = ctk.CTkLabel(card, text="", font=font(12), text_color=COLORS["text_secondary"])
        self.status_lbl.pack(pady=(0, 8))

        btns = ctk.CTkFrame(card, fg_color="transparent")
        btns.pack(fill="x", padx=16, pady=(0, 14))

        self.cap_btn = ctk.CTkButton(btns, text="Capture Photo", height=38, corner_radius=9, fg_color=COLORS["primary"], command=self._capture)
        self.cap_btn.pack(side="left", padx=(0, 8))

        self.save_btn = ctk.CTkButton(btns, text="Save & Re-encode", height=38, corner_radius=9, fg_color=COLORS["success"], state="disabled", command=self._save)
        self.save_btn.pack(side="left", padx=(0, 8))

        ctk.CTkButton(btns, text="Cancel", height=38, width=90, corner_radius=9, fg_color=COLORS["danger"], command=self._close).pack(side="right")

        self._start_cam()

    def _start_cam(self) -> None:
        ok, msg = self.camera.open()
        if not ok:
            self.status_lbl.configure(text=msg, text_color=COLORS["danger"])
            self.cap_btn.configure(state="disabled")
            return
        self._running = True
        self._tick()

    def _tick(self) -> None:
        if not self._running:
            return
        ok, frame = self.camera.read_frame(mirror=True)
        if ok and frame is not None:
            self._latest_frame = frame.copy()
            display = frame.copy()
            valid, fb, bbox = self.face_engine.validate_single_face(frame, min_face_size=75, min_sharpness=20.0)
            if bbox is not None:
                x, y, w, h = bbox
                cv2.rectangle(display, (x, y), (x + w, y + h), (72, 187, 82) if valid else (45, 165, 240), 2)
            self.status_lbl.configure(text=fb, text_color=COLORS["success"] if valid else COLORS["warning"])
            img = Image.fromarray(cv2.cvtColor(display, cv2.COLOR_BGR2RGB))
            img.thumbnail((560, 340), Image.Resampling.LANCZOS)
            self._live_img = ctk.CTkImage(light_image=img, dark_image=img, size=img.size)
            self.video_lbl.configure(image=self._live_img, text="")
        self._after_id = self.after(35, self._tick)

    def _capture(self) -> None:
        if self._latest_frame is None:
            return
        if len(self._frames) >= self.max_photos:
            return
        valid, msg, _bbox = self.face_engine.validate_single_face(self._latest_frame, min_face_size=75, min_sharpness=20.0)
        if not valid:
            self.status_lbl.configure(text=msg, text_color=COLORS["danger"])
            return
        self._frames.append(self._latest_frame.copy())
        self.header_lbl.configure(
            text=f"Recapture {self.min_photos}–{self.max_photos} photos for {self.student['name']} ({len(self._frames)}/{self.max_photos})"
        )
        if len(self._frames) >= self.min_photos:
            self.save_btn.configure(state="normal")

    def _save(self) -> None:
        self.save_btn.configure(state="disabled", text="Updating...")
        self.cap_btn.configure(state="disabled")
        frames = [f.copy() for f in self._frames]

        def work():
            ok, msg = self.mgmt_service.update_student_faces(
                self.student["student_id"],
                frames,
                progress_callback=lambda m: self.after(0, lambda t=m: self.status_lbl.configure(text=t)),
            )
            self.after(0, lambda: self._done(ok, msg))

        threading.Thread(target=work, daemon=True).start()

    def _done(self, ok: bool, msg: str) -> None:
        if ok:
            self._close()
            self.on_updated(msg)
        else:
            self.status_lbl.configure(text=msg, text_color=COLORS["danger"])
            self.save_btn.configure(state="normal", text="Save & Re-encode")
            self.cap_btn.configure(state="normal")

    def _close(self) -> None:
        self._running = False
        if self._after_id is not None:
            try:
                self.after_cancel(self._after_id)
            except Exception:
                pass
        self.camera.release()
        self.destroy()
