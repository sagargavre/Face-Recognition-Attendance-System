"""
Real-time face recognition controller:
- Loads registered FaceNet512 embeddings from SQLite
- Detects faces on every frame using OpenCV for responsive FPS
- Runs FaceNet512 matching asynchronously at a configurable interval
- Applies cooldown per student to avoid repeated recognition alerts
- Automatically marks attendance once per day
- Draws green bounding boxes (recognized) and red bounding boxes (unknown)
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from config import load_settings
from database.db_connection import db_session
from modules.attendance import AttendanceService
from modules.face_engine import (
    FaceEngine,
    FaceEngineError,
    deserialize_embedding,
    get_shared_face_engine,
    match_embedding,
)


@dataclass
class RecognitionOverlay:
    """Cached recognition result drawn smoothly between embedding inference passes."""
    bbox: Tuple[int, int, int, int]
    label: str
    sub_label: str
    confidence: float
    is_recognized: bool
    student_id: Optional[str] = None
    attendance_status: str = ""
    updated_at: float = field(default_factory=time.time)


class RealTimeRecognizer:
    """Stateful real-time face recognition & automatic attendance processor."""

    def __init__(
        self,
        db_path: Optional[Path | str] = None,
        face_engine: Optional[FaceEngine] = None,
        attendance_service: Optional[AttendanceService] = None,
        on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        self.db_path = db_path
        self.face_engine = face_engine or get_shared_face_engine()
        self.attendance_service = attendance_service or AttendanceService(db_path=db_path)
        self.on_event = on_event

        self._gallery: List[Dict[str, Any]] = []
        self._gallery_lock = threading.Lock()
        self._last_seen_cooldown: Dict[str, float] = {}
        self._cached_overlays: List[RecognitionOverlay] = []
        self._last_infer_time: float = 0.0
        self._is_inferring = False
        self._overlays_lock = threading.Lock()

        self.refresh_settings()
        self.reload_gallery()

    def refresh_settings(self) -> Dict[str, Any]:
        """Reload recognition threshold, metric, cooldown, and interval from settings."""
        self.settings = load_settings()
        self.threshold = float(self.settings.get("recognition_threshold", 0.35))
        self.metric = str(self.settings.get("distance_metric", "cosine"))
        self.cooldown_seconds = float(self.settings.get("cooldown_seconds", 30))
        self.interval_seconds = float(self.settings.get("recognition_interval_ms", 900)) / 1000.0
        return self.settings

    def reload_gallery(self) -> int:
        """Load all registered student embeddings from SQLite into memory."""
        gallery: List[Dict[str, Any]] = []
        with db_session(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT
                    e.embedding_id,
                    e.face_embedding,
                    s.student_id,
                    s.name,
                    s.roll_number,
                    s.department,
                    s.class_name
                FROM Face_Embeddings e
                INNER JOIN Students s ON s.student_id = e.student_id
                """
            ).fetchall()

        for row in rows:
            try:
                emb = deserialize_embedding(row["face_embedding"])
                gallery.append(
                    {
                        "student_id": str(row["student_id"]),
                        "name": str(row["name"]),
                        "roll_number": str(row["roll_number"]),
                        "department": str(row["department"]),
                        "class_name": str(row["class_name"]),
                        "embedding": emb,
                    }
                )
            except Exception:
                continue

        with self._gallery_lock:
            self._gallery = gallery
        return len(gallery)

    def get_gallery_stats(self) -> Dict[str, int]:
        """Return count of unique students and total embeddings loaded."""
        with self._gallery_lock:
            unique_students = len({item["student_id"] for item in self._gallery})
            total_embeddings = len(self._gallery)
        return {"students": unique_students, "embeddings": total_embeddings}

    def process_frame(self, bgr_frame: np.ndarray) -> np.ndarray:
        """
        Detect faces in real time, trigger FaceNet512 recognition periodically
        in a worker thread (keeping UI video smooth), and return annotated BGR frame.
        """
        annotated = bgr_frame.copy()
        boxes = self.face_engine.detect_faces(bgr_frame, min_size=(70, 70))
        now = time.time()

        # Schedule embedding matching asynchronously if interval elapsed
        if (
            boxes
            and self.face_engine.is_model_ready
            and not self._is_inferring
            and (now - self._last_infer_time) >= self.interval_seconds
        ):
            self._last_infer_time = now
            self._is_inferring = True
            frame_snapshot = bgr_frame.copy()
            boxes_snapshot = list(boxes)
            worker = threading.Thread(
                target=self._run_recognition_pass,
                args=(frame_snapshot, boxes_snapshot),
                daemon=True,
            )
            worker.start()

        # Draw cached overlays aligned to detected boxes (fallback to "Scanning...")
        with self._overlays_lock:
            overlays = list(self._cached_overlays)

        if not boxes:
            # Clear stale overlays shortly after faces leave the frame
            if overlays and (now - overlays[0].updated_at) > 0.8:
                with self._overlays_lock:
                    self._cached_overlays = []
            return annotated

        for box in boxes:
            best_overlay = self._find_closest_overlay(box, overlays, now)
            if best_overlay is not None:
                self._draw_box(
                    annotated,
                    box,
                    best_overlay.label,
                    best_overlay.sub_label,
                    is_recognized=best_overlay.is_recognized,
                )
            else:
                label = "Scanning..." if self.face_engine.is_model_ready else "Loading Model..."
                self._draw_neutral_box(annotated, box, label)

        return annotated

    def _run_recognition_pass(
        self,
        bgr_frame: np.ndarray,
        boxes: List[Tuple[int, int, int, int]],
    ) -> None:
        """Background pass that extracts embeddings, matches gallery, and marks attendance."""
        new_overlays: List[RecognitionOverlay] = []
        now = time.time()

        try:
            with self._gallery_lock:
                gallery_copy = list(self._gallery)

            for box in boxes:
                crop = self.face_engine.crop_face_with_margin(bgr_frame, box, margin_ratio=0.22)
                try:
                    probe = self.face_engine.extract_embedding(
                        crop, enforce_detection=False, detector_backend="skip"
                    )
                except FaceEngineError:
                    new_overlays.append(
                        RecognitionOverlay(
                            bbox=box,
                            label="Unknown Person",
                            sub_label="Could not analyze face",
                            confidence=0.0,
                            is_recognized=False,
                            updated_at=now,
                        )
                    )
                    continue

                match = match_embedding(
                    probe,
                    gallery_copy,
                    threshold=self.threshold,
                    metric=self.metric,
                )

                if match and match["matched"]:
                    sid = match["student_id"]
                    name = match["name"]
                    conf = match["confidence"]
                    status_text = self._handle_recognized_student(match)

                    new_overlays.append(
                        RecognitionOverlay(
                            bbox=box,
                            label=f"{name} ({sid})",
                            sub_label=f"Match: {conf:.1f}% | {status_text}",
                            confidence=conf,
                            is_recognized=True,
                            student_id=sid,
                            attendance_status=status_text,
                            updated_at=now,
                        )
                    )
                else:
                    conf = match["confidence"] if match else 0.0
                    new_overlays.append(
                        RecognitionOverlay(
                            bbox=box,
                            label="Unknown Person",
                            sub_label=f"No Match ({conf:.1f}%)",
                            confidence=conf,
                            is_recognized=False,
                            updated_at=now,
                        )
                    )
                    self._emit_event(
                        {
                            "type": "unknown",
                            "message": f"Unknown face detected (similarity {conf:.1f}%).",
                            "confidence": conf,
                        }
                    )

            with self._overlays_lock:
                self._cached_overlays = new_overlays
        finally:
            self._is_inferring = False

    def _handle_recognized_student(self, match: Dict[str, Any]) -> str:
        """Apply cooldown deduplication and automatically mark attendance."""
        sid = match["student_id"]
        now = time.time()
        last_seen = self._last_seen_cooldown.get(sid, 0.0)

        if (now - last_seen) < self.cooldown_seconds:
            return "Recognized (Cooldown)"

        self._last_seen_cooldown[sid] = now
        newly_marked, msg, info = self.attendance_service.mark_attendance(
            student_id=sid,
            status="Present",
            confidence=match["confidence"],
        )

        if newly_marked:
            self._emit_event(
                {
                    "type": "attendance_marked",
                    "student_id": sid,
                    "name": match["name"],
                    "confidence": match["confidence"],
                    "time": info.get("time", ""),
                    "date": info.get("date", ""),
                    "message": msg,
                }
            )
            return "Marked Present!"
        else:
            self._emit_event(
                {
                    "type": "already_marked",
                    "student_id": sid,
                    "name": match["name"],
                    "confidence": match["confidence"],
                    "message": msg,
                }
            )
            return "Already Marked Today"

    def _emit_event(self, payload: Dict[str, Any]) -> None:
        if self.on_event is not None:
            try:
                self.on_event(payload)
            except Exception:
                pass

    @staticmethod
    def _find_closest_overlay(
        box: Tuple[int, int, int, int],
        overlays: List[RecognitionOverlay],
        now: float,
    ) -> Optional[RecognitionOverlay]:
        if not overlays:
            return None
        bx, by, bw, bh = box
        bcx, bcy = bx + bw / 2.0, by + bh / 2.0

        best: Optional[RecognitionOverlay] = None
        best_dist = float("inf")
        for ov in overlays:
            if (now - ov.updated_at) > 2.5:
                continue
            ox, oy, ow, oh = ov.bbox
            ocx, ocy = ox + ow / 2.0, oy + oh / 2.0
            dist = ((bcx - ocx) ** 2 + (bcy - ocy) ** 2) ** 0.5
            max_allowed = max(bw, bh, ow, oh) * 0.9
            if dist < max_allowed and dist < best_dist:
                best = ov
                best_dist = dist
        return best

    @staticmethod
    def _draw_box(
        frame: np.ndarray,
        box: Tuple[int, int, int, int],
        title: str,
        subtitle: str,
        is_recognized: bool,
    ) -> None:
        x, y, w, h = box
        # BGR colors: Emerald Green for recognized, Crimson Red for unknown
        color = (72, 187, 82) if is_recognized else (59, 68, 229)

        # Clean outer rectangle + stylized corner brackets
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        corner_len = max(14, min(28, int(min(w, h) * 0.22)))
        t = 4
        # Top-left
        cv2.line(frame, (x, y), (x + corner_len, y), color, t)
        cv2.line(frame, (x, y), (x, y + corner_len), color, t)
        # Top-right
        cv2.line(frame, (x + w, y), (x + w - corner_len, y), color, t)
        cv2.line(frame, (x + w, y), (x + w, y + corner_len), color, t)
        # Bottom-left
        cv2.line(frame, (x, y + h), (x + corner_len, y + h), color, t)
        cv2.line(frame, (x, y + h), (x, y + h - corner_len), color, t)
        # Bottom-right
        cv2.line(frame, (x + w, y + h), (x + w - corner_len, y + h), color, t)
        cv2.line(frame, (x + w, y + h), (x + w, y + h - corner_len), color, t)

        # Label banner above box (or below if near top edge)
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw1, th1), _ = cv2.getTextSize(title, font, 0.58, 2)
        (tw2, th2), _ = cv2.getTextSize(subtitle, font, 0.45, 1)
        banner_w = max(tw1, tw2) + 16
        banner_h = th1 + th2 + 16

        if y - banner_h - 4 >= 0:
            bx1, by1 = x, y - banner_h - 2
        else:
            bx1, by1 = x, min(frame.shape[0] - banner_h, y + h + 2)
        bx2 = min(frame.shape[1], bx1 + banner_w)
        by2 = by1 + banner_h

        cv2.rectangle(frame, (bx1, by1), (bx2, by2), color, -1)
        cv2.putText(
            frame,
            title,
            (bx1 + 8, by1 + th1 + 5),
            font,
            0.58,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            subtitle,
            (bx1 + 8, by1 + th1 + th2 + 11),
            font,
            0.45,
            (245, 248, 255),
            1,
            cv2.LINE_AA,
        )

    @staticmethod
    def _draw_neutral_box(
        frame: np.ndarray,
        box: Tuple[int, int, int, int],
        label: str,
    ) -> None:
        x, y, w, h = box
        color = (230, 165, 45)  # Amber scanning indicator
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), _ = cv2.getTextSize(label, font, 0.52, 2)
        by1 = max(0, y - th - 12)
        cv2.rectangle(frame, (x, by1), (x + tw + 14, by1 + th + 10), color, -1)
        cv2.putText(
            frame, label, (x + 7, by1 + th + 4), font, 0.52, (255, 255, 255), 1, cv2.LINE_AA
        )

    def clear_cooldowns(self) -> None:
        """Reset recognition cooldown cache (e.g., for a new class session)."""
        self._last_seen_cooldown.clear()
