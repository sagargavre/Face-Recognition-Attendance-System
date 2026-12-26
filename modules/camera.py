"""
Safe webcam capture wrapper tailored for Windows laptops (including ASUS TUF Gaming A15).
Tries DirectShow first for fast startup, then falls back cleanly to default backend.
"""

from __future__ import annotations

import platform
import threading
from typing import List, Optional, Tuple

import cv2
import numpy as np


class WebcamError(RuntimeError):
    """Raised when the webcam cannot be opened or read."""


class CameraManager:
    """Thread-safe wrapper around OpenCV VideoCapture with guaranteed cleanup."""

    def __init__(
        self,
        camera_index: int = 0,
        frame_width: int = 640,
        frame_height: int = 480,
    ) -> None:
        self.camera_index = int(camera_index)
        self.frame_width = int(frame_width)
        self.frame_height = int(frame_height)
        self._cap: Optional[cv2.VideoCapture] = None
        self._lock = threading.Lock()

    def open(self) -> Tuple[bool, str]:
        """Open the webcam safely with backend fallbacks on Windows."""
        with self._lock:
            self._release_unlocked()

            backends: List[int]
            if platform.system() == "Windows":
                backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
            else:
                backends = [cv2.CAP_ANY]

            for backend in backends:
                cap = None
                try:
                    cap = cv2.VideoCapture(self.camera_index, backend)
                    if not cap.isOpened():
                        cap.release()
                        continue

                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

                    # Verify we can actually grab a frame (important on Windows permissions)
                    ok, frame = cap.read()
                    if ok and frame is not None and frame.size > 0:
                        self._cap = cap
                        return True, "Webcam connected successfully."
                    cap.release()
                except Exception:
                    if cap is not None:
                        try:
                            cap.release()
                        except Exception:
                            pass

            return (
                False,
                f"Unable to access webcam (index {self.camera_index}). "
                "Check that no other app is using it and Windows Camera Privacy permissions are enabled.",
            )

    def read_frame(self, mirror: bool = True) -> Tuple[bool, Optional[np.ndarray]]:
        """Read a single BGR frame from the webcam."""
        with self._lock:
            if self._cap is None or not self._cap.isOpened():
                return False, None
            ok, frame = self._cap.read()
            if not ok or frame is None or frame.size == 0:
                return False, None
            if mirror:
                frame = cv2.flip(frame, 1)
            return True, frame

    def is_opened(self) -> bool:
        with self._lock:
            return self._cap is not None and self._cap.isOpened()

    def _release_unlocked(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

    def release(self) -> None:
        """Release the webcam device safely."""
        with self._lock:
            self._release_unlocked()

    def __enter__(self) -> "CameraManager":
        ok, msg = self.open()
        if not ok:
            raise WebcamError(msg)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()


def list_available_cameras(max_index: int = 4) -> List[int]:
    """Probe camera indices to help users pick the right device in Settings."""
    found: List[int] = []
    backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
    for idx in range(max_index):
        cap = cv2.VideoCapture(idx, backend)
        try:
            if cap.isOpened():
                ok, frame = cap.read()
                if ok and frame is not None and frame.size > 0:
                    found.append(idx)
        finally:
            cap.release()
    return found
