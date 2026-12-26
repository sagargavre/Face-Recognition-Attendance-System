"""
Face detection, validation, FaceNet512 embedding generation (via DeepFace),
and vector matching utilities.

NOTE ON SECURITY:
Standard 2D face recognition does NOT include liveness/anti-spoofing detection
(e.g., rejecting a printed photo or phone screen). Liveness detection should be
treated as a separate optional enhancement module.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

# Ensure Keras 2 compatibility before DeepFace/TensorFlow import
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from config import MODEL_NAME

# OpenCV Haar Cascade for fast, lightweight real-time detection
_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"


class FaceEngineError(RuntimeError):
    """Raised when face detection or embedding extraction fails."""


def serialize_embedding(embedding: np.ndarray) -> bytes:
    """Serialize a 1D float32 embedding vector into compact raw bytes for SQLite BLOB."""
    arr = np.asarray(embedding, dtype=np.float32).reshape(-1)
    return arr.tobytes()


def deserialize_embedding(blob: bytes) -> np.ndarray:
    """Deserialize a SQLite BLOB back into a 1D float32 NumPy array."""
    if not blob:
        raise ValueError("Empty embedding BLOB.")
    return np.frombuffer(blob, dtype=np.float32).copy()


def cosine_distance(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine distance (0 = identical, 1 = orthogonal, 2 = opposite)."""
    a = np.asarray(vec_a, dtype=np.float32).reshape(-1)
    b = np.asarray(vec_b, dtype=np.float32).reshape(-1)
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 1.0
    similarity = float(np.dot(a, b) / (norm_a * norm_b))
    similarity = max(-1.0, min(1.0, similarity))
    return 1.0 - similarity


def euclidean_l2_distance(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute L2-normalized Euclidean distance between two embeddings."""
    a = np.asarray(vec_a, dtype=np.float32).reshape(-1)
    b = np.asarray(vec_b, dtype=np.float32).reshape(-1)
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 2.0
    a_n = a / norm_a
    b_n = b / norm_b
    return float(np.linalg.norm(a_n - b_n))


def compute_distance(
    vec_a: np.ndarray,
    vec_b: np.ndarray,
    metric: str = "cosine",
) -> float:
    """Compute distance between two face embeddings using the configured metric."""
    if metric == "euclidean_l2":
        return euclidean_l2_distance(vec_a, vec_b)
    return cosine_distance(vec_a, vec_b)


def distance_to_confidence(
    distance: float,
    threshold: float,
    metric: str = "cosine",
) -> float:
    """
    Convert raw embedding distance into an intuitive 0–100% similarity score
    for UI display.
    """
    if metric == "euclidean_l2":
        # L2-normalized distance is in [0, 2]; identical = 0
        raw_sim = max(0.0, 1.0 - (distance / 2.0))
    else:
        # Cosine distance is in [0, 2]; identical = 0
        raw_sim = max(0.0, 1.0 - distance)

    # Calibrate slightly around threshold so matches clearly show high confidence
    if distance <= threshold:
        scaled = 70.0 + 30.0 * max(0.0, 1.0 - (distance / max(threshold, 1e-6)))
        return round(min(99.9, max(scaled, raw_sim * 100.0)), 1)
    return round(max(0.0, min(69.9, raw_sim * 100.0)), 1)


def match_embedding(
    probe_embedding: np.ndarray,
    gallery: List[Dict[str, Any]],
    threshold: float = 0.35,
    metric: str = "cosine",
) -> Optional[Dict[str, Any]]:
    """
    Compare a probe embedding against all registered student embeddings.

    Each entry in `gallery` must contain:
      - student_id: str
      - name: str
      - roll_number: str (optional)
      - embedding: np.ndarray

    Returns the best match dict (with `distance`, `confidence`, `matched`: bool)
    or None if gallery is empty.
    """
    if not gallery:
        return None

    best_by_student: Dict[str, Dict[str, Any]] = {}
    for item in gallery:
        dist = compute_distance(probe_embedding, item["embedding"], metric=metric)
        sid = item["student_id"]
        if sid not in best_by_student or dist < best_by_student[sid]["distance"]:
            best_by_student[sid] = {
                "student_id": sid,
                "name": item["name"],
                "roll_number": item.get("roll_number", ""),
                "department": item.get("department", ""),
                "class_name": item.get("class_name", ""),
                "distance": float(dist),
            }

    best = min(best_by_student.values(), key=lambda entry: entry["distance"])
    best["confidence"] = distance_to_confidence(best["distance"], threshold, metric=metric)
    best["matched"] = best["distance"] <= threshold
    best["threshold"] = threshold
    return best


class FaceEngine:
    """
    High-level engine combining:
    - Fast OpenCV Haar face detection for real-time bounding boxes & photo validation
    - DeepFace FaceNet512 model for 512-D embedding extraction
    """

    def __init__(self, model_name: str = MODEL_NAME) -> None:
        self.model_name = model_name
        self._cascade = cv2.CascadeClassifier(_CASCADE_PATH)
        self._deepface = None
        self._model_loaded = False
        self._load_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._last_error: str = ""

    @property
    def is_model_ready(self) -> bool:
        return self._model_loaded

    @property
    def last_error(self) -> str:
        return self._last_error

    def detect_faces(
        self,
        bgr_frame: np.ndarray,
        min_size: Tuple[int, int] = (70, 70),
    ) -> List[Tuple[int, int, int, int]]:
        """Detect faces in a BGR frame and return sorted (x, y, w, h) boxes (largest first)."""
        if bgr_frame is None or bgr_frame.size == 0:
            return []
        if self._cascade.empty():
            raise FaceEngineError("OpenCV Haar cascade classifier failed to load.")

        gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        faces = self._cascade.detectMultiScale(
            gray,
            scaleFactor=1.15,
            minNeighbors=5,
            minSize=min_size,
            flags=cv2.CASCADE_SCALE_IMAGE,
        )
        if len(faces) == 0:
            return []
        boxes = [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces]
        boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
        return boxes

    def validate_single_face(
        self,
        bgr_frame: np.ndarray,
        min_face_size: int = 90,
        min_sharpness: float = 35.0,
    ) -> Tuple[bool, str, Optional[Tuple[int, int, int, int]]]:
        """
        Validate that a registration frame contains exactly one clear, well-sized face.
        Returns (is_valid, feedback_message, bbox).
        """
        if bgr_frame is None or bgr_frame.size == 0:
            return False, "Empty camera frame received.", None

        boxes = self.detect_faces(bgr_frame, min_size=(60, 60))
        if len(boxes) == 0:
            return False, "No face detected. Position your face clearly in front of the camera.", None
        if len(boxes) > 1:
            return False, f"{len(boxes)} faces detected. Ensure only one student is in frame.", None

        x, y, w, h = boxes[0]
        if w < min_face_size or h < min_face_size:
            return False, "Face is too far away. Please move closer to the webcam.", boxes[0]

        # Check focus/blur using Laplacian variance on the cropped face
        crop = bgr_frame[max(0, y):y + h, max(0, x):x + w]
        gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        sharpness = float(cv2.Laplacian(gray_crop, cv2.CV_64F).var())
        if sharpness < min_sharpness:
            return False, "Image is slightly blurry. Hold still in good lighting and try again.", boxes[0]

        brightness = float(np.mean(gray_crop))
        if brightness < 38.0:
            return False, "Lighting is too dark. Move to a brighter area or face a light source.", boxes[0]
        if brightness > 235.0:
            return False, "Lighting is overexposed. Avoid strong backlight behind your face.", boxes[0]

        return True, "Face detected and ready!", boxes[0]

    def load_model(self, progress_callback: Optional[Callable[[str], None]] = None) -> bool:
        """
        Load DeepFace and warm up the FaceNet512 model weights.
        Downloads weights automatically on first run if not already cached locally.
        """
        with self._load_lock:
            if self._model_loaded:
                return True
            try:
                if progress_callback:
                    progress_callback(f"Loading DeepFace ({self.model_name}) model...")
                from deepface import DeepFace  # type: ignore

                self._deepface = DeepFace
                # Build/cache the model weights once so later calls are fast
                DeepFace.build_model(model_name=self.model_name)

                # Warm-up inference with a dummy image to compile TF graph
                if progress_callback:
                    progress_callback("Warming up FaceNet512 inference engine...")
                dummy = np.zeros((160, 160, 3), dtype=np.uint8)
                with self._infer_lock:
                    DeepFace.represent(
                        img_path=dummy,
                        model_name=self.model_name,
                        detector_backend="skip",
                        enforce_detection=False,
                    )

                self._model_loaded = True
                self._last_error = ""
                if progress_callback:
                    progress_callback("FaceNet512 model ready.")
                return True
            except Exception as exc:
                self._last_error = str(exc)
                if progress_callback:
                    progress_callback(f"Model load error: {exc}")
                return False

    def extract_embedding(
        self,
        image_input: np.ndarray | str | Path,
        enforce_detection: bool = False,
        detector_backend: str = "skip",
    ) -> np.ndarray:
        """
        Generate a 512-dimensional FaceNet512 embedding vector from a BGR numpy image
        (typically a cropped face with margin) or image file path.
        """
        if not self._model_loaded:
            ok = self.load_model()
            if not ok:
                raise FaceEngineError(
                    f"Could not initialize DeepFace ({self.model_name}): {self._last_error}"
                )

        if isinstance(image_input, Path):
            img_arg: Any = str(image_input)
        elif isinstance(image_input, np.ndarray):
            # DeepFace expects BGR numpy arrays just like OpenCV
            img_arg = image_input
        else:
            img_arg = str(image_input)

        try:
            with self._infer_lock:
                results = self._deepface.represent(
                    img_path=img_arg,
                    model_name=self.model_name,
                    detector_backend=detector_backend,
                    enforce_detection=enforce_detection,
                    align=True if detector_backend != "skip" else False,
                )
        except Exception as exc:
            raise FaceEngineError(f"Face embedding extraction failed: {exc}") from exc

        if not results or "embedding" not in results[0]:
            raise FaceEngineError("No embedding returned by FaceNet512.")

        embedding = np.asarray(results[0]["embedding"], dtype=np.float32).reshape(-1)
        if embedding.size == 0 or not np.all(np.isfinite(embedding)):
            raise FaceEngineError("Invalid embedding vector generated.")
        return embedding

    @staticmethod
    def crop_face_with_margin(
        bgr_frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        margin_ratio: float = 0.22,
    ) -> np.ndarray:
        """Crop a face bounding box with padding so FaceNet512 captures full facial geometry."""
        h_img, w_img = bgr_frame.shape[:2]
        x, y, w, h = bbox
        mx = int(w * margin_ratio)
        my = int(h * margin_ratio)
        x1 = max(0, x - mx)
        y1 = max(0, y - my)
        x2 = min(w_img, x + w + mx)
        y2 = min(h_img, y + h + my)
        crop = bgr_frame[y1:y2, x1:x2]
        if crop.size == 0:
            return bgr_frame
        return crop.copy()


# Process-wide shared engine singleton so weights are only loaded into RAM once
_shared_engine: Optional[FaceEngine] = None
_shared_engine_lock = threading.Lock()


def get_shared_face_engine() -> FaceEngine:
    """Return the singleton FaceEngine instance."""
    global _shared_engine
    with _shared_engine_lock:
        if _shared_engine is None:
            _shared_engine = FaceEngine()
        return _shared_engine
