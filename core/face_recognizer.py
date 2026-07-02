"""
Face Recognizer – extracts and compares face embeddings using MobileFaceNet.

MobileFaceNet is a lightweight CNN (< 5 MB) that produces compact 128-D or
512-D embedding vectors optimised for fast cosine-similarity matching.  The
model runs via ONNX Runtime and expects 112×112 RGB crops normalised to [-1, 1].

Responsibilities:
- Load the MobileFaceNet ONNX model from disk.
- Pre-process a BGR face crop → 112×112 RGB, normalised, NCHW layout.
- Run inference and return a unit-length embedding vector.
- Compute cosine similarity between two embeddings.
"""

from __future__ import annotations

import os
from typing import Optional

import cv2
import numpy as np

# Conditional import so the module is still importable for type-checking
# even when onnxruntime is not installed yet.
try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover
    ort = None


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
_DEFAULT_MODEL_PATH: str = os.path.join(
    os.path.dirname(__file__), "..", "models", "recognizer.onnx"
)
_REQUIRED_INPUT_SIZE: tuple[int, int] = (112, 112)

# MobileFaceNet preprocessing: scale pixels to [-1, 1]
_NORM_SCALE: float = 1.0 / 127.5
_NORM_OFFSET: tuple[float, float, float] = (1.0, 1.0, 1.0)


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------
def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two 1-D embedding vectors.

    Returns a value in [-1, 1] where 1 means identical direction.
    Both vectors are assumed to already be L2-normalised (unit length);
    if not, they will be normalised before comparison.
    """
    a = np.asarray(a, dtype=np.float32).ravel()
    b = np.asarray(b, dtype=np.float32).ravel()
    a_norm = np.linalg.norm(a)
    b_norm = np.linalg.norm(b)
    if a_norm < 1e-8 or b_norm < 1e-8:
        return 0.0
    return float(np.dot(a / a_norm, b / b_norm))


# ---------------------------------------------------------------------------
# FaceRecognizer
# ---------------------------------------------------------------------------
class FaceRecognizer:
    """MobileFaceNet-based face embedding extractor."""

    def __init__(
        self,
        model_path: str | None = None,
        input_size: tuple[int, int] = _REQUIRED_INPUT_SIZE,
    ) -> None:
        """
        Parameters
        ----------
        model_path : str or None
            Path to the MobileFaceNet ONNX file.  Defaults to
            ``models/recognizer.onnx``.
        input_size : (int, int)
            Required crop resolution (width, height).  Default 112×112.
        """
        self.model_path: str = model_path or _DEFAULT_MODEL_PATH
        self.input_size: tuple[int, int] = tuple(input_size)
        self._session: ort.InferenceSession | None = None
        # Populated by _load_model from the ONNX graph itself:
        self.input_name: str = ""
        self.output_name: str = ""
        self._load_model()

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------
    def _load_model(self) -> None:
        """Load the ONNX model and auto-detect input/output tensor names."""
        if ort is None:
            raise ImportError(
                "onnxruntime is required for FaceRecognizer.  "
                "Install with: pip install onnxruntime"
            )
        if not os.path.isfile(self.model_path):
            raise FileNotFoundError(
                f"Recogniser model not found at: {self.model_path}"
            )

        self._session = ort.InferenceSession(
            str(self.model_path),
            providers=["CPUExecutionProvider"],
        )

        # Auto-detect tensor names from the ONNX graph (works with any model).
        self.input_name = self._session.get_inputs()[0].name
        self.output_name = self._session.get_outputs()[0].name

        in_shape = self._session.get_inputs()[0].shape
        out_shape = self._session.get_outputs()[0].shape

        print(f"[FaceRecognizer] Loaded from {self.model_path}")
        print(f"  input:  name={self.input_name!r}, shape={in_shape}")
        print(f"  output: name={self.output_name!r}, shape={out_shape}")

    # ------------------------------------------------------------------
    # Preprocessing
    # ------------------------------------------------------------------
    def _preprocess(self, face_crop: np.ndarray) -> np.ndarray:
        """Convert a BGR face crop into a normalised NCHW blob.

        Steps
        -----
        1. Resize to ``(112, 112)``.
        2. BGR → RGB.
        3. Normalise pixels from [0, 255] to [-1, 1].
        4. Transpose from HWC to CHW and add batch dimension → (1, 3, 112, 112).
        """
        img = cv2.resize(face_crop, self.input_size)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)

        # Normalise to [-1, 1]
        img = img * _NORM_SCALE - np.array(_NORM_OFFSET, dtype=np.float32)

        # HWC → CHW → NCHW
        blob = np.expand_dims(np.transpose(img, (2, 0, 1)), axis=0)
        return blob.astype(np.float32)

    # ------------------------------------------------------------------
    # Embedding extraction
    # ------------------------------------------------------------------
    def extract_embedding(self, face_crop: np.ndarray) -> np.ndarray:
        """Extract a unit-length embedding vector from a BGR face crop.

        Parameters
        ----------
        face_crop : np.ndarray
            Cropped face image in BGR format (any size; will be resized).

        Returns
        -------
        np.ndarray
            1-D float32 embedding vector, L2-normalised to unit length.
        """
        if self._session is None:
            raise RuntimeError("FaceRecognizer model is not loaded.")

        blob = self._preprocess(face_crop)

        outputs = self._session.run(
            [self.output_name],
            {self.input_name: blob},
        )
        embedding = np.asarray(outputs[0], dtype=np.float32).ravel()

        # L2-normalise to unit length
        norm = np.linalg.norm(embedding)
        if norm > 1e-8:
            embedding /= norm

        return embedding

    # ------------------------------------------------------------------
    # Convenience: compare two face crops directly
    # ------------------------------------------------------------------
    def compare_faces(
        self, face_crop_1: np.ndarray, face_crop_2: np.ndarray
    ) -> float:
        """Convenience method: compute cosine similarity between two crops."""
        emb1 = self.extract_embedding(face_crop_1)
        emb2 = self.extract_embedding(face_crop_2)
        return cosine_similarity(emb1, emb2)


# ---------------------------------------------------------------------------
# Standalone test
# ---------------------------------------------------------------------------
def test_recognizer(image_path: str | None = None) -> None:
    """Quick smoke test – loads the model and runs inference on a dummy crop.

    If *image_path* is provided, attempts to detect and recognise the first
    face found (requires ``face_detector`` to be on the path).
    """
    rec = FaceRecognizer()

    # Dummy crop – a 112×112 random-noise image
    dummy = np.random.randint(0, 256, (112, 112, 3), dtype=np.uint8)
    emb = rec.extract_embedding(dummy)
    print(f"[test_recognizer] Embedding dim = {emb.shape[0]}, "
          f"norm = {np.linalg.norm(emb):.6f}")

    if image_path:
        frame = cv2.imread(image_path)
        if frame is None:
            print(f"[test_recognizer] Could not read: {image_path}")
            return

        # Try to use face_detector to get a crop
        try:
            from core.face_detector import FaceDetector  # noqa: PLC0415
            fd = FaceDetector()
            faces = fd.detect(frame)
            if faces:
                x, y, w, h, conf = faces[0]
                crop = frame[y:y + h, x:x + w]
                emb2 = rec.extract_embedding(crop)
                print(f"[test_recognizer] Extracted embedding from first face "
                      f"(conf={conf:.2f}), dim={emb2.shape[0]}")
            else:
                print("[test_recognizer] No faces found in image.")
        except ImportError:
            print("[test_recognizer] face_detector not available; "
                  "skipping live crop test.")

    print("[test_recognizer] Done.")


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    test_recognizer(sys.argv[1] if len(sys.argv) > 1 else None)
