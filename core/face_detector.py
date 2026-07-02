"""
Face Detector – locates faces in an image frame using OpenCV's YuNet ONNX model.

YuNet is a lightweight, high-performance face detector available in OpenCV's
Model Zoo. It outputs bounding boxes, confidence scores, and 5-point facial
landmarks using a single forward pass with built-in NMS.

Responsibilities:
- Load the YuNet ONNX model via cv2.FaceDetectorYN.create().
- Pre-process input frames (resize, convert to BGR blob).
- Run inference and return bounding boxes + confidence scores.
- Apply score thresholding to filter weak detections.
"""

from __future__ import annotations

import os
from typing import List, Tuple

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
_DEFAULT_MODEL_PATH: str = os.path.join(
    os.path.dirname(__file__), "..", "models", "detector.onnx"
)
_DEFAULT_INPUT_SIZE: Tuple[int, int] = (320, 320)
_SCORE_THRESHOLD: float = 0.6
_NMS_THRESHOLD: float = 0.3
_TOP_K: int = 5000


# ---------------------------------------------------------------------------
# FaceDetector
# ---------------------------------------------------------------------------
class FaceDetector:
    """YuNet-based face detector backed by an ONNX model."""

    def __init__(
        self,
        model_path: str | None = None,
        input_size: tuple[int, int] = _DEFAULT_INPUT_SIZE,
        score_threshold: float = _SCORE_THRESHOLD,
        nms_threshold: float = _NMS_THRESHOLD,
        top_k: int = _TOP_K,
    ) -> None:
        """
        Parameters
        ----------
        model_path : str or None
            Path to the YuNet ONNX file. Defaults to `models/detector.onnx`.
        input_size : (int, int)
            Input resolution (width, height) that the model expects.
        score_threshold : float
            Minimum confidence for a face to be kept.
        nms_threshold : float
            IoU threshold for Non-Maximum Suppression.
        top_k : int
            Maximum number of faces to keep before NMS.
        """
        self.model_path: str = model_path or _DEFAULT_MODEL_PATH
        self.input_size: Tuple[int, int] = tuple(input_size)
        self.score_threshold: float = score_threshold
        self.nms_threshold: float = nms_threshold
        self.top_k: int = top_k
        self._detector: cv2.FaceDetectorYN | None = None
        self._load_model()

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------
    def _load_model(self) -> None:
        """Instantiate the underlying cv2.FaceDetectorYN from the ONNX file."""
        if not os.path.isfile(self.model_path):
            raise FileNotFoundError(f"YuNet model not found at: {self.model_path}")

        self._detector = cv2.FaceDetectorYN.create(
            model=str(self.model_path),
            config="",
            input_size=self.input_size,
            score_threshold=self.score_threshold,
            nms_threshold=self.nms_threshold,
            top_k=self.top_k,
        )
        print(f"[FaceDetector] Loaded YuNet from {self.model_path}")
        print(f"  input_size={self.input_size}, "
              f"score_thr={self.score_threshold}, "
              f"nms_thr={self.nms_threshold}, top_k={self.top_k}")

    # ------------------------------------------------------------------
    # Core detection
    # ------------------------------------------------------------------
    def detect(
        self, frame: np.ndarray
    ) -> List[Tuple[int, int, int, int, float]]:
        """Run face detection on a BGR image frame.

        Parameters
        ----------
        frame : np.ndarray
            Input image in BGR format (H, W, 3), dtype uint8.

        Returns
        -------
        list of (x, y, w, h, confidence)
            Each tuple gives the top-left corner, width, height, and
            confidence score of a detected face. Returns an empty list
            when no faces are found.
        """
        if self._detector is None:
            raise RuntimeError("FaceDetector model is not loaded.")

        # Resize frame to the model's expected input size for inference.
        h, w = frame.shape[:2]
        self._detector.setInputSize((w, h))
        self._detector.setScoreThreshold(self.score_threshold)

        # Perform detection.
        # faces shape: (N, 15) where columns are:
        #   [0-3]  x, y, w, h
        #   [4-13] 5 facial landmarks (x, y pairs)
        #   [14]   confidence
        _, faces = self._detector.detect(frame)

        results: list[tuple[int, int, int, int, float]] = []
        if faces is None:
            return results

        for face in faces:
            x = int(face[0])
            y = int(face[1])
            bw = int(face[2])
            bh = int(face[3])
            conf = float(face[14])
            results.append((x, y, bw, bh, conf))

        return results


# ---------------------------------------------------------------------------
# Drawing helper
# ---------------------------------------------------------------------------
def draw_boxes(frame: np.ndarray,
               faces: list[tuple[int, int, int, int, float]],
               color: tuple[int, int, int] = (0, 255, 0)) -> np.ndarray:
    """Return a copy of *frame* with bounding boxes and confidences drawn."""
    out = frame.copy()
    for (x, y, w, h, conf) in faces:
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
        label = f"{conf:.2f}"
        cv2.putText(
            out, label, (x, y - 6),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1,
        )
    return out


# ---------------------------------------------------------------------------
# Headless test – process a single image and save the result
# ---------------------------------------------------------------------------
def test_image(image_path: str, output_path: str | None = None) -> None:
    """Detect faces in *image_path*, save annotated result.

    This works on headless machines (no GUI / imshow required).

    Parameters
    ----------
    image_path : str
        Path to the input image (jpg/png).
    output_path : str or None
        Where to write the annotated image. Defaults to
        `<image_path>_detected.jpg`.
    """
    detector = FaceDetector()

    frame = cv2.imread(image_path)
    if frame is None:
        print(f"[test_image] Could not read image: {image_path}")
        return

    faces = detector.detect(frame)
    print(f"[test_image] Found {len(faces)} face(s) in {image_path}")

    annotated = draw_boxes(frame, faces)
    out = output_path or f"{image_path}_detected.jpg"
    cv2.imwrite(out, annotated)
    print(f"[test_image] Saved annotated image to {out}")


# ---------------------------------------------------------------------------
# Standalone test – webcam feed with drawn bounding boxes (requires GUI)
# ---------------------------------------------------------------------------
def test_webcam() -> None:
    """Open the default webcam, detect faces in real time, and draw boxes.

    Press 'q' to quit.  Falls back gracefully when no GUI is available.

    This function is intended as a quick smoketest to verify the model
    loads correctly and produces sensible detections.
    """
    detector = FaceDetector()
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("[test_webcam] Could not open webcam. Exiting.")
        return

    print("[test_webcam] Starting webcam capture – press 'q' to quit.")
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            faces = detector.detect(frame)
            annotated = draw_boxes(frame, faces)

            cv2.imshow("Face Detector – YuNet (press q to quit)", annotated)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    except cv2.error as exc:
        print("[test_webcam] GUI not available (headless environment). "
              f"cv2.imshow failed: {exc}")
        print("[test_webcam] Use test_image() to verify detection instead.")
    finally:
        cap.release()
        cv2.destroyAllWindows()
    print("[test_webcam] Done.")


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        # Headless image mode: python face_detector.py photo.jpg
        test_image(sys.argv[1])
    else:
        test_webcam()
