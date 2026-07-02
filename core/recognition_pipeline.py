"""
Recognition Pipeline – orchestrates detection → recognition → attendance logging.

Runs in a background thread and combines the following optimisations:

- **Frame skipping**       – only process every Nth frame to reduce CPU load.
- **Motion gate**          – skip detection entirely if the scene hasn't changed
                              (frame differencing against the last processed frame).
- **Cooldown logic**       – after a successful match, suppress re-recognition of
                              the *same* employee for a configurable window (default
                              60 s), preventing duplicate attendance entries.

Pipeline loop (per frame):
  1. Capture frame from camera (source from ``config.py``).
  2. Frame-skip counter → skip if not yet at the Nth frame.
  3. Motion gate → compare with last processed frame; skip if scene static.
  4. Face detection → get bounding boxes.
  5. Per detected face:
     a. Crop → extract embedding.
     b. Compare against all employee embeddings (cosine similarity).
     c. If best similarity ≥ match_threshold AND employee NOT on cooldown:
        → write attendance record to SQLite ``attendance_queue`` table.
        → mark employee as on cooldown.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

import config
from core.face_detector import FaceDetector
from core.face_recognizer import FaceRecognizer, cosine_similarity
from db.local_cache import add_attendance, get_all_employees

# ---------------------------------------------------------------------------
# Logger
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------
@dataclass
class MatchResult:
    """Outcome of matching one detected face against the employee DB."""

    bbox: Tuple[int, int, int, int]       # (x, y, w, h)
    detection_conf: float                  # detector confidence
    best_match_id: int | None              # employee id (int) or None for unknown
    best_match_name: str | None
    similarity: float                      # cosine similarity to best match
    logged: bool = False                   # True if attendance was written


@dataclass
class FrameStats:
    """Rolling counters for monitoring / health checks."""

    frames_captured: int = 0
    frames_processed: int = 0              # after skip + motion gate
    detections_total: int = 0
    matches_total: int = 0                 # successful recognitions
    attendance_logged: int = 0             # actual DB writes (excl. cooldown)
    avg_latency_ms: float = 0.0
    _latency_window: deque[float] = field(
        default_factory=lambda: deque(maxlen=50)
    )


# ---------------------------------------------------------------------------
# RecognitionPipeline
# ---------------------------------------------------------------------------
class RecognitionPipeline:
    """Background pipeline: camera → detect → recognise → log attendance.

    All configurable parameters are read from ``config.py`` at construction
    time and can be overridden via environment variables.
    """

    def __init__(
        self,
        db_path: str | None = None,
        *,
        frame_skip: int | None = None,
        motion_threshold: float | None = None,
        cooldown_seconds: float | None = None,
        match_threshold: float | None = None,
        detector_score_threshold: float | None = None,
        camera_id: int | str | None = None,
    ) -> None:
        """
        Parameters
        ----------
        db_path : str or None
            Path to the SQLite database.  Defaults to ``config.DB_PATH``.
        frame_skip : int or None
            Process every Nth frame.  Defaults to ``config.FRAME_SKIP``.
        motion_threshold : float or None
            Mean absolute pixel difference below which the scene is
            considered static and detection is skipped.
        cooldown_seconds : float or None
            Seconds to suppress re-recognition of the same matched employee.
            Defaults to ``config.COOLDOWN_SECONDS`` (60 s).
        match_threshold : float or None
            Minimum cosine similarity to consider a face as matched.
        detector_score_threshold : float or None
            Forwarded to FaceDetector – minimum face confidence.
        camera_id : int or str or None
            OpenCV camera index (0 = default webcam) or RTSP/device path.
            Defaults to ``config.CAMERA_ID``.
        """
        self.db_path: str = db_path or config.DB_PATH
        self.frame_skip: int = max(
            1, frame_skip if frame_skip is not None else config.FRAME_SKIP
        )
        self.motion_threshold: float = (
            motion_threshold
            if motion_threshold is not None
            else config.MOTION_THRESHOLD
        )
        self.cooldown_seconds: float = (
            cooldown_seconds
            if cooldown_seconds is not None
            else config.COOLDOWN_SECONDS
        )
        self.match_threshold: float = (
            match_threshold
            if match_threshold is not None
            else config.MATCH_THRESHOLD
        )
        self._detector_score_threshold: float = (
            detector_score_threshold
            if detector_score_threshold is not None
            else config.DETECTOR_SCORE_THRESHOLD
        )
        self.camera_id: int | str = (
            camera_id if camera_id is not None else config.CAMERA_ID
        )

        # Subsystems (lazy‑init in start())
        self._detector: FaceDetector | None = None
        self._recognizer: FaceRecognizer | None = None

        # Employee DB cache (refreshed periodically)
        self._employees: list[dict[str, Any]] = []
        self._last_employee_load: float = 0.0

        # Cooldown map: employee_id (int) → last_logged_timestamp
        self._cooldowns: Dict[int, float] = {}

        # Thread control
        self._lock: threading.Lock = threading.Lock()
        self._stop_event: threading.Event = threading.Event()
        self._thread: threading.Thread | None = None

        # Stats
        self.stats = FrameStats()

    # ------------------------------------------------------------------
    # Lifecycle (thread-safe)
    # ------------------------------------------------------------------
    def start(self) -> None:
        """Launch the pipeline in a background daemon thread.

        Safe to call from any thread; idempotent if already running.
        Errors during model loading surface immediately in the caller.
        """
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                logger.info("Pipeline already running – ignoring start().")
                return

            # Lazy-load models in the caller thread so any failures
            # (missing files, corrupt ONNX) are raised synchronously.
            logger.info("Loading detection & recognition models …")
            self._detector = FaceDetector(
                score_threshold=self._detector_score_threshold,
            )
            self._recognizer = FaceRecognizer()

            # Load employee embeddings from SQLite on startup.
            self._refresh_employees()

            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._run,
                name="recognition-pipeline",
                daemon=True,
            )
            self._thread.start()
            logger.info(
                "Pipeline started – camera=%s, skip=%d, motion_thr=%.1f, "
                "cooldown=%ds, match_thr=%.2f",
                self.camera_id,
                self.frame_skip,
                self.motion_threshold,
                self.cooldown_seconds,
                self.match_threshold,
            )

    def stop(self) -> None:
        """Signal the pipeline to stop and wait for the thread to exit.

        Safe to call from any thread; idempotent if already stopped.
        """
        logger.info("Stopping pipeline …")
        self._stop_event.set()
        with self._lock:
            thread = self._thread
        if thread is not None:
            thread.join(timeout=5.0)
            if thread.is_alive():
                logger.warning("Pipeline thread did not exit within 5 s.")
        logger.info("Pipeline stopped.")

    @property
    def running(self) -> bool:
        """Return True if the background thread is alive."""
        return self._thread is not None and self._thread.is_alive()

    # ------------------------------------------------------------------
    # Main loop (runs in background thread)
    # ------------------------------------------------------------------
    def _run(self) -> None:
        """Camera capture loop – frame skip → motion gate → detect → recognise."""
        cap = cv2.VideoCapture(self.camera_id)
        if not cap.isOpened():
            logger.error("Cannot open camera: %s", self.camera_id)
            return

        frame_idx: int = 0
        last_gray: np.ndarray | None = None  # for motion gate

        logger.info("Camera %s opened – entering main loop.", self.camera_id)

        try:
            while not self._stop_event.is_set():
                t_start = time.perf_counter()

                ret, frame = cap.read()
                if not ret:
                    time.sleep(0.05)
                    continue

                self.stats.frames_captured += 1
                frame_idx += 1

                # --- 1. Frame skip ------------------------------------
                if frame_idx % self.frame_skip != 0:
                    continue

                # --- 2. Motion gate -----------------------------------
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                if not self._motion_detected(last_gray, gray):
                    continue
                # Update reference frame for next motion check.
                last_gray = gray.copy()

                self.stats.frames_processed += 1

                # --- 3. Periodic employee refresh (every 30 s) --------
                self._refresh_employees_if_stale()

                # --- 4. Detection -------------------------------------
                assert self._detector is not None
                faces = self._detector.detect(frame)
                self.stats.detections_total += len(faces)

                # --- 5. Recognition + matching + attendance logging --
                for x, y, w, h, det_conf in faces:
                    try:
                        result = self._process_face(frame, x, y, w, h, det_conf)
                    except Exception:
                        logger.exception(
                            "Error processing face at bbox=(%d,%d,%d,%d)",
                            x, y, w, h,
                        )
                        continue

                    if result.logged:
                        self.stats.attendance_logged += 1

                # --- 6. Latency tracking ------------------------------
                elapsed = (time.perf_counter() - t_start) * 1000
                self.stats._latency_window.append(elapsed)
                if self.stats._latency_window:
                    self.stats.avg_latency_ms = (
                        sum(self.stats._latency_window)
                        / len(self.stats._latency_window)
                    )
        except Exception:
            logger.exception("Unhandled error in pipeline main loop – exiting.")
        finally:
            cap.release()
            logger.info("Camera released.")

    # ------------------------------------------------------------------
    # Motion gate
    # ------------------------------------------------------------------
    def _motion_detected(
        self, prev_gray: np.ndarray | None, curr_gray: np.ndarray
    ) -> bool:
        """Return True if the scene has changed enough to warrant detection.

        Uses mean absolute pixel difference on a down-sampled grayscale
        frame for speed, compared against ``self.motion_threshold``.
        """
        if prev_gray is None:
            return True  # first frame → always process

        # Downsample for speed (4× reduction).
        small_prev = cv2.resize(prev_gray, None, fx=0.25, fy=0.25)
        small_curr = cv2.resize(curr_gray, None, fx=0.25, fy=0.25)

        diff = cv2.absdiff(small_prev, small_curr)
        mad = float(np.mean(diff))  # mean absolute difference

        return mad >= self.motion_threshold

    # ------------------------------------------------------------------
    # Per-face processing
    # ------------------------------------------------------------------
    def _process_face(
        self,
        frame: np.ndarray,
        x: int,
        y: int,
        w: int,
        h: int,
        det_conf: float,
    ) -> MatchResult:
        """Crop, embed, match against employee DB, and possibly log attendance.

        Writes matching records to the ``attendance_queue`` table via
        ``db.local_cache.add_attendance``.
        """
        # Clamp crop to image bounds.
        x = max(0, x)
        y = max(0, y)
        w = min(w, frame.shape[1] - x)
        h = min(h, frame.shape[0] - y)

        crop = frame[y : y + h, x : x + w]
        if crop.size == 0:
            return MatchResult(
                bbox=(x, y, w, h),
                detection_conf=det_conf,
                best_match_id=None,
                best_match_name=None,
                similarity=0.0,
            )

        # --- Embedding ---
        assert self._recognizer is not None
        embedding = self._recognizer.extract_embedding(crop)

        # --- Match against employees ---
        best_id: int | None = None
        best_name: str | None = None
        best_code: str | None = None
        best_sim: float = -1.0

        for emp in self._employees:
            sim = cosine_similarity(embedding, emp["embedding"])
            if sim > best_sim:
                best_sim = sim
                best_id = emp["id"]  # int PK from local_cache employees table
                best_name = emp["name"]
                best_code = emp.get("employee_code")

        # Build result (set match fields only if above threshold).
        matched = best_sim >= self.match_threshold
        result = MatchResult(
            bbox=(x, y, w, h),
            detection_conf=det_conf,
            best_match_id=best_id if matched else None,
            best_match_name=best_name if matched else None,
            similarity=best_sim,
        )

        # --- Attendance logging (with cooldown) ---
        if best_id is not None and matched and not self._is_on_cooldown(best_id):
            try:
                add_attendance(
                    self.db_path,
                    employee_id=best_id,
                    employee_code=best_code or "",
                    confidence=best_sim,
                )
            except Exception:
                logger.exception(
                    "Failed to write attendance for employee %d (%s)",
                    best_id, best_name,
                )
                return result

            self._cooldowns[best_id] = time.time()
            result.logged = True
            self.stats.matches_total += 1
            logger.info(
                "✅  %s (id=%d)  sim=%.3f  – attendance logged",
                best_name, best_id, best_sim,
            )

        return result

    # ------------------------------------------------------------------
    # Cooldown
    # ------------------------------------------------------------------
    def _is_on_cooldown(self, employee_id: int) -> bool:
        """Return True if *employee_id* was logged within the cooldown window."""
        last = self._cooldowns.get(employee_id)
        if last is None:
            return False
        return (time.time() - last) < self.cooldown_seconds

    # ------------------------------------------------------------------
    # Employee DB
    # ------------------------------------------------------------------
    def _refresh_employees(self) -> None:
        """Reload employee embeddings from SQLite.

        Uses ``db.local_cache.get_all_employees`` which returns rows with
        keys ``id`` (int PK), ``name`` (str), ``employee_code`` (str),
        and ``embedding`` (np.ndarray).
        """
        try:
            self._employees = get_all_employees(self.db_path)
            self._last_employee_load = time.time()
            logger.info("Loaded %d employee(s) from DB.", len(self._employees))
        except Exception:
            logger.exception("Failed to load employees from DB.")

    def _refresh_employees_if_stale(self, max_age: float = 30.0) -> None:
        """Refresh employee list if older than *max_age* seconds."""
        if time.time() - self._last_employee_load > max_age:
            self._refresh_employees()

    # ------------------------------------------------------------------
    # Monitoring / health
    # ------------------------------------------------------------------
    def snapshot(self) -> dict[str, Any]:
        """Return a dictionary suitable for health reporting."""
        return {
            "running": self.running,
            "employees_loaded": len(self._employees),
            "cooldown_count": len(self._cooldowns),
            "stats": {
                "frames_captured": self.stats.frames_captured,
                "frames_processed": self.stats.frames_processed,
                "detections_total": self.stats.detections_total,
                "matches_total": self.stats.matches_total,
                "attendance_logged": self.stats.attendance_logged,
                "avg_latency_ms": round(self.stats.avg_latency_ms, 1),
            },
        }


# ---------------------------------------------------------------------------
# Standalone test
# ---------------------------------------------------------------------------
def test_pipeline(duration: float = 5.0) -> None:
    """Quick smoke-test – register a dummy employee, run pipeline briefly.

    Uses a temporary database so the real one is not touched.
    """
    import sys
    import tempfile

    from db.local_cache import add_employee, init_db

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test.db")
        init_db(db_path)

        # --- Register a dummy employee (random embedding – won't match) ---
        dummy_embedding = np.random.randn(512).astype(np.float32)
        dummy_embedding /= np.linalg.norm(dummy_embedding)
        add_employee(db_path, "Test User", "TEST-001", dummy_embedding)
        logger.info("Registered dummy employee in temp DB.")

        pipeline = RecognitionPipeline(
            db_path=db_path,
            frame_skip=10,
            motion_threshold=50.0,     # high → always process
            cooldown_seconds=5.0,
            match_threshold=0.99,      # very high → dummy won't match
        )

        pipeline.start()
        logger.info("Running pipeline for %.0f s …", duration)
        time.sleep(duration)
        pipeline.stop()

        snap = pipeline.snapshot()
        print("\n--- Pipeline Snapshot ---")
        for key, val in snap.items():
            print(f"  {key}: {val}")
        print("--- Smoke test complete ---")


if __name__ == "__main__":
    import os

    test_pipeline()
