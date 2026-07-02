"""
FastAPI entrypoint for the face-recognition attendance model service.

Endpoints
---------
POST /enable              – Start the recognition pipeline and watchdog.
POST /disable             – Stop the pipeline and watchdog gracefully.
GET  /status              – Return the monitor health snapshot.
POST /register_employee   – Upload an employee image, generate face embedding, store in DB.
GET  /attendance/sync     – Fetch unsynced attendance records and mark them synced.

All endpoints require an ``X-API-Key`` header (default: ``changeme``).

Start via::

    uvicorn main:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import secrets
from contextlib import asynccontextmanager
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, Depends, Request
from fastapi.responses import JSONResponse

import config
from core.face_detector import FaceDetector
from core.face_recognizer import FaceRecognizer
from core.health_monitor import monitor
from core.recognition_pipeline import RecognitionPipeline
from db.local_cache import add_employee, get_unsynced_attendance, init_db, mark_synced

# ---------------------------------------------------------------------------
# Module-level references
# ---------------------------------------------------------------------------
_pipeline: RecognitionPipeline | None = None
_watchdog: Any = None  # PipelineWatchdog instance


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _init_database(db_path: str) -> None:
    """Create tables via ``db.local_cache.init_db`` if they don't exist."""
    init_db(db_path)


# ---------------------------------------------------------------------------
# API-key authentication dependency
# ---------------------------------------------------------------------------
async def verify_api_key(request: Request) -> None:
    """Reject requests missing a valid ``X-API-Key`` header.

    Uses ``secrets.compare_digest`` to avoid timing side-channels.
    """
    given = request.headers.get("X-API-Key", "")
    if not secrets.compare_digest(given, config.API_KEY):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


# ---------------------------------------------------------------------------
# Application lifespan – initialise DB & pipeline (idle)
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: init DB, create pipeline.  Shutdown: stop pipeline + watchdog."""
    global _pipeline

    print(f"[main] Using DB: {config.DB_PATH}")
    _init_database(config.DB_PATH)
    print("[main] Database initialised.")

    _pipeline = RecognitionPipeline(
        db_path=config.DB_PATH,
        frame_skip=config.FRAME_SKIP,
        motion_threshold=config.MOTION_THRESHOLD,
        cooldown_seconds=config.COOLDOWN_SECONDS,
        match_threshold=config.MATCH_THRESHOLD,
        detector_score_threshold=config.DETECTOR_SCORE_THRESHOLD,
        camera_id=config.CAMERA_ID,
    )
    print("[main] Pipeline created (idle).  Call POST /enable to start.")

    yield

    # --- Shutdown ---
    global _watchdog
    if _watchdog is not None:
        _watchdog.stop()
        _watchdog = None
    if _pipeline is not None:
        _pipeline.stop()
        monitor.mark_stopped()
    print("[main] Shutdown complete.")


# ---------------------------------------------------------------------------
# FastAPI app  (binds to 127.0.0.1 only for security)
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Face-Recognition Attendance Service",
    version="0.1.0",
    lifespan=lifespan,
    dependencies=[Depends(verify_api_key)],
)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.post("/enable")
async def enable_pipeline() -> dict[str, Any]:
    """Start the recognition pipeline and watchdog in background threads.

    Returns ``{"status": "started"}``, or ``{"status": "already_running"}``
    if the pipeline is already active.
    """
    global _pipeline, _watchdog

    if _pipeline is None:
        raise HTTPException(status_code=500, detail="Pipeline not initialised")

    if _pipeline.running:
        return {"status": "already_running"}

    try:
        _pipeline.start()
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Failed to start pipeline: {exc}"
        )

    # Start (or restart) the watchdog so it monitors pipeline liveness.
    if _watchdog is not None:
        _watchdog.stop()
    _watchdog = monitor.start_watchdog(
        restart_callback=lambda: _pipeline.start() if _pipeline else None
    )

    return {"status": "started"}


@app.post("/disable")
async def disable_pipeline() -> dict[str, Any]:
    """Stop the recognition pipeline and watchdog.

    Returns ``{"status": "stopped"}``.
    """
    global _pipeline, _watchdog

    if _pipeline is None:
        raise HTTPException(status_code=500, detail="Pipeline not initialised")

    if _watchdog is not None:
        _watchdog.stop()
        _watchdog = None

    if _pipeline.running:
        _pipeline.stop()

    monitor.mark_stopped()
    return {"status": "stopped"}


@app.get("/status")
async def pipeline_status() -> dict[str, Any]:
    """Return the full health-monitor snapshot."""
    return monitor.get_status()


@app.post("/register_employee")
async def register_employee(
    image: UploadFile = File(..., description="Image file containing the employee's face"),
    name: str = Form(..., description="Display name of the employee"),
    employee_code: str = Form(..., description="Unique employee code, e.g. EMP-001"),
) -> dict[str, Any]:
    """Register a new employee by uploading a face image.

    The image is processed through the detector → recognizer pipeline to
    generate a face embedding stored in the ``employees`` table.

    Returns ``{"success": true, "employee_code": ..., "message": ...}``.
    """
    # --- Read uploaded image ---
    contents = await image.read()
    np_arr = np.frombuffer(contents, dtype=np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Could not decode image file")

    # --- Detect face(s) ---
    detector = FaceDetector()
    faces = detector.detect(frame)
    if not faces:
        raise HTTPException(
            status_code=400,
            detail="No face detected in the uploaded image. "
            "Please provide a clear, well-lit photo.",
        )

    # --- Pick the largest face (assumed to be the subject) ---
    best = max(faces, key=lambda f: f[2] * f[3])  # max area (w * h)
    x, y, w, h, _conf = best
    x = max(0, x)
    y = max(0, y)
    w = min(w, frame.shape[1] - x)
    h = min(h, frame.shape[0] - y)
    crop = frame[y : y + h, x : x + w]

    # --- Extract embedding ---
    recognizer = FaceRecognizer()
    embedding = recognizer.extract_embedding(crop)

    # --- Store in DB ---
    try:
        add_employee(
            db_path=config.DB_PATH,
            name=name,
            employee_code=employee_code,
            embedding_vector=embedding,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Database error: {exc}")

    return {
        "success": True,
        "employee_code": employee_code,
        "message": f"Employee '{name}' registered successfully.",
    }


@app.get("/attendance/sync")
async def attendance_sync(limit: int = 100) -> dict[str, Any]:
    """Return unsynced attendance records and mark them as synced.

    This is a "read-and-acknowledge" endpoint designed for an upstream
    sync worker:

    1. Fetch up to *limit* unsynced records (oldest first).
    2. Immediately mark those records as ``synced_status = 1``.
    3. Return them so the caller can forward them to a central server.

    Returns ``{"count": N, "records": [...]}``.
    """
    records = get_unsynced_attendance(config.DB_PATH, limit=limit)

    if not records:
        return {"count": 0, "records": []}

    ids_to_sync = [r["id"] for r in records]
    mark_synced(config.DB_PATH, ids_to_sync)

    return {"count": len(records), "records": records}


# ---------------------------------------------------------------------------
# Global exception handler
# ---------------------------------------------------------------------------
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Log any unhandled exception and return a 500 JSON response."""
    monitor.record_error(exc)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"},
    )


# ---------------------------------------------------------------------------
# Main entrypoint  (binds to 127.0.0.1 only for security)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="127.0.0.1",
        port=config.SERVICE_PORT,
        log_level=config.LOG_LEVEL,
        reload=False,
    )
