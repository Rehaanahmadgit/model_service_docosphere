"""
Central configuration for the face-recognition attendance service.

Every setting is read from an environment variable at import time, with
sensible defaults.  ``API_KEY`` is **required** — the service refuses to
start without it.

When packaged with PyInstaller (``sys.frozen``), ``MODEL_DIR`` resolves
relative to ``sys._MEIPASS`` (the temporary extraction directory).  The
database path is always platform-aware (``%APPDATA%`` on Windows,
``~/.local/share`` on Linux).

Usage::

    from config import API_KEY, DB_PATH, CAMERA_ID, FRAME_SKIP
"""

from __future__ import annotations

import os
import sys

# ---------------------------------------------------------------------------
# Base directory – works in dev and inside a PyInstaller onefile bundle
# ---------------------------------------------------------------------------
if getattr(sys, "frozen", False):
    _BASE_DIR: str = sys._MEIPASS  # type: ignore[attr-defined]
else:
    _BASE_DIR: str = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------------------
# API key  (REQUIRED – no default)
# ---------------------------------------------------------------------------
API_KEY: str = os.getenv("API_KEY", "")
if not API_KEY:
    raise RuntimeError(
        "API_KEY environment variable is required.  "
        "Set it before starting the service, e.g.:\n"
        "    export API_KEY=your-secret-key\n"
        "    python main.py"
    )
"""API key required in the ``X-API-Key`` header for all endpoints."""

# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------
SERVICE_PORT: int = int(os.getenv("SERVICE_PORT", "8000"))
"""Port the uvicorn server binds to (default 8000)."""

LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
"""Log level for uvicorn / Python logging (DEBUG, INFO, WARNING, ERROR)."""

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
MODEL_DIR: str = os.getenv(
    "MODEL_DIR",
    os.path.join(_BASE_DIR, "models"),
)
"""Directory containing ``detector.onnx`` and ``recognizer.onnx``.

Automatically resolves correctly in both development mode and inside a
PyInstaller bundle (via ``sys._MEIPASS``).
"""


def _default_db_path() -> str:
    """Return a platform-aware default for DB_PATH.

    Always uses a user-writable location — even during development —
    so the same logic applies regardless of frozen status.
    """
    if sys.platform == "win32":
        base = os.getenv("APPDATA", os.path.expanduser("~"))
    elif sys.platform == "darwin":
        base = os.path.join(
            os.path.expanduser("~"), "Library", "Application Support"
        )
    else:
        base = os.getenv(
            "XDG_DATA_HOME",
            os.path.join(os.path.expanduser("~"), ".local", "share"),
        )
    app_dir = os.path.join(base, "face-attendance")
    os.makedirs(app_dir, exist_ok=True)
    return os.path.join(app_dir, "attendance.db")


DB_PATH: str = os.getenv("DB_PATH", _default_db_path())
"""Path to the SQLite database file (platform-aware writable location)."""

# ---------------------------------------------------------------------------
# Camera / video source
# ---------------------------------------------------------------------------
CAMERA_ID: str = os.getenv("CAMERA_ID", "0")
"""OpenCV camera index (0 = default webcam) or RTSP / device path."""

# ---------------------------------------------------------------------------
# Pipeline tuning
# ---------------------------------------------------------------------------
FRAME_SKIP: int = int(os.getenv("FRAME_SKIP", "5"))
"""Process every Nth frame.  1 = every frame, 5 = every 5th frame."""

MOTION_THRESHOLD: float = float(os.getenv("MOTION_THRESHOLD", "25"))
"""Mean absolute pixel difference below which the scene is considered
static and detection is skipped.  Higher values → less sensitive."""

COOLDOWN_SECONDS: float = float(os.getenv("COOLDOWN_SECONDS", "60"))
"""Seconds to suppress re-recognition of the same matched employee."""

MATCH_THRESHOLD: float = float(os.getenv("MATCH_THRESHOLD", "0.45"))
"""Minimum cosine similarity to consider a face as matched.  Range [-1, 1];
higher values are stricter."""

DETECTOR_SCORE_THRESHOLD: float = float(
    os.getenv("DETECTOR_SCORE_THRESHOLD", "0.6")
)
"""Minimum confidence for a face detection to be kept (forwarded to YuNet)."""

# ---------------------------------------------------------------------------
# Sync backend  (for future use)
# ---------------------------------------------------------------------------
BACKEND_SYNC_URL: str = os.getenv("BACKEND_SYNC_URL", "")
"""URL of the upstream sync server (empty = sync not configured)."""

BACKEND_AUTH_TOKEN: str = os.getenv("BACKEND_AUTH_TOKEN", "")
"""Bearer token for authenticating with the upstream sync server."""

