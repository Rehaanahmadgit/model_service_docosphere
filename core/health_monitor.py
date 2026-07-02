"""
Health Monitor – thread-safe singleton that tracks pipeline liveness, detection
throughput, confidence scores, error logs, and sync status.  Includes a
watchdog that polls ``is_pipeline_alive()`` and restarts the pipeline if the
thread has died unexpectedly.

Usage::

    from core.health_monitor import monitor

    monitor.update_heartbeat()
    monitor.record_detection(confidence=0.87)
    monitor.record_error(some_exception)
    monitor.update_sync_status(time.time(), pending_count=5)

    status_dict = monitor.get_status()           # JSON-serializable
    alive = monitor.is_pipeline_alive()           # True if heartbeat < 30 s old

    wd = monitor.start_watchdog(restart_callback)
    wd.stop()
"""

from __future__ import annotations

import logging
import threading
import time
import traceback
from collections import deque
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# HealthMonitor  (thread-safe singleton)
# ---------------------------------------------------------------------------
class HealthMonitor:
    """Thread-safe singleton tracking pipeline operational health.

    All state mutations are guarded by ``threading.Lock``.  The single
    module-level instance ``monitor`` is created at import time.
    """

    _HEARTBEAT_TIMEOUT: float = 30.0  # seconds before pipeline is considered dead

    def __init__(self) -> None:
        self._lock: threading.Lock = threading.Lock()

        # ---- state fields ----
        self.pipeline_status: str = "stopped"   # "stopped" | "running" | "error"
        self.last_heartbeat: float = time.time() # init to now so watchdog doesn't fire immediately
        self.faces_detected_count: int = 0
        self.successful_matches_count: int = 0
        self.last_error: str = ""                # last exception message
        self.error_count: int = 0
        self.last_sync_time: float = 0.0
        self.pending_sync_count: int = 0

        # ---- rolling confidence ----
        self._confidence_window: deque[float] = deque(maxlen=100)

        # ---- error log (last N detailed entries) ----
        self._error_log: list[dict[str, Any]] = []

        # ---- uptime ----
        self._startup_time: float = time.time()

        # ---- watchdog reference ----
        self._watchdog: PipelineWatchdog | None = None

    # ------------------------------------------------------------------
    # State mutation (called from any thread)
    # ------------------------------------------------------------------
    def update_heartbeat(self) -> None:
        """Call every pipeline loop iteration to signal liveness."""
        with self._lock:
            self.last_heartbeat = time.time()
            self.pipeline_status = "running"

    def record_detection(self, confidence: float) -> None:
        """Record a successful face detection with its confidence score.

        Increments ``faces_detected_count`` and updates the rolling
        average confidence.
        """
        with self._lock:
            self.faces_detected_count += 1
            self._confidence_window.append(confidence)

    def record_match(self) -> None:
        """Increment the successful-matches counter (attendance logged)."""
        with self._lock:
            self.successful_matches_count += 1

    def record_error(self, exception: BaseException) -> None:
        """Log an exception – captures message, increments error count.

        Parameters
        ----------
        exception : BaseException
            The caught exception whose ``str()`` is recorded as the last
            error message, and whose full traceback is stored in the
            internal error log.
        """
        now = time.time()
        with self._lock:
            self.pipeline_status = "error"
            self.last_error = str(exception)
            self.error_count += 1
            self._error_log.append(
                {
                    "timestamp": now,
                    "error_type": type(exception).__name__,
                    "message": str(exception),
                    "stack_trace": traceback.format_exc(),
                }
            )
            # Keep last 50 detailed errors.
            while len(self._error_log) > 50:
                self._error_log.pop(0)
        logger.error(
            "Pipeline error recorded (#%d): %s",
            self.error_count,
            str(exception),
        )

    def update_sync_status(
        self, last_sync_time: float, pending_count: int
    ) -> None:
        """Update sync-related metrics.

        Parameters
        ----------
        last_sync_time : float
            ``time.time()`` when the last sync occurred, or 0.
        pending_count : int
            Number of attendance records still waiting to be synced.
        """
        with self._lock:
            self.last_sync_time = last_sync_time
            self.pending_sync_count = pending_count

    def mark_stopped(self) -> None:
        """Signal that the pipeline has cleanly/explicitly stopped."""
        with self._lock:
            self.pipeline_status = "stopped"

    # ------------------------------------------------------------------
    # Read-only queries
    # ------------------------------------------------------------------
    def get_status(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of all health metrics.

        Safe to call from any thread at any time.
        """
        with self._lock:
            now = time.time()

            # Rolling average confidence
            if self._confidence_window:
                avg_conf = round(
                    sum(self._confidence_window)
                    / len(self._confidence_window),
                    4,
                )
            else:
                avg_conf = None

            # Heartbeat age
            heartbeat_age: float | None = None
            if self.last_heartbeat > 0:
                heartbeat_age = round(now - self.last_heartbeat, 3)

            # Recent errors (last 20)
            recent = self._error_log[-20:]

            return {
                "pipeline_status": self.pipeline_status,
                "pipeline_alive": self.is_pipeline_alive(),
                "last_heartbeat": self.last_heartbeat if self.last_heartbeat else None,
                "heartbeat_age_seconds": heartbeat_age,
                "uptime_seconds": round(now - self._startup_time, 1),
                "faces_detected_count": self.faces_detected_count,
                "successful_matches_count": self.successful_matches_count,
                "average_confidence": avg_conf,
                "confidence_sample_size": len(self._confidence_window),
                "last_error": self.last_error or None,
                "error_count": self.error_count,
                "last_sync_time": self.last_sync_time if self.last_sync_time else None,
                "pending_sync_count": self.pending_sync_count,
                "recent_errors": recent,
            }

    def is_pipeline_alive(self) -> bool:
        """Return True if the pipeline has heartbeated within the timeout.

        A pipeline is considered alive when its last heartbeat is less
        than 30 seconds old.  This is the dead-thread detector used by
        the watchdog.

        Returns True on initial startup (before the first manual
        heartbeat) to prevent premature watchdog restarts.
        """
        with self._lock:
            age = time.time() - self.last_heartbeat
            return age < self._HEARTBEAT_TIMEOUT

    # ------------------------------------------------------------------
    # Watchdog
    # ------------------------------------------------------------------
    def start_watchdog(
        self, restart_callback: Callable[[], None]
    ) -> PipelineWatchdog:
        """Create and start a watchdog that monitors pipeline liveness.

        Every 20 seconds the watchdog calls ``is_pipeline_alive()``.  If
        the pipeline is dead, it calls ``restart_callback()`` and records
        the event as an error.

        Parameters
        ----------
        restart_callback : callable
            A zero-argument function that restarts the pipeline (e.g.
            ``lambda: pipeline.start()``).

        Returns
        -------
        PipelineWatchdog
            The running watchdog thread.  Call ``.stop()`` during
            graceful shutdown.
        """
        if self._watchdog is not None and self._watchdog.is_alive():
            self._watchdog.stop()

        self._watchdog = PipelineWatchdog(self, restart_callback)
        self._watchdog.start()
        return self._watchdog

    def stop_watchdog(self) -> None:
        """Stop the watchdog if it is running."""
        if self._watchdog is not None:
            self._watchdog.stop()
            self._watchdog = None


# ---------------------------------------------------------------------------
# PipelineWatchdog  (internal daemon thread)
# ---------------------------------------------------------------------------
class PipelineWatchdog(threading.Thread):
    """Background daemon that polls ``is_pipeline_alive()`` and restarts
    the pipeline if it has died.

    Parameters
    ----------
    monitor : HealthMonitor
        The health monitor instance to query.
    restart_callback : callable
        Zero-argument function that restarts the pipeline.
    poll_interval : float
        Seconds between liveness checks (default 20.0).
    """

    def __init__(
        self,
        monitor: HealthMonitor,
        restart_callback: Callable[[], None],
        poll_interval: float = 20.0,
    ) -> None:
        super().__init__(name="pipeline-watchdog", daemon=True)
        self._monitor: HealthMonitor = monitor
        self._restart_callback: Callable[[], None] = restart_callback
        self._poll_interval: float = poll_interval
        self._stop_event: threading.Event = threading.Event()
        self.restart_count: int = 0

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def run(self) -> None:
        """Main watchdog loop."""
        logger.info(
            "Watchdog started – polling every %.0f s, heartbeat timeout=%.0f s",
            self._poll_interval,
            HealthMonitor._HEARTBEAT_TIMEOUT,
        )
        while not self._stop_event.is_set():
            self._check()
            self._stop_event.wait(self._poll_interval)
        logger.info("Watchdog stopped.")

    def stop(self) -> None:
        """Signal the watchdog to exit its loop."""
        self._stop_event.set()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------
    def _check(self) -> None:
        """Check pipeline liveness; restart if dead."""
        if self._monitor.is_pipeline_alive():
            return

        self.restart_count += 1
        logger.warning(
            "Watchdog detected dead pipeline (restart #%d).",
            self.restart_count,
        )
        self._monitor.record_error(
            RuntimeError(
                f"Pipeline dead – watchdog restart #{self.restart_count}"
            )
        )

        try:
            self._restart_callback()
            logger.info("Watchdog restart #%d succeeded.", self.restart_count)
        except Exception as exc:
            logger.exception("Watchdog restart #%d failed.", self.restart_count)
            self._monitor.record_error(exc)


# ---------------------------------------------------------------------------
# Module-level singleton instance
# ---------------------------------------------------------------------------
monitor = HealthMonitor()
"""Global singleton – import and use directly from any module."""


# ---------------------------------------------------------------------------
# Backward-compatible module-level aliases
# ---------------------------------------------------------------------------
# These let existing callers (main.py) keep working with minimal changes.
get_health = monitor.get_status
heartbeat = monitor.update_heartbeat
record_detection = monitor.record_detection
record_error = monitor.record_error
mark_stopped = monitor.mark_stopped
update_sync_status = monitor.update_sync_status
is_pipeline_alive = monitor.is_pipeline_alive


def set_pipeline(pipeline: Any) -> None:
    """Legacy stub – no longer needed; the watchdog uses a callback.

    Kept for backward compatibility so existing lifespan code does not
    raise ``NameError`` on import.
    """


def start_watchdog(
    poll_interval: float = 20.0,
    max_heartbeat_age: float = 30.0,
    max_restarts: int = 5,
) -> PipelineWatchdog:
    """Legacy stub – delegates to ``monitor.start_watchdog``.

    The *restart_callback* is not supplied here; callers should migrate
    to ``monitor.start_watchdog(restart_callback)``.
    """
    logger.warning(
        "start_watchdog() called without restart_callback – "
        "watchdog will not auto-restart.  "
        "Migrate to monitor.start_watchdog(restart_callback)."
    )

    def _noop() -> None:
        logger.error("Watchdog restart triggered but no callback registered.")

    return monitor.start_watchdog(restart_callback=_noop)

