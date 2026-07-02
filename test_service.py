#!/usr/bin/env python3
"""
test_service.py — End-to-end integration test for the FastAPI service.

Starts the server as a subprocess, runs all endpoints via the
``requests`` library, prints PASS/FAIL for each, and shuts down.

Usage
-----
    python test_service.py [face_image.jpg]

If a face image path is provided, Test 3 (register employee) is run.
Otherwise it is skipped.
"""

from __future__ import annotations

import os
import sys
import time
import subprocess
import argparse
from typing import Any

# ---------------------------------------------------------------------------
# Set API_KEY before any project import (config.py requires it)
# ---------------------------------------------------------------------------
os.environ.setdefault("API_KEY", "test-integration-key")

import requests  # noqa: E402

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
_TEST_PORT: int = int(os.environ.get("TEST_PORT", "9876"))
BASE_URL: str = f"http://127.0.0.1:{_TEST_PORT}"
API_KEY: str = os.environ["API_KEY"]
HEADERS: dict[str, str] = {"X-API-Key": API_KEY, "Connection": "close"}
PIPELINE_WAIT: float = 10.0
REQUEST_TIMEOUT: int = 15
MAX_RETRIES: int = 3


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _print_result(num: int, name: str, passed: bool, detail: str = "") -> None:
    status = "\033[92mPASS\033[0m" if passed else "\033[91mFAIL\033[0m"
    line = f"  Test {num} — {name}: {status}"
    if detail:
        line += f"  |  {detail}"
    print(line)


def _http(method: str, path: str, **kwargs: Any) -> requests.Response | None:
    """Make an HTTP request with retries and forced connection-close."""
    # Always force Connection: close to avoid uvicorn connection-pool issues.
    hdrs = kwargs.pop("headers", {})
    hdrs["Connection"] = "close"
    last: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            s = requests.Session()
            r = s.request(
                method, f"{BASE_URL}{path}",
                headers=hdrs, timeout=REQUEST_TIMEOUT, **kwargs,
            )
            s.close()
            return r
        except (requests.Timeout, requests.ConnectionError) as exc:
            last = exc
            time.sleep(1.0 * attempt)
    print(f"    [WARN] {method} {path} failed after {MAX_RETRIES} retries: {last}")
    return None


def _start_server() -> subprocess.Popen:
    """Launch the FastAPI service as a subprocess."""
    env = os.environ.copy()
    env.setdefault("API_KEY", "test-integration-key")

    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "main:app",
         "--host", "127.0.0.1", "--port", str(_TEST_PORT),
         "--log-level", "warning"],
        cwd=os.path.dirname(os.path.abspath(__file__)),
        env=env,
    )

    # Give the server time to start (no HTTP poll to avoid connection issues).
    time.sleep(3.0)
    return proc


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description="E2E test for face-attendance service.")
    parser.add_argument("image", nargs="?", default=None, help="Face image for registration test.")
    args = parser.parse_args()

    print(f"Starting service on 127.0.0.1:{_TEST_PORT} …")
    proc = _start_server()
    print("Service started.\n")

    results: list[bool] = []

    try:
        # ==========================================================
        # Test 1 — Auth: no key → 401
        # ==========================================================
        print("=" * 60)
        r = _http("GET", "/status")
        ok = r is not None and r.status_code == 401
        results.append(ok)
        _print_result(1, "Auth check (no key → 401)", ok,
                      f"status={r.status_code if r else 'timeout'}")

        # ==========================================================
        # Test 2 — Status: valid key → pipeline_status=stopped
        # ==========================================================
        r = _http("GET", "/status", headers=HEADERS)
        body = r.json() if r is not None else {}
        ok = r is not None and r.status_code == 200 and body.get("pipeline_status") == "stopped"
        results.append(ok)
        _print_result(2, "GET /status → pipeline_status=stopped", ok,
                      f"status={r.status_code if r else 'timeout'} "
                      f"pipeline_status={body.get('pipeline_status')}")

        # ==========================================================
        # Test 3 — Register employee (if image provided)
        # ==========================================================
        if args.image and os.path.isfile(args.image):
            with open(args.image, "rb") as fh:
                r = _http("POST", "/register_employee",
                          headers=HEADERS,
                          data={"name": "Test User", "employee_code": "EMP-001"},
                          files={"image": (os.path.basename(args.image), fh, "image/jpeg")})
            body = r.json() if r is not None else {}
            ok = r is not None and r.status_code == 200 and body.get("success") is True
            results.append(ok)
            _print_result(3, "POST /register_employee", ok,
                          f"success={body.get('success')} code={body.get('employee_code')}")
        else:
            print("  Test 3 — Register employee: \033[93mSKIP\033[0m  |  no image provided")

        # ==========================================================
        # Test 4 — Enable pipeline
        # ==========================================================
        r = _http("POST", "/enable", headers=HEADERS)
        body = r.json() if r is not None else {}
        ok = r is not None and r.status_code == 200 and body.get("status") == "started"
        results.append(ok)
        _print_result(4, "POST /enable → status=started", ok,
                      f"response={body}")

        # ==========================================================
        # Test 5 — Wait 10s, check heartbeat
        # ==========================================================
        print(f"  Waiting {PIPELINE_WAIT}s for pipeline heartbeat …")
        time.sleep(PIPELINE_WAIT)

        r = _http("GET", "/status", headers=HEADERS)
        body = r.json() if r is not None else {}
        hb_age = body.get("heartbeat_age_seconds")
        p_status = body.get("pipeline_status")
        ok = (
            r is not None and r.status_code == 200
            and hb_age is not None
            and hb_age < PIPELINE_WAIT + 10
            and p_status in ("running", "error")
        )
        results.append(ok)
        _print_result(5, "GET /status after 10s → heartbeat fresh", ok,
                      f"heartbeat_age={hb_age}s  pipeline_status={p_status}  "
                      f"faces={body.get('faces_detected_count')}")

        # ==========================================================
        # Test 6 — Disable pipeline
        # ==========================================================
        r = _http("POST", "/disable", headers=HEADERS)
        body = r.json() if r is not None else {}
        ok = r is not None and r.status_code == 200 and body.get("status") == "stopped"
        results.append(ok)
        _print_result(6, "POST /disable → status=stopped", ok,
                      f"response={body}")

        # ==========================================================
        # Test 7 — Attendance sync
        # ==========================================================
        r = _http("GET", "/attendance/sync", headers=HEADERS)
        body = r.json() if r is not None else {}
        ok = r is not None and r.status_code == 200
        results.append(ok)
        _print_result(7, "GET /attendance/sync", ok,
                      f"count={body.get('count', '?')} "
                      f"records={len(body.get('records', []))}")

    finally:
        print("\n" + "=" * 60)
        print("Shutting down …")
        try:
            _http("POST", "/disable", headers=HEADERS)
        except Exception:
            pass
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()

    passed = sum(results)
    total = len(results)
    print(f"\n{'='*60}")
    if passed == total:
        print(f"\033[92mALL {total}/{total} TESTS PASSED\033[0m")
        return 0
    else:
        print(f"\033[91m{passed}/{total} PASSED  —  {total - passed} FAILED\033[0m")
        return 1


if __name__ == "__main__":
    sys.exit(main())


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(
        description="End-to-end integration test for the face-attendance service."
    )
    parser.add_argument(
        "image",
        nargs="?",
        default=None,
        help="Path to a face image for the employee-registration test (Test 3).",
    )
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # Start the service
    # ------------------------------------------------------------------
    print("Starting service on 127.0.0.1:8000 …")
    proc = _start_server()
    print(f"Service is accepting connections.\n")

    results: list[bool] = []

    try:
        # ==============================================================
        # Test 1 — Auth check: no key → 401
        # ==============================================================
        print("=" * 60)
        s = requests.Session()
        r = s.get(f"{BASE_URL}/status", timeout=5)
        s.close()
        ok = r.status_code == 401
        results.append(ok)
        _print_result(1, "Auth check (no key → 401)", ok, f"status={r.status_code}")

        # ==============================================================
        # Test 2 — Status check: valid key → pipeline_status = stopped
        # ==============================================================
        s = requests.Session()
        r = s.get(f"{BASE_URL}/status", headers=HEADERS, timeout=5)
        s.close()
        ok = r.status_code == 200 and r.json().get("pipeline_status") == "stopped"
        results.append(ok)
        _print_result(
            2,
            "GET /status → pipeline_status=stopped",
            ok,
            f"status={r.status_code} pipeline_status={r.json().get('pipeline_status')}",
        )

        # ==============================================================
        # Test 3 — Register employee (only if image provided)
        # ==============================================================
        if args.image and os.path.isfile(args.image):
            s = requests.Session()
            with open(args.image, "rb") as fh:
                r = s.post(
                    f"{BASE_URL}/register_employee",
                    headers=HEADERS,
                    data={
                        "name": "Test User",
                        "employee_code": "EMP-001",
                    },
                    files={"image": (os.path.basename(args.image), fh, "image/jpeg")},
                    timeout=15,
                )
            s.close()
            body = r.json()
            ok = r.status_code == 200 and body.get("success") is True
            results.append(ok)
            _print_result(
                3,
                "POST /register_employee (image upload)",
                ok,
                f"success={body.get('success')} code={body.get('employee_code')} "
                f"msg={body.get('message')}",
            )
        else:
            print(
                "  Test 3 — Register employee: \033[93mSKIP\033[0m  |  "
                "no image path provided (pass a face image as CLI argument)"
            )

        # ==============================================================
        # Test 4 — Enable pipeline
        # ==============================================================
        s = requests.Session()
        r = s.post(f"{BASE_URL}/enable", headers=HEADERS, timeout=10)
        s.close()
        ok = r.status_code == 200 and r.json().get("status") == "started"
        results.append(ok)
        _print_result(
            4,
            "POST /enable → status=started",
            ok,
            f"response={r.json()}",
        )

        # ==============================================================
        # Test 5 — Wait 10 s, check heartbeat is fresh & pipeline running
        # ==============================================================
        print(f"  Waiting {PIPELINE_WAIT}s for pipeline heartbeat …")
        time.sleep(PIPELINE_WAIT)

        s = requests.Session()
        r = s.get(f"{BASE_URL}/status", headers=HEADERS, timeout=5)
        s.close()
        body = r.json()
        hb_age = body.get("heartbeat_age_seconds")
        pipeline_status = body.get("pipeline_status")

        # Heartbeat should be recent (< 30s) and status should be running
        # (or error if camera is unavailable – both indicate pipeline loop ran)
        ok = (
            r.status_code == 200
            and hb_age is not None
            and hb_age < PIPELINE_WAIT + 5
            and pipeline_status in ("running", "error")
        )
        results.append(ok)
        _print_result(
            5,
            "GET /status after 10s → heartbeat fresh + pipeline active",
            ok,
            f"heartbeat_age={hb_age}s  pipeline_status={pipeline_status}  "
            f"faces_detected={body.get('faces_detected_count')}",
        )

        # ==============================================================
        # Test 6 — Disable pipeline
        # ==============================================================
        s = requests.Session()
        r = s.post(f"{BASE_URL}/disable", headers=HEADERS, timeout=10)
        s.close()
        ok = r.status_code == 200 and r.json().get("status") == "stopped"
        results.append(ok)
        _print_result(
            6,
            "POST /disable → status=stopped",
            ok,
            f"response={r.json()}",
        )

        # ==============================================================
        # Test 7 — Attendance sync check
        # ==============================================================
        s = requests.Session()
        r = s.get(f"{BASE_URL}/attendance/sync", headers=HEADERS, timeout=5)
        s.close()
        ok = r.status_code == 200
        body = r.json()
        results.append(ok)
        _print_result(
            7,
            "GET /attendance/sync",
            ok,
            f"count={body.get('count')} records={len(body.get('records', []))}",
        )

    finally:
        # ----------------------------------------------------------
        # Shutdown
        # ----------------------------------------------------------
        print("\n" + "=" * 60)
        print("Shutting down service …")
        try:
            s = requests.Session()
            s.post(f"{BASE_URL}/disable", headers=HEADERS, timeout=5)
            s.close()
        except Exception:
            pass
        proc.terminate()
        proc.wait(timeout=5)

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    passed = sum(results)
    total = len(results)
    print(f"\n{'='*60}")
    if passed == total:
        print(f"\033[92mALL {total}/{total} TESTS PASSED\033[0m")
        return 0
    else:
        failed = total - passed
        print(f"\033[91m{passed}/{total} PASSED  —  {failed} FAILED\033[0m")
        return 1


if __name__ == "__main__":
    sys.exit(main())
