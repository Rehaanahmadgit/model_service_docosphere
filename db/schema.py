"""
Database schema and connection helpers (SQLite).

Tables
------
employees
    Stores registered employees and their face embeddings.
    Columns:
      - id           INTEGER PRIMARY KEY AUTOINCREMENT
      - employee_id  TEXT UNIQUE NOT NULL        (e.g. "EMP-001")
      - name         TEXT NOT NULL
      - department   TEXT
      - embedding    BLOB NOT NULL               (float32 numpy array, 512-D)
      - created_at   TEXT DEFAULT (datetime('now'))

attendance_log
    Queue of recognised attendance events.
    Columns:
      - id           INTEGER PRIMARY KEY AUTOINCREMENT
      - employee_id  TEXT NOT NULL
      - name         TEXT
      - timestamp    TEXT DEFAULT (datetime('now'))
      - confidence   REAL
      - camera_id    TEXT
      - status       TEXT DEFAULT 'present'
"""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path
from typing import Optional

import numpy as np

# ---------------------------------------------------------------------------
# Connection management (thread-safe via per-thread connections & WAL mode)
# ---------------------------------------------------------------------------
_local = threading.local()


def get_connection(db_path: str) -> sqlite3.Connection:
    """Return a thread-local SQLite connection (autocommit, WAL mode).

    Creates the database file and tables on first access.
    """
    conn = getattr(_local, "conn", None)
    if conn is None:
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(db_path, check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        _local.conn = conn
        _create_tables(conn)
    return conn


# ---------------------------------------------------------------------------
# Table creation
# ---------------------------------------------------------------------------
def _create_tables(conn: sqlite3.Connection) -> None:
    """Create employees and attendance_log tables if they don't exist."""
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS employees (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            employee_id TEXT    UNIQUE NOT NULL,
            name        TEXT    NOT NULL,
            department  TEXT,
            embedding   BLOB    NOT NULL,
            created_at  TEXT    DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS attendance_log (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            employee_id TEXT    NOT NULL,
            name        TEXT,
            timestamp   TEXT    DEFAULT (datetime('now')),
            confidence  REAL,
            camera_id   TEXT    DEFAULT 'cam-01',
            status      TEXT    DEFAULT 'present'
        );

        CREATE INDEX IF NOT EXISTS idx_att_employee
            ON attendance_log(employee_id);
        CREATE INDEX IF NOT EXISTS idx_att_timestamp
            ON attendance_log(timestamp);
    """)


# ---------------------------------------------------------------------------
# Employee CRUD
# ---------------------------------------------------------------------------
def insert_employee(
    db_path: str,
    employee_id: str,
    name: str,
    embedding: np.ndarray,
    department: str | None = None,
) -> None:
    """Register a new employee with their face embedding.

    Parameters
    ----------
    embedding : np.ndarray
        1-D float32 embedding vector (will be stored as BLOB).
    """
    conn = get_connection(db_path)
    blob = np.asarray(embedding, dtype=np.float32).tobytes()
    conn.execute(
        "INSERT OR REPLACE INTO employees (employee_id, name, department, embedding) "
        "VALUES (?, ?, ?, ?)",
        (employee_id, name, department, blob),
    )
    conn.commit()


def load_all_employees(
    db_path: str,
) -> list[dict]:
    """Return all registered employees with their embeddings as numpy arrays.

    Returns
    -------
    list of dicts with keys: employee_id, name, department, embedding (np.ndarray)
    """
    conn = get_connection(db_path)
    rows = conn.execute(
        "SELECT employee_id, name, department, embedding FROM employees"
    ).fetchall()
    return [
        {
            "employee_id": row[0],
            "name": row[1],
            "department": row[2],
            "embedding": np.frombuffer(row[3], dtype=np.float32),
        }
        for row in rows
    ]


def delete_employee(db_path: str, employee_id: str) -> bool:
    """Remove an employee by ID. Returns True if a row was deleted."""
    conn = get_connection(db_path)
    cur = conn.execute("DELETE FROM employees WHERE employee_id = ?", (employee_id,))
    conn.commit()
    return cur.rowcount > 0


# ---------------------------------------------------------------------------
# Attendance queue
# ---------------------------------------------------------------------------
def log_attendance(
    db_path: str,
    employee_id: str,
    name: str | None = None,
    confidence: float = 0.0,
    camera_id: str = "cam-01",
) -> None:
    """Write an attendance record into the queue."""
    conn = get_connection(db_path)
    conn.execute(
        "INSERT INTO attendance_log (employee_id, name, confidence, camera_id) "
        "VALUES (?, ?, ?, ?)",
        (employee_id, name, confidence, camera_id),
    )
    conn.commit()


def get_todays_attendance(db_path: str) -> list[dict]:
    """Return today's attendance records."""
    conn = get_connection(db_path)
    rows = conn.execute(
        "SELECT employee_id, name, timestamp, confidence, camera_id, status "
        "FROM attendance_log "
        "WHERE date(timestamp) = date('now') "
        "ORDER BY timestamp DESC"
    ).fetchall()
    return [
        {
            "employee_id": r[0],
            "name": r[1],
            "timestamp": r[2],
            "confidence": r[3],
            "camera_id": r[4],
            "status": r[5],
        }
        for r in rows
    ]
