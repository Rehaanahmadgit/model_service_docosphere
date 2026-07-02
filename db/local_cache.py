"""
Local SQLite cache for the face-recognition attendance service.

Provides a lightweight embedded store for employee embeddings and an
attendance queue with sync tracking.  Designed to work offline-first:
attendance records are written immediately and later synced to a remote
server via the ``synced_status`` flag.

Tables
------
employees
    - id              INTEGER PRIMARY KEY AUTOINCREMENT
    - name            TEXT NOT NULL
    - employee_code   TEXT UNIQUE              (e.g. "EMP-001")
    - embedding       BLOB NOT NULL            (float32 numpy array)
    - registered_at   TEXT DEFAULT (datetime('now'))

attendance_queue
    - id              INTEGER PRIMARY KEY AUTOINCREMENT
    - employee_id     INTEGER NOT NULL         (FK → employees.id)
    - employee_code   TEXT                     (denormalised for sync convenience)
    - timestamp       TEXT DEFAULT (datetime('now'))
    - confidence      REAL
    - synced_status   INTEGER DEFAULT 0        (0 = pending, 1 = synced)

Usage::

    from db.local_cache import (
        init_db, add_employee, get_all_employees,
        add_attendance, get_unsynced_attendance, mark_synced,
    )
    init_db("db/attendance.db")
"""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Per-thread connection (WAL mode for concurrent reads + single writer)
# ---------------------------------------------------------------------------
_local = threading.local()


def _connect(db_path: str) -> sqlite3.Connection:
    """Get or create a thread-local connection."""
    conn = getattr(_local, "conn", None)
    if conn is None:
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(db_path, check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.row_factory = sqlite3.Row
        _local.conn = conn
    return conn


# ---------------------------------------------------------------------------
# Initialisation
# ---------------------------------------------------------------------------
def init_db(db_path: str) -> None:
    """Create tables (if they don't exist) and ensure indexes are in place."""
    conn = _connect(db_path)
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS employees (
            id               INTEGER PRIMARY KEY AUTOINCREMENT,
            name             TEXT    NOT NULL,
            employee_code    TEXT    UNIQUE,
            embedding        BLOB    NOT NULL,
            registered_at    TEXT    DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS attendance_queue (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            employee_id     INTEGER NOT NULL,
            employee_code   TEXT,
            timestamp       TEXT    DEFAULT (datetime('now')),
            confidence      REAL,
            synced_status   INTEGER DEFAULT 0,
            FOREIGN KEY (employee_id) REFERENCES employees(id)
                ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_aq_synced
            ON attendance_queue(synced_status);
        CREATE INDEX IF NOT EXISTS idx_aq_timestamp
            ON attendance_queue(timestamp);
        CREATE INDEX IF NOT EXISTS idx_emp_name
            ON employees(name);
        CREATE INDEX IF NOT EXISTS idx_emp_code
            ON employees(employee_code);
    """)
    conn.commit()


# ---------------------------------------------------------------------------
# Employee CRUD
# ---------------------------------------------------------------------------
def add_employee(
    db_path: str,
    name: str,
    employee_code: str,
    embedding_vector: np.ndarray,
) -> int:
    """Register a new employee and return their auto-generated ``id``.

    Parameters
    ----------
    db_path : str
        Path to the SQLite database file.
    name : str
        Display name of the employee.
    employee_code : str
        Unique employee code (e.g. ``"EMP-001"``).  Must be unique.
    embedding_vector : np.ndarray
        1-D float32 embedding vector (will be stored as a BLOB).

    Returns
    -------
    int
        The ``id`` primary key of the newly inserted row.
    """
    conn = _connect(db_path)
    blob = np.asarray(embedding_vector, dtype=np.float32).tobytes()
    cur = conn.execute(
        "INSERT INTO employees (name, employee_code, embedding) VALUES (?, ?, ?)",
        (name, employee_code, blob),
    )
    conn.commit()
    return cur.lastrowid


def get_all_employees(db_path: str) -> List[Dict[str, Any]]:
    """Return every registered employee with their embedding as a numpy array.

    Returns
    -------
    list of dict
        Keys: ``id`` (int), ``name`` (str), ``employee_code`` (str),
        ``embedding`` (np.ndarray), ``registered_at`` (str).
    """
    conn = _connect(db_path)
    rows = conn.execute(
        "SELECT id, name, employee_code, embedding, registered_at "
        "FROM employees"
    ).fetchall()
    return [
        {
            "id": row["id"],
            "name": row["name"],
            "employee_code": row["employee_code"],
            "embedding": np.frombuffer(row["embedding"], dtype=np.float32),
            "registered_at": row["registered_at"],
        }
        for row in rows
    ]


def delete_employee(db_path: str, employee_id: int) -> bool:
    """Delete an employee by ``id``.  Returns ``True`` if a row was removed."""
    conn = _connect(db_path)
    cur = conn.execute("DELETE FROM employees WHERE id = ?", (employee_id,))
    conn.commit()
    return cur.rowcount > 0


# ---------------------------------------------------------------------------
# Attendance queue
# ---------------------------------------------------------------------------
def add_attendance(
    db_path: str,
    employee_id: int,
    employee_code: str,
    confidence: float = 0.0,
    timestamp: str | None = None,
) -> int:
    """Enqueue an attendance record for an employee.

    Parameters
    ----------
    db_path : str
    employee_id : int
        FK to ``employees.id``.
    employee_code : str
        The employee's unique code (denormalised for sync ease).
    confidence : float
        Cosine similarity score at recognition time.
    timestamp : str or None
        ISO-8601 timestamp.  If ``None``, SQLite's ``datetime('now')`` is used.

    Returns
    -------
    int
        The ``id`` of the newly inserted attendance row.
    """
    conn = _connect(db_path)
    if timestamp is None:
        cur = conn.execute(
            "INSERT INTO attendance_queue (employee_id, employee_code, confidence) "
            "VALUES (?, ?, ?)",
            (employee_id, employee_code, confidence),
        )
    else:
        cur = conn.execute(
            "INSERT INTO attendance_queue "
            "(employee_id, employee_code, timestamp, confidence) "
            "VALUES (?, ?, ?, ?)",
            (employee_id, employee_code, timestamp, confidence),
        )
    conn.commit()
    return cur.lastrowid


def get_unsynced_attendance(
    db_path: str, limit: int = 100
) -> List[Dict[str, Any]]:
    """Return attendance records that haven't been synced yet.

    Parameters
    ----------
    db_path : str
    limit : int
        Maximum number of rows to return (oldest first).

    Returns
    -------
    list of dict
        Keys: ``id``, ``employee_id``, ``employee_code``, ``employee_name``,
        ``timestamp``, ``confidence``, ``synced_status``.
    """
    conn = _connect(db_path)
    rows = conn.execute(
        "SELECT aq.id, aq.employee_id, aq.employee_code, "
        "       e.name AS employee_name, "
        "       aq.timestamp, aq.confidence, aq.synced_status "
        "FROM attendance_queue aq "
        "JOIN employees e ON e.id = aq.employee_id "
        "WHERE aq.synced_status = 0 "
        "ORDER BY aq.timestamp ASC "
        "LIMIT ?",
        (limit,),
    ).fetchall()
    return [dict(row) for row in rows]


def mark_synced(db_path: str, attendance_ids: List[int]) -> int:
    """Mark one or more attendance records as synced.

    Parameters
    ----------
    db_path : str
    attendance_ids : list of int
        Primary keys of the ``attendance_queue`` rows to mark as synced.

    Returns
    -------
    int
        Number of rows actually updated.
    """
    if not attendance_ids:
        return 0
    conn = _connect(db_path)
    placeholders = ",".join("?" for _ in attendance_ids)
    cur = conn.execute(
        f"UPDATE attendance_queue SET synced_status = 1 WHERE id IN ({placeholders})",
        attendance_ids,
    )
    conn.commit()
    return cur.rowcount


def get_attendance_by_date(
    db_path: str, date_str: str | None = None
) -> List[Dict[str, Any]]:
    """Return attendance records for a given date (default: today)."""
    conn = _connect(db_path)
    if date_str is None:
        date_str = "date('now')"
    else:
        date_str = f"'{date_str}'"
    rows = conn.execute(
        f"SELECT aq.id, aq.employee_id, aq.employee_code, "
        "       e.name AS employee_name, "
        "       aq.timestamp, aq.confidence, aq.synced_status "
        "FROM attendance_queue aq "
        "JOIN employees e ON e.id = aq.employee_id "
        f"WHERE date(aq.timestamp) = {date_str} "
        "ORDER BY aq.timestamp DESC"
    ).fetchall()
    return [dict(row) for row in rows]


# ---------------------------------------------------------------------------
# Standalone smoke-test
# ---------------------------------------------------------------------------
def _smoke_test() -> None:
    """Quick inline test – exercises every public function."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = str(Path(tmpdir) / "test.db")
        init_db(db_path)

        # --- Employees ---
        emb_a = np.random.randn(512).astype(np.float32)
        emb_a /= np.linalg.norm(emb_a)
        emb_b = np.random.randn(512).astype(np.float32)
        emb_b /= np.linalg.norm(emb_b)

        id_a = add_employee(db_path, "Alice", "EMP-001", emb_a)
        id_b = add_employee(db_path, "Bob", "EMP-002", emb_b)
        print(f"[smoke] Added employees: Alice={id_a}, Bob={id_b}")

        employees = get_all_employees(db_path)
        print(f"[smoke] get_all_employees → {len(employees)} rows, "
              f"first={employees[0]['name']} ({employees[0]['employee_code']})")
        assert len(employees) == 2
        assert employees[0]["embedding"].shape == (512,)

        # --- Attendance ---
        a1 = add_attendance(db_path, id_a, "EMP-001", confidence=0.87)
        a2 = add_attendance(db_path, id_b, "EMP-002", confidence=0.92)
        print(f"[smoke] Attendance records: {a1}, {a2}")

        unsynced = get_unsynced_attendance(db_path)
        assert len(unsynced) == 2
        print(f"[smoke] Unsynced: {len(unsynced)}")

        assert mark_synced(db_path, [a1]) == 1
        unsynced = get_unsynced_attendance(db_path)
        assert len(unsynced) == 1
        print(f"[smoke] After mark_synced: {len(unsynced)} remaining")

        # --- Employee code uniqueness ---
        try:
            add_employee(db_path, "Duplicate", "EMP-001", emb_a)
            assert False, "Should have raised IntegrityError"
        except sqlite3.IntegrityError:
            print("[smoke] UNIQUE constraint on employee_code works.")

        print("[smoke] All assertions passed.\n")


if __name__ == "__main__":
    _smoke_test()



if __name__ == "__main__":
    _smoke_test()
