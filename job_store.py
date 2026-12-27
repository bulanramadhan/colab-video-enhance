"""SQLite-backed persistent queue for Gradio enhancement jobs.

The live database stays on local Colab storage. A SQLite online backup is
written to Google Drive after mutations; the Drive copy is never used as the
active database because Drive/FUSE is not a reliable SQLite locking layer.
"""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any

_DB_LOCK = threading.RLock()
_DB_PATH = Path(os.environ.get("ANIME_ENHANCE_DB_PATH", "/content/anime-enhance-state/jobs.sqlite3"))
_BACKUP_PATH = Path(os.environ.get("ANIME_ENHANCE_DB_BACKUP", "/content/drive/MyDrive/colab-projects/video-enhance/log-gradio-ui/jobs.sqlite3"))
_TERMINAL = {"completed", "failed", "cancelled"}
_LAST_BACKUP = 0.0


def _connect() -> sqlite3.Connection:
    _DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(_DB_PATH), timeout=30, isolation_level=None)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA busy_timeout=30000")
    connection.execute("PRAGMA foreign_keys=ON")
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=FULL")
    return connection


def _backup(connection: sqlite3.Connection, force: bool = False) -> None:
    global _LAST_BACKUP
    now = time.monotonic()
    if not force and now - _LAST_BACKUP < 15:
        return
    try:
        _BACKUP_PATH.parent.mkdir(parents=True, exist_ok=True)
        temporary = _BACKUP_PATH.with_name(_BACKUP_PATH.name + ".tmp")
        temporary.unlink(missing_ok=True)
        target = sqlite3.connect(str(temporary), timeout=30)
        try:
            connection.backup(target)
            target.execute("PRAGMA journal_mode=DELETE")
        finally:
            target.close()
        os.replace(temporary, _BACKUP_PATH)
        _LAST_BACKUP = now
    except (OSError, sqlite3.Error) as exc:
        # Local SQLite remains authoritative for this runtime. The next
        # successful mutation retries the Drive backup.
        print(f"[QUEUE] Peringatan: backup SQLite ke Drive gagal: {exc}", flush=True)


def initialize() -> None:
    with _DB_LOCK:
        if not _DB_PATH.exists() and _BACKUP_PATH.is_file():
            _DB_PATH.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(_BACKUP_PATH, _DB_PATH)
        with _connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    args_json TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'queued',
                    progress REAL NOT NULL DEFAULT 0,
                    eta TEXT NOT NULL DEFAULT 'Menunggu',
                    logs TEXT NOT NULL DEFAULT '',
                    output TEXT,
                    error TEXT,
                    position INTEGER NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    started_at REAL,
                    completed_at REAL
                );
                CREATE INDEX IF NOT EXISTS idx_jobs_queue ON jobs(status, position, created_at);
                CREATE TABLE IF NOT EXISTS events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT,
                    level TEXT NOT NULL DEFAULT 'INFO',
                    message TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    FOREIGN KEY(job_id) REFERENCES jobs(job_id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
            """)
            # Jobs left active by a dead Colab runtime are never presented as
            # running. Their output is retained for manual inspection/retry.
            now = time.time()
            stale = db.execute(
                "SELECT job_id FROM jobs WHERE status IN ('running', 'resuming')"
            ).fetchall()
            for row in stale:
                db.execute(
                    "UPDATE jobs SET status='interrupted', eta='Runtime terputus', updated_at=? WHERE job_id=?",
                    (now, row["job_id"]),
                )
                db.execute(
                    "INSERT INTO events(job_id, level, message, created_at) VALUES(?, 'WARNING', ?, ?)",
                    (row["job_id"], "Runtime berhenti saat job berjalan; job ditandai interrupted.", now),
                )
            _backup(db, force=True)


def _event(db: sqlite3.Connection, job_id: str | None, message: str, level: str = "INFO") -> None:
    db.execute(
        "INSERT INTO events(job_id, level, message, created_at) VALUES(?, ?, ?, ?)",
        (job_id, level, message, time.time()),
    )


def enqueue(source: str, args: tuple[Any, ...]) -> str:
    now = time.time()
    job_id = uuid.uuid4().hex[:12]
    persisted_args = list(args)
    # Give every queued render a unique output suffix so duplicate source
    # videos or different presets cannot silently overwrite one another.
    if persisted_args and isinstance(persisted_args[-1], dict):
        config = persisted_args[-1]
        output_config = config.setdefault("output", {})
        base_suffix = str(output_config.get("suffix", "_enhanced"))
        output_config["suffix"] = f"{base_suffix}_{job_id}"
    encoded = json.dumps(persisted_args, ensure_ascii=False)
    with _DB_LOCK, _connect() as db:
        position = db.execute("SELECT COALESCE(MAX(position), 0) + 1 FROM jobs WHERE status='queued'").fetchone()[0]
        db.execute(
            """INSERT INTO jobs(job_id, source, args_json, status, position, created_at, updated_at)
               VALUES(?, ?, ?, 'queued', ?, ?, ?)""",
            (job_id, source, encoded, position, now, now),
        )
        _event(db, job_id, f"Ditambahkan ke antrean: {source}")
        _backup(db, force=True)
    return job_id


def list_jobs(limit: int = 100) -> list[dict[str, Any]]:
    with _DB_LOCK, _connect() as db:
        rows = db.execute(
            """SELECT * FROM jobs
               ORDER BY CASE status WHEN 'running' THEN 0 WHEN 'queued' THEN 1
                 WHEN 'interrupted' THEN 2 WHEN 'failed' THEN 3 WHEN 'cancelled' THEN 4 ELSE 5 END,
                 CASE WHEN status='queued' THEN position END, created_at DESC
               LIMIT ?""", (limit,)
        ).fetchall()
        return [dict(row) for row in rows]


def claim_next() -> dict[str, Any] | None:
    with _DB_LOCK, _connect() as db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute(
            "SELECT * FROM jobs WHERE status='queued' ORDER BY position, created_at LIMIT 1"
        ).fetchone()
        if row is None:
            db.commit()
            return None
        now = time.time()
        db.execute(
            "UPDATE jobs SET status='running', started_at=?, updated_at=?, eta='Menyiapkan worker' WHERE job_id=? AND status='queued'",
            (now, now, row["job_id"]),
        )
        _event(db, row["job_id"], "Worker mulai memproses job.")
        claimed = db.execute("SELECT * FROM jobs WHERE job_id=?", (row["job_id"],)).fetchone()
        db.commit()
        _backup(db, force=True)
        return dict(claimed)


def update_job(job_id: str, **fields: Any) -> None:
    allowed = {"status", "progress", "eta", "logs", "output", "error", "completed_at"}
    values = {key: value for key, value in fields.items() if key in allowed}
    if not values:
        return
    important_change = bool(set(values) & {"status", "output", "error", "completed_at"})
    values["updated_at"] = time.time()
    assignments = ", ".join(f"{key}=?" for key in values)
    with _DB_LOCK, _connect() as db:
        db.execute(f"UPDATE jobs SET {assignments} WHERE job_id=?", (*values.values(), job_id))
        _backup(db, force=important_change)


def remove_queued(job_id: str) -> bool:
    with _DB_LOCK, _connect() as db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT status FROM jobs WHERE job_id=?", (job_id,)).fetchone()
        if not row or row["status"] != "queued":
            db.rollback()
            return False
        db.execute("DELETE FROM jobs WHERE job_id=?", (job_id,))
        _event(db, None, f"Job antrean {job_id} dihapus.")
        db.commit()
        _backup(db, force=True)
        return True


def reorder(job_id: str, direction: int) -> bool:
    if direction not in (-1, 1):
        return False
    with _DB_LOCK, _connect() as db:
        db.execute("BEGIN IMMEDIATE")
        rows = db.execute(
            "SELECT job_id, position FROM jobs WHERE status='queued' ORDER BY position, created_at"
        ).fetchall()
        ids = [row["job_id"] for row in rows]
        if job_id not in ids:
            db.rollback()
            return False
        index = ids.index(job_id)
        other = index + direction
        if other < 0 or other >= len(ids):
            db.rollback()
            return False
        ids[index], ids[other] = ids[other], ids[index]
        now = time.time()
        for position, item_id in enumerate(ids, 1):
            db.execute("UPDATE jobs SET position=?, updated_at=? WHERE job_id=?", (position, now, item_id))
        db.commit()
        _backup(db, force=True)
        return True


def retry(job_id: str) -> bool:
    with _DB_LOCK, _connect() as db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute(
            "SELECT status FROM jobs WHERE job_id=?", (job_id,)
        ).fetchone()
        if not row or row["status"] not in {"failed", "interrupted", "cancelled"}:
            db.rollback()
            return False
        position = db.execute(
            "SELECT COALESCE(MAX(position), 0) + 1 FROM jobs WHERE status='queued'"
        ).fetchone()[0]
        db.execute(
            """UPDATE jobs SET status='queued', progress=0, eta='Menunggu', error=NULL,
               output=NULL, position=?, updated_at=?, started_at=NULL, completed_at=NULL
               WHERE job_id=?""",
            (position, time.time(), job_id),
        )
        _event(db, job_id, "Job dimasukkan kembali ke antrean.")
        db.commit()
        _backup(db, force=True)
        return True


def migrate_legacy_state(state: dict[str, Any]) -> None:
    """Import the legacy JSON snapshot at most once, including an empty first-run state."""
    with _DB_LOCK, _connect() as db:
        exists = db.execute("SELECT 1 FROM metadata WHERE key='legacy_state_imported'").fetchone()
        if exists:
            return
        status_text = str(state.get("status", "")) if isinstance(state, dict) else ""
        if status_text and status_text != "Siap.":
            now = time.time()
            job_id = uuid.uuid4().hex[:12]
            legacy_output = state.get("output")
            normalized = ("completed" if float(state.get("progress", 0) or 0) >= 100
                          and legacy_output and Path(legacy_output).is_file() else "interrupted")
            db.execute(
                """INSERT INTO jobs(job_id, source, args_json, status, progress, eta, logs, output,
                   position, created_at, updated_at, completed_at)
                   VALUES(?, ?, '[]', ?, ?, ?, ?, ?, 0, ?, ?, ?)""",
                (job_id, "Riwayat lama (JSON)", normalized, float(state.get("progress", 0) or 0),
                 str(state.get("eta", "—")), str(state.get("logs", "")), legacy_output,
                 now, now, now if normalized == "completed" else None),
            )
            _event(db, job_id, "Riwayat status JSON lama diimpor ke SQLite.")
        db.execute("INSERT INTO metadata(key, value) VALUES('legacy_state_imported', '1')")
        _backup(db, force=True)


def set_queue_paused(paused: bool) -> None:
    value = "1" if paused else "0"
    with _DB_LOCK, _connect() as db:
        db.execute(
            "INSERT INTO metadata(key, value) VALUES('queue_paused', ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (value,),
        )
        _event(db, None, "Antrean dijeda." if paused else "Antrean dilanjutkan.")
        _backup(db, force=True)


def is_queue_paused() -> bool:
    with _DB_LOCK, _connect() as db:
        row = db.execute("SELECT value FROM metadata WHERE key='queue_paused'").fetchone()
        return bool(row and row["value"] == "1")
