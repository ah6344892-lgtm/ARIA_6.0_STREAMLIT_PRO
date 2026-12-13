"""
storage/database.py
ARIA 6.0 Thread-safe SQLite Database with task orchestration, video projects,
automation jobs, research reports, YouTube workspace, and safe schema migration.
"""

import os
import sqlite3
import threading
from typing import Any, List, Optional, Tuple


class Database:
    def __init__(self, db_path: str = "data/aria_6.db"):
        os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
        self.db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False, timeout=30.0)
        self._conn.row_factory = sqlite3.Row
        try:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA busy_timeout=30000;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA temp_store=MEMORY;")
            self._conn.execute("PRAGMA cache_size=-16000;")
        except Exception:
            pass
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.executescript(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    category TEXT NOT NULL,
                    key TEXT NOT NULL UNIQUE,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS conversations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    role TEXT NOT NULL,
                    source TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS task_states (
                    task_id TEXT PRIMARY KEY,
                    user_request TEXT NOT NULL,
                    task_goal TEXT NOT NULL,
                    state TEXT NOT NULL,
                    current_app TEXT,
                    current_step INTEGER DEFAULT 0,
                    total_steps INTEGER DEFAULT 0,
                    previous_action TEXT,
                    current_action TEXT,
                    expected_result TEXT,
                    actual_result TEXT,
                    verification_status TEXT,
                    failure_reason TEXT,
                    retry_count INTEGER DEFAULT 0,
                    steps_json TEXT DEFAULT '[]',
                    completed_steps_json TEXT DEFAULT '[]',
                    completed_step_ids_json TEXT DEFAULT '[]',
                    failed_step_ids_json TEXT DEFAULT '[]',
                    verification_results_json TEXT DEFAULT '{}',
                    last_observed_app_state TEXT DEFAULT '',
                    execution_history_json TEXT DEFAULT '[]',
                    start_time TEXT NOT NULL,
                    completion_time TEXT
                );
                CREATE TABLE IF NOT EXISTS action_records (
                    action_id TEXT PRIMARY KEY,
                    task_id TEXT NOT NULL,
                    step_id INTEGER NOT NULL,
                    idempotency_key TEXT NOT NULL,
                    action_type TEXT NOT NULL,
                    target_app TEXT,
                    target_element TEXT,
                    status TEXT NOT NULL,
                    verification_result TEXT,
                    retry_count INTEGER DEFAULT 0,
                    timestamp TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS video_projects (
                    project_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    video_type TEXT NOT NULL,
                    target_duration_sec INTEGER NOT NULL,
                    aspect_ratio TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    status TEXT NOT NULL,
                    prompt TEXT NOT NULL,
                    script_json TEXT DEFAULT '{}',
                    storyboard_json TEXT DEFAULT '[]',
                    assets_json TEXT DEFAULT '[]',
                    audio_path TEXT DEFAULT '',
                    srt_path TEXT DEFAULT '',
                    output_mp4_path TEXT DEFAULT '',
                    verification_json TEXT DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS automation_jobs (
                    job_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    trigger_type TEXT NOT NULL,
                    schedule_expr TEXT DEFAULT '',
                    action_type TEXT NOT NULL,
                    payload_json TEXT DEFAULT '{}',
                    enabled INTEGER DEFAULT 1,
                    status TEXT NOT NULL,
                    last_run_at TEXT DEFAULT '',
                    last_result TEXT DEFAULT '',
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS research_reports (
                    report_id TEXT PRIMARY KEY,
                    query TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    sources_json TEXT DEFAULT '[]',
                    file_path TEXT DEFAULT '',
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS youtube_projects (
                    yt_id TEXT PRIMARY KEY,
                    video_project_id TEXT DEFAULT '',
                    title TEXT NOT NULL,
                    description TEXT NOT NULL,
                    tags_json TEXT DEFAULT '[]',
                    chapters_json TEXT DEFAULT '[]',
                    privacy_status TEXT DEFAULT 'private',
                    approval_status TEXT DEFAULT 'PENDING_APPROVAL',
                    created_at TEXT NOT NULL
                );
                """
            )
            cols = {row[1] for row in cur.execute("PRAGMA table_info(task_states)").fetchall()}
            migrations = {
                "steps_json": "TEXT DEFAULT '[]'",
                "completed_steps_json": "TEXT DEFAULT '[]'",
                "completed_step_ids_json": "TEXT DEFAULT '[]'",
                "failed_step_ids_json": "TEXT DEFAULT '[]'",
                "verification_results_json": "TEXT DEFAULT '{}'",
                "last_observed_app_state": "TEXT DEFAULT ''",
                "execution_history_json": "TEXT DEFAULT '[]'",
            }
            for col, col_def in migrations.items():
                if col not in cols:
                    cur.execute(f"ALTER TABLE task_states ADD COLUMN {col} {col_def}")
            self._conn.commit()

    def execute(self, sql: str, params: Tuple[Any, ...] = ()) -> int:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(sql, params)
            self._conn.commit()
            return cur.lastrowid

    def fetch_all(self, sql: str, params: Tuple[Any, ...] = ()) -> List[sqlite3.Row]:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(sql, params)
            return cur.fetchall()

    def fetch_one(self, sql: str, params: Tuple[Any, ...] = ()) -> Optional[sqlite3.Row]:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(sql, params)
            return cur.fetchone()

    def ping(self) -> bool:
        row = self.fetch_one("SELECT 1 AS ok")
        return bool(row and row["ok"] == 1)

    def close(self) -> None:
        with self._lock:
            self._conn.close()
