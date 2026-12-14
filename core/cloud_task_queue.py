"""
core/cloud_task_queue.py
Thread-safe, SQLite-backed Task Queue & Execution Manager for ARIA 7.0 PRO MAX.
Provides:
- Priority ordering (1=high, 5=normal, 9=low)
- Concurrency limits (Cloud=1 render, Desktop=2 renders)
- Duplicate task prevention across Streamlit reruns (dedup_key)
- Cooperative cancellation, retry policies, and execution timeouts
- Persistent task history, progress reporting, and error tracking
"""

import hashlib
import json
import threading
import time
import uuid
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional


class CloudTaskQueue:
    def __init__(self, db, max_concurrent: int = 2):
        self.db = db
        self.max_concurrent = max(1, int(max_concurrent))
        self._lock = threading.Lock()
        self._sem = threading.Semaphore(self.max_concurrent)
        self._cancel_flags: Dict[str, threading.Event] = {}
        self._ensure_table()

    def _now(self) -> str:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def _ensure_table(self) -> None:
        self.db.execute(
            """
            CREATE TABLE IF NOT EXISTS aria_task_queue (
                task_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                task_type TEXT NOT NULL,
                title TEXT NOT NULL,
                dedup_key TEXT,
                priority INTEGER DEFAULT 5,
                status TEXT DEFAULT 'QUEUED',
                progress REAL DEFAULT 0.0,
                progress_msg TEXT DEFAULT '',
                retry_count INTEGER DEFAULT 0,
                max_retries INTEGER DEFAULT 1,
                timeout_sec INTEGER DEFAULT 300,
                result_json TEXT DEFAULT '',
                error_text TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )

    @staticmethod
    def make_dedup_key(session_id: str, task_type: str, payload: Any) -> str:
        raw = json.dumps({"s": session_id, "t": task_type, "p": payload}, sort_keys=True, default=str)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

    def find_recent_duplicate(self, dedup_key: str, within_sec: int = 20) -> Optional[Dict]:
        rows = self.db.fetch_all(
            """
            SELECT * FROM aria_task_queue
            WHERE dedup_key = ? AND status IN ('QUEUED', 'RUNNING', 'COMPLETED')
            ORDER BY created_at DESC LIMIT 1
            """,
            (dedup_key,),
        )
        if not rows:
            return None
        row = rows[0]
        if row["status"] in ("QUEUED", "RUNNING"):
            return dict(row)
        try:
            created = datetime.strptime(row["created_at"], "%Y-%m-%d %H:%M:%S")
            if (datetime.now() - created).total_seconds() <= within_sec:
                return dict(row)
        except Exception:
            pass
        return None

    def enqueue(
        self,
        session_id: str,
        task_type: str,
        title: str,
        payload: Any = None,
        priority: int = 5,
        max_retries: int = 1,
        timeout_sec: int = 300,
        dedup_window_sec: int = 15,
    ) -> Dict:
        dedup_key = self.make_dedup_key(session_id, task_type, payload)
        with self._lock:
            existing = self.find_recent_duplicate(dedup_key, within_sec=dedup_window_sec)
            if existing:
                return {"duplicate": True, "task": existing}

            task_id = f"tsk_{datetime.now().strftime('%H%M%S')}_{uuid.uuid4().hex[:6]}"
            now = self._now()
            self._cancel_flags[task_id] = threading.Event()
            self.db.execute(
                """
                INSERT INTO aria_task_queue (
                    task_id, session_id, task_type, title, dedup_key,
                    priority, status, progress, progress_msg,
                    retry_count, max_retries, timeout_sec,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'QUEUED', 0.0, 'Queued', 0, ?, ?, ?, ?)
                """,
                (task_id, session_id, task_type, title[:140], dedup_key, int(priority), int(max_retries), int(timeout_sec), now, now),
            )
            row = self.get_task(task_id)
            return {"duplicate": False, "task": row}

    def get_task(self, task_id: str) -> Optional[Dict]:
        rows = self.db.fetch_all("SELECT * FROM aria_task_queue WHERE task_id = ?", (task_id,))
        return dict(rows[0]) if rows else None

    def list_tasks(self, session_id: Optional[str] = None, limit: int = 25) -> List[Dict]:
        if session_id:
            return [dict(r) for r in self.db.fetch_all(
                "SELECT * FROM aria_task_queue WHERE session_id = ? ORDER BY created_at DESC LIMIT ?",
                (session_id, int(limit)),
            )]
        return [dict(r) for r in self.db.fetch_all(
            "SELECT * FROM aria_task_queue ORDER BY priority ASC, created_at DESC LIMIT ?",
            (int(limit),),
        )]

    def get_stats(self) -> Dict[str, int]:
        rows = self.db.fetch_all(
            "SELECT status, COUNT(*) as cnt FROM aria_task_queue GROUP BY status"
        )
        stats = {"QUEUED": 0, "RUNNING": 0, "COMPLETED": 0, "FAILED": 0, "CANCELLED": 0}
        for r in rows:
            stats[str(r["status"]).upper()] = int(r["cnt"])
        stats["TOTAL"] = sum(stats.values())
        return stats

    def update_progress(self, task_id: str, progress: float, msg: str = "") -> None:
        self.db.execute(
            "UPDATE aria_task_queue SET progress = ?, progress_msg = ?, updated_at = ? WHERE task_id = ?",
            (max(0.0, min(1.0, float(progress))), (msg or "")[:240], self._now(), task_id),
        )

    def cancel_task(self, task_id: str) -> bool:
        ev = self._cancel_flags.get(task_id)
        if ev:
            ev.set()
        self.db.execute(
            """
            UPDATE aria_task_queue
            SET status = 'CANCELLED', progress_msg = 'Cancelled by user', updated_at = ?
            WHERE task_id = ? AND status IN ('QUEUED', 'RUNNING')
            """,
            (self._now(), task_id),
        )
        return True

    def is_cancelled(self, task_id: str) -> bool:
        ev = self._cancel_flags.get(task_id)
        if ev and ev.is_set():
            return True
        row = self.get_task(task_id)
        return bool(row and row.get("status") == "CANCELLED")

    def execute_task(
        self,
        task_id: str,
        fn: Callable[[Callable[[float, str], None], Callable[[], bool]], Dict],
    ) -> Dict:
        row = self.get_task(task_id)
        if not row:
            return {"ok": False, "status": "FAILED", "message": "Task not found."}
        if row["status"] == "CANCELLED":
            return {"ok": False, "status": "CANCELLED", "message": "Task was cancelled."}

        max_retries = int(row.get("max_retries", 1))
        timeout_sec = int(row.get("timeout_sec", 300))
        start_ts = time.time()

        def _prog(p: float, msg: str = ""):
            self.update_progress(task_id, p, msg)

        def _cancel_check() -> bool:
            if time.time() - start_ts > timeout_sec:
                return True
            return self.is_cancelled(task_id)

        with self._sem:
            attempt = 0
            while attempt <= max_retries:
                if self.is_cancelled(task_id):
                    return {"ok": False, "status": "CANCELLED", "message": "Cancelled by user."}

                self.db.execute(
                    "UPDATE aria_task_queue SET status = 'RUNNING', retry_count = ?, progress_msg = ?, updated_at = ? WHERE task_id = ?",
                    (attempt, f"Running (attempt {attempt + 1})", self._now(), task_id),
                )
                try:
                    result = fn(_prog, _cancel_check)
                    if self.is_cancelled(task_id) or (isinstance(result, dict) and result.get("status") == "CANCELLED"):
                        self.cancel_task(task_id)
                        return {"ok": False, "status": "CANCELLED", "message": "Cancelled by user."}

                    ok = bool(result.get("ok", True)) if isinstance(result, dict) else True
                    if ok:
                        self.db.execute(
                            """
                            UPDATE aria_task_queue
                            SET status = 'COMPLETED', progress = 1.0, progress_msg = 'Completed',
                                result_json = ?, updated_at = ?
                            WHERE task_id = ?
                            """,
                            (json.dumps(result, default=str)[:8000], self._now(), task_id),
                        )
                        return result if isinstance(result, dict) else {"ok": True, "result": result}

                    err_msg = str(result.get("message", "Task returned failure")) if isinstance(result, dict) else "Task failed"
                    raise RuntimeError(err_msg)
                except Exception as exc:
                    attempt += 1
                    err_str = str(exc)[:500]
                    if attempt > max_retries or self.is_cancelled(task_id):
                        self.db.execute(
                            """
                            UPDATE aria_task_queue
                            SET status = 'FAILED', error_text = ?, progress_msg = ?, updated_at = ?
                            WHERE task_id = ?
                            """,
                            (err_str, f"Failed: {err_str[:120]}", self._now(), task_id),
                        )
                        return {"ok": False, "status": "FAILED", "message": err_str}
                    time.sleep(min(2.0, 0.4 * attempt))

        return {"ok": False, "status": "FAILED", "message": "Exhausted retries."}
