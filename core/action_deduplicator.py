"""
core/action_deduplicator.py
ARIA 4.0 Action & Callback Deduplication Engine (BUG 1 Fixed).
Prevents duplicate execution by:
- task_id + step_id + action payload idempotency key
- per-task action-signature tracking (prevents repeated switch_window or identical steps across AI follow-up rounds)
"""

import hashlib
import json
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, Optional, Set, Tuple

ACTION_STATUSES = {
    "PENDING",
    "VALIDATING",
    "RUNNING",
    "WAITING",
    "VERIFYING",
    "SUCCEEDED",
    "FAILED",
    "RETRYING",
    "CANCELLED",
    "BLOCKED",
}


@dataclass
class ActionRecord:
    action_id: str
    task_id: str
    step_id: int
    idempotency_key: str
    action_type: str
    target_app: str
    target_element: str
    status: str
    verification_result: str
    retry_count: int
    timestamp: str


class ActionDeduplicator:
    def __init__(self, db=None):
        self.db = db
        self._lock = threading.Lock()
        self._records: Dict[str, ActionRecord] = {}
        self._by_idempotency: Dict[str, ActionRecord] = {}
        self._completed_signatures_by_task: Dict[str, Set[str]] = {}
        self._recent_requests: Dict[str, float] = {}

    @staticmethod
    def make_action_signature(action: Dict) -> str:
        clean = {k: v for k, v in action.items() if k not in ("step_id", "reason")}
        return json.dumps(clean, sort_keys=True, ensure_ascii=False)

    @staticmethod
    def make_idempotency_key(task_id: str, step_id: int, action: Dict) -> str:
        payload = json.dumps(action, sort_keys=True, ensure_ascii=False)
        digest = hashlib.sha256(f"{task_id}:{step_id}:{payload}".encode("utf-8")).hexdigest()[:16]
        return f"{task_id}:{step_id}:{action.get('type', '')}:{digest}"

    def is_duplicate_user_request(self, text: str, window_sec: float = 2.5) -> bool:
        norm = " ".join((text or "").strip().lower().split())
        if not norm:
            return True
        now = time.monotonic()
        with self._lock:
            last = self._recent_requests.get(norm)
            if last is not None and (now - last) < window_sec:
                return True
            self._recent_requests[norm] = now
            stale = [k for k, t in self._recent_requests.items() if (now - t) > 30.0]
            for k in stale:
                del self._recent_requests[k]
        return False

    def has_completed_signature(self, task_id: str, action: Dict) -> bool:
        sig = self.make_action_signature(action)
        with self._lock:
            return sig in self._completed_signatures_by_task.get(task_id, set())

    def register_or_check(
        self,
        task_id: str,
        step_id: int,
        action: Dict,
        allow_repeat: bool = False,
    ) -> Tuple[bool, ActionRecord, str]:
        ikey = self.make_idempotency_key(task_id, step_id, action)
        sig = self.make_action_signature(action)
        atype = str(action.get("type", "")).lower()

        with self._lock:
            existing = self._by_idempotency.get(ikey)
            if existing:
                if existing.status in ("RUNNING", "VALIDATING", "WAITING", "VERIFYING"):
                    return False, existing, f"Action already {existing.status} (deduplicated)."
                if existing.status == "SUCCEEDED" and not allow_repeat:
                    return False, existing, "Action already SUCCEEDED (deduplicated)."

            if not allow_repeat and atype in ("switch_window", "open_app", "maximize_window", "restore_window"):
                if sig in self._completed_signatures_by_task.get(task_id, set()):
                    dummy = existing or ActionRecord(
                        action_id="dedup",
                        task_id=task_id,
                        step_id=step_id,
                        idempotency_key=ikey,
                        action_type=atype,
                        target_app=str(action.get("app_name") or action.get("title") or ""),
                        target_element="",
                        status="SUCCEEDED",
                        verification_result="Already completed in this task",
                        retry_count=0,
                        timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    )
                    return False, dummy, f"Duplicate '{atype}' blocked: already completed in task {task_id}."

            rec = ActionRecord(
                action_id=str(uuid.uuid4())[:12],
                task_id=task_id,
                step_id=step_id,
                idempotency_key=ikey,
                action_type=atype,
                target_app=str(action.get("app_name") or action.get("title") or ""),
                target_element=str(action.get("name") or action.get("path") or action.get("url") or ""),
                status="PENDING",
                verification_result="",
                retry_count=0,
                timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            )
            self._records[rec.action_id] = rec
            self._by_idempotency[ikey] = rec
            self._persist(rec)
            return True, rec, "OK"

    def update_status(
        self,
        action_id: str,
        status: str,
        verification_result: Optional[str] = None,
        retry_count: Optional[int] = None,
    ) -> None:
        if status not in ACTION_STATUSES:
            raise ValueError(f"Invalid action status: {status}")
        with self._lock:
            rec = self._records.get(action_id)
            if not rec:
                return
            rec.status = status
            if verification_result is not None:
                rec.verification_result = verification_result
            if retry_count is not None:
                rec.retry_count = retry_count
            rec.timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            if status == "SUCCEEDED":
                # Record signature on task so same switch_window/open_app never repeats in this task
                for k, r in self._by_idempotency.items():
                    if r.action_id == action_id:
                        self._completed_signatures_by_task.setdefault(rec.task_id, set()).add(
                            self._extract_sig_from_record(rec)
                        )
                        break
            self._persist(rec)

    @staticmethod
    def _extract_sig_from_record(rec: ActionRecord) -> str:
        return f"{rec.action_type}:{rec.target_app}:{rec.target_element}"

    def record_completed_action_signature(self, task_id: str, action: Dict) -> None:
        sig = self.make_action_signature(action)
        with self._lock:
            self._completed_signatures_by_task.setdefault(task_id, set()).add(sig)

    def _persist(self, rec: ActionRecord) -> None:
        if not self.db:
            return
        self.db.execute(
            """
            INSERT OR REPLACE INTO action_records
            (action_id, task_id, step_id, idempotency_key, action_type, target_app, target_element, status, verification_result, retry_count, timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                rec.action_id,
                rec.task_id,
                rec.step_id,
                rec.idempotency_key,
                rec.action_type,
                rec.target_app,
                rec.target_element,
                rec.status,
                rec.verification_result,
                rec.retry_count,
                rec.timestamp,
            ),
        )
