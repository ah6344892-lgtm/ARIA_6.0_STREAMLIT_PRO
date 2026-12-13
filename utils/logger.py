"""
utils/logger.py
ARIA 3.0 Structured Observability Logger.
Distinguishes COMMAND DISPATCHED, ACTION EXECUTED, ACTION VERIFIED, TASK COMPLETED,
redacts all API keys/secrets, and supports diagnostic export.
"""

import logging
import os
import re
import threading
from collections import deque
from datetime import datetime
from logging.handlers import RotatingFileHandler
from typing import Callable, Deque, List

_SECRET_PATTERNS = [
    re.compile(r"aria_sk_[A-Za-z0-9_\-]{6,}"),
    re.compile(r"Bearer\s+[A-Za-z0-9_\-.]{8,}"),
    re.compile(r"sk_[A-Za-z0-9_\-]{8,}"),
    re.compile(r"AIza[A-Za-z0-9_\-]{15,}"),
    re.compile(r"key=[A-Za-z0-9_\-]{8,}"),
    re.compile(r"(?i)(password|secret|token)\s*[:=]\s*\S+"),
]


def redact_secrets(text: str) -> str:
    if not text:
        return ""
    out = str(text)
    for pat in _SECRET_PATTERNS:
        out = pat.sub("[REDACTED]", out)
    return out


class AriaLogger:
    def __init__(self, log_dir: str = "data/logs"):
        os.makedirs(log_dir, exist_ok=True)
        self.log_dir = log_dir
        self._lock = threading.Lock()
        self._recent: Deque[str] = deque(maxlen=600)
        self._listeners: List[Callable[[str], None]] = []

        self._logger = logging.getLogger("ARIA_V3")
        self._logger.setLevel(logging.INFO)
        if not self._logger.handlers:
            fh = RotatingFileHandler(
                os.path.join(log_dir, "aria_v3.log"),
                maxBytes=3 * 1024 * 1024,
                backupCount=4,
                encoding="utf-8",
            )
            fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
            self._logger.addHandler(fh)

    def add_listener(self, cb: Callable[[str], None]) -> None:
        with self._lock:
            self._listeners.append(cb)

    def log_event(self, event_type: str, message: str, level: str = "INFO") -> None:
        safe_msg = redact_secrets(message)
        ts = datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}] [{level.upper()}] [{event_type}] {safe_msg}"
        with self._lock:
            self._recent.append(line)
            listeners = list(self._listeners)

        lvl = getattr(logging, level.upper(), logging.INFO)
        self._logger.log(lvl, f"[{event_type}] {safe_msg}")
        for cb in listeners:
            try:
                cb(line)
            except Exception:
                pass

    def info(self, msg: str) -> None:
        self.log_event("INFO", msg, "INFO")

    def warning(self, msg: str) -> None:
        self.log_event("WARNING", msg, "WARNING")

    def error(self, msg: str) -> None:
        self.log_event("ERROR", msg, "ERROR")

    def command_dispatched(self, task_id: str, summary: str) -> None:
        self.log_event("COMMAND DISPATCHED", f"task={task_id} {summary}")

    def action_executed(self, task_id: str, action_id: str, detail: str) -> None:
        self.log_event("ACTION EXECUTED", f"task={task_id} action={action_id} {detail}")

    def action_verified(self, task_id: str, action_id: str, ok: bool, detail: str) -> None:
        lvl = "INFO" if ok else "WARNING"
        self.log_event("ACTION VERIFIED", f"task={task_id} action={action_id} ok={ok} {detail}", lvl)

    def task_completed(self, task_id: str, status: str, detail: str) -> None:
        self.log_event("TASK COMPLETED", f"task={task_id} status={status} {detail}")

    def get_recent(self) -> List[str]:
        with self._lock:
            return list(self._recent)

    def export_diagnostics(self, out_path: str) -> str:
        lines = self.get_recent()
        with open(out_path, "w", encoding="utf-8") as f:
            f.write("\n".join(redact_secrets(l) for l in lines))
        return out_path
