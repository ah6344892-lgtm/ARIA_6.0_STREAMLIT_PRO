"""
ai/model_health.py
Per-model health tracking, error classification, cooldowns, and safe dashboard snapshots.
Never stores or exposes API keys.
"""

import re
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class GeminiErrorInfo:
    category: str          # quota | overload | timeout | network | unavailable | auth | bad_request | unknown
    status_code: Optional[int]
    retry_same_model: bool
    rotate_model: bool
    stop_all: bool
    cooldown_sec: float
    retry_after_sec: Optional[float]
    message: str


@dataclass
class ModelHealthRecord:
    model_name: str
    display_name: str = ""
    supports_rest: bool = True
    supports_vision: bool = True
    supports_tools: bool = True
    supports_live: bool = False
    priority: int = 100
    enabled: bool = True
    cooldown_until: float = 0.0
    consecutive_failures: int = 0
    total_successes: int = 0
    total_failures: int = 0
    last_status_code: Optional[int] = None
    last_error: str = ""
    last_latency_ms: float = 0.0
    last_used_ts: float = 0.0

    def is_in_cooldown(self, now: Optional[float] = None) -> bool:
        t = time.monotonic() if now is None else now
        return t < self.cooldown_until

    def remaining_cooldown(self, now: Optional[float] = None) -> float:
        t = time.monotonic() if now is None else now
        return max(0.0, self.cooldown_until - t)


def parse_retry_after(headers: Optional[Dict[str, str]], body_text: str = "") -> Optional[float]:
    if headers:
        for k, v in headers.items():
            if k.lower() == "retry-after":
                try:
                    return max(1.0, float(v.strip()))
                except ValueError:
                    pass
    m = re.search(r"retry(?:\s+in|\s+after)?\s*[:=]?\s*(\d+(?:\.\d+)?)\s*s", body_text or "", re.IGNORECASE)
    if m:
        try:
            return max(1.0, float(m.group(1)))
        except ValueError:
            pass
    return None


def classify_gemini_error(
    status_code: Optional[int],
    body_text: str = "",
    headers: Optional[Dict[str, str]] = None,
    exc: Optional[Exception] = None,
) -> GeminiErrorInfo:
    low = (body_text or (str(exc) if exc else "")).lower()
    retry_after = parse_retry_after(headers, body_text)

    if status_code in (401, 403) or "api key not valid" in low or "permission_denied" in low:
        return GeminiErrorInfo(
            category="auth",
            status_code=status_code,
            retry_same_model=False,
            rotate_model=False,
            stop_all=True,
            cooldown_sec=0.0,
            retry_after_sec=None,
            message="Gemini API key invalid, expired, or lacks permission. General Settings check karein.",
        )

    if status_code == 429 or "resource_exhausted" in low or "quota" in low or "rate limit" in low:
        cd = retry_after if retry_after is not None else 300.0
        return GeminiErrorInfo(
            category="quota",
            status_code=429,
            retry_same_model=False,
            rotate_model=True,
            stop_all=False,
            cooldown_sec=cd,
            retry_after_sec=retry_after,
            message=f"Model quota/rate limit (429). Cooldown {int(cd)}s; switching to next Gemini model.",
        )

    if status_code == 503 or "overloaded" in low or "unavailable" in low:
        return GeminiErrorInfo(
            category="overload",
            status_code=503,
            retry_same_model=True,
            rotate_model=True,
            stop_all=False,
            cooldown_sec=60.0,
            retry_after_sec=retry_after,
            message="Gemini model temporarily overloaded (503). Backing off and rotating if needed.",
        )

    if status_code == 504 or "timed out" in low or "timeout" in low or isinstance(exc, TimeoutError):
        return GeminiErrorInfo(
            category="timeout",
            status_code=status_code or 504,
            retry_same_model=True,
            rotate_model=True,
            stop_all=False,
            cooldown_sec=15.0,
            retry_after_sec=None,
            message="Gemini request timed out. Rotating to faster/healthy model.",
        )

    if status_code == 404 or "not found" in low or "no longer available" in low or "not supported for" in low:
        return GeminiErrorInfo(
            category="unavailable",
            status_code=404,
            retry_same_model=False,
            rotate_model=True,
            stop_all=False,
            cooldown_sec=21600.0,
            retry_after_sec=None,
            message="Gemini model retired or unsupported for this endpoint (404). Marked unavailable for 6h.",
        )

    if status_code == 400:
        return GeminiErrorInfo(
            category="bad_request",
            status_code=400,
            retry_same_model=False,
            rotate_model=False,
            stop_all=True,
            cooldown_sec=0.0,
            retry_after_sec=None,
            message=f"Gemini rejected request payload (400): {(body_text or '')[:160]}",
        )

    if exc is not None or status_code is None:
        return GeminiErrorInfo(
            category="network",
            status_code=status_code,
            retry_same_model=True,
            rotate_model=True,
            stop_all=False,
            cooldown_sec=10.0,
            retry_after_sec=None,
            message=f"Network/connection error reaching Gemini: {str(exc)[:140]}",
        )

    return GeminiErrorInfo(
        category="unknown",
        status_code=status_code,
        retry_same_model=False,
        rotate_model=True,
        stop_all=False,
        cooldown_sec=15.0,
        retry_after_sec=None,
        message=f"Gemini error ({status_code}): {(body_text or '')[:140]}",
    )


class ModelHealthRegistry:
    def __init__(self):
        self._lock = threading.RLock()
        self._records: Dict[str, ModelHealthRecord] = {}
        self.active_rest_model: str = ""
        self.active_live_model: str = ""

    def upsert_model(self, rec: ModelHealthRecord) -> None:
        with self._lock:
            existing = self._records.get(rec.model_name)
            if existing:
                existing.display_name = rec.display_name or existing.display_name
                existing.supports_rest = rec.supports_rest
                existing.supports_vision = rec.supports_vision
                existing.supports_tools = rec.supports_tools
                existing.supports_live = rec.supports_live
                existing.priority = rec.priority
                existing.enabled = rec.enabled
            else:
                self._records[rec.model_name] = rec

    def set_enabled(self, model_name: str, enabled: bool) -> None:
        with self._lock:
            if model_name in self._records:
                self._records[model_name].enabled = bool(enabled)

    def set_priority(self, model_name: str, priority: int) -> None:
        with self._lock:
            if model_name in self._records:
                self._records[model_name].priority = int(priority)

    def record_success(self, model_name: str, latency_ms: float, mode: str = "rest") -> None:
        with self._lock:
            rec = self._records.setdefault(model_name, ModelHealthRecord(model_name=model_name))
            rec.consecutive_failures = 0
            rec.total_successes += 1
            rec.cooldown_until = 0.0
            rec.last_status_code = 200
            rec.last_error = ""
            rec.last_latency_ms = round(latency_ms, 1)
            rec.last_used_ts = time.time()
            if mode == "live":
                self.active_live_model = model_name
            else:
                self.active_rest_model = model_name

    def record_failure(self, model_name: str, info: GeminiErrorInfo) -> None:
        with self._lock:
            rec = self._records.setdefault(model_name, ModelHealthRecord(model_name=model_name))
            rec.consecutive_failures += 1
            rec.total_failures += 1
            rec.last_status_code = info.status_code
            rec.last_error = info.message[:200]
            rec.last_used_ts = time.time()
            if info.cooldown_sec > 0:
                rec.cooldown_until = max(rec.cooldown_until, time.monotonic() + info.cooldown_sec)

    def clear_cooldown(self, model_name: str) -> None:
        with self._lock:
            if model_name in self._records:
                self._records[model_name].cooldown_until = 0.0
                self._records[model_name].consecutive_failures = 0

    def get_ordered_candidates(self, mode: str = "rest", require_vision: bool = False) -> List[ModelHealthRecord]:
        with self._lock:
            now = time.monotonic()
            eligible: List[ModelHealthRecord] = []
            for rec in self._records.values():
                if not rec.enabled:
                    continue
                if mode == "live" and not rec.supports_live:
                    continue
                if mode == "rest" and not rec.supports_rest:
                    continue
                if require_vision and not rec.supports_vision:
                    continue
                if not rec.is_in_cooldown(now):
                    eligible.append(rec)
            eligible.sort(key=lambda r: (r.priority, r.consecutive_failures, r.model_name))
            return eligible

    def get_dashboard_snapshot(self) -> List[Dict]:
        with self._lock:
            now = time.monotonic()
            rows = []
            for rec in sorted(self._records.values(), key=lambda r: (r.priority, r.model_name)):
                rem = rec.remaining_cooldown(now)
                status = "DISABLED" if not rec.enabled else (f"COOLDOWN ({int(rem)}s)" if rem > 0 else "HEALTHY")
                rows.append(
                    {
                        "model": rec.model_name,
                        "mode": "LIVE+REST" if (rec.supports_live and rec.supports_rest) else ("LIVE" if rec.supports_live else "REST"),
                        "vision": "Yes" if rec.supports_vision else "No",
                        "priority": rec.priority,
                        "enabled": rec.enabled,
                        "status": status,
                        "ok_fail": f"{rec.total_successes}/{rec.total_failures}",
                        "latency_ms": rec.last_latency_ms,
                        "last_error": rec.last_error,
                    }
                )
            return rows
