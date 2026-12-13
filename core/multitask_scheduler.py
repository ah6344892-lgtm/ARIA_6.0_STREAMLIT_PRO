"""
core/multitask_scheduler.py
ARIA 7.0 PRO MAX — Priority Task Queue & Multitask Scheduler.
Features:
- Priority management (HIGH=1, NORMAL=2, LOW=3)
- Environment-aware concurrency limits (Cloud vs Desktop)
- Duplicate task prevention via dedup_key (rerun-safe for Streamlit)
- Retry policies with exponential backoff
- Execution timeouts & cooperative cancellation
- Task history, error tracking, and progress reporting
"""

import heapq
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

from utils.env_mode import get_runtime_profile

PRIORITY_HIGH = 1
PRIORITY_NORMAL = 2
PRIORITY_LOW = 3


@dataclass
class ManagedTask:
    task_id: str
    title: str
    category: str
    lane: str = "parallel"
    priority: int = PRIORITY_NORMAL
    dedup_key: str = ""
    max_retries: int = 0
    retry_delay_sec: float = 1.0
    timeout_sec: float = 0.0
    attempts: int = 0
    status: str = "QUEUED"
    progress: float = 0.0
    stage: str = "Queued"
    result_summary: str = ""
    error: str = ""
    created_at: str = field(default_factory=lambda: datetime.now().strftime("%H:%M:%S"))
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)
    pause_event: threading.Event = field(default_factory=threading.Event, repr=False)
    future: Optional[Future] = field(default=None, repr=False)
    _fn: Optional[Callable] = field(default=None, repr=False)
    _on_done: Optional[Callable] = field(default=None, repr=False)

    def elapsed_sec(self) -> float:
        if self.started_at is None:
            return 0.0
        end = self.finished_at if self.finished_at is not None else time.monotonic()
        return max(0.0, end - self.started_at)

    def is_timed_out(self) -> bool:
        if self.timeout_sec <= 0 or self.started_at is None:
            return False
        return (time.monotonic() - self.started_at) > self.timeout_sec

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "title": self.title,
            "category": self.category,
            "lane": self.lane,
            "priority": self.priority,
            "dedup_key": self.dedup_key,
            "attempts": self.attempts,
            "max_retries": self.max_retries,
            "status": self.status,
            "progress": round(self.progress, 1),
            "stage": self.stage,
            "result_summary": self.result_summary,
            "error": self.error,
            "created_at": self.created_at,
            "elapsed_sec": round(self.elapsed_sec(), 1),
        }


class TaskExecutionHandle:
    """Passed to task functions so they can report progress and respect pause/cancel/timeout."""

    def __init__(self, scheduler: "MultitaskScheduler", task: ManagedTask):
        self._scheduler = scheduler
        self.task = task

    @property
    def task_id(self) -> str:
        return self.task.task_id

    def is_cancelled(self) -> bool:
        return self.task.cancel_event.is_set()

    def is_timed_out(self) -> bool:
        return self.task.is_timed_out()

    def wait_if_paused(self) -> bool:
        """Blocks while task is paused; returns False if cancelled or timed out while paused."""
        while self.task.pause_event.is_set():
            if self.task.cancel_event.is_set() or self.task.is_timed_out():
                return False
            time.sleep(0.15)
        return not self.task.cancel_event.is_set() and not self.task.is_timed_out()

    def check_abort(self) -> None:
        if self.task.is_timed_out():
            raise TimeoutError(f"Task '{self.task.title}' exceeded {self.task.timeout_sec:.0f}s timeout.")
        if not self.wait_if_paused():
            raise InterruptedError(f"Task '{self.task.title}' cancelled.")

    def update(self, progress: Optional[float] = None, stage: Optional[str] = None) -> None:
        self._scheduler._update_task(
            self.task.task_id,
            progress=progress,
            stage=stage,
        )


class MultitaskScheduler:
    def __init__(self, max_workers: Optional[int] = None, logger=None):
        default_workers = get_runtime_profile().max_worker_threads
        self.max_workers = max(1, int(max_workers if max_workers is not None else default_workers))
        self.logger = logger
        self._pool = ThreadPoolExecutor(max_workers=self.max_workers, thread_name_prefix="aria_worker")
        self._worker_slots = threading.Semaphore(self.max_workers)
        self._computer_lane_lock = threading.Lock()
        self._lock = threading.RLock()
        self._tasks: Dict[str, ManagedTask] = {}
        self._order: List[str] = []
        self._dedup_index: Dict[str, str] = {}
        self._pending_heap: List[Tuple[int, int, str]] = []
        self._seq: int = 0
        self._queue_cv = threading.Condition(self._lock)
        self._listeners: List[Callable[[Dict[str, Any]], None]] = []
        self._shutdown = False

        self._dispatcher = threading.Thread(target=self._dispatch_loop, name="aria_scheduler_dispatch", daemon=True)
        self._dispatcher.start()

    def add_listener(self, cb: Callable[[Dict[str, Any]], None]) -> None:
        with self._lock:
            if cb not in self._listeners:
                self._listeners.append(cb)

    def _emit(self, task: ManagedTask) -> None:
        snap = task.to_dict()
        with self._lock:
            listeners = list(self._listeners)
        for cb in listeners:
            try:
                cb(snap)
            except Exception:
                pass

    def _update_task(
        self,
        task_id: str,
        status: Optional[str] = None,
        progress: Optional[float] = None,
        stage: Optional[str] = None,
        result_summary: Optional[str] = None,
        error: Optional[str] = None,
    ) -> None:
        with self._lock:
            task = self._tasks.get(task_id)
            if not task:
                return
            if status is not None:
                task.status = status
            if progress is not None:
                task.progress = max(0.0, min(100.0, float(progress)))
            if stage is not None:
                task.stage = stage
            if result_summary is not None:
                task.result_summary = result_summary
            if error is not None:
                task.error = error
        self._emit(task)

    def _dispatch_loop(self) -> None:
        while not self._shutdown:
            task_id = None
            with self._queue_cv:
                while not self._pending_heap and not self._shutdown:
                    self._queue_cv.wait(timeout=0.5)
                if self._shutdown:
                    break
                _, _, task_id = heapq.heappop(self._pending_heap)

            if not task_id:
                continue

            with self._lock:
                task = self._tasks.get(task_id)
                if not task or task.cancel_event.is_set() or task.status == "CANCELLED":
                    continue

            self._worker_slots.acquire()
            if self._shutdown:
                self._worker_slots.release()
                break

            with self._lock:
                task = self._tasks.get(task_id)
                if not task or task.cancel_event.is_set() or task.status == "CANCELLED":
                    self._worker_slots.release()
                    continue
                task.future = self._pool.submit(self._execute_task, task)

    def _execute_task(self, task: ManagedTask) -> Any:
        handle = TaskExecutionHandle(self, task)
        res = None
        err: Optional[Exception] = None
        try:
            if task.cancel_event.is_set():
                task.finished_at = time.monotonic()
                self._update_task(task.task_id, status="CANCELLED", stage="Cancelled before start")
                return None

            def _run_once():
                task.attempts += 1
                task.started_at = time.monotonic()
                self._update_task(
                    task.task_id,
                    status="RUNNING",
                    progress=max(task.progress, 2.0),
                    stage=f"Running (attempt {task.attempts}/{task.max_retries + 1})" if task.max_retries else "Running",
                )
                return task._fn(handle)

            max_attempts = max(1, task.max_retries + 1)
            for attempt_idx in range(max_attempts):
                try:
                    if task.lane == "computer":
                        self._update_task(task.task_id, stage="Waiting for desktop control lane...")
                        with self._computer_lane_lock:
                            if task.cancel_event.is_set():
                                raise InterruptedError("Cancelled while waiting for desktop lane.")
                            res = _run_once()
                    else:
                        res = _run_once()

                    if task.is_timed_out():
                        raise TimeoutError(f"Task '{task.title}' exceeded {task.timeout_sec:.0f}s timeout.")
                    err = None
                    break
                except InterruptedError as exc:
                    err = exc
                    raise
                except Exception as exc:
                    err = exc
                    if attempt_idx < max_attempts - 1 and not task.cancel_event.is_set():
                        delay = task.retry_delay_sec * (2 ** attempt_idx)
                        self._update_task(
                            task.task_id,
                            stage=f"Retrying in {delay:.1f}s ({exc})",
                            error=str(exc)[:200],
                        )
                        time.sleep(min(10.0, delay))
                        continue
                    raise

            if task.cancel_event.is_set():
                task.finished_at = time.monotonic()
                self._update_task(task.task_id, status="CANCELLED", stage="Cancelled")
            else:
                task.finished_at = time.monotonic()
                if isinstance(res, dict):
                    summary = str(res.get("message") or res.get("summary") or ("Done" if res.get("ok", True) else "Failed"))
                    ok_flag = bool(res.get("ok", True))
                elif isinstance(res, tuple) and len(res) >= 2 and isinstance(res[0], bool):
                    ok_flag = res[0]
                    summary = str(res[1])
                else:
                    ok_flag = True
                    summary = str(res or "Completed")

                if ok_flag:
                    self._update_task(
                        task.task_id,
                        status="COMPLETED",
                        progress=100.0,
                        stage="Completed",
                        result_summary=summary[:240],
                    )
                else:
                    self._update_task(
                        task.task_id,
                        status="FAILED",
                        stage="Failed",
                        error=summary[:240],
                        result_summary=summary[:240],
                    )
        except InterruptedError as exc:
            err = exc
            task.finished_at = time.monotonic()
            self._update_task(task.task_id, status="CANCELLED", stage="Cancelled", error=str(exc)[:200])
        except TimeoutError as exc:
            err = exc
            task.finished_at = time.monotonic()
            self._update_task(task.task_id, status="FAILED", stage="Timed Out", error=str(exc)[:240])
        except Exception as exc:
            err = exc
            task.finished_at = time.monotonic()
            if self.logger:
                self.logger.error(f"[Multitask:{task.task_id}] {task.title} failed: {exc}")
            self._update_task(task.task_id, status="FAILED", stage="Error", error=str(exc)[:240])
        finally:
            self._worker_slots.release()
            with self._lock:
                if task.dedup_key and self._dedup_index.get(task.dedup_key) == task.task_id:
                    self._dedup_index.pop(task.dedup_key, None)

        if task._on_done:
            try:
                task._on_done(task, res, err)
            except Exception:
                pass
        return res

    def submit(
        self,
        title: str,
        category: str,
        fn: Callable[[TaskExecutionHandle], Any],
        lane: str = "parallel",
        on_done: Optional[Callable[[ManagedTask, Any, Optional[Exception]], None]] = None,
        priority: int = PRIORITY_NORMAL,
        dedup_key: str = "",
        max_retries: int = 0,
        retry_delay_sec: float = 1.0,
        timeout_sec: float = 0.0,
    ) -> str:
        if self._shutdown:
            raise RuntimeError("MultitaskScheduler already shut down.")

        clean_dedup = (dedup_key or "").strip()
        with self._lock:
            if clean_dedup and clean_dedup in self._dedup_index:
                existing_id = self._dedup_index[clean_dedup]
                existing = self._tasks.get(existing_id)
                if existing and existing.status in ("QUEUED", "RUNNING", "PAUSED"):
                    return existing_id

            task_id = f"mt_{uuid.uuid4().hex[:8]}"
            task = ManagedTask(
                task_id=task_id,
                title=title[:90],
                category=category,
                lane=lane,
                priority=int(priority),
                dedup_key=clean_dedup,
                max_retries=max(0, int(max_retries)),
                retry_delay_sec=max(0.1, float(retry_delay_sec)),
                timeout_sec=max(0.0, float(timeout_sec)),
                status="QUEUED",
                progress=0.0,
                stage="Queued in priority pool",
                _fn=fn,
                _on_done=on_done,
            )
            self._tasks[task_id] = task
            self._order.append(task_id)
            if clean_dedup:
                self._dedup_index[clean_dedup] = task_id

            if len(self._order) > 100:
                old_id = self._order.pop(0)
                old_t = self._tasks.get(old_id)
                if old_t and old_t.status in ("COMPLETED", "FAILED", "CANCELLED"):
                    self._tasks.pop(old_id, None)

            self._seq += 1
            heapq.heappush(self._pending_heap, (task.priority, self._seq, task_id))
            self._queue_cv.notify()

        self._emit(task)
        return task_id

    def pause_task(self, task_id: str) -> bool:
        with self._lock:
            t = self._tasks.get(task_id)
            if not t or t.status not in ("RUNNING", "QUEUED"):
                return False
            t.pause_event.set()
            t.status = "PAUSED"
            t.stage = "Paused"
        self._emit(t)
        return True

    def resume_task(self, task_id: str) -> bool:
        with self._lock:
            t = self._tasks.get(task_id)
            if not t or t.status != "PAUSED":
                return False
            t.pause_event.clear()
            t.status = "RUNNING"
            t.stage = "Resumed"
        self._emit(t)
        return True

    def cancel_task(self, task_id: str) -> bool:
        with self._lock:
            t = self._tasks.get(task_id)
            if not t or t.status in ("COMPLETED", "FAILED", "CANCELLED"):
                return False
            t.cancel_event.set()
            t.pause_event.clear()
            if t.status == "QUEUED":
                t.status = "CANCELLED"
                t.stage = "Cancelled"
                t.finished_at = time.monotonic()
                if t.dedup_key and self._dedup_index.get(t.dedup_key) == t.task_id:
                    self._dedup_index.pop(t.dedup_key, None)
        self._emit(t)
        return True

    def cancel_all(self) -> int:
        with self._lock:
            ids = list(self._order)
        return sum(1 for tid in ids if self.cancel_task(tid))

    def retry_task(self, task_id: str) -> Optional[str]:
        with self._lock:
            t = self._tasks.get(task_id)
            if not t or t._fn is None:
                return None
            title, cat, fn, lane, prio, mr, ts = (
                t.title, t.category, t._fn, t.lane, t.priority, t.max_retries, t.timeout_sec
            )
        return self.submit(title=title, category=cat, fn=fn, lane=lane, priority=prio, max_retries=mr, timeout_sec=ts)

    def get_task(self, task_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            t = self._tasks.get(task_id)
            return t.to_dict() if t else None

    def list_tasks(self, limit: int = 30) -> List[Dict[str, Any]]:
        with self._lock:
            ids = list(reversed(self._order[-limit:]))
            return [self._tasks[tid].to_dict() for tid in ids if tid in self._tasks]

    def active_count(self) -> int:
        with self._lock:
            return sum(1 for t in self._tasks.values() if t.status in ("QUEUED", "RUNNING", "PAUSED"))

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            vals = list(self._tasks.values())
            return {
                "max_workers": self.max_workers,
                "active": sum(1 for t in vals if t.status in ("RUNNING", "PAUSED")),
                "queued": sum(1 for t in vals if t.status == "QUEUED"),
                "completed": sum(1 for t in vals if t.status == "COMPLETED"),
                "failed": sum(1 for t in vals if t.status == "FAILED"),
                "cancelled": sum(1 for t in vals if t.status == "CANCELLED"),
                "total": len(vals),
            }

    def shutdown(self, wait: bool = False) -> None:
        with self._queue_cv:
            self._shutdown = True
            self._queue_cv.notify_all()
        self.cancel_all()
        self._pool.shutdown(wait=wait)
