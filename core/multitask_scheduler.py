"""
core/multitask_scheduler.py
ARIA 6.0 Pro Multitask Execution Scheduler.
Runs multiple independent tasks concurrently in a ThreadPoolExecutor while
serializing exclusive desktop/GUI automation on a dedicated 'computer' lane.
Supports per-task progress, stage updates, pause/resume, cooperative cancel, and retry.
"""

import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional


@dataclass
class ManagedTask:
    task_id: str
    title: str
    category: str
    lane: str = "parallel"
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

    def elapsed_sec(self) -> float:
        if self.started_at is None:
            return 0.0
        end = self.finished_at if self.finished_at is not None else time.monotonic()
        return max(0.0, end - self.started_at)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "title": self.title,
            "category": self.category,
            "lane": self.lane,
            "status": self.status,
            "progress": round(self.progress, 1),
            "stage": self.stage,
            "result_summary": self.result_summary,
            "error": self.error,
            "created_at": self.created_at,
            "elapsed_sec": round(self.elapsed_sec(), 1),
        }


class TaskExecutionHandle:
    """Passed to task functions so they can report progress and respect pause/cancel."""

    def __init__(self, scheduler: "MultitaskScheduler", task: ManagedTask):
        self._scheduler = scheduler
        self.task = task

    @property
    def task_id(self) -> str:
        return self.task.task_id

    def is_cancelled(self) -> bool:
        return self.task.cancel_event.is_set()

    def wait_if_paused(self) -> bool:
        """Blocks while task is paused; returns False if cancelled while paused."""
        while self.task.pause_event.is_set():
            if self.task.cancel_event.is_set():
                return False
            time.sleep(0.15)
        return not self.task.cancel_event.is_set()

    def check_abort(self) -> None:
        if not self.wait_if_paused():
            raise InterruptedError(f"Task '{self.task.title}' cancelled.")

    def update(self, progress: Optional[float] = None, stage: Optional[str] = None) -> None:
        self._scheduler._update_task(
            self.task.task_id,
            progress=progress,
            stage=stage,
        )


class MultitaskScheduler:
    def __init__(self, max_workers: int = 4, logger=None):
        self.max_workers = max(2, int(max_workers))
        self.logger = logger
        self._pool = ThreadPoolExecutor(max_workers=self.max_workers, thread_name_prefix="aria_worker")
        self._computer_lane_lock = threading.Lock()
        self._lock = threading.RLock()
        self._tasks: Dict[str, ManagedTask] = {}
        self._order: List[str] = []
        self._listeners: List[Callable[[Dict[str, Any]], None]] = []
        self._shutdown = False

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

    def submit(
        self,
        title: str,
        category: str,
        fn: Callable[[TaskExecutionHandle], Any],
        lane: str = "parallel",
        on_done: Optional[Callable[[ManagedTask, Any, Optional[Exception]], None]] = None,
    ) -> str:
        if self._shutdown:
            raise RuntimeError("MultitaskScheduler already shut down.")

        task_id = f"mt_{uuid.uuid4().hex[:8]}"
        task = ManagedTask(
            task_id=task_id,
            title=title[:90],
            category=category,
            lane=lane,
            status="QUEUED",
            progress=0.0,
            stage="Queued in worker pool",
            _fn=fn,
        )
        with self._lock:
            self._tasks[task_id] = task
            self._order.append(task_id)
            # Keep history bounded to 80 tasks
            if len(self._order) > 80:
                old_id = self._order.pop(0)
                old_t = self._tasks.get(old_id)
                if old_t and old_t.status in ("COMPLETED", "FAILED", "CANCELLED"):
                    self._tasks.pop(old_id, None)

        self._emit(task)
        handle = TaskExecutionHandle(self, task)

        def _runner():
            if task.cancel_event.is_set():
                task.finished_at = time.monotonic()
                self._update_task(task_id, status="CANCELLED", stage="Cancelled before start")
                return None

            def _run_body():
                task.started_at = time.monotonic()
                self._update_task(task_id, status="RUNNING", progress=max(task.progress, 2.0), stage="Running")
                return fn(handle)

            res = None
            err: Optional[Exception] = None
            try:
                if lane == "computer":
                    self._update_task(task_id, stage="Waiting for desktop control lane...")
                    with self._computer_lane_lock:
                        if task.cancel_event.is_set():
                            raise InterruptedError("Cancelled while waiting for desktop lane.")
                        res = _run_body()
                else:
                    res = _run_body()

                if task.cancel_event.is_set():
                    task.finished_at = time.monotonic()
                    self._update_task(task_id, status="CANCELLED", stage="Cancelled")
                else:
                    task.finished_at = time.monotonic()
                    summary = ""
                    if isinstance(res, dict):
                        summary = str(res.get("message") or res.get("summary") or ("Done" if res.get("ok", True) else "Failed"))
                        ok_flag = res.get("ok", True)
                    elif isinstance(res, tuple) and len(res) >= 2 and isinstance(res[0], bool):
                        ok_flag = res[0]
                        summary = str(res[1])
                    else:
                        ok_flag = True
                        summary = str(res or "Completed")

                    if ok_flag:
                        self._update_task(
                            task_id,
                            status="COMPLETED",
                            progress=100.0,
                            stage="Completed",
                            result_summary=summary[:240],
                        )
                    else:
                        self._update_task(
                            task_id,
                            status="FAILED",
                            stage="Failed",
                            error=summary[:240],
                            result_summary=summary[:240],
                        )
            except InterruptedError as exc:
                err = exc
                task.finished_at = time.monotonic()
                self._update_task(task_id, status="CANCELLED", stage="Cancelled", error=str(exc))
            except Exception as exc:
                err = exc
                task.finished_at = time.monotonic()
                if self.logger:
                    self.logger.error(f"[Multitask:{task_id}] {title} failed: {exc}")
                self._update_task(task_id, status="FAILED", stage="Error", error=str(exc)[:240])

            if on_done:
                try:
                    on_done(task, res, err)
                except Exception:
                    pass
            return res

        task.future = self._pool.submit(_runner)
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
        self._emit(t)
        return True

    def cancel_all(self) -> int:
        count = 0
        with self._lock:
            ids = list(self._order)
        for tid in ids:
            if self.cancel_task(tid):
                count += 1
        return count

    def retry_task(self, task_id: str) -> Optional[str]:
        with self._lock:
            t = self._tasks.get(task_id)
            if not t or t._fn is None:
                return None
            title, cat, fn, lane = t.title, t.category, t._fn, t.lane
        return self.submit(title=title, category=cat, fn=fn, lane=lane)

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
                "total": len(vals),
            }

    def shutdown(self, wait: bool = False) -> None:
        self._shutdown = True
        self.cancel_all()
        self._pool.shutdown(wait=wait)
