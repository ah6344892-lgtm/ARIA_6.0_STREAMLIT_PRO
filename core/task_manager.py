"""
core/task_manager.py
ARIA 5.0 Universal Task Execution Engine (PART 7, 9, 16, 17).
- Configurable TaskBudget enforcement (duration, steps, recovery, API requests)
- Explicit Pause / Resume / Cancel controls
- Intelligent Loop Detection (pauses for fresh observation & re-planning)
- Persistent step progression & crash recovery
"""

import json
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple

from core.retry_engine import should_retry
from core.task_budget import TaskBudget


class TaskManager:
    def __init__(
        self,
        state_machine,
        executor,
        emergency_stop,
        error_handler,
        overlay=None,
        logger=None,
    ):
        self.sm = state_machine
        self.executor = executor
        self.emergency_stop = emergency_stop
        self.errors = error_handler
        self.overlay = overlay
        self.logger = logger

        self._scheduler_lock = threading.Lock()
        self._pause_requested = threading.Event()
        self._cancel_requested = threading.Event()
        self.active_ctx = None
        self.current_task: str = "Idle"
        self.current_action: str = "None"
        self.last_completed: str = "None"
        self.last_budget_status: str = "OK"

    def request_pause(self) -> None:
        self._pause_requested.set()

    def clear_pause(self) -> None:
        self._pause_requested.clear()

    def request_cancel(self) -> None:
        self._cancel_requested.set()

    def run_plan_sync(
        self,
        user_request: str,
        goal: str,
        steps: List[Dict],
        screen_frame=None,
        ocr_text: str = "",
        uia_elements: Optional[List] = None,
        budget: Optional[TaskBudget] = None,
        on_step_update: Optional[Callable[[str], None]] = None,
    ) -> Tuple[bool, str]:
        ctx = self.sm.create_task(user_request=user_request, task_goal=goal, steps=steps)
        return self._execute_from_context(
            ctx,
            steps=steps,
            start_index=0,
            screen_frame=screen_frame,
            ocr_text=ocr_text,
            uia_elements=uia_elements,
            budget=budget,
            on_step_update=on_step_update,
            finalize=True,
        )

    def execute_steps_on_context(
        self,
        ctx,
        new_steps: List[Dict],
        goal: Optional[str] = None,
        screen_frame=None,
        ocr_text: str = "",
        uia_elements: Optional[List] = None,
        observed_app_state: str = "",
        budget: Optional[TaskBudget] = None,
        on_step_update: Optional[Callable[[str], None]] = None,
        finalize: bool = False,
    ) -> Tuple[bool, str]:
        existing_steps = json.loads(ctx.steps_json or "[]")
        completed_logs = json.loads(ctx.completed_steps_json or "[]")
        start_index = len(existing_steps)
        active_budget = budget or TaskBudget()

        ok_budget, budget_msg = active_budget.check(start_index + len(new_steps))
        if not ok_budget:
            self.last_budget_status = budget_msg
            self.sm.transition(ctx, "PAUSED", failure_reason=budget_msg)
            return False, budget_msg

        appended = []
        for offset, s in enumerate(new_steps, start=1):
            sc = dict(s)
            sc["step_id"] = start_index + offset
            appended.append(sc)

        all_steps = existing_steps + appended
        updates = {
            "steps_json": json.dumps(all_steps),
            "total_steps": len(all_steps),
        }
        if goal:
            updates["task_goal"] = goal
        if observed_app_state:
            updates["last_observed_app_state"] = observed_app_state
        self.sm.transition(ctx, "PLANNING", **updates)

        return self._execute_from_context(
            ctx,
            steps=all_steps,
            start_index=start_index,
            screen_frame=screen_frame,
            ocr_text=ocr_text,
            uia_elements=uia_elements,
            budget=active_budget,
            on_step_update=on_step_update,
            prior_logs=completed_logs,
            finalize=finalize,
        )

    def resume_task_sync(
        self,
        task_id: str,
        screen_frame=None,
        ocr_text: str = "",
        budget: Optional[TaskBudget] = None,
        on_step_update: Optional[Callable[[str], None]] = None,
    ) -> Tuple[bool, str]:
        self.clear_pause()
        self._cancel_requested.clear()
        ctx = self.sm.get_task(task_id)
        if not ctx:
            return False, f"Task '{task_id}' not found."
        steps = json.loads(ctx.steps_json or "[]")
        completed = json.loads(ctx.completed_steps_json or "[]")
        completed_ids = set(json.loads(ctx.completed_step_ids_json or "[]"))
        start_index = len(completed_ids) if completed_ids else len(completed)
        if not steps or start_index >= len(steps):
            self.sm.transition(ctx, "COMPLETED", actual_result="All checkpointed steps already completed.")
            return True, "All checkpointed steps already completed."
        return self._execute_from_context(
            ctx,
            steps=steps,
            start_index=start_index,
            screen_frame=screen_frame,
            ocr_text=ocr_text,
            budget=budget,
            on_step_update=on_step_update,
            prior_logs=completed,
            finalize=True,
        )

    def _execute_from_context(
        self,
        ctx,
        steps: List[Dict],
        start_index: int = 0,
        screen_frame=None,
        ocr_text: str = "",
        uia_elements: Optional[List] = None,
        budget: Optional[TaskBudget] = None,
        on_step_update: Optional[Callable[[str], None]] = None,
        prior_logs: Optional[List[str]] = None,
        finalize: bool = True,
    ) -> Tuple[bool, str]:
        with self._scheduler_lock:
            self.active_ctx = ctx
            active_budget = budget or TaskBudget()
            self.sm.transition(ctx, "RUNNING", total_steps=len(steps))
            self.current_task = ctx.task_goal

            if self.logger:
                self.logger.command_dispatched(ctx.task_id, f"goal='{ctx.task_goal}' steps={len(steps)} start={start_index + 1}")
            if self.overlay:
                self.overlay.set_state("ANALYZING")

            all_ok = True
            paused_now = False
            logs: List[str] = list(prior_logs or [])
            completed_ids: List[int] = json.loads(ctx.completed_step_ids_json or "[]")
            failed_ids: List[int] = json.loads(ctx.failed_step_ids_json or "[]")
            ver_results: Dict[str, str] = json.loads(ctx.verification_results_json or "{}")
            exec_history: List[Dict] = json.loads(ctx.execution_history_json or "[]")

            for idx in range(start_index + 1, len(steps) + 1):
                step = steps[idx - 1]
                step_id = int(step.get("step_id", idx))

                if step_id in completed_ids:
                    continue

                if self.emergency_stop.is_triggered() or self._cancel_requested.is_set():
                    all_ok = False
                    self.sm.transition(ctx, "CANCELLED", failure_reason=self.emergency_stop.last_reason or "Task cancelled")
                    logs.append(f"Step {step_id} cancelled.")
                    break

                if self._pause_requested.is_set():
                    paused_now = True
                    all_ok = False
                    self.sm.transition(ctx, "PAUSED", failure_reason="Paused by Boss")
                    logs.append(f"Paused before Step {step_id}.")
                    break

                ok_b, b_msg = active_budget.check(step_id)
                if not ok_b:
                    paused_now = True
                    all_ok = False
                    self.last_budget_status = b_msg
                    self.sm.transition(ctx, "PAUSED", failure_reason=b_msg)
                    logs.append(f"Paused at Step {step_id}: {b_msg}")
                    break

                atype = str(step.get("type", "unknown")).lower()
                target_app = str(step.get("app_name") or step.get("title") or "")

                # Loop guard: detect repeated switch_window/open_app on already-completed signature
                if atype in ("switch_window", "open_app") and self.executor.deduplicator.has_completed_signature(ctx.task_id, step):
                    self.emergency_stop.trigger(
                        source="loop_guard",
                        category="REPEATED_ACTION_LOOP",
                        reason=f"Repeated '{atype}' for '{target_app}' detected in task {ctx.task_id}; pausing for fresh observation.",
                    )
                    paused_now = True
                    all_ok = False
                    self.sm.transition(ctx, "PAUSED", failure_reason=self.emergency_stop.last_reason)
                    logs.append(f"Step {step_id} [{atype}] paused: {self.emergency_stop.last_reason}")
                    break

                self.current_action = f"{step_id}/{len(steps)}: {atype}"
                self.sm.transition(
                    ctx,
                    "RUNNING",
                    current_step=step_id,
                    current_app=target_app or ctx.current_app,
                    previous_action=ctx.current_action,
                    current_action=atype,
                    expected_result=str(step.get("reason", "")),
                )

                ok, ver_status, msg = self.executor.execute_detailed(
                    step,
                    task_id=ctx.task_id,
                    step_id=step_id,
                    screen_frame=screen_frame,
                    ocr_text=ocr_text,
                    uia_elements=uia_elements,
                )

                if not ok and not self.emergency_stop.is_triggered():
                    report = self.errors.classify(RuntimeError(msg), related_action=atype, application=target_app)
                    can_retry, retry_reason = should_retry(atype, report, ctx.retry_count)
                    if can_retry and active_budget.recovery_attempts_used < active_budget.max_recovery_attempts:
                        active_budget.recovery_attempts_used += 1
                        self.sm.transition(ctx, "RECOVERING", retry_count=ctx.retry_count + 1, failure_reason=msg)
                        if self.logger:
                            self.logger.warning(f"[{ctx.task_id}] {retry_reason}")
                        time.sleep(0.6)
                        ok, ver_status, msg = self.executor.execute_detailed(
                            step,
                            task_id=ctx.task_id,
                            step_id=step_id,
                            screen_frame=screen_frame,
                            ocr_text=ocr_text,
                            uia_elements=uia_elements,
                            allow_repeat=True,
                        )

                line = f"Step {step_id} [{atype}] ({ver_status}): {msg}"
                logs.append(line)
                ver_results[str(step_id)] = ver_status
                exec_history.append({"step_id": step_id, "type": atype, "status": ver_status, "message": msg[:180]})

                if ok:
                    if step_id not in completed_ids:
                        completed_ids.append(step_id)
                else:
                    if step_id not in failed_ids:
                        failed_ids.append(step_id)

                self.sm.transition(
                    ctx,
                    "VERIFYING",
                    actual_result=msg,
                    verification_status=ver_status,
                    failure_reason="" if ok else msg,
                    completed_steps_json=json.dumps(logs),
                    completed_step_ids_json=json.dumps(completed_ids),
                    failed_step_ids_json=json.dumps(failed_ids),
                    verification_results_json=json.dumps(ver_results),
                    execution_history_json=json.dumps(exec_history[-40:]),
                )

                if on_step_update:
                    on_step_update(line)

                if not ok:
                    all_ok = False
                    break
                time.sleep(0.2)

            summary = " | ".join(logs) or "No steps executed."
            if paused_now:
                self.sm.transition(ctx, "PAUSED", actual_result=summary)
            elif finalize or not all_ok or self.emergency_stop.is_triggered() or self._cancel_requested.is_set():
                final_state = (
                    "CANCELLED"
                    if (self.emergency_stop.is_triggered() or self._cancel_requested.is_set())
                    else ("COMPLETED" if all_ok else "FAILED")
                )
                self.sm.transition(ctx, final_state, actual_result=summary)
                if self.logger:
                    self.logger.task_completed(ctx.task_id, final_state, summary)
                self.last_completed = f"{ctx.task_goal} ({final_state})"
                if self.overlay:
                    self.overlay.set_state("COMPLETED" if final_state == "COMPLETED" else "ERROR")
                    threading.Timer(2.0, lambda: self.overlay.set_state("ACTIVE")).start()
            else:
                self.sm.transition(ctx, "WAITING", actual_result=summary)

            self.active_ctx = None
            self.current_task = "Idle"
            self.current_action = "None"
            return all_ok and not paused_now and not self.emergency_stop.is_triggered(), summary

    def get_history(self, limit: int = 30) -> List[Dict]:
        return self.sm.get_history(limit=limit)
