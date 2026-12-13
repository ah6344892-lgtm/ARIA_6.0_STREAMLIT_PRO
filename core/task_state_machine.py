"""
core/task_state_machine.py
ARIA 5.0 Universal Task Execution State Machine (PART 9 & 17).
Exact 12 States:
CREATED, UNDERSTANDING, OBSERVING, PLANNING, RUNNING, VERIFYING,
RECOVERING, WAITING, PAUSED, COMPLETED, FAILED, CANCELLED.
"""

import json
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional

TASK_STATES = {
    "CREATED",
    "UNDERSTANDING",
    "OBSERVING",
    "PLANNING",
    "RUNNING",
    "VERIFYING",
    "RECOVERING",
    "WAITING",
    "PAUSED",
    "COMPLETED",
    "FAILED",
    "CANCELLED",
}


@dataclass
class TaskContext:
    task_id: str
    user_request: str
    task_goal: str
    state: str
    current_app: str = ""
    current_step: int = 0
    total_steps: int = 0
    previous_action: str = ""
    current_action: str = ""
    expected_result: str = ""
    actual_result: str = ""
    verification_status: str = ""
    failure_reason: str = ""
    retry_count: int = 0
    steps_json: str = "[]"
    completed_steps_json: str = "[]"
    completed_step_ids_json: str = "[]"
    failed_step_ids_json: str = "[]"
    verification_results_json: str = "{}"
    last_observed_app_state: str = ""
    execution_history_json: str = "[]"
    start_time: str = ""
    completion_time: str = ""


class TaskStateMachine:
    def __init__(self, db):
        self.db = db

    def create_task(self, user_request: str, task_goal: str = "Pending", steps: Optional[List[Dict]] = None) -> TaskContext:
        normalized_steps = []
        for idx, s in enumerate(steps or [], start=1):
            sc = dict(s)
            sc.setdefault("step_id", idx)
            normalized_steps.append(sc)

        ctx = TaskContext(
            task_id=f"tsk_{str(uuid.uuid4())[:10]}",
            user_request=user_request,
            task_goal=task_goal,
            state="CREATED",
            total_steps=len(normalized_steps),
            steps_json=json.dumps(normalized_steps),
            completed_steps_json="[]",
            completed_step_ids_json="[]",
            failed_step_ids_json="[]",
            verification_results_json="{}",
            last_observed_app_state="",
            execution_history_json="[]",
            start_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        )
        self._save(ctx)
        return ctx

    def transition(self, ctx: TaskContext, new_state: str, **updates) -> TaskContext:
        if new_state not in TASK_STATES:
            raise ValueError(f"Invalid task state: {new_state}")
        ctx.state = new_state
        for k, v in updates.items():
            if hasattr(ctx, k):
                setattr(ctx, k, v)
        if new_state in ("COMPLETED", "FAILED", "CANCELLED") and not ctx.completion_time:
            ctx.completion_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self._save(ctx)
        return ctx

    def _save(self, ctx: TaskContext) -> None:
        self.db.execute(
            """
            INSERT OR REPLACE INTO task_states
            (task_id, user_request, task_goal, state, current_app, current_step, total_steps,
             previous_action, current_action, expected_result, actual_result, verification_status,
             failure_reason, retry_count, steps_json, completed_steps_json,
             completed_step_ids_json, failed_step_ids_json, verification_results_json,
             last_observed_app_state, execution_history_json, start_time, completion_time)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ctx.task_id,
                ctx.user_request,
                ctx.task_goal,
                ctx.state,
                ctx.current_app,
                ctx.current_step,
                ctx.total_steps,
                ctx.previous_action,
                ctx.current_action,
                ctx.expected_result,
                ctx.actual_result,
                ctx.verification_status,
                ctx.failure_reason,
                ctx.retry_count,
                ctx.steps_json,
                ctx.completed_steps_json,
                ctx.completed_step_ids_json,
                ctx.failed_step_ids_json,
                ctx.verification_results_json,
                ctx.last_observed_app_state,
                ctx.execution_history_json,
                ctx.start_time,
                ctx.completion_time,
            ),
        )

    def get_task(self, task_id: str) -> Optional[TaskContext]:
        row = self.db.fetch_one("SELECT * FROM task_states WHERE task_id = ?", (task_id,))
        if not row:
            return None
        d = dict(row)
        return TaskContext(
            task_id=d["task_id"],
            user_request=d["user_request"],
            task_goal=d["task_goal"],
            state=d["state"],
            current_app=d.get("current_app") or "",
            current_step=int(d.get("current_step") or 0),
            total_steps=int(d.get("total_steps") or 0),
            previous_action=d.get("previous_action") or "",
            current_action=d.get("current_action") or "",
            expected_result=d.get("expected_result") or "",
            actual_result=d.get("actual_result") or "",
            verification_status=d.get("verification_status") or "",
            failure_reason=d.get("failure_reason") or "",
            retry_count=int(d.get("retry_count") or 0),
            steps_json=d.get("steps_json") or "[]",
            completed_steps_json=d.get("completed_steps_json") or "[]",
            completed_step_ids_json=d.get("completed_step_ids_json") or "[]",
            failed_step_ids_json=d.get("failed_step_ids_json") or "[]",
            verification_results_json=d.get("verification_results_json") or "{}",
            last_observed_app_state=d.get("last_observed_app_state") or "",
            execution_history_json=d.get("execution_history_json") or "[]",
            start_time=d.get("start_time") or "",
            completion_time=d.get("completion_time") or "",
        )

    def get_unfinished_tasks(self) -> List[Dict]:
        rows = self.db.fetch_all(
            "SELECT * FROM task_states WHERE state NOT IN ('COMPLETED', 'FAILED', 'CANCELLED') ORDER BY start_time DESC"
        )
        return [dict(r) for r in rows]

    def cancel_unfinished_task(self, task_id: str, reason: str = "Cancelled by Boss") -> None:
        ctx = self.get_task(task_id)
        if ctx:
            self.transition(ctx, "CANCELLED", failure_reason=reason)

    def get_history(self, limit: int = 30) -> List[Dict]:
        rows = self.db.fetch_all("SELECT * FROM task_states ORDER BY start_time DESC LIMIT ?", (limit,))
        return [dict(r) for r in rows]
