"""
core/task_budget.py
Configurable Task Budgets for Long-Running Autonomous Work (PART 16).
"""

import time
from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class TaskBudget:
    max_duration_sec: float = 1800.0
    max_steps: int = 25
    max_recovery_attempts: int = 3
    max_consecutive_model_failures: int = 5
    max_api_requests: int = 40
    start_ts: float = field(default_factory=time.monotonic)
    api_requests_used: int = 0
    recovery_attempts_used: int = 0
    consecutive_model_failures: int = 0

    def check(self, current_step_count: int) -> Tuple[bool, str]:
        elapsed = time.monotonic() - self.start_ts
        if elapsed > self.max_duration_sec:
            return False, f"Task duration budget ({int(self.max_duration_sec)}s) reached."
        if current_step_count > self.max_steps:
            return False, f"Task step budget ({self.max_steps} steps) reached."
        if self.recovery_attempts_used > self.max_recovery_attempts:
            return False, f"Recovery attempt budget ({self.max_recovery_attempts}) reached."
        if self.consecutive_model_failures >= self.max_consecutive_model_failures:
            return False, f"Consecutive AI model failure budget ({self.max_consecutive_model_failures}) reached."
        if self.api_requests_used >= self.max_api_requests:
            return False, f"API request budget ({self.max_api_requests}) reached."
        return True, "OK"
