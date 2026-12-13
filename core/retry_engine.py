"""
core/retry_engine.py
Action-specific intelligent retry rules.
Never blindly repeats failed clicks, file creations, or app launches.
"""

from typing import Tuple

MAX_RETRIES = {
    "switch_window": 2,
    "restore_window": 1,
    "click": 1,
    "double_click": 1,
    "click_ui_element": 1,
    "type_text": 1,
    "open_app": 0,
    "create_file": 0,
    "create_folder": 0,
    "delete_file": 0,
    "open_url": 1,
    "web_search": 1,
}


def should_retry(action_type: str, error_report, current_retry: int) -> Tuple[bool, str]:
    atype = (action_type or "").lower()
    limit = MAX_RETRIES.get(atype, 0)
    if current_retry >= limit:
        return False, f"Retry limit ({limit}) reached for '{atype}'."

    if not error_report.retry_eligible:
        return False, f"Error '{error_report.error_code}' is not retry-eligible."

    if atype in ("click", "double_click", "click_ui_element") and error_report.error_code == "ERR_CLICK_NO_EFFECT":
        return False, "Click may have hit wrong target or UI did not respond; re-observation required instead of blind retry."

    return True, f"Retry {current_retry + 1}/{limit} justified: {error_report.recovery_strategy}"
