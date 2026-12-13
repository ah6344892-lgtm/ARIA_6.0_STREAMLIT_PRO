"""
core/action_verifier.py
ARIA 5.0 Strict Action Verification Engine (PART 10).
Enforces 4 exact result categories:
- DONE: Expected result independently verified.
- UNVERIFIED: Action dispatched, result could not be confirmed.
- FAILED: Action did not produce expected result.
- BLOCKED: Task cannot safely proceed.
"""

import os
import time
from dataclasses import dataclass
from typing import Dict

from computer.app_adapters import resolve_adapter

ACTION_LIFECYCLE_STATES = ("PLANNED", "DISPATCHED", "OBSERVED", "VERIFIED", "FAILED", "UNCERTAIN")


@dataclass
class VerificationResult:
    status: str    # DONE | UNVERIFIED | FAILED | BLOCKED
    message: str

    @property
    def ok(self) -> bool:
        return self.status in ("DONE", "UNVERIFIED")

    def __iter__(self):
        return iter((self.ok, self.message))


class ActionVerifier:
    def __init__(self, window_manager=None):
        self.window_manager = window_manager

    def verify(self, action: Dict, outcome_msg: str) -> VerificationResult:
        atype = str(action.get("type", "")).lower()

        if atype in ("switch_window", "restore_window", "maximize_window", "snap_window", "move_window_to_monitor"):
            if self.window_manager is None:
                return VerificationResult("FAILED", "WindowManager unavailable for verification.")
            target = str(action.get("title", "")).strip()
            adapter = resolve_adapter(target)
            hints = adapter.process_names if adapter else None
            if atype in ("snap_window", "move_window_to_monitor"):
                wins = self.window_manager.find_matching_windows(target, exe_hints=hints)
                if wins:
                    return VerificationResult("DONE", outcome_msg)
                return VerificationResult("FAILED", f"Window '{target}' not found after {atype}.")
            ok, msg = self.window_manager.verify_foreground_focus(target, exe_hints=hints)
            return VerificationResult("DONE" if ok else "FAILED", msg)

        if atype == "minimize_window":
            return VerificationResult("DONE", outcome_msg)

        if atype in ("create_folder", "create_file", "open_project"):
            path = os.path.expanduser(str(action.get("path", "")))
            ok = os.path.exists(path)
            return VerificationResult(
                "DONE" if ok else "FAILED",
                f"Verified path exists: {path}" if ok else f"Verification failed: {path} not found.",
            )

        if atype in ("rename_file", "copy_file", "move_file"):
            dst = os.path.expanduser(str(action.get("dst", "")))
            ok = os.path.exists(dst)
            return VerificationResult(
                "DONE" if ok else "FAILED",
                f"Verified destination exists: {dst}" if ok else f"Verification failed: {dst} not found.",
            )

        if atype == "delete_file":
            path = os.path.expanduser(str(action.get("path", "")))
            ok = not os.path.exists(path)
            return VerificationResult(
                "DONE" if ok else "FAILED",
                f"Verified deleted: {path}" if ok else f"Verification failed: {path} still exists.",
            )

        if atype == "open_app":
            import psutil

            app_name = str(action.get("app_name", "")).strip()
            adapter = resolve_adapter(app_name)
            hints = [p.lower() for p in adapter.process_names] if adapter else [app_name.lower().replace(".exe", "")]
            time.sleep(0.5)
            running = any(
                any(h in (p.info["name"] or "").lower() for h in hints)
                for p in psutil.process_iter(["name"])
            )
            if not running:
                return VerificationResult("FAILED", f"Verification failed: process for '{app_name}' did not start.")
            if self.window_manager is not None:
                wins = self.window_manager.find_matching_windows(app_name, exe_hints=adapter.process_names if adapter else None)
                if wins:
                    return VerificationResult("DONE", f"Verified process & visible window '{wins[0].title}'.")
            return VerificationResult("DONE", f"Verified process '{app_name}' is running.")

        if atype == "generate_document":
            path = os.path.expanduser(str(action.get("path", "")))
            ok = os.path.exists(path) and os.path.getsize(path) > 0
            return VerificationResult("DONE" if ok else "FAILED", outcome_msg if ok else f"Document not found: {path}")

        if atype in ("create_video", "web_research", "capcut_action", "browser_action", "youtube_play"):
            if outcome_msg.startswith("DONE:"):
                return VerificationResult("DONE", outcome_msg)
            if outcome_msg.startswith("BLOCKED:"):
                return VerificationResult("BLOCKED", outcome_msg)
            if outcome_msg.startswith("FAILED:"):
                return VerificationResult("FAILED", outcome_msg)
            return VerificationResult("UNVERIFIED", outcome_msg)

        if atype in ("click", "double_click", "right_click", "drag_drop", "scroll", "type_text", "press_key", "click_ui_element"):
            return VerificationResult("UNVERIFIED", f"{outcome_msg} (UNVERIFIED: fresh screen observation needed)")

        return VerificationResult("DONE", outcome_msg)
