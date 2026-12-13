"""
core/undo_manager.py
ARIA 6.0 Pro Undo / Rollback Manager (inspired by Mark-LVIII).
Tracks reversible file creations, renames, moves, copies, and dev_fix backups
so Boss can undo the last file operation safely.
"""

import os
import shutil
import threading
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple


@dataclass
class UndoRecord:
    action_type: str
    description: str
    undo_fn_kind: str
    src_path: str = ""
    dst_path: str = ""
    backup_path: str = ""
    created_at: str = ""


class UndoManager:
    def __init__(self, max_history: int = 40):
        self._lock = threading.Lock()
        self._stack: List[UndoRecord] = []
        self._max = max_history

    def record(
        self,
        action_type: str,
        description: str,
        undo_fn_kind: str,
        src_path: str = "",
        dst_path: str = "",
        backup_path: str = "",
    ) -> None:
        rec = UndoRecord(
            action_type=action_type,
            description=description,
            undo_fn_kind=undo_fn_kind,
            src_path=src_path,
            dst_path=dst_path,
            backup_path=backup_path,
            created_at=datetime.now().strftime("%H:%M:%S"),
        )
        with self._lock:
            self._stack.append(rec)
            if len(self._stack) > self._max:
                self._stack.pop(0)

    def list_history(self, limit: int = 10) -> List[Dict]:
        with self._lock:
            return [
                {
                    "action_type": r.action_type,
                    "description": r.description,
                    "created_at": r.created_at,
                }
                for r in reversed(self._stack[-limit:])
            ]

    def undo_last(self) -> Tuple[bool, str]:
        with self._lock:
            if not self._stack:
                return False, "Undo karne ke liye koi recent reversible action nahi hai."
            rec = self._stack.pop()

        try:
            kind = rec.undo_fn_kind
            if kind == "delete_created":
                if rec.dst_path and os.path.isfile(rec.dst_path):
                    os.remove(rec.dst_path)
                    return True, f"Undone '{rec.action_type}': removed {rec.dst_path}"
                return False, f"File already missing: {rec.dst_path}"

            if kind == "restore_backup":
                if rec.backup_path and os.path.exists(rec.backup_path) and rec.dst_path:
                    shutil.copy2(rec.backup_path, rec.dst_path)
                    return True, f"Undone '{rec.action_type}': restored {rec.dst_path} from backup"
                return False, "Backup file unavailable for restore."

            if kind == "move_back":
                if rec.dst_path and os.path.exists(rec.dst_path) and rec.src_path:
                    os.makedirs(os.path.dirname(rec.src_path) or ".", exist_ok=True)
                    shutil.move(rec.dst_path, rec.src_path)
                    return True, f"Undone '{rec.action_type}': moved back to {rec.src_path}"
                return False, f"Target missing for move_back: {rec.dst_path}"

            return False, f"Unsupported undo kind: {kind}"
        except Exception as exc:
            return False, f"Undo failed: {exc}"
