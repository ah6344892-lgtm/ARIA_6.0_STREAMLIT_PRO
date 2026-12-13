"""
storage/conversation_store.py
Unified conversation store shared across voice and text inputs.
"""

from datetime import datetime
from typing import Dict, List

from utils.logger import redact_secrets


class ConversationStore:
    def __init__(self, db):
        self.db = db

    def add_turn(self, role: str, content: str, source: str = "text") -> None:
        safe = redact_secrets(content)
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.db.execute(
            "INSERT INTO conversations (role, source, content, created_at) VALUES (?, ?, ?, ?)",
            (role, source, safe, ts),
        )

    def get_recent(self, limit: int = 16) -> List[Dict[str, str]]:
        rows = self.db.fetch_all(
            "SELECT role, source, content, created_at FROM conversations ORDER BY id DESC LIMIT ?",
            (limit,),
        )
        return [
            {"role": r["role"], "source": r["source"], "text": r["content"], "created_at": r["created_at"]}
            for r in reversed(rows)
        ]

    def clear(self) -> None:
        self.db.execute("DELETE FROM conversations")
