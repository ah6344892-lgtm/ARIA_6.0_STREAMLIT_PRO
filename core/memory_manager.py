"""
core/memory_manager.py
SQLite-backed long-term memory for user preferences, project folders,
task summaries, and instructions. Never stores API keys or passwords.
"""

from datetime import datetime
from typing import Dict, List

from utils.logger import redact_secrets


class MemoryManager:
    def __init__(self, db):
        self.db = db

    def remember(self, key: str, value: str, category: str = "preference") -> str:
        clean_k = key.strip().lower().replace(" ", "_")
        clean_v = redact_secrets(value.strip())
        if any(w in clean_k for w in ("password", "secret", "api_key", "token")):
            return "Skipped storing sensitive secret in memory."
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.db.execute(
            """
            INSERT INTO memories (category, key, value, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET
                category = excluded.category,
                value = excluded.value,
                updated_at = excluded.updated_at
            """,
            (category, clean_k, clean_v, ts),
        )
        return f"Remembered '{clean_k}'."

    def forget(self, key: str) -> str:
        clean_k = key.strip().lower().replace(" ", "_")
        self.db.execute("DELETE FROM memories WHERE key = ?", (clean_k,))
        return f"Forgot '{clean_k}'."

    def search(self, query: str, limit: int = 8) -> List[Dict]:
        q = f"%{query.strip().lower()}%"
        rows = self.db.fetch_all(
            "SELECT category, key, value, updated_at FROM memories WHERE LOWER(key) LIKE ? OR LOWER(value) LIKE ? ORDER BY updated_at DESC LIMIT ?",
            (q, q, limit),
        )
        return [dict(r) for r in rows]

    def get_all(self) -> List[Dict]:
        rows = self.db.fetch_all("SELECT id, category, key, value, updated_at FROM memories ORDER BY updated_at DESC")
        return [dict(r) for r in rows]

    def get_context_summary(self, limit: int = 10) -> str:
        rows = self.db.fetch_all(
            "SELECT category, key, value FROM memories ORDER BY updated_at DESC LIMIT ?",
            (limit,),
        )
        if not rows:
            return "No saved long-term memories yet."
        return "\n".join(f"- [{r['category']}] {r['key']}: {r['value']}" for r in rows)
