"""
storage/settings_manager.py
Persistent settings with Windows DPAPI encryption and safe migration from v1/v2/v3/v4/v5.
"""

import base64
import json
import os
import platform
import sqlite3
from typing import Any, Dict

DEFAULT_SETTINGS: Dict[str, Any] = {
    "ai_brain_mode": "auto",
    "local_brain_model": "qwen2.5-1.5b",
    "secondary_llm_url": os.environ.get("CLOUDFLARE_API_URL", ""),
    "secondary_llm_model": "auto",
    "secondary_llm_key": "",
    "gemini_api_key": "",
    "gemini_model": "gemini-2.5-flash",
    "gemini_model_priorities": {},
    "gemini_disabled_models": [],
    "gemini_live_enabled": False,
    "gemini_live_model": "gemini-3.1-flash-live-preview",
    "elevenlabs_api_key": "",
    "elevenlabs_voice_id": "cgSgspJ2msm6clMCkdW9",
    "tts_provider": "auto",
    "piper_binary_path": "",
    "piper_model_path": "",
    "speech_provider": "auto",
    "faster_whisper_model": "tiny",
    "faster_whisper_allow_download": False,
    "microphone_enabled": True,
    "voice_output_enabled": True,
    "wake_word_enabled": True,
    "wake_word": "aria",
    "continuous_conversation": False,
    "push_to_talk": False,
    "voice_speed": 1.0,
    "voice_volume": 0.9,
    "mic_device_index": None,
    "live_vision_enabled": True,
    "screen_interval_sec": 3.0,
    "screen_quality": 75,
    "overlay_enabled": True,
    "privacy_mode": False,
    "safe_mode": False,
    "confirm_medium_risk": False,
    "confirm_high_risk": True,
    "emergency_shortcut": "ctrl+shift+escape",
    "default_language": "roman_urdu",
    "memory_enabled": True,
    "task_max_duration_sec": 1800,
    "task_max_steps": 25,
    "task_max_recovery_attempts": 3,
    "task_max_consecutive_model_failures": 3,
    "task_max_api_requests": 40,
    "n8n_enabled": False,
    "n8n_base_url": "http://localhost:5678",
    "n8n_api_key": "",
    "n8n_allowed_workflows": [],
    "video_output_dir": "data/videos",
    "video_quality_preset": "balanced",
    "aria_env_mode": "auto",
    "video_default_resolution": "1920x1080",
    "video_default_fps": 30,
    "video_tts_voice": "auto",
    "pexels_api_key": "",
    "youtube_client_secrets_path": "",
}

_SECRET_KEYS = {"gemini_api_key", "secondary_llm_key", "elevenlabs_api_key", "n8n_api_key", "pexels_api_key"}


def _dpapi_encrypt(plain: str) -> str:
    if not plain:
        return ""
    raw = plain.encode("utf-8")
    if platform.system() == "Windows":
        try:
            import ctypes
            from ctypes import wintypes

            class DATA_BLOB(ctypes.Structure):
                _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]

            in_blob = DATA_BLOB(len(raw), ctypes.cast(ctypes.create_string_buffer(raw), ctypes.POINTER(ctypes.c_char)))
            out_blob = DATA_BLOB()
            if ctypes.windll.crypt32.CryptProtectData(
                ctypes.byref(in_blob), "ARIA_V6", None, None, None, 0, ctypes.byref(out_blob)
            ):
                buf = ctypes.string_at(out_blob.pbData, out_blob.cbData)
                ctypes.windll.kernel32.LocalFree(out_blob.pbData)
                return "dpapi:" + base64.b64encode(buf).decode("ascii")
        except Exception:
            pass
    return "b64:" + base64.b64encode(raw).decode("ascii")


def _dpapi_decrypt(cipher: str) -> str:
    if not cipher:
        return ""
    if cipher.startswith("dpapi:") and platform.system() == "Windows":
        try:
            import ctypes
            from ctypes import wintypes

            class DATA_BLOB(ctypes.Structure):
                _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]

            raw = base64.b64decode(cipher[6:])
            in_blob = DATA_BLOB(len(raw), ctypes.cast(ctypes.create_string_buffer(raw), ctypes.POINTER(ctypes.c_char)))
            out_blob = DATA_BLOB()
            if ctypes.windll.crypt32.CryptUnprotectData(
                ctypes.byref(in_blob), None, None, None, None, 0, ctypes.byref(out_blob)
            ):
                buf = ctypes.string_at(out_blob.pbData, out_blob.cbData)
                ctypes.windll.kernel32.LocalFree(out_blob.pbData)
                return buf.decode("utf-8")
        except Exception:
            return ""
    if cipher.startswith("b64:"):
        try:
            return base64.b64decode(cipher[4:]).decode("utf-8")
        except Exception:
            return ""
    return cipher


class SettingsManager:
    def __init__(
        self,
        db,
        legacy_config_path: str = "config.json",
        legacy_v5_db: str = "../ARIA_5.0/data/aria_5.db",
        legacy_v4_db: str = "../laptop_ai_agent_v4/data/aria_v4.db",
        legacy_v3_db: str = "data/aria_v3.db",
        legacy_v2_db: str = "../laptop_ai_agent/data/aria.db",
    ):
        self.db = db
        self.legacy_config_path = legacy_config_path
        self.legacy_v5_db = legacy_v5_db
        self.legacy_v4_db = legacy_v4_db
        self.legacy_v3_db = legacy_v3_db
        self.legacy_v2_db = legacy_v2_db
        self._cache: Dict[str, Any] = dict(DEFAULT_SETTINGS)
        self.load()

    def _migrate_sqlite_settings(self, db_path: str) -> None:
        if not db_path or not os.path.exists(db_path):
            return
        try:
            old_conn = sqlite3.connect(db_path)
            old_conn.row_factory = sqlite3.Row
            for r in old_conn.execute("SELECT key, value FROM settings").fetchall():
                k, v = r["key"], r["value"]
                val = _dpapi_decrypt(v) if k in _SECRET_KEYS else json.loads(v)
                if val not in (None, ""):
                    self.set(k, val)
            old_conn.close()
        except Exception:
            pass

    def load(self) -> Dict[str, Any]:
        rows = self.db.fetch_all("SELECT key, value FROM settings")
        for row in rows:
            k, v = row["key"], row["value"]
            if k in _SECRET_KEYS:
                self._cache[k] = _dpapi_decrypt(v)
            else:
                try:
                    self._cache[k] = json.loads(v)
                except Exception:
                    self._cache[k] = v

        # Safe migration from v5, v4, v3, or v2 DB if v6 has no Gemini key yet
        for legacy_path in (
            self.legacy_v5_db,
            "data/aria_5.db",
            self.legacy_v4_db,
            "data/aria_v4.db",
            self.legacy_v3_db,
            self.legacy_v2_db,
        ):
            if not self._cache.get("gemini_api_key"):
                self._migrate_sqlite_settings(legacy_path)

        # Safe migration from v1 config.json
        if not self._cache.get("gemini_api_key") and self.legacy_config_path and os.path.exists(self.legacy_config_path):
            try:
                with open(self.legacy_config_path, "r", encoding="utf-8") as f:
                    old = json.load(f)
                if old.get("gemini_key"):
                    self.set("gemini_api_key", old["gemini_key"])
                if old.get("eleven_key"):
                    self.set("elevenlabs_api_key", old["eleven_key"])
                if old.get("eleven_voice_id"):
                    self.set("elevenlabs_voice_id", old["eleven_voice_id"])
            except Exception:
                pass
        try:
            from ai.mark_lviii_bridge import hydrate_settings_from_mark_lviii
            hydrate_settings_from_mark_lviii(self._cache)
        except Exception:
            pass
        return dict(self._cache)

    def get(self, key: str, default: Any = None) -> Any:
        return self._cache.get(key, default)

    def get_all(self) -> Dict[str, Any]:
        return dict(self._cache)

    def set(self, key: str, value: Any) -> None:
        self._cache[key] = value
        stored = _dpapi_encrypt(str(value)) if key in _SECRET_KEYS else json.dumps(value)
        self.db.execute("INSERT OR REPLACE INTO settings (key, value) VALUES (?, ?)", (key, stored))
        try:
            from ai.mark_lviii_bridge import clear_credential_cache
            clear_credential_cache()
        except Exception:
            pass

    def update_many(self, updates: Dict[str, Any]) -> None:
        for k, v in updates.items():
            self.set(k, v)
