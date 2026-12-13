"""
ai/gemini_model_discovery.py
Dynamic Gemini model discovery via official Google Gemini API:
GET https://generativelanguage.googleapis.com/v1beta/models?key=...
Inspects supportedGenerationMethods and caches validated REST & Live models.
"""

import time
from typing import Dict, List, Optional

import requests

from ai.model_health import ModelHealthRecord, ModelHealthRegistry

DEFAULT_PRIORITY_ORDER: List[str] = [
    "gemini-2.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-2.5-pro",
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
    "gemini-1.5-flash",
    "gemini-3.1-flash-live-preview",
    "gemini-2.0-flash-live-001",
]

EXCLUDED_NAME_TOKENS = ("embedding", "aqa", "imagen", "veo", "tts", "lyria", "robotics")


def _compute_priority(model_name: str, custom_priorities: Optional[Dict[str, int]] = None) -> int:
    if custom_priorities and model_name in custom_priorities:
        return int(custom_priorities[model_name])
    for idx, known in enumerate(DEFAULT_PRIORITY_ORDER):
        if model_name == known:
            return (idx + 1) * 10
    for idx, known in sorted(enumerate(DEFAULT_PRIORITY_ORDER), key=lambda x: len(x[1]), reverse=True):
        if model_name.startswith(known):
            return (idx + 1) * 10
    if "flash" in model_name:
        return 120
    if "pro" in model_name:
        return 140
    return 200


class GeminiModelDiscovery:
    def __init__(self, registry: ModelHealthRegistry, cache_ttl_sec: float = 900.0):
        self.registry = registry
        self.cache_ttl_sec = cache_ttl_sec
        self.last_discovery_ts: float = 0.0
        self.last_discovery_error: str = ""
        self.discovered_count: int = 0

    def seed_defaults(
        self,
        preferred_model: str = "",
        custom_priorities: Optional[Dict[str, int]] = None,
        disabled_models: Optional[List[str]] = None,
    ) -> None:
        disabled = set(disabled_models or [])
        seed_list = list(DEFAULT_PRIORITY_ORDER)
        if preferred_model and preferred_model not in seed_list:
            seed_list.insert(0, preferred_model)

        for name in seed_list:
            is_live = "live" in name.lower()
            prio = 5 if (preferred_model and name == preferred_model) else _compute_priority(name, custom_priorities)
            self.registry.upsert_model(
                ModelHealthRecord(
                    model_name=name,
                    display_name=name,
                    supports_rest=not is_live,
                    supports_vision=True,
                    supports_tools=True,
                    supports_live=is_live,
                    priority=prio,
                    enabled=(name not in disabled),
                )
            )

    def discover(
        self,
        api_key: str,
        force: bool = False,
        preferred_model: str = "",
        custom_priorities: Optional[Dict[str, int]] = None,
        disabled_models: Optional[List[str]] = None,
    ) -> List[ModelHealthRecord]:
        now = time.monotonic()
        if not force and self.last_discovery_ts > 0 and (now - self.last_discovery_ts) < self.cache_ttl_sec:
            return self.registry.get_ordered_candidates(mode="rest")

        key = (api_key or "").strip()
        if not key:
            self.seed_defaults(preferred_model, custom_priorities, disabled_models)
            self.last_discovery_error = "API key missing; using default model seed."
            return self.registry.get_ordered_candidates(mode="rest")

        url = f"https://generativelanguage.googleapis.com/v1beta/models?key={key}"
        disabled = set(disabled_models or [])
        found: List[ModelHealthRecord] = []

        try:
            resp = requests.get(url, timeout=15)
            if resp.status_code != 200:
                self.last_discovery_error = f"Discovery HTTP {resp.status_code}"
                self.seed_defaults(preferred_model, custom_priorities, disabled_models)
                return self.registry.get_ordered_candidates(mode="rest")

            models = resp.json().get("models", [])
            for m in models:
                raw_name = str(m.get("name", ""))
                short_name = raw_name.replace("models/", "").strip()
                if not short_name or "gemini" not in short_name.lower():
                    continue
                if any(tok in short_name.lower() for tok in EXCLUDED_NAME_TOKENS):
                    continue

                methods = set(m.get("supportedGenerationMethods") or [])
                supports_rest = "generateContent" in methods
                supports_live = "bidiGenerateContent" in methods
                if not supports_rest and not supports_live:
                    continue

                prio = (
                    5
                    if (preferred_model and short_name == preferred_model)
                    else _compute_priority(short_name, custom_priorities)
                )
                rec = ModelHealthRecord(
                    model_name=short_name,
                    display_name=str(m.get("displayName") or short_name),
                    supports_rest=supports_rest,
                    supports_vision=True,
                    supports_tools=True,
                    supports_live=supports_live,
                    priority=prio,
                    enabled=(short_name not in disabled),
                )
                self.registry.upsert_model(rec)
                found.append(rec)

            self.last_discovery_ts = now
            self.last_discovery_error = ""
            self.discovered_count = len(found)
        except Exception as exc:
            self.last_discovery_error = f"Discovery error: {str(exc)[:120]}"
            self.seed_defaults(preferred_model, custom_priorities, disabled_models)

        return self.registry.get_ordered_candidates(mode="rest")
