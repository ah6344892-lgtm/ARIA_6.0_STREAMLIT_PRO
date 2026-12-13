"""
ai/fallback_manager.py
Intelligent Gemini Model Fallback Ladder with Fallback History (PART 5).
"""

import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from ai.gemini_model_discovery import GeminiModelDiscovery
from ai.gemini_rest_manager import GeminiRestError, GeminiRestManager
from ai.model_health import ModelHealthRegistry


class FallbackManager:
    def __init__(
        self,
        registry: ModelHealthRegistry,
        discovery: GeminiModelDiscovery,
        rest_manager: GeminiRestManager,
        logger=None,
    ):
        self.registry = registry
        self.discovery = discovery
        self.rest = rest_manager
        self.logger = logger
        self.fallback_history: List[Dict[str, str]] = []
        self.last_fallback_status: str = "Primary OK"

    def _record_fallback(self, failed_model: str, category: str, status_code: Optional[int], next_model: str) -> None:
        entry = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "failed_model": failed_model,
            "category": category,
            "status_code": str(status_code or ""),
            "next_model": next_model,
        }
        self.fallback_history.append(entry)
        if len(self.fallback_history) > 50:
            self.fallback_history.pop(0)
        self.last_fallback_status = f"{failed_model} ({category}) -> {next_model or 'NONE'}"

    def generate_with_fallback(
        self,
        api_key: str,
        system_prompt: str,
        contents: List[Dict],
        preferred_model: str = "",
        require_vision: bool = False,
        custom_priorities: Optional[Dict[str, int]] = None,
        disabled_models: Optional[List[str]] = None,
        max_attempts: int = 5,
        temperature: float = 0.35,
        response_mime_type: Optional[str] = "application/json",
        max_output_tokens: int = 8192,
    ) -> Tuple[str, str]:
        candidates = self.discovery.discover(
            api_key=api_key,
            force=False,
            preferred_model=preferred_model,
            custom_priorities=custom_priorities,
            disabled_models=disabled_models,
        )
        if require_vision:
            candidates = self.registry.get_ordered_candidates(mode="rest", require_vision=True)

        if not candidates:
            raise RuntimeError(
                "Boss, abhi koi healthy Gemini REST model available nahi (sab cooldown ya disabled hain). "
                "Model Health tab check karein."
            )

        errors_seen: List[str] = []
        attempts = 0
        for idx, rec in enumerate(candidates):
            if attempts >= max_attempts:
                break
            model_name = rec.model_name
            next_model = candidates[idx + 1].model_name if (idx + 1) < len(candidates) else ""

            for same_try in range(2):
                attempts += 1
                try:
                    raw_text, latency_ms = self.rest.generate_content(
                        api_key=api_key,
                        model_name=model_name,
                        system_prompt=system_prompt,
                        contents=contents,
                        temperature=temperature,
                        response_mime_type=response_mime_type,
                        max_output_tokens=max_output_tokens,
                    )
                    self.registry.record_success(model_name, latency_ms, mode="rest")
                    if idx == 0:
                        self.last_fallback_status = f"Healthy ({model_name})"
                    return raw_text, model_name
                except GeminiRestError as err:
                    info = err.info
                    self.registry.record_failure(model_name, info)
                    errors_seen.append(f"{model_name}: {info.category} ({info.status_code})")
                    self._record_fallback(model_name, info.category, info.status_code, next_model)
                    if self.logger:
                        self.logger.warning(f"Gemini [{model_name}] failed: {info.message}")

                    if info.stop_all:
                        raise RuntimeError(info.message)

                    if info.retry_same_model and same_try == 0:
                        time.sleep(0.8 * (2 ** same_try))
                        continue
                    break

        raise RuntimeError(
            "Boss, sab available Gemini models fail ho gaye: " + "; ".join(errors_seen[:4])
        )
