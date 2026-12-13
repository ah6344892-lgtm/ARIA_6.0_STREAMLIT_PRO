"""
ai/gemini_client.py
Unified AI Brain Client Facade.
Delegates routing to BrainRouter (decoupling Local Brain from optional Cloud APIs)
while preserving full backward compatibility with Gemini Discovery, Health Registry,
REST Fallback Ladder, Codex Code Generation, and Live API readiness checking.
"""

from typing import Dict, List, Optional, Tuple

from ai.brain_router import BrainRouter
from ai.fallback_manager import FallbackManager
from ai.gemini_live_manager import GeminiLiveManager
from ai.gemini_model_discovery import GeminiModelDiscovery
from ai.gemini_rest_manager import GeminiRestManager
from ai.model_health import ModelHealthRegistry
from ai.multi_provider import OpenAICompatibleProvider


class GeminiClient:
    def __init__(self, settings_manager, logger=None):
        self.settings = settings_manager
        self.logger = logger
        self.registry = ModelHealthRegistry()
        self.discovery = GeminiModelDiscovery(self.registry)
        self.rest_manager = GeminiRestManager()
        self.live_manager = GeminiLiveManager(self.registry, logger=logger)
        self.fallback = FallbackManager(self.registry, self.discovery, self.rest_manager, logger=logger)
        self.secondary = OpenAICompatibleProvider()
        self.router = BrainRouter(
            settings_manager=settings_manager,
            fallback_manager=self.fallback,
            secondary_provider=self.secondary,
            logger=logger,
        )

        # Seed defaults immediately so Model Health tab is populated offline too
        self.discovery.seed_defaults(
            preferred_model=(self.settings.get("gemini_model") or "").strip(),
            custom_priorities=self.settings.get("gemini_model_priorities") or {},
            disabled_models=self.settings.get("gemini_disabled_models") or [],
        )

    def update_api_key(self, api_key: str) -> None:
        clean = (api_key or "").strip()
        try:
            if isinstance(self.settings, dict):
                self.settings["gemini_api_key"] = clean
            elif hasattr(self.settings, "set"):
                self.settings.set("gemini_api_key", clean)
        except Exception:
            pass

    def has_api_key(self) -> bool:
        return self.router.is_available()

    def is_using_local_brain(self) -> bool:
        return self.router.is_using_local_brain()

    def get_active_backend_label(self) -> str:
        return self.router.get_active_backend_label()

    def refresh_models(self, force: bool = True) -> List[Dict]:
        if self.router.get_mode() == "local_brain":
            return self.registry.get_dashboard_snapshot()
        api_key = self.router._resolve_api_creds().get("gemini_api_key", "")
        self.discovery.discover(
            api_key=api_key,
            force=force,
            preferred_model=(self.settings.get("gemini_model") or "").strip(),
            custom_priorities=self.settings.get("gemini_model_priorities") or {},
            disabled_models=self.settings.get("gemini_disabled_models") or [],
        )
        return self.registry.get_dashboard_snapshot()

    def generate(
        self,
        system_prompt: str,
        contents: List[Dict],
        require_vision: bool = False,
        temperature: float = 0.35,
        response_mime_type: Optional[str] = "application/json",
        max_output_tokens: int = 8192,
    ) -> Tuple[str, str]:
        return self.router.generate(
            system_prompt=system_prompt,
            contents=contents,
            require_vision=require_vision,
            temperature=temperature,
            response_mime_type=response_mime_type,
            max_output_tokens=max_output_tokens,
        )

    def generate_code(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.22,
        max_output_tokens: int = 8192,
    ) -> Tuple[str, str]:
        """Dedicated Codex-style plain-text / Python code generation endpoint."""
        return self.generate(
            system_prompt=system_prompt,
            contents=[{"role": "user", "parts": [{"text": user_prompt}]}],
            require_vision=False,
            temperature=temperature,
            response_mime_type="text/plain",
            max_output_tokens=max_output_tokens,
        )
