"""
ai/brain_router.py
Hybrid Cloud + Built-in 1GB Brain Router for ARIA 6.0 Pro Streamlit Studio.
- "auto": Uses Cloudflare Workers AI (72B + 32B Coder) if API Key is set, else Gemini, else Built-in 1GB Brain.
- "cloudflare": Uses Cloudflare Workers AI API directly.
- "builtin_1gb": Uses self-downloading ~1 GB Qwen2.5-1.5B-Instruct brain on the server.
- "gemini": Uses Google Gemini API directly.
"""

import os
from typing import Dict, List, Optional, Tuple

from ai.local_brain import DEFAULT_LOCAL_BRAIN_ID, get_local_brain


def extract_user_text(contents: List[Dict]) -> str:
    return "\n".join(
        p.get("text", "")
        for c in contents
        for p in (c.get("parts") or [])
        if isinstance(p, dict) and p.get("text")
    )


class BrainRouter:
    def __init__(self, settings_manager, fallback_manager, secondary_provider, logger=None):
        self.settings = settings_manager
        self.fallback = fallback_manager
        self.secondary = secondary_provider
        self.logger = logger
        self.last_cloud_error = ""

    def get_mode(self) -> str:
        raw = str(self.settings.get("ai_brain_mode") or "auto").strip().lower()
        if raw in ("auto", "cloudflare", "builtin_1gb", "gemini"):
            return raw
        return "auto"

    def _resolve_api_creds(self) -> Dict[str, str]:
        from ai.mark_lviii_bridge import resolve_mark_lviii_credentials

        creds = resolve_mark_lviii_credentials(self.settings)
        if not creds.get("secondary_llm_key"):
            env_k = os.environ.get("ARIA_API_KEY", "").strip()
            if env_k:
                creds["secondary_llm_key"] = env_k
        return creds

    def has_configured_api(self) -> bool:
        creds = self._resolve_api_creds()
        return bool(
            (creds.get("secondary_llm_url") and creds.get("secondary_llm_key"))
            or creds.get("gemini_api_key")
        )

    def is_available(self) -> bool:
        mode = self.get_mode()
        if mode == "builtin_1gb":
            return True
        if self.has_configured_api():
            return True
        return mode == "auto"

    def is_using_local_brain(self) -> bool:
        mode = self.get_mode()
        if mode == "builtin_1gb":
            return True
        if mode == "auto" and not self.has_configured_api():
            return True
        return False

    def get_active_backend_label(self) -> str:
        mode = self.get_mode()
        if mode == "builtin_1gb":
            return "BUILT-IN 1GB BRAIN"
        creds = self._resolve_api_creds()
        if mode in ("auto", "cloudflare") and creds.get("secondary_llm_url") and creds.get("secondary_llm_key"):
            return "CLOUDFLARE 72B+32B"
        if mode in ("auto", "gemini") and creds.get("gemini_api_key"):
            return "GEMINI AI"
        if mode == "auto":
            return "BUILT-IN 1GB BRAIN"
        return "NO API KEY"

    def generate(
        self,
        system_prompt: str,
        contents: List[Dict],
        require_vision: bool = False,
        temperature: float = 0.35,
        response_mime_type: Optional[str] = "application/json",
        max_output_tokens: int = 4096,
    ) -> Tuple[str, str]:
        mode = self.get_mode()
        brain_model = str(self.settings.get("local_brain_model") or DEFAULT_LOCAL_BRAIN_ID).strip()

        if mode == "builtin_1gb":
            user_text = extract_user_text(contents)
            return get_local_brain().generate(
                system_prompt=system_prompt,
                user_prompt=user_text,
                model_id=brain_model,
                temperature=temperature,
                max_tokens=min(2048, max_output_tokens),
                auto_download=True,
            )

        creds = self._resolve_api_creds()
        sec_url = creds.get("secondary_llm_url", "").strip()
        sec_model = (creds.get("secondary_llm_model") or "auto").strip()
        sec_key = creds.get("secondary_llm_key", "").strip()
        api_key = creds.get("gemini_api_key", "").strip()
        last_exc: Optional[Exception] = None

        self.last_cloud_error = ""
        # 1. Cloudflare Workers AI (72B Roman Urdu + 32B Coder)
        if mode in ("auto", "cloudflare") and sec_url and sec_key:
            try:
                user_text = extract_user_text(contents)
                return self.secondary.generate(
                    base_url=sec_url,
                    api_key=sec_key,
                    model_name=sec_model,
                    system_prompt=system_prompt,
                    user_prompt=user_text,
                    temperature=temperature,
                    max_tokens=min(4096, max_output_tokens),
                )
            except Exception as exc:
                last_exc = exc
                self.last_cloud_error = str(exc)[:180]

        # 2. Gemini API
        if mode in ("auto", "gemini") and api_key:
            try:
                return self.fallback.generate_with_fallback(
                    api_key=api_key,
                    system_prompt=system_prompt,
                    contents=contents,
                    preferred_model=(self.settings.get("gemini_model") or "").strip(),
                    require_vision=require_vision,
                    temperature=temperature,
                    response_mime_type=response_mime_type,
                    max_output_tokens=max_output_tokens,
                )
            except Exception as exc:
                last_exc = exc

        # 3. Built-in 1GB Self-Downloading Brain fallback in auto mode
        if mode == "auto":
            user_text = extract_user_text(contents)
            return get_local_brain().generate(
                system_prompt=system_prompt,
                user_prompt=user_text,
                model_id=brain_model,
                temperature=temperature,
                max_tokens=min(2048, max_output_tokens),
                auto_download=True,
            )

        if last_exc is not None:
            raise last_exc
        raise ValueError("Selected AI mode ke liye API Key configure nahi hai.")
