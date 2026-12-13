"""
ai/brain_router.py
ARIA 7.0 PRO MAX — Hybrid Multi-Brain Router (Cloudflare Workers AI + Gemini + Built-in 1GB Brain).
- Infers task_type (general_fast, coding, complex_reasoning, research, roman_urdu, urdu_script, video_script)
  so Cloudflare routes to the right model on the first attempt without redundant calls.
- Environment-aware: avoids silent 1GB+ GGUF auto-downloads on Streamlit Cloud.
"""

import os
import re
import socket
import time
from typing import Dict, List, Optional, Tuple

from ai.local_brain import DEFAULT_LOCAL_BRAIN_ID, get_local_brain
from utils.env_mode import get_runtime_profile

_NET_CACHE: Tuple[float, bool] = (0.0, False)

_URDU_SCRIPT_RE = re.compile(r"[\u0600-\u06FF]")
_ROMAN_URDU_RE = re.compile(
    r"\b(?:kya|kia|kaise|kasy|hai|hy|hain|hn|ho|hoon|main|mein|tum|aap|kar|kr|karo|kro|nahi|nhi|theek|thik|acha|bhai|yaar|boss|samjhao|batao|likho|chahiye|masla|kaam|bnani|banao|shukriya|zaroor|bilkul)\b",
    re.IGNORECASE,
)
_CODING_RE = re.compile(
    r"```|\b(?:python|javascript|typescript|php|laravel|html|css|sql|bash|react|node|api|function|class|def |import |debug|refactor|bug|error|traceback|regex|docker|json|code|coding|streamlit|cloudflare)\b",
    re.IGNORECASE,
)
_VIDEO_RE = re.compile(
    r"\b(?:video|reel|short|shorts|youtube|tiktok|storyboard|voiceover|narration|captions|subtitles|thumbnail)\b",
    re.IGNORECASE,
)
_RESEARCH_RE = re.compile(r"\b(?:research|summarize|summary|latest|trends|report|market|sources)\b", re.IGNORECASE)
_REASONING_RE = re.compile(
    r"\b(?:analyze|architecture|compare|trade-?off|derive|proof|algorithm|optimize|strategy|step[- ]by[- ]step|pros and cons)\b",
    re.IGNORECASE,
)


def is_online_fast(ttl_sec: float = 5.0) -> bool:
    global _NET_CACHE
    now = time.monotonic()
    if now - _NET_CACHE[0] < ttl_sec:
        return _NET_CACHE[1]
    ok = False
    try:
        with socket.create_connection(("1.1.1.1", 53), timeout=1.2):
            ok = True
    except OSError:
        ok = False
    _NET_CACHE = (now, ok)
    return ok


def extract_user_text(contents: List[Dict]) -> str:
    return "\n".join(
        p.get("text", "")
        for c in contents
        for p in (c.get("parts") or [])
        if isinstance(p, dict) and p.get("text")
    )


def infer_task_type(user_text: str, system_prompt: str = "") -> str:
    txt = (user_text or "").strip()
    if _CODING_RE.search(txt):
        return "coding"
    if _VIDEO_RE.search(txt):
        return "video_script"
    if _URDU_SCRIPT_RE.search(txt):
        return "urdu_script"
    if _ROMAN_URDU_RE.search(txt):
        return "roman_urdu"
    if _RESEARCH_RE.search(txt):
        return "research"
    if _REASONING_RE.search(txt) or len(txt) > 500:
        return "complex_reasoning"
    return "general_fast"


class BrainRouter:
    def __init__(self, settings_manager, fallback_manager, secondary_provider, logger=None):
        self.settings = settings_manager
        self.fallback = fallback_manager
        self.secondary = secondary_provider
        self.logger = logger

    def get_mode(self) -> str:
        raw = str(self.settings.get("ai_brain_mode") or "auto").strip().lower()
        if raw in ("auto", "cloudflare", "builtin_1gb", "gemini"):
            return raw
        return "auto"

    def _resolve_api_creds(self) -> Dict[str, str]:
        from ai.mark_lviii_bridge import resolve_mark_lviii_credentials

        creds = resolve_mark_lviii_credentials(self.settings)
        if not creds.get("secondary_llm_url"):
            env_u = os.environ.get("CLOUDFLARE_API_URL", "").strip()
            if env_u:
                creds["secondary_llm_url"] = env_u
        if not creds.get("secondary_llm_key"):
            env_k = os.environ.get("ARIA_API_KEY", "").strip()
            if env_k:
                creds["secondary_llm_key"] = env_k
        return creds

    def has_configured_api(self) -> bool:
        creds = self._resolve_api_creds()
        return bool(creds.get("secondary_llm_url") or creds.get("gemini_api_key"))

    def is_available(self) -> bool:
        mode = self.get_mode()
        if mode == "builtin_1gb":
            return True
        if self.has_configured_api():
            return True
        return mode == "auto" and get_runtime_profile().allow_auto_local_brain_download

    def is_using_local_brain(self) -> bool:
        mode = self.get_mode()
        if mode == "builtin_1gb":
            return True
        if mode == "auto" and not self.has_configured_api():
            return get_runtime_profile().allow_auto_local_brain_download
        return False

    def get_active_backend_label(self) -> str:
        mode = self.get_mode()
        if mode == "builtin_1gb":
            return "BUILT-IN 1GB BRAIN"
        creds = self._resolve_api_creds()
        if mode in ("auto", "cloudflare") and creds.get("secondary_llm_url"):
            return "CLOUDFLARE MULTI-BRAIN"
        if mode in ("auto", "gemini") and creds.get("gemini_api_key"):
            return "GEMINI AI"
        if mode == "auto" and get_runtime_profile().allow_auto_local_brain_download:
            return "BUILT-IN 1GB BRAIN"
        return "CONFIGURE API KEY"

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
        profile = get_runtime_profile()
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

        # 1. Cloudflare Workers AI Multi-Brain (primary in auto/cloudflare)
        if mode in ("auto", "cloudflare") and sec_url and not require_vision:
            try:
                user_text = extract_user_text(contents)
                task_type = infer_task_type(user_text, system_prompt)
                return self.secondary.generate(
                    base_url=sec_url,
                    api_key=sec_key,
                    model_name=sec_model,
                    system_prompt=system_prompt,
                    user_prompt=user_text,
                    temperature=temperature,
                    max_tokens=min(4096, max_output_tokens),
                    task_type=task_type,
                )
            except Exception as exc:
                last_exc = exc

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

        # 3. Built-in 1GB Brain fallback (auto-download only on desktop or if already downloaded)
        if mode == "auto":
            lb = get_local_brain()
            already_cached = lb.find_local_gguf(brain_model) is not None
            if already_cached or profile.allow_auto_local_brain_download:
                user_text = extract_user_text(contents)
                return lb.generate(
                    system_prompt=system_prompt,
                    user_prompt=user_text,
                    model_id=brain_model,
                    temperature=temperature,
                    max_tokens=min(2048, max_output_tokens),
                    auto_download=profile.allow_auto_local_brain_download,
                )

        if last_exc is not None:
            raise last_exc
        raise ValueError("Selected AI mode ke liye Cloudflare URL/API Key ya Gemini API Key configure karein.")
