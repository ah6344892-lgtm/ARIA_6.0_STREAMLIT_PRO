import os
"""
ai/multi_provider.py
Thread-safe OpenAI-Compatible Provider (local llama-server, Ollama, LM Studio, Groq, OpenAI, DeepSeek).
Uses HTTP keep-alive connection pooling and smart local vs. remote timeouts.
"""

import re
from typing import Dict, Optional, Tuple
from urllib.parse import urlparse

import requests
from requests.adapters import HTTPAdapter

_SESSION = requests.Session()
_ADAPTER = HTTPAdapter(pool_connections=4, pool_maxsize=8)
_SESSION.mount("http://", _ADAPTER)
_SESSION.mount("https://", _ADAPTER)

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def _is_local_url(base_url: str) -> bool:
    try:
        host = (urlparse(base_url).hostname or "").lower()
        return host in ("127.0.0.1", "localhost", "::1")
    except Exception:
        return False


class OpenAICompatibleProvider:
    def generate(
        self,
        base_url: str,
        api_key: str,
        model_name: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.25,
        max_tokens: int = 4096,
        timeout_sec: Optional[float] = None,
        extra_payload: Optional[Dict] = None,
    ) -> Tuple[str, str]:
        url = base_url.rstrip("/") + "/chat/completions"
        headers = {"Content-Type": "application/json"}
        if api_key and api_key.strip():
            headers["Authorization"] = f"Bearer {api_key.strip()}"

        env_timeout = float(os.environ.get("ARIA_API_TIMEOUT", "180") or "180")
        effective_timeout = timeout_sec if timeout_sec is not None else (120.0 if _is_local_url(base_url) else env_timeout)

        payload: Dict = {
            "model": model_name,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if extra_payload:
            payload.update(extra_payload)

        try:
            resp = _SESSION.post(url, json=payload, headers=headers, timeout=effective_timeout)
        except requests.exceptions.Timeout:
            if not _is_local_url(base_url) and model_name != "llama-3.3-70b":
                payload["model"] = "llama-3.3-70b"
                resp = _SESSION.post(url, json=payload, headers=headers, timeout=effective_timeout)
                model_name = "llama-3.3-70b"
            else:
                raise
        if resp.status_code != 200:
            raise RuntimeError(f"Provider HTTP {resp.status_code}: {resp.text[:240]}")
        data = resp.json()
        raw_text = (
            data.get("choices", [{}])[0]
            .get("message", {})
            .get("content", "")
        )
        text = _THINK_RE.sub("", str(raw_text or "")).strip()
        if not text:
            raise RuntimeError(f"Provider '{model_name}' returned an empty response.")
        return text, model_name
