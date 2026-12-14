"""
ai/multi_provider.py
Thread-safe OpenAI-Compatible Provider (Cloudflare Workers AI, local llama-server, Ollama, Groq, OpenAI).
Uses HTTP keep-alive connection pooling, smart local vs. remote timeouts, and instant quota-stop handling.
"""

import json
import os
import random
import re
import time
from typing import Dict, Optional, Tuple
from urllib.parse import urlparse

import requests
from requests.adapters import HTTPAdapter

_SESSION = requests.Session()
_ADAPTER = HTTPAdapter(pool_connections=16, pool_maxsize=32)
_SESSION.mount("http://", _ADAPTER)
_SESSION.mount("https://", _ADAPTER)

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def _build_chat_url(base_url: str) -> str:
    clean = (base_url or "").strip().rstrip("/")
    if clean.endswith("/chat/completions"):
        return clean
    if clean.endswith("/v1"):
        return clean + "/chat/completions"
    return clean + "/v1/chat/completions"


def _is_local_url(base_url: str) -> bool:
    try:
        host = (urlparse(base_url).hostname or "").lower()
        return host in ("127.0.0.1", "localhost", "::1")
    except Exception:
        return False


def _is_quota_exhausted(status_code: int, body_text: str) -> bool:
    low = (body_text or "").lower()
    return (
        "neuron_quota_exceeded" in low
        or "4006" in low
        or "daily free allocation" in low
        or (status_code == 429 and "quota" in low)
    )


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
        url = _build_chat_url(base_url)
        headers = {"Content-Type": "application/json"}
        if api_key and api_key.strip():
            headers["Authorization"] = f"Bearer {api_key.strip()}"

        env_timeout = float(os.environ.get("ARIA_API_TIMEOUT", "180") or "180")
        effective_timeout = timeout_sec if timeout_sec is not None else (120.0 if _is_local_url(base_url) else env_timeout)

        eff_max_tokens = min(max_tokens, 2048) if "openrouter.ai" in url.lower() else max_tokens
        eff_user = user_prompt[:9000] if _is_local_url(base_url) and len(user_prompt) > 9000 else user_prompt
        payload: Dict = {
            "model": model_name,
            "temperature": temperature,
            "max_tokens": eff_max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": eff_user},
            ],
        }
        if extra_payload:
            payload.update(extra_payload)

        resp = None
        last_exc = None
        for attempt in range(3):
            try:
                resp = _SESSION.post(url, json=payload, headers=headers, timeout=effective_timeout)
                if resp.status_code == 200:
                    break
                if resp.status_code == 402 and attempt < 2:
                    m_afford = re.search(r"can only afford\s+(\d+)", resp.text or "", re.IGNORECASE)
                    if m_afford:
                        afforded = int(m_afford.group(1))
                        payload["max_tokens"] = max(256, afforded - 128)
                    else:
                        payload["max_tokens"] = max(256, int(payload.get("max_tokens", 2048) // 2))
                    continue
                if _is_quota_exhausted(resp.status_code, resp.text):
                    break
                if resp.status_code in (429, 502, 503, 504) and attempt < 2 and not _is_local_url(base_url):
                    if payload.get("model") not in ("auto", "llama-3.3-70b"):
                        payload["model"] = "llama-3.3-70b"
                        model_name = "llama-3.3-70b"
                    time.sleep(0.4 * (2 ** attempt) + random.random() * 0.4)
                    continue
                break
            except requests.exceptions.Timeout as exc:
                last_exc = exc
                if not _is_local_url(base_url) and attempt < 2:
                    if payload.get("model") not in ("auto", "llama-3.3-70b"):
                        payload["model"] = "llama-3.3-70b"
                        model_name = "llama-3.3-70b"
                    continue
                raise

        if resp is None:
            raise RuntimeError(f"Provider request failed: {last_exc}")
        if resp.status_code != 200:
            raise RuntimeError(f"Provider HTTP {resp.status_code}: {resp.text[:260]}")

        if not resp.encoding or resp.encoding.lower() == "iso-8859-1":
            resp.encoding = "utf-8"
        data = resp.json()
        used_model = data.get("model") or model_name
        raw_text = (
            data.get("choices", [{}])[0]
            .get("message", {})
            .get("content", "")
        )
        text = _THINK_RE.sub("", str(raw_text or "")).strip()
        if not text:
            raise RuntimeError(f"Provider '{used_model}' returned an empty response.")
        return text, used_model

    def stream_chat_completion(
        self,
        base_url: str,
        api_key: str,
        model_name: str,
        messages: list,
        temperature: float = 0.3,
        max_tokens: int = 4096,
    ):
        """Yields live text chunks from an OpenAI-compatible SSE endpoint."""
        url = _build_chat_url(base_url)
        headers = {"Content-Type": "application/json"}
        if api_key and api_key.strip():
            headers["Authorization"] = f"Bearer {api_key.strip()}"
        env_timeout = float(os.environ.get("ARIA_API_TIMEOUT", "180") or "180")
        eff_max_tokens = min(max_tokens, 2048) if "openrouter.ai" in url.lower() else max_tokens
        payload = {
            "model": model_name,
            "temperature": temperature,
            "max_tokens": eff_max_tokens,
            "stream": True,
            "messages": messages,
        }
        for s_attempt in range(2):
            with _SESSION.post(url, json=payload, headers=headers, stream=True, timeout=env_timeout) as resp:
                if resp.status_code == 402 and s_attempt == 0:
                    err_body = resp.text[:400]
                    m_afford = re.search(r"can only afford\s+(\d+)", err_body, re.IGNORECASE)
                    payload["max_tokens"] = max(256, int(m_afford.group(1)) - 128) if m_afford else 1024
                    continue
                if resp.status_code != 200:
                    raise RuntimeError(f"Stream HTTP {resp.status_code}: {resp.text[:200]}")
                resp.encoding = "utf-8"
                for raw_bytes in resp.iter_lines(decode_unicode=False):
                    if not raw_bytes:
                        continue
                    line = raw_bytes.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        obj = json.loads(data_str)
                        if "response" in obj and isinstance(obj["response"], str):
                            yield obj["response"]
                        else:
                            delta = (obj.get("choices") or [{}])[0].get("delta", {}).get("content", "")
                            if delta:
                                yield delta
                    except Exception:
                        continue
                return
