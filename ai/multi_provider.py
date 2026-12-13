"""
ai/multi_provider.py
ARIA 7.0 PRO MAX — Thread-safe OpenAI-Compatible & Cloudflare Workers AI Provider.
Features:
- HTTP keep-alive connection pooling
- Exponential backoff with jitter (no missing imports)
- Request ID tracking (X-Request-Id) & task_type intent hinting
- Connect + read timeouts & secret-safe error reporting
- Live health & model availability checks for diagnostics
"""

import json
import os
import random
import re
import time
import uuid
from typing import Dict, Optional, Tuple
from urllib.parse import urlparse

import requests
from requests.adapters import HTTPAdapter

from utils.logger import redact_secrets

_SESSION = requests.Session()
_ADAPTER = HTTPAdapter(pool_connections=6, pool_maxsize=12)
_SESSION.mount("http://", _ADAPTER)
_SESSION.mount("https://", _ADAPTER)

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def _is_local_url(base_url: str) -> bool:
    try:
        host = (urlparse(base_url).hostname or "").lower()
        return host in ("127.0.0.1", "localhost", "::1")
    except Exception:
        return False


def _root_url(base_url: str) -> str:
    clean = (base_url or "").strip().rstrip("/")
    if clean.endswith("/v1"):
        return clean[:-3]
    return clean


def _v1_url(base_url: str) -> str:
    clean = (base_url or "").strip().rstrip("/")
    if not clean:
        return ""
    if clean.endswith("/v1"):
        return clean
    return clean + "/v1"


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
        task_type: str = "",
    ) -> Tuple[str, str]:
        url = _v1_url(base_url) + "/chat/completions"
        req_id = uuid.uuid4().hex[:12]
        headers = {
            "Content-Type": "application/json",
            "X-Request-Id": req_id,
        }
        if api_key and api_key.strip():
            headers["Authorization"] = f"Bearer {api_key.strip()}"

        env_timeout = float(os.environ.get("ARIA_API_TIMEOUT", "90") or "90")
        read_timeout = timeout_sec if timeout_sec is not None else (120.0 if _is_local_url(base_url) else min(45.0, env_timeout))
        req_timeout = (6.0, read_timeout)

        payload: Dict = {
            "model": model_name,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if task_type:
            payload["task_type"] = task_type
        if extra_payload:
            payload.update(extra_payload)

        resp = None
        last_exc = None
        for attempt in range(3):
            try:
                resp = _SESSION.post(url, json=payload, headers=headers, timeout=req_timeout)
                if resp.status_code == 400 and "exceed_context_size" in resp.text and attempt < 2:
                    m_ctx = re.search(r"n_ctx[^0-9]*([0-9]+)", resp.text)
                    ctx_tokens = int(m_ctx.group(1)) if m_ctx else 2048
                    char_budget = max(1600, int((ctx_tokens - 350) * 2.6))
                    sys_msg = payload["messages"][0]["content"]
                    usr_msg = payload["messages"][-1]["content"]
                    if len(sys_msg) > char_budget // 3:
                        payload["messages"][0]["content"] = sys_msg[: char_budget // 3]
                    rem = max(800, char_budget - len(payload["messages"][0]["content"]))
                    if len(usr_msg) > rem:
                        payload["messages"][-1]["content"] = usr_msg[-rem:]
                    payload["max_tokens"] = min(int(payload.get("max_tokens", 1024)), max(256, ctx_tokens // 3))
                    continue
                if resp.status_code in (429, 502, 503, 504) and attempt < 2:
                    if not _is_local_url(base_url) and payload.get("model") not in ("auto", "llama-3.3-70b"):
                        payload["model"] = "llama-3.3-70b"
                        model_name = "llama-3.3-70b"
                    backoff = (0.35 * (2 ** attempt)) + random.uniform(0.05, 0.30)
                    time.sleep(backoff)
                    continue
                break
            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
                last_exc = exc
                if not _is_local_url(base_url) and attempt < 2:
                    if payload.get("model") not in ("auto", "llama-3.3-70b"):
                        payload["model"] = "llama-3.3-70b"
                        model_name = "llama-3.3-70b"
                    backoff = (0.35 * (2 ** attempt)) + random.uniform(0.05, 0.30)
                    time.sleep(backoff)
                    continue
                raise RuntimeError(redact_secrets(f"Provider connection/timeout error: {exc}")) from exc

        if resp is None:
            raise RuntimeError(redact_secrets(f"Provider request failed: {last_exc}"))
        if resp.status_code != 200:
            raise RuntimeError(redact_secrets(f"Provider HTTP {resp.status_code}: {resp.text[:240]}"))

        data = resp.json()
        raw_text = (
            data.get("choices", [{}])[0]
            .get("message", {})
            .get("content", "")
        )
        used_model = str(data.get("model") or model_name)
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
        task_type: str = "",
    ):
        """Yields live text chunks from an OpenAI-compatible SSE endpoint."""
        url = _v1_url(base_url) + "/chat/completions"
        req_id = uuid.uuid4().hex[:12]
        headers = {
            "Content-Type": "application/json",
            "X-Request-Id": req_id,
        }
        if api_key and api_key.strip():
            headers["Authorization"] = f"Bearer {api_key.strip()}"
        env_timeout = float(os.environ.get("ARIA_API_TIMEOUT", "90") or "90")
        payload: Dict = {
            "model": model_name,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
            "messages": messages,
        }
        if task_type:
            payload["task_type"] = task_type

        with _SESSION.post(url, json=payload, headers=headers, stream=True, timeout=(5.0, min(35.0, env_timeout))) as resp:
            if resp.status_code != 200:
                raise RuntimeError(redact_secrets(f"Stream HTTP {resp.status_code}: {resp.text[:200]}"))
            for raw_line in resp.iter_lines(decode_unicode=True):
                if not raw_line:
                    continue
                line = raw_line.strip()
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

    def check_health(self, base_url: str, api_key: str = "", timeout_sec: float = 5.0) -> Dict:
        """Performs real connectivity, authentication, and model availability checks."""
        if not (base_url or "").strip():
            return {
                "reachable": False,
                "auth_ok": False,
                "models_count": 0,
                "models": [],
                "latency_ms": 0,
                "error": "Cloudflare API URL not configured.",
            }
        root = _root_url(base_url)
        v1 = _v1_url(base_url)
        t0 = time.monotonic()
        health_ok = False
        auth_ok = False
        models = []
        err = ""
        try:
            r_health = _SESSION.get(f"{root}/health", timeout=(4.0, timeout_sec))
            health_ok = r_health.status_code == 200
        except Exception as exc:
            err = redact_secrets(str(exc))

        headers = {}
        if api_key and api_key.strip():
            headers["Authorization"] = f"Bearer {api_key.strip()}"
        try:
            r_models = _SESSION.get(f"{v1}/models", headers=headers, timeout=(4.0, timeout_sec))
            if r_models.status_code == 200:
                auth_ok = True
                data = r_models.json()
                models = [m.get("id") for m in (data.get("data") or []) if isinstance(m, dict) and m.get("id")]
            elif r_models.status_code in (401, 403):
                auth_ok = False
                err = err or f"Auth failed (HTTP {r_models.status_code})"
            else:
                err = err or f"/models HTTP {r_models.status_code}"
        except Exception as exc:
            err = err or redact_secrets(str(exc))

        latency_ms = int((time.monotonic() - t0) * 1000)
        return {
            "reachable": health_ok or auth_ok,
            "auth_ok": auth_ok,
            "models_count": len(models),
            "models": models,
            "latency_ms": latency_ms,
            "error": err,
        }
