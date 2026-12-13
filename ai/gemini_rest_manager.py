"""
ai/gemini_rest_manager.py
Dedicated REST (generateContent) Gemini caller.
Strictly separated from Gemini Live API sessions.
Supports JSON, plain-text, and high-token Codex code generation modes.
"""

import time
from typing import Dict, List, Optional, Tuple

import requests

from ai.model_health import GeminiErrorInfo, classify_gemini_error


class GeminiRestError(RuntimeError):
    def __init__(self, info: GeminiErrorInfo):
        super().__init__(info.message)
        self.info = info


class GeminiRestManager:
    def generate_content(
        self,
        api_key: str,
        model_name: str,
        system_prompt: str,
        contents: List[Dict],
        temperature: float = 0.35,
        timeout_sec: float = 60.0,
        response_mime_type: Optional[str] = "application/json",
        max_output_tokens: int = 8192,
    ) -> Tuple[str, float]:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key.strip()}"
        gen_cfg: Dict = {
            "temperature": temperature,
            "maxOutputTokens": max_output_tokens,
        }
        if response_mime_type:
            gen_cfg["responseMimeType"] = response_mime_type

        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": contents,
            "generationConfig": gen_cfg,
        }

        t0 = time.monotonic()
        try:
            resp = requests.post(url, json=payload, timeout=timeout_sec)
        except requests.Timeout as exc:
            raise GeminiRestError(classify_gemini_error(504, str(exc), exc=exc))
        except requests.RequestException as exc:
            raise GeminiRestError(classify_gemini_error(None, str(exc), exc=exc))

        latency_ms = (time.monotonic() - t0) * 1000.0
        if resp.status_code != 200:
            info = classify_gemini_error(resp.status_code, resp.text, headers=dict(resp.headers))
            raise GeminiRestError(info)

        data = resp.json()
        raw_text = (
            data.get("candidates", [{}])[0]
            .get("content", {})
            .get("parts", [{}])[0]
            .get("text", "")
        )
        return raw_text, latency_ms
