"""
ai/gemini_live_manager.py
Dedicated Gemini Live API (bidiGenerateContent) Manager (PART 5C + Mark-LVIII Native Audio).
Strictly separated from REST generateContent models.
Includes:
- Native Gemini Live voice synthesis (Charon, Fenrir, Puck, Kore, Aoede, Orus, Zephyr)
- Live session failure detection & compatible Live model rotation
- Context/tool restoration hooks & transparent fallback to REST+STT+TTS
"""

import base64
import json
import os
import tempfile
import wave
from typing import Dict, List, Optional, Tuple

from ai.model_health import ModelHealthRegistry, classify_gemini_error

GEMINI_LIVE_VOICES = ("Charon", "Fenrir", "Puck", "Kore", "Aoede", "Orus", "Zephyr")


class GeminiLiveManager:
    def __init__(self, registry: ModelHealthRegistry, logger=None):
        self.registry = registry
        self.logger = logger
        self.session_active: bool = False
        self.active_live_model: str = ""
        self.active_voice: str = "Charon"
        self.last_status: str = "IDLE"
        self.fallback_reason: str = ""
        self.saved_context_turns: List[Dict] = []
        self.registered_tools: List[str] = []

    def set_live_voice(self, voice_name: str) -> str:
        clean = (voice_name or "Charon").replace("gemini_", "").strip().capitalize()
        if clean in GEMINI_LIVE_VOICES:
            self.active_voice = clean
        return self.active_voice

    def get_available_live_model(self) -> Optional[str]:
        candidates = self.registry.get_ordered_candidates(mode="live")
        return candidates[0].model_name if candidates else None

    def check_live_readiness(self, live_enabled: bool) -> Tuple[bool, str]:
        if not live_enabled:
            self.last_status = "DISABLED"
            self.fallback_reason = "Live API disabled in settings; using REST + STT + TTS."
            return False, self.fallback_reason

        model = self.get_available_live_model()
        if not model:
            self.last_status = "UNAVAILABLE"
            self.fallback_reason = (
                "Koi healthy Gemini Live (bidiGenerateContent) model available nahi hai; "
                "REST + STT + TTS fallback active hai."
            )
            return False, self.fallback_reason

        try:
            import websockets  # noqa: F401
        except ImportError:
            self.last_status = "UNAVAILABLE"
            self.fallback_reason = (
                f"Live model '{model}' discovered hai, lekin 'websockets' package installed nahi; "
                "REST + STT + TTS fallback active hai."
            )
            return False, self.fallback_reason

        self.last_status = "READY"
        self.active_live_model = model
        self.fallback_reason = ""
        return True, f"Gemini Live ready ({model}, voice={self.active_voice})"

    def synthesize_live_audio(
        self,
        api_key: str,
        text: str,
        voice_name: str = "Charon",
        model_name: Optional[str] = None,
        timeout_sec: float = 18.0,
    ) -> Tuple[str, str]:
        """
        Synthesizes natural Jarvis-style native Gemini Live audio via BidiGenerateContent WebSocket
        and saves a 24kHz mono WAV file. Returns (wav_path, provider_label).
        """
        if not (api_key or "").strip():
            raise ValueError("Gemini API Key missing for Gemini Live Voice.")
        try:
            from websockets.sync.client import connect  # type: ignore
        except ImportError as exc:
            raise RuntimeError("websockets package required for Gemini Live native audio.") from exc

        model = (model_name or self.get_available_live_model() or "gemini-2.0-flash-live-001").strip()
        voice = self.set_live_voice(voice_name)
        ws_url = (
            "wss://generativelanguage.googleapis.com/ws/"
            "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
            f"?key={api_key.strip()}"
        )
        setup_msg = {
            "setup": {
                "model": f"models/{model}",
                "generationConfig": {
                    "responseModalities": ["AUDIO"],
                    "speechConfig": {
                        "voiceConfig": {
                            "prebuiltVoiceConfig": {
                                "voiceName": voice,
                            }
                        }
                    },
                },
                "systemInstruction": {
                    "parts": [
                        {
                            "text": (
                                "You are a crisp, calm, confident AI voice synthesizer. "
                                "Read the user's exact text aloud naturally with zero extra commentary."
                            )
                        }
                    ]
                },
            }
        }
        client_turn = {
            "clientContent": {
                "turns": [
                    {
                        "role": "user",
                        "parts": [{"text": text.strip()}],
                    }
                ],
                "turnComplete": True,
            }
        }

        pcm_chunks: List[bytes] = []
        with connect(ws_url, open_timeout=timeout_sec, close_timeout=5.0) as ws:
            ws.send(json.dumps(setup_msg))
            _setup_ack = ws.recv(timeout=timeout_sec)
            ws.send(json.dumps(client_turn))

            while True:
                raw = ws.recv(timeout=timeout_sec)
                msg = json.loads(raw)
                sc = msg.get("serverContent") or {}
                mt = sc.get("modelTurn") or {}
                for part in mt.get("parts") or []:
                    inline = part.get("inlineData") or {}
                    b64 = inline.get("data")
                    if b64:
                        pcm_chunks.append(base64.b64decode(b64))
                if sc.get("turnComplete"):
                    break

        pcm_data = b"".join(pcm_chunks)
        if len(pcm_data) < 256:
            raise RuntimeError("Gemini Live returned empty audio.")

        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            wav_path = tmp.name
        with wave.open(wav_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(24000)
            wf.writeframes(pcm_data)
        self.last_status = "ACTIVE"
        self.active_live_model = model
        return wav_path, f"gemini_live:{voice}"

    def handle_live_failure(
        self,
        failed_model: str,
        status_code: Optional[int],
        reason: str,
        context_turns: Optional[List[Dict]] = None,
        tools: Optional[List[str]] = None,
    ) -> Tuple[bool, str, Optional[str]]:
        info = classify_gemini_error(status_code, reason)
        self.registry.record_failure(failed_model, info)
        self.session_active = False
        if context_turns is not None:
            self.saved_context_turns = list(context_turns[-12:])
        if tools is not None:
            self.registered_tools = list(tools)

        next_live = self.get_available_live_model()
        if next_live and next_live != failed_model:
            self.active_live_model = next_live
            self.last_status = "RECOVERED"
            return True, f"Live session '{failed_model}' failed ({info.category}); switched to Live model '{next_live}'.", next_live

        self.active_live_model = ""
        self.last_status = "FALLBACK_REST"
        self.fallback_reason = (
            f"Live model '{failed_model}' failed ({info.category}); koi aur Live model available nahi. "
            "REST + STT + TTS mode active kar diya gaya hai."
        )
        return False, self.fallback_reason, None
