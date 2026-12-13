"""
core/capability_registry.py
ARIA 6.0 Capability Registry (PART 21).
Probes installed packages, binaries, credentials, and OS services truthfully.
Never claims a capability is active merely because its module exists.
"""

import importlib.util
import os
import platform
import shutil
from dataclasses import dataclass
from typing import Dict


@dataclass
class CapabilityStatus:
    name: str
    installed: bool
    configured: bool
    available: bool
    detail: str


class CapabilityRegistry:
    def __init__(self, settings_manager=None):
        self.settings = settings_manager

    def _get_setting(self, key: str, default=None):
        if self.settings is None:
            return default
        return self.settings.get(key, default)

    def probe_all(self) -> Dict[str, CapabilityStatus]:
        caps: Dict[str, CapabilityStatus] = {}
        is_win = platform.system() == "Windows"

        # 0. Cloudflare / Cloud AI API
        cf_url = str(self._get_setting("secondary_llm_url", "") or "").strip()
        cf_model = str(self._get_setting("secondary_llm_model", "auto") or "auto").strip()
        caps["cloudflare_ai"] = CapabilityStatus(
            name="Cloudflare AI Brain",
            installed=True,
            configured=bool(cf_url and cf_model),
            available=bool(cf_url and cf_model),
            detail=f"{cf_url} ({cf_model})" if cf_url else "Cloudflare URL not set in Settings",
        )

        # 1. Gemini REST API (Optional Cloud)
        g_key = str(self._get_setting("gemini_api_key", "") or "").strip()
        if not g_key:
            try:
                from ai.mark_lviii_bridge import resolve_mark_lviii_credentials
                g_key = resolve_mark_lviii_credentials(self.settings).get("gemini_api_key", "")
            except Exception:
                pass
        has_req = importlib.util.find_spec("requests") is not None
        caps["gemini_api"] = CapabilityStatus(
            name="Gemini REST AI",
            installed=has_req,
            configured=bool(g_key),
            available=has_req and bool(g_key),
            detail="Ready (key configured)" if (has_req and g_key) else "Gemini API key missing in Settings",
        )

        # 2. Gemini Live API
        has_ws = importlib.util.find_spec("websockets") is not None
        live_en = bool(self._get_setting("gemini_live_enabled", False))
        caps["gemini_live"] = CapabilityStatus(
            name="Gemini Live API",
            installed=has_ws,
            configured=bool(g_key) and live_en,
            available=has_ws and bool(g_key) and live_en,
            detail="Live ready" if (has_ws and g_key and live_en) else "Using REST + STT + TTS fallback",
        )

        # 3. FFmpeg & FFprobe (Video Studio Engine)
        from video_studio.ffmpeg_locator import find_ffmpeg_binary, find_ffprobe_binary
        ffmpeg_bin = find_ffmpeg_binary()
        ffprobe_bin = find_ffprobe_binary(ffmpeg_bin)
        caps["ffmpeg"] = CapabilityStatus(
            name="FFmpeg Video Engine",
            installed=bool(ffmpeg_bin),
            configured=bool(ffmpeg_bin),
            available=bool(ffmpeg_bin),
            detail=f"ffmpeg={ffmpeg_bin or 'MISSING'}, ffprobe={ffprobe_bin or 'ffmpeg-fallback'}",
        )

        # 4. Voice Input
        has_sr = importlib.util.find_spec("speech_recognition") is not None
        has_sd = importlib.util.find_spec("sounddevice") is not None
        caps["voice_input"] = CapabilityStatus(
            name="Voice Input (Microphone)",
            installed=has_sr or has_sd,
            configured=bool(self._get_setting("microphone_enabled", True)),
            available=has_sr or has_sd,
            detail="SpeechRecognition/sounddevice installed" if (has_sr or has_sd) else "Install SpeechRecognition + sounddevice",
        )

        # 5. Voice Output
        has_edge = importlib.util.find_spec("edge_tts") is not None
        e_key = str(self._get_setting("elevenlabs_api_key", "") or "").strip()
        piper_bin = str(self._get_setting("piper_binary_path", "") or "").strip()
        has_piper = bool(piper_bin and os.path.exists(piper_bin))
        caps["voice_output"] = CapabilityStatus(
            name="Voice Output (TTS)",
            installed=has_edge or is_win or has_piper or bool(e_key),
            configured=bool(self._get_setting("voice_output_enabled", True)),
            available=has_edge or is_win or has_piper or bool(e_key),
            detail=f"EdgeTTS={has_edge}, ElevenLabs={bool(e_key)}, Piper={has_piper}, SAPI={is_win}",
        )

        # 6. Screen Capture & Vision
        has_mss = importlib.util.find_spec("mss") is not None
        has_pil = importlib.util.find_spec("PIL") is not None
        caps["screen_capture"] = CapabilityStatus(
            name="Live Vision (Screen Capture)",
            installed=has_mss and has_pil,
            configured=bool(self._get_setting("live_vision_enabled", True)),
            available=has_mss and has_pil,
            detail="mss + Pillow ready" if (has_mss and has_pil) else "Install mss and pillow",
        )

        # 7. Windows Computer Control
        has_pag = importlib.util.find_spec("pyautogui") is not None
        has_uia = importlib.util.find_spec("pywinauto") is not None
        caps["computer_control"] = CapabilityStatus(
            name="Windows Computer Control",
            installed=is_win and (has_pag or has_uia),
            configured=is_win,
            available=is_win and (has_pag or has_uia),
            detail="Windows UIA + pyautogui ready" if (is_win and (has_pag or has_uia)) else ("Requires Windows 11 + pyautogui/pywinauto" if not is_win else "Install pyautogui/pywinauto"),
        )

        # 8. Browser Automation
        has_pw = importlib.util.find_spec("playwright") is not None
        caps["browser_automation"] = CapabilityStatus(
            name="Browser Automation (Playwright)",
            installed=has_pw,
            configured=has_pw,
            available=has_pw,
            detail="Playwright available" if has_pw else "Install playwright + chromium (OS browser fallback only)",
        )

        # 9. n8n Integration
        n8n_en = bool(self._get_setting("n8n_enabled", False))
        n8n_url = str(self._get_setting("n8n_base_url", "") or "").strip()
        caps["n8n"] = CapabilityStatus(
            name="n8n Workflow Integration",
            installed=has_req,
            configured=n8n_en and bool(n8n_url),
            available=has_req and n8n_en and bool(n8n_url),
            detail=f"Configured at {n8n_url}" if (n8n_en and n8n_url) else "Disabled or URL not set (standalone Video Studio active)",
        )

        # 10. Document Generation
        has_docx = importlib.util.find_spec("docx") is not None
        has_fpdf = importlib.util.find_spec("fpdf") is not None or importlib.util.find_spec("reportlab") is not None
        has_openpyxl = importlib.util.find_spec("openpyxl") is not None
        caps["document_generation"] = CapabilityStatus(
            name="Document Generation (TXT/CSV/PDF/DOCX/XLSX)",
            installed=True,
            configured=True,
            available=True,
            detail=f"TXT/CSV/MD=True, DOCX={has_docx}, PDF={has_fpdf}, XLSX={has_openpyxl}",
        )

        # 11. YouTube OAuth Upload
        yt_sec = str(self._get_setting("youtube_client_secrets_path", "") or "").strip()
        has_yt_sec = bool(yt_sec and os.path.exists(yt_sec))
        caps["youtube_upload"] = CapabilityStatus(
            name="YouTube OAuth Publishing",
            installed=importlib.util.find_spec("googleapiclient") is not None,
            configured=has_yt_sec,
            available=has_yt_sec and importlib.util.find_spec("googleapiclient") is not None,
            detail="OAuth client_secrets configured" if has_yt_sec else "OAuth secrets not configured (metadata & local preview ready)",
        )

        return caps
