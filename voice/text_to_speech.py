"""
voice/text_to_speech.py
Multi-tier Studio TTS + Dedicated Pro Video Voiceover Engine:
1. ElevenLabs (eleven_multilingual_v2)
2. OpenAI HD TTS (tts-1-hd: onyx / echo / nova / alloy)
3. Kokoro-ONNX Local Neural TTS (am_adam / am_michael / af_heart)
4. Pro Broadcast Edge-TTS (curated deep male & natural female studio voices)
5. Gemini Live Audio (Charon / Fenrir / Puck / Orus / Kore / Aoede)
6. Optional Piper offline TTS / Gender-locked Windows SAPI fallback
"""

import asyncio
import base64
import os
import platform
import re
import shutil
import tempfile
import time
from pathlib import Path
import wave
from typing import Dict, List, Optional, Tuple

import requests

from utils.subprocess_utils import run_safe_command


GEMINI_LIVE_VOICE_MAP = {
    "gemini_charon": "Charon",
    "gemini_fenrir": "Fenrir",
    "gemini_puck": "Puck",
    "gemini_kore": "Kore",
    "gemini_aoede": "Aoede",
    "gemini_orus": "Orus",
    "gemini_zephyr": "Zephyr",
}

GEMINI_VOICE_GENDER = {
    "Charon": "male",
    "Fenrir": "male",
    "Puck": "male",
    "Orus": "male",
    "Kore": "female",
    "Aoede": "female",
    "Zephyr": "female",
}

VIDEO_VOICE_PROFILES: Dict[str, Dict[str, str]] = {
    "pro_male_christopher": {"provider": "edge_tts", "voice": "en-US-ChristopherNeural", "gender": "male", "rate": "+0%", "pitch": "-2Hz"},
    "pro_male_brian": {"provider": "edge_tts", "voice": "en-US-BrianNeural", "gender": "male", "rate": "+0%", "pitch": "-1Hz"},
    "pro_male_steffan": {"provider": "edge_tts", "voice": "en-US-SteffanNeural", "gender": "male", "rate": "+0%", "pitch": "-2Hz"},
    "pro_male_guy": {"provider": "edge_tts", "voice": "en-US-GuyNeural", "gender": "male", "rate": "+0%", "pitch": "-2Hz"},
    "pro_male_asad_ur": {"provider": "edge_tts", "voice": "ur-PK-AsadNeural", "gender": "male", "rate": "+0%", "pitch": "-1Hz"},
    "pro_female_ava": {"provider": "edge_tts", "voice": "en-US-AvaMultilingualNeural", "gender": "female", "rate": "+0%", "pitch": "+0Hz"},
    "pro_female_uzma_ur": {"provider": "edge_tts", "voice": "ur-PK-UzmaNeural", "gender": "female", "rate": "+0%", "pitch": "+0Hz"},
    "openai_onyx": {"provider": "openai_tts", "voice": "onyx", "gender": "male", "rate": "+0%", "pitch": "+0Hz"},
    "openai_nova": {"provider": "openai_tts", "voice": "nova", "gender": "female", "rate": "+0%", "pitch": "+0Hz"},
    "kokoro_adam": {"provider": "kokoro", "voice": "am_adam", "gender": "male", "rate": "+0%", "pitch": "+0Hz"},
    "viral_male_andrew": {"provider": "edge_tts", "voice": "en-US-AndrewMultilingualNeural", "gender": "male", "rate": "+6%", "pitch": "-1Hz"},
    "viral_male_brian": {"provider": "edge_tts", "voice": "en-US-BrianNeural", "gender": "male", "rate": "+5%", "pitch": "-2Hz"},
    "viral_female_emma": {"provider": "edge_tts", "voice": "en-US-EmmaMultilingualNeural", "gender": "female", "rate": "+5%", "pitch": "+0Hz"},
    "viral_urdu_asad": {"provider": "edge_tts", "voice": "ur-PK-AsadNeural", "gender": "male", "rate": "+4%", "pitch": "-1Hz"},
    "viral_female_ava": {"provider": "edge_tts", "voice": "en-US-AvaMultilingualNeural", "gender": "female", "rate": "+5%", "pitch": "+0Hz"},
    "viral_urdu_uzma": {"provider": "edge_tts", "voice": "ur-PK-UzmaNeural", "gender": "female", "rate": "+4%", "pitch": "+0Hz"},
}

_URDU_HINT_WORDS = {
    "hai", "hain", "hoon", "karo", "karein", "kya", "mein", "banao",
    "bana", "chalo", "theek", "acha", "nahi", "aur", "liye", "kuch",
    "abhi", "jaldi", "batao", "sun", "rahi", "raha", "kaam", "boss",
}


def strip_reasoning_tags(text: str) -> str:
    """Strips <think>...</think> blocks so internal reasoning is never spoken aloud."""
    cleaned = re.sub(r"<think>.*?</think>", " ", text or "", flags=re.S | re.I)
    return " ".join(cleaned.split()).strip()


def detect_spoken_language(text: str) -> str:
    raw = (text or "").strip()
    if any("\u0600" <= ch <= "\u06ff" for ch in raw):
        return "ur"
    words = set(re.findall(r"[a-zA-Z]+", raw.lower()))
    if len(words & _URDU_HINT_WORDS) >= 2:
        return "ur"
    return "en"




# ── Mark-LVIII Audio & Voice Power Upgrades ──────────────────────────────────

ELEVENLABS_MODELS: Tuple[str, ...] = (
    "eleven_flash_v2_5",        # fastest multilingual (Mark-LVIII default)
    "eleven_turbo_v2_5",        # low-latency rich multilingual
    "eleven_multilingual_v2",   # studio quality
)
_ELEVENLABS_VOICE_ID_RE = re.compile(r"[A-Za-z0-9]{16,40}")
_ELEVENLABS_VOICE_CACHE: Dict[str, str] = {}


def compress_wav_silence(
    wav_path: str,
    max_silence_ms: int = 420,
    threshold: float = 0.004,
) -> str:
    """
    Ported from Mark-LVIII core/tts.py (_compress_silence):
    Shortens long neural-TTS punctuation pauses (>420ms) while preserving natural rhythm.
    Modifies the WAV file in place and returns `wav_path`.
    """
    if not wav_path or not os.path.exists(wav_path):
        return compress_wav_silence(wav_path)
    try:
        import numpy as np

        with wave.open(wav_path, "rb") as wf:
            n_ch = wf.getnchannels()
            samp_w = wf.getsampwidth()
            sr = wf.getframerate() or 24000
            raw = wf.readframes(wf.getnframes())
        if samp_w != 2 or not raw:
            return wav_path

        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if n_ch > 1:
            arr = arr.reshape(-1, n_ch)
        max_samp = max(1, int(max_silence_ms * sr / 1000))
        frame_len = max(1, int(0.010 * sr))  # ~10ms chunks
        out_chunks: List[np.ndarray] = []
        silent_acc = 0

        for i in range(0, len(arr), frame_len):
            chunk = arr[i : i + frame_len]
            rms = float(np.sqrt(np.mean(chunk ** 2) + 1e-12))
            if rms < threshold:
                silent_acc += len(chunk)
                if silent_acc <= max_samp:
                    out_chunks.append(chunk)
            else:
                silent_acc = 0
                out_chunks.append(chunk)

        if not out_chunks:
            return wav_path
        merged = np.concatenate(out_chunks, axis=0)
        if len(merged) >= len(arr):
            return wav_path
        pcm = np.clip(merged * 32767.0, -32767, 32767).astype(np.int16)
        with wave.open(wav_path, "wb") as wf:
            wf.setnchannels(n_ch)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())
    except Exception:
        pass
    return wav_path


def match_elevenlabs_voice(wanted: str, voices: List[Tuple[str, str]]) -> str:
    """
    Ported from Mark-LVIII providers/tts_elevenlabs.py (_match_voice):
    Matches either an existing voice_id or a human voice name (case-insensitive).
    """
    w = (wanted or "").strip()
    if not w:
        return ""
    for vid, _name in voices:
        if vid == w:
            return vid
    folded = w.casefold()
    for vid, name in voices:
        if str(name).strip().casefold() == folded:
            return vid
    for vid, name in voices:
        if folded in str(name).strip().casefold():
            return vid
    return ""


def resolve_elevenlabs_voice_id(api_key: str, voice_id_or_name: str) -> str:
    """Resolves a saved ElevenLabs voice name into its voice_id once (cached, never raises)."""
    wanted = (voice_id_or_name or "").strip()
    if not wanted or not api_key or _ELEVENLABS_VOICE_ID_RE.fullmatch(wanted):
        return wanted
    cache_key = f"{api_key[:8]}::{wanted.casefold()}"
    if cache_key in _ELEVENLABS_VOICE_CACHE:
        return _ELEVENLABS_VOICE_CACHE[cache_key]
    try:
        resp = requests.get(
            "https://api.elevenlabs.io/v1/voices",
            headers={"xi-api-key": api_key.strip()},
            timeout=10,
        )
        if resp.status_code == 200:
            data = resp.json()
            pairs = [
                (str(v.get("voice_id", "")).strip(), str(v.get("name", "")).strip())
                for v in (data.get("voices") or [])
                if v.get("voice_id")
            ]
            found = match_elevenlabs_voice(wanted, pairs)
            if found:
                _ELEVENLABS_VOICE_CACHE[cache_key] = found
                return found
    except Exception:
        pass
    return wanted


def _piper_search_dirs(extra_dirs: Optional[List[str]] = None) -> List[Path]:
    dirs: List[Path] = [
        Path("voices"),
        Path("models/piper"),
        Path(__file__).resolve().parent / "voices",
    ]
    sys_name = platform.system()
    if sys_name == "Windows":
        root = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    elif sys_name == "Darwin":
        root = Path.home() / "Library" / "Application Support"
    else:
        root = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    dirs.extend([root / "ARIA" / "piper-voices", root / "MarkAssistant" / "piper-voices"])
    for ed in extra_dirs or []:
        if ed:
            dirs.append(Path(ed))
    return dirs


def discover_piper_voices(extra_dirs: Optional[List[str]] = None) -> List[Dict[str, str]]:
    """Discovers installed Piper .onnx voices across local and Mark-LVIII voice directories."""
    found: List[Dict[str, str]] = []
    seen = set()
    for d in _piper_search_dirs(extra_dirs):
        try:
            if not d.exists() or not d.is_dir():
                continue
            for onnx_file in sorted(d.rglob("*.onnx")):
                abs_p = str(onnx_file.resolve())
                if abs_p in seen:
                    continue
                seen.add(abs_p)
                stem = onnx_file.stem.lower()
                lang = stem.split("-")[0].split("_")[0] if ("-" in stem or "_" in stem) else "en"
                gender = "female" if any(k in stem for k in ("female", "amy", "alba", "lessac", "jenny", "kristin", "cori")) else "male"
                found.append({"path": abs_p, "name": onnx_file.stem, "lang": lang, "gender": gender})
        except Exception:
            continue
    return found


def pick_piper_model(
    language: str = "en",
    gender: str = "male",
    explicit_path: str = "",
    extra_dirs: Optional[List[str]] = None,
) -> str:
    """Returns explicit Piper model path if valid, otherwise auto-picks best local .onnx voice."""
    if explicit_path and os.path.exists(explicit_path):
        return explicit_path
    voices = discover_piper_voices(extra_dirs=extra_dirs)
    if not voices:
        return ""
    lang_code = (language or "en").lower().split("-")[0].split("_")[0]
    g = (gender or "male").lower()
    # Priority: exact lang+gender -> exact lang -> English+gender -> first available
    for v in voices:
        if v["lang"] == lang_code and v["gender"] == g:
            return v["path"]
    for v in voices:
        if v["lang"] == lang_code:
            return v["path"]
    for v in voices:
        if v["lang"] == "en" and v["gender"] == g:
            return v["path"]
    return voices[0]["path"]


def synthesize_gemini_live_tts(
    text: str,
    api_key: str,
    voice_name: str = "Charon",
    model_name: Optional[str] = None,
) -> str:
    from ai.gemini_live_manager import GeminiLiveManager
    from ai.model_health import ModelHealthRegistry

    mgr = GeminiLiveManager(ModelHealthRegistry())
    wav_path, _prov = mgr.synthesize_live_audio(
        api_key=api_key,
        text=text,
        voice_name=voice_name,
        model_name=model_name,
    )
    return wav_path


def synthesize_openai_tts(
    text: str,
    api_key: str,
    voice: str = "onyx",
    model: str = "tts-1-hd",
) -> str:
    if not api_key:
        raise ValueError("OpenAI API Key is required for OpenAI TTS.")
    url = "https://api.openai.com/v1/audio/speech"
    headers = {
        "Authorization": f"Bearer {api_key.strip()}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model or "tts-1-hd",
        "input": text.strip(),
        "voice": voice or "onyx",
        "response_format": "mp3",
    }
    resp = requests.post(url, headers=headers, json=payload, timeout=30)
    if resp.status_code != 200:
        raise RuntimeError(f"OpenAI TTS error ({resp.status_code}): {resp.text[:220]}")
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
        tmp.write(resp.content)
        return tmp.name


def synthesize_elevenlabs(
    text: str,
    api_key: str,
    voice_id: str,
    model_id: Optional[str] = None,
) -> str:
    if not api_key or not voice_id:
        raise ValueError("ElevenLabs API Key and Voice ID are required.")

    resolved_vid = resolve_elevenlabs_voice_id(api_key, voice_id)
    url = f"https://api.elevenlabs.io/v1/text-to-speech/{resolved_vid.strip()}"
    headers = {
        "xi-api-key": api_key.strip(),
        "Content-Type": "application/json",
        "Accept": "audio/mpeg",
    }
    models_to_try = [model_id.strip()] if (model_id and model_id.strip()) else []
    for m in ELEVENLABS_MODELS:
        if m not in models_to_try:
            models_to_try.append(m)

    last_err = ""
    for m_id in models_to_try:
        payload = {
            "text": text.strip(),
            "model_id": m_id,
            "voice_settings": {"stability": 0.48, "similarity_boost": 0.80, "style": 0.25},
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=25)
        if resp.status_code == 200:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
                tmp.write(resp.content)
                return tmp.name
        last_err = f"ElevenLabs API error ({resp.status_code}, {m_id}): {resp.text[:200]}"
        if resp.status_code not in (404, 422):
            break

    raise RuntimeError(last_err or "ElevenLabs synthesis failed.")


def synthesize_kokoro(
    text: str,
    model_path: str = "",
    voices_path: str = "",
    voice: str = "am_adam",
) -> str:
    from kokoro_onnx import Kokoro
    import soundfile as sf

    m_path = model_path.strip() or "kokoro-v1.0.onnx"
    v_path = voices_path.strip() or "voices-v1.0.bin"
    if not os.path.exists(m_path) or not os.path.exists(v_path):
        raise FileNotFoundError("Kokoro ONNX model/voices files not found.")

    kokoro = Kokoro(m_path, v_path)
    samples, sample_rate = kokoro.create(text.strip(), voice=voice or "am_adam", speed=1.02, lang="en-us")
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        out_path = tmp.name
    sf.write(out_path, samples, sample_rate)
    if not os.path.exists(out_path) or os.path.getsize(out_path) < 256:
        raise RuntimeError("Kokoro TTS returned empty audio.")
    return compress_wav_silence(out_path)


def synthesize_edge_tts(
    text: str,
    voice: str = "en-US-ChristopherNeural",
    rate: str = "+0%",
    pitch: str = "-2Hz",
) -> str:
    import edge_tts

    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
        out_path = tmp.name

    async def _run():
        try:
            comm = edge_tts.Communicate(text.strip(), voice, rate=rate, pitch=pitch)
            await comm.save(out_path)
        except Exception:
            comm = edge_tts.Communicate(text.strip(), voice)
            await comm.save(out_path)

    try:
        asyncio.run(_run())
    except RuntimeError:
        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(_run())
        finally:
            loop.close()
    if not os.path.exists(out_path) or os.path.getsize(out_path) < 128:
        raise RuntimeError("Edge-TTS returned empty audio.")
    return out_path


def synthesize_gtts(text: str, language: str = "en") -> str:
    from gtts import gTTS

    lang_code = "ur" if (language or "").lower().startswith("ur") else "en"
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
        out_path = tmp.name
    tts = gTTS(text=text.strip(), lang=lang_code, slow=False)
    tts.save(out_path)
    if not os.path.exists(out_path) or os.path.getsize(out_path) < 128:
        raise RuntimeError("gTTS returned empty audio.")
    return out_path


def synthesize_piper(text: str, piper_binary: str, model_path: str) -> str:
    exe = piper_binary.strip() or shutil.which("piper") or ""
    if not exe or not os.path.exists(exe) or not model_path or not os.path.exists(model_path):
        raise FileNotFoundError("Piper binary ya model file configure/found nahi hui.")
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        out_path = tmp.name
    res = run_safe_command(
        [exe, "--model", model_path, "--output_file", out_path],
        input_bytes=text.strip().encode("utf-8"),
        timeout=30.0,
        preferred_encoding="utf-8",
    )
    if not res.ok or not os.path.exists(out_path):
        raise RuntimeError(f"Piper TTS failed: {(res.stderr or res.error)[:160]}")
    return out_path


def synthesize_windows_sapi(text: str, gender: str = "male") -> str:
    if platform.system() != "Windows":
        raise RuntimeError("Windows SAPI is only available on Windows.")
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        out_path = tmp.name
    clean_text = " ".join((text or "").strip().split())
    safe_text = clean_text.replace("'", "''")
    safe_out = os.path.abspath(out_path).replace("'", "''")
    pattern = "David|Mark|Guy|Ryan|George|Male" if gender == "male" else "Zira|Aria|Jenny|Hazel|Female"
    ps_script = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        f"$v = $s.GetInstalledVoices() | Where-Object {{ $_.VoiceInfo.Name -match '{pattern}' }} | Select-Object -First 1; "
        "if ($v) { $s.SelectVoice($v.VoiceInfo.Name) }; "
        "$s.Rate = 0; "
        "$s.Volume = 100; "
        f"$s.SetOutputToWaveFile('{safe_out}'); "
        f"$s.Speak('{safe_text}'); "
        "$s.Dispose()"
    )
    encoded = base64.b64encode(ps_script.encode("utf-16le")).decode("ascii")
    res = run_safe_command(
        ["powershell", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
        timeout=45.0,
        preferred_encoding="utf-8",
    )
    if not res.ok or not os.path.exists(out_path) or os.path.getsize(out_path) < 256:
        raise RuntimeError(f"Windows SAPI synthesis failed: {(res.stderr or res.error)[:160]}")
    return out_path


def _pick_edge_voice(language: str = "en", voice_override: Optional[str] = None) -> str:
    if voice_override and voice_override in VIDEO_VOICE_PROFILES and VIDEO_VOICE_PROFILES[voice_override]["provider"] == "edge_tts":
        return VIDEO_VOICE_PROFILES[voice_override]["voice"]
    if voice_override and voice_override not in ("auto", "windows_sapi", "openai_onyx", "openai_nova", "kokoro_adam") and not str(voice_override).startswith("gemini_"):
        return voice_override
    if (language or "").lower().startswith("ur"):
        return "ur-PK-AsadNeural"
    return "en-US-ChristopherNeural"


def resolve_locked_video_voice(
    voice_override: Optional[str] = None,
    language: str = "en",
    settings: Optional[Dict] = None,
) -> Dict[str, str]:
    """
    Locks ONE consistent studio voice & gender ("male" or "female") for an entire video.
    Prioritizes ElevenLabs -> OpenAI HD -> Kokoro ONNX -> Gemini Live Native Audio (Charon/Aoede)
    -> gTTS (female) / Piper / Windows SAPI / Edge-TTS last resort.
    """
    cfg = dict(settings or {})
    try:
        from ai.mark_lviii_bridge import resolve_mark_lviii_credentials
        m_creds = resolve_mark_lviii_credentials(cfg)
        for k in ("gemini_api_key", "elevenlabs_api_key", "elevenlabs_voice_id", "openai_api_key"):
            if not (cfg.get(k) or "").strip() and m_creds.get(k):
                cfg[k] = m_creds[k]
    except Exception:
        pass
    v_key = str(voice_override or cfg.get("video_tts_voice") or "male").strip()
    v_low = v_key.lower()
    is_ur = (language or "").lower().startswith("ur")

    # 1. Explicit curated profile or direct Edge Neural voice ID (e.g. ur-PK-AsadNeural, en-US-AndrewMultilingualNeural)
    if v_key in VIDEO_VOICE_PROFILES:
        prof = dict(VIDEO_VOICE_PROFILES[v_key])
        prof["profile_id"] = v_key
        return prof
    if "neural" in v_low and "-" in v_key:
        g_det = "female" if any(f in v_low for f in ("uzma", "ava", "emma", "jenny", "aria", "zira", "female")) else "male"
        return {
            "profile_id": f"edge_direct:{v_key}",
            "provider": "edge_tts",
            "voice": v_key,
            "gender": g_det,
            "rate": "+0%",
            "pitch": "-1Hz" if g_det == "male" else "+0Hz",
        }

    # 2. Explicit Gemini Live voice
    if v_low in GEMINI_LIVE_VOICE_MAP and (cfg.get("gemini_api_key") or "").strip():
        gv = GEMINI_LIVE_VOICE_MAP[v_low]
        return {
            "profile_id": v_low,
            "provider": "gemini_live",
            "voice": gv,
            "gender": GEMINI_VOICE_GENDER.get(gv, "male"),
            "rate": "+0%",
            "pitch": "+0Hz",
        }

    # 3. Determine locked gender ("male" or "female")
    gender = "female" if v_low in ("female", "woman", "girl") or "female" in v_low or "uzma" in v_low or "ava" in v_low else "male"

    # Tier 1: ElevenLabs
    e_key = (cfg.get("elevenlabs_api_key") or "").strip()
    e_vid = (cfg.get("elevenlabs_voice_id") or "").strip()
    if e_key and e_vid:
        return {"profile_id": f"elevenlabs_{gender}", "provider": "elevenlabs", "voice": e_vid, "gender": gender, "rate": "+0%", "pitch": "+0Hz"}

    # Tier 2: OpenAI HD (onyx for male, nova for female)
    oai_key = (cfg.get("openai_api_key") or "").strip()
    if oai_key:
        oai_v = "nova" if gender == "female" else "onyx"
        return {"profile_id": f"openai_{oai_v}", "provider": "openai_tts", "voice": oai_v, "gender": gender, "rate": "+0%", "pitch": "+0Hz"}

    # Tier 3: Kokoro ONNX Local Neural
    km = (cfg.get("kokoro_model_path") or "").strip() or "kokoro-v1.0.onnx"
    kv = (cfg.get("kokoro_voices_path") or "").strip() or "voices-v1.0.bin"
    if os.path.exists(km) and os.path.exists(kv):
        kv_name = "af_heart" if gender == "female" else "am_adam"
        return {"profile_id": f"kokoro_{kv_name}", "provider": "kokoro", "voice": kv_name, "gender": gender, "rate": "+0%", "pitch": "+0Hz"}

    # Tier 4: Gemini Live Native Studio Audio (Charon = Male, Aoede = Female)
    g_key = (cfg.get("gemini_api_key") or "").strip()
    if g_key:
        gv = "Aoede" if gender == "female" else "Charon"
        return {
            "profile_id": f"gemini_live_{gv.lower()}",
            "provider": "gemini_live",
            "voice": gv,
            "gender": gender,
            "rate": "+0%",
            "pitch": "+0Hz",
        }

    # Tier 5: Piper Offline Neural (with Mark-LVIII auto-discovery)
    p_bin = (cfg.get("piper_binary_path") or "").strip()
    p_mod = pick_piper_model(
        language="ur" if is_ur else "en",
        gender=gender,
        explicit_path=(cfg.get("piper_model_path") or "").strip(),
    )
    if p_mod and os.path.exists(p_mod):
        return {"profile_id": f"piper_{gender}", "provider": "piper", "voice": p_mod, "gender": gender, "rate": "+0%", "pitch": "+0Hz"}

    # Tier 6: Broadcast-grade Edge Neural TTS (never robotic gTTS!)
    if gender == "female":
        default_voice = "ur-PK-UzmaNeural" if is_ur else "en-US-AvaMultilingualNeural"
        return {
            "profile_id": f"edge_studio:{default_voice}",
            "provider": "edge_tts",
            "voice": default_voice,
            "gender": "female",
            "rate": "+0%",
            "pitch": "+0Hz",
        }

    default_voice = "ur-PK-AsadNeural" if is_ur else "en-US-AndrewMultilingualNeural"
    return {
        "profile_id": f"edge_studio:{default_voice}",
        "provider": "edge_tts",
        "voice": default_voice,
        "gender": "male",
        "rate": "+0%",
        "pitch": "-1Hz",
    }


def synthesize_locked_video_segment(
    text: str,
    locked_profile: Dict[str, str],
    settings: Optional[Dict] = None,
) -> Tuple[str, str]:
    """
    Synthesizes one video narration segment using ONLY the locked voice profile & gender.
    Retries transiently on network hiccups and never switches gender mid-video.
    """
    clean = strip_reasoning_tags(text)
    if not clean:
        raise ValueError("Empty narration text.")

    cfg = settings or {}
    prov = locked_profile.get("provider", "edge_tts")
    voice = locked_profile.get("voice", "en-US-ChristopherNeural")
    gender = locked_profile.get("gender", "male")
    rate = locked_profile.get("rate", "+0%")
    pitch = locked_profile.get("pitch", "-2Hz")

    last_err: Optional[Exception] = None
    for attempt in range(2):
        try:
            if prov == "elevenlabs":
                return synthesize_elevenlabs(clean, (cfg.get("elevenlabs_api_key") or "").strip(), voice), f"elevenlabs:{voice}"
            if prov == "openai_tts":
                return synthesize_openai_tts(clean, (cfg.get("openai_api_key") or "").strip(), voice=voice), f"openai_tts:{voice}"
            if prov == "kokoro":
                return synthesize_kokoro(clean, (cfg.get("kokoro_model_path") or ""), (cfg.get("kokoro_voices_path") or ""), voice=voice), f"kokoro:{voice}"
            if prov == "gemini_live":
                return synthesize_gemini_live_tts(clean, (cfg.get("gemini_api_key") or "").strip(), voice_name=voice), f"gemini_live:{voice}"
            if prov == "piper":
                return synthesize_piper(clean, (cfg.get("piper_binary_path") or ""), voice), f"piper:{gender}"
            if prov == "gtts":
                return synthesize_gtts(clean, language=voice), f"gtts:{gender}"
            if prov == "windows_sapi":
                return synthesize_windows_sapi(clean, gender=gender), f"windows_sapi:{gender}"
            return synthesize_edge_tts(clean, voice=voice, rate=rate, pitch=pitch), f"pro_broadcast:{voice}"
        except Exception as exc:
            last_err = exc
            if attempt == 0:
                time.sleep(0.35)

    # Same-gender safe backup (never switch male <-> female)
    is_ur_voice = str(voice).lower().startswith("ur-")
    if prov != "edge_tts":
        if is_ur_voice:
            backup_voice = "ur-PK-AsadNeural" if gender == "male" else "ur-PK-UzmaNeural"
        else:
            backup_voice = "en-US-AndrewMultilingualNeural" if gender == "male" else "en-US-AvaMultilingualNeural"
        try:
            return synthesize_edge_tts(clean, voice=backup_voice, rate="+0%", pitch="-2Hz" if gender == "male" else "+0Hz"), f"pro_broadcast:{backup_voice}"
        except Exception:
            pass
    elif gender == "male":
        for alt in ("en-US-BrianNeural", "en-US-GuyNeural"):
            if alt != voice:
                try:
                    return synthesize_edge_tts(clean, voice=alt, rate="+0%", pitch="-2Hz"), f"pro_broadcast:{alt}"
                except Exception:
                    continue

    if platform.system() == "Windows":
        return synthesize_windows_sapi(clean, gender=gender), f"windows_sapi:{gender}"

    raise RuntimeError(f"Locked video TTS failed ({prov}:{voice}): {last_err}")


def synthesize_speech(
    text: str,
    settings: dict,
    language: str = "en",
    voice_override: Optional[str] = None,
) -> Tuple[str, str]:
    text = strip_reasoning_tags(text)
    if not text:
        raise ValueError("Empty text after stripping reasoning tags.")

    if not language or language == "auto":
        language = detect_spoken_language(text)

    eff_voice = voice_override or (settings or {}).get("assistant_voice") or "auto"
    provider = (settings or {}).get("tts_provider", "auto")
    if eff_voice in VIDEO_VOICE_PROFILES:
        prof = VIDEO_VOICE_PROFILES[eff_voice]
        provider = prof["provider"]
    elif eff_voice == "windows_sapi":
        provider = "windows_sapi"
    elif str(eff_voice).lower() in GEMINI_LIVE_VOICE_MAP:
        provider = "gemini_live"

    merged_cfg = dict(settings or {})
    is_local_only = str(merged_cfg.get("ai_brain_mode") or "auto").strip().lower() == "local_brain"
    if not is_local_only:
        try:
            from ai.mark_lviii_bridge import resolve_mark_lviii_credentials
            m_creds = resolve_mark_lviii_credentials(merged_cfg)
            for k in ("gemini_api_key", "elevenlabs_api_key", "elevenlabs_voice_id", "openai_api_key"):
                if not (merged_cfg.get(k) or "").strip() and m_creds.get(k):
                    merged_cfg[k] = m_creds[k]
        except Exception:
            pass
    g_key = (merged_cfg.get("gemini_api_key") or "").strip()
    oai_key = (merged_cfg.get("openai_api_key") or "").strip()
    e_key = (merged_cfg.get("elevenlabs_api_key") or "").strip()
    v_id = (merged_cfg.get("elevenlabs_voice_id") or "").strip()
    kokoro_model = ((settings or {}).get("kokoro_model_path") or "").strip()
    kokoro_voices = ((settings or {}).get("kokoro_voices_path") or "").strip()
    piper_bin = ((settings or {}).get("piper_binary_path") or "").strip()
    piper_model = pick_piper_model(language=language, explicit_path=((settings or {}).get("piper_model_path") or "").strip())
    edge_voice = _pick_edge_voice(language=language, voice_override=eff_voice)

    try:
        from ai.brain_router import is_online_fast
        net_ok = is_online_fast() if provider == "auto" else True
    except Exception:
        net_ok = True

    live_voice = GEMINI_LIVE_VOICE_MAP.get(str(eff_voice).lower(), (settings or {}).get("gemini_live_voice", "Charon"))
    if net_ok and (provider == "gemini_live" or (provider == "auto" and bool((settings or {}).get("gemini_live_enabled", False)))) and g_key:
        try:
            return synthesize_gemini_live_tts(text, g_key, voice_name=live_voice), f"gemini_live:{live_voice}"
        except Exception:
            if provider == "gemini_live" and not (settings or {}).get("tts_allow_fallback", True):
                raise

    if provider == "piper":
        return synthesize_piper(text, piper_bin, piper_model), "piper"
    if provider == "windows_sapi":
        return synthesize_windows_sapi(text), "windows_sapi"
    if provider == "gtts":
        return synthesize_gtts(text, language=language), "gtts"
    if provider == "kokoro":
        return synthesize_kokoro(text, kokoro_model, kokoro_voices), "kokoro"
    if provider == "openai_tts":
        oai_v = "nova" if eff_voice == "openai_nova" else "onyx"
        return synthesize_openai_tts(text, oai_key, voice=oai_v), "openai_tts"

    if (provider == "elevenlabs" or (provider == "auto" and net_ok)) and e_key and v_id:
        try:
            return synthesize_elevenlabs(text, e_key, v_id), "elevenlabs"
        except Exception:
            if provider == "elevenlabs":
                raise

    if (provider == "openai_tts" or (provider == "auto" and net_ok)) and oai_key:
        try:
            return synthesize_openai_tts(text, oai_key, voice="onyx"), "openai_tts"
        except Exception:
            if provider == "openai_tts":
                raise

    if provider in ("auto", "kokoro"):
        try:
            return synthesize_kokoro(text, kokoro_model, kokoro_voices), "kokoro"
        except Exception:
            pass

    if provider == "edge_tts" or (provider == "auto" and net_ok):
        try:
            prof = VIDEO_VOICE_PROFILES.get(eff_voice, {})
            return synthesize_edge_tts(
                text,
                voice=edge_voice,
                rate=prof.get("rate", "+0%"),
                pitch=prof.get("pitch", "-2Hz" if "Ava" not in edge_voice and "Uzma" not in edge_voice else "+0Hz"),
            ), f"edge_tts:{edge_voice}"
        except Exception:
            if provider == "edge_tts":
                raise

    if provider == "gtts" or (provider == "auto" and net_ok):
        try:
            return synthesize_gtts(text, language=language), "gtts"
        except Exception:
            pass

    if piper_model and os.path.exists(piper_model):
        try:
            return synthesize_piper(text, piper_bin, piper_model), "piper"
        except Exception:
            pass

    if platform.system() == "Windows":
        return synthesize_windows_sapi(text), "windows_sapi"

    raise RuntimeError("No working TTS provider available.")
