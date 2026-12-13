"""
ai/mark_lviii_bridge.py
Mark-LVIII Zero-Config AI, Voice-Key & Multi-Provider Bridge for ARIA 6.0 Pro.
- Automatically discovers Mark-LVIII's `config/api_keys.json` (inside ARIA's config/,
  sibling Mark-LVIII folders, Desktop/Documents/Downloads, or MARK_LVIII_DIR).
- Decrypts Mark-LVIII Windows DPAPI (`dpapi1:...` with APP_ID="Jarvis") secrets automatically.
- Reads Mark-LVIII's `providers.creds` (`llm_openai`, `tts_elevenlabs`, `sidecar`, `coding`)
  plus top-level keys (`gemini_api_key`, `openai_api_key`, `elevenlabs_api_key`) and env vars.
- Integrates Mark-LVIII Unicode script-drift guard (`ai.writing_guard`).
"""

import base64
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ai.multi_provider import OpenAICompatibleProvider
from ai.writing_guard import allows_cross_script, same_writing

MARK_LVIII_PROVIDER_PRESETS: Dict[str, str] = {
    "ollama": "http://127.0.0.1:11434/v1",
    "lmstudio": "http://127.0.0.1:1234/v1",
    "llamacpp": "http://127.0.0.1:8080/v1",
    "vllm": "http://127.0.0.1:8000/v1",
    "jan": "http://127.0.0.1:1337/v1",
    "openai": "https://api.openai.com/v1",
    "groq": "https://api.groq.com/openai/v1",
    "deepseek": "https://api.deepseek.com/v1",
    "mistral": "https://api.mistral.ai/v1",
    "xai": "https://api.x.ai/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "together": "https://api.together.xyz/v1",
    "cerebras": "https://api.cerebras.ai/v1",
    "minimax": "https://api.minimax.io/v1",
}

MARK_LVIII_GEMINI_LADDER: Tuple[str, ...] = (
    "gemini-3.5-flash",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-flash-latest",
    "gemini-3.5-flash-lite",
    "gemini-flash-lite-latest",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
)

_DPAPI_PREFIX = "dpapi1:"


def reveal_mark_lviii_secret(stored: Any, name: str = "gemini_api_key") -> str:
    """
    Reveals a plain or Mark-LVIII DPAPI-protected (`dpapi1:...`) secret value.
    Never raises; returns "" if unreadable.
    """
    if not isinstance(stored, str):
        return ""
    val = stored.strip()
    if not val:
        return ""
    if not val.startswith(_DPAPI_PREFIX):
        if val.startswith("aead1:"):
            return ""
        return val
    if sys.platform != "win32":
        return ""
    try:
        import ctypes
        from ctypes import wintypes

        class _Blob(ctypes.Structure):
            _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]

        crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        raw = base64.b64decode(val[len(_DPAPI_PREFIX):], validate=True)
        in_buf = ctypes.create_string_buffer(raw, len(raw))
        in_blob = _Blob(len(raw), ctypes.cast(in_buf, ctypes.POINTER(ctypes.c_char)))

        for app_id in ("Jarvis", "assistant", "ARIA"):
            ent_bytes = f"{app_id}|{name}".encode("utf-8")
            ent_buf = ctypes.create_string_buffer(ent_bytes, len(ent_bytes))
            ent_blob = _Blob(len(ent_bytes), ctypes.cast(ent_buf, ctypes.POINTER(ctypes.c_char)))
            out_blob = _Blob()
            ok = crypt32.CryptUnprotectData(
                ctypes.byref(in_blob),
                None,
                ctypes.byref(ent_blob),
                None,
                None,
                0x1,
                ctypes.byref(out_blob),
            )
            if ok:
                try:
                    return ctypes.string_at(out_blob.pbData, out_blob.cbData).decode("utf-8").strip()
                finally:
                    kernel32.LocalFree(out_blob.pbData)
    except Exception:
        pass
    return ""


def _candidate_api_keys_paths(extra_paths: Optional[List[str]] = None) -> List[Path]:
    project_root = Path(__file__).resolve().parent.parent
    candidates: List[Path] = [
        Path("config/api_keys.json"),
        project_root / "config" / "api_keys.json",
    ]
    for env_dir_key in ("MARK_LVIII_DIR", "JARVIS_DIR"):
        ed = os.environ.get(env_dir_key, "").strip()
        if ed:
            candidates.append(Path(ed) / "config" / "api_keys.json")

    for ep in extra_paths or []:
        if ep:
            p = Path(ep)
            candidates.append(p / "config" / "api_keys.json" if p.is_dir() else p)

    # Check sibling / parent folders (e.g. ../Mark-LVIII-main, ../Mark-LVIII, ../Jarvis)
    for base in (Path.cwd().parent, project_root.parent, project_root.parent.parent):
        for name in ("Mark-LVIII-main", "Mark-LVIII", "Mark_LVIII", "Jarvis", "JARVIS"):
            candidates.append(base / name / "config" / "api_keys.json")

    # Shallow scan in user profile folders on desktop/documents/downloads
    home = Path.home()
    for folder in (
        home,
        home / "Desktop",
        home / "Documents",
        home / "Downloads",
        home / "OneDrive" / "Desktop",
    ):
        try:
            if not folder.exists() or not folder.is_dir():
                continue
            for pat in ("Mark-LVIII*", "Mark_LVIII*", "Jarvis*", "JARVIS*"):
                for match in folder.glob(pat):
                    if match.is_dir():
                        candidates.append(match / "config" / "api_keys.json")
        except Exception:
            continue

    # Deduplicate preserving order
    unique: List[Path] = []
    seen = set()
    for c in candidates:
        try:
            key = str(c.resolve())
        except Exception:
            key = str(c)
        if key not in seen:
            seen.add(key)
            unique.append(c)
    return unique


_API_KEYS_CACHE: Dict[Tuple[str, ...], Tuple[float, Dict]] = {}
_CACHE_TTL_SEC = 60.0


def clear_credential_cache() -> None:
    _API_KEYS_CACHE.clear()


def _find_api_keys_json(extra_paths: Optional[List[str]] = None) -> Dict:
    import time as _time
    cache_key = tuple(str(x) for x in (extra_paths or []))
    now = _time.monotonic()
    cached = _API_KEYS_CACHE.get(cache_key)
    if cached and (now - cached[0]) < _CACHE_TTL_SEC:
        return cached[1]
    for p in _candidate_api_keys_paths(extra_paths):
        try:
            if p.exists() and p.is_file():
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    _API_KEYS_CACHE[cache_key] = (now, data)
                    return data
        except Exception:
            continue
    _API_KEYS_CACHE[cache_key] = (now, {})
    return {}


def resolve_mark_lviii_credentials(
    settings_manager=None,
    extra_paths: Optional[List[str]] = None,
) -> Dict[str, str]:
    """
    Resolves Gemini key, OpenAI/ElevenLabs TTS keys, and OpenAI-compatible provider config from:
    1. ARIA settings_manager (dict or SettingsManager)
    2. Auto-discovered Mark-LVIII config/api_keys.json (including dpapi1: secrets & providers.creds)
    3. Environment variables
    """
    def _sget(key: str, default: str = "") -> str:
        if settings_manager is not None:
            try:
                val = settings_manager.get(key, "")
                if val:
                    return str(val).strip()
            except Exception:
                pass
        return default

    ml_dir = _sget("mark_lviii_dir")
    paths = list(extra_paths or [])
    if ml_dir:
        paths.insert(0, ml_dir)
    cfg = _find_api_keys_json(extra_paths=paths)

    gemini_key = (
        _sget("gemini_api_key")
        or reveal_mark_lviii_secret(cfg.get("gemini_api_key"), "gemini_api_key")
        or reveal_mark_lviii_secret(cfg.get("google_api_key"), "google_api_key")
        or os.environ.get("GEMINI_API_KEY", "").strip()
        or os.environ.get("GOOGLE_API_KEY", "").strip()
    )

    elevenlabs_key = (
        _sget("elevenlabs_api_key")
        or reveal_mark_lviii_secret(cfg.get("elevenlabs_api_key"), "elevenlabs_api_key")
        or os.environ.get("ELEVENLABS_API_KEY", "").strip()
    )
    elevenlabs_voice_id = (
        _sget("elevenlabs_voice_id")
        or str(cfg.get("elevenlabs_voice_id") or "").strip()
        or os.environ.get("ELEVENLABS_VOICE_ID", "").strip()
    )
    openai_key = (
        _sget("openai_api_key")
        or reveal_mark_lviii_secret(cfg.get("openai_api_key"), "openai_api_key")
        or os.environ.get("OPENAI_API_KEY", "").strip()
    )

    # Mark-LVIII providers block (both modern providers.creds and legacy providers.openai_compat)
    prov_cfg = cfg.get("providers") if isinstance(cfg.get("providers"), dict) else {}
    creds_map = prov_cfg.get("creds") if isinstance(prov_cfg.get("creds"), dict) else {}

    # Check providers.creds.tts_elevenlabs or providers.tts_elevenlabs
    el_block = creds_map.get("tts_elevenlabs") or prov_cfg.get("tts_elevenlabs")
    if isinstance(el_block, dict):
        if not elevenlabs_key:
            elevenlabs_key = reveal_mark_lviii_secret(el_block.get("api_key"), "providers.creds.tts_elevenlabs.api_key") or reveal_mark_lviii_secret(el_block.get("api_key"), "api_key")
        if not elevenlabs_voice_id:
            elevenlabs_voice_id = str(el_block.get("voice_id") or "").strip()

    # Check providers.creds.llm_gemini
    gem_block = creds_map.get("llm_gemini")
    if not gemini_key and isinstance(gem_block, dict):
        gemini_key = reveal_mark_lviii_secret(gem_block.get("api_key"), "providers.creds.llm_gemini.api_key") or reveal_mark_lviii_secret(gem_block.get("api_key"), "api_key")

    sec_url = _sget("secondary_llm_url")
    sec_model = _sget("secondary_llm_model")
    sec_key = _sget("secondary_llm_key")

    if not (sec_url and sec_model):
        # 1. Check Mark-LVIII sidecar / coding / llm_openai in providers.creds
        sidecar_id = str(prov_cfg.get("sidecar") or prov_cfg.get("coding") or "").strip()
        for cid in (sidecar_id, "llm_openai", "openai_compat"):
            if cid and isinstance(creds_map.get(cid), dict):
                oc = creds_map[cid]
                sec_url = str(oc.get("base_url") or oc.get("url") or "").strip()
                sec_model = str(oc.get("model") or "").strip()
                sec_key = reveal_mark_lviii_secret(oc.get("api_key"), f"providers.creds.{cid}.api_key") or reveal_mark_lviii_secret(oc.get("api_key"), "api_key")
                if sec_url and sec_model:
                    break

    if not (sec_url and sec_model):
        llm_prov = str(cfg.get("llm_provider") or "").strip().lower()
        if llm_prov in MARK_LVIII_PROVIDER_PRESETS:
            sec_url = str(cfg.get("llm_url") or MARK_LVIII_PROVIDER_PRESETS[llm_prov]).strip()
            sec_model = str(cfg.get("llm_model") or "").strip()
            sec_key = reveal_mark_lviii_secret(cfg.get("llm_api_key"), "llm_api_key")
        elif isinstance(prov_cfg.get("openai_compat"), dict):
            oc = prov_cfg["openai_compat"]
            sec_url = str(oc.get("base_url") or "").strip()
            sec_model = str(oc.get("model") or "").strip()
            sec_key = reveal_mark_lviii_secret(oc.get("api_key"), "api_key")

    # Env fallbacks for fast cloud providers
    if not (sec_url and sec_key):
        for env_k, pname, def_model in (
            ("GROQ_API_KEY", "groq", "llama-3.3-70b-versatile"),
            ("OPENAI_API_KEY", "openai", "gpt-4o-mini"),
            ("DEEPSEEK_API_KEY", "deepseek", "deepseek-chat"),
            ("OPENROUTER_API_KEY", "openrouter", "google/gemini-2.5-flash"),
        ):
            ev = os.environ.get(env_k, "").strip()
            if ev:
                sec_url = MARK_LVIII_PROVIDER_PRESETS[pname]
                sec_key = ev
                sec_model = sec_model or def_model
                break

    if not openai_key and sec_url == MARK_LVIII_PROVIDER_PRESETS["openai"] and sec_key:
        openai_key = sec_key

    return {
        "gemini_api_key": gemini_key,
        "elevenlabs_api_key": elevenlabs_key,
        "elevenlabs_voice_id": elevenlabs_voice_id,
        "openai_api_key": openai_key,
        "secondary_llm_url": sec_url,
        "secondary_llm_model": sec_model,
        "secondary_llm_key": sec_key,
    }


def hydrate_settings_from_mark_lviii(target_cache: Dict[str, Any], extra_paths: Optional[List[str]] = None) -> Dict[str, str]:
    """
    Populates blank API/AI fields in `target_cache` from Mark-LVIII's config/api_keys.json
    so the user never has to re-enter keys manually in ARIA.
    """
    creds = resolve_mark_lviii_credentials(target_cache, extra_paths=extra_paths)
    for k, v in creds.items():
        if v and not str(target_cache.get(k) or "").strip():
            target_cache[k] = v
    return creds


def check_script_drift(prompt: str, reply: str) -> bool:
    """Returns True if reply unexpectedly drifted to a different Unicode writing system."""
    if not reply or allows_cross_script(prompt):
        return False
    return not same_writing(prompt, reply)


def generate_via_mark_lviii_secondary(
    creds: Dict[str, str],
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.35,
    max_tokens: int = 8192,
) -> Tuple[str, str]:
    sec_url = creds.get("secondary_llm_url", "").strip()
    sec_model = creds.get("secondary_llm_model", "").strip()
    sec_key = creds.get("secondary_llm_key", "").strip()
    if not (sec_url and sec_model):
        raise RuntimeError("No Mark-LVIII secondary OpenAI-compatible provider configured.")
    provider = OpenAICompatibleProvider()
    return provider.generate(
        base_url=sec_url,
        api_key=sec_key,
        model_name=sec_model,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=temperature,
        max_tokens=max_tokens,
    )
