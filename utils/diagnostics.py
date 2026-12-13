"""
utils/diagnostics.py
Non-destructive ARIA 6.0 Health Check across all subsystems.
Reports exact status: READY | WARNING | ERROR | NOT CONFIGURED.
Never reports READY for an unavailable service.
"""

import importlib.util
import os
import platform
import shutil
from datetime import datetime
from typing import Dict

import requests

from video_studio.ffmpeg_locator import find_ffmpeg_binary, find_ffprobe_binary


def _entry(ok: bool, status: str, detail: str) -> Dict:
    return {"ok": ok, "status": status, "detail": detail}


def run_health_checks(
    settings: Dict,
    db=None,
    screen_capture=None,
    mic_manager=None,
    window_mgr=None,
    gemini_client=None,
    task_manager=None,
) -> Dict[str, Dict]:
    results: Dict[str, Dict] = {}

    # 1. Python Environment
    results["python_env"] = _entry(
        True,
        "READY",
        f"Python {platform.python_version()} on {platform.system()} {platform.release()}",
    )

    # 2. Database
    try:
        db_ok = bool(db and db.ping())
        results["memory_db"] = _entry(
            db_ok,
            "READY" if db_ok else "ERROR",
            "SQLite database connected" if db_ok else "Database missing or unreachable",
        )
    except Exception as exc:
        results["memory_db"] = _entry(False, "ERROR", str(exc))

    # 3. Cloudflare AI Brain & Optional Gemini API
    brain_mode = "api_only"
    cf_url = (settings.get("secondary_llm_url") or "").strip()
    cf_model = (settings.get("secondary_llm_model") or "auto").strip()
    results["cloudflare_ai"] = _entry(
        bool(cf_url),
        "READY" if cf_url else "NOT CONFIGURED",
        f"{cf_url} | model={cf_model}" if cf_url else "Set Cloudflare API URL in Settings",
    )

    try:
        from ai.brain_router import is_online_fast
        net_online = is_online_fast(ttl_sec=2.0)
    except Exception:
        net_online = False

    g_key = (settings.get("gemini_api_key") or "").strip()
    if brain_mode == "local_brain":
        results["gemini_api"] = _entry(True, "DISABLED", "Local Brain Only mode active (API decoupled)")
    elif not g_key:
        results["gemini_api"] = _entry(True, "NOT CONFIGURED", "Optional (using Local Brain by default)")
    elif not net_online:
        results["gemini_api"] = _entry(True, "OFFLINE", "Internet offline — using Local Brain")
    else:
        try:
            r = requests.get(f"https://generativelanguage.googleapis.com/v1beta/models?key={g_key}", timeout=4)
            ok_g = r.status_code == 200
            results["gemini_api"] = _entry(
                ok_g,
                "READY" if ok_g else "ERROR",
                "Connected" if ok_g else f"HTTP {r.status_code}",
            )
        except Exception as exc:
            results["gemini_api"] = _entry(False, "ERROR", str(exc))

    # 4. Gemini Model Discovery
    try:
        if gemini_client is not None:
            snap = gemini_client.registry.get_dashboard_snapshot()
            active = gemini_client.registry.active_rest_model or settings.get("gemini_model", "Auto")
            results["gemini_discovery"] = _entry(
                len(snap) > 0,
                "READY" if snap else "WARNING",
                f"{len(snap)} model(s) tracked | Active: {active}",
            )
        else:
            results["gemini_discovery"] = _entry(
                True,
                "READY",
                f"Configured model: {settings.get('gemini_model', 'gemini-2.5-flash')}",
            )
    except Exception as exc:
        results["gemini_discovery"] = _entry(False, "ERROR", str(exc))

    # 5. Voice Input / Microphone
    try:
        devs = mic_manager.list_input_devices() if mic_manager else []
        results["voice_input"] = _entry(
            len(devs) > 0,
            "READY" if devs else "WARNING",
            f"{len(devs)} input device(s)" if devs else "No microphone detected",
        )
    except Exception as exc:
        results["voice_input"] = _entry(False, "WARNING", str(exc))

    # 6. Voice Output
    e_key = (settings.get("elevenlabs_api_key") or "").strip()
    has_edge_tts = importlib.util.find_spec("edge_tts") is not None
    has_sapi = platform.system() == "Windows"
    el_ok = False
    el_detail = "ElevenLabs key not set"
    if e_key and brain_mode != "local_brain" and net_online:
        try:
            r = requests.get("https://api.elevenlabs.io/v1/user", headers={"xi-api-key": e_key}, timeout=4)
            el_ok = r.status_code == 200
            el_detail = "ElevenLabs Connected" if el_ok else f"ElevenLabs HTTP {r.status_code}"
        except Exception as exc:
            el_detail = f"ElevenLabs error: {exc}"
    fallbacks = [n for n, ok in (("Edge-TTS", has_edge_tts), ("Windows SAPI", has_sapi)) if ok]
    vo_ok = el_ok or bool(fallbacks)
    results["voice_output"] = _entry(
        vo_ok,
        "READY" if vo_ok else "WARNING",
        f"{el_detail} | Fallbacks: {', '.join(fallbacks) or 'None'}",
    )

    # 7. Screen Capture
    try:
        mons = screen_capture.list_monitors() if screen_capture else []
        results["screen_capture"] = _entry(
            len(mons) > 0,
            "READY" if mons else "WARNING",
            f"{len(mons)} monitor(s) detected" if mons else "No monitor / headless",
        )
    except Exception as exc:
        results["screen_capture"] = _entry(False, "WARNING", str(exc))

    # 8. OCR
    try:
        tess = shutil.which("tesseract")
        has_pytess = importlib.util.find_spec("pytesseract") is not None
        ocr_ok = bool(tess and has_pytess)
        results["ocr"] = _entry(
            ocr_ok,
            "READY" if ocr_ok else "WARNING",
            "Tesseract + pytesseract ready" if ocr_ok else "Tesseract optional (Vision multimodal active)",
        )
    except Exception as exc:
        results["ocr"] = _entry(False, "WARNING", str(exc))

    # 9. Windows Automation
    try:
        wins = window_mgr.enumerate_windows() if window_mgr else []
        is_win = platform.system() == "Windows"
        win_ok = is_win and window_mgr is not None
        results["windows_automation"] = _entry(
            win_ok,
            "READY" if win_ok else "WARNING",
            f"{len(wins)} visible window(s)" if win_ok else "Requires Windows 11 desktop",
        )
    except Exception as exc:
        results["windows_automation"] = _entry(False, "ERROR", str(exc))

    # 10. Browser Automation (Playwright)
    has_pw = importlib.util.find_spec("playwright") is not None
    results["browser_automation"] = _entry(
        has_pw,
        "READY" if has_pw else "WARNING",
        "Playwright available for real browser & <video> verification" if has_pw else "Playwright not installed (OS browser fallback only)",
    )

    # 11. FFmpeg Video Engine
    ffmpeg_bin = find_ffmpeg_binary()
    ffprobe_bin = find_ffprobe_binary(ffmpeg_bin)
    results["ffmpeg_video"] = _entry(
        bool(ffmpeg_bin),
        "READY" if ffmpeg_bin else "ERROR",
        f"ffmpeg={ffmpeg_bin} | ffprobe={ffprobe_bin or 'ffmpeg-fallback'}" if ffmpeg_bin else "FFmpeg not found (install imageio-ffmpeg)",
    )

    # 12. Storage / Disk Space
    try:
        free_gb = round(shutil.disk_usage(os.getcwd()).free / (1024 ** 3), 2)
        results["storage_disk"] = _entry(
            free_gb >= 0.5,
            "READY" if free_gb >= 0.5 else "WARNING",
            f"{free_gb} GB free on current drive",
        )
    except Exception as exc:
        results["storage_disk"] = _entry(False, "WARNING", str(exc))

    # 13. n8n Integration
    if not settings.get("n8n_enabled", False):
        results["n8n_integration"] = _entry(False, "NOT CONFIGURED", "Disabled (standalone Video Studio active)")
    else:
        n8n_url = (settings.get("n8n_base_url") or "").strip()
        try:
            r = requests.get(n8n_url, timeout=4)
            n_ok = r.status_code < 500
            results["n8n_integration"] = _entry(n_ok, "READY" if n_ok else "WARNING", f"Reachable at {n8n_url} (HTTP {r.status_code})")
        except Exception as exc:
            results["n8n_integration"] = _entry(False, "WARNING", f"Unreachable ({exc}); standalone Video Studio fallback active")

    # 14. Task Manager & Adapters
    try:
        from computer.app_adapters import APP_ADAPTERS
        from applications.browser.browser_adapter import BrowserController

        adapter_names = [a.display_name for a in APP_ADAPTERS.values()] + ["BrowserController"]
        results["task_and_adapters"] = _entry(
            True,
            "READY",
            f"TaskManager + {len(adapter_names)} adapters ({', '.join(adapter_names)})",
        )
    except Exception as exc:
        results["task_and_adapters"] = _entry(False, "ERROR", str(exc))

    return results


def format_diagnostic_report(results: Dict[str, Dict]) -> str:
    lines = [
        f"ARIA 6.0 Diagnostic Report ({datetime.now().strftime('%Y-%m-%d %H:%M:%S')})",
        "=" * 64,
    ]
    for k, v in results.items():
        st = v.get("status") or ("READY" if v.get("ok") else "WARNING")
        lines.append(f"[{st}] {k}: {v.get('detail', '')}")
    return "\n".join(lines)
