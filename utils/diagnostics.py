"""
utils/diagnostics.py
Real, non-simulated ARIA 7.0 PRO MAX Diagnostics across all subsystems.
Checks live Cloudflare /health + auth + models, environment, RAM/CPU,
FFmpeg, storage, Video Studio, and Task Queue status.
"""

import importlib.util
import os
import platform
import shutil
import time
from datetime import datetime
from typing import Dict, Optional

import requests

from utils.runtime_env import get_runtime_profile
from video_studio.ffmpeg_locator import find_ffmpeg_binary, find_ffprobe_binary


def _entry(ok: bool, status: str, detail: str) -> Dict:
    return {"ok": ok, "status": status, "detail": detail}


def probe_cloudflare_api(cf_url: str, cf_key: str = "", timeout: float = 4.0) -> Dict:
    """Perform a real live check of Cloudflare Worker /health and /v1/models auth."""
    clean = (cf_url or "").strip().rstrip("/")
    if not clean:
        return {
            "ok": False,
            "status": "NOT CONFIGURED",
            "detail": "Set Cloudflare API URL in Settings",
            "latency_ms": 0,
            "version": "",
            "auth_ok": False,
            "models_count": 0,
        }

    base_root = clean[:-3] if clean.endswith("/v1") else clean
    t0 = time.perf_counter()
    try:
        r = requests.get(f"{base_root}/health", timeout=timeout)
        latency_ms = int((time.perf_counter() - t0) * 1000)
        if r.status_code == 404:
            # Standard OpenAI-compatible providers (OpenRouter, Groq) expose /v1/models instead of /health
            headers = {"Authorization": f"Bearer {cf_key.strip()}"} if cf_key and cf_key.strip() else {}
            mr = requests.get(f"{clean}/models" if clean.endswith("/v1") else f"{clean}/v1/models", headers=headers, timeout=timeout)
            if mr.status_code == 200:
                mj = mr.json()
                mc = len(mj.get("data", []))
                return {
                    "ok": True,
                    "status": "READY",
                    "detail": f"OpenAI-Compatible Online ({latency_ms}ms) | {mc} models",
                    "latency_ms": latency_ms,
                    "version": "OpenAI-API",
                    "auth_ok": True,
                    "models_count": mc,
                }
        if r.status_code != 200:
            return {
                "ok": False,
                "status": "ERROR",
                "detail": f"/health HTTP {r.status_code} ({latency_ms}ms)",
                "latency_ms": latency_ms,
                "version": "",
                "auth_ok": False,
                "models_count": 0,
            }
        data = r.json() if r.headers.get("Content-Type", "").startswith("application/json") else {}
        version = str(data.get("version", "6.x"))
        auth_enabled = bool(data.get("auth_enabled", False))

        # Verify /v1/models authentication & model availability
        headers = {}
        if cf_key and cf_key.strip():
            headers["Authorization"] = f"Bearer {cf_key.strip()}"
        mr = requests.get(f"{base_root}/v1/models", headers=headers, timeout=timeout)
        if mr.status_code == 401:
            return {
                "ok": False,
                "status": "AUTH ERROR",
                "detail": f"Connected ({latency_ms}ms, v{version}) but ARIA_API_KEY rejected (HTTP 401)",
                "latency_ms": latency_ms,
                "version": version,
                "auth_ok": False,
                "models_count": 0,
            }
        models_count = 0
        if mr.status_code == 200:
            mj = mr.json()
            models_count = len(mj.get("data", []))
        return {
            "ok": True,
            "status": "READY",
            "detail": f"Online ({latency_ms}ms) | v{version} | Auth: {'OK' if (not auth_enabled or mr.status_code == 200) else 'WARN'} | {models_count} models",
            "latency_ms": latency_ms,
            "version": version,
            "auth_ok": mr.status_code == 200,
            "models_count": models_count,
        }
    except Exception as exc:
        return {
            "ok": False,
            "status": "OFFLINE",
            "detail": f"Unreachable: {str(exc)[:120]}",
            "latency_ms": 0,
            "version": "",
            "auth_ok": False,
            "models_count": 0,
        }


def run_health_checks(
    settings: Dict,
    db=None,
    screen_capture=None,
    mic_manager=None,
    window_mgr=None,
    gemini_client=None,
    task_manager=None,
    task_queue=None,
) -> Dict[str, Dict]:
    results: Dict[str, Dict] = {}
    profile = get_runtime_profile()
    res = profile["resources"]

    # 1. Runtime Environment & Compute Resources
    ram_info = (
        f"RAM {res['ram_avail_mb']:.0f}/{res['ram_total_mb']:.0f} MB ({res['ram_used_pct']}% used)"
        if res["ram_total_mb"] > 0
        else "RAM telemetry unavailable"
    )
    results["environment"] = _entry(
        True,
        "READY",
        f"{profile['label']} | Python {platform.python_version()} | {res['cpu_count']} CPU(s) @ {res['cpu_load_pct']}% | {ram_info}",
    )

    # 2. Database
    try:
        db_ok = bool(db and db.ping())
        results["memory_db"] = _entry(
            db_ok,
            "READY" if db_ok else "ERROR",
            "SQLite WAL database connected" if db_ok else "Database missing or unreachable",
        )
    except Exception as exc:
        results["memory_db"] = _entry(False, "ERROR", str(exc))

    # 3. Live Cloudflare AI API & Auth
    cf_url = (settings.get("secondary_llm_url") or "").strip()
    cf_key = (settings.get("secondary_llm_key") or "").strip()
    cf_probe = probe_cloudflare_api(cf_url, cf_key)
    results["cloudflare_ai"] = _entry(cf_probe["ok"], cf_probe["status"], cf_probe["detail"])

    # 4. Optional Gemini API
    g_key = (settings.get("gemini_api_key") or "").strip()
    if not g_key:
        results["gemini_api"] = _entry(True, "NOT CONFIGURED", "Optional fallback (Cloudflare AI primary)")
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

    # 5. FFmpeg & Video Studio
    ffmpeg_bin = find_ffmpeg_binary()
    ffprobe_bin = find_ffprobe_binary(ffmpeg_bin)
    has_pw = importlib.util.find_spec("playwright") is not None
    has_edge_tts = importlib.util.find_spec("edge_tts") is not None
    vs_ok = bool(ffmpeg_bin and has_edge_tts)
    results["video_studio"] = _entry(
        vs_ok,
        "READY" if vs_ok else "WARNING",
        f"FFmpeg={'OK' if ffmpeg_bin else 'MISSING'} | FFprobe={'OK' if ffprobe_bin else 'fallback'} | Playwright={'OK' if has_pw else 'missing'} | Edge-TTS={'OK' if has_edge_tts else 'missing'} | Max Renders={profile['max_concurrent_renders']}",
    )

    # 6. Storage / Disk Space
    try:
        free_gb = round(shutil.disk_usage(os.getcwd()).free / (1024 ** 3), 2)
        results["storage_disk"] = _entry(
            free_gb >= 0.5,
            "READY" if free_gb >= 0.5 else "WARNING",
            f"{free_gb} GB free",
        )
    except Exception as exc:
        results["storage_disk"] = _entry(False, "WARNING", str(exc))

    # 7. Task Queue Status
    if task_queue is not None:
        try:
            stats = task_queue.get_stats()
            results["task_queue"] = _entry(
                True,
                "READY",
                f"Running={stats['RUNNING']} | Queued={stats['QUEUED']} | Completed={stats['COMPLETED']} | Failed={stats['FAILED']} | Cancelled={stats['CANCELLED']}",
            )
        except Exception as exc:
            results["task_queue"] = _entry(False, "ERROR", str(exc))
    else:
        results["task_queue"] = _entry(True, "READY", "Queue initialized on demand")

    # 8. Windows Desktop Automation (separated cleanly from Cloud)
    if profile["is_cloud"]:
        results["windows_automation"] = _entry(True, "CLOUD MODE", "Disabled on Streamlit Cloud (Desktop-only feature)")
    elif profile["is_windows"] and window_mgr is not None:
        try:
            wins = window_mgr.enumerate_windows()
            results["windows_automation"] = _entry(True, "READY", f"{len(wins)} visible window(s)")
        except Exception as exc:
            results["windows_automation"] = _entry(False, "ERROR", str(exc))
    else:
        results["windows_automation"] = _entry(True, "DESKTOP OPTIONAL", "Active on Windows Desktop")

    return results


def format_diagnostic_report(results: Dict[str, Dict]) -> str:
    lines = [
        f"ARIA 7.0 PRO MAX Diagnostic Report ({datetime.now().strftime('%Y-%m-%d %H:%M:%S')})",
        "=" * 64,
    ]
    for k, v in results.items():
        st = v.get("status") or ("READY" if v.get("ok") else "WARNING")
        lines.append(f"[{st}] {k}: {v.get('detail', '')}")
    return "\n".join(lines)
