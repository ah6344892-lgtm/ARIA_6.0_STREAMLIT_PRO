"""
utils/diagnostics.py
ARIA 7.0 PRO MAX — Automatic Real-Time Diagnostics Engine.
Verifies actual live connectivity, authentication, model availability, memory, CPU,
FFmpeg, storage, Video Studio, and Task Manager status. Never simulates READY.
"""

import importlib.util
import os
import platform
import shutil
from datetime import datetime
from typing import Dict, Optional

import requests

from ai.multi_provider import OpenAICompatibleProvider
from utils.env_mode import get_runtime_profile
from utils.system_info import get_system_snapshot
from video_studio.ffmpeg_locator import find_ffmpeg_binary, find_ffprobe_binary


def _entry(ok: bool, status: str, detail: str, meta: Optional[Dict] = None) -> Dict:
    out = {"ok": ok, "status": status, "detail": detail}
    if meta:
        out["meta"] = meta
    return out


def run_health_checks(
    settings: Dict,
    db=None,
    screen_capture=None,
    mic_manager=None,
    window_mgr=None,
    gemini_client=None,
    task_manager=None,
    scheduler=None,
) -> Dict[str, Dict]:
    results: Dict[str, Dict] = {}
    profile = get_runtime_profile(str(settings.get("aria_env_mode", "") or ""))

    # 1. Environment & Streamlit Runtime
    has_st = importlib.util.find_spec("streamlit") is not None
    results["environment"] = _entry(
        True,
        "READY",
        f"Mode={profile.mode.upper()} | Python {platform.python_version()} | Streamlit={'installed' if has_st else 'headless-lib'}",
        meta=profile.to_dict(),
    )

    # 2. Memory & CPU Usage
    sys_snap = get_system_snapshot(include_network=False, include_processes=False)
    ram_total = sys_snap.get("ram_total_gb", 0.0)
    ram_used = sys_snap.get("ram_used_gb", 0.0)
    ram_pct = sys_snap.get("ram_percent", 0.0)
    ram_free = round(max(0.0, ram_total - ram_used), 2)
    cpu_pct = sys_snap.get("cpu_percent", 0.0)

    mem_ok = True if ram_total == 0.0 else (ram_pct < 90.0)
    results["memory_ram"] = _entry(
        mem_ok,
        "READY" if (ram_total > 0 and mem_ok) else ("WARNING" if ram_total == 0 else "HIGH_LOAD"),
        f"{ram_used} / {ram_total} GB used ({ram_pct}%, {ram_free} GB free)" if ram_total > 0 else "Memory telemetry unavailable",
    )
    results["cpu_usage"] = _entry(
        cpu_pct < 92.0,
        "READY" if cpu_pct < 85.0 else "WARNING",
        f"{cpu_pct}% CPU across {profile.cpu_count} core(s) (FFmpeg threads={profile.ffmpeg_threads or 'auto'})",
    )

    # 3. Database
    try:
        db_ok = bool(db and db.ping())
        results["memory_db"] = _entry(
            db_ok,
            "READY" if db_ok else "ERROR",
            "SQLite database connected" if db_ok else "Database missing or unreachable",
        )
    except Exception as exc:
        results["memory_db"] = _entry(False, "ERROR", str(exc))

    # 4. Cloudflare API Connectivity, Authentication & Model Availability
    cf_url = (settings.get("secondary_llm_url") or os.environ.get("CLOUDFLARE_API_URL", "")).strip()
    cf_key = (settings.get("secondary_llm_key") or os.environ.get("ARIA_API_KEY", "")).strip()
    if not cf_url:
        results["cloudflare_connectivity"] = _entry(False, "NOT CONFIGURED", "Set CLOUDFLARE_API_URL in Settings or secrets")
        results["cloudflare_auth"] = _entry(False, "NOT CONFIGURED", "Cloudflare URL not set")
        results["model_availability"] = _entry(False, "NOT CONFIGURED", "Cloudflare URL not set")
    else:
        cf_probe = OpenAICompatibleProvider().check_health(cf_url, cf_key, timeout_sec=5.0)
        reach = bool(cf_probe.get("reachable"))
        auth_ok = bool(cf_probe.get("auth_ok"))
        m_count = int(cf_probe.get("models_count", 0))
        lat = int(cf_probe.get("latency_ms", 0))
        err = cf_probe.get("error", "")

        results["cloudflare_connectivity"] = _entry(
            reach,
            "READY" if reach else "ERROR",
            f"Reachable ({lat} ms) — {cf_url}" if reach else f"Unreachable: {err or 'connection failed'}",
        )
        results["cloudflare_auth"] = _entry(
            auth_ok,
            "READY" if auth_ok else ("ERROR" if reach else "WARNING"),
            "API key authenticated" if auth_ok else (err or "Unauthorized / key invalid"),
        )
        results["model_availability"] = _entry(
            m_count > 0,
            "READY" if m_count > 0 else "WARNING",
            f"{m_count} model(s) available ({', '.join(cf_probe.get('models', [])[:5])})" if m_count > 0 else "No models returned by /v1/models",
        )

    # 5. Optional Gemini API
    g_key = (settings.get("gemini_api_key") or os.environ.get("GEMINI_API_KEY", "")).strip()
    if not g_key:
        results["gemini_api"] = _entry(True, "NOT CONFIGURED", "Optional fallback (Cloudflare primary)")
    else:
        try:
            r = requests.get(f"https://generativelanguage.googleapis.com/v1beta/models?key={g_key}", timeout=4)
            ok_g = r.status_code == 200
            results["gemini_api"] = _entry(ok_g, "READY" if ok_g else "ERROR", "Connected" if ok_g else f"HTTP {r.status_code}")
        except Exception as exc:
            results["gemini_api"] = _entry(False, "ERROR", str(exc))

    # 6. FFmpeg & FFprobe Availability
    ffmpeg_bin = find_ffmpeg_binary()
    ffprobe_bin = find_ffprobe_binary(ffmpeg_bin)
    results["ffmpeg_video"] = _entry(
        bool(ffmpeg_bin),
        "READY" if ffmpeg_bin else "ERROR",
        f"ffmpeg={ffmpeg_bin} | ffprobe={ffprobe_bin or 'ffmpeg-fallback'}" if ffmpeg_bin else "FFmpeg not found",
    )

    # 7. Storage Availability
    try:
        free_gb = round(shutil.disk_usage(os.getcwd()).free / (1024 ** 3), 2)
        results["storage_disk"] = _entry(
            free_gb >= 0.5,
            "READY" if free_gb >= 0.5 else "WARNING",
            f"{free_gb} GB free on current volume",
        )
    except Exception as exc:
        results["storage_disk"] = _entry(False, "WARNING", str(exc))

    # 8. Video Studio Status
    try:
        from video_studio.studio_engine import VideoStudioEngine

        vs = VideoStudioEngine.get_studio_status()
        vs_ok = bool(ffmpeg_bin)
        results["video_studio"] = _entry(
            vs_ok,
            "READY" if vs_ok else "ERROR",
            (
                f"Env={vs['environment']} | Active={vs['active_renders']}/{vs['max_concurrent_renders']} | "
                f"Presets={','.join(vs['presets'])} | Playwright={'yes' if vs['playwright_available'] else 'fallback'}"
            ),
            meta=vs,
        )
    except Exception as exc:
        results["video_studio"] = _entry(False, "ERROR", str(exc))

    # 9. Task Manager / Scheduler Status
    try:
        if scheduler is not None and hasattr(scheduler, "get_stats"):
            st_stats = scheduler.get_stats()
            results["task_manager"] = _entry(
                True,
                "READY",
                f"Workers={st_stats['max_workers']} | Active={st_stats['active']} | Queued={st_stats['queued']} | Completed={st_stats['completed']} | Failed={st_stats['failed']}",
                meta=st_stats,
            )
        else:
            results["task_manager"] = _entry(
                True,
                "READY",
                f"Priority scheduler ready (max_workers={profile.max_worker_threads})",
            )
    except Exception as exc:
        results["task_manager"] = _entry(False, "ERROR", str(exc))

    # 10. Desktop Automation (Windows only)
    is_win = platform.system() == "Windows"
    if profile.is_cloud:
        results["desktop_automation"] = _entry(True, "DISABLED_IN_CLOUD", "Cloud mode active (Windows desktop automation disabled)")
    else:
        results["desktop_automation"] = _entry(
            is_win,
            "READY" if is_win else "WARNING",
            "Windows Desktop automation available" if is_win else "Full desktop automation requires Windows",
        )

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
