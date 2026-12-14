"""
utils/runtime_env.py
Cleanly separates Streamlit Cloud vs. Windows Desktop vs. Local Linux runtime capabilities,
resource limits, and real-time RAM/CPU telemetry.
"""

import os
import platform
from typing import Dict


def is_streamlit_cloud() -> bool:
    """Detect if running inside Streamlit Community Cloud / headless Linux container."""
    if os.environ.get("ARIA_FORCE_CLOUD", "").strip() == "1":
        return True
    if os.environ.get("STREAMLIT_SHARING_MODE") or os.environ.get("STREAMLIT_CLOUD"):
        return True
    if platform.system() != "Windows" and (
        os.path.exists("/mount/src") or os.environ.get("HOME", "") == "/home/adminuser"
    ):
        return True
    return False


def is_windows_desktop() -> bool:
    """Detect if running on a Windows Desktop environment."""
    return platform.system() == "Windows" and not is_streamlit_cloud()


def get_system_resources() -> Dict:
    """Return real CPU and RAM usage without requiring external paid services."""
    cpu_count = os.cpu_count() or 1
    ram_total_mb = 0.0
    ram_avail_mb = 0.0
    ram_used_pct = 0.0
    cpu_load_pct = 0.0

    # Try psutil if installed
    try:
        import psutil  # type: ignore

        vm = psutil.virtual_memory()
        ram_total_mb = round(vm.total / (1024 * 1024), 1)
        ram_avail_mb = round(vm.available / (1024 * 1024), 1)
        ram_used_pct = round(vm.percent, 1)
        cpu_load_pct = round(psutil.cpu_percent(interval=0.05), 1)
        return {
            "cpu_count": cpu_count,
            "cpu_load_pct": cpu_load_pct,
            "ram_total_mb": ram_total_mb,
            "ram_avail_mb": ram_avail_mb,
            "ram_used_pct": ram_used_pct,
        }
    except Exception:
        pass

    # Linux /proc/meminfo + getloadavg fallback
    if os.path.exists("/proc/meminfo"):
        try:
            mem = {}
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.split(":")
                    if len(parts) == 2:
                        val = parts[1].strip().split()[0]
                        mem[parts[0].strip()] = float(val)
            total_kb = mem.get("MemTotal", 0.0)
            avail_kb = mem.get("MemAvailable", mem.get("MemFree", 0.0))
            if total_kb > 0:
                ram_total_mb = round(total_kb / 1024.0, 1)
                ram_avail_mb = round(avail_kb / 1024.0, 1)
                ram_used_pct = round(((total_kb - avail_kb) / total_kb) * 100.0, 1)
        except Exception:
            pass

    if hasattr(os, "getloadavg"):
        try:
            load1 = os.getloadavg()[0]
            cpu_load_pct = round(min(100.0, (load1 / max(1, cpu_count)) * 100.0), 1)
        except Exception:
            pass

    return {
        "cpu_count": cpu_count,
        "cpu_load_pct": cpu_load_pct,
        "ram_total_mb": ram_total_mb,
        "ram_avail_mb": ram_avail_mb,
        "ram_used_pct": ram_used_pct,
    }


def get_runtime_profile() -> Dict:
    """Return environment-aware capabilities and safe concurrency limits."""
    cloud = is_streamlit_cloud()
    win = is_windows_desktop()
    if cloud:
        env_name = "streamlit_cloud"
        label = "Streamlit Cloud (Lightweight Web Mode)"
    elif win:
        env_name = "windows_desktop"
        label = "Windows Desktop (Full Power Mode)"
    else:
        env_name = "linux_local"
        label = f"{platform.system()} Local Studio"

    return {
        "environment": env_name,
        "label": label,
        "is_cloud": cloud,
        "is_windows": win,
        "max_concurrent_renders": 1 if cloud else 2,
        "max_concurrent_tasks": 2 if cloud else 4,
        "allow_desktop_automation": win,
        "allow_local_llama_auto": not cloud,
        "default_video_quality": "balanced" if cloud else "high_quality",
        "resources": get_system_resources(),
    }
