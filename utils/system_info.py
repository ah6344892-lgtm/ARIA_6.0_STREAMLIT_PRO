"""
utils/system_info.py
Lightweight system metrics & running process telemetry optimized for Windows 11 i5 / 20GB RAM.
Includes CPU, RAM, Disk free GB, cached GPU detection, top processes, and internet check.
"""

import os
import platform
import shutil
import socket
from typing import Dict, List

_CACHED_GPU: str = ""


def detect_gpu_summary() -> str:
    global _CACHED_GPU
    if _CACHED_GPU:
        return _CACHED_GPU
    if platform.system() != "Windows":
        _CACHED_GPU = "CPU / Standard Display"
        return _CACHED_GPU
    try:
        from utils.subprocess_utils import run_safe_command

        res = run_safe_command(
            ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_VideoController).Name -join ' | '"],
            timeout=3.0,
        )
        if res.ok and res.stdout.strip():
            _CACHED_GPU = res.stdout.strip()
            return _CACHED_GPU
    except Exception:
        pass
    _CACHED_GPU = "Intel/AMD Hybrid (CPU Fallback)"
    return _CACHED_GPU


def check_internet_online(timeout: float = 1.5) -> bool:
    try:
        with socket.create_connection(("1.1.1.1", 53), timeout=timeout):
            return True
    except OSError:
        return False


def _fallback_mem_gb() -> tuple:
    try:
        if os.path.exists("/proc/meminfo"):
            info = {}
            with open("/proc/meminfo", "r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) >= 2:
                        info[parts[0].rstrip(":")] = int(parts[1]) * 1024
            total = info.get("MemTotal", 0)
            avail = info.get("MemAvailable", info.get("MemFree", 0))
            if total > 0:
                used = max(0, total - avail)
                pct = round((used / total) * 100.0, 1)
                return pct, round(used / (1024 ** 3), 2), round(total / (1024 ** 3), 2)
    except Exception:
        pass
    return 0.0, 0.0, 0.0


def get_top_processes(limit: int = 8) -> List[Dict]:
    try:
        import psutil  # type: ignore

        procs: List[Dict] = []
        for p in psutil.process_iter(["pid", "name", "memory_info"]):
            try:
                info = p.info
                mem_mb = round((info.get("memory_info").rss if info.get("memory_info") else 0) / (1024 * 1024), 1)
                procs.append(
                    {
                        "pid": info.get("pid", 0),
                        "name": (info.get("name") or "process")[:24],
                        "ram_mb": mem_mb,
                    }
                )
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        procs.sort(key=lambda x: x["ram_mb"], reverse=True)
        return procs[:limit]
    except ImportError:
        return [{"pid": os.getpid(), "name": "python (ARIA 6.0)", "ram_mb": 0.0}]


def get_system_snapshot(include_network: bool = False, include_processes: bool = False) -> Dict:
    try:
        import psutil  # type: ignore

        mem = psutil.virtual_memory()
        disk = psutil.disk_usage(os.getcwd())
        cpu_pct = psutil.cpu_percent(interval=None)
        ram_pct = mem.percent
        ram_used_gb = round(mem.used / (1024 ** 3), 2)
        ram_total_gb = round(mem.total / (1024 ** 3), 2)
        disk_pct = disk.percent
        disk_free_gb = round(disk.free / (1024 ** 3), 2)
    except ImportError:
        usage = shutil.disk_usage(os.getcwd())
        disk_pct = round((usage.used / usage.total) * 100.0, 1) if usage.total else 0.0
        disk_free_gb = round(usage.free / (1024 ** 3), 2)
        ram_pct, ram_used_gb, ram_total_gb = _fallback_mem_gb()
        cpu_pct = 0.0

    snap = {
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "cpu_percent": cpu_pct,
        "ram_percent": ram_pct,
        "ram_used_gb": ram_used_gb,
        "ram_total_gb": ram_total_gb,
        "disk_percent": disk_pct,
        "disk_free_gb": disk_free_gb,
        "gpu": detect_gpu_summary(),
    }
    if include_network:
        snap["internet_online"] = check_internet_online()
    if include_processes:
        snap["top_processes"] = get_top_processes(limit=8)
    return snap
