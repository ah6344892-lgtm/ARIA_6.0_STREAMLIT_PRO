"""
utils/env_mode.py
ARIA 7.0 PRO MAX — Environment & Resource Profile Detection.
Cleanly separates Streamlit Cloud (resource-capped, web-first) vs. Windows Desktop
(full Video Studio, local FFmpeg, desktop automation, full system resources).
"""

import os
import platform
from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class RuntimeProfile:
    mode: str  # "cloud" | "desktop"
    is_cloud: bool
    is_desktop: bool
    os_name: str
    cpu_count: int
    max_worker_threads: int
    max_concurrent_renders: int
    ffmpeg_threads: int
    default_video_preset: str  # "economy" | "balanced" | "high_quality"
    desktop_automation_enabled: bool
    allow_auto_local_brain_download: bool
    max_upload_mb: int

    def to_dict(self) -> dict:
        return {
            "mode": self.mode,
            "is_cloud": self.is_cloud,
            "is_desktop": self.is_desktop,
            "os_name": self.os_name,
            "cpu_count": self.cpu_count,
            "max_worker_threads": self.max_worker_threads,
            "max_concurrent_renders": self.max_concurrent_renders,
            "ffmpeg_threads": self.ffmpeg_threads,
            "default_video_preset": self.default_video_preset,
            "desktop_automation_enabled": self.desktop_automation_enabled,
            "allow_auto_local_brain_download": self.allow_auto_local_brain_download,
            "max_upload_mb": self.max_upload_mb,
        }


def detect_environment_mode(override: str = "") -> str:
    env_override = (override or os.environ.get("ARIA_ENV", "")).strip().lower()
    if env_override in ("cloud", "streamlit_cloud"):
        return "cloud"
    if env_override in ("desktop", "windows", "local"):
        return "desktop"

    if os.environ.get("STREAMLIT_SHARING_MODE") or os.path.exists("/mount/src"):
        return "cloud"
    if platform.system() == "Windows":
        return "desktop"
    if os.environ.get("STREAMLIT_SERVER_HEADLESS", "").lower() == "true" or not os.environ.get("DISPLAY"):
        return "cloud"
    return "desktop"


@lru_cache(maxsize=4)
def get_runtime_profile(override: str = "") -> RuntimeProfile:
    mode = detect_environment_mode(override)
    is_cloud = mode == "cloud"
    is_desktop = not is_cloud
    cpus = max(1, os.cpu_count() or 2)
    os_name = f"{platform.system()} {platform.release()}"

    if is_cloud:
        return RuntimeProfile(
            mode="cloud",
            is_cloud=True,
            is_desktop=False,
            os_name=os_name,
            cpu_count=cpus,
            max_worker_threads=2,
            max_concurrent_renders=1,
            ffmpeg_threads=2,
            default_video_preset="balanced",
            desktop_automation_enabled=False,
            allow_auto_local_brain_download=False,
            max_upload_mb=50,
        )

    return RuntimeProfile(
        mode="desktop",
        is_cloud=False,
        is_desktop=True,
        os_name=os_name,
        cpu_count=cpus,
        max_worker_threads=min(6, max(2, cpus)),
        max_concurrent_renders=2 if cpus >= 4 else 1,
        ffmpeg_threads=0,
        default_video_preset="balanced",
        desktop_automation_enabled=(platform.system() == "Windows"),
        allow_auto_local_brain_download=True,
        max_upload_mb=250,
    )
