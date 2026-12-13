"""
video_studio/ffmpeg_locator.py
Locates ffmpeg and ffprobe reliably across PATH, imageio-ffmpeg, and common Windows install directories.
"""

import glob
import os
import platform
import shutil
import subprocess
import sys
from functools import lru_cache
from typing import List, Optional, Tuple


def find_ffmpeg_binary(configured_path: str = "") -> Optional[str]:
    if configured_path and os.path.exists(configured_path):
        return configured_path

    on_path = shutil.which("ffmpeg")
    if on_path:
        return on_path

    try:
        import imageio_ffmpeg  # type: ignore

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.exists(exe):
            return exe
    except Exception:
        pass

    if platform.system() == "Windows":
        candidates = [
            r"C:\ffmpeg\bin\ffmpeg.exe",
            r"C:\Program Files\ffmpeg\bin\ffmpeg.exe",
            r"C:\Program Files (x86)\ffmpeg\bin\ffmpeg.exe",
            os.path.expandvars(r"%USERPROFILE%\scoop\shims\ffmpeg.exe"),
            os.path.expandvars(r"%LOCALAPPDATA%\Programs\ffmpeg\bin\ffmpeg.exe"),
        ]
        for c in candidates:
            if c and os.path.exists(c):
                return c

        winget_glob = os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\WinGet\Packages\*ffmpeg*\**\ffmpeg.exe")
        matches = glob.glob(winget_glob, recursive=True)
        if matches:
            return matches[0]

    return None


def find_ffprobe_binary(ffmpeg_path: Optional[str] = None) -> Optional[str]:
    on_path = shutil.which("ffprobe")
    if on_path:
        return on_path

    if ffmpeg_path:
        sibling = os.path.join(os.path.dirname(ffmpeg_path), "ffprobe.exe" if platform.system() == "Windows" else "ffprobe")
        if os.path.exists(sibling):
            return sibling

    if platform.system() == "Windows":
        for c in (
            r"C:\ffmpeg\bin\ffprobe.exe",
            r"C:\Program Files\ffmpeg\bin\ffprobe.exe",
            os.path.expandvars(r"%USERPROFILE%\scoop\shims\ffprobe.exe"),
        ):
            if c and os.path.exists(c):
                return c
    return None


@lru_cache(maxsize=8)
def detect_best_h264_encoder(ffmpeg_path: str, width: int = 1280) -> Tuple[str, List[str]]:
    """
    Auto-detects working hardware H.264 encoder (NVENC / Intel QuickSync / AMD AMF)
    and verifies it with a 1-frame dry-run before returning; falls back to fast libx264.
    """
    cpu_preset = "ultrafast" if width <= 1280 else "superfast"
    cpu_args = ["-c:v", "libx264", "-preset", cpu_preset, "-crf", "21", "-threads", "0"]
    if not ffmpeg_path or not os.path.exists(ffmpeg_path):
        return "libx264", cpu_args

    cflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    try:
        out = subprocess.check_output(
            [ffmpeg_path, "-hide_banner", "-encoders"],
            stderr=subprocess.STDOUT,
            timeout=5,
            creationflags=cflags,
        ).decode("utf-8", errors="replace")
    except Exception:
        return "libx264", cpu_args

    candidates = [
        ("h264_nvenc", ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "22"]),
        ("h264_qsv", ["-c:v", "h264_qsv", "-global_quality", "22"]),
        ("h264_amf", ["-c:v", "h264_amf", "-quality", "speed"]),
    ]
    for enc_name, enc_args in candidates:
        if enc_name not in out:
            continue
        try:
            proc = subprocess.run(
                [
                    ffmpeg_path, "-y", "-f", "lavfi", "-i", "color=c=black:s=128x128:d=0.05",
                    *enc_args, "-pix_fmt", "yuv420p", "-f", "null", "-",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=4,
                creationflags=cflags,
            )
            if proc.returncode == 0:
                return enc_name, enc_args
        except Exception:
            continue

    return "libx264", cpu_args
