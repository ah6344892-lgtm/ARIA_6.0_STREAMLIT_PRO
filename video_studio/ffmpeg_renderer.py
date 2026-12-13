"""
video_studio/ffmpeg_renderer.py
Professional FFmpeg video editing engine:
- Mixed real video clips (.mp4/.webm) + high-res photos (smart cover-crop, zero black bars)
- Alternating Ken Burns motion (zoom-in, pan-right, zoom-out, pan-left) + color polish
- Smooth xfade crossfade transitions between scenes (with safe concat fallback)
- Styled ASS/SRT subtitle burn-in & AAC 192k audio muxing
- Strict FFprobe / FFmpeg verification
"""

import json
import os
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from utils.env_mode import get_runtime_profile
from utils.subprocess_utils import run_safe_command
from video_studio.ffmpeg_locator import find_ffmpeg_binary, find_ffprobe_binary


@dataclass
class VideoVerificationReport:
    ok: bool
    status: str  # DONE | FAILED
    mp4_path: str
    file_size_bytes: int = 0
    width: int = 0
    height: int = 0
    duration_sec: float = 0.0
    has_video: bool = False
    has_audio: bool = False
    has_captions: bool = False
    decodes_cleanly: bool = False
    issues: List[str] = field(default_factory=list)


_XFADE_EFFECTS = ["fade", "smoothleft", "dissolve", "wipeleft", "smoothright"]


def _ken_burns_filter(idx: int, w: int, h: int, frames: int, fps: int) -> str:
    mode = (idx - 1) % 4
    sw, sh = int(w * 1.14), int(h * 1.14)
    # Ensure even dimensions
    sw += sw % 2
    sh += sh % 2
    if mode == 0:  # Smooth zoom-in
        zp = f"zoompan=z='min(zoom+0.0011,1.12)':d={frames}:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s={w}x{h}:fps={fps}"
    elif mode == 1:  # Slow pan left-to-right at 1.08x zoom
        zp = f"zoompan=z='1.08':d={frames}:x='(iw-iw/zoom)*(on/{max(1, frames)})':y='ih/2-(ih/zoom/2)':s={w}x{h}:fps={fps}"
    elif mode == 2:  # Smooth zoom-out from 1.12 to 1.0
        zp = f"zoompan=z='max(1.12-0.0011*on,1.0)':d={frames}:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s={w}x{h}:fps={fps}"
    else:  # Slow pan right-to-left at 1.08x zoom
        zp = f"zoompan=z='1.08':d={frames}:x='(iw-iw/zoom)*(1-on/{max(1, frames)})':y='ih/2-(ih/zoom/2)':s={w}x{h}:fps={fps}"

    return (
        f"scale={sw}:{sh}:force_original_aspect_ratio=increase,"
        f"crop={sw}:{sh},"
        f"{zp},"
        f"eq=contrast=1.04:saturation=1.08,"
        f"setsar=1,format=yuv420p"
    )


def render_video_from_scenes(
    scenes: List[Dict],
    assets: List[Dict],
    audio_path: str,
    output_mp4_path: str,
    work_dir: str,
    resolution: Tuple[int, int] = (1920, 1080),
    fps: int = 24,
    srt_path: str = "",
    ass_path: str = "",
    burn_captions: bool = True,
) -> Tuple[bool, str]:
    ffmpeg_bin = find_ffmpeg_binary()
    if not ffmpeg_bin:
        return False, "FFmpeg binary system PATH mein nahi mila."

    os.makedirs(work_dir, exist_ok=True)
    os.makedirs(os.path.dirname(output_mp4_path) or ".", exist_ok=True)
    w, h = resolution
    clip_paths: List[str] = []
    clip_durations: List[float] = []

    def _render_one(item):
        idx, sc, asset = item
        media_path = asset["path"]
        media_type = asset.get("media_type", "image")
        dur = max(2.0, float(sc.get("duration_sec", 5.0)))
        clip_path = os.path.join(work_dir, f"clip_{idx:03d}.mp4")
        frames = max(24, int(round(dur * fps)))

        if media_type == "video":
            vf = (
                f"scale={w}:{h}:force_original_aspect_ratio=increase,"
                f"crop={w}:{h},"
                f"fps={fps},"
                f"eq=contrast=1.04:saturation=1.08,"
                f"setsar=1,format=yuv420p"
            )
            cmd = [
                ffmpeg_bin, "-y",
                "-fflags", "+genpts",
                "-stream_loop", "-1",
                "-i", media_path,
                "-t", f"{dur:.2f}",
                "-an",
                "-vf", vf,
                "-c:v", "libx264",
                "-preset", "ultrafast", "-threads", str(get_runtime_profile().ffmpeg_threads),
                "-crf", "20",
                "-pix_fmt", "yuv420p",
                clip_path,
            ]
        else:
            vf = _ken_burns_filter(idx, w, h, frames, fps)
            cmd = [
                ffmpeg_bin, "-y",
                "-loop", "1",
                "-i", media_path,
                "-t", f"{dur:.2f}",
                "-vf", vf,
                "-c:v", "libx264",
                "-preset", "ultrafast", "-threads", str(get_runtime_profile().ffmpeg_threads),
                "-crf", "20",
                "-pix_fmt", "yuv420p",
                clip_path,
            ]
        res = run_safe_command(cmd, timeout=120.0)
        return idx, res, clip_path, dur

    tasks = [(idx, sc, asset) for idx, (sc, asset) in enumerate(zip(scenes, assets), start=1)]
    with ThreadPoolExecutor(max_workers=1 if get_runtime_profile().is_cloud else 2) as pool:
        results = list(pool.map(_render_one, tasks))
    for idx, res, clip_path, dur in results:
        if not res.ok:
            return False, f"Scene {idx} render failed: {res.stderr[:240]}"
        clip_paths.append(clip_path)
        clip_durations.append(dur)

    return _merge_and_mux_clips(
        ffmpeg_bin=ffmpeg_bin,
        clip_paths=clip_paths,
        clip_durations=clip_durations,
        audio_path=audio_path,
        output_mp4_path=output_mp4_path,
        work_dir=work_dir,
        srt_path=srt_path,
        ass_path=ass_path,
        burn_captions=burn_captions,
    )


def render_procedural_video(
    scenes: List[Dict],
    title: str,
    audio_path: str,
    output_mp4_path: str,
    work_dir: str,
    resolution: Tuple[int, int] = (1280, 720),
    fps: int = 24,
    theme_name: str = "auto",
    srt_path: str = "",
    ass_path: str = "",
    burn_captions: bool = True,
) -> Tuple[bool, str]:
    """
    Pure code-driven procedural HD animated video renderer (zero static images).
    """
    from video_studio.procedural_video_engine import render_procedural_scenes_parallel

    ffmpeg_bin = find_ffmpeg_binary()
    if not ffmpeg_bin:
        return False, "FFmpeg binary system PATH mein nahi mila."

    os.makedirs(work_dir, exist_ok=True)
    os.makedirs(os.path.dirname(output_mp4_path) or ".", exist_ok=True)

    from video_studio.voiceover_and_captions import extract_audio_envelope

    total_dur = sum(max(2.0, float(sc.get("duration_sec", 5.0))) for sc in scenes)
    audio_env = extract_audio_envelope(audio_path, fps=fps, total_duration=total_dur)

    ok_proc, clip_paths, clip_durations, err_msg = render_procedural_scenes_parallel(
        scenes=scenes,
        title=title,
        work_dir=work_dir,
        resolution=resolution,
        fps=fps,
        theme_name=theme_name,
        burn_captions=burn_captions,
        audio_env=audio_env,
        xfade_dur=0.40,
    )
    if not ok_proc:
        return False, err_msg

    # Captions are already code-rendered with kinetic word-highlighting inside frames
    return _merge_and_mux_clips(
        ffmpeg_bin=ffmpeg_bin,
        clip_paths=clip_paths,
        clip_durations=clip_durations,
        audio_path=audio_path,
        output_mp4_path=output_mp4_path,
        work_dir=work_dir,
        srt_path=srt_path,
        ass_path=ass_path,
        burn_captions=False,
    )


def _merge_and_mux_clips(
    ffmpeg_bin: str,
    clip_paths: List[str],
    clip_durations: List[float],
    audio_path: str,
    output_mp4_path: str,
    work_dir: str,
    srt_path: str = "",
    ass_path: str = "",
    burn_captions: bool = True,
) -> Tuple[bool, str]:
    merged_video = os.path.join(work_dir, "merged_silent.mp4")
    xfade_dur = 0.40
    xfade_ok = False

    if len(clip_paths) >= 2 and all(d > xfade_dur * 2.2 for d in clip_durations):
        cmd_xf = [ffmpeg_bin, "-y"]
        for cp in clip_paths:
            cmd_xf += ["-i", cp]
        filter_parts: List[str] = []
        last_label = "[0:v]"
        cum_dur = clip_durations[0]
        for i in range(1, len(clip_paths)):
            offset = max(0.5, cum_dur - xfade_dur)
            eff = _XFADE_EFFECTS[(i - 1) % len(_XFADE_EFFECTS)]
            out_label = f"[v{i}]" if i < len(clip_paths) - 1 else "[vout]"
            filter_parts.append(
                f"{last_label}[{i}:v]xfade=transition={eff}:duration={xfade_dur:.2f}:offset={offset:.2f}{out_label}"
            )
            last_label = out_label
            cum_dur = offset + clip_durations[i]

        cmd_xf += [
            "-filter_complex", ";".join(filter_parts),
            "-map", "[vout]",
            "-c:v", "libx264",
            "-preset", "ultrafast", "-threads", str(get_runtime_profile().ffmpeg_threads),
            "-crf", "20",
            "-pix_fmt", "yuv420p",
            merged_video,
        ]
        res_xf = run_safe_command(cmd_xf, timeout=180.0)
        xfade_ok = res_xf.ok and os.path.exists(merged_video) and os.path.getsize(merged_video) > 1024

    if not xfade_ok:
        concat_list = os.path.join(work_dir, "concat_list.txt")
        with open(concat_list, "w", encoding="utf-8") as f:
            for cp in clip_paths:
                safe_cp = os.path.abspath(cp).replace("'", "'\''")
                f.write(f"file '{safe_cp}'\n")
        res_concat = run_safe_command(
            [ffmpeg_bin, "-y", "-f", "concat", "-safe", "0", "-i", concat_list, "-c", "copy", merged_video],
            timeout=120.0,
        )
        if not res_concat.ok:
            return False, f"FFmpeg concat failed: {res_concat.stderr[:240]}"

    abs_merged = os.path.abspath(merged_video)
    has_audio_file = bool(audio_path and os.path.isfile(audio_path))
    abs_audio = os.path.abspath(audio_path) if has_audio_file else ""
    abs_out = os.path.abspath(output_mp4_path)
    if not has_audio_file and not (burn_captions and (ass_path or srt_path)):
        shutil.copy2(abs_merged, abs_out)
        return True, "Video rendered (no audio track)."
    sub_file = ass_path if (ass_path and os.path.exists(ass_path)) else srt_path
    sub_cwd = None
    used_sub = False
    mux_cmd = [ffmpeg_bin, "-y", "-i", abs_merged] + (["-i", abs_audio] if has_audio_file else [])
    if burn_captions and sub_file and os.path.exists(sub_file):
        used_sub = True
        sub_cwd = os.path.dirname(os.path.abspath(sub_file)) or "."
        rel_sub = os.path.basename(sub_file)
        if rel_sub.lower().endswith(".ass"):
            mux_cmd += ["-vf", f"ass={rel_sub}", "-c:v", "libx264", "-preset", "ultrafast", "-threads", str(get_runtime_profile().ffmpeg_threads), "-crf", "20", "-pix_fmt", "yuv420p"]
        else:
            mux_cmd += ["-vf", f"subtitles={rel_sub}", "-c:v", "libx264", "-preset", "ultrafast", "-threads", str(get_runtime_profile().ffmpeg_threads), "-crf", "20", "-pix_fmt", "yuv420p"]
    else:
        mux_cmd += ["-c:v", "copy"]

    mux_cmd += ["-af", "afade=t=in:st=0:d=0.35", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-shortest", abs_out]

    res_mux = run_safe_command(mux_cmd, timeout=180.0, cwd=sub_cwd)
    if not res_mux.ok and used_sub:
        fallback_cmd = [
            ffmpeg_bin, "-y", "-i", abs_merged, "-i", abs_audio,
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-shortest", abs_out,
        ]
        res_mux = run_safe_command(fallback_cmd, timeout=180.0)
    if not res_mux.ok:
        return False, f"FFmpeg audio/caption mux failed: {res_mux.stderr[:240]}"

    return True, f"Rendered MP4 ({'xfade' if xfade_ok else 'concat'}): {output_mp4_path}"


def verify_video_file(
    mp4_path: str,
    expected_aspect: str = "16:9",
    require_audio: bool = True,
    srt_path: str = "",
) -> VideoVerificationReport:
    issues: List[str] = []
    if not mp4_path or not os.path.exists(mp4_path):
        return VideoVerificationReport(ok=False, status="FAILED", mp4_path=mp4_path, issues=["MP4 file does not exist."])

    size = os.path.getsize(mp4_path)
    if size < 1024:
        return VideoVerificationReport(ok=False, status="FAILED", mp4_path=mp4_path, file_size_bytes=size, issues=["MP4 file is empty or too small."])

    ffprobe_bin = find_ffprobe_binary() or shutil.which("ffprobe")
    ffmpeg_bin = find_ffmpeg_binary()
    if not ffprobe_bin:
        if not ffmpeg_bin:
            return VideoVerificationReport(ok=False, status="FAILED", mp4_path=mp4_path, file_size_bytes=size, issues=["ffmpeg/ffprobe not available."])
        dec = run_safe_command([ffmpeg_bin, "-i", mp4_path, "-f", "null", "-"], timeout=30.0)
        info_txt = (dec.stderr or "") + "\n" + (dec.stdout or "")
        m_dur = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", info_txt)
        dur = (int(m_dur.group(1)) * 3600 + int(m_dur.group(2)) * 60 + float(m_dur.group(3))) if m_dur else 0.0
        m_res = re.search(r"Video:.*?(\d{3,4})x(\d{3,4})", info_txt)
        w = int(m_res.group(1)) if m_res else 0
        h = int(m_res.group(2)) if m_res else 0
        has_video = m_res is not None
        has_audio = "Audio:" in info_txt
        has_captions = bool(srt_path and os.path.exists(srt_path) and os.path.getsize(srt_path) > 0)
        if not has_video:
            issues.append("No valid video stream found.")
        if dur <= 0.5:
            issues.append(f"Invalid video duration: {dur}s")
        if require_audio and not has_audio:
            issues.append("Audio stream missing.")
        if not dec.ok:
            issues.append(f"Decode check error: {info_txt[-160:]}")
        ok = len(issues) == 0 and has_video and dec.ok
        return VideoVerificationReport(
            ok=ok,
            status="DONE" if ok else "FAILED",
            mp4_path=mp4_path,
            file_size_bytes=size,
            width=w,
            height=h,
            duration_sec=round(dur, 2),
            has_video=has_video,
            has_audio=has_audio,
            has_captions=has_captions,
            decodes_cleanly=dec.ok,
            issues=issues,
        )

    probe = run_safe_command(
        [ffprobe_bin, "-v", "quiet", "-print_format", "json", "-show_format", "-show_streams", mp4_path],
        timeout=30.0,
    )
    if not probe.ok:
        return VideoVerificationReport(ok=False, status="FAILED", mp4_path=mp4_path, file_size_bytes=size, issues=["ffprobe failed to inspect MP4."])

    try:
        info = json.loads(probe.stdout)
    except Exception:
        return VideoVerificationReport(ok=False, status="FAILED", mp4_path=mp4_path, file_size_bytes=size, issues=["Invalid ffprobe JSON."])

    streams = info.get("streams", [])
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    dur = float(info.get("format", {}).get("duration", 0.0) or 0.0)

    w = int(v_stream.get("width", 0)) if v_stream else 0
    h = int(v_stream.get("height", 0)) if v_stream else 0
    has_video = v_stream is not None and w > 0 and h > 0
    has_audio = a_stream is not None
    has_captions = bool(srt_path and os.path.exists(srt_path) and os.path.getsize(srt_path) > 0)

    if not has_video:
        issues.append("No valid video stream found.")
    if dur <= 0.5:
        issues.append(f"Invalid video duration: {dur}s")
    if require_audio and not has_audio:
        issues.append("Audio stream missing.")
    if expected_aspect == "9:16" and w >= h:
        issues.append(f"Expected 9:16 vertical resolution, got {w}x{h}")
    elif expected_aspect == "16:9" and h > w:
        issues.append(f"Expected 16:9 landscape resolution, got {w}x{h}")

    decodes_cleanly = False
    if ffmpeg_bin:
        dec = run_safe_command([ffmpeg_bin, "-v", "error", "-i", mp4_path, "-f", "null", "-"], timeout=30.0)
        decodes_cleanly = dec.ok
        if not decodes_cleanly:
            issues.append(f"Decode check error: {dec.stderr[:160]}")

    ok = len(issues) == 0 and has_video and decodes_cleanly
    return VideoVerificationReport(
        ok=ok,
        status="DONE" if ok else "FAILED",
        mp4_path=mp4_path,
        file_size_bytes=size,
        width=w,
        height=h,
        duration_sec=round(dur, 2),
        has_video=has_video,
        has_audio=has_audio,
        has_captions=has_captions,
        decodes_cleanly=decodes_cleanly,
        issues=issues,
    )
