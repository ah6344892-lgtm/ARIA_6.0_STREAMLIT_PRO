"""
video_studio/auto_editor.py
Full-Auto Video Editor & Post-Production Pipeline for ARIA 6.0 PRO:
- Auto-Thumbnail Generator (real mid-video keyframe + cinematic gradient + bold title + HD badge)
- Auto-Publish / SEO Pack (SEO title, hook, description, auto-chapters from scenes, tags/hashtags)
- Auto-Edit Existing Video (`auto_edit_video_file`):
  1. FFprobe inspection
  2. Auto Jump-Cut / Dead-Silence Removal (silencedetect -> active segment concat)
  3. Auto Smart-Framing (9:16 Reel / 16:9 Long / Auto) + Filmic Color Grade + Smooth Fade In/Out
  4. Auto Audio Mastering (highpass + compressor + dynaudnorm + optional sidechain music bed + afade)
  5. Auto-Thumbnail + Auto-Publish Pack + Strict FFprobe Verification
"""

import json
import os
import re
import shutil
from datetime import datetime
from typing import Callable, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont

from utils.subprocess_utils import run_safe_command
from video_studio.ffmpeg_locator import detect_best_h264_encoder, find_ffmpeg_binary, find_ffprobe_binary
from video_studio.ffmpeg_renderer import verify_video_file


def _load_editor_font(size: int, bold: bool = True) -> ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _fmt_chapter_ts(sec: float) -> str:
    total = max(0, int(round(sec)))
    m = total // 60
    s = total % 60
    return f"{m:02d}:{s:02d}"


def probe_media_info(video_path: str) -> Dict:
    ffprobe_bin = find_ffprobe_binary()
    info = {
        "ok": False,
        "width": 0,
        "height": 0,
        "duration_sec": 0.0,
        "fps": 24.0,
        "has_video": False,
        "has_audio": False,
    }
    if not ffprobe_bin or not os.path.exists(video_path):
        return info
    res = run_safe_command(
        [ffprobe_bin, "-v", "error", "-show_streams", "-show_format", "-of", "json", video_path],
        timeout=25.0,
    )
    if not res.ok:
        return info
    try:
        data = json.loads(res.stdout or "{}")
        fmt = data.get("format", {})
        info["duration_sec"] = float(fmt.get("duration") or 0.0)
        for st in data.get("streams", []):
            ctype = st.get("codec_type")
            if ctype == "video" and not info["has_video"]:
                info["has_video"] = True
                info["width"] = int(st.get("width") or 0)
                info["height"] = int(st.get("height") or 0)
                r_fps = str(st.get("r_frame_rate") or "24/1")
                if "/" in r_fps:
                    num, den = r_fps.split("/", 1)
                    if float(den) > 0:
                        info["fps"] = round(float(num) / float(den), 2)
            elif ctype == "audio":
                info["has_audio"] = True
        info["ok"] = info["has_video"]
    except Exception:
        pass
    return info


def auto_generate_thumbnail(
    mp4_path: str,
    title: str,
    out_png_path: str,
    resolution: Tuple[int, int] = (1280, 720),
    duration_sec: float = 0.0,
    badge_text: str = "AI PRO STUDIO",
) -> str:
    """
    Automatically extracts a mid-video frame via FFmpeg and designs a high-CTR thumbnail
    with dark gradient scrim, neon accent bar, bold wrapped title, and HD badge.
    """
    os.makedirs(os.path.dirname(out_png_path) or ".", exist_ok=True)
    w, h = resolution
    base_img: Optional[Image.Image] = None
    ffmpeg_bin = find_ffmpeg_binary()

    if ffmpeg_bin and mp4_path and os.path.exists(mp4_path):
        raw_frame = out_png_path + ".raw.png"
        seek_sec = max(0.2, (duration_sec or 4.0) * 0.42)
        res = run_safe_command(
            [
                ffmpeg_bin, "-y",
                "-ss", f"{seek_sec:.2f}",
                "-i", mp4_path,
                "-frames:v", "1",
                "-vf", f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h}",
                raw_frame,
            ],
            timeout=25.0,
        )
        if res.ok and os.path.exists(raw_frame):
            try:
                base_img = Image.open(raw_frame).convert("RGBA")
            except Exception:
                base_img = None
            finally:
                try:
                    os.remove(raw_frame)
                except Exception:
                    pass

    if base_img is None:
        base_img = Image.new("RGBA", (w, h), (10, 16, 32, 255))
        d_bg = ImageDraw.Draw(base_img)
        d_bg.ellipse((int(w * 0.55), int(h * 0.08), int(w * 0.98), int(h * 0.65)), fill=(0, 180, 255, 55))
        d_bg.ellipse((int(-w * 0.1), int(h * 0.45), int(w * 0.45), int(h * 1.05)), fill=(139, 92, 246, 55))

    # Dark cinematic bottom scrim for readability
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ov_draw = ImageDraw.Draw(overlay)
    scrim_top = int(h * 0.44)
    for y in range(scrim_top, h):
        alpha = int(215 * ((y - scrim_top) / max(1, h - scrim_top)))
        ov_draw.line([(0, y), (w, y)], fill=(6, 10, 20, alpha))

    # Accent border & top badge
    pad = max(24, int(min(w, h) * 0.045))
    ov_draw.rectangle([(pad, pad), (pad + 190, pad + 38)], fill=(0, 212, 255, 225))
    badge_font = _load_editor_font(max(14, int(min(w, h) * 0.024)), bold=True)
    ov_draw.text((pad + 14, pad + 8), badge_text[:18], font=badge_font, fill=(6, 12, 24, 255))

    # Bold wrapped title
    title_font = _load_editor_font(max(32, int(min(w, h) * 0.068)), bold=True)
    words = (title or "ARIA AI Video").strip().split()
    lines: List[str] = []
    cur = ""
    max_text_w = w - pad * 2
    for word in words:
        cand = f"{cur} {word}".strip()
        bbox = ov_draw.textbbox((0, 0), cand, font=title_font)
        if bbox[2] - bbox[0] <= max_text_w:
            cur = cand
        else:
            if cur:
                lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    lines = lines[:3]

    line_h = int(min(w, h) * 0.088)
    start_y = h - pad - len(lines) * line_h - 10
    ov_draw.rectangle([(pad, start_y - 12), (pad + 8, h - pad)], fill=(0, 212, 255, 255))
    for i, ln in enumerate(lines):
        ty = start_y + i * line_h
        ov_draw.text((pad + 22 + 2, ty + 2), ln, font=title_font, fill=(0, 0, 0, 210))
        ov_draw.text((pad + 22, ty), ln, font=title_font, fill=(255, 255, 255, 255))

    final_img = Image.alpha_composite(base_img, overlay).convert("RGB")
    final_img.save(out_png_path, format="PNG", optimize=True)
    return out_png_path


def auto_generate_publish_pack(
    title: str,
    prompt: str,
    scenes: List[Dict],
    duration_sec: float,
    aspect_ratio: str,
    out_dir: str,
    gemini_client=None,
) -> Dict:
    """
    Automatically builds YouTube / Reels SEO metadata, chapter timestamps, and hashtags,
    saving publish_pack.json and publish_pack.txt in out_dir.
    """
    os.makedirs(out_dir, exist_ok=True)
    clean_title = (title or prompt or "ARIA AI Video").strip()[:95]
    is_reel = aspect_ratio == "9:16"

    chapters: List[str] = []
    cursor = 0.0
    for idx, sc in enumerate(scenes or [], start=1):
        st_lbl = _fmt_chapter_ts(cursor)
        sc_title = str(sc.get("scene_title") or f"Part {idx}").strip()
        chapters.append(f"{st_lbl} {sc_title}")
        cursor += max(1.0, float(sc.get("duration_sec", 4.0)))

    kw_tokens = [
        w.strip(".,!?:;\"'").lower()
        for w in re.findall(r"[A-Za-z0-9]{3,}", f"{clean_title} {prompt}")
    ]
    seen_kw: List[str] = []
    for k in kw_tokens:
        if k not in seen_kw and k not in {"the", "and", "for", "with", "this", "that", "video", "create"}:
            seen_kw.append(k)
    tags = seen_kw[:10] + (["shorts", "reels", "aivideo"] if is_reel else ["youtube", "explainer", "aivideo"])
    hashtags = " ".join(f"#{t}" for t in tags[:6])

    hook = f"{clean_title} — Watch till the end!"
    description = (
        f"{clean_title}\n\n"
        f"{hook}\n\n"
        + ("Chapters:\n" + "\n".join(chapters) + "\n\n" if chapters else "")
        + f"Duration: {round(duration_sec, 1)}s | Format: {'Reel 9:16' if is_reel else 'Long 16:9'}\n"
        + f"{hashtags}\n"
    )

    if gemini_client is not None and hasattr(gemini_client, "has_api_key") and gemini_client.has_api_key():
        try:
            raw, _ = gemini_client.generate(
                "You are a YouTube & Reels SEO expert. Return concise JSON: {\"seo_title\":..., \"hook\":..., \"tags\":[...]}",
                f"Topic: {clean_title}\nFormat: {aspect_ratio}\nPrompt: {prompt[:240]}",
                temperature=0.4,
            )
            m = re.search(r"\{.*\}", raw or "", re.S)
            if m:
                parsed = json.loads(m.group(0))
                if parsed.get("seo_title"):
                    clean_title = str(parsed["seo_title"])[:95]
                if parsed.get("hook"):
                    hook = str(parsed["hook"])[:180]
                if isinstance(parsed.get("tags"), list) and parsed["tags"]:
                    tags = [str(x).strip().lstrip("#") for x in parsed["tags"][:12] if str(x).strip()]
        except Exception:
            pass

    pack = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "seo_title": clean_title,
        "hook": hook,
        "aspect_ratio": aspect_ratio,
        "duration_sec": round(duration_sec, 2),
        "chapters": chapters,
        "tags": tags,
        "hashtags": hashtags,
        "description": description,
    }
    json_path = os.path.join(out_dir, "publish_pack.json")
    txt_path = os.path.join(out_dir, "publish_pack.txt")
    with open(json_path, "w", encoding="utf-8") as jf:
        json.dump(pack, jf, indent=2, ensure_ascii=False)
    with open(txt_path, "w", encoding="utf-8") as tf:
        tf.write(
            f"SEO TITLE: {pack['seo_title']}\n"
            f"HOOK: {pack['hook']}\n"
            f"TAGS: {', '.join(pack['tags'])}\n\n"
            f"DESCRIPTION:\n{pack['description']}\n"
        )
    pack["json_path"] = json_path
    pack["txt_path"] = txt_path
    return pack


def detect_active_segments(
    video_path: str,
    total_duration: float,
    noise_db: float = -35.0,
    min_silence_sec: float = 0.65,
    pad_sec: float = 0.12,
) -> List[Tuple[float, float]]:
    """
    Runs FFmpeg silencedetect to find dead-silence gaps and returns active (start, end)
    non-silent segments ready for automatic jump-cut editing.
    """
    ffmpeg_bin = find_ffmpeg_binary()
    if not ffmpeg_bin or total_duration <= 2.5 or not os.path.exists(video_path):
        return [(0.0, max(0.5, total_duration))]

    res = run_safe_command(
        [
            ffmpeg_bin, "-i", video_path,
            "-af", f"silencedetect=noise={noise_db}dB:d={min_silence_sec}",
            "-f", "null", "-",
        ],
        timeout=60.0,
    )
    log_txt = (res.stderr or "") + "\n" + (res.stdout or "")
    starts = [float(x) for x in re.findall(r"silence_start:\s*([0-9]+(?:\.[0-9]+)?)", log_txt)]
    ends = [float(x) for x in re.findall(r"silence_end:\s*([0-9]+(?:\.[0-9]+)?)", log_txt)]

    if not starts:
        return [(0.0, total_duration)]

    silences: List[Tuple[float, float]] = []
    for i, st in enumerate(starts):
        en = ends[i] if i < len(ends) else total_duration
        if en > st:
            silences.append((st, min(total_duration, en)))

    active: List[Tuple[float, float]] = []
    cursor = 0.0
    for s_st, s_en in silences:
        seg_end = min(total_duration, s_st + pad_sec)
        if seg_end - cursor >= 0.45:
            active.append((round(cursor, 3), round(seg_end, 3)))
        cursor = max(cursor, s_en - pad_sec)
    if total_duration - cursor >= 0.45:
        active.append((round(cursor, 3), round(total_duration, 3)))

    if not active:
        return [(0.0, total_duration)]
    # Safety: don't cut if > 92% of the video was marked silent (e.g. music-only clip)
    kept_dur = sum(b - a for a, b in active)
    if kept_dur < max(1.0, total_duration * 0.12):
        return [(0.0, total_duration)]
    return active


def auto_edit_video_file(
    input_path: str,
    output_mp4_path: str = "",
    title: str = "",
    target_aspect: str = "auto",
    remove_silence: bool = True,
    add_music: bool = False,
    normalize_audio: bool = True,
    color_grade: bool = True,
    gemini_client=None,
    on_progress: Optional[Callable[[str], None]] = None,
) -> Dict:
    """
    100% Automated Video Editor for existing raw video files:
    - Probes input media
    - Auto-cuts dead silence (jump-cuts)
    - Smart-crops/scales to Reel (9:16) or Long (16:9) or keeps original aspect
    - Applies filmic color polish, smooth fade-in/fade-out, and audio mastering
    - Generates thumbnail.png + publish_pack.json/txt + runs strict FFprobe verification
    """
    def _prog(m: str):
        if on_progress:
            on_progress(m)

    if not input_path or not os.path.exists(input_path):
        return {"ok": False, "message": f"Input video file nahi mili: {input_path}"}

    ffmpeg_bin = find_ffmpeg_binary()
    if not ffmpeg_bin:
        return {"ok": False, "message": "FFmpeg binary system PATH mein nahi mila."}

    info = probe_media_info(input_path)
    if not info.get("ok"):
        return {"ok": False, "message": f"Invalid or unreadable video file: {input_path}"}

    base_name = os.path.splitext(os.path.basename(input_path))[0]
    clean_title = (title or base_name.replace("_", " ").replace("-", " ").title()).strip()
    out_dir = os.path.dirname(output_mp4_path) if output_mp4_path else os.path.join(os.path.dirname(input_path), f"{base_name}_auto_edited")
    os.makedirs(out_dir, exist_ok=True)
    if not output_mp4_path:
        output_mp4_path = os.path.join(out_dir, f"{base_name}_auto_edited.mp4")

    work_dir = os.path.join(out_dir, "_tmp_auto_edit")
    os.makedirs(work_dir, exist_ok=True)

    dur = max(0.5, float(info["duration_sec"] or 5.0))
    has_audio = bool(info.get("has_audio"))

    # Determine target resolution
    asp = (target_aspect or "auto").strip().lower()
    if asp in ("9:16", "reel", "short", "short_9_16"):
        tw, th = 720, 1280
        asp_label = "9:16"
    elif asp in ("16:9", "long", "long_16_9"):
        tw, th = 1280, 720
        asp_label = "16:9"
    else:
        tw = max(320, int(info["width"] or 1280))
        th = max(240, int(info["height"] or 720))
        tw -= tw % 2
        th -= th % 2
        asp_label = "9:16" if th > tw else "16:9"

    # Stage 1: Silence detection & active segment jump-cut
    source_for_master = input_path
    segments = [(0.0, dur)]
    if remove_silence and has_audio and dur > 3.0:
        _prog("Dead silence detect kar ke auto jump-cuts laga rahe hain...")
        segments = detect_active_segments(input_path, dur)
        if len(segments) > 1 or (len(segments) == 1 and (segments[0][1] - segments[0][0]) < dur - 0.5):
            seg_files: List[str] = []
            enc_name, enc_args = detect_best_h264_encoder(ffmpeg_bin, width=tw)
            for idx, (s_st, s_en) in enumerate(segments[:25]):
                seg_out = os.path.join(work_dir, f"seg_{idx:03d}.mp4")
                seg_cmd = [
                    ffmpeg_bin, "-y",
                    "-ss", f"{s_st:.3f}",
                    "-to", f"{s_en:.3f}",
                    "-i", input_path,
                    *enc_args, "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "192k",
                    seg_out,
                ]
                r_seg = run_safe_command(seg_cmd, timeout=90.0)
                if r_seg.ok and os.path.exists(seg_out):
                    seg_files.append(seg_out)
            if len(seg_files) == 1:
                source_for_master = seg_files[0]
            elif len(seg_files) > 1:
                concat_list = os.path.join(work_dir, "concat.txt")
                with open(concat_list, "w", encoding="utf-8") as cf:
                    for sf in seg_files:
                        safe_sf = os.path.abspath(sf).replace("'", "'\\''")
                        cf.write(f"file '{safe_sf}'\n")
                joined_mp4 = os.path.join(work_dir, "joined_cuts.mp4")
                r_join = run_safe_command(
                    [ffmpeg_bin, "-y", "-f", "concat", "-safe", "0", "-i", concat_list, "-c", "copy", joined_mp4],
                    timeout=90.0,
                )
                if r_join.ok and os.path.exists(joined_mp4):
                    source_for_master = joined_mp4

    new_info = probe_media_info(source_for_master)
    final_dur = max(0.5, float(new_info.get("duration_sec") or dur))

    # Stage 2: Smart framing, color grade, fades, audio mastering
    _prog("Color grading, framing, transitions aur audio mastering ho rahi hai...")
    vf_parts = [f"scale={tw}:{th}:force_original_aspect_ratio=increase", f"crop={tw}:{th}", "setsar=1"]
    if color_grade:
        vf_parts.append("eq=contrast=1.05:saturation=1.08:brightness=0.01")
    if final_dur > 1.2:
        fo_st = max(0.4, round(final_dur - 0.40, 2))
        vf_parts.append("fade=t=in:st=0:d=0.30")
        vf_parts.append(f"fade=t=out:st={fo_st:.2f}:d=0.35")
    vf_parts.append("format=yuv420p")
    vf_str = ",".join(vf_parts)

    enc_name, enc_args = detect_best_h264_encoder(ffmpeg_bin, width=tw)
    master_cmd = [ffmpeg_bin, "-y", "-i", source_for_master]

    if add_music and has_audio:
        from video_studio.voiceover_and_captions import generate_ambient_music_wav
        music_wav = os.path.join(work_dir, "auto_bed.wav")
        generate_ambient_music_wav(music_wav, duration_sec=min(16.0, max(4.0, final_dur)))
        master_cmd.extend(["-stream_loop", "-1", "-i", music_wav])
        af_fc = (
            "[0:a]highpass=f=80,acompressor=threshold=-16dB:ratio=3:attack=5:release=60,asplit=2[v][vsc];"
            "[1:a]volume=0.18[mraw];[mraw][vsc]sidechaincompress=threshold=0.03:ratio=5:attack=15:release=220[m];"
            "[v][m]amix=inputs=2:duration=first:dropout_transition=2,dynaudnorm[aout]"
        )
        master_cmd.extend(["-vf", vf_str, "-filter_complex", af_fc, "-map", "0:v", "-map", "[aout]"])
    else:
        master_cmd.extend(["-vf", vf_str])
        if has_audio and normalize_audio:
            af_parts = ["highpass=f=80", "acompressor=threshold=-16dB:ratio=3:attack=5:release=60", "dynaudnorm"]
            if final_dur > 1.2:
                a_fo = max(0.3, round(final_dur - 0.35, 2))
                af_parts.append("afade=t=in:st=0:d=0.20")
                af_parts.append(f"afade=t=out:st={a_fo:.2f}:d=0.30")
            master_cmd.extend(["-af", ",".join(af_parts)])

    master_cmd.extend([*enc_args, "-pix_fmt", "yuv420p", "-movflags", "+faststart"])
    if has_audio:
        master_cmd.extend(["-c:a", "aac", "-b:a", "192k", "-shortest"])
    master_cmd.append(output_mp4_path)

    r_master = run_safe_command(master_cmd, timeout=180.0)
    if not r_master.ok or not os.path.exists(output_mp4_path):
        shutil.rmtree(work_dir, ignore_errors=True)
        return {"ok": False, "message": f"Auto-edit render failed: {(r_master.stderr or '')[:280]}"}

    # Stage 3: Auto Thumbnail + Auto Publish Pack + Verification
    _prog("Thumbnail aur SEO publish pack auto-generate ho raha hai...")
    thumb_path = os.path.join(out_dir, "thumbnail.png")
    auto_generate_thumbnail(output_mp4_path, clean_title, thumb_path, resolution=(tw, th), duration_sec=final_dur)

    pseudo_scenes = [
        {"scene_title": f"Segment {i}", "duration_sec": max(1.0, b - a)}
        for i, (a, b) in enumerate(segments, start=1)
    ]
    pack = auto_generate_publish_pack(
        title=clean_title,
        prompt=clean_title,
        scenes=pseudo_scenes,
        duration_sec=final_dur,
        aspect_ratio=asp_label,
        out_dir=out_dir,
        gemini_client=gemini_client,
    )

    report = verify_video_file(output_mp4_path, expected_aspect=asp_label, require_audio=has_audio)
    shutil.rmtree(work_dir, ignore_errors=True)

    return {
        "ok": report.ok,
        "status": report.status,
        "mp4_path": output_mp4_path,
        "thumbnail_path": thumb_path,
        "publish_pack_path": pack.get("txt_path", ""),
        "segments_kept": len(segments),
        "original_duration_sec": round(dur, 2),
        "final_duration_sec": round(report.duration_sec or final_dur, 2),
        "encoder": enc_name,
        "message": (
            f"Boss, video auto-edit complete ho gayi! ({len(segments)} active segments, {report.width}x{report.height}, {report.duration_sec:.1f}s) -> {output_mp4_path}"
            if report.ok
            else f"Auto-edit verification failed: {report.issues}"
        ),
    }
