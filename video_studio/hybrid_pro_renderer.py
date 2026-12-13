"""
video_studio/hybrid_pro_renderer.py
ARIA 6.0 Codex-Pro Hybrid Motion-Graphics Video Engine.
Composites real keyword-matched photos/video clips (with smooth Ken Burns
camera motion & cinematic vignette) OR rich animated mesh-gradient backdrops
together with per-frame code-driven motion graphics:
  - Top glowing timeline progress bar
  - Floating ambient bokeh/neural particles
  - Spring-eased glassmorphic chapter & keyword pills
  - Scene-varied Codex-Pro cards (Hero Reveal, Insight Glass Card,
    Telemetry Keyword Stack, and Cinematic End Card)
  - Audio-reactive 22-bar waveform equalizer
  - Kinetic word-by-word highlighted captions with active-word glow pill
Streams raw RGB24 frames directly into FFmpeg stdin for crisp, fast HD MP4s.
"""

import math
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from video_studio.ffmpeg_locator import find_ffmpeg_binary

_FONT_CANDIDATES = [
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
]

_SCENE_ACCENTS = [
    ((0, 212, 255), (139, 92, 246)),    # Cyan -> Violet
    ((45, 212, 191), (56, 189, 248)),   # Teal -> Sky
    ((250, 204, 21), (249, 115, 22)),   # Gold -> Amber
    ((168, 85, 247), (236, 72, 153)),   # Purple -> Pink
    ((16, 185, 129), (0, 212, 255)),    # Emerald -> Cyan
]


def _clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if v < lo else (hi if v > hi else val_hi(v)) if False else (hi if v > hi else v)


def _ease_out_cubic(t: float) -> float:
    t = _clamp(t)
    return 1.0 - (1.0 - t) ** 3


def _ease_out_back(t: float) -> float:
    t = _clamp(t)
    c1 = 1.70158
    c3 = c1 + 1.0
    return 1.0 + c3 * ((t - 1.0) ** 3) + c1 * ((t - 1.0) ** 2)


def _load_font(size: int) -> ImageFont.ImageFont:
    for fp in _FONT_CANDIDATES:
        if os.path.exists(fp):
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _wrap_words(text: str, max_chars: int = 38) -> List[str]:
    words = (text or "").split()
    lines, cur = [], []
    for w in words:
        if sum(len(x) + 1 for x in cur) + len(w) <= max_chars:
            cur.append(w)
        else:
            if cur:
                lines.append(" ".join(cur))
            cur = [w]
    if cur:
        lines.append(" ".join(cur))
    return lines[:3]


def _build_vignette_mask(w: int, h: int) -> np.ndarray:
    """Returns float32 (H, W, 1) cinematic dark vignette + bottom readability gradient."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx / max(1, w - 1)) * 2.0 - 1.0
    ny = (yy / max(1, h - 1)) * 2.0 - 1.0
    dist = np.sqrt(nx * nx * 0.75 + ny * ny * 0.9)
    vig = np.clip(1.0 - 0.42 * (dist ** 1.8), 0.36, 1.0)
    bot = np.clip((yy / max(1, h) - 0.66) / 0.34, 0.0, 1.0)
    vig = vig * (1.0 - 0.38 * bot)
    return vig[:, :, None]


def _prepare_ken_burns_source(img_path: str, w: int, h: int) -> Optional[np.ndarray]:
    try:
        sw, sh = int(w * 1.16), int(h * 1.16)
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            iw, ih = rgb.size
            scale = max(sw / max(1, iw), sh / max(1, ih))
            nw, nh = max(sw, int(iw * scale)), max(sh, int(ih * scale))
            resized = rgb.resize((nw, nh), Image.Resampling.LANCZOS)
            left = (nw - sw) // 2
            top = (nh - sh) // 2
            cropped = resized.crop((left, top, left + sw, top + sh))
            return np.asarray(cropped, dtype=np.uint8)
    except Exception:
        return None


def _sample_ken_burns(src: np.ndarray, mode: int, progress: float, w: int, h: int) -> np.ndarray:
    sh, sw, _ = src.shape
    p = _clamp(progress)
    if mode == 0:
        z = 1.0 + 0.12 * p
        cw, ch = int(sw / z), int(sh / z)
        x0 = (sw - cw) // 2
        y0 = (sh - ch) // 2
    elif mode == 1:
        cw, ch = int(sw / 1.08), int(sh / 1.08)
        x0 = int((sw - cw) * p)
        y0 = (sh - ch) // 2
    elif mode == 2:
        z = 1.12 - 0.12 * p
        cw, ch = int(sw / z), int(sh / z)
        x0 = (sw - cw) // 2
        y0 = (sh - ch) // 2
    else:
        cw, ch = int(sw / 1.08), int(sh / 1.08)
        x0 = int((sw - cw) * (1.0 - p))
        y0 = (sh - ch) // 2

    x0 = max(0, min(sw - w, x0))
    y0 = max(0, min(sh - h, y0))
    cw = max(w, min(sw - x0, cw))
    ch = max(h, min(sh - y0, ch))
    crop = Image.fromarray(src[y0:y0 + ch, x0:x0 + cw]).resize((w, h), Image.Resampling.BILINEAR)
    return np.asarray(crop, dtype=np.uint8)


def _render_procedural_backdrop(w: int, h: int, t_norm: float, scene_idx: int, accent1: Tuple[int, int, int], accent2: Tuple[int, int, int]) -> np.ndarray:
    sw, sh = max(64, w // 4), max(64, h // 4)
    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    nx = xx / max(1, sw)
    ny = yy / max(1, sh)
    cx = 0.5 + 0.18 * math.sin(t_norm * math.pi * 2.0 + scene_idx)
    cy = 0.42 + 0.14 * math.cos(t_norm * math.pi * 1.5 + scene_idx)
    glow = np.exp(-(((nx - cx) ** 2) * 3.8 + ((ny - cy) ** 2) * 4.2))

    r = 7.0 + ny * 12.0 + glow * (accent1[0] * 0.30 + accent2[0] * 0.14)
    g = 12.0 + ny * 16.0 + glow * (accent1[1] * 0.28 + accent2[1] * 0.14)
    b = 24.0 + ny * 26.0 + glow * (accent1[2] * 0.34 + accent2[2] * 0.22)
    small = np.stack([np.clip(r, 0, 255), np.clip(g, 0, 255), np.clip(b, 0, 255)], axis=-1).astype(np.uint8)
    return np.asarray(Image.fromarray(small).resize((w, h), Image.Resampling.BILINEAR), dtype=np.uint8)


def _render_hybrid_scene_clip(
    ffmpeg_bin: str,
    scene: Dict,
    asset: Dict,
    scene_pos: int,
    total_scenes: int,
    title: str,
    clip_path: str,
    resolution: Tuple[int, int],
    fps: int,
    burn_captions: bool,
    audio_env: List[float],
    global_frame_offset: int,
    total_video_frames: int,
) -> Tuple[bool, float, str]:
    w, h = resolution
    dur = max(2.2, float(scene.get("duration_sec", 5.0)))
    frames = max(24, int(round(dur * fps)))
    accent1, accent2 = _SCENE_ACCENTS[(scene_pos - 1) % len(_SCENE_ACCENTS)]

    media_path = str(asset.get("path") or "")
    media_type = str(asset.get("media_type") or "image")
    is_local_fallback = "ARIA Local" in str(asset.get("source") or "")

    kb_src = None
    vid_proc = None
    if media_type == "video" and media_path and os.path.exists(media_path):
        try:
            vid_proc = subprocess.Popen(
                [
                    ffmpeg_bin, "-loglevel", "error", "-stream_loop", "-1",
                    "-i", media_path,
                    "-vf", f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},fps={fps},format=rgb24",
                    "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            vid_proc = None
    elif media_type == "image" and not is_local_fallback and media_path and os.path.exists(media_path):
        kb_src = _prepare_ken_burns_source(media_path, w, h)

    vig_mask = _build_vignette_mask(w, h)
    scale = (w / 1280.0) if w >= h else (w / 720.0)
    f_pill = _load_font(max(15, int(20 * scale)))
    f_hero = _load_font(max(26, int(44 * scale)))
    f_card = _load_font(max(18, int(24 * scale)))
    f_cap = _load_font(max(20, int(29 * scale)))

    section = str(scene.get("section") or f"Scene {scene_pos}").upper()
    caption = str(scene.get("caption") or scene.get("narration") or "").strip()
    keywords = [k.upper() for k in str(scene.get("search_query") or "").split()[:3] if len(k) > 2]
    cap_words = caption.split()

    # Deterministic floating ambient particles per scene
    particles = [
        (
            ((i * 197 + scene_pos * 53) % 100) / 100.0,
            ((i * 313 + scene_pos * 29) % 100) / 100.0,
            0.08 + (i % 4) * 0.05,
            max(2, int((3 + (i % 3) * 2) * scale)),
        )
        for i in range(14)
    ]

    creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    enc_cmd = [
        ffmpeg_bin, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
        "-i", "pipe:0",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20",
        "-pix_fmt", "yuv420p", "-an", clip_path,
    ]
    enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, creationflags=creationflags)

    frame_bytes = w * h * 3
    try:
        for f_idx in range(frames):
            t_norm = f_idx / max(1, frames - 1)
            global_prog = (global_frame_offset + f_idx) / max(1, total_video_frames - 1)

            # 1. Backdrop frame
            bg_arr = None
            if vid_proc is not None and vid_proc.stdout is not None:
                raw_f = vid_proc.stdout.read(frame_bytes)
                if len(raw_f) == frame_bytes:
                    bg_arr = np.frombuffer(raw_f, dtype=np.uint8).reshape((h, w, 3))
            if bg_arr is None and kb_src is not None:
                bg_arr = _sample_ken_burns(kb_src, (scene_pos - 1) % 4, t_norm, w, h)
            if bg_arr is None:
                bg_arr = _render_procedural_backdrop(w, h, t_norm, scene_pos, accent1, accent2)

            graded = np.clip(bg_arr.astype(np.float32) * vig_mask, 0, 255).astype(np.uint8)
            frame_img = Image.fromarray(graded, mode="RGB").convert("RGBA")
            ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            draw = ImageDraw.Draw(ov)

            # 2. Floating Ambient Light Particles
            for px0, py0, spd, pr in particles:
                px_cur = int(((px0 + t_norm * spd * 0.4) % 1.0) * w)
                py_cur = int(((py0 - t_norm * spd) % 1.0) * h)
                draw.ellipse([px_cur - pr, py_cur - pr, px_cur + pr, py_cur + pr], fill=(*accent1, 75))

            # 3. Top Glowing Timeline Progress Bar
            bar_h = max(4, int(6 * scale))
            draw.rectangle([0, 0, w, bar_h], fill=(15, 23, 42, 200))
            prog_w = max(8, int(w * _clamp(global_prog)))
            draw.rectangle([0, 0, prog_w, bar_h], fill=(*accent1, 255))

            # 4. Spring-Eased Glassmorphic Chapter Pill (Top-Left)
            in_ease = _ease_out_back(min(1.0, f_idx / max(1.0, fps * 0.45)))
            px = int(w * 0.045 - (1.0 - in_ease) * 140)
            py = int(h * 0.045)
            pill_txt = f"  {scene_pos:02d}/{total_scenes:02d}  •  {section[:22]}"
            pill_w = max(210, int(len(pill_txt) * 11 * scale + 36))
            pill_h = max(36, int(44 * scale))
            draw.rounded_rectangle([px, py, px + pill_w, py + pill_h], radius=pill_h // 2, fill=(8, 13, 24, 205), outline=(*accent1, 220), width=2)
            dot_r = max(4, int(5 * scale))
            draw.ellipse([px + 14, py + pill_h // 2 - dot_r, px + 14 + dot_r * 2, py + pill_h // 2 + dot_r], fill=(16, 185, 129, 255))
            draw.text((px + 26, py + int(pill_h * 0.22)), pill_txt, fill=(248, 250, 252, 255), font=f_pill)

            # Keyword Pill (Top-Right)
            if keywords:
                kw_txt = "  •  ".join(keywords[:2])
                kw_w = max(140, int(len(kw_txt) * 10 * scale + 32))
                kx = w - int(w * 0.045) - kw_w
                draw.rounded_rectangle([kx, py, kx + kw_w, py + pill_h], radius=pill_h // 2, fill=(17, 24, 39, 195), outline=(*accent2, 200), width=1)
                draw.text((kx + 16, py + int(pill_h * 0.22)), kw_txt, fill=(*accent1, 255), font=f_pill)

            # 5. Scene-Varied Codex-Pro Motion Cards
            card_ease = _ease_out_cubic(min(1.0, f_idx / max(1.0, fps * 0.55)))
            if scene_pos == 1:
                cy_card = int(h * 0.28 + (1.0 - card_ease) * 32)
                card_w = int(w * 0.78)
                cx_card = (w - card_w) // 2
                title_lines = _wrap_words(title, max_chars=28 if w > h else 18)[:2]
                ch_card = max(100, int((len(title_lines) * 54 + 42) * scale))
                draw.rounded_rectangle([cx_card, cy_card, cx_card + card_w, cy_card + ch_card], radius=18, fill=(6, 11, 20, 185), outline=(*accent1, 180), width=2)
                ty = cy_card + int(20 * scale)
                for tl in title_lines:
                    draw.text((cx_card + int(28 * scale), ty), tl, fill=(248, 250, 252, 255), font=f_hero)
                    ty += int(52 * scale)
                line_w = int((card_w - int(56 * scale)) * card_ease)
                draw.rectangle([cx_card + int(28 * scale), ty + 4, cx_card + int(28 * scale) + line_w, ty + 8], fill=(*accent1, 255))
            elif scene_pos == total_scenes:
                # Cinematic End Card
                cy_card = int(h * 0.30 + (1.0 - card_ease) * 24)
                card_w = int(w * 0.72)
                cx_card = (w - card_w) // 2
                ch_card = int(112 * scale)
                draw.rounded_rectangle([cx_card, cy_card, cx_card + card_w, cy_card + ch_card], radius=18, fill=(6, 11, 20, 190), outline=(*accent2, 210), width=2)
                draw.text((cx_card + int(26 * scale), cy_card + int(20 * scale)), f"KEY TAKEAWAY  //  {title[:28]}", fill=(*accent1, 255), font=f_pill)
                draw.text((cx_card + int(26 * scale), cy_card + int(56 * scale)), (caption[:44] + ("..." if len(caption) > 44 else "")), fill=(248, 250, 252, 255), font=f_card)
            elif scene_pos % 2 == 0:
                # Left Glassmorphic Insight Card
                gx = int(w * 0.045 - (1.0 - card_ease) * 90)
                gy = int(h * 0.16)
                gw = min(int(w * 0.48), int(460 * scale))
                gh = int(84 * scale)
                draw.rounded_rectangle([gx, gy, gx + gw, gy + gh], radius=14, fill=(6, 11, 20, 180), outline=(*accent1, 165), width=2)
                draw.rectangle([gx + 10, gy + 14, gx + 15, gy + gh - 14], fill=(*accent1, 255))
                draw.text((gx + 26, gy + int(14 * scale)), section[:24], fill=(*accent1, 255), font=f_pill)
                short_cap = caption[:34] + ("..." if len(caption) > 34 else "")
                draw.text((gx + 26, gy + int(44 * scale)), short_cap, fill=(248, 250, 252, 255), font=f_card)
            else:
                # Rotating HUD Arc + Keyword Stack (Top-Right below pill)
                rx = w - int(w * 0.09)
                ry = int(h * 0.22)
                rr = max(26, int(34 * scale))
                ang = int((t_norm * 360.0) % 360)
                draw.arc([rx - rr, ry - rr, rx + rr, ry + rr], start=ang, end=ang + 130, fill=(*accent1, 220), width=3)
                draw.arc([rx - rr + 8, ry - rr + 8, rx + rr - 8, ry + rr - 8], start=360 - ang, end=500 - ang, fill=(*accent2, 200), width=2)

            # 6. Live Audio-Reactive Waveform Equalizer
            env_idx = min(len(audio_env) - 1, global_frame_offset + f_idx) if audio_env else -1
            amp_lvl = audio_env[env_idx] if env_idx >= 0 else (0.35 + 0.25 * math.sin(t_norm * 14.0))
            n_bars = 22
            bar_w = max(4, int(6 * scale))
            gap = max(3, int(4 * scale))
            eq_total_w = n_bars * (bar_w + gap)
            eq_x0 = (w - eq_total_w) // 2
            eq_base_y = int(h * 0.73) if burn_captions else int(h * 0.86)
            for bi in range(n_bars):
                wave = 0.45 + 0.55 * abs(math.sin(t_norm * 18.0 + bi * 0.55 + scene_pos))
                bh = max(4, int((8 + 34 * amp_lvl * wave) * scale))
                bx = eq_x0 + bi * (bar_w + gap)
                col = accent1 if bi % 2 == 0 else accent2
                draw.rounded_rectangle([bx, eq_base_y - bh, bx + bar_w, eq_base_y], radius=2, fill=(*col, 220))

            # 7. Kinetic Word-by-Word Highlighted Captions with Active-Word Glow Pill
            if burn_captions and cap_words:
                cap_lines = _wrap_words(caption, max_chars=42 if w > h else 24)
                active_word_idx = min(len(cap_words) - 1, int(t_norm * len(cap_words)))
                line_h = int(38 * scale)
                box_h = len(cap_lines) * line_h + int(24 * scale)
                box_w = min(int(w * 0.88), max(320, int(max(len(ln) for ln in cap_lines) * 16 * scale + 56)))
                bx0 = (w - box_w) // 2
                by0 = int(h * 0.77)
                draw.rounded_rectangle([bx0, by0, bx0 + box_w, by0 + box_h], radius=16, fill=(6, 11, 20, 224), outline=(*accent1, 185), width=2)

                word_cursor = 0
                cy_txt = by0 + int(12 * scale)
                for ln in cap_lines:
                    ln_words = ln.split()
                    cx_txt = bx0 + int(24 * scale)
                    for lw in ln_words:
                        is_active = (word_cursor == active_word_idx)
                        is_past = (word_cursor < active_word_idx)
                        try:
                            adv = int(draw.textlength(lw + " ", font=f_cap))
                        except Exception:
                            adv = int(len(lw + " ") * 14 * scale)
                        if is_active:
                            draw.rounded_rectangle(
                                [cx_txt - 4, cy_txt - 2, cx_txt + adv - 2, cy_txt + line_h - 6],
                                radius=6,
                                fill=(*accent1, 55),
                            )
                        w_col = (250, 204, 21, 255) if is_active else ((0, 212, 255, 255) if is_past else (241, 245, 249, 240))
                        draw.text((cx_txt, cy_txt), lw + " ", fill=w_col, font=f_cap)
                        cx_txt += adv
                        word_cursor += 1
                    cy_txt += line_h

            merged = Image.alpha_composite(frame_img, ov).convert("RGB")
            enc.stdin.write(merged.tobytes())

        enc.stdin.close()
        enc.wait(timeout=120)
        if enc.returncode != 0:
            err_b = (enc.stderr.read() or b"").decode("utf-8", errors="replace")
            return False, dur, f"FFmpeg encode failed: {err_b[:200]}"
        return True, dur, "OK"
    except Exception as exc:
        return False, dur, str(exc)
    finally:
        if enc is not None and enc.stderr is not None:
            try:
                enc.stderr.close()
            except Exception:
                pass
        if vid_proc is not None:
            try:
                if vid_proc.stdout is not None:
                    vid_proc.stdout.close()
                vid_proc.kill()
                vid_proc.wait(timeout=2)
            except Exception:
                pass


def render_hybrid_pro_video(
    scenes: List[Dict],
    assets: List[Dict],
    title: str,
    audio_path: str,
    output_mp4_path: str,
    work_dir: str,
    resolution: Tuple[int, int] = (1280, 720),
    fps: int = 24,
    burn_captions: bool = True,
) -> Tuple[bool, str]:
    from video_studio.ffmpeg_renderer import _merge_and_mux_clips
    from video_studio.voiceover_and_captions import extract_audio_envelope

    ffmpeg_bin = find_ffmpeg_binary()
    if not ffmpeg_bin:
        return False, "FFmpeg binary system PATH mein nahi mila."

    os.makedirs(work_dir, exist_ok=True)
    os.makedirs(os.path.dirname(output_mp4_path) or ".", exist_ok=True)

    total_dur = sum(max(2.2, float(sc.get("duration_sec", 5.0))) for sc in scenes)
    total_frames = max(24, int(round(total_dur * fps)))
    audio_env = extract_audio_envelope(audio_path, fps=fps, total_duration=total_dur)

    frame_offsets = []
    cursor = 0
    for sc in scenes:
        frame_offsets.append(cursor)
        cursor += max(24, int(round(max(2.2, float(sc.get("duration_sec", 5.0))) * fps)))

    tasks = []
    for idx, (sc, asset) in enumerate(zip(scenes, assets), start=1):
        c_path = os.path.join(work_dir, f"hybrid_clip_{idx:03d}.mp4")
        tasks.append((idx, sc, asset, c_path, frame_offsets[idx - 1]))

    def _run_task(t):
        idx, sc, asset, c_path, offset = t
        ok, dur, msg = _render_hybrid_scene_clip(
            ffmpeg_bin=ffmpeg_bin,
            scene=sc,
            asset=asset,
            scene_pos=idx,
            total_scenes=len(scenes),
            title=title,
            clip_path=c_path,
            resolution=resolution,
            fps=fps,
            burn_captions=burn_captions,
            audio_env=audio_env,
            global_frame_offset=offset,
            total_video_frames=total_frames,
        )
        return idx, ok, dur, c_path, msg

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(_run_task, tasks))

    clip_paths = []
    clip_durations = []
    for idx, ok, dur, c_path, msg in sorted(results, key=lambda x: x[0]):
        if not ok:
            return False, f"Hybrid Pro Scene {idx} failed: {msg}"
        clip_paths.append(c_path)
        clip_durations.append(dur)

    return _merge_and_mux_clips(
        ffmpeg_bin=ffmpeg_bin,
        clip_paths=clip_paths,
        clip_durations=clip_durations,
        audio_path=audio_path,
        output_mp4_path=output_mp4_path,
        work_dir=work_dir,
        burn_captions=False,
    )
