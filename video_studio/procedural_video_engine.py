"""
video_studio/procedural_video_engine.py
ARIA 6.0 Pure Code-Driven Procedural HD Animated Video Engine.
Generates 100% programmatic motion-graphics frames (NumPy + Pillow vector math)
and streams raw RGB24 frames directly into FFmpeg stdin (zero static images,
zero intermediate PNGs, full 720p/1080p HD 16:9 & 9:16 support).
"""

import math
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from video_studio.ffmpeg_locator import find_ffmpeg_binary

# ---------------------------------------------------------------------------
# Easing & Math Helpers
# ---------------------------------------------------------------------------

def clamp(val: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if val < lo else (hi if val > hi else val)


def ease_out_cubic(t: float) -> float:
    t = clamp(t)
    return 1.0 - (1.0 - t) ** 3


def ease_out_back(t: float) -> float:
    t = clamp(t)
    c1 = 1.70158
    c3 = c1 + 1.0
    return 1.0 + c3 * ((t - 1.0) ** 3) + c1 * ((t - 1.0) ** 2)


def ease_in_out_sine(t: float) -> float:
    t = clamp(t)
    return -(math.cos(math.pi * t) - 1.0) / 2.0


# ---------------------------------------------------------------------------
# Themes & Palettes
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MotionTheme:
    name: str
    bg_top: Tuple[int, int, int]
    bg_bot: Tuple[int, int, int]
    primary: Tuple[int, int, int]
    secondary: Tuple[int, int, int]
    text_main: Tuple[int, int, int]
    text_muted: Tuple[int, int, int]
    card_bg: Tuple[int, int, int]


THEMES: Dict[str, MotionTheme] = {
    "cyber_grid": MotionTheme(
        name="cyber_grid",
        bg_top=(7, 12, 24),
        bg_bot=(14, 24, 46),
        primary=(0, 196, 255),
        secondary=(139, 92, 246),
        text_main=(248, 250, 252),
        text_muted=(148, 163, 184),
        card_bg=(14, 22, 40),
    ),
    "aurora_nebula": MotionTheme(
        name="aurora_nebula",
        bg_top=(10, 16, 32),
        bg_bot=(22, 14, 42),
        primary=(45, 212, 191),
        secondary=(168, 85, 247),
        text_main=(248, 250, 252),
        text_muted=(165, 180, 203),
        card_bg=(16, 20, 42),
    ),
    "neural_network": MotionTheme(
        name="neural_network",
        bg_top=(6, 15, 28),
        bg_bot=(12, 32, 48),
        primary=(56, 189, 248),
        secondary=(16, 185, 129),
        text_main=(248, 250, 252),
        text_muted=(148, 163, 184),
        card_bg=(10, 24, 40),
    ),
    "data_pulse": MotionTheme(
        name="data_pulse",
        bg_top=(9, 14, 26),
        bg_bot=(18, 28, 44),
        primary=(16, 185, 129),
        secondary=(0, 180, 255),
        text_main=(248, 250, 252),
        text_muted=(148, 163, 184),
        card_bg=(14, 24, 38),
    ),
    "kinetic_minimal": MotionTheme(
        name="kinetic_minimal",
        bg_top=(14, 14, 20),
        bg_bot=(28, 22, 36),
        primary=(245, 158, 11),
        secondary=(236, 72, 153),
        text_main=(250, 250, 252),
        text_muted=(180, 184, 196),
        card_bg=(24, 22, 32),
    ),
    "viral_minimal": MotionTheme(
        name="viral_minimal",
        bg_top=(10, 11, 14),
        bg_bot=(16, 18, 24),
        primary=(255, 107, 0),
        secondary=(239, 68, 68),
        text_main=(248, 250, 252),
        text_muted=(156, 163, 175),
        card_bg=(20, 24, 34),
    ),
}

_THEME_ORDER = ["cyber_grid", "aurora_nebula", "neural_network", "data_pulse", "kinetic_minimal", "viral_minimal"]

_FONT_CANDIDATES = [
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
]

_FONT_CACHE: Dict[Tuple[int, bool], ImageFont.ImageFont] = {}


def _get_font(size: int, bold: bool = True) -> ImageFont.ImageFont:
    key = (size, bold)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    candidates = _FONT_CANDIDATES if bold else [
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    for fp in candidates:
        if os.path.exists(fp):
            try:
                fnt = ImageFont.truetype(fp, size=max(10, size))
                _FONT_CACHE[key] = fnt
                return fnt
            except Exception:
                pass
    fnt = ImageFont.load_default()
    _FONT_CACHE[key] = fnt
    return fnt


def _wrap_lines(text: str, max_chars: int) -> List[str]:
    words = (text or "").split()
    lines: List[str] = []
    cur: List[str] = []
    for w in words:
        if sum(len(x) + 1 for x in cur) + len(w) <= max_chars:
            cur.append(w)
        else:
            if cur:
                lines.append(" ".join(cur))
            cur = [w]
    if cur:
        lines.append(" ".join(cur))
    return lines


def _build_gradient_base(w: int, h: int, top: Tuple[int, int, int], bot: Tuple[int, int, int]) -> np.ndarray:
    """Fast vectorized gradient base + cinematic radial vignette (H, W, 3) uint8."""
    y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    x = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :, None]
    mix = 0.78 * y + 0.22 * x
    t_arr = np.array(top, dtype=np.float32)[None, None, :]
    b_arr = np.array(bot, dtype=np.float32)[None, None, :]
    arr = t_arr * (1.0 - mix) + b_arr * mix
    # Subtle studio vignette
    vx = (x - 0.5) * 2.0
    vy = (y - 0.5) * 2.0
    vig = 1.0 - 0.28 * np.clip((vx ** 2 + vy ** 2) * 0.65, 0.0, 1.0)
    arr *= vig
    return np.clip(arr, 0, 255).astype(np.uint8)


def _blend_glow_orb(
    frame: np.ndarray,
    cx: int,
    cy: int,
    radius: int,
    color: Tuple[int, int, int],
    intensity: float = 0.35,
) -> None:
    """In-place fast bounding-box radial glow orb using NumPy."""
    h, w, _ = frame.shape
    x0 = max(0, cx - radius)
    x1 = min(w, cx + radius)
    y0 = max(0, cy - radius)
    y1 = min(h, cy + radius)
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.ogrid[y0:y1, x0:x1]
    dist2 = ((xx - cx) ** 2 + (yy - cy) ** 2).astype(np.float32)
    r2 = float(max(1, radius * radius))
    falloff = np.maximum(0.0, 1.0 - dist2 / r2) ** 2 * intensity
    patch = frame[y0:y1, x0:x1].astype(np.float32)
    c_arr = np.array(color, dtype=np.float32)[None, None, :]
    patch += (c_arr - patch * 0.2) * falloff[:, :, None]
    frame[y0:y1, x0:x1] = np.clip(patch, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Procedural Scene Archetype Renderers
# ---------------------------------------------------------------------------

def _draw_aurora_waves(draw: ImageDraw.ImageDraw, w: int, h: int, t: float, theme: MotionTheme) -> None:
    """Draws flowing multi-layer procedural sine-wave ribbons."""
    p = theme.primary
    s = theme.secondary
    layers = [
        (0.68, 0.045, 2.2, 1.8, (*p, 70), 3),
        (0.73, 0.035, 3.1, -1.4, (*s, 60), 2),
        (0.78, 0.028, 1.6, 2.5, (*p, 45), 2),
    ]
    step = max(16, w // 48)
    for y_frac, amp_frac, freq, speed, col, width in layers:
        pts = []
        base_y = h * y_frac
        amp = h * amp_frac
        for x in range(0, w + step, step):
            nx = x / max(1, w)
            y = base_y + math.sin(nx * freq * math.pi * 2 + t * speed) * amp
            y += math.cos(nx * (freq * 0.5) * math.pi * 2 - t * speed * 0.7) * (amp * 0.4)
            pts.append((x, int(y)))
        if len(pts) >= 2:
            draw.line(pts, fill=col[:3], width=width)


def _draw_cyber_grid(draw: ImageDraw.ImageDraw, w: int, h: int, t: float, theme: MotionTheme) -> None:
    """Draws animated perspective/parallax cyber grid lines."""
    p = theme.primary
    grid_col = (
        max(12, theme.bg_top[0] + p[0] // 7),
        max(18, theme.bg_top[1] + p[1] // 7),
        max(30, theme.bg_top[2] + p[2] // 7),
    )
    spacing = max(60, w // 18)
    offset_x = int((t * 36) % spacing)
    offset_y = int((t * 24) % spacing)
    for x in range(-spacing + offset_x, w + spacing, spacing):
        draw.line([(x, 0), (x, h)], fill=grid_col, width=1)
    for y in range(-spacing + offset_y, h + spacing, spacing):
        draw.line([(0, y), (w, y)], fill=grid_col, width=1)


def _draw_neural_visual(
    draw: ImageDraw.ImageDraw,
    box: Tuple[int, int, int, int],
    t: float,
    prog: float,
    theme: MotionTheme,
    seed: int,
) -> None:
    """Animated interconnected neural constellation with traveling signal pulses."""
    x0, y0, x1, y1 = box
    bw = max(80, x1 - x0)
    bh = max(80, y1 - y0)
    rng = np.random.default_rng(seed + 101)
    n_nodes = 14
    base_pts = rng.uniform(0.12, 0.88, size=(n_nodes, 2))
    nodes = []
    for i in range(n_nodes):
        dx = math.sin(t * 1.3 + i * 1.1) * 0.03
        dy = math.cos(t * 1.1 + i * 0.9) * 0.03
        nx = x0 + int((base_pts[i, 0] + dx) * bw)
        ny = y0 + int((base_pts[i, 1] + dy) * bh)
        nodes.append((nx, ny))

    enter = ease_out_cubic(min(1.0, prog * 2.2))
    edge_col = (
        (theme.bg_bot[0] + theme.primary[0]) // 2,
        (theme.bg_bot[1] + theme.primary[1]) // 2,
        (theme.bg_bot[2] + theme.primary[2]) // 2,
    )
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            dist = math.hypot(nodes[i][0] - nodes[j][0], nodes[i][1] - nodes[j][1])
            if dist < min(bw, bh) * 0.46:
                ex = int(nodes[i][0] + (nodes[j][0] - nodes[i][0]) * enter)
                ey = int(nodes[i][1] + (nodes[j][1] - nodes[i][1]) * enter)
                draw.line([nodes[i], (ex, ey)], fill=edge_col, width=2)
                # Traveling data pulse
                if (i + j) % 3 == 0 and enter > 0.85:
                    u = (t * 0.65 + (i * 0.17)) % 1.0
                    px = int(nodes[i][0] + (nodes[j][0] - nodes[i][0]) * u)
                    py = int(nodes[i][1] + (nodes[j][1] - nodes[i][1]) * u)
                    draw.ellipse([px - 4, py - 4, px + 4, py + 4], fill=theme.secondary)

    for i, (nx, ny) in enumerate(nodes):
        r = int((7 + 3 * math.sin(t * 2.4 + i)) * enter)
        col = theme.primary if i % 2 == 0 else theme.secondary
        draw.ellipse([nx - r - 3, ny - r - 3, nx + r + 3, ny + r + 3], outline=col, width=2)
        draw.ellipse([nx - r, ny - r, nx + r, ny + r], fill=col)


def _draw_data_bars_visual(
    draw: ImageDraw.ImageDraw,
    box: Tuple[int, int, int, int],
    t: float,
    prog: float,
    theme: MotionTheme,
    seed: int,
) -> None:
    """Animated rising bar chart + smooth trend curve + KPI ring."""
    x0, y0, x1, y1 = box
    bw = max(120, x1 - x0)
    bh = max(120, y1 - y0)
    draw.rounded_rectangle([x0, y0, x1, y1], radius=18, fill=theme.card_bg, outline=theme.primary, width=2)

    rng = np.random.default_rng(seed + 42)
    targets = rng.uniform(0.35, 0.92, size=6)
    anim = ease_out_cubic(min(1.0, prog * 1.8))

    pad = int(bw * 0.10)
    chart_w = bw - pad * 2
    chart_h = int(bh * 0.58)
    base_y = y1 - int(bh * 0.16)
    bar_slot = chart_w // 6
    bar_w = max(14, int(bar_slot * 0.58))

    f_lbl = _get_font(max(14, int(bh * 0.055)), bold=True)
    draw.text((x0 + pad, y0 + int(bh * 0.07)), "REAL-TIME ANALYTICS", fill=theme.primary, font=f_lbl)

    curve_pts = []
    for i, tv in enumerate(targets):
        pulse = 1.0 + 0.04 * math.sin(t * 2.8 + i * 0.8)
        cur_h = int(chart_h * tv * anim * pulse)
        bx0 = x0 + pad + i * bar_slot + (bar_slot - bar_w) // 2
        by0 = base_y - cur_h
        col = theme.primary if i % 2 == 0 else theme.secondary
        draw.rounded_rectangle([bx0, by0, bx0 + bar_w, base_y], radius=6, fill=col)
        curve_pts.append((bx0 + bar_w // 2, by0 - 10))

    if len(curve_pts) >= 2:
        draw.line(curve_pts, fill=theme.text_main, width=3)
        for px, py in curve_pts:
            draw.ellipse([px - 5, py - 5, px + 5, py + 5], fill=theme.primary, outline=theme.text_main, width=2)


def _draw_orbital_rings_visual(
    draw: ImageDraw.ImageDraw,
    box: Tuple[int, int, int, int],
    t: float,
    prog: float,
    theme: MotionTheme,
) -> None:
    """Animated concentric orbital rings with orbiting satellites."""
    x0, y0, x1, y1 = box
    cx = (x0 + x1) // 2
    cy = (y0 + y1) // 2
    max_r = max(40, int(min(x1 - x0, y1 - y0) * 0.42))
    enter = ease_out_back(min(1.0, prog * 2.0))

    for idx, frac in enumerate([0.38, 0.64, 0.90]):
        r = max(10, int(max_r * frac * enter))
        col = theme.primary if idx % 2 == 0 else theme.secondary
        start_deg = (t * (45 + idx * 25) * (1 if idx % 2 == 0 else -1)) % 360
        draw.arc([cx - r, cy - r, cx + r, cy + r], start=start_deg, end=start_deg + 240, fill=col, width=4)
        ang = math.radians(start_deg + 240)
        ox = cx + int(math.cos(ang) * r)
        oy = cy + int(math.sin(ang) * r)
        draw.ellipse([ox - 7, oy - 7, ox + 7, oy + 7], fill=theme.text_main, outline=col, width=2)

    core_r = max(8, int(max_r * 0.16 * (1.0 + 0.1 * math.sin(t * 4.0))))
    draw.ellipse([cx - core_r, cy - core_r, cx + core_r, cy + core_r], fill=theme.primary)


def _draw_timeline_visual(
    draw: ImageDraw.ImageDraw,
    box: Tuple[int, int, int, int],
    t: float,
    prog: float,
    theme: MotionTheme,
    scene_idx: int,
) -> None:
    """Animated vertical milestone / step progression card."""
    x0, y0, x1, y1 = box
    bw = max(120, x1 - x0)
    bh = max(120, y1 - y0)
    draw.rounded_rectangle([x0, y0, x1, y1], radius=18, fill=theme.card_bg, outline=theme.secondary, width=2)

    steps = ["01  ANALYZE", "02  SYNTHESIZE", "03  OPTIMIZE", "04  DEPLOY"]
    pad_x = int(bw * 0.12)
    top_y = y0 + int(bh * 0.16)
    step_h = int((bh * 0.72) / len(steps))
    f_step = _get_font(max(15, int(bh * 0.06)), bold=True)

    line_x = x0 + pad_x + 14
    draw.line([(line_x, top_y + 14), (line_x, top_y + step_h * (len(steps) - 1) + 14)], fill=theme.text_muted, width=2)

    active_idx = min(len(steps) - 1, int(prog * len(steps)))
    for i, label in enumerate(steps):
        sy = top_y + i * step_h
        item_prog = ease_out_cubic(clamp((prog * len(steps)) - i * 0.65))
        done = i <= active_idx
        node_col = theme.primary if done else theme.text_muted
        r = 12 if i == active_idx else 9
        draw.ellipse([line_x - r, sy + 14 - r, line_x + r, sy + 14 + r], fill=node_col if done else theme.card_bg, outline=node_col, width=3)
        shift_x = int((1.0 - item_prog) * 26)
        txt_col = theme.text_main if done else theme.text_muted
        draw.text((line_x + 28 + shift_x, sy + 3), label, fill=txt_col, font=f_step)


def _draw_audio_equalizer(
    draw: ImageDraw.ImageDraw,
    x0: int,
    y_bot: int,
    width: int,
    max_h: int,
    t: float,
    theme: MotionTheme,
    n_bars: int = 18,
) -> None:
    """Procedural animated audio-spectrum equalizer bars."""
    slot = max(4, width // n_bars)
    bar_w = max(2, int(slot * 0.6))
    for i in range(n_bars):
        amp = 0.25 + 0.75 * abs(math.sin(t * 5.2 + i * 0.55) * math.cos(t * 2.1 + i * 0.3))
        bh = max(4, int(max_h * amp))
        bx = x0 + i * slot
        col = theme.primary if i % 2 == 0 else theme.secondary
        draw.rounded_rectangle([bx, y_bot - bh, bx + bar_w, y_bot], radius=2, fill=col)


def _draw_waveform_visual(
    draw: ImageDraw.ImageDraw,
    box: Tuple[int, int, int, int],
    t: float,
    prog: float,
    energy: float,
    theme: MotionTheme,
) -> None:
    """Audio-reactive dual mirrored waveform card."""
    x0, y0, x1, y1 = box
    bw = max(120, x1 - x0)
    bh = max(120, y1 - y0)
    draw.rounded_rectangle([x0, y0, x1, y1], radius=18, fill=theme.card_bg, outline=theme.primary, width=2)
    cy = (y0 + y1) // 2
    n_bars = 26
    pad_x = int(bw * 0.08)
    usable_w = bw - pad_x * 2
    slot = max(4, usable_w // n_bars)
    bar_w = max(3, int(slot * 0.58))
    max_amp = int(bh * 0.36 * (0.45 + 0.85 * energy))
    f_lbl = _get_font(max(13, int(bh * 0.055)), bold=True)
    draw.text((x0 + pad_x, y0 + int(bh * 0.08)), "AUDIO-REACTIVE WAVEFORM", fill=theme.primary, font=f_lbl)
    for i in range(n_bars):
        wave = abs(math.sin(t * 6.5 + i * 0.42) * math.cos(t * 2.7 - i * 0.21))
        h_half = max(4, int(max_amp * (0.25 + 0.75 * wave)))
        bx = x0 + pad_x + i * slot
        col = theme.primary if i % 2 == 0 else theme.secondary
        draw.rounded_rectangle([bx, cy - h_half, bx + bar_w, cy + h_half], radius=3, fill=col)


def _draw_perspective_horizon(
    draw: ImageDraw.ImageDraw,
    box: Tuple[int, int, int, int],
    t: float,
    prog: float,
    theme: MotionTheme,
) -> None:
    """3D perspective converging horizon grid + glowing orb."""
    x0, y0, x1, y1 = box
    bw = max(120, x1 - x0)
    bh = max(120, y1 - y0)
    draw.rounded_rectangle([x0, y0, x1, y1], radius=18, fill=theme.card_bg, outline=theme.secondary, width=2)
    hy = y0 + int(bh * 0.42)
    cx = (x0 + x1) // 2
    orb_r = max(20, int(min(bw, bh) * 0.16 * (0.9 + 0.1 * math.sin(t * 3.0))))
    draw.ellipse([cx - orb_r, hy - orb_r, cx + orb_r, hy + orb_r], fill=theme.primary, outline=theme.text_main, width=2)
    draw.line([(x0 + 10, hy), (x1 - 10, hy)], fill=theme.primary, width=2)
    # Perspective rays from vanishing point
    for k in range(-5, 6):
        bx = cx + int((k / 5.0) * (bw * 0.48))
        draw.line([(cx, hy), (bx, y1 - 8)], fill=theme.secondary, width=1)
    # Scrolling horizontal depth lines
    for i in range(6):
        u = ((i / 6.0) + (t * 0.45)) % 1.0
        ly = hy + int((u ** 1.8) * (y1 - 8 - hy))
        draw.line([(x0 + 12, ly), (x1 - 12, ly)], fill=theme.primary, width=1)


def _draw_branded_hud(
    draw: ImageDraw.ImageDraw,
    w: int,
    h: int,
    scene_idx: int,
    total_scenes: int,
    t: float,
    scene_start_sec: float,
    total_video_sec: float,
    theme: MotionTheme,
    scale: float,
    pad_x: int,
) -> None:
    """Draws sleek branded ARIA STUDIO top bar + live timecode."""
    top_y = int(h * 0.035)
    pill_h = max(24, int(34 * scale))
    f_hud = _get_font(max(12, int(18 * scale)), bold=True)

    # Top-left studio brand pill
    brand_txt = "  ARIA STUDIO  •  HD MOTION"
    brand_w = int(280 * scale)
    draw.rounded_rectangle([pad_x, top_y, pad_x + brand_w, top_y + pill_h], radius=pill_h // 2, fill=theme.card_bg, outline=theme.primary, width=1)
    dot_r = max(3, int(5 * scale))
    dot_x = pad_x + int(16 * scale)
    dot_y = top_y + pill_h // 2
    draw.ellipse([dot_x - dot_r, dot_y - dot_r, dot_x + dot_r, dot_y + dot_r], fill=theme.primary)
    draw.text((dot_x + int(10 * scale), top_y + int(6 * scale)), brand_txt.strip(), fill=theme.text_main, font=f_hud)

    # Top-right live timecode
    cur_sec = scene_start_sec + t
    tc_txt = f"{int(cur_sec // 60):02d}:{int(cur_sec % 60):02d} / {int(total_video_sec // 60):02d}:{int(total_video_sec % 60):02d}  •  CH {scene_idx:02d}/{total_scenes:02d}"
    tc_w = int(260 * scale)
    tc_x = w - pad_x - tc_w
    draw.rounded_rectangle([tc_x, top_y, tc_x + tc_w, top_y + pill_h], radius=pill_h // 2, fill=theme.card_bg, outline=theme.secondary, width=1)
    draw.text((tc_x + int(16 * scale), top_y + int(6 * scale)), tc_txt, fill=theme.text_muted, font=f_hud)


def _draw_kinetic_captions(
    draw: ImageDraw.ImageDraw,
    w: int,
    h: int,
    caption_txt: str,
    prog: float,
    theme: MotionTheme,
    is_portrait: bool,
    scale: float,
) -> None:
    """Code-rendered TikTok/YouTube-style kinetic word-highlighted pill captions."""
    words = (caption_txt or "").strip().split()
    if not words:
        return
    chunk_size = 5 if is_portrait else 7
    chunks = [words[i : i + chunk_size] for i in range(0, len(words), chunk_size)]
    if not chunks:
        return
    c_idx = min(len(chunks) - 1, int(prog * len(chunks)))
    chunk = chunks[c_idx]
    local_prog = (prog * len(chunks)) - c_idx
    active_w_idx = min(len(chunk) - 1, int(local_prog * len(chunk)))

    f_cap = _get_font(max(20, int(34 * scale)), bold=True)
    space_w = max(8, int(12 * scale))
    word_widths = []
    for wd in chunk:
        try:
            bbox = draw.textbbox((0, 0), wd, font=f_cap)
            word_widths.append(bbox[2] - bbox[0])
        except Exception:
            word_widths.append(int(len(wd) * 16 * scale))

    total_w = sum(word_widths) + space_w * max(0, len(chunk) - 1)
    pad_x = int(26 * scale)
    pad_y = int(14 * scale)
    pill_w = min(int(w * 0.90), total_w + pad_x * 2)
    pill_h = int(58 * scale)
    px0 = (w - pill_w) // 2
    py0 = int(h * (0.815 if is_portrait else 0.825))
    draw.rounded_rectangle(
        [px0, py0, px0 + pill_w, py0 + pill_h],
        radius=pill_h // 2,
        fill=(8, 13, 24),
        outline=theme.primary,
        width=2,
    )

    cur_x = px0 + (pill_w - total_w) // 2
    ty = py0 + pad_y - int(2 * scale)
    for wi, (wd, ww) in enumerate(zip(chunk, word_widths)):
        if wi == active_w_idx:
            draw.rounded_rectangle(
                [cur_x - 6, py0 + 6, cur_x + ww + 6, py0 + pill_h - 6],
                radius=10,
                fill=theme.primary,
            )
            draw.text((cur_x, ty), wd, fill=(7, 12, 24), font=f_cap)
        else:
            draw.text((cur_x, ty), wd, fill=theme.text_main, font=f_cap)
        cur_x += ww + space_w


# ---------------------------------------------------------------------------
# Main Frame Renderer & FFmpeg Rawvideo Pipe
# ---------------------------------------------------------------------------

def render_procedural_scene_clip(
    scene: Dict,
    scene_idx: int,
    total_scenes: int,
    title: str,
    output_clip_path: str,
    resolution: Tuple[int, int] = (1280, 720),
    fps: int = 24,
    theme_name: str = "auto",
    ffmpeg_bin: Optional[str] = None,
    burn_captions: bool = True,
    audio_env: Optional[List[float]] = None,
    duration_override_sec: Optional[float] = None,
    scene_start_sec: float = 0.0,
    total_video_sec: float = 30.0,
) -> Tuple[bool, str]:
    """
    Renders a single scene purely via code (NumPy + Pillow vector animation)
    and pipes raw RGB24 frames directly to FFmpeg -> H.264 MP4 clip.
    """
    ffmpeg_bin = ffmpeg_bin or find_ffmpeg_binary()
    if not ffmpeg_bin:
        return False, "FFmpeg binary not found."

    w, h = resolution
    dur = max(2.0, float(duration_override_sec if duration_override_sec is not None else scene.get("duration_sec", 5.0)))
    total_frames = max(24, int(round(dur * fps)))

    chosen_key = theme_name if theme_name in THEMES else _THEME_ORDER[(scene_idx - 1) % len(_THEME_ORDER)]
    theme = THEMES[chosen_key]

    os.makedirs(os.path.dirname(output_clip_path) or ".", exist_ok=True)

    # Precompute static gradient base once per scene
    base_arr = _build_gradient_base(w, h, theme.bg_top, theme.bg_bot)

    # Deterministic particles for this scene
    rng = np.random.default_rng(scene_idx * 997 + 13)
    n_particles = 28
    p_x = rng.uniform(0.0, 1.0, n_particles)
    p_y = rng.uniform(0.0, 1.0, n_particles)
    p_vx = rng.uniform(-0.025, 0.025, n_particles)
    p_vy = rng.uniform(-0.04, -0.01, n_particles)
    p_r = rng.integers(2, 6, n_particles)

    is_portrait = h > w
    scale = (w / 1080.0) if is_portrait else (w / 1920.0)

    f_badge = _get_font(max(16, int(24 * scale)), bold=True)
    f_title = _get_font(max(28, int(54 * scale)), bold=True)
    f_body = _get_font(max(20, int(34 * scale)), bold=False)

    section = str(scene.get("section") or f"Scene {scene_idx}").upper()
    caption_txt = str(scene.get("caption") or scene.get("narration") or "").strip()
    title_lines = _wrap_lines(title, max_chars=22 if is_portrait else 28)[:2]
    body_words = caption_txt.split()

    archetype = (scene_idx - 1) % 6  # 0: Orbital, 1: Data Bars, 2: Neural, 3: Waveform, 4: Timeline, 5: Perspective

    cmd = [
        ffmpeg_bin, "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}",
        "-r", str(fps),
        "-i", "-",
        "-an",
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-threads", "0",
        "-crf", "20",
        "-pix_fmt", "yuv420p",
        output_clip_path,
    ]

    creationflags = 0x08000000 if sys.platform == "win32" else 0
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        creationflags=creationflags,
    )

    try:
        for f_idx in range(total_frames):
            t = f_idx / float(fps)
            prog = f_idx / float(max(1, total_frames - 1))

            frame = base_arr.copy()

            # Animated glowing orbs
            orb1_x = int(w * (0.78 + 0.08 * math.sin(t * 0.9)))
            orb1_y = int(h * (0.28 + 0.06 * math.cos(t * 0.7)))
            _blend_glow_orb(frame, orb1_x, orb1_y, int(min(w, h) * 0.34), theme.primary, 0.28)

            orb2_x = int(w * (0.22 + 0.07 * math.cos(t * 0.8)))
            orb2_y = int(h * (0.76 + 0.06 * math.sin(t * 1.1)))
            _blend_glow_orb(frame, orb2_x, orb2_y, int(min(w, h) * 0.28), theme.secondary, 0.24)

            img = Image.fromarray(frame, mode="RGB")
            draw = ImageDraw.Draw(img)

            # Background procedural layer
            if chosen_key in ("cyber_grid", "data_pulse"):
                _draw_cyber_grid(draw, w, h, t, theme)
            _draw_aurora_waves(draw, w, h, t, theme)

            # Drifting particles
            for i in range(n_particles):
                px = int(((p_x[i] + p_vx[i] * t) % 1.0) * w)
                py = int(((p_y[i] + p_vy[i] * t) % 1.0) * h)
                pr = int(p_r[i] * scale) + 1
                col = theme.primary if i % 2 == 0 else theme.secondary
                draw.ellipse([px - pr, py - pr, px + pr, py + pr], fill=col)

            # Layout geometry (Landscape 16:9 vs Portrait 9:16)
            enter = ease_out_cubic(min(1.0, prog * 3.0))
            slide_y = int((1.0 - enter) * 40 * scale)

            if is_portrait:
                pad_x = int(w * 0.08)
                text_top = int(h * 0.12) + slide_y
                vis_box = (pad_x, int(h * 0.50), w - pad_x, int(h * 0.80))
                max_body_chars = 28
            else:
                pad_x = int(w * 0.065)
                text_top = int(h * 0.16) + slide_y
                vis_box = (int(w * 0.56), int(h * 0.18), int(w * 0.93), int(h * 0.78))
                max_body_chars = 36

            energy = audio_env[f_idx] if (audio_env and f_idx < len(audio_env)) else (0.45 + 0.35 * abs(math.sin(t * 4.5)))

            # Branded HUD
            _draw_branded_hud(draw, w, h, scene_idx, total_scenes, t, scene_start_sec, total_video_sec, theme, scale, pad_x)

            # Right/Bottom procedural motion graphic
            if archetype == 0:
                _draw_orbital_rings_visual(draw, vis_box, t, prog, theme)
            elif archetype == 1:
                _draw_data_bars_visual(draw, vis_box, t, prog, theme, scene_idx)
            elif archetype == 2:
                _draw_neural_visual(draw, vis_box, t, prog, theme, scene_idx)
            elif archetype == 3:
                _draw_waveform_visual(draw, vis_box, t, prog, energy, theme)
            elif archetype == 4:
                _draw_timeline_visual(draw, vis_box, t, prog, theme, scene_idx)
            else:
                _draw_perspective_horizon(draw, vis_box, t, prog, theme)

            # Left/Top kinetic typography & accent bar
            accent_h = int((h * 0.30 if is_portrait else h * 0.54) * enter)
            draw.rounded_rectangle(
                [pad_x, text_top, pad_x + max(6, int(10 * scale)), text_top + max(10, accent_h)],
                radius=4,
                fill=theme.primary,
            )

            tx = pad_x + int(32 * scale)
            badge_txt = f"SCENE {scene_idx:02d} / {total_scenes:02d}  •  {section[:22]}"
            badge_w = min(int(w * 0.78), int(len(badge_txt) * 14 * scale + 36 * scale))
            badge_h = max(28, int(40 * scale))
            draw.rounded_rectangle(
                [tx, text_top, tx + badge_w, text_top + badge_h],
                radius=badge_h // 2,
                fill=theme.card_bg,
                outline=theme.primary,
                width=2,
            )
            draw.text((tx + int(16 * scale), text_top + int(7 * scale)), badge_txt, fill=theme.primary, font=f_badge)

            # Title lines
            cur_y = text_top + badge_h + int(28 * scale)
            for tl in title_lines:
                draw.text((tx, cur_y), tl, fill=theme.text_main, font=f_title)
                cur_y += int(66 * scale)

            # Animated underline
            line_w = int((w * 0.38 if not is_portrait else w * 0.65) * ease_out_cubic(min(1.0, prog * 2.4)))
            draw.rounded_rectangle([tx, cur_y + 4, tx + max(8, line_w), cur_y + 8], radius=2, fill=theme.secondary)
            cur_y += int(28 * scale)

            # Kinetic word-by-word reveal for scene caption
            if body_words:
                reveal_count = max(1, int(len(body_words) * clamp(prog * 1.45, 0.12, 1.0)))
                shown_text = " ".join(body_words[:reveal_count])
                for bl in _wrap_lines(shown_text, max_chars=max_body_chars)[:4]:
                    draw.text((tx, cur_y), bl, fill=theme.text_muted, font=f_body)
                    cur_y += int(46 * scale)

            # Code-rendered kinetic word-highlighted captions
            if burn_captions and caption_txt:
                _draw_kinetic_captions(draw, w, h, caption_txt, prog, theme, is_portrait, scale)

            # Audio-reactive equalizer + sleek bottom progress bar
            eq_y = int(h * 0.925)
            _draw_audio_equalizer(draw, pad_x, eq_y, int(w * 0.22), int((22 + 26 * energy) * scale), t, theme)

            bar_y = int(h * 0.945)
            bar_w_total = w - pad_x * 2
            overall_prog = ((scene_idx - 1) + prog) / float(max(1, total_scenes))
            draw.rounded_rectangle([pad_x, bar_y, pad_x + bar_w_total, bar_y + 6], radius=3, fill=theme.card_bg)
            draw.rounded_rectangle(
                [pad_x, bar_y, pad_x + max(8, int(bar_w_total * overall_prog)), bar_y + 6],
                radius=3,
                fill=theme.primary,
            )

            proc.stdin.write(img.tobytes())

        proc.stdin.close()
        stderr_bytes = proc.stderr.read()
        proc.stderr.close()
        rc = proc.wait(timeout=60)
        if rc != 0 or not os.path.exists(output_clip_path) or os.path.getsize(output_clip_path) < 1024:
            err = (stderr_bytes or b"").decode("utf-8", errors="replace")[-300:]
            return False, f"FFmpeg rawvideo render failed (rc={rc}): {err}"
        return True, output_clip_path
    except Exception as e:
        try:
            proc.kill()
        except Exception:
            pass
        return False, f"Procedural render exception: {e}"


def render_procedural_scenes_parallel(
    scenes: List[Dict],
    title: str,
    work_dir: str,
    resolution: Tuple[int, int] = (1280, 720),
    fps: int = 24,
    theme_name: str = "auto",
    max_workers: Optional[int] = None,
    burn_captions: bool = True,
    audio_env: Optional[List[float]] = None,
    xfade_dur: float = 0.40,
) -> Tuple[bool, List[str], List[float], str]:
    """Renders all scenes in parallel using procedural motion graphics."""
    ffmpeg_bin = find_ffmpeg_binary()
    if not ffmpeg_bin:
        return False, [], [], "FFmpeg binary system PATH mein nahi mila."

    os.makedirs(work_dir, exist_ok=True)
    total = len(scenes)
    workers = max_workers or min(3, max(1, (os.cpu_count() or 2) // 2))

    # Precompute exact audio-synced timestamps & xfade overlap compensation
    total_video_sec = sum(max(2.0, float(sc.get("duration_sec", 5.0))) for sc in scenes)
    scene_items = []
    frame_cursor = 0
    sec_cursor = 0.0
    for idx, sc in enumerate(scenes, start=1):
        audio_dur = max(2.0, float(sc.get("duration_sec", 5.0)))
        # Add xfade_dur to non-final clips so xfade overlap keeps total video == exact audio duration
        visual_dur = audio_dur + (xfade_dur if (total >= 2 and idx < total) else 0.0)
        n_f = max(24, int(round(audio_dur * fps)))
        sc_env = audio_env[frame_cursor : frame_cursor + n_f] if audio_env else None
        frame_cursor += n_f
        scene_items.append((idx, sc, sc_env, visual_dur, sec_cursor))
        sec_cursor += audio_dur

    def _task(item):
        idx, sc, sc_env, visual_dur, start_sec = item
        clip_path = os.path.join(work_dir, f"proc_clip_{idx:03d}.mp4")
        ok, msg = render_procedural_scene_clip(
            scene=sc,
            scene_idx=idx,
            total_scenes=total,
            title=title,
            output_clip_path=clip_path,
            resolution=resolution,
            fps=fps,
            theme_name=theme_name,
            ffmpeg_bin=ffmpeg_bin,
            burn_captions=burn_captions,
            audio_env=sc_env,
            duration_override_sec=visual_dur,
            scene_start_sec=start_sec,
            total_video_sec=total_video_sec,
        )
        return idx, ok, clip_path, visual_dur, msg

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_task, scene_items))

    clip_paths: List[str] = []
    clip_durations: List[float] = []
    for idx, ok, clip_path, dur, msg in results:
        if not ok:
            return False, [], [], f"Scene {idx} procedural render failed: {msg}"
        clip_paths.append(clip_path)
        clip_durations.append(dur)

    return True, clip_paths, clip_durations, "OK"
