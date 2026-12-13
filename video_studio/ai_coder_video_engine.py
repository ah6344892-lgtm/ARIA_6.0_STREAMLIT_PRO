"""
video_studio/ai_coder_video_engine.py
ARIA 6.0 Pro — Live AI Codex-Style Code-Driven Video Generator.
Uses Live Gemini AI to write executable Python/Pillow/NumPy motion-graphics code
tailored to the user's topic & storyboard, validates it via AST security sandbox,
smoke-tests + auto-repairs any errors, and renders HD MP4 frames in parallel to FFmpeg.
"""

import ast
import math
import os
import random
import re
import subprocess
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from video_studio.ffmpeg_locator import detect_best_h264_encoder, find_ffmpeg_binary
from video_studio.voiceover_and_captions import extract_audio_envelope
from video_studio.procedural_video_engine import (
    THEMES,
    clamp,
    ease_in_out_sine,
    ease_out_back,
    ease_out_cubic,
)
from video_studio.viral_motion_kit import (
    draw_viral_grid_bg,
    draw_editorial_header,
    draw_headline_highlight,
    draw_mannequin_character,
    draw_chat_bubble,
    draw_strikethrough_callout,
    draw_tilted_mockup_cards,
    draw_radar_route_map,
    draw_step_progress_bar,
)

def pick_theme(theme_name: str = 'auto'):
    if theme_name in THEMES:
        return THEMES[theme_name]
    return THEMES['cyber_grid']


def _load_font(size: int, bold: bool = False):
    candidates = (
        ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]
        if bold
        else ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    )
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Safe Helpers Injected Into AI Scene Renderer Namespace
# ---------------------------------------------------------------------------

def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * clamp(t)


def lerp_color(c1: Tuple[int, int, int], c2: Tuple[int, int, int], t: float) -> Tuple[int, int, int]:
    t = clamp(t)
    return (
        int(c1[0] + (c2[0] - c1[0]) * t),
        int(c1[1] + (c2[1] - c1[1]) * t),
        int(c1[2] + (c2[2] - c1[2]) * t),
    )


@lru_cache(maxsize=24)
def _cached_gradient_rgb(width: int, height: int, top_rgb: Tuple[int, int, int], bot_rgb: Tuple[int, int, int]) -> Image.Image:
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    r = (top_rgb[0] * (1.0 - y) + bot_rgb[0] * y).astype(np.uint8)
    g = (top_rgb[1] * (1.0 - y) + bot_rgb[1] * y).astype(np.uint8)
    b = (top_rgb[2] * (1.0 - y) + bot_rgb[2] * y).astype(np.uint8)
    arr = np.repeat(np.stack([r, g, b], axis=2), width, axis=1)
    return Image.fromarray(arr, mode="RGB")


def make_gradient_bg(width: int, height: int, top_rgb: Tuple[int, int, int], bot_rgb: Tuple[int, int, int]) -> Image.Image:
    return _cached_gradient_rgb(int(width), int(height), tuple(top_rgb), tuple(bot_rgb)).copy()


def draw_glass_card(
    base_img: Image.Image,
    box: Tuple[int, int, int, int],
    radius: int = 20,
    fill: Tuple[int, int, int, int] = (14, 22, 42, 190),
    border: Tuple[int, int, int, int] = (0, 212, 255, 160),
    border_width: int = 2,
) -> Image.Image:
    x1, y1, x2, y2 = [int(v) for v in box]
    bw, bh = base_img.size
    cx1, cy1 = max(0, x1), max(0, y1)
    cx2, cy2 = min(bw, x2), min(bh, y2)
    if cx2 <= cx1 or cy2 <= cy1:
        return base_img
    patch = Image.new("RGBA", (cx2 - cx1, cy2 - cy1), (0, 0, 0, 0))
    pd = ImageDraw.Draw(patch)
    pd.rounded_rectangle((x1 - cx1, y1 - cy1, x2 - cx1 - 1, y2 - cy1 - 1), radius=radius, fill=fill, outline=border, width=border_width)
    out = base_img if base_img.mode == "RGBA" else base_img.convert("RGBA")
    out.alpha_composite(patch, dest=(cx1, cy1))
    return out


def draw_glow_orb(
    base_img: Image.Image,
    cx: float,
    cy: float,
    radius: float,
    color: Tuple[int, int, int],
    alpha: int = 90,
) -> Image.Image:
    r_max = max(4, int(radius))
    bw, bh = base_img.size
    x1, y1 = max(0, int(cx - r_max)), max(0, int(cy - r_max))
    x2, y2 = min(bw, int(cx + r_max)), min(bh, int(cy + r_max))
    if x2 <= x1 or y2 <= y1:
        return base_img
    patch = Image.new("RGBA", (x2 - x1, y2 - y1), (0, 0, 0, 0))
    pd = ImageDraw.Draw(patch)
    lcx, lcy = cx - x1, cy - y1
    for k, mult in ((3, 1.0), (2, 0.65), (1, 0.35)):
        r = max(2, int(radius * mult))
        a = max(8, int(alpha / k))
        pd.ellipse((lcx - r, lcy - r, lcx + r, lcy + r), fill=(color[0], color[1], color[2], a))
    out = base_img if base_img.mode == "RGBA" else base_img.convert("RGBA")
    out.alpha_composite(patch, dest=(x1, y1))
    return out


def draw_wrapped_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    x: int,
    y: int,
    max_width: int,
    font: ImageFont.ImageFont,
    fill: Tuple[int, ...],
    line_spacing: int = 8,
    max_lines: int = 6,
) -> int:
    words = (text or "").split()
    lines: List[str] = []
    cur = ""
    for w in words:
        test = f"{cur} {w}".strip()
        bbox = draw.textbbox((0, 0), test, font=font)
        if bbox[2] - bbox[0] <= max_width or not cur:
            cur = test
        else:
            lines.append(cur)
            cur = w
            if len(lines) >= max_lines - 1:
                break
    if cur and len(lines) < max_lines:
        lines.append(cur)

    cy = y
    for line in lines:
        draw.text((x, cy), line, font=font, fill=fill)
        bbox = draw.textbbox((0, 0), line, font=font)
        cy += (bbox[3] - bbox[1]) + line_spacing
    return cy


def draw_progress_hud(
    draw: ImageDraw.ImageDraw,
    width: int,
    height: int,
    scene_idx: int,
    total_scenes: int,
    progress: float,
    accent: Tuple[int, int, int],
    badge_text: str = "ARIA CODEX ENGINE",
    font_small: Optional[ImageFont.ImageFont] = None,
) -> None:
    # Top progress bar
    bar_h = max(4, int(height * 0.005))
    draw.rectangle((0, 0, width, bar_h), fill=(18, 28, 48))
    overall = (scene_idx + clamp(progress)) / max(1, total_scenes)
    draw.rectangle((0, 0, int(width * overall), bar_h), fill=accent)
    if font_small is not None:
        draw.text((int(width * 0.04), bar_h + 10), f"{badge_text}  |  SCENE {scene_idx + 1}/{max(1, total_scenes)}", font=font_small, fill=(148, 163, 184))




def draw_kinetic_badge(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    font: ImageFont.ImageFont,
    bg_rgb: Tuple[int, int, int] = (0, 212, 255),
    fg_rgb: Tuple[int, int, int] = (6, 11, 20),
    pad_x: int = 14,
    pad_y: int = 6,
) -> Tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x2, y2 = x + tw + pad_x * 2, y + th + pad_y * 2
    draw.rounded_rectangle((x, y, x2, y2), radius=max(8, (y2 - y) // 2), fill=bg_rgb)
    draw.text((x + pad_x, y + pad_y - 1), text, font=font, fill=fg_rgb)
    return x2, y2


def draw_bar_chart(
    draw: ImageDraw.ImageDraw,
    box: Tuple[int, int, int, int],
    labels: List[str],
    values: List[float],
    progress: float,
    accent: Tuple[int, int, int],
    sec: Tuple[int, int, int],
    font: Optional[ImageFont.ImageFont] = None,
) -> None:
    x1, y1, x2, y2 = box
    n = max(1, min(len(labels), len(values)))
    max_v = max(1e-5, max(values[:n]))
    chart_h = max(20, y2 - y1 - 32)
    slot_w = max(12, (x2 - x1) // n)
    bar_w = max(8, int(slot_w * 0.56))
    p = ease_out_cubic(clamp(progress))
    for i in range(n):
        frac = (values[i] / max_v) * p
        bh = int(chart_h * frac)
        bx = x1 + i * slot_w + (slot_w - bar_w) // 2
        by_bot = y2 - 24
        by_top = by_bot - bh
        col = lerp_color(accent, sec, i / max(1, n - 1))
        draw.rounded_rectangle((bx, by_top, bx + bar_w, by_bot), radius=6, fill=col)
        if font is not None:
            draw.text((bx, by_bot + 4), str(labels[i])[:8], font=font, fill=(180, 195, 215))


def draw_line_chart(
    draw: ImageDraw.ImageDraw,
    box: Tuple[int, int, int, int],
    values: List[float],
    progress: float,
    accent: Tuple[int, int, int],
    line_width: int = 4,
) -> None:
    x1, y1, x2, y2 = box
    n = len(values)
    if n < 2:
        return
    lo, hi = min(values), max(values)
    span = max(1e-5, hi - lo)
    pts = []
    max_idx = max(2, int(round(2 + (n - 2) * clamp(progress))))
    for i in range(max_idx):
        px = x1 + int((x2 - x1) * (i / max(1, n - 1)))
        py = y2 - int((y2 - y1) * ((values[i] - lo) / span))
        pts.append((px, py))
    if len(pts) >= 2:
        draw.line(pts, fill=accent, width=line_width, joint="curve")
        lx, ly = pts[-1]
        draw.ellipse((lx - 7, ly - 7, lx + 7, ly + 7), fill=(255, 255, 255), outline=accent, width=3)


def draw_network_graph(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    radius: float,
    num_nodes: int,
    t: float,
    accent: Tuple[int, int, int],
    sec: Tuple[int, int, int],
) -> None:
    n = max(4, min(14, num_nodes))
    nodes = []
    for i in range(n):
        ang = (2.0 * math.pi * i / n) + t * 0.45
        rr = radius * (0.78 + 0.18 * math.sin(t * 1.4 + i))
        nodes.append((cx + math.cos(ang) * rr, cy + math.sin(ang) * rr))
    for i in range(n):
        for j in range(i + 1, n):
            if (i + j) % 2 == 0 or j == (i + 1) % n:
                draw.line((nodes[i][0], nodes[i][1], nodes[j][0], nodes[j][1]), fill=(accent[0], accent[1], accent[2], 70), width=2)
    # Central hub + signal pulse
    draw.ellipse((cx - 14, cy - 14, cx + 14, cy + 14), fill=sec, outline=(255, 255, 255), width=2)
    for idx, (nx, ny) in enumerate(nodes):
        draw.line((cx, cy, nx, ny), fill=(sec[0], sec[1], sec[2], 95), width=2)
        pulse = (t * 0.9 + idx * 0.17) % 1.0
        px, py = lerp(cx, nx, pulse), lerp(cy, ny, pulse)
        draw.ellipse((px - 4, py - 4, px + 4, py + 4), fill=(255, 255, 255))
        draw.ellipse((nx - 8, ny - 8, nx + 8, ny + 8), fill=accent, outline=(255, 255, 255), width=1)


def draw_3d_wireframe_cube(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    size: float,
    rx: float,
    ry: float,
    rz: float,
    color: Tuple[int, int, int],
    width: int = 3,
) -> None:
    verts = [
        (-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
        (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1),
    ]
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    cx_r, sx_r = math.cos(rx), math.sin(rx)
    cy_r, sy_r = math.cos(ry), math.sin(ry)
    cz_r, sz_r = math.cos(rz), math.sin(rz)
    proj = []
    for vx, vy, vz in verts:
        y1, z1 = vy * cx_r - vz * sx_r, vy * sx_r + vz * cx_r
        x2, z2 = vx * cy_r + z1 * sy_r, -vx * sy_r + z1 * cy_r
        x3, y3 = x2 * cz_r - y1 * sz_r, x2 * sz_r + y1 * cz_r
        perspective = 3.2 / max(0.8, 3.2 - z2 * 0.7)
        proj.append((cx + x3 * size * perspective, cy + y3 * size * perspective))
    for a, b in edges:
        draw.line((proj[a][0], proj[a][1], proj[b][0], proj[b][1]), fill=color, width=width)
    for px, py in proj:
        draw.ellipse((px - 4, py - 4, px + 4, py + 4), fill=(255, 255, 255))


def draw_code_terminal(
    base_img: Image.Image,
    box: Tuple[int, int, int, int],
    code_lines: List[str],
    progress: float,
    accent: Tuple[int, int, int],
    font: Optional[ImageFont.ImageFont] = None,
) -> Image.Image:
    x1, y1, x2, y2 = box
    img = draw_glass_card(base_img, box, radius=16, fill=(6, 10, 20, 225), border=(accent[0], accent[1], accent[2], 190), border_width=2)
    draw = ImageDraw.Draw(img)
    # Window traffic lights
    for idx, col in enumerate(((239, 68, 68), (250, 204, 21), (16, 185, 129))):
        dx = x1 + 18 + idx * 18
        draw.ellipse((dx - 5, y1 + 14 - 5, dx + 5, y1 + 14 + 5), fill=col)
    draw.line((x1 + 8, y1 + 28, x2 - 8, y1 + 28), fill=(accent[0], accent[1], accent[2], 70), width=1)
    total_chars = sum(len(ln) for ln in code_lines)
    show_chars = int(total_chars * clamp(progress * 1.15))
    cy = y1 + 38
    rem = show_chars
    for ln in code_lines:
        if rem <= 0 or cy > y2 - 22:
            break
        slice_ln = ln[:rem]
        rem -= len(ln)
        draw.text((x1 + 16, cy), slice_ln, font=font, fill=(165, 243, 252))
        cy += 22
    return img




@lru_cache(maxsize=16)
def _cached_cyber_grid_rgb(width: int, height: int, top_rgb: Tuple[int, int, int], bot_rgb: Tuple[int, int, int], accent: Tuple[int, int, int]) -> Image.Image:
    base = _cached_gradient_rgb(width, height, top_rgb, bot_rgb).copy()
    d = ImageDraw.Draw(base)
    step = max(56, width // 16)
    grid_col = (
        int(top_rgb[0] * 0.75 + accent[0] * 0.25),
        int(top_rgb[1] * 0.75 + accent[1] * 0.25),
        int(top_rgb[2] * 0.75 + accent[2] * 0.25),
    )
    for gx in range(0, width, step):
        d.line((gx, 0, gx, height), fill=grid_col, width=1)
    for gy in range(0, height, step):
        d.line((0, gy, width, gy), fill=grid_col, width=1)
    return base


def make_cyber_grid_bg(width: int, height: int, top_rgb: Tuple[int, int, int], bot_rgb: Tuple[int, int, int], accent: Tuple[int, int, int]) -> Image.Image:
    return _cached_cyber_grid_rgb(int(width), int(height), tuple(top_rgb), tuple(bot_rgb), tuple(accent)).copy()


def draw_particle_field(
    draw: ImageDraw.ImageDraw,
    width: int,
    height: int,
    t: float,
    count: int = 24,
    color: Tuple[int, int, int] = (0, 212, 255),
    seed: int = 0,
) -> None:
    n = max(6, min(48, count))
    for i in range(n):
        px = ((i * 197 + seed * 53 + int(t * (22 + (i % 5) * 8))) % max(1, width))
        py = ((i * 131 + seed * 29 + int(math.sin(t * 0.8 + i) * 28)) % max(1, height))
        r = 2 + (i % 3)
        draw.ellipse((px - r, py - r, px + r, py + r), fill=(color[0], color[1], color[2], 140))


def draw_kpi_counter_cards(
    base_img: Image.Image,
    box: Tuple[int, int, int, int],
    items: List[Tuple[str, float, str]],
    progress: float,
    accent: Tuple[int, int, int],
    sec: Tuple[int, int, int],
    fonts: Optional[Dict] = None,
) -> Image.Image:
    x1, y1, x2, y2 = box
    n = max(1, min(4, len(items)))
    gap = 16
    card_w = max(80, (x2 - x1 - gap * (n - 1)) // n)
    p = ease_out_cubic(clamp(progress * 1.4))
    out = base_img
    for i in range(n):
        cx1 = x1 + i * (card_w + gap)
        cx2 = cx1 + card_w
        col = accent if i % 2 == 0 else sec
        out = draw_glass_card(out, (cx1, y1, cx2, y2), radius=18, fill=(10, 18, 36, 210), border=(col[0], col[1], col[2], 185))
    d = ImageDraw.Draw(out)
    f_title = (fonts or {}).get("title")
    f_small = (fonts or {}).get("small")
    for i, (lbl, target_v, suffix) in enumerate(items[:n]):
        cx1 = x1 + i * (card_w + gap)
        col = accent if i % 2 == 0 else sec
        val_now = int(round(target_v * p))
        d.text((cx1 + 18, y1 + 18), str(lbl)[:14].upper(), font=f_small, fill=(160, 180, 205))
        d.text((cx1 + 18, y1 + 48), f"{val_now}{suffix}", font=f_title, fill=col)
    return out


def draw_timeline_stepper(
    draw: ImageDraw.ImageDraw,
    box: Tuple[int, int, int, int],
    steps: List[str],
    progress: float,
    accent: Tuple[int, int, int],
    sec: Tuple[int, int, int],
    font: Optional[ImageFont.ImageFont] = None,
) -> None:
    x1, y1, x2, y2 = box
    n = max(2, min(5, len(steps)))
    cy = (y1 + y2) // 2
    draw.line((x1 + 24, cy, x2 - 24, cy), fill=(accent[0], accent[1], accent[2], 80), width=4)
    active_x = int(lerp(x1 + 24, x2 - 24, clamp(progress * 1.25)))
    draw.line((x1 + 24, cy, active_x, cy), fill=accent, width=5)
    for i in range(n):
        sx = int(lerp(x1 + 28, x2 - 28, i / max(1, n - 1)))
        reached = sx <= active_x + 4
        col = sec if reached else (40, 56, 82)
        draw.ellipse((sx - 14, cy - 14, sx + 14, cy + 14), fill=col, outline=(255, 255, 255) if reached else accent, width=2)
        if font is not None:
            ty = cy + 22 if i % 2 == 0 else cy - 40
            draw.text((sx - 34, ty), str(steps[i])[:12], font=font, fill=(240, 246, 255) if reached else (140, 155, 175))


# ---------------------------------------------------------------------------
# AST Security Sandbox Validator
# ---------------------------------------------------------------------------

_ALLOWED_IMPORTS = {
    "math",
    "random",
    "numpy",
    "PIL",
    "PIL.Image",
    "PIL.ImageDraw",
    "PIL.ImageFilter",
    "PIL.ImageFont",
}

_FORBIDDEN_NAMES = {
    "eval",
    "exec",
    "compile",
    "__import__",
    "open",
    "input",
    "breakpoint",
    "globals",
    "locals",
    "vars",
    "subprocess",
    "os",
    "sys",
    "shutil",
    "socket",
    "requests",
    "urllib",
    "pathlib",
    "ctypes",
}


def extract_python_code(raw_text: str) -> str:
    txt = (raw_text or "").strip()
    m = re.search(r"```(?:python|py)?\s*(.*?)```", txt, flags=re.S | re.I)
    if m:
        return m.group(1).strip()
    return txt


def validate_ai_video_code(code: str) -> Tuple[bool, str]:
    if not code or len(code.strip()) < 40:
        return False, "Generated code is empty or too short."
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"SyntaxError at line {exc.lineno}: {exc.msg}"

    has_render_fn = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "render_scene_frame":
            has_render_fn = True
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in _ALLOWED_IMPORTS:
                    return False, f"Disallowed import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod not in _ALLOWED_IMPORTS and not any(mod.startswith(p + ".") for p in _ALLOWED_IMPORTS):
                return False, f"Disallowed import-from: {mod}"
        elif isinstance(node, ast.Name):
            if node.id in _FORBIDDEN_NAMES or node.id.startswith("__"):
                return False, f"Disallowed identifier: {node.id}"
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__"):
                return False, f"Disallowed dunder attribute: {node.attr}"

    if not has_render_fn:
        return False, "Missing required function `render_scene_frame(scene_idx, t, duration, width, height, scene_data, fonts)`."
    if "scene_idx" not in code or not any(tok in code for tok in ("scene_idx ==", "scene_idx%", "scene_idx %", "archetype")):
        return False, "Code must branch visually per `scene_idx` (e.g. `if scene_idx == 0: ... elif scene_idx == 1: ...`) so every scene has a unique layout."
    return True, "OK"


# ---------------------------------------------------------------------------
# Built-in Codex Fallback Procedural Script (Always Valid & Rich)
# ---------------------------------------------------------------------------

DEFAULT_CODEX_FALLBACK_CODE = '''
import math
import numpy as np
from PIL import Image, ImageDraw

def render_scene_frame(scene_idx, t, duration, width, height, scene_data, fonts):
    p = clamp(t / max(0.01, duration))
    seed = int(scene_data.get("variation_seed", 0))
    energy = clamp(float(scene_data.get("energy", 0.45)))
    theme = scene_data.get("theme") or {}
    top_c = tuple(theme.get("bg_top", (10, 12, 18)))
    bot_c = tuple(theme.get("bg_bot", (18, 22, 34)))
    accent = tuple(theme.get("primary", (0, 212, 255)))
    sec = tuple(theme.get("secondary", (255, 107, 0)))
    card_bg = tuple(theme.get("card_bg", (16, 22, 36)))
    text_main = tuple(theme.get("text_main", (248, 250, 252)))
    v_style = str(theme.get("visual_style", "grid_editorial"))

    title = str(scene_data.get("scene_title") or scene_data.get("project_title") or "AI Scene")
    proj_title = str(scene_data.get("project_title") or "ARIA STUDIO")
    narration = str(scene_data.get("narration") or "")
    section_tag = str(scene_data.get("section_tag") or f"SCENE {scene_idx + 1}")
    mood = str(scene_data.get("mood") or "neutral")
    total_scenes = int(scene_data.get("total_scenes", 5))
    raw_kws = [str(k).upper()[:12] for k in (scene_data.get("keywords") or []) if str(k).strip()]
    title_words = [w.upper()[:10] for w in title.split() if len(w) > 2]
    kws = (raw_kws + title_words + ["CORE", "AI", "SYNC", "PRO"])[:4]
    portrait = height > width

    if v_style in ("grid_editorial", "cinematic_noir"):
        img = draw_viral_grid_bg(width, height, accent=accent, mood=mood, watermark_num=f"0{scene_idx + 1}", font_watermark=fonts.get("watermark"))
    else:
        img = make_cyber_grid_bg(width, height, top_c, bot_c, accent).convert("RGBA")

    ox = width * (0.25 + 0.5 * (0.5 + 0.5 * math.sin(t * 0.9 + scene_idx + seed * 0.3)))
    oy = height * (0.30 + 0.3 * math.cos(t * 0.7 + scene_idx * 1.3))
    img = draw_glow_orb(img, ox, oy, min(width, height) * (0.18 + 0.07 * energy), accent, alpha=int(48 + 38 * energy))
    img = draw_glow_orb(img, width - ox * 0.75, height * 0.72, min(width, height) * 0.15, sec, alpha=45)

    # Dynamic non-repeating archetype selection per video seed & scene
    archetype = (scene_idx * 3 + (seed % 11)) % 11

    if archetype == 0:
        draw = ImageDraw.Draw(img)
        draw_headline_highlight(draw, int(width * 0.08), int(height * 0.14), proj_title[:24], f"{kws[0]} BLUEPRINT", fonts=fonts, accent=accent, progress=p, center_width=width)
        img = draw_mannequin_character(img, width // 2, int(height * (0.58 if portrait else 0.62)), scale=min(width, height) / 620.0, mood="happy", t=t, accent=accent, pose="celebrate")

    elif archetype == 1:
        img = draw_chat_bubble(img, (int(width * 0.08), int(height * 0.16), int(width * 0.92), int(height * (0.35 if portrait else 0.39))), sender=f"{kws[0]} // ALERT", text=narration[:120] or title, progress=p, accent=accent, is_problem=(mood == "stressed"), fonts=fonts)
        img = draw_mannequin_character(img, width // 2, int(height * (0.60 if portrait else 0.64)), scale=min(width, height) / 620.0, mood=mood, t=t, accent=sec, pose="thinking")

    elif archetype == 2:
        draw = ImageDraw.Draw(img)
        draw_strikethrough_callout(draw, (int(width * 0.10), int(height * 0.15), int(width * 0.90), int(height * (0.32 if portrait else 0.34))), text=f"OLD {kws[0]}", badge_text="✕ UPGRADED", progress=p, fonts=fonts)
        img = draw_tilted_mockup_cards(img, width // 2, int(height * (0.56 if portrait else 0.60)), [f"{kws[0]} 01", f"{kws[1]} 02", f"{kws[2]} 03"], progress=p, accent=accent, fonts=fonts)

    elif archetype == 3:
        draw = ImageDraw.Draw(img)
        draw_headline_highlight(draw, int(width * 0.08), int(height * 0.13), section_tag, title[:26], fonts=fonts, accent=sec, progress=p, center_width=width)
        img = draw_radar_route_map(img, width // 2, int(height * (0.55 if portrait else 0.58)), int(min(width, height) * 0.25), origin_lbl="START", target_lbl=f"{kws[0]} · LIVE", t=t, progress=p, accent=accent, fonts=fonts)

    elif archetype == 4:
        draw = ImageDraw.Draw(img)
        draw_particle_field(draw, width, height, t, count=22, color=accent, seed=seed + scene_idx)
        cx, cy = width // 2, int(height * (0.35 if portrait else 0.40))
        max_r = int(min(width, height) * 0.28)
        for k, spd in ((1.0, 48), (0.76, -68), (0.52, 95)):
            rr = int(max_r * k)
            ang = (t * spd + seed * 15) % 360
            draw.arc((cx - rr, cy - rr, cx + rr, cy + rr), start=ang, end=ang + 225, fill=accent if k != 0.76 else sec, width=4)
        img = draw_glass_card(img, (int(width * 0.09), int(height * 0.54), int(width * 0.91), int(height * 0.85)), radius=26, fill=(card_bg[0], card_bg[1], card_bg[2], 215), border=(accent[0], accent[1], accent[2], 190))
        draw = ImageDraw.Draw(img)
        draw_kinetic_badge(draw, int(width * 0.13), int(height * 0.57), section_tag, fonts.get("badge"), bg_rgb=accent)
        draw.text((int(width * 0.13), int(height * 0.64)), title[:44], font=fonts.get("title"), fill=text_main)
        draw_wrapped_text(draw, narration[:180], int(width * 0.13), int(height * 0.71), int(width * 0.74), fonts.get("body"), (203, 213, 225), max_lines=3)

    elif archetype == 5:
        c1_box = (int(width * 0.06), int(height * 0.14), int(width * 0.94), int(height * 0.46)) if portrait else (int(width * 0.48), int(height * 0.15), int(width * 0.94), int(height * 0.82))
        img = draw_glass_card(img, c1_box, radius=24, fill=(card_bg[0], card_bg[1], card_bg[2], 205), border=(sec[0], sec[1], sec[2], 185))
        draw = ImageDraw.Draw(img)
        gx, gy = (c1_box[0] + c1_box[2]) // 2, (c1_box[1] + c1_box[3]) // 2
        draw_network_graph(draw, gx, gy, int(min(c1_box[2] - c1_box[0], c1_box[3] - c1_box[1]) * 0.36), 8, t, accent, sec)
        c2_box = (int(width * 0.06), int(height * 0.50), int(width * 0.94), int(height * 0.86)) if portrait else (int(width * 0.05), int(height * 0.20), int(width * 0.44), int(height * 0.78))
        img = draw_glass_card(img, c2_box, radius=24, fill=(card_bg[0], card_bg[1], card_bg[2], 215), border=(accent[0], accent[1], accent[2], 190))
        draw = ImageDraw.Draw(img)
        draw.text((c2_box[0] + 24, c2_box[1] + 24), f"0{scene_idx + 1} // {title[:32]}", font=fonts.get("title"), fill=accent)
        draw_wrapped_text(draw, narration[:200], c2_box[0] + 24, c2_box[1] + 76, (c2_box[2] - c2_box[0]) - 48, fonts.get("body"), text_main, max_lines=5)

    elif archetype == 6:
        dash_box = (int(width * 0.06), int(height * 0.14), int(width * 0.94), int(height * 0.85))
        img = draw_glass_card(img, dash_box, radius=24, fill=(card_bg[0], card_bg[1], card_bg[2], 215), border=(accent[0], accent[1], accent[2], 180))
        draw = ImageDraw.Draw(img)
        draw.text((dash_box[0] + 28, dash_box[1] + 24), f"METRICS // {title[:36]}", font=fonts.get("title"), fill=accent)
        draw_wrapped_text(draw, narration[:150], dash_box[0] + 28, dash_box[1] + 74, (dash_box[2] - dash_box[0]) - 56, fonts.get("body"), text_main, max_lines=2)
        mid_y = dash_box[1] + int((dash_box[3] - dash_box[1]) * 0.42)
        vals = [42 + (seed % 20), 76 + (scene_idx * 4) % 20, 68, 95]
        if portrait:
            draw_bar_chart(draw, (dash_box[0] + 30, mid_y, dash_box[2] - 30, dash_box[3] - 40), kws, vals, min(1.0, p * 1.7), accent, sec, fonts.get("small"))
        else:
            mid_x = (dash_box[0] + dash_box[2]) // 2
            draw_bar_chart(draw, (dash_box[0] + 32, mid_y, mid_x - 20, dash_box[3] - 30), kws, vals, min(1.0, p * 1.7), accent, sec, fonts.get("small"))
            draw_line_chart(draw, (mid_x + 20, mid_y + 10, dash_box[2] - 32, dash_box[3] - 40), [24, 42, 39, 66, 61, 88, 97], min(1.0, p * 1.5), sec, line_width=5)

    elif archetype == 7:
        term_box = (int(width * 0.06), int(height * 0.14), int(width * 0.94), int(height * 0.48)) if portrait else (int(width * 0.05), int(height * 0.16), int(width * 0.56), int(height * 0.82))
        code_lines = [f"# {title[:32]}", f"theme = '{theme.get('theme_id', 'dyn')}'", "def animate_scene(t):", "    return render_dynamic(t)", f"scene = {scene_idx + 1}"]
        img = draw_code_terminal(img, term_box, code_lines, min(1.0, p * 1.6), accent, fonts.get("small"))
        draw = ImageDraw.Draw(img)
        cx, cy = (width // 2, int(height * 0.68)) if portrait else (int(width * 0.77), int(height * 0.42))
        draw_3d_wireframe_cube(draw, cx, cy, int(min(width, height) * 0.13), t * 0.9, t * 1.3, t * 0.6, sec, width=3)
        draw_wrapped_text(draw, narration[:140], int(width * 0.60) if not portrait else int(width * 0.08), int(height * 0.64) if not portrait else int(height * 0.79), int(width * 0.35) if not portrait else int(width * 0.84), fonts.get("body"), text_main, max_lines=3)

    elif archetype == 8:
        kpi_box = (int(width * 0.06), int(height * 0.16), int(width * 0.94), int(height * 0.38))
        img = draw_kpi_counter_cards(img, kpi_box, [(kws[0], 98, "%"), (kws[1], 4 + scene_idx, "X"), (kws[2], 24, "FPS")], p, accent, sec, fonts)
        img = draw_mannequin_character(img, width // 2, int(height * (0.60 if portrait else 0.64)), scale=min(width, height) / 620.0, mood="confident", t=t, accent=accent, pose="pointing")

    elif archetype == 9:
        draw = ImageDraw.Draw(img)
        draw_headline_highlight(draw, int(width * 0.08), int(height * 0.13), "STEP-BY-STEP", title[:24], fonts=fonts, accent=accent, progress=p, center_width=width)
        draw_step_progress_bar(draw, (int(width * 0.10), int(height * 0.34), int(width * 0.90), int(height * 0.44)), [f"01 {kws[0][:6]}", f"02 {kws[1][:6]}", f"03 {kws[2][:6]}"], active_idx=scene_idx % 3, progress=p, accent=accent, fonts=fonts)
        img = draw_mannequin_character(img, width // 2, int(height * (0.62 if portrait else 0.66)), scale=min(width, height) / 640.0, mood="confident", t=t, accent=sec, pose="celebrate")

    else:
        draw = ImageDraw.Draw(img)
        draw_particle_field(draw, width, height, t, count=30, color=sec, seed=seed + scene_idx * 7)
        spot_box = (int(width * 0.08), int(height * 0.22), int(width * 0.92), int(height * 0.78))
        img = draw_glass_card(img, spot_box, radius=28, fill=(card_bg[0], card_bg[1], card_bg[2], 220), border=(sec[0], sec[1], sec[2], 200), border_width=3)
        draw = ImageDraw.Draw(img)
        draw_kinetic_badge(draw, spot_box[0] + 28, spot_box[1] + 24, f"{kws[0]} SPOTLIGHT", fonts.get("badge"), bg_rgb=sec)
        draw.text((spot_box[0] + 28, spot_box[1] + 74), title[:44], font=fonts.get("title"), fill=text_main)
        draw_wrapped_text(draw, narration[:220], spot_box[0] + 28, spot_box[1] + 126, (spot_box[2] - spot_box[0]) - 56, fonts.get("body"), (226, 232, 240), max_lines=5)

    draw = ImageDraw.Draw(img)
    draw_editorial_header(draw, width, height, brand="ARIA AI STUDIO", episode_tag=f"EP 0{scene_idx + 1} · {section_tag}", accent=accent, font=fonts.get("small"))
    return img.convert("RGB")
'''.strip()


# ---------------------------------------------------------------------------
# Live Gemini Codex Prompting & Auto-Repair
# ---------------------------------------------------------------------------

CODEX_VIDEO_SYSTEM_PROMPT = """
You are ARIA Codex Video Programmer — an expert Python motion-graphics engineer.
Write a COMPLETE, self-contained Python script defining:
def render_scene_frame(scene_idx, t, duration, width, height, scene_data, fonts):
which returns a `PIL.Image.Image` in `"RGB"` mode of exact size `(width, height)`.

STRICT RULES:
1. Allowed imports ONLY: `math`, `random`, `numpy as np`, `from PIL import Image, ImageDraw, ImageFilter`.
2. Pre-injected helpers available directly in global scope:
   - `clamp(val, lo=0.0, hi=1.0)`
   - `ease_out_cubic(t)`, `ease_out_back(t)`, `ease_in_out_sine(t)`
   - `lerp(a, b, t)`, `lerp_color(c1, c2, t)`
   - `make_gradient_bg(width, height, top_rgb, bot_rgb) -> RGB Image`
   - `draw_glass_card(img, (x1, y1, x2, y2), radius=20, fill=(14,22,42,190), border=(0,212,255,160), border_width=2) -> RGBA Image`
   - `draw_glow_orb(img, cx, cy, radius, color_rgb, alpha=90) -> RGBA Image`
   - `draw_wrapped_text(draw, text, x, y, max_width, font, fill, line_spacing=8, max_lines=6) -> next_y`
   - `draw_progress_hud(draw, width, height, scene_idx, total_scenes, progress, accent, badge_text, font_small)`
   - `draw_kinetic_badge(draw, x, y, text, font, bg_rgb, fg_rgb)`
   - `draw_bar_chart(draw, (x1, y1, x2, y2), labels, values, progress, accent, sec, font)`
   - `draw_line_chart(draw, (x1, y1, x2, y2), values, progress, accent, line_width=4)`
   - `draw_network_graph(draw, cx, cy, radius, num_nodes, t, accent, sec)`
   - `draw_3d_wireframe_cube(draw, cx, cy, size, rx, ry, rz, color, width=3)`
   - `make_cyber_grid_bg(width, height, top_rgb, bot_rgb, accent) -> RGB Image (cached)`
   - `draw_particle_field(draw, width, height, t, count, color, seed=0)`
   - `draw_kpi_counter_cards(img, (x1, y1, x2, y2), [(label, val, suffix), ...], progress, accent, sec, fonts) -> RGBA Image`
   - `draw_timeline_stepper(draw, (x1, y1, x2, y2), [step1, step2, ...], progress, accent, sec, font)`
   - `draw_code_terminal(img, (x1, y1, x2, y2), code_lines, progress, accent, font) -> RGBA Image`
   - `draw_viral_grid_bg(width, height, accent=(255,107,0), mood="neutral", watermark_num="", font_watermark=None) -> RGBA Image`
   - `draw_editorial_header(draw, width, height, brand, episode_tag, accent, font)`
   - `draw_headline_highlight(draw, x, y, line1, highlight_text, fonts, accent, progress, center_width=0)`
   - `draw_mannequin_character(img, cx, cy, scale=1.0, mood="neutral|happy|stressed|confident", t=0.0, accent=(255,107,0), pose="idle|pointing|thinking|celebrate") -> RGBA Image`
   - `draw_chat_bubble(img, (x1, y1, x2, y2), sender, text, progress, accent, is_problem=False, fonts=None) -> RGBA Image`
   - `draw_strikethrough_callout(draw, (x1, y1, x2, y2), text, badge_text, progress, fonts)`
   - `draw_tilted_mockup_cards(img, cx, cy, card_titles, progress, accent, fonts) -> RGBA Image`
   - `draw_radar_route_map(img, cx, cy, radius, origin_lbl, target_lbl, t, progress, accent, fonts) -> RGBA Image`
   - `draw_step_progress_bar(draw, (x1, y1, x2, y2), steps, active_idx, progress, accent, fonts)`
3. `fonts` dict contains keys: `"title"`, `"body"`, `"small"`, `"badge"`, `"watermark"` (PIL ImageFont objects).
4. `scene_data` dict contains keys: `"scene_title"`, `"narration"`, `"visual_query"`, `"keywords"`, `"section_tag"`, `"mood"`, `"total_scenes"`, `"project_title"`, `"theme"` (dynamic RGB dict with `bg_top`, `bg_bot`, `primary`, `secondary`, `card_bg`, `text_main`).
5. MANDATORY SCENE DIVERSITY: NEVER use the same layout across scenes! Write explicit `if scene_idx == 0: ... elif scene_idx == 1: ... elif scene_idx == 2: ... elif scene_idx == 3: ... else: ...` branches so EVERY scene has a completely different visual composition (e.g., Hero Orbital Intro, Network Graph Split, Animated Bar+Line Dashboard, 3D Wireframe + Code Terminal, Radar Pulse Impact Finale) tailored to the topic!
6. Support BOTH landscape (16:9) and portrait (9:16) cleanly using relative coordinates (`width`, `height`).
7. NEVER access files, network, `os`, `sys`, `subprocess`, `open`, `eval`, or `exec`.
8. Output ONLY valid Python code (inside ```python ... ``` or raw Python).
""".strip()


def generate_ai_video_code(
    gemini_client,
    prompt: str,
    title: str,
    scenes: List[Dict],
    resolution: Tuple[int, int],
    theme_name: str = "auto",
    variation_seed: int = 0,
    dynamic_theme: Optional[Dict] = None,
) -> Tuple[str, str, bool]:
    """
    Returns (python_code, source_model_label, is_ai_generated).
    Falls back cleanly to DEFAULT_CODEX_FALLBACK_CODE if Gemini is unavailable.
    """
    if gemini_client is None or not getattr(gemini_client, "has_api_key", lambda: False)():
        return DEFAULT_CODEX_FALLBACK_CODE, "Dynamic Procedural Codex", False

    scenes_brief = "\n".join(
        f"- Scene {i}: title='{s.get('scene_title', '')}', visual='{s.get('visual_query', '')}', narration='{str(s.get('narration', ''))[:110]}'"
        for i, s in enumerate(scenes[:12])
    )
    user_prompt = (
        f"Project Title: {title}\n"
        f"User Prompt: {prompt}\n"
        f"Resolution: {resolution[0]}x{resolution[1]} ({'Portrait 9:16' if resolution[1] > resolution[0] else 'Landscape 16:9'})\n"
        f"Dynamic Theme For This Video (use these exact RGB colors & style): {dynamic_theme or theme_name}\n"
        f"Total Scenes: {len(scenes)}\n"
        f"Variation Seed (generate a fresh, unique visual style & palette for this seed): {variation_seed}\n"
        f"Scenes:\n{scenes_brief}\n\n"
        "Write rich, smooth, 60fps-ready `render_scene_frame(...)` Python code tailored specifically to this topic!"
    )

    try:
        raw, model_used = gemini_client.generate_code(CODEX_VIDEO_SYSTEM_PROMPT, user_prompt, temperature=0.45)
        code = extract_python_code(raw)
        ok, err_msg = validate_ai_video_code(code)
        if ok:
            return code, f"Live AI ({model_used})", True

        # Up to 3 self-repair rounds so AI-generated from-scratch code succeeds reliably
        cur_code, cur_err = code, err_msg
        for _attempt in range(3):
            repair_prompt = (
                f"The Python code you generated failed validation:\n{cur_err}\n\n"
                f"Fix ONLY the issue and return complete valid Python code:\n```python\n{cur_code}\n```"
            )
            raw_fix, model_fix = gemini_client.generate_code(CODEX_VIDEO_SYSTEM_PROMPT, repair_prompt, temperature=0.15)
            fixed = extract_python_code(raw_fix)
            ok_fix, err_fix = validate_ai_video_code(fixed)
            if ok_fix:
                return fixed, f"Live AI ({model_fix})", True
            cur_code, cur_err = fixed, err_fix
    except Exception:
        pass

    return DEFAULT_CODEX_FALLBACK_CODE, "Offline Codex Fallback", False


def _build_sandbox_namespace() -> Dict:
    safe_builtins = {
        "abs": abs,
        "all": all,
        "any": any,
        "bool": bool,
        "dict": dict,
        "enumerate": enumerate,
        "float": float,
        "int": int,
        "len": len,
        "list": list,
        "max": max,
        "min": min,
        "pow": pow,
        "range": range,
        "round": round,
        "set": set,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "zip": zip,
        "__import__": __import__,  # Restricted at AST validation stage
    }
    return {
        "__builtins__": safe_builtins,
        "math": math,
        "random": random,
        "np": np,
        "numpy": np,
        "Image": Image,
        "ImageDraw": ImageDraw,
        "ImageFilter": ImageFilter,
        "ImageFont": ImageFont,
        "clamp": clamp,
        "ease_out_cubic": ease_out_cubic,
        "ease_out_back": ease_out_back,
        "ease_in_out_sine": ease_in_out_sine,
        "lerp": lerp,
        "lerp_color": lerp_color,
        "make_gradient_bg": make_gradient_bg,
        "draw_glass_card": draw_glass_card,
        "draw_glow_orb": draw_glow_orb,
        "draw_wrapped_text": draw_wrapped_text,
        "draw_progress_hud": draw_progress_hud,
        "draw_kinetic_badge": draw_kinetic_badge,
        "draw_bar_chart": draw_bar_chart,
        "draw_line_chart": draw_line_chart,
        "draw_network_graph": draw_network_graph,
        "draw_3d_wireframe_cube": draw_3d_wireframe_cube,
        "make_cyber_grid_bg": make_cyber_grid_bg,
        "draw_particle_field": draw_particle_field,
        "draw_kpi_counter_cards": draw_kpi_counter_cards,
        "draw_timeline_stepper": draw_timeline_stepper,
        "draw_code_terminal": draw_code_terminal,
        "draw_viral_grid_bg": draw_viral_grid_bg,
        "draw_editorial_header": draw_editorial_header,
        "draw_headline_highlight": draw_headline_highlight,
        "draw_mannequin_character": draw_mannequin_character,
        "draw_chat_bubble": draw_chat_bubble,
        "draw_strikethrough_callout": draw_strikethrough_callout,
        "draw_tilted_mockup_cards": draw_tilted_mockup_cards,
        "draw_radar_route_map": draw_radar_route_map,
        "draw_step_progress_bar": draw_step_progress_bar,
        "THEMES": THEMES,
        "pick_theme": pick_theme,
    }


def compile_and_smoke_test(
    code: str,
    scenes: List[Dict],
    resolution: Tuple[int, int],
    fonts: Dict[str, ImageFont.ImageFont],
    project_title: str,
    variation_seed: int = 0,
    dynamic_theme: Optional[Dict] = None,
) -> Tuple[bool, Optional[Callable], str]:
    ok, msg = validate_ai_video_code(code)
    if not ok:
        return False, None, msg

    ns = _build_sandbox_namespace()
    try:
        exec(compile(code, "<aria_codex_video>", "exec"), ns, ns)
        fn = ns.get("render_scene_frame")
        if not callable(fn):
            return False, None, "render_scene_frame is not callable."
        w, h = resolution
        for idx, sc in enumerate(scenes[: min(3, len(scenes))]):
            dur = max(1.0, float(sc.get("duration_sec", 4.0)))
            sdata = {
                "scene_title": sc.get("scene_title", f"Scene {idx + 1}"),
                "narration": sc.get("narration", ""),
                "visual_query": sc.get("visual_query", ""),
                "keywords": sc.get("keywords", []),
            "section_tag": sc.get("section_tag", f"STEP {idx + 1}"),
            "mood": sc.get("mood", "neutral"),
                "section_tag": sc.get("section_tag", f"STEP {idx + 1}"),
                "mood": sc.get("mood", "neutral"),
                "total_scenes": len(scenes),
                "project_title": project_title,
                "variation_seed": variation_seed,
            "theme": dynamic_theme or {},
            }
            out = fn(idx, dur * 0.4, dur, w, h, sdata, fonts)
            if not isinstance(out, Image.Image):
                return False, None, f"render_scene_frame returned {type(out).__name__}, expected PIL.Image.Image"
            if out.size != (w, h):
                out = out.resize((w, h))
        return True, fn, "OK"
    except Exception as exc:
        return False, None, f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-400:]}"


def render_ai_codex_video(
    scenes: List[Dict],
    title: str,
    audio_path: str,
    output_mp4_path: str,
    work_dir: str,
    resolution: Tuple[int, int] = (1280, 720),
    fps: int = 24,
    theme_name: str = "auto",
    gemini_client=None,
    prompt: str = "",
    custom_code: Optional[str] = None,
    ass_path: str = "",
    burn_captions: bool = True,
    on_progress: Optional[Callable[[str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    variation_seed: int = 0,
    dynamic_theme: Optional[Dict] = None,
) -> Dict:
    """
    End-to-end Live AI Codex Video Generator:
    1. Generates (or uses provided custom_code) Python motion-graphics script.
    2. Validates & smoke-tests; auto-repairs with Gemini if needed, else falls back cleanly.
    3. Renders frames in parallel and pipes raw RGB24 to FFmpeg with audio & optional ASS captions.
    """
    ffmpeg_bin = find_ffmpeg_binary()
    if not ffmpeg_bin:
        return {"ok": False, "message": "FFmpeg binary nahi mila.", "code": "", "model": ""}

    os.makedirs(work_dir, exist_ok=True)
    os.makedirs(os.path.dirname(output_mp4_path) or ".", exist_ok=True)
    w, h = resolution
    fps = max(15, min(60, int(fps)))

    base_unit = min(w, h)
    fonts = {
        "title": _load_font(max(22, int(base_unit * 0.044)), bold=True),
        "body": _load_font(max(18, int(base_unit * 0.032)), bold=False),
        "small": _load_font(max(13, int(base_unit * 0.020)), bold=True),
        "badge": _load_font(max(14, int(base_unit * 0.022)), bold=True),
        "watermark": _load_font(max(96, int(base_unit * 0.24)), bold=True),
    }

    if custom_code and custom_code.strip():
        code = extract_python_code(custom_code)
        code_source = "Boss Custom Python Code"
        is_ai = False
    else:
        if on_progress:
            on_progress("Live AI Codex motion-graphics Python code likh rahi hai...")
        code, code_source, is_ai = generate_ai_video_code(
            gemini_client=gemini_client,
            prompt=prompt or title,
            title=title,
            scenes=scenes,
            resolution=resolution,
            theme_name=theme_name,
            variation_seed=variation_seed,
            dynamic_theme=dynamic_theme,
        )

    ok_compile, render_fn, err_detail = compile_and_smoke_test(code, scenes, resolution, fonts, title, variation_seed=variation_seed, dynamic_theme=dynamic_theme)
    if not ok_compile and is_ai and gemini_client is not None:
        if on_progress:
            on_progress("AI code mein minor error mila; Codex auto-repair chal raha hai...")
        try:
            fix_raw, fix_model = gemini_client.generate_code(
                CODEX_VIDEO_SYSTEM_PROMPT,
                f"Fix this runtime error in `render_scene_frame`:\n{err_detail}\n\nCode:\n```python\n{code}\n```",
                temperature=0.15,
            )
            fixed_code = extract_python_code(fix_raw)
            ok2, fn2, err2 = compile_and_smoke_test(fixed_code, scenes, resolution, fonts, title, variation_seed=variation_seed, dynamic_theme=dynamic_theme)
            if ok2:
                code = fixed_code
                render_fn = fn2
                ok_compile = True
                code_source = f"Live AI Auto-Repaired ({fix_model})"
        except Exception:
            pass

    if not ok_compile:
        if on_progress:
            on_progress("Codex fallback procedural script activate ho raha hai...")
        code = DEFAULT_CODEX_FALLBACK_CODE
        code_source = "Codex Fallback Script"
        ok_compile, render_fn, err_detail = compile_and_smoke_test(code, scenes, resolution, fonts, title, variation_seed=variation_seed, dynamic_theme=dynamic_theme)
        if not ok_compile or render_fn is None:
            return {"ok": False, "message": f"Codex compile error: {err_detail}", "code": code, "model": code_source}

    # Save generated script alongside project
    script_path = os.path.join(os.path.dirname(output_mp4_path) or work_dir, "ai_scene_coder.py")
    try:
        with open(script_path, "w", encoding="utf-8") as sf:
            sf.write(code)
    except Exception:
        script_path = ""

    enc_name, enc_args = detect_best_h264_encoder(ffmpeg_bin, width=w)
    if on_progress:
        on_progress(f"Codex Engine ({code_source}, {enc_name}) {len(scenes)} scenes @ {w}x{h} {fps}fps render kar raha hai...")

    # Build frame schedule with real audio-reactive energy + smooth cross-dissolve transitions
    total_dur_est = sum(max(1.0, float(sc.get("duration_sec", 4.0))) for sc in scenes)
    audio_env = extract_audio_envelope(audio_path, fps=fps, total_duration=total_dur_est)
    trans_n = min(6, max(2, int(fps * 0.22)))
    scene_sdata_list = [
        {
            "scene_title": sc.get("scene_title", f"Scene {idx + 1}"),
            "narration": sc.get("narration", ""),
            "visual_query": sc.get("visual_query", ""),
            "keywords": sc.get("keywords", []),
            "section_tag": sc.get("section_tag", f"STEP {idx + 1}"),
            "mood": sc.get("mood", "neutral"),
            "total_scenes": len(scenes),
            "project_title": title,
            "variation_seed": variation_seed,
            "theme": dynamic_theme or {},
        }
        for idx, sc in enumerate(scenes)
    ]
    frame_tasks: List[Tuple[int, float, float, Dict, Optional[Tuple[int, float, float, Dict, float]]]] = []
    global_fi = 0
    for idx, sc in enumerate(scenes):
        dur = max(1.0, float(sc.get("duration_sec", 4.0)))
        n_frames = max(1, int(round(dur * fps)))
        next_dur = max(1.0, float(scenes[idx + 1].get("duration_sec", 4.0))) if idx + 1 < len(scenes) else 4.0
        for fi in range(n_frames):
            energy = audio_env[global_fi] if global_fi < len(audio_env) else 0.45
            sd_frame = dict(scene_sdata_list[idx])
            sd_frame["energy"] = energy
            blend_info = None
            if idx + 1 < len(scenes) and fi >= n_frames - trans_n and n_frames > trans_n * 2:
                step_in_trans = fi - (n_frames - trans_n) + 1
                alpha = step_in_trans / float(trans_n + 1)
                sd_next = dict(scene_sdata_list[idx + 1])
                sd_next["energy"] = energy
                blend_info = (idx + 1, (step_in_trans - 1) / float(fps), next_dur, sd_next, alpha)
            frame_tasks.append((idx, fi / float(fps), dur, sd_frame, blend_info))
            global_fi += 1

    def _safe_render_img(s_idx: int, t_val: float, dur_val: float, sd: Dict) -> Image.Image:
        im = render_fn(s_idx, t_val, dur_val, w, h, sd, fonts)
        if not isinstance(im, Image.Image):
            raise TypeError("Not a PIL Image")
        if im.mode != "RGB":
            im = im.convert("RGB")
        if im.size != (w, h):
            im = im.resize((w, h))
        return im

    def _render_one(item) -> bytes:
        s_idx, t_val, dur_val, sd, blend_info = item
        try:
            im = _safe_render_img(s_idx, t_val, dur_val, sd)
            if blend_info is not None:
                n_idx, nt_val, ndur_val, nsd, alpha = blend_info
                im_next = _safe_render_img(n_idx, nt_val, ndur_val, nsd)
                im = Image.blend(im, im_next, alpha)
            return im.tobytes()
        except Exception:
            fallback_im = make_gradient_bg(w, h, (8, 14, 28), (18, 28, 52))
            return fallback_im.tobytes()

    cmd = [
        ffmpeg_bin,
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}",
        "-r", str(fps),
        "-i", "pipe:0",
    ]
    has_audio = bool(audio_path and os.path.exists(audio_path))
    if has_audio:
        cmd.extend(["-i", audio_path])

    vf_filters = ["eq=contrast=1.03:saturation=1.05"]
    if total_dur_est > 1.5:
        v_fo = max(0.5, round(total_dur_est - 0.38, 2))
        vf_filters.append("fade=t=in:st=0:d=0.28")
        vf_filters.append(f"fade=t=out:st={v_fo:.2f}:d=0.35")
    if burn_captions and ass_path and os.path.exists(ass_path):
        escaped_ass = ass_path.replace("\\", "/").replace(":", "\\:")
        vf_filters.append(f"ass='{escaped_ass}'")
    cmd.extend(["-vf", ",".join(vf_filters)])

    if has_audio and total_dur_est > 1.5:
        a_fo = max(0.4, round(total_dur_est - 0.32, 2))
        cmd.extend(["-af", f"afade=t=in:st=0:d=0.18,afade=t=out:st={a_fo:.2f}:d=0.30"])

    cmd.extend([
        *enc_args,
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
    ])
    if has_audio:
        cmd.extend(["-c:a", "aac", "-b:a", "192k", "-shortest"])
    cmd.append(output_mp4_path)

    creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=creationflags,
    )

    workers = min(8, max(2, (os.cpu_count() or 2) + 2))
    total_f = len(frame_tasks)
    done_f = 0
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for raw_bytes in pool.map(_render_one, frame_tasks, chunksize=3):
                if cancel_check and cancel_check():
                    proc.kill()
                    return {"ok": False, "message": "Render cancelled by Boss.", "code": code, "model": code_source}
                if proc.stdin:
                    proc.stdin.write(raw_bytes)
                done_f += 1
                if on_progress and total_f > 0 and (done_f % max(1, fps * 2) == 0 or done_f == total_f):
                    pct = int((done_f / total_f) * 100)
                    on_progress(f"Codex Rendering: {pct}% ({done_f}/{total_f} frames)")
        if proc.stdin:
            proc.stdin.flush()
            proc.stdin.close()
            proc.stdin = None
        _, stderr_bytes = proc.communicate(timeout=180)
        if proc.returncode != 0:
            err_txt = (stderr_bytes or b"").decode("utf-8", errors="replace")[-600:]
            return {"ok": False, "message": f"FFmpeg error: {err_txt}", "code": code, "model": code_source}
    except Exception as exc:
        try:
            proc.kill()
        except Exception:
            pass
        return {"ok": False, "message": f"Render exception: {exc}", "code": code, "model": code_source}

    return {
        "ok": True,
        "message": f"Codex AI Video rendered ({code_source})",
        "code": code,
        "script_path": script_path,
        "model": code_source,
    }
