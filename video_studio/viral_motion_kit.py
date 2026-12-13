"""
video_studio/viral_motion_kit.py
Viral Dark-Mode Motion-Graphics Kit for ARIA 6.0 Pro Video Studio.
Provides After-Effects-style dark grid backgrounds, 3D-lit expressive mannequin
characters with dynamic mood rim-lighting, bold highlight headlines, chat bubbles,
strikethrough callouts, tilted mockup cards, radar route maps, and step progress bars.
"""

import math
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _ease_out_cubic(t: float) -> float:
    t = _clamp(t)
    return 1.0 - (1.0 - t) ** 3


def _ease_out_back(t: float) -> float:
    t = _clamp(t)
    c1 = 1.70158
    c3 = c1 + 1.0
    return 1.0 + c3 * ((t - 1.0) ** 3) + c1 * ((t - 1.0) ** 2)


def _mood_color(mood: str, accent: Tuple[int, int, int] = (255, 107, 0)) -> Tuple[int, int, int]:
    m = (mood or "neutral").lower()
    if m in ("stressed", "problem", "bad", "sad", "error"):
        return (239, 68, 68)
    if m in ("confident", "action", "success", "solution"):
        return accent
    if m in ("happy", "positive", "emerald"):
        return (16, 185, 129)
    return (226, 232, 240)


@lru_cache(maxsize=16)
def _cached_viral_grid(
    width: int,
    height: int,
    bg_rgb: Tuple[int, int, int],
    grid_rgb: Tuple[int, int, int],
) -> Image.Image:
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :, None]
    top = np.array(bg_rgb, dtype=np.float32)[None, None, :]
    bot = np.array((bg_rgb[0] + 6, bg_rgb[1] + 7, bg_rgb[2] + 10), dtype=np.float32)[None, None, :]
    arr = top * (1.0 - y) + bot * y
    vx = (x - 0.5) * 2.0
    vy = (y - 0.5) * 2.0
    vig = 1.0 - 0.34 * np.clip((vx ** 2 + vy ** 2) * 0.65, 0.0, 1.0)
    arr = arr * vig
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    d = ImageDraw.Draw(img)
    step = max(44, min(width, height) // 13)
    for gx in range(0, width, step):
        d.line((gx, 0, gx, height), fill=grid_rgb, width=1)
    for gy in range(0, height, step):
        d.line((0, gy, width, gy), fill=grid_rgb, width=1)
    return img


def draw_viral_grid_bg(
    width: int,
    height: int,
    accent: Tuple[int, int, int] = (255, 107, 0),
    mood: str = "neutral",
    watermark_num: str = "",
    font_watermark: Optional[ImageFont.ImageFont] = None,
) -> Image.Image:
    """Dark charcoal grid background with mood-reactive radial floor glow and optional watermark number."""
    base = _cached_viral_grid(int(width), int(height), (10, 11, 14), (22, 25, 32)).copy().convert("RGBA")
    m_col = _mood_color(mood, accent)

    # Subtle radial spotlight on lower-center floor
    cx, cy = width // 2, int(height * 0.62)
    rad = int(min(width, height) * 0.44)
    x1, y1 = max(0, cx - rad), max(0, cy - rad)
    x2, y2 = min(width, cx + rad), min(height, cy + rad)
    if x2 > x1 and y2 > y1:
        patch = Image.new("RGBA", (x2 - x1, y2 - y1), (0, 0, 0, 0))
        pd = ImageDraw.Draw(patch)
        lcx, lcy = cx - x1, cy - y1
        for mult, a in ((1.0, 16), (0.68, 24), (0.38, 34)):
            rr = max(4, int(rad * mult))
            pd.ellipse((lcx - rr, lcy - rr // 2, lcx + rr, lcy + rr // 2), fill=(m_col[0], m_col[1], m_col[2], a))
        base.alpha_composite(patch, dest=(x1, y1))

    if watermark_num and font_watermark is not None:
        wm = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        wd = ImageDraw.Draw(wm)
        bbox = wd.textbbox((0, 0), watermark_num, font=font_watermark)
        tw = bbox[2] - bbox[0]
        wd.text(((width - tw) // 2, int(height * 0.14)), watermark_num, font=font_watermark, fill=(255, 255, 255, 14))
        base.alpha_composite(wm)

    return base


def draw_editorial_header(
    draw: ImageDraw.ImageDraw,
    width: int,
    height: int,
    brand: str = "ARIA STUDIO",
    episode_tag: str = "EP 01 · THE TRUTH",
    accent: Tuple[int, int, int] = (255, 107, 0),
    font: Optional[ImageFont.ImageFont] = None,
) -> None:
    """Persistent thin top editorial bar (brand left, episode tag right)."""
    pad_x = int(width * 0.06)
    y_top = int(height * 0.032)
    if font is not None:
        draw.text((pad_x, y_top), brand.upper()[:24], font=font, fill=(226, 232, 240))
        bbox = draw.textbbox((0, 0), episode_tag.upper()[:28], font=font)
        tw = bbox[2] - bbox[0]
        draw.text((width - pad_x - tw, y_top), episode_tag.upper()[:28], font=font, fill=accent)
    line_y = y_top + int(height * 0.034)
    draw.line((pad_x, line_y, width - pad_x, line_y), fill=(42, 47, 58), width=1)


def draw_headline_highlight(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    line1: str,
    highlight_text: str,
    fonts: Optional[Dict] = None,
    accent: Tuple[int, int, int] = (255, 107, 0),
    progress: float = 1.0,
    center_width: int = 0,
) -> int:
    """Bold uppercase headline with animated orange highlight block behind highlight_text."""
    f_title = (fonts or {}).get("title") or ImageFont.load_default()
    p = _ease_out_cubic(_clamp(progress * 1.35))
    l1 = (line1 or "").strip().upper()[:38]
    hl = (highlight_text or "").strip().upper()[:32]

    cy = y
    if l1:
        b1 = draw.textbbox((0, 0), l1, font=f_title)
        tw1, th1 = b1[2] - b1[0], b1[3] - b1[1]
        tx1 = (center_width - tw1) // 2 if center_width > 0 else x
        draw.text((tx1, cy), l1, font=f_title, fill=(248, 250, 252))
        cy += th1 + 14

    if hl:
        b2 = draw.textbbox((0, 0), hl, font=f_title)
        tw2, th2 = b2[2] - b2[0], b2[3] - b2[1]
        tx2 = (center_width - tw2) // 2 if center_width > 0 else x
        pad_x, pad_y = 14, 7
        box_w = int((tw2 + pad_x * 2) * p)
        if box_w > 4:
            draw.rounded_rectangle(
                (tx2 - pad_x, cy - pad_y, tx2 - pad_x + box_w, cy + th2 + pad_y),
                radius=8,
                fill=accent,
            )
        if p > 0.15:
            draw.text((tx2, cy), hl, font=f_title, fill=(10, 11, 14))
        cy += th2 + pad_y * 2 + 8
    return cy


def draw_mannequin_character(
    img: Image.Image,
    cx: float,
    cy: float,
    scale: float = 1.0,
    mood: str = "neutral",
    t: float = 0.0,
    accent: Tuple[int, int, int] = (255, 107, 0),
    pose: str = "idle",
) -> Image.Image:
    """
    Draws a 3D-lit minimalist mannequin/stick-figure character with rim-lighting
    and mood shifts (neutral, happy, stressed, confident).
    """
    out = img if img.mode == "RGBA" else img.convert("RGBA")
    rim = _mood_color(mood, accent)
    bob = math.sin(t * 2.6) * 4.0 * scale

    head_r = max(14, int(36 * scale))
    hx = int(cx)
    hy = int(cy - 68 * scale + bob)

    # Soft rim-light halo behind character
    halo_r = int(head_r * 2.8)
    bw, bh = out.size
    x1, y1 = max(0, hx - halo_r), max(0, hy - halo_r)
    x2, y2 = min(bw, hx + halo_r), min(bh, hy + halo_r + int(110 * scale))
    if x2 > x1 and y2 > y1:
        patch = Image.new("RGBA", (x2 - x1, y2 - y1), (0, 0, 0, 0))
        pd = ImageDraw.Draw(patch)
        lcx, lcy = hx - x1, hy - y1
        for k, a in ((1.0, 26), (0.65, 42)):
            rr = max(4, int(halo_r * k))
            pd.ellipse((lcx - rr, lcy - rr, lcx + rr, lcy + rr), fill=(rim[0], rim[1], rim[2], a))
        out.alpha_composite(patch, dest=(x1, y1))

    d = ImageDraw.Draw(out)

    # Torso (3D shaded pill)
    torso_w = max(16, int(34 * scale))
    torso_h = max(32, int(74 * scale))
    tx1, ty1 = hx - torso_w, hy + head_r + int(6 * scale)
    tx2, ty2 = hx + torso_w, ty1 + torso_h
    d.rounded_rectangle((tx1, ty1, tx2, ty2), radius=torso_w, fill=(32, 36, 46), outline=rim, width=max(2, int(3 * scale)))
    # Inner highlight for 3D cylindrical volume
    d.rounded_rectangle(
        (tx1 + int(6 * scale), ty1 + int(8 * scale), hx, ty2 - int(10 * scale)),
        radius=max(4, torso_w // 2),
        fill=(48, 54, 68),
    )

    # Arms based on pose
    arm_w = max(4, int(11 * scale))
    shoulder_y = ty1 + int(14 * scale)
    wave = math.sin(t * 3.5) * 10 * scale
    if pose == "pointing":
        d.line((tx1, shoulder_y, tx1 - int(32 * scale), shoulder_y + int(36 * scale)), fill=(40, 44, 56), width=arm_w)
        d.line((tx2, shoulder_y, tx2 + int(48 * scale), shoulder_y - int(22 * scale + wave * 0.4)), fill=rim, width=arm_w)
    elif pose == "celebrate":
        d.line((tx1, shoulder_y, tx1 - int(38 * scale), shoulder_y - int(38 * scale + wave * 0.4)), fill=rim, width=arm_w)
        d.line((tx2, shoulder_y, tx2 + int(38 * scale), shoulder_y - int(38 * scale - wave * 0.4)), fill=rim, width=arm_w)
    elif pose == "thinking":
        d.line((tx1, shoulder_y, tx1 - int(22 * scale), shoulder_y + int(38 * scale)), fill=(40, 44, 56), width=arm_w)
        d.line((tx2, shoulder_y, hx + int(18 * scale), hy + head_r), fill=rim, width=arm_w)
    else:
        d.line((tx1, shoulder_y, tx1 - int(26 * scale), shoulder_y + int(42 * scale + wave * 0.3)), fill=(40, 44, 56), width=arm_w)
        d.line((tx2, shoulder_y, tx2 + int(26 * scale), shoulder_y + int(42 * scale - wave * 0.3)), fill=(40, 44, 56), width=arm_w)

    # Legs
    leg_y1 = ty2 - int(4 * scale)
    leg_y2 = leg_y1 + int(56 * scale)
    d.line((hx - int(13 * scale), leg_y1, hx - int(18 * scale), leg_y2), fill=(36, 40, 50), width=arm_w)
    d.line((hx + int(13 * scale), leg_y1, hx + int(18 * scale), leg_y2), fill=(36, 40, 50), width=arm_w)

    # 3D Spherical Head + Rim
    d.ellipse((hx - head_r, hy - head_r, hx + head_r, hy + head_r), fill=(34, 38, 48), outline=rim, width=max(2, int(3.5 * scale)))
    # Specular 3D highlight on upper-left of head
    sp_r = int(head_r * 0.48)
    d.ellipse(
        (hx - int(head_r * 0.55), hy - int(head_r * 0.6), hx - int(head_r * 0.55) + sp_r, hy - int(head_r * 0.6) + sp_r),
        fill=(62, 68, 84),
    )

    # Eyes
    eye_dx = int(head_r * 0.32)
    eye_dy = int(head_r * 0.12)
    eye_r = max(2, int(3.5 * scale))
    d.ellipse((hx - eye_dx - eye_r, hy - eye_dy - eye_r, hx - eye_dx + eye_r, hy - eye_dy + eye_r), fill=(248, 250, 252))
    d.ellipse((hx + eye_dx - eye_r, hy - eye_dy - eye_r, hx + eye_dx + eye_r, hy - eye_dy + eye_r), fill=(248, 250, 252))

    # Mouth by mood
    m_y = hy + int(head_r * 0.32)
    m_w = int(head_r * 0.36)
    m_thick = max(2, int(2.6 * scale))
    m_low = (mood or "neutral").lower()
    if m_low in ("stressed", "problem", "bad", "sad"):
        d.arc((hx - m_w, m_y, hx + m_w, m_y + int(16 * scale)), start=195, end=345, fill=(239, 68, 68), width=m_thick)
    elif m_low in ("happy", "confident", "action", "success", "celebrate"):
        d.arc((hx - m_w, m_y - int(10 * scale), hx + m_w, m_y + int(10 * scale)), start=15, end=165, fill=(248, 250, 252), width=m_thick)
    else:
        d.line((hx - m_w, m_y, hx + m_w, m_y), fill=(203, 213, 225), width=m_thick)

    return out


def draw_chat_bubble(
    img: Image.Image,
    box: Tuple[int, int, int, int],
    sender: str,
    text: str,
    progress: float = 1.0,
    accent: Tuple[int, int, int] = (255, 107, 0),
    is_problem: bool = False,
    fonts: Optional[Dict] = None,
) -> Image.Image:
    """Clean dark-mode UI chat/notification bubble with pop-in slide."""
    out = img if img.mode == "RGBA" else img.convert("RGBA")
    p = _ease_out_back(_clamp(progress * 1.4))
    x1, y1, x2, y2 = [int(v) for v in box]
    slide_y = int((1.0 - min(1.0, p)) * 28)
    y1, y2 = y1 + slide_y, y2 + slide_y

    border_col = (239, 68, 68, 220) if is_problem else (accent[0], accent[1], accent[2], 200)
    patch = Image.new("RGBA", out.size, (0, 0, 0, 0))
    pd = ImageDraw.Draw(patch)
    pd.rounded_rectangle((x1, y1, x2, y2), radius=18, fill=(20, 24, 34, 232), outline=border_col, width=2)
    out.alpha_composite(patch)

    d = ImageDraw.Draw(out)
    f_small = (fonts or {}).get("small") or ImageFont.load_default()
    f_body = (fonts or {}).get("body") or ImageFont.load_default()
    dot_col = (239, 68, 68) if is_problem else accent
    d.ellipse((x1 + 20, y1 + 18, x1 + 32, y1 + 30), fill=dot_col)
    d.text((x1 + 42, y1 + 14), sender.upper()[:24], font=f_small, fill=dot_col)

    words = (text or "").split()
    lines, cur = [], ""
    max_w = max(80, (x2 - x1) - 44)
    for w in words:
        test = f"{cur} {w}".strip()
        if d.textbbox((0, 0), test, font=f_body)[2] <= max_w or not cur:
            cur = test
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    cy = y1 + 44
    for ln in lines[:3]:
        d.text((x1 + 22, cy), ln, font=f_body, fill=(248, 250, 252))
        cy += int(d.textbbox((0, 0), ln, font=f_body)[3] + 8)
    return out


def draw_strikethrough_callout(
    draw: ImageDraw.ImageDraw,
    box: Tuple[int, int, int, int],
    text: str,
    badge_text: str = "✕ NOT NEEDED",
    progress: float = 1.0,
    fonts: Optional[Dict] = None,
    bad_color: Tuple[int, int, int] = (239, 68, 68),
) -> None:
    """Draws a card with animated red strikethrough line + badge reveal."""
    x1, y1, x2, y2 = [int(v) for v in box]
    draw.rounded_rectangle((x1, y1, x2, y2), radius=16, fill=(22, 24, 32), outline=(65, 72, 88), width=2)
    f_title = (fonts or {}).get("title") or ImageFont.load_default()
    f_badge = (fonts or {}).get("badge") or ImageFont.load_default()
    txt = (text or "").strip()[:28]
    tb = draw.textbbox((0, 0), txt, font=f_title)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    tx = x1 + ((x2 - x1) - tw) // 2
    ty = y1 + ((y2 - y1) - th) // 2 - 6
    draw.text((tx, ty), txt, font=f_title, fill=(148, 163, 184))

    strike_p = _ease_out_cubic(_clamp((progress - 0.15) * 1.6))
    if strike_p > 0.02:
        sy = ty + th // 2
        sx_end = int(tx - 10 + (tw + 20) * strike_p)
        draw.line((tx - 10, sy, sx_end, sy), fill=bad_color, width=5)

    if progress > 0.35:
        bb = draw.textbbox((0, 0), badge_text, font=f_badge)
        bw, bh = bb[2] - bb[0], bb[3] - bb[1]
        bx = x1 + ((x2 - x1) - (bw + 24)) // 2
        by = y2 - bh - 18
        draw.rounded_rectangle((bx, by, bx + bw + 24, by + bh + 12), radius=10, fill=bad_color)
        draw.text((bx + 12, by + 6), badge_text, font=f_badge, fill=(255, 255, 255))


def draw_tilted_mockup_cards(
    img: Image.Image,
    cx: int,
    cy: int,
    card_titles: List[str],
    progress: float = 1.0,
    accent: Tuple[int, int, int] = (255, 107, 0),
    fonts: Optional[Dict] = None,
) -> Image.Image:
    """Renders 3 floating/tilted SAMPLE 01..03 dark-mode project cards."""
    out = img if img.mode == "RGBA" else img.convert("RGBA")
    f_small = (fonts or {}).get("small") or ImageFont.load_default()
    f_badge = (fonts or {}).get("badge") or ImageFont.load_default()
    titles = (card_titles or ["SAMPLE 01", "SAMPLE 02", "SAMPLE 03"])[:3]
    angles = (-9, 0, 9)
    offsets_x = (-180, 0, 180)
    offsets_y = (18, -8, 18)
    scale = min(1.0, out.size[0] / 720.0)
    cw, ch = int(200 * scale), int(240 * scale)

    p = _ease_out_back(_clamp(progress * 1.25))
    for i, title in enumerate(titles):
        card = Image.new("RGBA", (cw + 20, ch + 20), (0, 0, 0, 0))
        cd = ImageDraw.Draw(card)
        cd.rounded_rectangle((10, 10, cw + 10, ch + 10), radius=18, fill=(20, 24, 34, 240), outline=accent if i == 1 else (75, 85, 105), width=3 if i == 1 else 2)
        cd.rounded_rectangle((24, 24, 126, 52), radius=8, fill=accent if i == 1 else (40, 46, 60))
        cd.text((34, 30), f"SAMPLE 0{i + 1}", font=f_badge, fill=(10, 11, 14) if i == 1 else (248, 250, 252))
        cd.text((24, 72), str(title)[:16].upper(), font=f_small, fill=(248, 250, 252))
        # Mock UI bars inside card
        cd.rounded_rectangle((24, 112, cw - 14, 152), radius=8, fill=(32, 37, 50))
        cd.rounded_rectangle((24, 166, cw - 48, 184), radius=6, fill=(48, 54, 70))
        cd.rounded_rectangle((24, 196, cw - 80, 212), radius=6, fill=accent)

        rot = card.rotate(angles[i], resample=Image.BICUBIC, expand=True)
        px = int(cx + offsets_x[i] * scale * p - rot.width // 2)
        py = int(cy + offsets_y[i] * scale + (1.0 - min(1.0, p)) * 60 - rot.height // 2)
        out.alpha_composite(rot, dest=(px, py))
    return out


def draw_radar_route_map(
    img: Image.Image,
    cx: int,
    cy: int,
    radius: int,
    origin_lbl: str = "YOU",
    target_lbl: str = "REAL PROJECT · 500m",
    t: float = 0.0,
    progress: float = 1.0,
    accent: Tuple[int, int, int] = (255, 107, 0),
    fonts: Optional[Dict] = None,
) -> Image.Image:
    """Concentric radar rings + animated dashed route line from YOU -> TARGET."""
    out = img if img.mode == "RGBA" else img.convert("RGBA")
    d = ImageDraw.Draw(out)
    f_small = (fonts or {}).get("small") or ImageFont.load_default()
    for mult in (1.0, 0.7, 0.4):
        rr = int(radius * mult)
        d.ellipse((cx - rr, cy - rr, cx + rr, cy + rr), outline=(55, 65, 81), width=2)

    p1 = (cx - int(radius * 0.58), cy + int(radius * 0.35))
    p2 = (cx + int(radius * 0.56), cy - int(radius * 0.32))
    route_p = _ease_out_cubic(_clamp(progress * 1.3))
    # Dashed animated route
    segs = 12
    for s in range(segs):
        if s / segs > route_p:
            break
        if s % 2 == 0:
            t0, t1 = s / segs, min(route_p, (s + 1) / segs)
            ax, ay = int(p1[0] + (p2[0] - p1[0]) * t0), int(p1[1] + (p2[1] - p1[1]) * t0)
            bx, by = int(p1[0] + (p2[0] - p1[0]) * t1), int(p1[1] + (p2[1] - p1[1]) * t1)
            d.line((ax, ay, bx, by), fill=accent, width=4)

    # Origin & Target pins
    pulse = int(6 + 4 * abs(math.sin(t * 3.2)))
    d.ellipse((p1[0] - 10, p1[1] - 10, p1[0] + 10, p1[1] + 10), fill=(248, 250, 252))
    d.text((p1[0] - 18, p1[1] + 14), origin_lbl[:12], font=f_small, fill=(226, 232, 240))

    d.ellipse((p2[0] - 10 - pulse, p2[1] - 10 - pulse, p2[0] + 10 + pulse, p2[1] + 10 + pulse), outline=accent, width=2)
    d.ellipse((p2[0] - 10, p2[1] - 10, p2[0] + 10, p2[1] + 10), fill=accent)
    d.text((p2[0] - 72, p2[1] - 32), target_lbl[:24], font=f_small, fill=accent)
    return out


def draw_step_progress_bar(
    draw: ImageDraw.ImageDraw,
    box: Tuple[int, int, int, int],
    steps: List[str],
    active_idx: int = 0,
    progress: float = 1.0,
    accent: Tuple[int, int, int] = (255, 107, 0),
    fonts: Optional[Dict] = None,
) -> None:
    """Clean 3-step horizontal progress bar (01 PICK -> 02 BUILD -> 03 SHOW)."""
    x1, y1, x2, y2 = [int(v) for v in box]
    items = (steps or ["01 PICK", "02 BUILD", "03 SHOW"])[:4]
    n = len(items)
    cy = (y1 + y2) // 2
    f_small = (fonts or {}).get("small") or ImageFont.load_default()
    draw.line((x1 + 30, cy, x2 - 30, cy), fill=(48, 54, 68), width=4)
    fill_x = int(x1 + 30 + (x2 - x1 - 60) * _clamp(progress * 1.2))
    draw.line((x1 + 30, cy, fill_x, cy), fill=accent, width=5)

    for i, label in enumerate(items):
        sx = int(x1 + 30 + (x2 - x1 - 60) * (i / max(1, n - 1)))
        reached = sx <= fill_x + 4 or i <= active_idx
        fill_c = accent if reached else (30, 34, 44)
        draw.ellipse((sx - 16, cy - 16, sx + 16, cy + 16), fill=fill_c, outline=(248, 250, 252) if reached else (75, 85, 105), width=2)
        draw.text((sx - 34, cy + 24), str(label)[:14].upper(), font=f_small, fill=(248, 250, 252) if reached else (148, 163, 184))
