"""
video_studio/visual_assets.py
Fetches real permitted images/video clips from Wikipedia, Wikimedia Commons, or Pexels,
and falls back to sharp TrueType broadcast-grade scene frames when offline.
Stores attribution & license metadata for every asset.
"""

import os
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Set, Tuple

from PIL import Image, ImageDraw, ImageFont

from video_studio.media_fetcher import fetch_scene_media

_PALETTES = [
    ((8, 13, 24), (0, 180, 255)),
    ((16, 26, 43), (139, 92, 246)),
    ((10, 28, 36), (16, 185, 129)),
    ((24, 16, 42), (236, 72, 153)),
    ((14, 22, 46), (56, 189, 248)),
    ((22, 18, 36), (245, 158, 11)),
]

_FONT_CANDIDATES = [
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
]


def _load_font(size: int) -> ImageFont.ImageFont:
    for fp in _FONT_CANDIDATES:
        if os.path.exists(fp):
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _wrap_text(text: str, max_chars: int = 34) -> List[str]:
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
    return lines[:5]


def generate_scene_image(
    out_path: str,
    title: str,
    section: str,
    caption: str,
    scene_idx: int,
    resolution: Tuple[int, int] = (1920, 1080),
) -> Dict:
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    w, h = resolution
    bg, accent = _PALETTES[(scene_idx - 1) % len(_PALETTES)]
    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)

    # Smooth vertical gradient + subtle geometric accents
    for y in range(0, h, 4):
        ratio = y / max(1, h)
        r = int(bg[0] + (accent[0] - bg[0]) * ratio * 0.24)
        g = int(bg[1] + (accent[1] - bg[1]) * ratio * 0.24)
        b = int(bg[2] + (accent[2] - bg[2]) * ratio * 0.24)
        draw.rectangle([0, y, w, y + 4], fill=(r, g, b))

    # Varied geometric accents per scene so offline cards look distinct
    orb_r = int(min(w, h) * 0.26)
    layout = (scene_idx - 1) % 3
    if layout == 0:
        draw.ellipse([w - orb_r, -orb_r // 2, w + orb_r // 2, orb_r], outline=accent, width=3)
        draw.ellipse([w - orb_r // 2, int(h * 0.65), w + orb_r // 3, int(h * 0.65) + orb_r], outline=accent, width=2)
    elif layout == 1:
        for gx in range(int(w * 0.65), w, 64):
            draw.line([gx, 0, gx, h], fill=(accent[0] // 4, accent[1] // 4, accent[2] // 4), width=1)
        draw.rectangle([int(w * 0.72), int(h * 0.18), int(w * 0.92), int(h * 0.78)], outline=accent, width=3)
    else:
        draw.polygon([(w, 0), (w - orb_r, h // 2), (w, h)], outline=accent)

    pad = int(w * 0.08)
    bar_top = int(h * 0.16)
    bar_bot = int(h * 0.80)
    draw.rectangle([pad, bar_top, pad + 12, bar_bot], fill=accent)

    scale = w / 1920.0 if w >= h else w / 1080.0
    font_tag = _load_font(max(20, int(30 * scale)))
    font_title = _load_font(max(34, int(58 * scale)))
    font_body = _load_font(max(24, int(38 * scale)))

    draw.text((pad + 38, bar_top + 6), f"SCENE {scene_idx:02d}  •  {section.upper()}", fill=accent, font=font_tag)

    title_lines = _wrap_text(title, max_chars=30 if w > h else 20)[:2]
    y_pos = bar_top + int(68 * scale)
    for tl in title_lines:
        draw.text((pad + 38, y_pos), tl, fill=(248, 250, 252), font=font_title)
        y_pos += int(72 * scale)

    y_pos += int(24 * scale)
    for line in _wrap_text(caption, max_chars=42 if w > h else 26)[:4]:
        draw.text((pad + 38, y_pos), line, fill=(203, 213, 225), font=font_body)
        y_pos += int(52 * scale)

    img.save(out_path, format="PNG")
    return {
        "scene_id": scene_idx,
        "path": out_path,
        "media_type": "image",
        "source": "ARIA Local Broadcast Renderer",
        "license": "Generated locally (royalty-free)",
        "resolution": f"{w}x{h}",
    }



def _apply_editorial_badge(img_path: str, title: str, section: str, scene_idx: int) -> None:
    """Adds a subtle translucent editorial chapter badge on fetched web photos."""
    try:
        with Image.open(img_path) as im:
            base = im.convert("RGBA")
            w, h = base.size
            overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            draw = ImageDraw.Draw(overlay)
            pad_x = max(24, int(w * 0.04))
            pad_y = max(20, int(h * 0.04))
            box_w = min(w - pad_x * 2, max(320, int(w * 0.48)))
            box_h = max(64, int(h * 0.11))
            draw.rounded_rectangle(
                [pad_x, pad_y, pad_x + box_w, pad_y + box_h],
                radius=14,
                fill=(8, 13, 24, 185),
                outline=(0, 180, 255, 220),
                width=2,
            )
            f_tag = _load_font(max(16, int(box_h * 0.24)))
            f_tit = _load_font(max(20, int(box_h * 0.34)))
            draw.text((pad_x + 18, pad_y + 10), f"SCENE {scene_idx:02d}  •  {section.upper()}"[:44], fill=(56, 189, 248, 255), font=f_tag)
            draw.text((pad_x + 18, pad_y + int(box_h * 0.46)), (title or "ARIA Studio")[:38], fill=(248, 250, 252, 255), font=f_tit)
            merged = Image.alpha_composite(base, overlay).convert("RGB")
            merged.save(img_path)
    except Exception:
        pass


def prepare_scene_assets(
    project_dir: str,
    storyboard: Dict,
    resolution: Tuple[int, int] = (1920, 1080),
    fetch_web_media: bool = True,
    allow_video_clips: bool = True,
    pexels_api_key: str = "",
    variation_seed: int = 0,
) -> List[Dict]:
    assets_dir = os.path.join(project_dir, "assets")
    os.makedirs(assets_dir, exist_ok=True)
    assets: List[Dict] = []
    used_urls: Set[str] = set()
    title = storyboard.get("title", "ARIA Video")
    aspect = "9:16" if resolution[1] > resolution[0] else "16:9"

    def _prepare_one(item):
        idx_pos, scene = item
        sid = int(scene.get("scene_id", idx_pos))
        query = str(scene.get("search_query") or scene.get("visual") or title).strip()

        fetched: Optional[Dict] = None
        if fetch_web_media:
            fetched = fetch_scene_media(
                query=query,
                dest_dir=assets_dir,
                scene_idx=sid,
                used_urls=used_urls,
                allow_video_clips=allow_video_clips,
                aspect_ratio=aspect,
                pexels_api_key=pexels_api_key,
                variation_seed=variation_seed,
            )

        if fetched:
            return {
                "scene_id": sid,
                "path": fetched["path"],
                "media_type": fetched.get("media_type", "image"),
                "source": fetched.get("source", "Web Media"),
                "license": fetched.get("license", "Permitted"),
                "page_url": fetched.get("page_url", ""),
                "resolution": f"{resolution[0]}x{resolution[1]}",
            }
        out_img = os.path.join(assets_dir, f"scene_{sid:03d}.png")
        return generate_scene_image(
            out_path=out_img,
            title=title,
            section=str(scene.get("section", f"Scene {sid}")),
            caption=str(scene.get("caption") or scene.get("narration") or ""),
            scene_idx=sid,
            resolution=resolution,
        )

    scene_items = list(enumerate(storyboard.get("scenes", []), start=1))
    with ThreadPoolExecutor(max_workers=4) as pool:
        assets = list(pool.map(_prepare_one, scene_items))
    return assets
