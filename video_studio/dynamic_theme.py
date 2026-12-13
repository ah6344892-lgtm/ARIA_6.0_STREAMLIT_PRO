"""
video_studio/dynamic_theme.py
Zero-Preset Dynamic Per-Video Design System & Theme Synthesizer for ARIA 6.0 Pro.
Generates a brand-new, unique color palette, CSS design tokens, typography pairing,
motion DNA, and music/SFX mood for EVERY video on the fly — never reusing preset themes.
"""

import colorsys
import hashlib
import json
import os
import random
import re
from typing import Dict, Tuple


def _hsl_to_rgb(h: float, s: float, l: float) -> Tuple[int, int, int]:
    r, g, b = colorsys.hls_to_rgb(h % 1.0, max(0.0, min(1.0, l)), max(0.0, min(1.0, s)))
    return (int(round(r * 255)), int(round(g * 255)), int(round(b * 255)))


def _rgb_to_hex(rgb: Tuple[int, int, int]) -> str:
    r, g, b = [max(0, min(255, int(c))) for c in rgb]
    return f"#{r:02x}{g:02x}{b:02x}"


def _rgb_to_ass_bgr(rgb: Tuple[int, int, int], alpha: str = "00") -> str:
    r, g, b = [max(0, min(255, int(c))) for c in rgb]
    return f"&H{alpha}{b:02X}{g:02X}{r:02X}"


def _parse_rgb(val, default: Tuple[int, int, int]) -> Tuple[int, int, int]:
    if isinstance(val, (list, tuple)) and len(val) == 3:
        try:
            return tuple(max(0, min(255, int(x))) for x in val)  # type: ignore
        except Exception:
            return default
    if isinstance(val, str):
        s = val.strip().lstrip("#")
        if len(s) == 6:
            try:
                return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
            except Exception:
                return default
    return default


def synthesize_dynamic_theme(
    prompt: str,
    variation_seed: int = 0,
    aspect_ratio: str = "9:16",
    gemini_client=None,
) -> Dict:
    """
    Synthesizes a 100% unique, non-repeating design system for a single video.
    Zero preset themes — every call invents fresh colors, CSS geometry, typography,
    and motion parameters via AI Art Direction or fresh entropy + HSL harmony.
    """
    entropy = int.from_bytes(os.urandom(4), "big")
    seed_bytes = hashlib.sha256(f"{prompt}|{variation_seed}|{entropy}".encode("utf-8", errors="ignore")).digest()
    numeric_seed = int.from_bytes(seed_bytes[:4], "big") ^ (variation_seed or 0)
    rng = random.Random(numeric_seed)

    font_stacks = [
        ("'Inter', 'Segoe UI', system-ui, sans-serif", "'Inter', system-ui, sans-serif"),
        ("'Space Grotesk', 'Segoe UI', system-ui, sans-serif", "'Plus Jakarta Sans', system-ui, sans-serif"),
        ("'Outfit', 'Trebuchet MS', sans-serif", "'DM Sans', system-ui, sans-serif"),
        ("'Poppins', 'Segoe UI', sans-serif", "'Roboto', system-ui, sans-serif"),
        ("'Georgia', 'Times New Roman', serif", "'Segoe UI', system-ui, sans-serif"),
    ]
    f_disp, f_body = rng.choice(font_stacks)
    grad_angle = rng.randint(15, 345)
    card_radius = rng.randint(12, 28)
    glass_blur = rng.randint(12, 26)
    particle_count = rng.randint(28, 72)
    wave_freq = round(rng.uniform(0.6, 2.2), 2)
    transition_kind = rng.choice(["slide_up", "zoom_fade", "split_reveal", "tilt_enter", "iris_bloom"])
    bg_pattern = rng.choice(["aurora_mesh", "orbital_rings", "matrix_grid", "wave_ribbons", "constellation_net"])

    # 1. Try AI Art Director for a bespoke topic-matched theme
    if gemini_client is not None and getattr(gemini_client, "has_api_key", lambda: False)():
        try:
            sys_p = (
                "You are an elite motion-graphics art director. Invent a 100% ORIGINAL, high-contrast "
                "visual design system tailored specifically to this video topic. Never use generic defaults. "
                "Return ONLY valid JSON with keys: "
                "theme_label (2-4 creative words), bg_top ([R,G,B] deep dark 5..24), bg_bot ([R,G,B] dark 12..38), "
                "primary ([R,G,B] vibrant accent), secondary ([R,G,B] complementary accent), "
                "card_bg ([R,G,B] dark 14..32), text_main ([R,G,B] bright 240..255), "
                "text_muted ([R,G,B] 150..190), bpm (int 100..136), root_hz (float 75..140), "
                "visual_style (short unique descriptor), transition_kind (one of: slide_up, zoom_fade, split_reveal, tilt_enter, iris_bloom)."
            )
            user_p = f"Topic: {prompt}\nAspect: {aspect_ratio}\nUnique Seed: {numeric_seed}"
            raw, _ = gemini_client.generate(sys_p, [{"role": "user", "parts": [{"text": user_p}]}], temperature=0.85)
            m = re.search(r"\{.*\}", raw, re.S)
            if m:
                data = json.loads(m.group(0))
                bg_top = _parse_rgb(data.get("bg_top"), _hsl_to_rgb(rng.random(), 0.35, 0.05))
                bg_bot = _parse_rgb(data.get("bg_bot"), _hsl_to_rgb(rng.random(), 0.42, 0.11))
                primary = _parse_rgb(data.get("primary"), _hsl_to_rgb(rng.random(), 0.92, 0.56))
                secondary = _parse_rgb(data.get("secondary"), _hsl_to_rgb(rng.random(), 0.88, 0.58))
                card_bg = _parse_rgb(data.get("card_bg"), _hsl_to_rgb(rng.random(), 0.30, 0.12))
                text_main = _parse_rgb(data.get("text_main"), (248, 250, 252))
                text_muted = _parse_rgb(data.get("text_muted"), (168, 178, 195))
                return {
                    "theme_id": f"ai_{numeric_seed % 100000:05d}",
                    "theme_label": str(data.get("theme_label") or f"Bespoke #{numeric_seed % 999:03d}")[:40],
                    "ai_generated": True,
                    "bg_top": bg_top,
                    "bg_bot": bg_bot,
                    "primary": primary,
                    "secondary": secondary,
                    "danger": (239, 68, 68),
                    "card_bg": card_bg,
                    "text_main": text_main,
                    "text_muted": text_muted,
                    "hex_bg_top": _rgb_to_hex(bg_top),
                    "hex_bg_bot": _rgb_to_hex(bg_bot),
                    "hex_primary": _rgb_to_hex(primary),
                    "hex_secondary": _rgb_to_hex(secondary),
                    "hex_card_bg": _rgb_to_hex(card_bg),
                    "hex_text_main": _rgb_to_hex(text_main),
                    "hex_text_muted": _rgb_to_hex(text_muted),
                    "font_display": f_disp,
                    "font_body": f_body,
                    "gradient_angle": grad_angle,
                    "border_radius": card_radius,
                    "glass_blur": glass_blur,
                    "particle_count": particle_count,
                    "wave_freq": wave_freq,
                    "bg_pattern": bg_pattern,
                    "transition_kind": str(data.get("transition_kind") or transition_kind),
                    "ass_primary": _rgb_to_ass_bgr(text_main),
                    "ass_emph": _rgb_to_ass_bgr(primary),
                    "ass_box": _rgb_to_ass_bgr(bg_top, "C8"),
                    "ass_emph_box": _rgb_to_ass_bgr((242, 244, 248)),
                    "bpm": max(96, min(140, int(data.get("bpm", 120)))),
                    "root_hz": max(70.0, min(150.0, float(data.get("root_hz", 110.0)))),
                    "visual_style": str(data.get("visual_style") or bg_pattern),
                    "layout_seed": numeric_seed,
                }
        except Exception:
            pass

    # 2. Pure Entropy HSL Color-Harmony Synthesizer (unique every single run)
    base_hue = rng.random()
    harmony_offset = rng.uniform(0.12, 0.62)
    sec_hue = (base_hue + harmony_offset) % 1.0

    bg_top = _hsl_to_rgb(base_hue, rng.uniform(0.24, 0.48), rng.uniform(0.03, 0.07))
    bg_bot = _hsl_to_rgb((base_hue + rng.uniform(0.02, 0.10)) % 1.0, rng.uniform(0.28, 0.54), rng.uniform(0.08, 0.14))
    primary = _hsl_to_rgb(base_hue, rng.uniform(0.84, 0.98), rng.uniform(0.52, 0.62))
    secondary = _hsl_to_rgb(sec_hue, rng.uniform(0.80, 0.96), rng.uniform(0.54, 0.66))
    card_bg = _hsl_to_rgb(base_hue, rng.uniform(0.22, 0.42), rng.uniform(0.09, 0.15))
    text_main = (248, 250, 252)
    text_muted = (165, 178, 198)
    bpm = rng.randint(106, 134)
    root_hz = rng.choice([82.41, 87.31, 98.00, 110.00, 123.47, 130.81])

    return {
        "theme_id": f"dyn_{numeric_seed % 100000:05d}",
        "theme_label": f"Fresh Palette #{numeric_seed % 997:03d}",
        "ai_generated": False,
        "bg_top": bg_top,
        "bg_bot": bg_bot,
        "primary": primary,
        "secondary": secondary,
        "danger": (239, 68, 68),
        "card_bg": card_bg,
        "text_main": text_main,
        "text_muted": text_muted,
        "hex_bg_top": _rgb_to_hex(bg_top),
        "hex_bg_bot": _rgb_to_hex(bg_bot),
        "hex_primary": _rgb_to_hex(primary),
        "hex_secondary": _rgb_to_hex(secondary),
        "hex_card_bg": _rgb_to_hex(card_bg),
        "hex_text_main": _rgb_to_hex(text_main),
        "hex_text_muted": _rgb_to_hex(text_muted),
        "font_display": f_disp,
        "font_body": f_body,
        "gradient_angle": grad_angle,
        "border_radius": card_radius,
        "glass_blur": glass_blur,
        "particle_count": particle_count,
        "wave_freq": wave_freq,
        "bg_pattern": bg_pattern,
        "transition_kind": transition_kind,
        "ass_primary": _rgb_to_ass_bgr(text_main),
        "ass_emph": _rgb_to_ass_bgr(primary),
        "ass_box": _rgb_to_ass_bgr(bg_top, "C8"),
        "ass_emph_box": _rgb_to_ass_bgr((242, 244, 248)),
        "bpm": bpm,
        "root_hz": root_hz,
        "visual_style": bg_pattern,
        "layout_seed": numeric_seed,
    }
