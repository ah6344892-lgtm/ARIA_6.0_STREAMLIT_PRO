"""
video_studio/dynamic_theme.py
Dynamic Per-Video Theme & Style Generator for ARIA 6.0 Pro.
Generates a completely unique visual palette, typography accent, caption colors,
and music/SFX mood for EVERY video — either via AI (Gemini / Mark-LVIII ladder)
or via deterministic HSL color-harmony synthesis when offline.
"""

import colorsys
import hashlib
import json
import random
import re
from typing import Dict, List, Optional, Tuple


def _hsl_to_rgb(h: float, s: float, l: float) -> Tuple[int, int, int]:
    r, g, b = colorsys.hls_to_rgb(h % 1.0, max(0.0, min(1.0, l)), max(0.0, min(1.0, s)))
    return (int(round(r * 255)), int(round(g * 255)), int(round(b * 255)))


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
    Produces a unique, non-repeating theme dict for a single video.
    Tries AI creative direction first; falls back to HSL color-harmony synthesis.
    """
    seed_bytes = hashlib.sha256(f"{prompt}|{variation_seed}".encode("utf-8", errors="ignore")).digest()
    numeric_seed = int.from_bytes(seed_bytes[:4], "big") ^ (variation_seed or 0)
    rng = random.Random(numeric_seed)

    # 1. Try AI-generated bespoke theme if an AI client/key is available
    if gemini_client is not None and getattr(gemini_client, "has_api_key", lambda: False)():
        try:
            sys_p = (
                "You are a motion-graphics art director. Design a UNIQUE, high-contrast dark-mode "
                "visual theme tailored specifically to this video topic. Never repeat generic defaults. "
                "Return ONLY valid JSON with keys: "
                "theme_label (2-4 words), bg_top ([R,G,B] very dark 6..22), bg_bot ([R,G,B] dark 12..36), "
                "primary ([R,G,B] vibrant accent), secondary ([R,G,B] complementary accent), "
                "card_bg ([R,G,B] dark 14..32), text_main ([R,G,B] bright 240..255), "
                "text_muted ([R,G,B] 145..185), bpm (int 105..134), root_hz (float 78..135), "
                "visual_style (one of: grid_editorial, cyber_orbital, kinetic_minimal, data_pulse, cinematic_noir)."
            )
            user_p = f"Topic/Prompt: {prompt}\nAspect Ratio: {aspect_ratio}\nVariation Seed: {variation_seed}"
            raw, _ = gemini_client.generate(sys_p, [{"role": "user", "parts": [{"text": user_p}]}], temperature=0.75)
            m = re.search(r"\{.*\}", raw, re.S)
            if m:
                data = json.loads(m.group(0))
                bg_top = _parse_rgb(data.get("bg_top"), (10, 12, 18))
                bg_bot = _parse_rgb(data.get("bg_bot"), (18, 22, 34))
                primary = _parse_rgb(data.get("primary"), (0, 212, 255))
                secondary = _parse_rgb(data.get("secondary"), (255, 107, 0))
                card_bg = _parse_rgb(data.get("card_bg"), (16, 20, 32))
                text_main = _parse_rgb(data.get("text_main"), (248, 250, 252))
                text_muted = _parse_rgb(data.get("text_muted"), (156, 163, 175))
                return {
                    "theme_id": f"ai_{numeric_seed % 100000:05d}",
                    "theme_label": str(data.get("theme_label") or "AI Bespoke Theme")[:40],
                    "ai_generated": True,
                    "bg_top": bg_top,
                    "bg_bot": bg_bot,
                    "primary": primary,
                    "secondary": secondary,
                    "danger": (239, 68, 68),
                    "card_bg": card_bg,
                    "text_main": text_main,
                    "text_muted": text_muted,
                    "ass_primary": _rgb_to_ass_bgr(text_main),
                    "ass_emph": _rgb_to_ass_bgr(primary),
                    "ass_box": _rgb_to_ass_bgr(bg_top, "C8"),
                    "ass_emph_box": _rgb_to_ass_bgr((242, 244, 248)),
                    "bpm": max(96, min(140, int(data.get("bpm", 122)))),
                    "root_hz": max(70.0, min(150.0, float(data.get("root_hz", 110.0)))),
                    "visual_style": str(data.get("visual_style") or "grid_editorial"),
                    "layout_seed": numeric_seed,
                }
        except Exception:
            pass

    # 2. Procedural HSL Color-Harmony Synthesizer (unique every run, even offline)
    base_hue = rng.random()
    harmony_offset = rng.choice([0.08, 0.14, 0.33, 0.42, 0.50, 0.58])
    sec_hue = (base_hue + harmony_offset) % 1.0

    bg_top = _hsl_to_rgb(base_hue, rng.uniform(0.22, 0.45), rng.uniform(0.04, 0.07))
    bg_bot = _hsl_to_rgb((base_hue + 0.04) % 1.0, rng.uniform(0.26, 0.52), rng.uniform(0.08, 0.13))
    primary = _hsl_to_rgb(base_hue, rng.uniform(0.82, 0.98), rng.uniform(0.52, 0.62))
    secondary = _hsl_to_rgb(sec_hue, rng.uniform(0.78, 0.96), rng.uniform(0.54, 0.65))
    card_bg = _hsl_to_rgb(base_hue, rng.uniform(0.24, 0.42), rng.uniform(0.09, 0.14))
    text_main = (248, 250, 252)
    text_muted = (160, 174, 192)
    styles = ["grid_editorial", "cyber_orbital", "kinetic_minimal", "data_pulse", "cinematic_noir"]
    v_style = rng.choice(styles)
    bpm = rng.randint(108, 132)
    root_hz = rng.choice([82.41, 87.31, 98.00, 110.00, 123.47, 130.81])

    return {
        "theme_id": f"dyn_{numeric_seed % 100000:05d}",
        "theme_label": f"Dynamic {v_style.replace('_', ' ').title()} #{numeric_seed % 997:03d}",
        "ai_generated": False,
        "bg_top": bg_top,
        "bg_bot": bg_bot,
        "primary": primary,
        "secondary": secondary,
        "danger": (239, 68, 68),
        "card_bg": card_bg,
        "text_main": text_main,
        "text_muted": text_muted,
        "ass_primary": _rgb_to_ass_bgr(text_main),
        "ass_emph": _rgb_to_ass_bgr(primary),
        "ass_box": _rgb_to_ass_bgr(bg_top, "C8"),
        "ass_emph_box": _rgb_to_ass_bgr((242, 244, 248)),
        "bpm": bpm,
        "root_hz": root_hz,
        "visual_style": v_style,
        "layout_seed": numeric_seed,
    }
