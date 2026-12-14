"""
video_studio/html_video_engine.py
ARIA 6.0 PRO — HTML5 + CSS3 + JavaScript Motion-Graphics Video Engine.
1. Uses AI (Cloudflare Coder-32B / Gemini) to write a bespoke, self-contained HTML+CSS+JS
   motion-graphics app for every video, OR synthesizes a fresh zero-preset HTML5/CSS3/JS
   composition using the per-video dynamic theme.
2. Steps `window.__ARIA_SEEK__(t)` deterministically in headless Chromium (via Playwright)
   and encodes crisp MP4 video with FFmpeg + narration audio + ASS captions.
"""

import json
import os
import re
import shutil
import subprocess
import threading
import time

_RENDER_SEMAPHORE = threading.BoundedSemaphore(1)
from typing import Callable, Dict, List, Optional, Tuple

from video_studio.dynamic_theme import synthesize_dynamic_theme
from utils.subprocess_utils import run_safe_command


def _find_chromium_executable() -> Optional[str]:
    for cand in (
        os.environ.get("CHROMIUM_PATH", ""),
        "/usr/bin/chromium",
        "/usr/bin/chromium-browser",
        "/usr/bin/google-chrome",
        "/usr/bin/google-chrome-stable",
    ):
        if cand and os.path.exists(cand):
            return cand
    for name in ("chromium", "chromium-browser", "google-chrome"):
        found = shutil.which(name)
        if found:
            return found
    return None


def _extract_html_block(raw: str) -> str:
    if not raw:
        return ""
    m = re.search(r"```(?:html)?\s*(<!DOCTYPE html.*?</html>|<html.*?</html>)\s*```", raw, flags=re.S | re.I)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"(<!DOCTYPE html.*?</html>|<html.*?</html>)", raw, flags=re.S | re.I)
    if m2:
        return m2.group(1).strip()
    return ""


def _validate_html_code(html_code: str) -> Tuple[bool, str]:
    low = (html_code or "").lower()
    if "<html" not in low or "</html>" not in low:
        return False, "Missing <html>...</html> tags"
    if "<style" not in low:
        return False, "Missing <style> block"
    if "<script" not in low:
        return False, "Missing <script> block"
    if "__aria_seek__" not in low:
        return False, "Missing window.__ARIA_SEEK__(t) timeline controller"
    return True, "OK"


def build_dynamic_html_studio(
    scenes: List[Dict],
    title: str,
    resolution: Tuple[int, int],
    dynamic_theme: Dict,
    prompt: str = "",
) -> str:
    """
    Synthesizes a 100% self-contained, zero-preset HTML5 + CSS3 + JS motion-graphics
    application driven by the freshly generated per-video dynamic_theme.
    """
    w, h = resolution
    is_vertical = h > w

    timeline = []
    cursor = 0.0
    for idx, sc in enumerate(scenes, start=1):
        dur = max(2.0, float(sc.get("duration_sec", 4.5)))
        nar = str(sc.get("narration") or sc.get("text") or "").strip()
        heading = str(sc.get("scene_title") or sc.get("heading") or f"Part {idx}").strip()
        bullets = sc.get("bullets") or sc.get("key_points") or []
        if not bullets and nar:
            # Extract punchy phrases from narration
            parts = [p.strip() for p in re.split(r"[.,!?;]+", nar) if len(p.strip()) > 6]
            bullets = parts[:3]
        stat_val = str(sc.get("stat") or sc.get("metric") or f"{idx:02d}/{len(scenes):02d}")
        timeline.append(
            {
                "id": idx,
                "start": round(cursor, 3),
                "end": round(cursor + dur, 3),
                "duration": round(dur, 3),
                "heading": heading[:64],
                "narration": nar[:220],
                "bullets": [str(b)[:72] for b in bullets[:3]],
                "stat": stat_val[:24],
            }
        )
        cursor += dur

    total_dur = max(1.0, round(cursor, 3))
    t_json = json.dumps(timeline, ensure_ascii=False)
    theme_json = json.dumps(
        {
            "bgTop": dynamic_theme.get("hex_bg_top", "#080d18"),
            "bgBot": dynamic_theme.get("hex_bg_bot", "#111c33"),
            "primary": dynamic_theme.get("hex_primary", "#00d4ff"),
            "secondary": dynamic_theme.get("hex_secondary", "#8b5cf6"),
            "cardBg": dynamic_theme.get("hex_card_bg", "#0f172a"),
            "textMain": dynamic_theme.get("hex_text_main", "#f8fafc"),
            "textMuted": dynamic_theme.get("hex_text_muted", "#94a3b8"),
            "angle": int(dynamic_theme.get("gradient_angle", 135)),
            "radius": int(dynamic_theme.get("border_radius", 20)),
            "blur": int(dynamic_theme.get("glass_blur", 18)),
            "particles": int(dynamic_theme.get("particle_count", 44)),
            "waveFreq": float(dynamic_theme.get("wave_freq", 1.2)),
            "pattern": str(dynamic_theme.get("bg_pattern", "aurora_mesh")),
            "transition": str(dynamic_theme.get("transition_kind", "slide_up")),
            "seed": int(dynamic_theme.get("layout_seed", 42)),
            "label": str(dynamic_theme.get("theme_label", "Dynamic Studio")),
        },
        ensure_ascii=False,
    )

    pad_x = "6%" if is_vertical else "7%"
    title_size = "clamp(34px, 5.2vw, 62px)" if is_vertical else "clamp(38px, 4.2vw, 66px)"
    body_size = "clamp(20px, 2.8vw, 30px)" if is_vertical else "clamp(19px, 1.9vw, 28px)"
    safe_title = (title or "ARIA Studio").replace("<", "&lt;").replace(">", "&gt;")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width={w}, initial-scale=1.0" />
<title>{safe_title}</title>
<style>
  :root {{
    --bg-top: {dynamic_theme.get("hex_bg_top", "#080d18")};
    --bg-bot: {dynamic_theme.get("hex_bg_bot", "#111c33")};
    --primary: {dynamic_theme.get("hex_primary", "#00d4ff")};
    --secondary: {dynamic_theme.get("hex_secondary", "#8b5cf6")};
    --card-bg: {dynamic_theme.get("hex_card_bg", "#0f172a")};
    --text-main: {dynamic_theme.get("hex_text_main", "#f8fafc")};
    --text-muted: {dynamic_theme.get("hex_text_muted", "#94a3b8")};
    --font-display: {dynamic_theme.get("font_display", "system-ui, sans-serif")};
    --font-body: {dynamic_theme.get("font_body", "system-ui, sans-serif")};
    --angle: {int(dynamic_theme.get("gradient_angle", 135))}deg;
    --radius: {int(dynamic_theme.get("border_radius", 20))}px;
    --blur: {int(dynamic_theme.get("glass_blur", 18))}px;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: {w}px;
    height: {h}px;
    overflow: hidden;
    background: linear-gradient(var(--angle), var(--bg-top) 0%, var(--bg-bot) 100%);
    color: var(--text-main);
    font-family: var(--font-body);
    -webkit-font-smoothing: antialiased;
  }}
  #bg-canvas {{
    position: fixed;
    inset: 0;
    width: 100%;
    height: 100%;
    z-index: 0;
  }}
  .ambient-glow {{
    position: fixed;
    width: 72vw;
    height: 72vw;
    border-radius: 50%;
    background: radial-gradient(circle, var(--primary) 0%, transparent 68%);
    opacity: 0.16;
    filter: blur(70px);
    pointer-events: none;
    z-index: 1;
  }}
  .stage {{
    position: relative;
    z-index: 2;
    width: 100%;
    height: 100%;
    padding: 6% {pad_x} 10% {pad_x};
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .hud-top {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
  }}
  .brand-pill {{
    display: inline-flex;
    align-items: center;
    gap: 10px;
    padding: 10px 18px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.06);
    border: 1px solid rgba(255, 255, 255, 0.14);
    backdrop-filter: blur(var(--blur));
    font-size: 16px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--text-main);
  }}
  .brand-dot {{
    width: 10px;
    height: 10px;
    border-radius: 50%;
    background: var(--primary);
    box-shadow: 0 0 14px var(--primary);
  }}
  .scene-counter {{
    font-family: var(--font-display);
    font-size: 18px;
    font-weight: 700;
    color: var(--primary);
    padding: 8px 16px;
    border-radius: 999px;
    background: rgba(0, 0, 0, 0.28);
    border: 1px solid rgba(255, 255, 255, 0.12);
  }}
  .center-card {{
    position: relative;
    padding: 42px 38px;
    border-radius: var(--radius);
    background: linear-gradient(145deg, rgba(255,255,255,0.08), rgba(255,255,255,0.02));
    border: 1px solid rgba(255, 255, 255, 0.16);
    backdrop-filter: blur(var(--blur));
    box-shadow: 0 28px 80px rgba(0, 0, 0, 0.48), inset 0 1px 0 rgba(255,255,255,0.14);
    will-change: transform, opacity;
  }}
  .accent-bar {{
    width: 84px;
    height: 6px;
    border-radius: 999px;
    background: linear-gradient(90deg, var(--primary), var(--secondary));
    margin-bottom: 22px;
    box-shadow: 0 0 18px var(--primary);
  }}
  .scene-title {{
    font-family: var(--font-display);
    font-size: {title_size};
    font-weight: 800;
    line-height: 1.12;
    letter-spacing: -0.02em;
    margin-bottom: 22px;
    background: linear-gradient(95deg, var(--text-main) 20%, var(--primary) 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
  }}
  .bullets {{
    display: flex;
    flex-direction: column;
    gap: 14px;
  }}
  .bullet-item {{
    display: flex;
    align-items: flex-start;
    gap: 14px;
    padding: 14px 18px;
    border-radius: calc(var(--radius) * 0.65);
    background: rgba(0, 0, 0, 0.26);
    border-left: 4px solid var(--secondary);
    font-size: {body_size};
    line-height: 1.38;
    color: var(--text-main);
    will-change: transform, opacity;
  }}
  .bullet-idx {{
    flex-shrink: 0;
    width: 30px;
    height: 30px;
    border-radius: 50%;
    display: grid;
    place-items: center;
    font-size: 15px;
    font-weight: 800;
    background: linear-gradient(135deg, var(--primary), var(--secondary));
    color: #050811;
    margin-top: 2px;
  }}
  .hud-bottom {{
    display: flex;
    flex-direction: column;
    gap: 10px;
  }}
  .meta-row {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 15px;
    color: var(--text-muted);
  }}
  .progress-track {{
    width: 100%;
    height: 8px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.12);
    overflow: hidden;
  }}
  .progress-fill {{
    height: 100%;
    width: 0%;
    border-radius: 999px;
    background: linear-gradient(90deg, var(--primary), var(--secondary));
    box-shadow: 0 0 16px var(--primary);
  }}
</style>
</head>
<body>
  <canvas id="bg-canvas" width="{w}" height="{h}"></canvas>
  <div class="ambient-glow" id="glow-a"></div>
  <div class="ambient-glow" id="glow-b" style="background: radial-gradient(circle, var(--secondary) 0%, transparent 68%);"></div>

  <div class="stage">
    <div class="hud-top">
      <div class="brand-pill"><span class="brand-dot"></span><span>{safe_title[:28]}</span></div>
      <div class="scene-counter" id="scene-counter">01 / {len(timeline):02d}</div>
    </div>

    <div class="center-card" id="center-card">
      <div class="accent-bar" id="accent-bar"></div>
      <div class="scene-title" id="scene-title"></div>
      <div class="bullets" id="bullets-box"></div>
    </div>

    <div class="hud-bottom">
      <div class="meta-row">
        <span id="theme-tag">{dynamic_theme.get("theme_label", "ARIA Dynamic Theme")}</span>
        <span id="time-readout">0.0s / {total_dur:.1f}s</span>
      </div>
      <div class="progress-track">
        <div class="progress-fill" id="progress-fill"></div>
      </div>
    </div>
  </div>

<script>
  window.__ARIA_SCENES__ = {t_json};
  window.__ARIA_THEME__ = {theme_json};
  window.__ARIA_TOTAL_DUR__ = {total_dur};

  const W = {w};
  const H = {h};
  const canvas = document.getElementById("bg-canvas");
  const ctx = canvas.getContext("2d");

  function mulberry32(a) {{
    return function() {{
      let t = a += 0x6D2B79F5;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    }};
  }}
  const rng = mulberry32(window.__ARIA_THEME__.seed || 1337);
  const particles = Array.from({{ length: window.__ARIA_THEME__.particles || 40 }}, () => ({{
    x: rng(),
    y: rng(),
    r: 1.5 + rng() * 4.5,
    vx: (rng() - 0.5) * 0.04,
    vy: (rng() - 0.5) * 0.04,
    phase: rng() * Math.PI * 2,
    useSec: rng() > 0.55
  }}));

  function easeOutExpo(x) {{
    return x >= 1 ? 1 : 1 - Math.pow(2, -10 * Math.max(0, x));
  }}
  function easeInOutCubic(x) {{
    const t = Math.max(0, Math.min(1, x));
    return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
  }}

  function drawBackground(t) {{
    const th = window.__ARIA_THEME__;
    ctx.clearRect(0, 0, W, H);

    // Subtle geometric pattern per video's synthesized bg_pattern
    ctx.save();
    if (th.pattern === "matrix_grid" || th.pattern === "orbital_rings") {{
      ctx.strokeStyle = th.primary + "22";
      ctx.lineWidth = 1;
      const step = Math.max(48, Math.round(W / 12));
      const offset = (t * 24) % step;
      for (let x = -step; x < W + step; x += step) {{
        ctx.beginPath();
        ctx.moveTo(x + offset, 0);
        ctx.lineTo(x + offset, H);
        ctx.stroke();
      }}
      for (let y = -step; y < H + step; y += step) {{
        ctx.beginPath();
        ctx.moveTo(0, y + offset * 0.5);
        ctx.lineTo(W, y + offset * 0.5);
        ctx.stroke();
      }}
    }}

    if (th.pattern === "orbital_rings") {{
      for (let i = 1; i <= 4; i++) {{
        const rad = (Math.min(W, H) * 0.16) * i + Math.sin(t * 1.4 + i) * 14;
        ctx.strokeStyle = (i % 2 === 0 ? th.secondary : th.primary) + "33";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(W * 0.5, H * 0.5, rad, t * 0.4 * (i % 2 ? 1 : -1), t * 0.4 * (i % 2 ? 1 : -1) + Math.PI * 1.45);
        ctx.stroke();
      }}
    }}

    if (th.pattern === "wave_ribbons" || th.pattern === "aurora_mesh") {{
      for (let wIdx = 0; wIdx < 3; wIdx++) {{
        ctx.beginPath();
        ctx.strokeStyle = (wIdx % 2 === 0 ? th.primary : th.secondary) + "38";
        ctx.lineWidth = 2.5;
        for (let x = 0; x <= W; x += 24) {{
          const y = H * (0.28 + wIdx * 0.22) + Math.sin(x * 0.006 * th.waveFreq + t * (1.2 + wIdx * 0.35)) * 48;
          if (x === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }}
        ctx.stroke();
      }}
    }}

    // Deterministic particles
    const coords = [];
    for (const p of particles) {{
      const px = (((p.x + p.vx * t) % 1) + 1) % 1 * W;
      const py = (((p.y + p.vy * t) % 1) + 1) % 1 * H;
      const pulse = 0.6 + 0.4 * Math.sin(t * 2.5 + p.phase);
      coords.push([px, py]);
      ctx.fillStyle = (p.useSec ? th.secondary : th.primary) + "88";
      ctx.beginPath();
      ctx.arc(px, py, p.r * pulse, 0, Math.PI * 2);
      ctx.fill();
    }}

    if (th.pattern === "constellation_net") {{
      ctx.lineWidth = 1;
      for (let i = 0; i < coords.length; i++) {{
        for (let j = i + 1; j < coords.length; j++) {{
          const dx = coords[i][0] - coords[j][0];
          const dy = coords[i][1] - coords[j][1];
          const d2 = dx * dx + dy * dy;
          if (d2 < (W * 0.18) * (W * 0.18)) {{
            ctx.strokeStyle = th.primary + "24";
            ctx.beginPath();
            ctx.moveTo(coords[i][0], coords[i][1]);
            ctx.lineTo(coords[j][0], coords[j][1]);
            ctx.stroke();
          }}
        }}
      }}
    }}
    ctx.restore();
  }}

  let lastSceneId = -1;
  window.__ARIA_SEEK__ = function(t) {{
    const clampedT = Math.max(0, Math.min(window.__ARIA_TOTAL_DUR__, Number(t) || 0));
    drawBackground(clampedT);

    // Move ambient glows smoothly
    const ga = document.getElementById("glow-a");
    const gb = document.getElementById("glow-b");
    ga.style.left = (15 + Math.sin(clampedT * 0.45) * 20) + "%";
    ga.style.top = (10 + Math.cos(clampedT * 0.35) * 16) + "%";
    gb.style.right = (10 + Math.cos(clampedT * 0.4) * 18) + "%";
    gb.style.bottom = (8 + Math.sin(clampedT * 0.5) * 16) + "%";

    const scenes = window.__ARIA_SCENES__;
    let sc = scenes[scenes.length - 1];
    for (let i = 0; i < scenes.length; i++) {{
      if (clampedT >= scenes[i].start && clampedT <= scenes[i].end) {{
        sc = scenes[i];
        break;
      }}
    }}

    const localSec = Math.max(0, clampedT - sc.start);
    const localNorm = Math.min(1, localSec / Math.max(0.5, sc.duration));
    const enter = easeOutExpo(Math.min(1, localSec / 0.55));
    const exit = localNorm > 0.88 ? 1 - easeInOutCubic((localNorm - 0.88) / 0.12) : 1;
    const vis = enter * exit;

    if (sc.id !== lastSceneId) {{
      lastSceneId = sc.id;
      document.getElementById("scene-counter").textContent =
        String(sc.id).padStart(2, "0") + " / " + String(scenes.length).padStart(2, "0");
      document.getElementById("scene-title").textContent = sc.heading;

      const box = document.getElementById("bullets-box");
      box.innerHTML = "";
      const items = (sc.bullets && sc.bullets.length) ? sc.bullets : [sc.narration];
      items.forEach((txt, idx) => {{
        const row = document.createElement("div");
        row.className = "bullet-item";
        row.innerHTML = '<span class="bullet-idx">' + (idx + 1) + '</span><span>' +
          String(txt).replace(/</g, "&lt;").replace(/>/g, "&gt;") + '</span>';
        box.appendChild(row);
      }});
    }}

    const card = document.getElementById("center-card");
    const tr = window.__ARIA_THEME__.transition;
    let tf = "translateY(" + ((1 - enter) * 42) + "px)";
    if (tr === "zoom_fade") tf = "scale(" + (0.9 + 0.1 * enter) + ")";
    else if (tr === "tilt_enter") tf = "perspective(900px) rotateX(" + ((1 - enter) * 12) + "deg) translateY(" + ((1 - enter) * 28) + "px)";
    else if (tr === "split_reveal") tf = "translateX(" + ((1 - enter) * -48) + "px)";
    card.style.opacity = String(Math.max(0.05, vis));
    card.style.transform = tf;

    // Stagger bullets
    const bRows = document.querySelectorAll(".bullet-item");
    bRows.forEach((row, idx) => {{
      const bStart = 0.22 + idx * 0.28;
      const bProg = easeOutExpo(Math.max(0, Math.min(1, (localSec - bStart) / 0.45)));
      row.style.opacity = String(bProg);
      row.style.transform = "translateY(" + ((1 - bProg) * 20) + "px)";
    }});

    document.getElementById("accent-bar").style.width = (44 + 68 * easeInOutCubic(localNorm)) + "px";
    document.getElementById("progress-fill").style.width = ((clampedT / window.__ARIA_TOTAL_DUR__) * 100).toFixed(2) + "%";
    document.getElementById("time-readout").textContent = clampedT.toFixed(1) + "s / " + window.__ARIA_TOTAL_DUR__.toFixed(1) + "s";
  }};

  window.__ARIA_SEEK__(0);
</script>
</body>
</html>
"""


def _generate_ai_html_code(
    scenes: List[Dict],
    title: str,
    resolution: Tuple[int, int],
    dynamic_theme: Dict,
    prompt: str,
    gemini_client,
) -> Tuple[str, str]:
    if gemini_client is None or not getattr(gemini_client, "has_api_key", lambda: False)():
        return "", ""

    w, h = resolution
    total_dur = round(sum(max(2.0, float(sc.get("duration_sec", 4.5))) for sc in scenes), 2)
    scene_payload = []
    cur = 0.0
    for idx, sc in enumerate(scenes, start=1):
        d = max(2.0, float(sc.get("duration_sec", 4.5)))
        scene_payload.append(
            {
                "id": idx,
                "start": round(cur, 2),
                "end": round(cur + d, 2),
                "heading": sc.get("scene_title") or f"Scene {idx}",
                "narration": sc.get("narration") or "",
                "bullets": sc.get("bullets") or [],
            }
        )
        cur += d

    sys_prompt = (
        "You are an elite HTML5/CSS3/JS Motion Graphics Engineer. "
        "Write a COMPLETE, self-contained single-file HTML5 document (<!DOCTYPE html>...</html>) "
        f"for a {w}x{h} video ({total_dur}s total).\n"
        "STRICT RULES:\n"
        "1. Use ONLY the provided bespoke theme colors (NO external CDN links, NO external fonts, NO external images).\n"
        "2. Use modern CSS3 (glassmorphism, CSS gradients, glowing accents, clean typography) and HTML5 <canvas> + JS.\n"
        "3. MUST define `window.__ARIA_SEEK__ = function(t) { ... }` where `t` is time in seconds (0 to total duration). "
        "All animations, canvas particles/waves, scene transitions, and progress bars MUST be driven deterministically by `t` "
        "(do NOT rely on setInterval or requestAnimationFrame for state).\n"
        "4. Return ONLY the complete HTML code inside a ```html ... ``` block."
    )
    user_prompt = (
        f"Topic: {prompt}\nTitle: {title}\nResolution: {w}x{h}\n"
        f"Dynamic Theme: {json.dumps({k: dynamic_theme[k] for k in ('theme_label','hex_bg_top','hex_bg_bot','hex_primary','hex_secondary','hex_card_bg','hex_text_main','bg_pattern','transition_kind') if k in dynamic_theme})}\n"
        f"Scenes: {json.dumps(scene_payload, ensure_ascii=False)}"
    )
    try:
        raw, model_used = gemini_client.generate_code(sys_prompt, user_prompt, temperature=0.35)
        html = _extract_html_block(raw)
        ok, _ = _validate_html_code(html)
        if ok:
            return html, str(model_used or "ai_html_coder")
    except Exception:
        pass
    return "", ""


def render_html_studio_video(
    scenes: List[Dict],
    title: str,
    audio_path: str,
    output_mp4_path: str,
    work_dir: str,
    resolution: Tuple[int, int] = (720, 1280),
    fps: int = 24,
    gemini_client=None,
    prompt: str = "",
    ass_path: str = "",
    burn_captions: bool = True,
    on_progress: Optional[Callable[[str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    variation_seed: int = 0,
    dynamic_theme: Optional[Dict] = None,
) -> Dict:
    def _prog(msg: str):
        if on_progress:
            on_progress(msg)

    os.makedirs(work_dir, exist_ok=True)
    os.makedirs(os.path.dirname(output_mp4_path) or ".", exist_ok=True)

    if dynamic_theme is None:
        dynamic_theme = synthesize_dynamic_theme(
            prompt=prompt or title,
            variation_seed=variation_seed,
            aspect_ratio="9:16" if resolution[1] > resolution[0] else "16:9",
            gemini_client=gemini_client,
        )

    _prog(f"Fresh dynamic theme synthesized: {dynamic_theme.get('theme_label')}")

    # Check Playwright + Chromium availability
    try:
        from playwright.sync_api import sync_playwright  # type: ignore
    except Exception as exc:
        return {"ok": False, "message": f"Playwright unavailable: {exc}", "fallback_needed": True}

    _prog("AI HTML5 + CSS3 + JS motion-graphics code likh rahi hai...")
    html_code, model_used = _generate_ai_html_code(
        scenes=scenes,
        title=title,
        resolution=resolution,
        dynamic_theme=dynamic_theme,
        prompt=prompt,
        gemini_client=gemini_client,
    )
    if not html_code:
        html_code = build_dynamic_html_studio(
            scenes=scenes,
            title=title,
            resolution=resolution,
            dynamic_theme=dynamic_theme,
            prompt=prompt,
        )
        model_used = "ARIA Dynamic HTML5/CSS3/JS Synthesizer"

    html_path = os.path.join(work_dir, "video_studio.html")
    with open(html_path, "w", encoding="utf-8") as hf:
        hf.write(html_code)

    total_dur = max(2.0, sum(max(2.0, float(sc.get("duration_sec", 4.5))) for sc in scenes))
    total_frames = max(24, int(round(total_dur * fps)))
    w, h = resolution
    chromium_exe = _find_chromium_executable()
    has_audio = bool(audio_path and os.path.exists(audio_path))

    def _build_ffmpeg_pipe_cmd() -> List[str]:
        cmd = [
            "ffmpeg", "-y",
            "-f", "image2pipe",
            "-vcodec", "mjpeg",
            "-framerate", str(fps),
            "-i", "-",
        ]
        if has_audio:
            cmd.extend(["-i", audio_path])
        if burn_captions and ass_path and os.path.exists(ass_path):
            escaped_ass = ass_path.replace("\\", "/").replace(":", "\\:")
            cmd.extend(["-vf", f"ass='{escaped_ass}'"])
        cmd.extend(["-c:v", "libx264", "-preset", "ultrafast", "-threads", "2", "-crf", "22", "-pix_fmt", "yuv420p"])
        if has_audio:
            cmd.extend(["-c:a", "aac", "-b:a", "192k", "-shortest"])
        cmd.extend(["-movflags", "+faststart", output_mp4_path])
        return cmd

    def _capture_and_pipe(target_html_path: str) -> Tuple[bool, str]:
        acquired = _RENDER_SEMAPHORE.acquire(timeout=0.5)
        if not acquired:
            _prog("Multi-user render queue mein hain — apki bari aa rahi hai...")
            acquired = _RENDER_SEMAPHORE.acquire(timeout=180.0)
            if not acquired:
                return False, "Render queue busy — please try again in a moment."
        try:
            return _capture_and_pipe_inner(target_html_path)
        finally:
            _RENDER_SEMAPHORE.release()

    def _capture_and_pipe_inner(target_html_path: str) -> Tuple[bool, str]:
        ff_proc = None
        browser = None
        try:
            ff_proc = subprocess.Popen(
                _build_ffmpeg_pipe_cmd(),
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            with sync_playwright() as p:
                launch_kwargs = {
                    "headless": True,
                    "args": ["--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu"],
                }
                if chromium_exe:
                    launch_kwargs["executable_path"] = chromium_exe
                browser = p.chromium.launch(**launch_kwargs)
                page = browser.new_page(viewport={"width": w, "height": h}, device_scale_factor=1)
                page.goto(f"file://{os.path.abspath(target_html_path)}", wait_until="load")
                has_seek = page.evaluate("typeof window.__ARIA_SEEK__ === 'function'")
                if not has_seek:
                    return False, "HTML missing window.__ARIA_SEEK__ function"

                for idx in range(total_frames):
                    if cancel_check and cancel_check():
                        return False, "Cancelled"
                    t_sec = idx / float(fps)
                    page.evaluate(f"window.__ARIA_SEEK__({t_sec:.4f})")
                    jpg_bytes = page.screenshot(type="jpeg", quality=88)
                    if ff_proc.stdin:
                        ff_proc.stdin.write(jpg_bytes)
                    if idx % max(1, fps * 2) == 0:
                        _prog(f"Live HTML5 -> MP4 streaming frame {idx + 1}/{total_frames}...")
                browser.close()
                browser = None

            if ff_proc.stdin:
                ff_proc.stdin.close()
            _, ff_err = ff_proc.communicate(timeout=120)
            if ff_proc.returncode != 0 or not os.path.exists(output_mp4_path):
                return False, f"FFmpeg pipe failed: {(ff_err or b'').decode('utf-8', errors='replace')[:240]}"
            return True, "OK"
        except Exception as exc:
            return False, str(exc)
        finally:
            if browser is not None:
                try:
                    browser.close()
                except Exception:
                    pass
            if ff_proc is not None and ff_proc.poll() is None:
                try:
                    ff_proc.kill()
                except Exception:
                    pass

    _prog(f"Direct Chromium -> FFmpeg pipe render ({total_frames} frames, {w}x{h} @ {fps}fps)...")
    ok_cap, cap_err = _capture_and_pipe(html_path)
    if not ok_cap and model_used != "ARIA Dynamic HTML5/CSS3/JS Synthesizer":
        _prog("AI HTML fallback -> Dynamic HTML5/CSS3/JS Synthesizer use ho raha hai...")
        html_code = build_dynamic_html_studio(
            scenes=scenes,
            title=title,
            resolution=resolution,
            dynamic_theme=dynamic_theme,
            prompt=prompt,
        )
        model_used = "ARIA Dynamic HTML5/CSS3/JS Synthesizer"
        with open(html_path, "w", encoding="utf-8") as hf:
            hf.write(html_code)
        ok_cap, cap_err = _capture_and_pipe(html_path)

    if not ok_cap:
        return {"ok": False, "message": f"Chromium pipe render failed: {cap_err}", "fallback_needed": True}

    return {
        "ok": True,
        "mp4_path": output_mp4_path,
        "code": html_code,
        "script_path": html_path,
        "model": model_used,
        "theme_label": dynamic_theme.get("theme_label", ""),
        "message": f"HTML5/CSS3/JS video rendered cleanly ({w}x{h} @ {fps}fps).",
    }
