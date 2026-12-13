"""
video_studio/duration_and_script.py
Prompt-based duration parser, Short/Long format override, custom title support,
and structured script/storyboard builder with varied per-scene search queries.
"""

import json
import os
import random
import re
from dataclasses import dataclass
from typing import Dict, List


@dataclass
class VideoSpec:
    title: str
    topic: str
    video_type: str
    target_duration_sec: int
    aspect_ratio: str  # "16:9" or "9:16"
    resolution: tuple  # (w, h)
    language: str = "en"


_VERTICAL_TYPES = {"short", "youtube_shorts", "reels", "instagram_reels", "facebook_reels", "tiktok"}

_VISUAL_ANGLES = [
    "close up macro",
    "cinematic lighting",
    "slow motion detail",
    "dramatic angle",
    "dynamic motion",
    "wide atmospheric shot",
    "high contrast studio",
    "real world scene",
    "vivid texture detail",
    "bright clarity",
    "ambient background",
    "natural environment",
]



_STOP_WORDS = {
    "is", "are", "was", "were", "the", "a", "an", "and", "or", "but", "in", "on", "at",
    "of", "to", "for", "with", "by", "from", "how", "why", "what", "when", "this", "that",
    "very", "too", "so", "just", "make", "create", "video", "about",
}


def extract_visual_keywords(text: str) -> str:
    """Extracts concrete visual subject words (e.g. 'Water is hot' -> 'water hot')."""
    words = re.findall(r"[A-Za-z0-9]+", (text or "").lower())
    core = [w for w in words if w not in _STOP_WORDS and len(w) > 1]
    return " ".join(core[:4]).strip() or "nature science"

def _extract_clean_topic(raw: str) -> str:
    txt = (raw or "").strip()
    txt = re.sub(
        r"^(?:please\s+)?(?:create|make|generate|build|produce)\s+(?:a|an|the)?\s*",
        "",
        txt,
        flags=re.I,
    )
    txt = re.sub(r"\b\d+\s*(?:-\s*)?(?:sec|second|seconds|min|minute|minutes)\b", "", txt, flags=re.I)
    txt = re.sub(
        r"\b(?:professional|youtube\s+shorts?|instagram\s+reels?|facebook\s+reels?|tiktok|video|clip|reel|short|documentary|educational|on|about|for)\b",
        " ",
        txt,
        flags=re.I,
    )
    txt = re.sub(r"\s+", " ", txt).strip(" -:,.!?")
    return txt[:70].title() if txt else "Artificial Intelligence"


def _sanitize_research_text(research_summary: str) -> List[str]:
    if not research_summary:
        return []
    cleaned = re.sub(r"https?://\S+", " ", research_summary)
    cleaned = re.sub(r"www\.\S+", " ", cleaned)
    cleaned = re.sub(r"[\|\+\[\]\(\)<>#*`~_]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    sentences = [s.strip(" .,-:") for s in re.split(r"[.!?]+|\s-\s", cleaned) if len(s.strip()) >= 28]
    good = [
        s for s in sentences
        if not any(bad in s.lower() for bad in ("veed.io", "invideo", "canva", "sign up", "pricing", "cookie", "subscribe now"))
    ]
    return good[:16]


def parse_video_request(
    prompt: str,
    custom_title: str = "",
    format_override: str = "auto",
    voice_override: str = "",
) -> VideoSpec:
    raw = (prompt or "").strip()
    low = raw.lower()

    vtype = "custom"
    if "youtube short" in low or "shorts" in low:
        vtype = "youtube_shorts"
    elif "instagram reel" in low or "facebook reel" in low or "reel" in low:
        vtype = "reels"
    elif "tiktok" in low:
        vtype = "tiktok"
    elif "documentary" in low:
        vtype = "documentary"
    elif "educational" in low or "tutorial" in low:
        vtype = "educational"
    elif "islamic" in low:
        vtype = "islamic"
    elif "story" in low or "storytelling" in low:
        vtype = "storytelling"
    elif "promo" in low or "promotional" in low:
        vtype = "promotional"
    elif "product" in low:
        vtype = "product"
    elif "tech" in low or "ai " in low or "artificial intelligence" in low:
        vtype = "technology"
    elif "short" in low:
        vtype = "short"
    elif "long" in low:
        vtype = "long"

    duration_sec = 30 if vtype in _VERTICAL_TYPES else 60
    m_sec = re.search(r"(\d+)\s*(?:-\s*)?(?:sec|second|seconds)\b", low)
    m_min = re.search(r"(\d+)\s*(?:-\s*)?(?:min|minute|minutes)\b", low)
    if m_min:
        duration_sec = max(15, int(m_min.group(1)) * 60)
    elif m_sec:
        duration_sec = max(10, int(m_sec.group(1)))
    elif vtype in ("documentary", "educational", "long"):
        duration_sec = 180

    if vtype in _VERTICAL_TYPES or "9:16" in low or "vertical" in low:
        aspect = "9:16"
        res = (1080, 1920)
    else:
        aspect = "16:9"
        res = (1920, 1080)

    fmt = (format_override or "auto").strip().lower()
    if fmt in ("short_30s", "short_9_16"):
        vtype, duration_sec, aspect, res = "youtube_shorts", 30, "9:16", (1080, 1920)
    elif fmt == "short_60s":
        vtype, duration_sec, aspect, res = "youtube_shorts", 60, "9:16", (1080, 1920)
    elif fmt in ("standard_60s", "long_16_9"):
        vtype, duration_sec, aspect, res = "educational", 60, "16:9", (1920, 1080)
    elif fmt == "long_3min":
        vtype, duration_sec, aspect, res = "documentary", 180, "16:9", (1920, 1080)
    elif fmt == "long_5min":
        vtype, duration_sec, aspect, res = "documentary", 300, "16:9", (1920, 1080)

    v_low = (voice_override or "").strip().lower()
    if v_low.startswith("ur-") or "urdu" in v_low or "asad" in v_low or "uzma" in v_low:
        lang = "ur"
    elif v_low.startswith("en-") or "andrew" in v_low or "ava" in v_low or "christopher" in v_low:
        lang = "en"
    elif any(w in low for w in ("urdu", "roman urdu", "hindi", "banao", "bnani", "chahiye", "ke bare", "ki video")) or any("\u0600" <= c <= "\u06ff" for c in raw):
        lang = "ur"
    else:
        lang = "en"
    topic = _extract_clean_topic(raw)
    clean_custom = (custom_title or "").strip()[:90]
    title = clean_custom if clean_custom else (topic if len(topic) >= 4 else "ARIA Video Project")
    return VideoSpec(
        title=title,
        topic=topic,
        video_type=vtype,
        target_duration_sec=duration_sec,
        aspect_ratio=aspect,
        resolution=res,
        language=lang,
    )


def build_script_and_storyboard(
    prompt: str,
    spec: VideoSpec,
    gemini_client=None,
    research_summary: str = "",
    variation_seed: int = 0,
) -> Dict:
    """
    Produces dynamic multi-scene storyboard (~4.2s per scene for rich visual variety):
    6-8 scenes for 30s Shorts, 12-15 for 60s, up to 32 for 3-5 min Long videos.
    """
    scene_count = max(6, min(32, round(spec.target_duration_sec / 4.2)))
    per_scene = max(3.0, round(spec.target_duration_sec / scene_count, 1))

    if gemini_client is not None:
        try:
            lang_instruction = (
                "STRICT LANGUAGE LOCK (URDU ONLY): Write EVERY scene's 'narration' 100% in pure, natural Pakistani Urdu script (اردو) so the Urdu neural voice speaks smoothly without switching accents. Write 'caption' and 'scene_title' in clean Roman Urdu or short English title. NEVER mix full English sentences into 'narration'. "
                if spec.language == "ur"
                else "STRICT LANGUAGE LOCK (ENGLISH ONLY): Write EVERY scene's 'narration', 'caption', and 'scene_title' 100% in crisp, energetic English. NEVER include Urdu or Hindi words. "
            )
            angles_pool = list(_VISUAL_ANGLES)
            sys_p = (
                "You are an elite YouTube & documentary video scriptwriter and motion director. "
                "Return ONLY valid JSON with keys: title, hook, closing_cta, scenes (list of objects with "
                "scene_id, section, section_tag, mood (happy|stressed|confident|neutral), emphasis_words (list of 1-3 short keywords), duration_sec, narration, visual, search_query, caption). "
                + lang_instruction
                + "Never include URLs, website names, or prompt boilerplate in narration or caption. "
                "Give EVERY scene a UNIQUE, concrete 2-4 word English search_query. "
                f"Match total duration ~{spec.target_duration_sec}s across {scene_count} scenes."
            )
            user_p = (
                f"Title: {spec.title}\nTopic: {spec.topic}\nOriginal Prompt: {prompt}\n"
                f"Video Type: {spec.video_type}\nAspect: {spec.aspect_ratio}\nLanguage: {spec.language}\n"
                f"Clean Facts: {' | '.join(_sanitize_research_text(research_summary))[:1200]}"
            )
            raw, _ = gemini_client.generate(sys_p, [{"role": "user", "parts": [{"text": user_p}]}])
            m = re.search(r"\{.*\}", raw, re.S)
            if m:
                data = json.loads(m.group(0))
                if isinstance(data.get("scenes"), list) and len(data["scenes"]) >= 2:
                    data["title"] = spec.title
                    for idx, sc in enumerate(data["scenes"], start=1):
                        sc.setdefault("scene_id", idx)
                        if not sc.get("search_query"):
                            angle = angles_pool[(idx - 1) % len(angles_pool)]
                            sc["search_query"] = f"{spec.topic} {angle}"
                    return data
        except Exception:
            pass

    topic = spec.topic or spec.title
    facts = _sanitize_research_text(research_summary)
    rng = random.Random(variation_seed or int.from_bytes(os.urandom(4), "big"))
    angles_pool = list(_VISUAL_ANGLES)
    rng.shuffle(angles_pool)
    core_kw = extract_visual_keywords(spec.topic or spec.title)
    sections = (
        ["Hook", "Context"]
        + [f"Insight {i}" for i in range(1, max(1, scene_count - 2))]
        + ["Closing & CTA"]
    )[:scene_count]

    _UR_INSIGHTS = [
        ("تیز رفتار ٹیکنالوجی اور جدید نظام آج ہر شعبے میں انقلاب برپا کر رہے ہیں۔",
         f"{topic} mein tez raftaar technology har shobay mein inqilab la rahi hai."),
        ("سمارٹ آٹومیشن کی مدد سے پیچیدہ کام اب چند سیکنڈوں میں مکمل ہو جاتے ہیں۔",
         f"Smart automation se mushkil kaam ab chand seconds mein mukammal hote hain."),
        ("ڈیٹا اور جدید الگورتھم مستقبل کے فیصلوں کو مزید درست اور تیز بناتے ہیں۔",
         f"Data aur jadeed algorithms mustaqbil ke faislon ko mazeed tez banate hain."),
        ("دنیا بھر کے ماہرین نئے آئیڈیاز کو حقیقت میں بدلنے کے لیے کوشاں ہیں۔",
         f"Duniya bhar ke mahireen naye ideas ko haqeeqat mein badal rahe hain."),
        ("یہ تبدیلی نہ صرف کاروبار بلکہ روزمرہ زندگی کو بھی آسان بنا رہی ہے۔",
         f"Yeh tabdeeli karobar aur rozmarra zindagi dono ko asaan bana rahi hai."),
    ]

    scenes: List[Dict] = []
    for idx, sec in enumerate(sections, start=1):
        angle = angles_pool[(idx - 1) % len(angles_pool)]
        if spec.language == "ur":
            if idx == 1:
                narr = f"کیا آپ جانتے ہیں کہ {topic} ہماری دنیا کو کس تیزی سے بدل رہا ہے؟ آئیے جانتے ہیں۔"
                cap = f"Kya aap jante hain ke {topic} hamari duniya ko kaise badal raha hai?"
            elif idx == len(sections):
                narr = f"اسی لیے {spec.title} آج کے دور میں بے حد اہم ہے۔ مزید ویڈیوز کے لیے سبسکرائب کریں۔"
                cap = f"Isi liye {spec.title} aaj ke daur mein behad ahem hai. Subscribe karein!"
            elif facts and (idx - 2) < len(facts):
                fact_snippet = facts[idx - 2][:110]
                narr = f"{topic} کے حوالے سے اہم بات: {fact_snippet}"
                cap = f"{topic}: {fact_snippet}"
            else:
                ur_n, ur_c = _UR_INSIGHTS[(idx - 2) % len(_UR_INSIGHTS)]
                narr = ur_n
                cap = ur_c
            sq = f"{core_kw} {angle}"
        else:
            if idx == 1:
                narr = f"Have you ever wondered how {topic} is quietly reshaping our world? Let's dive in."
                sq = core_kw
            elif idx == len(sections):
                narr = f"That is why {spec.title} matters more than ever today. Subscribe for more insights."
                sq = f"{core_kw} {angle}"
            elif facts and (idx - 2) < len(facts):
                narr = f"{facts[idx - 2][:120]}."
                sq = f"{core_kw} {angle}"
            else:
                narr = f"With {angle}, {topic} unlocks faster innovation, smarter systems, and real-world impact."
                sq = f"{core_kw} {angle}"
            cap = narr

        _tag_cycle = ["THE HOOK", "THE PROBLEM", "THE TRUTH", "STEP 1", "STEP 2", "STEP 3", "FINAL"]
        _mood_cycle = ["happy", "stressed", "neutral", "confident", "confident", "action", "confident"]
        sec_tag = _tag_cycle[(idx - 1) % len(_tag_cycle)] if (idx - 1) < len(_tag_cycle) else f"STEP {idx - 1}"
        sec_mood = _mood_cycle[(idx - 1) % len(_mood_cycle)]
        kw_list = [w for w in core_kw.split()[:3]] + [angle.split()[0]]
        scenes.append(
            {
                "scene_id": idx,
                "section": sec,
                "section_tag": sec_tag,
                "mood": sec_mood,
                "emphasis_words": kw_list[:2],
                "scene_title": f"{sec}: {topic}" if idx == 1 else (f"{sec}" if idx == len(sections) else f"{sec} — {angle.title()}"),
                "duration_sec": per_scene,
                "narration": narr,
                "visual": f"Procedural motion: {topic} — {angle}",
                "search_query": sq,
                "keywords": kw_list,
                "caption": cap,
            }
        )

    return {
        "title": spec.title,
        "hook": scenes[0]["narration"],
        "closing_cta": scenes[-1]["narration"],
        "scenes": scenes,
    }
