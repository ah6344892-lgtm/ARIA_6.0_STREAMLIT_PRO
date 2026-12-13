"""
video_studio/link_analyzer.py
Extracts topic, title, description, and visual keywords from a reference URL
(YouTube or Web article) when Boss says 'make a video like this link'.
"""

import html
import re
from typing import Dict
from urllib.parse import parse_qs, urlparse

import requests

_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) ARIA/6.0"}


def analyze_reference_url(url: str, timeout: float = 10.0) -> Dict:
    clean_url = (url or "").strip()
    if not clean_url or not clean_url.startswith(("http://", "https://")):
        return {"ok": False, "url": clean_url, "platform": "unknown", "video_id": "", "title": "", "description": "", "keywords": []}

    parsed = urlparse(clean_url)
    host = (parsed.netloc or "").lower()
    if "youtube.com" in host or "youtu.be" in host:
        platform = "youtube"
    elif "facebook.com" in host or "fb.watch" in host or "fb.me" in host:
        platform = "facebook"
    elif "instagram.com" in host:
        platform = "instagram"
    elif "tiktok.com" in host:
        platform = "tiktok"
    else:
        platform = "web"
    video_id = ""
    if platform == "youtube":
        if "youtu.be" in host:
            video_id = parsed.path.strip("/").split("/")[0]
        else:
            qs = parse_qs(parsed.query)
            video_id = (qs.get("v") or [""])[0]

    title = ""
    desc = ""
    try:
        if platform == "youtube":
            oe = requests.get(
                "https://www.youtube.com/oembed",
                params={"url": clean_url, "format": "json"},
                headers=_HEADERS,
                timeout=timeout,
            )
            if oe.status_code == 200:
                data = oe.json()
                title = (data.get("title") or "").strip()
                author = (data.get("author_name") or "").strip()
                desc = f"Inspired by {author}: {title}" if author else title

        if not title:
            r = requests.get(clean_url, headers=_HEADERS, timeout=timeout)
            if r.status_code == 200:
                m_t = re.search(r"<title[^>]*>(.*?)</title>", r.text, flags=re.I | re.S)
                if m_t:
                    title = html.unescape(re.sub(r"\s+", " ", m_t.group(1))).strip()
                m_og_t = re.search(
                    r'<meta[^>]+property=["\']og:title["\'][^>]+content=["\'](.*?)["\']',
                    r.text,
                    flags=re.I | re.S,
                )
                if m_og_t and (not title or "facebook" in title.lower() or "log in" in title.lower()):
                    title = html.unescape(re.sub(r"\s+", " ", m_og_t.group(1))).strip()
                m_d = re.search(
                    r'<meta[^>]+(?:name=["\']description["\']|property=["\']og:description["\'])[^>]+content=["\'](.*?)["\']',
                    r.text,
                    flags=re.I | re.S,
                )
                if m_d:
                    desc = html.unescape(re.sub(r"\s+", " ", m_d.group(1))).strip()
    except Exception:
        pass

    slug_text = re.sub(r"[-_/]+", " ", parsed.path or "")
    src_for_kw = f"{title} {desc}" if (title or desc) else slug_text
    words = [
        w for w in re.findall(r"[A-Za-z]{3,}", src_for_kw)
        if w.lower() not in {"the", "and", "for", "with", "this", "that", "from", "youtube", "video", "watch", "http", "https", "www", "html"}
    ]
    seen = []
    for w in words:
        lw = w.lower()
        if lw not in seen:
            seen.append(lw)

    return {
        "ok": bool(title or desc or video_id or seen),
        "url": clean_url,
        "platform": platform,
        "video_id": video_id,
        "title": title[:90],
        "description": desc[:240],
        "keywords": seen[:8],
    }
