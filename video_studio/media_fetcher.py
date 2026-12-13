"""
video_studio/media_fetcher.py
Fetches real, permitted images and video clips from Wikipedia, Wikimedia Commons,
and optional Pexels API for ARIA 6.0 Video Studio.
Includes strict validation, deduplication, and attribution metadata.
"""

import os
import re
import threading
from typing import Dict, List, Optional, Set
from urllib.parse import urlparse

import requests
from PIL import Image

from utils.subprocess_utils import run_safe_command
from video_studio.ffmpeg_locator import find_ffmpeg_binary

_URL_LOCK = threading.Lock()

_HEADERS = {
    "User-Agent": "ARIA-VideoStudio/6.0 (Personal Desktop Assistant; contact: local@aria.desktop)"
}


def _clean_query(q: str) -> str:
    txt = re.sub(r"[^a-zA-Z0-9\s\-]", " ", q or "")
    words = [w for w in txt.split() if len(w) > 1]
    return " ".join(words[:6]).strip() or "technology"


def _download_file(url: str, dest_path: str, timeout: float = 18.0, max_mb: int = 35) -> bool:
    try:
        resp = requests.get(url, headers=_HEADERS, timeout=timeout, stream=True)
        if resp.status_code != 200:
            return False
        os.makedirs(os.path.dirname(dest_path) or ".", exist_ok=True)
        total = 0
        limit = max_mb * 1024 * 1024
        with open(dest_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=65536):
                if not chunk:
                    continue
                total += len(chunk)
                if total > limit:
                    return False
                f.write(chunk)
        return os.path.exists(dest_path) and os.path.getsize(dest_path) >= 4096
    except Exception:
        return False


def _validate_image(path: str) -> bool:
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im2:
            w, h = im2.size
            return w >= 320 and h >= 240
    except Exception:
        return False


def _validate_video(path: str) -> bool:
    if not os.path.exists(path) or os.path.getsize(path) < 16384:
        return False
    ffmpeg_bin = find_ffmpeg_binary()
    if not ffmpeg_bin:
        return True
    res = run_safe_command([ffmpeg_bin, "-v", "error", "-i", path, "-t", "1", "-f", "null", "-"], timeout=15.0)
    return res.ok


def search_wikipedia_images(query: str, limit: int = 5) -> List[Dict]:
    q = _clean_query(query)
    url = "https://en.wikipedia.org/w/api.php"
    params = {
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrsearch": q,
        "gsrlimit": limit,
        "prop": "pageimages|info",
        "piprop": "original|thumbnail",
        "pithumbsize": 1600,
        "inprop": "url",
    }
    try:
        r = requests.get(url, params=params, headers=_HEADERS, timeout=10)
        if r.status_code != 200:
            return []
        pages = (r.json().get("query") or {}).get("pages") or {}
    except Exception:
        return []

    results: List[Dict] = []
    for _, page in pages.items():
        orig = (page.get("original") or {}).get("source") or ""
        thumb = (page.get("thumbnail") or {}).get("source") or ""
        pick = thumb or orig
        if not pick:
            continue
        low = pick.lower()
        if any(bad in low for bad in (".svg", "icon", "logo", "flag_of_", "commons-logo")):
            continue
        results.append(
            {
                "url": pick,
                "media_type": "image",
                "source": f"Wikipedia: {page.get('title', q)}",
                "license": "Wikimedia / Wikipedia (CC / Public)",
                "page_url": page.get("fullurl", ""),
            }
        )
    return results


def search_wikimedia_commons(query: str, allow_video: bool = True, limit: int = 8) -> List[Dict]:
    q = _clean_query(query)
    url = "https://commons.wikimedia.org/w/api.php"
    params = {
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrnamespace": 6,
        "gsrsearch": q,
        "gsrlimit": limit,
        "prop": "imageinfo",
        "iiprop": "url|mime|size|extmetadata",
        "iiurlwidth": 1600,
    }
    try:
        r = requests.get(url, params=params, headers=_HEADERS, timeout=10)
        if r.status_code != 200:
            return []
        pages = (r.json().get("query") or {}).get("pages") or {}
    except Exception:
        return []

    videos: List[Dict] = []
    images: List[Dict] = []
    for _, page in pages.items():
        infos = page.get("imageinfo") or []
        if not infos:
            continue
        info = infos[0]
        mime = (info.get("mime") or "").lower()
        media_url = info.get("thumburl") or info.get("url") or ""
        raw_url = info.get("url") or ""
        w = int(info.get("width") or 0)
        h = int(info.get("height") or 0)
        extmeta = info.get("extmetadata") or {}
        lic = ((extmeta.get("LicenseShortName") or {}).get("value") or "Wikimedia Commons").strip()

        if allow_video and mime in ("video/webm", "video/mp4") and raw_url:
            videos.append(
                {
                    "url": raw_url,
                    "media_type": "video",
                    "source": f"Wikimedia Commons: {page.get('title', q)}",
                    "license": lic,
                    "page_url": info.get("descriptionurl", ""),
                }
            )
        elif mime in ("image/jpeg", "image/png", "image/webp") and media_url and w >= 600 and h >= 360:
            images.append(
                {
                    "url": media_url,
                    "media_type": "image",
                    "source": f"Wikimedia Commons: {page.get('title', q)}",
                    "license": lic,
                    "page_url": info.get("descriptionurl", ""),
                }
            )
    return videos + images


def search_pexels(query: str, api_key: str, aspect_ratio: str = "16:9", allow_video: bool = True) -> List[Dict]:
    key = (api_key or "").strip()
    if not key:
        return []
    q = _clean_query(query)
    orientation = "portrait" if aspect_ratio == "9:16" else "landscape"
    headers = {"Authorization": key, "User-Agent": _HEADERS["User-Agent"]}
    results: List[Dict] = []

    if allow_video:
        try:
            rv = requests.get(
                "https://api.pexels.com/videos/search",
                params={"query": q, "per_page": 3, "orientation": orientation},
                headers=headers,
                timeout=10,
            )
            if rv.status_code == 200:
                for vid in rv.json().get("videos", []):
                    files = sorted(
                        [vf for vf in vid.get("video_files", []) if vf.get("file_type") == "video/mp4" and vf.get("width", 0) >= 640],
                        key=lambda x: abs(int(x.get("width", 1280)) - 1280),
                    )
                    if files:
                        results.append(
                            {
                                "url": files[0]["link"],
                                "media_type": "video",
                                "source": f"Pexels Video by {(vid.get('user') or {}).get('name', 'Creator')}",
                                "license": "Pexels License (Free to use)",
                                "page_url": vid.get("url", ""),
                            }
                        )
        except Exception:
            pass

    try:
        rp = requests.get(
            "https://api.pexels.com/v1/search",
            params={"query": q, "per_page": 4, "orientation": orientation},
            headers=headers,
            timeout=10,
        )
        if rp.status_code == 200:
            for ph in rp.json().get("photos", []):
                src = (ph.get("src") or {}).get("large2x") or (ph.get("src") or {}).get("large")
                if src:
                    results.append(
                        {
                            "url": src,
                            "media_type": "image",
                            "source": f"Pexels Photo by {ph.get('photographer', 'Creator')}",
                            "license": "Pexels License (Free to use)",
                            "page_url": ph.get("url", ""),
                        }
                    )
    except Exception:
        pass

    return results


def fetch_scene_media(
    query: str,
    dest_dir: str,
    scene_idx: int,
    used_urls: Optional[Set[str]] = None,
    allow_video_clips: bool = True,
    aspect_ratio: str = "16:9",
    pexels_api_key: str = "",
    variation_seed: int = 0,
) -> Optional[Dict]:
    """
    Tries Pexels (if key configured) -> Wikipedia -> Wikimedia Commons.
    Downloads and validates the first working non-duplicate image or video clip.
    """
    used = used_urls if used_urls is not None else set()
    candidates: List[Dict] = []

    if pexels_api_key:
        candidates.extend(search_pexels(query, pexels_api_key, aspect_ratio=aspect_ratio, allow_video=allow_video_clips))
    candidates.extend(search_wikipedia_images(query, limit=12))
    candidates.extend(search_wikimedia_commons(query, allow_video=allow_video_clips, limit=14))
    # Rotate starting offset by scene_idx so consecutive scenes pick diverse media
    if len(candidates) > 1:
        shift = (scene_idx - 1 + int(variation_seed)) % len(candidates)
        candidates = candidates[shift:] + candidates[:shift]
    # Secondary broad query pool if all primary candidates were already used
    broad_angles = ["modern technology", "science laboratory", "digital network", "space earth", "innovation city", "computer hardware"]
    broad_q = broad_angles[(scene_idx - 1) % len(broad_angles)]
    if len(candidates) < 4:
        candidates.extend(search_wikimedia_commons(broad_q, allow_video=allow_video_clips, limit=8))

    for cand in candidates:
        u = cand.get("url", "")
        if not u:
            continue
        with _URL_LOCK:
            if u in used:
                continue
            used.add(u)
        ext = os.path.splitext(urlparse(u).path)[1].lower()
        if cand["media_type"] == "video":
            if ext not in (".mp4", ".webm"):
                ext = ".mp4"
            out_path = os.path.join(dest_dir, f"scene_{scene_idx:03d}_clip{ext}")
            if _download_file(u, out_path, timeout=22.0) and _validate_video(out_path):
                return {**cand, "path": out_path}
        else:
            if ext not in (".jpg", ".jpeg", ".png", ".webp"):
                ext = ".jpg"
            out_path = os.path.join(dest_dir, f"scene_{scene_idx:03d}_web{ext}")
            if _download_file(u, out_path, timeout=14.0) and _validate_image(out_path):
                return {**cand, "path": out_path}
        if os.path.exists(out_path):
            try:
                os.remove(out_path)
            except OSError:
                pass
    return None
