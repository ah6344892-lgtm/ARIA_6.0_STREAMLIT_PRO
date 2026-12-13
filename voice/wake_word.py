"""
voice/wake_word.py
Configurable wake-word detection and command extraction (supports multiple wake words e.g. 'aria,jarvis').
"""

from typing import Tuple


def extract_wake_command(transcript: str, wake_word: str = "aria,jarvis", wake_required: bool = True) -> Tuple[bool, str]:
    """
    Checks if `transcript` contains any configured `wake_word` (when `wake_required` is True).
    Returns (accepted, cleaned_command).
    """
    text = (transcript or "").strip()
    if not text:
        return False, ""

    if not wake_required:
        return True, text

    candidates = [w.strip().lower() for w in (wake_word or "aria,jarvis").split(",") if w.strip()]
    if not candidates:
        candidates = ["aria", "jarvis"]

    lower = text.lower()
    matched_ww = ""
    matched_idx = -1
    for ww in candidates:
        idx = lower.find(ww)
        if idx != -1 and (matched_idx == -1 or idx < matched_idx):
            matched_idx = idx
            matched_ww = ww

    if matched_idx == -1:
        return False, ""

    remainder = text[matched_idx + len(matched_ww) :].lstrip(" ,.:;!?-")
    return True, (remainder or text)
