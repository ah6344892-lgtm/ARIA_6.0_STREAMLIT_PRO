"""
ai/writing_guard.py
Zero-dependency Unicode writing-system detector & script-drift guard
(ported from Mark-LVIII core/writing.py).
Prevents AI models from accidentally drifting into an unrelated script
(e.g. replying in Arabic/Cyrillic/CJK when prompted in Latin/English).
"""

import unicodedata


def script_of(text: str) -> str:
    """Returns the dominant Unicode script of `text`, or '' when too few letters exist."""
    counts: dict[str, int] = {}
    for ch in str(text or "")[:4000]:
        if not ch.isalpha():
            continue
        name = unicodedata.name(ch, "")
        script = name.split(" ")[0] if name else ""
        if script.startswith("CJK") or script in ("HIRAGANA", "KATAKANA"):
            script = "CJK"
        if script:
            counts[script] = counts.get(script, 0) + 1
    if sum(counts.values()) < 4:
        return ""
    return max(counts, key=counts.get)


def same_writing(prompt_text: str, reply_text: str) -> bool:
    """
    Returns False only when both texts have a clear dominant script
    and they belong to DIFFERENT Unicode scripts.
    """
    a = script_of(prompt_text)
    b = script_of(reply_text)
    return not a or not b or a == b


def allows_cross_script(prompt_text: str) -> bool:
    """True when the user explicitly asked for translation or another language/script."""
    low = (prompt_text or "").lower()
    markers = (
        "translate", "urdu", "arabic", "hindi", "persian", "farsi",
        "chinese", "japanese", "korean", "russian", "in ur ",
        "اردو", "عربی", "ترجمہ",
    )
    return any(m in low for m in markers)
