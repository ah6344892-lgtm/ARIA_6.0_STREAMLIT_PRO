"""
core/intent_classifier.py
ARIA 6.0 Pro Smart Intent Classifier & Tool Pre-Router (Mark-LVIII precision rules).
"""

import re
from dataclasses import dataclass

INTENT_CONVERSATION = "CONVERSATION"
INTENT_INFO_REQUEST = "INFO_REQUEST"
INTENT_COMPUTER_TASK = "COMPUTER_TASK"
INTENT_BROWSER_TASK = "BROWSER_TASK"
INTENT_FILE_TASK = "FILE_TASK"
INTENT_APP_TASK = "APP_TASK"
INTENT_LONG_WORKFLOW = "LONG_WORKFLOW"
INTENT_CONFIRMATION_REQUIRED = "CONFIRMATION_REQUIRED"
INTENT_VIDEO_STUDIO = "VIDEO_STUDIO"
INTENT_DEV_CODING = "DEV_CODING"
INTENT_RESEARCH = "RESEARCH"
INTENT_WEATHER = "WEATHER"


@dataclass
class IntentResult:
    intent: str
    requires_screen: bool
    requires_computer: bool
    reason: str
    suggested_tool: str = ""


_GREETINGS = {
    "hi", "hello", "hey", "salam", "assalam o alaikum", "assalam-o-alaikum",
    "aoa", "kya haal hai", "kaise ho", "kaisi ho", "thanks", "thank you",
    "thanks that's all", "thanks thats all", "shukriya", "ok", "okay", "bye", "allah hafiz",
}

_INFO_PREFIXES = (
    "what is ", "who is ", "how does ", "why is ", "explain ", "define ",
    "translate ", "capital of ", "meaning of ", "difference between ",
    "kya hai ", "kia hy ", "batao ",
)

_HIGH_RISK_WORDS = ("delete ", "remove ", "format ", "uninstall ", "shutdown", "restart pc", "send email")
_VIDEO_WORDS = ("create video", "make a video", "generate video", "video banao", "video bana", "codex video", "ai video")
_WEATHER_WORDS = ("weather", "mausam", "temperature", "forecast")
_DEV_WORDS = ("inspect project", "search code", "fix code", "refactor", "generate code", "python script", "unittest")
_RESEARCH_WORDS = ("deep research", "web research", "latest news", "search online", "research ")
_BROWSER_WORDS = ("youtube", "chrome", "edge", "browser", "website", "url", "tab", "google", "song", "play ")
_FILE_WORDS = ("folder", "file", "rename ", "copy ", "move ", "create file", "create folder", "find file", "undo")
_APP_WORDS = ("capcut", "compound", "timeline", "caption", "notepad", "vscode", "vs code", "photoshop", "open ", "close ", "switch ", "minimize", "maximize", "snap ")
_LONG_WORDS = ("workflow", "all day", "step by step", "multi-step", "complete project", "batch ")


def classify_intent(user_message: str) -> IntentResult:
    raw = (user_message or "").strip()
    low = re.sub(r"\s+", " ", raw.lower()).strip(" ?!.,")

    if not low or low in _GREETINGS or (len(low.split()) <= 3 and any(g == low for g in ("hi aria", "hello aria", "hey aria", "hey jarvis", "thanks aria", "thanks jarvis"))):
        return IntentResult(INTENT_CONVERSATION, requires_screen=False, requires_computer=False, reason="Casual greeting/closing")

    if any(w in low for w in _VIDEO_WORDS) or re.search(r"\b(create|make|generate|render|banao|bana|bna|bnado|bnani|banani|banado)\b.*\bvideo\b|\bvideo\b.*\b(banao|bana|bna|bnado|bnani|banani|banado|generate|create|render)\b", low):
        return IntentResult(INTENT_VIDEO_STUDIO, requires_screen=False, requires_computer=False, reason="AI Video Studio request", suggested_tool="ai_code_video")

    if any(w in low for w in _WEATHER_WORDS):
        return IntentResult(INTENT_WEATHER, requires_screen=False, requires_computer=False, reason="Live weather request", suggested_tool="get_weather")

    if "clipboard" in low:
        return IntentResult(INTENT_COMPUTER_TASK, requires_screen=False, requires_computer=True, reason="Clipboard intelligence request", suggested_tool="clipboard_action")

    if low in ("undo", "undo last", "wapas karo") or low.startswith("undo "):
        return IntentResult(INTENT_FILE_TASK, requires_screen=False, requires_computer=True, reason="Undo last file operation", suggested_tool="undo_last")

    if any(w in low for w in _DEV_WORDS):
        return IntentResult(INTENT_DEV_CODING, requires_screen=False, requires_computer=True, reason="Developer coding/inspection request")

    if any(w in low for w in _RESEARCH_WORDS):
        return IntentResult(INTENT_RESEARCH, requires_screen=False, requires_computer=False, reason="Web research request", suggested_tool="deep_research")

    if any(w in low for w in _HIGH_RISK_WORDS):
        return IntentResult(INTENT_CONFIRMATION_REQUIRED, requires_screen=True, requires_computer=True, reason="High-risk action keyword detected")

    if any(w in low for w in _APP_WORDS):
        if "compound" in low or "caption" in low or "timeline" in low:
            return IntentResult(INTENT_LONG_WORKFLOW, requires_screen=True, requires_computer=True, reason="Multi-step application workflow")
        return IntentResult(INTENT_APP_TASK, requires_screen=True, requires_computer=True, reason="Application control request")

    if any(w in low for w in _BROWSER_WORDS):
        if "youtube" in low or low.startswith("play "):
            return IntentResult(INTENT_BROWSER_TASK, requires_screen=False, requires_computer=True, reason="YouTube/media playback request", suggested_tool="youtube_play")
        return IntentResult(INTENT_BROWSER_TASK, requires_screen=True, requires_computer=True, reason="Browser/media request")

    if any(w in low for w in _FILE_WORDS):
        return IntentResult(INTENT_FILE_TASK, requires_screen=False, requires_computer=True, reason="File-management request")

    if any(w in low for w in _LONG_WORDS):
        return IntentResult(INTENT_LONG_WORKFLOW, requires_screen=True, requires_computer=True, reason="Long-running workflow")

    if any(low.startswith(p) for p in _INFO_PREFIXES) or (low.endswith("?") and "screen" not in low and "window" not in low):
        return IntentResult(INTENT_INFO_REQUEST, requires_screen=False, requires_computer=False, reason="Settled knowledge / informational question")

    if any(w in low for w in ("screen", "window", "click", "type ", "press ", "scroll")):
        return IntentResult(INTENT_COMPUTER_TASK, requires_screen=True, requires_computer=True, reason="Direct computer interaction")

    return IntentResult(INTENT_CONVERSATION, requires_screen=False, requires_computer=False, reason="General conversational query")
