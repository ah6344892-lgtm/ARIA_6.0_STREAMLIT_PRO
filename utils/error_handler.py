"""
utils/error_handler.py
ARIA 3.0 Self-Diagnosis & Error Classification Engine.
Classifies errors into structured codes with retry eligibility,
recovery strategy, and simple Roman Urdu explanations for Boss.
"""

from dataclasses import dataclass
from datetime import datetime
from typing import List


@dataclass
class ErrorReport:
    error_code: str
    category: str
    description: str
    related_action: str
    application: str
    recovery_strategy: str
    retry_eligible: bool
    boss_message: str
    timestamp: str


class ErrorHandler:
    def __init__(self, logger=None):
        self.logger = logger
        self.history: List[ErrorReport] = []

    def classify(
        self,
        exc: Exception,
        related_action: str = "",
        application: str = "",
    ) -> ErrorReport:
        raw = str(exc)
        low = raw.lower()

        code = "ERR_GENERAL"
        category = "general"
        recovery = "Inspect logs and retry manually if safe."
        retry_ok = False
        boss_msg = f"Boss, {related_action or 'kaam'} ke dauran masla aaya: {raw[:160]}"

        if "no visible window" in low or "window not found" in low or "not found matching" in low:
            code = "ERR_WINDOW_NOT_FOUND"
            category = "window"
            recovery = "Check running processes and launch or restore the application first."
            retry_ok = True
            boss_msg = f"Boss, {application or 'requested app'} ki window open nahi mili."
        elif "foreground" in low or "activation blocked" in low:
            code = "ERR_ACTIVATION_BLOCKED"
            category = "window"
            recovery = "Restore window and use ALT-key foreground activation fallback."
            retry_ok = True
            boss_msg = f"Boss, Windows ne {application or 'app'} ko samne laane (focus) se roka."
        elif "not responding" in low or "hung" in low:
            code = "ERR_APP_NOT_RESPONDING"
            category = "app_state"
            recovery = "Wait for application to recover; do not spam clicks."
            retry_ok = False
            boss_msg = f"Boss, {application or 'application'} hang ya not responding ho rahi hai."
        elif "element not found" in low or "ui element" in low:
            code = "ERR_ELEMENT_NOT_FOUND"
            category = "vision"
            recovery = "Capture fresh screenshot and re-check UI Automation / OCR."
            retry_ok = True
            boss_msg = "Boss, screen par matlooba button ya option nazar nahi aaya."
        elif "ocr" in low:
            code = "ERR_OCR_LOW_CONFIDENCE"
            category = "vision"
            recovery = "Use Gemini multimodal vision on fresh high-res screenshot."
            retry_ok = True
            boss_msg = "Boss, screen text OCR se saaf parha nahi gaya."
        elif "outdated" in low or "stale screenshot" in low:
            code = "ERR_OUTDATED_SCREENSHOT"
            category = "vision"
            recovery = "Capture a fresh screenshot before acting."
            retry_ok = True
            boss_msg = "Boss, purani screenshot ki wajah se action roka gaya; nayi screen le rahi hoon."
        elif "no effect" in low or "state did not change" in low:
            code = "ERR_CLICK_NO_EFFECT"
            category = "automation"
            recovery = "Re-observe screen and locate exact UI element before retrying."
            retry_ok = True
            boss_msg = "Boss, click karne se screen par koi tabdeeli nahi aayi."
        elif "timeout" in low or "timed out" in low:
            code = "ERR_TIMEOUT"
            category = "timeout"
            recovery = "Increase wait timeout or verify app state."
            retry_ok = False
            boss_msg = "Boss, operation ka waqt (timeout) khatam ho gaya."
        elif "401" in low or "invalid_api_key" in low or "api key" in low:
            code = "ERR_API_AUTH"
            category = "auth"
            recovery = "Update valid API key in General Settings."
            retry_ok = False
            boss_msg = "Boss, API key ghalat ya missing hai. General Settings check karein."
        elif "402" in low or "paid_plan_required" in low or "quota" in low:
            code = "ERR_API_BILLING"
            category = "billing"
            recovery = "Switch to premade voice ID or free Edge-TTS."
            retry_ok = False
            boss_msg = "Boss, ElevenLabs ki yeh voice paid plan mang rahi hai; Edge-TTS fallback use kar sakte hain."
        elif "404" in low or "429" in low or "connection" in low or "network" in low:
            code = "ERR_API_FAILED"
            category = "network"
            recovery = "Check internet connectivity or Gemini model name."
            retry_ok = True
            boss_msg = "Boss, API ya internet connection mein masla aa raha hai."
        elif "permission" in low or "access is denied" in low:
            code = "ERR_PERMISSION"
            category = "security"
            recovery = "Request Boss confirmation or check Windows file permissions."
            retry_ok = False
            boss_msg = "Boss, Windows ne is action ki permission deny kar di hai."
        elif "failsafe" in low or "emergency" in low:
            code = "ERR_EMERGENCY_STOP"
            category = "safety"
            recovery = "Wait for Boss to reset Emergency STOP."
            retry_ok = False
            boss_msg = "Boss, Emergency STOP active hai, sab actions rok diye gaye hain."

        report = ErrorReport(
            error_code=code,
            category=category,
            description=raw[:350],
            related_action=related_action,
            application=application,
            recovery_strategy=recovery,
            retry_eligible=retry_ok,
            boss_message=boss_msg,
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        )
        self.history.append(report)
        if len(self.history) > 150:
            self.history.pop(0)
        if self.logger:
            self.logger.error(f"[{code}] ({application or related_action}): {raw[:220]}")
        return report

    def handle(self, exc: Exception, context: str = "") -> ErrorReport:
        return self.classify(exc, related_action=context)
