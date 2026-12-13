"""
voice/progress_communicator.py
Natural Progress Communication Manager.
Prevents ARIA from repeating the same progress sentence or speaking over herself.
"""

import threading
import time


class ProgressCommunicator:
    def __init__(self, voice_manager):
        self.voice = voice_manager
        self._lock = threading.Lock()
        self._last_msg = ""
        self._last_time = 0.0

    def announce(self, message: str, force: bool = False) -> bool:
        clean = " ".join((message or "").strip().split())
        if not clean:
            return False
        now = time.monotonic()
        with self._lock:
            if not force:
                if clean.lower() == self._last_msg.lower():
                    return False
                if (now - self._last_time) < 2.0 and self.voice.player.is_playing():
                    return False
            self._last_msg = clean
            self._last_time = now

        self.voice.speak_async(clean)
        return True

    def reset(self) -> None:
        with self._lock:
            self._last_msg = ""
            self._last_time = 0.0
