"""
voice/audio_player.py
Windows-native MP3/WAV player using winmm.dll MCI (no pygame/C++ build needed)
with volume, speed, playback queue, and immediate stop() for barge-in & Emergency Stop.
"""

import ctypes
import os
import platform
import queue
import threading
import time
from typing import Callable, Optional


class AudioPlayer:
    def __init__(self, logger=None):
        self.logger = logger
        self._queue: queue.Queue = queue.Queue()
        self._stop_event = threading.Event()
        self._is_playing = False
        self._lock = threading.Lock()
        self._on_state_change: Optional[Callable[[bool], None]] = None
        self._worker = threading.Thread(target=self._loop, daemon=True)
        self._worker.start()

    def set_state_callback(self, cb: Callable[[bool], None]) -> None:
        self._on_state_change = cb

    def is_playing(self) -> bool:
        return self._is_playing

    def enqueue(self, file_path: str, volume: float = 0.9, speed: float = 1.0, delete_after: bool = True) -> None:
        self._queue.put((file_path, float(volume), float(speed), delete_after))

    def stop(self) -> None:
        self._stop_event.set()
        while not self._queue.empty():
            try:
                path, _v, _s, del_after = self._queue.get_nowait()
                if del_after and os.path.exists(path):
                    try:
                        os.remove(path)
                    except OSError:
                        pass
            except queue.Empty:
                break
        if platform.system() == "Windows":
            try:
                ctypes.windll.winmm.mciSendStringW("stop aria_tts", None, 0, None)
                ctypes.windll.winmm.mciSendStringW("close aria_tts", None, 0, None)
            except Exception:
                pass
        self._set_playing(False)

    def _set_playing(self, state: bool) -> None:
        self._is_playing = state
        if self._on_state_change:
            try:
                self._on_state_change(state)
            except Exception:
                pass

    def _loop(self) -> None:
        while True:
            path, volume, speed, del_after = self._queue.get()
            self._stop_event.clear()
            try:
                self._set_playing(True)
                self._play_file(path, volume, speed)
            except Exception as exc:
                if self.logger:
                    self.logger.error(f"Audio playback error: {exc}")
            finally:
                self._set_playing(False)
                if del_after and os.path.exists(path):
                    try:
                        os.remove(path)
                    except OSError:
                        pass

    def _play_file(self, path: str, volume: float, speed: float) -> None:
        if platform.system() != "Windows":
            return
        winmm = ctypes.windll.winmm
        winmm.mciSendStringW("close aria_tts", None, 0, None)
        winmm.mciSendStringW(f'open "{path}" type mpegvideo alias aria_tts', None, 0, None)

        vol_val = max(0, min(1000, int(volume * 1000)))
        winmm.mciSendStringW(f"setaudio aria_tts volume to {vol_val}", None, 0, None)

        spd_val = max(500, min(2000, int(speed * 1000)))
        winmm.mciSendStringW(f"set aria_tts speed {spd_val}", None, 0, None)

        winmm.mciSendStringW("play aria_tts", None, 0, None)
        status_buf = ctypes.create_unicode_buffer(64)
        while not self._stop_event.is_set():
            winmm.mciSendStringW("status aria_tts mode", status_buf, 64, None)
            if status_buf.value.strip().lower() != "playing":
                break
            time.sleep(0.05)

        winmm.mciSendStringW("stop aria_tts", None, 0, None)
        winmm.mciSendStringW("close aria_tts", None, 0, None)
