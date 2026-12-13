"""
voice/voice_manager.py
ARIA 6.0 Pro Voice System (with Mark-LVIII Voice Architecture):
- Native Gemini Live Voices (Charon, Fenrir, Puck, Kore, Aoede) + Edge-TTS / ElevenLabs / Kokoro / Piper / SAPI
- Self-Echo Guard (drops ARIA's own spoken tail without muting Boss)
- Language-Following Voice (auto Urdu/Roman-Urdu vs English voice switching)
- Silent <think> stripping
- Dual Wake Word ("aria,jarvis") + Continuous Mode + Push-to-Talk (Ctrl+Space)
- Audio Device Picker & Live Microphone Test Meter
"""

import os
import re
import shutil
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple

from utils.subprocess_utils import run_safe_command
from video_studio.ffmpeg_locator import find_ffmpeg_binary
from voice.audio_player import AudioPlayer
from voice.microphone_manager import MicrophoneManager
from voice.speech_recognition_engine import SpeechRecognitionEngine
from voice.text_to_speech import detect_spoken_language, strip_reasoning_tags, synthesize_speech
from voice.wake_word import extract_wake_command


class VoiceManager:
    def __init__(self, settings_manager, logger=None):
        self.settings = settings_manager
        self.logger = logger
        self.player = AudioPlayer(logger=logger)
        self.mic = MicrophoneManager(logger=logger)
        self.stt = SpeechRecognitionEngine(logger=logger)

        self.mic.set_agent_speaking_check(self.player.is_playing)

        self._on_command_cb: Optional[Callable[[str], None]] = None
        self._on_status_cb: Optional[Callable[[str], None]] = None
        self._last_cmd_norm = ""
        self._last_cmd_ts = 0.0

        # Mark-LVIII Self-Echo Guard & Push-to-Talk state
        self._last_spoken_text = ""
        self._last_spoken_ts = 0.0
        self._ptt_active = False
        self._follow_up_until = 0.0

        self.player.set_state_callback(self._handle_player_state)

    def set_callbacks(self, on_command: Callable[[str], None], on_status: Callable[[str], None]) -> None:
        self._on_command_cb = on_command
        self._on_status_cb = on_status

    def _emit_status(self, status: str) -> None:
        if self._on_status_cb:
            try:
                self._on_status_cb(status)
            except Exception:
                pass

    def _handle_player_state(self, playing: bool) -> None:
        if playing:
            self._emit_status("Speaking")
        else:
            if bool(self.settings.get("follow_up_window_enabled", True)):
                self._follow_up_until = time.monotonic() + float(self.settings.get("follow_up_window_sec", 8.0))
            if self.settings.get("microphone_enabled", True) and self.mic.is_running():
                self._emit_status("Listening")
            else:
                self._emit_status("Microphone OFF")

    def start_listening(self) -> None:
        if not self.settings.get("microphone_enabled", True):
            self._emit_status("Microphone OFF")
            return
        self.mic.set_device(self.settings.get("mic_device_index"))
        self.mic.start(on_utterance=self._on_utterance, on_barge_in=self._on_barge_in)
        self._emit_status("Listening")

    def stop_listening(self) -> None:
        self.mic.stop()
        self._emit_status("Microphone OFF")

    def set_microphone_enabled(self, enabled: bool) -> None:
        self.settings.set("microphone_enabled", bool(enabled))
        if enabled:
            self.start_listening()
        else:
            self.stop_listening()

    def set_voice_output_enabled(self, enabled: bool) -> None:
        self.settings.set("voice_output_enabled", bool(enabled))
        if not enabled:
            self.stop_speaking()

    def stop_speaking(self) -> None:
        self.player.stop()

    def ptt_press(self) -> None:
        """Push-to-Talk pressed (Ctrl+Space): opens mic gate immediately."""
        self._ptt_active = True
        if not self.mic.is_running():
            self.settings.set("microphone_enabled", True)
            self.start_listening()
        self._emit_status("PTT Listening")

    def ptt_release(self) -> None:
        self._ptt_active = False
        self._follow_up_until = 0.0
        self._emit_status("Listening" if self.mic.is_running() else "Microphone OFF")

    def list_audio_devices(self) -> Dict[str, List[Dict]]:
        inputs: List[Dict] = []
        outputs: List[Dict] = []
        try:
            import sounddevice as sd  # type: ignore
            for idx, dev in enumerate(sd.query_devices()):
                name = str(dev.get("name", f"Device {idx}"))
                if dev.get("max_input_channels", 0) > 0:
                    inputs.append({"index": idx, "name": name})
                if dev.get("max_output_channels", 0) > 0:
                    outputs.append({"index": idx, "name": name})
        except Exception:
            pass
        return {"inputs": inputs, "outputs": outputs}

    def test_microphone_level(self, duration_sec: float = 1.0) -> Dict:
        """Records a short sample and returns RMS & peak dB to verify mic works."""
        try:
            import numpy as np
            import sounddevice as sd  # type: ignore

            sr = 16000
            frames = max(1600, int(sr * duration_sec))
            rec = sd.rec(frames, samplerate=sr, channels=1, dtype="float32", device=self.settings.get("mic_device_index"))
            sd.wait()
            rms = float(np.sqrt(np.mean(rec ** 2)))
            peak = float(np.max(np.abs(rec)))
            return {"ok": True, "rms": round(rms, 5), "peak": round(peak, 4), "heard_audio": peak > 0.01}
        except Exception as exc:
            return {"ok": False, "rms": 0.0, "peak": 0.0, "error": str(exc)}

    def is_self_echo(self, transcript: str) -> bool:
        """Mark-LVIII Self-Echo Guard: drops ARIA's own spoken tail within 3.5s."""
        if not bool(self.settings.get("self_echo_guard", True)):
            return False
        if not self._last_spoken_text or (time.monotonic() - self._last_spoken_ts) > 3.5:
            return False
        heard_words = set(re.findall(r"[a-zA-Z0-9]+", (transcript or "").lower()))
        spoken_words = set(re.findall(r"[a-zA-Z0-9]+", self._last_spoken_text.lower()))
        if not heard_words or not spoken_words:
            return False
        overlap = len(heard_words & spoken_words) / float(len(heard_words))
        return overlap >= 0.65

    def _on_barge_in(self) -> None:
        if self.player.is_playing():
            self.player.stop()
            self._emit_status("Interrupted")

    def _on_utterance(self, wav_bytes: bytes, _rate: int) -> None:
        if not self.settings.get("microphone_enabled", True):
            return
        if bool(self.settings.get("push_to_talk_mode", False)) and not self._ptt_active:
            return
        self._emit_status("Processing")
        transcript = self.stt.transcribe(
            wav_bytes,
            provider=str(self.settings.get("speech_provider", "auto")),
            fw_model=str(self.settings.get("faster_whisper_model", "tiny")),
            fw_allow_download=bool(self.settings.get("faster_whisper_allow_download", False)),
        )
        if not transcript:
            self._emit_status("Listening" if self.mic.is_running() else "Microphone OFF")
            return

        if self.is_self_echo(transcript):
            if self.logger:
                self.logger.info(f"Self-Echo Guard dropped echo: {transcript[:60]}")
            self._emit_status("Listening" if self.mic.is_running() else "Microphone OFF")
            return

        low = transcript.lower()
        if any(p in low for p in ("stop speaking", "chup ho jao", "quiet aria", "bas karo")):
            self.stop_speaking()
            return

        in_follow_up = (
            bool(self.settings.get("follow_up_window_enabled", True))
            and time.monotonic() <= self._follow_up_until
        )
        wake_req = (
            bool(self.settings.get("wake_word_enabled", True))
            and not bool(self.settings.get("continuous_conversation", False))
            and not self._ptt_active
            and not in_follow_up
        )
        accepted, cmd = extract_wake_command(
            transcript,
            wake_word=self.settings.get("wake_word", "aria,jarvis"),
            wake_required=wake_req,
        )
        if not accepted:
            self._emit_status("Listening")
            return

        norm = " ".join(cmd.lower().split())
        now = time.monotonic()
        if norm == self._last_cmd_norm and (now - self._last_cmd_ts) < 3.0:
            return
        self._last_cmd_norm = norm
        self._last_cmd_ts = now
        if bool(self.settings.get("follow_up_window_enabled", True)):
            self._follow_up_until = now + float(self.settings.get("follow_up_window_sec", 8.0))
        self._emit_status("Wake word detected")
        if self._on_command_cb:
            self._on_command_cb(cmd)

    def synthesize_to_file(
        self,
        text: str,
        out_path: str,
        language: str = "auto",
        voice_override: Optional[str] = None,
    ) -> Tuple[bool, str]:
        """Synthesizes speech to `out_path` (auto-converting mp3 -> wav via FFmpeg if needed)."""
        clean_text = strip_reasoning_tags(text)
        if not clean_text:
            return False, "Empty text"
        tmp_path = ""
        try:
            cfg = self.settings.get_all() if self.settings else {}
            eff_lang = detect_spoken_language(clean_text) if language in ("", "auto") else language
            tmp_path, provider = synthesize_speech(
                clean_text,
                cfg,
                language=eff_lang,
                voice_override=voice_override,
            )
            os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
            ext_in = os.path.splitext(tmp_path)[1].lower()
            ext_out = os.path.splitext(out_path)[1].lower()
            if ext_in == ext_out:
                shutil.copyfile(tmp_path, out_path)
                return True, provider

            ffmpeg_bin = find_ffmpeg_binary()
            if ffmpeg_bin:
                res = run_safe_command(
                    [ffmpeg_bin, "-y", "-i", tmp_path, "-ar", "24000", "-ac", "1", out_path],
                    timeout=45.0,
                )
                if res.ok and os.path.exists(out_path) and os.path.getsize(out_path) > 128:
                    return True, provider

            shutil.copyfile(tmp_path, out_path)
            return True, provider
        except Exception as exc:
            if self.logger:
                self.logger.warning(f"synthesize_to_file failed: {exc}")
            return False, str(exc)
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    def speak_async(self, text: str) -> None:
        if not self.settings.get("voice_output_enabled", True):
            return
        clean = strip_reasoning_tags(text)
        if not clean:
            return
        threading.Thread(target=self._speak_worker, args=(clean,), daemon=True).start()

    def _speak_worker(self, text: str) -> None:
        try:
            cfg = self.settings.get_all()
            lang = detect_spoken_language(text)
            voice_pref = str(cfg.get("assistant_voice") or cfg.get("video_tts_voice") or "auto")
            audio_path, provider = synthesize_speech(
                text,
                cfg,
                language=lang,
                voice_override=voice_pref,
            )
            self._last_spoken_text = text
            self._last_spoken_ts = time.monotonic()
            if self.logger:
                self.logger.info(f"TTS synthesized via {provider} (lang={lang})")
            self.player.enqueue(
                audio_path,
                volume=float(self.settings.get("voice_volume", 0.9)),
                speed=float(self.settings.get("voice_speed", 1.0)),
                delete_after=True,
            )
        except Exception as exc:
            if self.logger:
                self.logger.error(f"TTS error: {exc}")
