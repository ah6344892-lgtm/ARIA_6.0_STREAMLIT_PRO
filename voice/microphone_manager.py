"""
voice/microphone_manager.py
Background microphone listener using sounddevice + RMS VAD & silence detection.
Supports immediate stop when Microphone is turned OFF and barge-in detection.
"""

import io
import threading
import wave
from typing import Callable, Dict, List, Optional


class MicrophoneManager:
    def __init__(self, logger=None):
        self.logger = logger
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._device_index: Optional[int] = None
        self._sample_rate = 16000
        self._vad_threshold = 0.015
        self._barge_in_threshold = 0.045
        self._silence_limit_sec = 1.1
        self._is_agent_speaking_fn: Callable[[], bool] = lambda: False

    def set_agent_speaking_check(self, fn: Callable[[], bool]) -> None:
        self._is_agent_speaking_fn = fn

    def set_device(self, device_index: Optional[int]) -> None:
        self._device_index = device_index

    def list_input_devices(self) -> List[Dict]:
        import sounddevice as sd
        devices = sd.query_devices()
        out = []
        for idx, dev in enumerate(devices):
            if dev.get("max_input_channels", 0) > 0:
                out.append({"index": idx, "name": dev["name"]})
        return out

    def start(self, on_utterance: Callable[[bytes, int], None], on_barge_in: Optional[Callable[[], None]] = None) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(
            target=self._listen_loop,
            args=(on_utterance, on_barge_in),
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._running = False

    def is_running(self) -> bool:
        return self._running

    def _listen_loop(self, on_utterance: Callable[[bytes, int], None], on_barge_in: Optional[Callable[[], None]]) -> None:
        try:
            import numpy as np
            import sounddevice as sd
        except Exception as exc:
            if self.logger:
                self.logger.error(f"Microphone dependencies unavailable: {exc}")
            self._running = False
            return

        chunk_dur = 0.1
        chunk_samples = int(self._sample_rate * chunk_dur)
        max_silence_chunks = int(self._silence_limit_sec / chunk_dur)

        recorded_chunks = []
        speaking = False
        silence_chunks = 0

        try:
            with sd.InputStream(
                samplerate=self._sample_rate,
                channels=1,
                dtype="int16",
                blocksize=chunk_samples,
                device=self._device_index,
            ) as stream:
                while self._running:
                    data, _overflow = stream.read(chunk_samples)
                    if not self._running:
                        break

                    float_data = data.astype("float32") / 32768.0
                    rms = float(np.sqrt(np.mean(float_data ** 2)))

                    agent_speaking = self._is_agent_speaking_fn()
                    threshold = self._barge_in_threshold if agent_speaking else self._vad_threshold

                    if rms > threshold:
                        if agent_speaking and on_barge_in:
                            on_barge_in()
                        speaking = True
                        silence_chunks = 0
                        recorded_chunks.append(data.copy())
                    elif speaking:
                        recorded_chunks.append(data.copy())
                        silence_chunks += 1
                        if silence_chunks >= max_silence_chunks:
                            pcm = np.concatenate(recorded_chunks, axis=0)
                            wav_bytes = self._pcm_to_wav(pcm.tobytes(), self._sample_rate)
                            recorded_chunks.clear()
                            speaking = False
                            silence_chunks = 0
                            if len(pcm) > self._sample_rate * 0.35:
                                on_utterance(wav_bytes, self._sample_rate)
        except Exception as exc:
            if self.logger:
                self.logger.error(f"Microphone stream error: {exc}")
            self._running = False

    @staticmethod
    def _pcm_to_wav(pcm_bytes: bytes, sample_rate: int) -> bytes:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm_bytes)
        return buf.getvalue()
