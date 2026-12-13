"""
voice/speech_recognition_engine.py
Converts WAV audio bytes to text using:
1. Google Web Speech (SpeechRecognition)
2. Optional local faster-whisper (CPU int8) if installed & cached (never forces huge auto-downloads).
"""

import io
import os
import tempfile


class SpeechRecognitionEngine:
    def __init__(self, logger=None):
        self.logger = logger
        self._fw_model = None
        self._fw_model_name = None

    def _transcribe_faster_whisper(
        self,
        wav_bytes: bytes,
        model_size: str = "tiny",
        allow_download: bool = False,
    ) -> str:
        from faster_whisper import WhisperModel

        if self._fw_model is None or self._fw_model_name != model_size:
            self._fw_model = WhisperModel(
                model_size,
                device="cpu",
                compute_type="int8",
                local_files_only=not allow_download,
            )
            self._fw_model_name = model_size

        tmp_path = ""
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                tmp.write(wav_bytes)
                tmp_path = tmp.name
            segments, _info = self._fw_model.transcribe(tmp_path, beam_size=1)
            return " ".join(seg.text.strip() for seg in segments).strip()
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except Exception:
                    pass

    def _transcribe_google(self, wav_bytes: bytes, language: str = "en-IN") -> str:
        import speech_recognition as sr

        recognizer = sr.Recognizer()
        with sr.AudioFile(io.BytesIO(wav_bytes)) as source:
            audio = recognizer.record(source)
        try:
            return recognizer.recognize_google(audio, language=language).strip()
        except sr.UnknownValueError:
            return ""

    def transcribe(
        self,
        wav_bytes: bytes,
        language: str = "en-IN",
        provider: str = "auto",
        fw_model: str = "tiny",
        fw_allow_download: bool = False,
    ) -> str:
        prov = (provider or "auto").lower()

        if prov == "faster_whisper":
            try:
                return self._transcribe_faster_whisper(
                    wav_bytes, model_size=fw_model, allow_download=fw_allow_download
                )
            except Exception as exc:
                if self.logger:
                    self.logger.warning(f"faster-whisper error: {exc}")
                return ""

        try:
            text = self._transcribe_google(wav_bytes, language=language)
            if text:
                return text
        except Exception as exc:
            if self.logger:
                self.logger.warning(f"Google STT error: {exc}")
            if prov == "auto":
                try:
                    return self._transcribe_faster_whisper(
                        wav_bytes, model_size=fw_model, allow_download=fw_allow_download
                    )
                except Exception:
                    pass
        return ""
