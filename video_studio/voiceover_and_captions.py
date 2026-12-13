"""
video_studio/voiceover_and_captions.py
Per-scene real TTS voiceover synthesis (ElevenLabs -> Edge-TTS -> Piper -> Windows SAPI),
warm ambient background music bed mixing, and frame-accurate SRT + styled ASS captions.
"""

import math
import os
import re
import shutil
import struct
import wave
from typing import Dict, List, Optional, Tuple

from utils.subprocess_utils import run_safe_command
from video_studio.ffmpeg_locator import find_ffmpeg_binary


def _format_srt_time(seconds: float) -> str:
    ms = int(round((seconds - int(seconds)) * 1000))
    total_s = int(seconds)
    h = total_s // 3600
    m = (total_s % 3600) // 60
    s = total_s % 60
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _format_ass_time(seconds: float) -> str:
    cs = int(round((seconds - int(seconds)) * 100))
    total_s = int(seconds)
    if cs >= 100:
        cs -= 100
        total_s += 1
    h = total_s // 3600
    m = (total_s % 3600) // 60
    s = total_s % 60
    return f"{h:d}:{m:02d}:{s:02d}.{cs:02d}"


def _chunk_caption_text(text: str, max_words: int = 8) -> List[str]:
    words = (text or "").strip().split()
    if not words:
        return []
    chunks: List[str] = []
    for i in range(0, len(words), max_words):
        chunks.append(" ".join(words[i : i + max_words]))
    return chunks


def generate_srt_file(scenes: List[Dict], srt_path: str) -> str:
    os.makedirs(os.path.dirname(srt_path) or ".", exist_ok=True)
    cursor = 0.0
    idx_counter = 1
    lines: List[str] = []
    for sc in scenes:
        dur = max(1.0, float(sc.get("duration_sec", 5.0)))
        text = str(sc.get("caption") or sc.get("narration") or "").strip()
        chunks = _chunk_caption_text(text, max_words=9) or [text]
        chunk_dur = dur / max(1, len(chunks))
        for j, chunk in enumerate(chunks):
            st = cursor + j * chunk_dur
            en = cursor + (j + 1) * chunk_dur
            lines.append(f"{idx_counter}\n{_format_srt_time(st)} --> {_format_srt_time(en)}\n{chunk}\n")
            idx_counter += 1
        cursor += dur
    with open(srt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return srt_path


def _highlight_viral_keywords(chunk: str, emphasis_words: Optional[List[str]] = None) -> str:
    """Applies mixed-typography inline ASS styling ({\\rEmph}...{\\rDefault}) to key words."""
    emph_set = {str(w).strip(" .,!?:;\"'").lower() for w in (emphasis_words or []) if str(w).strip()}
    # Remove any accidental bad chars
    safe_chunk = chunk.replace("{", "(").replace("}", ")").replace("\n", " ")
    tokens = safe_chunk.split()
    out_tokens: List[str] = []
    highlighted = 0
    for tok in tokens:
        clean_tok = re.sub(r"[^A-Za-z0-9]", "", tok).lower()
        is_num = bool(re.search(r"\d", tok))
        is_emph = (clean_tok in emph_set) or is_num or (len(clean_tok) >= 6 and highlighted == 0 and tok == tokens[-1])
        if is_emph and highlighted < 2:
            out_tokens.append(f"{{\\rEmph}} {tok} {{\\rDefault}}")
            highlighted += 1
        else:
            out_tokens.append(tok)
    return " ".join(out_tokens).replace("  ", " ").strip()


def generate_ass_file(
    scenes: List[Dict],
    ass_path: str,
    resolution: Tuple[int, int] = (1920, 1080),
    caption_style: str = "auto",
    dynamic_theme: Optional[Dict] = None,
) -> str:
    """
    Generates styled ASS subtitles.
    In viral/portrait mode, uses two-tier mixed-typography captions:
    - Default: Bold white sans-serif on dark translucent box
    - Emph: Electric orange (#FF6B00) bold serif on off-white/light-gray box
    """
    os.makedirs(os.path.dirname(ass_path) or ".", exist_ok=True)
    w, h = resolution
    is_viral = caption_style == "viral" or (caption_style == "auto" and h > w)
    font_size = max(34, int(h * 0.044)) if w >= h else max(42, int(h * 0.032))
    emph_size = max(36, int(font_size * 1.06))
    margin_v = int(h * 0.08) if w >= h else int(h * 0.13)
    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {w}\n"
        f"PlayResY: {h}\n"
        "WrapStyle: 2\n"
        "ScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,Segoe UI,{font_size},{(dynamic_theme or {}).get('ass_primary', '&H00FFFFFF')},{(dynamic_theme or {}).get('ass_emph', '&H00006BFF')},&H000A0B0E,{(dynamic_theme or {}).get('ass_box', '&HC80A0B0E')},"
        f"-1,0,0,0,100,100,0.4,0,3,8,0,2,60,60,{margin_v},1\n"
        f"Style: Emph,Georgia,{emph_size},{(dynamic_theme or {}).get('ass_emph', '&H00006BFF')},{(dynamic_theme or {}).get('ass_primary', '&H00FFFFFF')},{(dynamic_theme or {}).get('ass_emph_box', '&H00F2F4F8')},{(dynamic_theme or {}).get('ass_emph_box', '&H00F2F4F8')},"
        f"-1,0,0,0,100,100,0.3,0,3,8,0,2,60,60,{margin_v},1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    events: List[str] = []
    cursor = 0.0
    max_words = 4 if is_viral else 8
    for sc in scenes:
        dur = max(1.0, float(sc.get("duration_sec", 5.0)))
        text = str(sc.get("caption") or sc.get("narration") or "").strip()
        emph_words = sc.get("emphasis_words") or sc.get("keywords") or []
        chunks = _chunk_caption_text(text, max_words=max_words) or [text]
        chunk_dur = dur / max(1, len(chunks))
        for j, chunk in enumerate(chunks):
            st = cursor + j * chunk_dur
            en = max(st + 0.28, cursor + (j + 1) * chunk_dur - 0.04)
            if is_viral:
                styled_txt = _highlight_viral_keywords(chunk, emph_words)
            else:
                styled_txt = chunk.replace("{", "(").replace("}", ")").replace("\n", " ")
            events.append(f"Dialogue: 0,{_format_ass_time(st)},{_format_ass_time(en)},Default,,0,0,0,,{styled_txt}")
        cursor += dur

    with open(ass_path, "w", encoding="utf-8") as f:
        f.write(header + "\n".join(events) + "\n")
    return ass_path


def generate_silent_or_soft_wav(wav_path: str, duration_sec: float, sample_rate: int = 24000) -> str:
    os.makedirs(os.path.dirname(wav_path) or ".", exist_ok=True)
    n_frames = max(1, int(duration_sec * sample_rate))
    with wave.open(wav_path, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack("<h", 0) * n_frames)
    return wav_path


def generate_ambient_music_wav(wav_path: str, duration_sec: float, sample_rate: int = 24000, style: str = "ambient", dynamic_theme: Optional[Dict] = None) -> str:
    """
    Code-synthesized cinematic electronic music bed (NumPy DSP):
    Warm sub-bass pulse + lush detuned chord pad + arpeggiator + soft 120 BPM beat.
    """
    import numpy as np

    os.makedirs(os.path.dirname(wav_path) or ".", exist_ok=True)
    n_samples = max(1, int(duration_sec * sample_rate))
    t = np.arange(n_samples, dtype=np.float32) / float(sample_rate)

    if dynamic_theme and dynamic_theme.get("root_hz"):
        r = float(dynamic_theme.get("root_hz", 110.0))
        chords = [
            (r, r * 1.189, r * 1.498, r * 2.0),
            (r * 0.794, r, r * 1.189, r * 1.587),
            (r * 0.891, r * 1.059, r * 1.335, r * 1.782),
            (r * 0.749, r, r * 1.335, r * 1.498),
        ]
    elif style == "viral":
        chords = [
            (110.00, 130.81, 164.81, 220.00),
            (87.31, 103.83, 130.81, 174.61),
            (98.00, 116.54, 146.83, 196.00),
            (82.41, 110.00, 146.83, 164.81),
        ]
    else:
        chords = [
            (130.81, 164.81, 196.00, 246.94),
            (110.00, 130.81, 164.81, 196.00),
            (87.31, 130.81, 174.61, 220.00),
            (98.00, 146.83, 196.00, 246.94),
        ]
    chord_sec = 4.0
    chord_idx = (t // chord_sec).astype(np.int32) % len(chords)
    local_pos = (t % chord_sec) / chord_sec
    chord_env = np.sin(np.pi * local_pos) ** 0.35

    pad = np.zeros(n_samples, dtype=np.float32)
    bass = np.zeros(n_samples, dtype=np.float32)
    arp = np.zeros(n_samples, dtype=np.float32)

    bpm = float((dynamic_theme or {}).get("bpm", 120.0))
    bpm = max(84.0, min(145.0, bpm))
    beat_sec = 60.0 / bpm
    eighth_sec = beat_sec * 0.5
    arp_step = (t // eighth_sec).astype(np.int32) % 4
    arp_env = np.exp(-((t % eighth_sec) / max(0.05, eighth_sec * 0.44)))

    for ci, freqs in enumerate(chords):
        mask = (chord_idx == ci)
        if not np.any(mask):
            continue
        tm = t[mask]
        p_val = np.zeros_like(tm)
        for f in freqs:
            p_val += np.sin(2.0 * np.pi * f * tm) * 0.16
            p_val += np.sin(2.0 * np.pi * (f * 1.003) * tm) * 0.08  # warm chorus detune
        pad[mask] = p_val
        # Sub-bass root pulse (octave below root)
        f_root = freqs[0] * 0.5
        bass[mask] = np.sin(2.0 * np.pi * f_root * tm) * 0.30
        # Arpeggio shimmer
        f_arp = np.array(freqs, dtype=np.float32)[arp_step[mask]] * 2.0
        arp[mask] = np.sin(2.0 * np.pi * f_arp * tm) * 0.11 * arp_env[mask]

    # Soft dynamic-BPM kick pulse
    beat_t = t % beat_sec
    kick = np.sin(2.0 * np.pi * (55.0 + 95.0 * np.exp(-beat_t * 28.0)) * beat_t) * np.exp(-beat_t * 14.0) * 0.28

    lfo = 0.88 + 0.12 * np.sin(2.0 * np.pi * 0.25 * t)
    mix = (pad * chord_env * lfo) + bass + arp + kick

    fade_n = min(n_samples // 4, int(1.2 * sample_rate))
    if fade_n > 0:
        env = np.ones(n_samples, dtype=np.float32)
        env[:fade_n] = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
        env[-fade_n:] = np.linspace(1.0, 0.0, fade_n, dtype=np.float32)
        mix *= env

    pcm = np.clip(mix * 11000.0, -32767, 32767).astype(np.int16)
    with wave.open(wav_path, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return wav_path


def generate_sfx_wav(
    wav_path: str,
    sfx_type: str = "whoosh",
    duration_sec: float = 0.42,
    sample_rate: int = 24000,
) -> str:
    """Synthesizes crisp procedural SFX in NumPy: whoosh, pop, impact, alert, riser."""
    import numpy as np

    if sfx_type == "whoosh":
        return generate_transition_sfx_wav(wav_path, duration_sec=duration_sec, sample_rate=sample_rate)

    os.makedirs(os.path.dirname(wav_path) or ".", exist_ok=True)
    n = max(1, int(duration_sec * sample_rate))
    t = np.linspace(0.0, duration_sec, n, dtype=np.float32)
    norm_t = t / max(0.01, duration_sec)

    if sfx_type == "pop":
        freq = 320.0 + 540.0 * np.exp(-norm_t * 10.0)
        sig = np.sin(2.0 * np.pi * freq * t) * np.exp(-norm_t * 14.0) * 0.7
    elif sfx_type == "impact":
        sub = np.sin(2.0 * np.pi * (110.0 - 70.0 * norm_t) * t) * np.exp(-norm_t * 5.5)
        click = np.sin(2.0 * np.pi * 620.0 * t) * np.exp(-norm_t * 32.0) * 0.3
        sig = sub * 0.8 + click
    elif sfx_type == "alert":
        tone1 = np.sin(2.0 * np.pi * 240.0 * t)
        tone2 = np.sin(2.0 * np.pi * 185.0 * t)
        sig = (tone1 * 0.5 + tone2 * 0.5) * np.exp(-norm_t * 7.0) * 0.6
    else:  # riser
        rng = np.random.default_rng(11)
        noise = np.convolve(rng.uniform(-1.0, 1.0, n).astype(np.float32), np.ones(7, dtype=np.float32) / 7.0, mode="same")
        sweep = np.sin(2.0 * np.pi * (120.0 + 480.0 * (norm_t ** 2)) * t) * 0.45
        sig = (noise * 0.35 + sweep) * (norm_t ** 1.4)

    pcm = np.clip(sig * 13000.0, -32767, 32767).astype(np.int16)
    with wave.open(wav_path, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return wav_path


def generate_transition_sfx_wav(wav_path: str, duration_sec: float = 0.45, sample_rate: int = 24000) -> str:
    """Synthesizes a crisp procedural whoosh + sub-drop transition SFX in NumPy."""
    import numpy as np

    os.makedirs(os.path.dirname(wav_path) or ".", exist_ok=True)
    n = max(1, int(duration_sec * sample_rate))
    t = np.linspace(0.0, duration_sec, n, dtype=np.float32)
    rng = np.random.default_rng(7)
    noise = rng.uniform(-1.0, 1.0, n).astype(np.float32)
    # Simple moving-average lowpass sweep for smooth air whoosh
    kernel = np.ones(9, dtype=np.float32) / 9.0
    smooth_noise = np.convolve(noise, kernel, mode="same")
    env = np.maximum(0.0, np.sin(np.pi * (t / max(0.01, duration_sec)))) ** 1.6
    sub_sweep = np.sin(2.0 * np.pi * (140.0 - 95.0 * (t / max(0.01, duration_sec))) * t) * 0.35
    sig = (smooth_noise * 0.45 + sub_sweep) * env
    pcm = np.clip(sig * 12000.0, -32767, 32767).astype(np.int16)
    with wave.open(wav_path, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return wav_path


def extract_audio_envelope(wav_path: str, fps: int = 24, total_duration: float = 10.0) -> List[float]:
    """Extracts normalized per-frame RMS energy [0.0..1.0] from WAV for audio-reactive visuals."""
    import numpy as np

    n_frames = max(1, int(round(total_duration * fps)))
    default_env = [0.45 + 0.35 * abs(math.sin(i * 0.25)) for i in range(n_frames)]
    if not wav_path or not os.path.exists(wav_path):
        return default_env
    try:
        with wave.open(wav_path, "rb") as wf:
            rate = wf.getframerate() or 24000
            raw = wf.readframes(wf.getnframes())
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if len(samples) == 0:
            return default_env
        step = max(1, int(rate / max(1, fps)))
        env: List[float] = []
        for f_idx in range(n_frames):
            s0 = f_idx * step
            s1 = min(len(samples), s0 + step)
            if s0 >= len(samples):
                env.append(0.15)
            else:
                rms = float(np.sqrt(np.mean(samples[s0:s1] ** 2)))
                env.append(min(1.0, rms * 3.8))
        return env
    except Exception:
        return default_env


def _probe_audio_duration(audio_path: str) -> float:
    if not audio_path or not os.path.exists(audio_path):
        return 0.0
    if audio_path.lower().endswith(".wav"):
        try:
            with wave.open(audio_path, "rb") as wf:
                frames = wf.getnframes()
                rate = wf.getframerate() or 24000
                return round(frames / float(rate), 2)
        except Exception:
            pass
    ffmpeg_bin = find_ffmpeg_binary()
    if ffmpeg_bin:
        res = run_safe_command([ffmpeg_bin, "-i", audio_path], timeout=15.0)
        txt = (res.stderr or "") + (res.stdout or "")
        m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", txt)
        if m:
            return round(int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3)), 2)
    return 0.0


def _synthesize_scene_segment(
    text: str,
    seg_wav: str,
    voice_manager=None,
    settings: Optional[Dict] = None,
    language: str = "en",
    voice_override: Optional[str] = None,
    locked_profile: Optional[Dict[str, str]] = None,
) -> Tuple[bool, str]:
    try:
        from voice.text_to_speech import resolve_locked_video_voice, synthesize_locked_video_segment

        prof = locked_profile or resolve_locked_video_voice(
            voice_override=voice_override,
            language=language,
            settings=settings,
        )
        tmp_audio, prov = synthesize_locked_video_segment(
            text,
            locked_profile=prof,
            settings=settings or {},
        )
        ffmpeg_bin = find_ffmpeg_binary()
        if ffmpeg_bin and not tmp_audio.lower().endswith(".wav"):
            res = run_safe_command(
                [ffmpeg_bin, "-y", "-i", tmp_audio, "-ar", "24000", "-ac", "1", seg_wav],
                timeout=30.0,
            )
            try:
                os.remove(tmp_audio)
            except OSError:
                pass
            if res.ok and os.path.exists(seg_wav) and os.path.getsize(seg_wav) > 256:
                return True, prov
        else:
            shutil.move(tmp_audio, seg_wav)
            return True, prov
    except Exception:
        pass
    return False, "fallback_silent"


def generate_narration_audio(
    scenes: List[Dict],
    out_audio_path: str,
    voice_manager=None,
    settings: Optional[Dict] = None,
    language: str = "en",
    voice_override: Optional[str] = None,
    include_music: bool = True,
    theme_name: str = "auto",
    dynamic_theme: Optional[Dict] = None,
) -> Dict:
    os.makedirs(os.path.dirname(out_audio_path) or ".", exist_ok=True)
    work_dir = os.path.join(os.path.dirname(out_audio_path) or ".", "audio_tmp")
    os.makedirs(work_dir, exist_ok=True)
    ffmpeg_bin = find_ffmpeg_binary()

    from concurrent.futures import ThreadPoolExecutor
    from voice.text_to_speech import resolve_locked_video_voice

    locked_profile = resolve_locked_video_voice(
        voice_override=voice_override,
        language=language,
        settings=settings,
    )

    def _synth_one(item):
        idx, sc = item
        narr = str(sc.get("narration") or sc.get("caption") or "").strip()
        target_dur = max(2.5, float(sc.get("duration_sec", 5.0)))
        seg_wav = os.path.join(work_dir, f"seg_{idx:03d}.wav")

        ok_tts, prov = _synthesize_scene_segment(
            narr,
            seg_wav,
            voice_manager=voice_manager,
            settings=settings,
            language=language,
            voice_override=voice_override,
            locked_profile=locked_profile,
        )
        if ok_tts:
            try:
                from voice.text_to_speech import compress_wav_silence
                compress_wav_silence(seg_wav, max_silence_ms=420)
            except Exception:
                pass
            if ffmpeg_bin:
                trimmed_wav = os.path.join(work_dir, f"seg_trim_{idx:03d}.wav")
                res_trim = run_safe_command(
                    [
                        ffmpeg_bin, "-y", "-i", seg_wav,
                        "-af", "silenceremove=start_periods=1:start_silence=0.04:start_threshold=-45dB,areverse,silenceremove=start_periods=1:start_silence=0.06:start_threshold=-45dB,areverse",
                        "-ar", "24000", "-ac", "1", trimmed_wav,
                    ],
                    timeout=30.0,
                )
                if res_trim.ok and os.path.exists(trimmed_wav) and os.path.getsize(trimmed_wav) > 256:
                    seg_wav = trimmed_wav
            spoken_dur = _probe_audio_duration(seg_wav)
            if spoken_dur > 0.4:
                padded_dur = max(2.4, round(spoken_dur + 0.15, 2))
                sc["duration_sec"] = padded_dur
                if ffmpeg_bin:
                    padded_wav = os.path.join(work_dir, f"seg_pad_{idx:03d}.wav")
                    res_pad = run_safe_command(
                        [
                            ffmpeg_bin, "-y", "-i", seg_wav,
                            "-af", f"apad=whole_dur={padded_dur:.2f}",
                            "-ar", "24000", "-ac", "1", padded_wav,
                        ],
                        timeout=30.0,
                    )
                    if res_pad.ok and os.path.exists(padded_wav):
                        seg_wav = padded_wav
            return True, prov, seg_wav
        else:
            generate_silent_or_soft_wav(seg_wav, duration_sec=target_dur)
            return False, "fallback_silent", seg_wav

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_synth_one, enumerate(scenes, start=1)))

    segment_wavs = [r[2] for r in results]
    providers_used = [r[1] for r in results]
    real_speech_count = sum(1 for r in results if r[0])

    total_dur = sum(float(s.get("duration_sec", 5.0)) for s in scenes)
    voice_only_wav = os.path.join(work_dir, "voice_merged.wav")

    if ffmpeg_bin and len(segment_wavs) > 1:
        concat_txt = os.path.join(work_dir, "audio_concat.txt")
        with open(concat_txt, "w", encoding="utf-8") as f:
            for sw in segment_wavs:
                safe_sw = os.path.abspath(sw).replace("'", "'\\''")
                f.write(f"file '{safe_sw}'\n")
        res_c = run_safe_command(
            [ffmpeg_bin, "-y", "-f", "concat", "-safe", "0", "-i", concat_txt, "-ar", "24000", "-ac", "1", voice_only_wav],
            timeout=60.0,
        )
        if not res_c.ok:
            generate_silent_or_soft_wav(voice_only_wav, duration_sec=max(1.0, total_dur))
    elif len(segment_wavs) == 1 and os.path.exists(segment_wavs[0]):
        shutil.copyfile(segment_wavs[0], voice_only_wav)
    else:
        generate_silent_or_soft_wav(voice_only_wav, duration_sec=max(1.0, total_dur))

    if ffmpeg_bin and os.path.exists(voice_only_wav) and real_speech_count > 0:
        mastered_wav = os.path.join(work_dir, "voice_mastered.wav")
        res_m = run_safe_command(
            [
                ffmpeg_bin, "-y", "-i", voice_only_wav,
                "-af", "highpass=f=85,equalizer=f=3200:t=q:w=1.2:g=2.5,acompressor=threshold=-16dB:ratio=2.5:attack=5:release=60,dynaudnorm",
                "-ar", "24000", "-ac", "1", mastered_wav,
            ],
            timeout=60.0,
        )
        if res_m.ok and os.path.exists(mastered_wav) and os.path.getsize(mastered_wav) > 256:
            voice_only_wav = mastered_wav

    music_applied = False
    if include_music and ffmpeg_bin and os.path.exists(voice_only_wav):
        music_wav = os.path.join(work_dir, "ambient_bed.wav")
        # Generate a crisp 16-second seamless 4-chord loop (50x faster on i5) and loop via FFmpeg
        loop_dur = min(16.0, max(4.0, total_dur + 0.5))
        music_style = "viral" if theme_name == "viral_minimal" else "ambient"
        generate_ambient_music_wav(music_wav, duration_sec=loop_dur, style=music_style, dynamic_theme=dynamic_theme)
        bed_vol = "0.24" if real_speech_count > 0 else "0.32"
        voice_chain = (
            "[0:a]highpass=f=80,acompressor=threshold=-18dB:ratio=3:attack=5:release=60,"
            "equalizer=f=220:t=q:w=1.2:g=2,equalizer=f=4500:t=q:w=1.5:g=2.2,asplit=2[v][v_sc]"
            if real_speech_count > 0
            else "[0:a]volume=1.0[v]"
        )
        music_chain = (
            f"[1:a]volume={bed_vol}[m_raw];[m_raw][v_sc]sidechaincompress=threshold=0.025:ratio=5:attack=15:release=220[m]"
            if real_speech_count > 0
            else f"[1:a]volume={bed_vol}[m]"
        )
        whoosh_wav = os.path.join(work_dir, "whoosh_sfx.wav")
        generate_transition_sfx_wav(whoosh_wav, duration_sec=0.45)
        sfx_inputs = ["-i", whoosh_wav]
        sfx_delays = []
        cursor_ms = 0
        for sc in scenes[:-1]:
            cursor_ms += int(max(1.0, float(sc.get("duration_sec", 5.0))) * 1000)
            sfx_delays.append(max(0, cursor_ms - 220))
        if sfx_delays and len(sfx_delays) <= 12:
            split_lbls = "".join(f"[s{i}]" for i in range(len(sfx_delays)))
            sfx_parts = [f"[2:a]volume=0.30,asplit={len(sfx_delays)}{split_lbls}"]
            delayed_lbls = []
            for i, d_ms in enumerate(sfx_delays):
                sfx_parts.append(f"[s{i}]adelay={d_ms}|{d_ms}[d{i}]")
                delayed_lbls.append(f"[d{i}]")
            all_sfx = "".join(delayed_lbls)
            fc = (
                f"{voice_chain};{music_chain};"
                + ";".join(sfx_parts)
                + f";[v][m]{all_sfx}amix=inputs={2 + len(sfx_delays)}:duration=first:dropout_transition=2,dynaudnorm[aout]"
            )
            mix_cmd = [
                ffmpeg_bin, "-y", "-i", voice_only_wav, "-stream_loop", "-1", "-i", music_wav,
                *sfx_inputs, "-filter_complex", fc, "-map", "[aout]", "-ar", "24000", "-ac", "1", out_audio_path,
            ]
        else:
            mix_cmd = [
                ffmpeg_bin, "-y", "-i", voice_only_wav, "-stream_loop", "-1", "-i", music_wav,
                "-filter_complex",
                f"{voice_chain};{music_chain};[v][m]amix=inputs=2:duration=first:dropout_transition=2,dynaudnorm[aout]",
                "-map", "[aout]", "-ar", "24000", "-ac", "1", out_audio_path,
            ]
        res_mix = run_safe_command(mix_cmd, timeout=60.0)
        if res_mix.ok and os.path.exists(out_audio_path) and os.path.getsize(out_audio_path) > 256:
            music_applied = True

    if not music_applied:
        if ffmpeg_bin and real_speech_count > 0 and os.path.exists(voice_only_wav):
            res_v = run_safe_command(
                [
                    ffmpeg_bin, "-y", "-i", voice_only_wav,
                    "-af", "highpass=f=80,acompressor=threshold=-16dB:ratio=3.5:attack=4:release=55,equalizer=f=190:t=q:w=1.2:g=2.4,equalizer=f=3800:t=q:w=1.5:g=2.8,dynaudnorm",
                    "-ar", "24000", "-ac", "1", out_audio_path,
                ],
                timeout=45.0,
            )
            if not res_v.ok or not os.path.exists(out_audio_path):
                shutil.copyfile(voice_only_wav, out_audio_path)
        else:
            shutil.copyfile(voice_only_wav, out_audio_path)

    shutil.rmtree(work_dir, ignore_errors=True)
    main_provider = next((p for p in providers_used if p != "fallback_silent"), "fallback_silent")
    return {
        "ok": True,
        "path": out_audio_path,
        "provider": main_provider,
        "voice_gender": locked_profile.get("gender", "male"),
        "voice_id": locked_profile.get("voice", ""),
        "real_speech_scenes": real_speech_count,
        "music_applied": music_applied,
        "duration_sec": round(total_dur, 2),
    }
