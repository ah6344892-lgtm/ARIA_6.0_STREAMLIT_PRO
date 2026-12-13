"""
video_studio/studio_engine.py
Orchestrates the end-to-end ARIA 6.0 Pro Video Studio pipeline:
- Live AI Codex Code-Driven Engine (ai_codex): Gemini writes executable Python scene code
- Hybrid Pro Motion Engine (hybrid_pro): Keyword-matched media + procedural motion overlays
- Procedural HD Engine (procedural_hd): Pure code-driven motion graphics
- Per-scene parallel TTS voiceover + ambient music bed + ASS/SRT captions + strict FFprobe verification
"""

import importlib.util
import json
import os
import shutil
import threading
import uuid
from datetime import datetime
from typing import Callable, Dict, List, Optional

from utils.env_mode import get_runtime_profile

QUALITY_PRESETS: Dict[str, Dict] = {
    "economy": {"label": "Economy (480p Fast)", "short": (480, 854), "long": (854, 480), "fps": 20, "crf": 26},
    "balanced": {"label": "Balanced (720p HD)", "short": (720, 1280), "long": (1280, 720), "fps": 24, "crf": 22},
    "high_quality": {"label": "High Quality (1080p Full HD)", "short": (1080, 1920), "long": (1920, 1080), "fps": 30, "crf": 18},
}
_PRESET_ALIASES = {
    "480p_turbo": "economy",
    "720p_fast": "balanced",
    "1080p_hd": "high_quality",
}
_RENDER_LOCK = threading.Lock()
_ACTIVE_RENDERS = 0


def resolve_quality_preset(preset_name: str, aspect_ratio: str = "9:16") -> Dict:
    key = _PRESET_ALIASES.get((preset_name or "").strip().lower(), (preset_name or "balanced").strip().lower())
    cfg = QUALITY_PRESETS.get(key, QUALITY_PRESETS["balanced"])
    res = cfg["short"] if aspect_ratio == "9:16" else cfg["long"]
    return {"key": key, "resolution": res, "fps": cfg["fps"], "crf": cfg["crf"], "label": cfg["label"]}

from video_studio.ai_coder_video_engine import render_ai_codex_video
from video_studio.html_video_engine import render_html_studio_video
from video_studio.auto_editor import auto_generate_publish_pack, auto_generate_thumbnail
from video_studio.duration_and_script import build_script_and_storyboard, parse_video_request
from video_studio.dynamic_theme import synthesize_dynamic_theme
from video_studio.ffmpeg_renderer import render_procedural_video, verify_video_file
from video_studio.hybrid_pro_renderer import render_hybrid_pro_video
from video_studio.link_analyzer import analyze_reference_url
from video_studio.visual_assets import prepare_scene_assets
from video_studio.voiceover_and_captions import (
    generate_ass_file,
    generate_narration_audio,
    generate_srt_file,
)


class VideoStudioEngine:
    def __init__(self, db, settings_manager, gemini_client=None, voice_manager=None, research_agent=None, logger=None):
        self.db = db
        self.settings = settings_manager
        self.gemini = gemini_client
        self.voice = voice_manager
        self.research = research_agent
        self.logger = logger

    def _now(self) -> str:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def create_or_run_project(
        self,
        prompt: str,
        on_progress: Optional[Callable[[str], None]] = None,
        burn_captions: bool = True,
        include_music: bool = True,
        fetch_web_media: bool = True,
        voice_override: Optional[str] = None,
        quality_preset: str = "720p_fast",
        custom_title: str = "",
        format_override: str = "auto",
        render_mode: Optional[str] = None,
        theme_name: str = "auto",
        fps: int = 24,
        reference_url: str = "",
        custom_code: Optional[str] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> Dict:
        global _ACTIVE_RENDERS
        max_conc = get_runtime_profile().max_concurrent_renders
        with _RENDER_LOCK:
            if _ACTIVE_RENDERS >= max_conc:
                return {
                    "ok": False,
                    "status": "BUSY",
                    "project_id": "",
                    "message": f"Render queue busy ({_ACTIVE_RENDERS}/{max_conc} active). Please wait for the current render to finish.",
                }
            _ACTIVE_RENDERS += 1
        try:
            return self._run_project_inner(
                prompt=prompt,
                on_progress=on_progress,
                burn_captions=burn_captions,
                include_music=include_music,
                fetch_web_media=fetch_web_media,
                voice_override=voice_override,
                quality_preset=quality_preset,
                custom_title=custom_title,
                format_override=format_override,
                render_mode=render_mode,
                theme_name=theme_name,
                fps=fps,
                reference_url=reference_url,
                custom_code=custom_code,
                cancel_check=cancel_check,
            )
        finally:
            with _RENDER_LOCK:
                _ACTIVE_RENDERS = max(0, _ACTIVE_RENDERS - 1)

    def _run_project_inner(
        self,
        prompt: str,
        on_progress: Optional[Callable[[str], None]] = None,
        burn_captions: bool = True,
        include_music: bool = True,
        fetch_web_media: bool = True,
        voice_override: Optional[str] = None,
        quality_preset: str = "720p_fast",
        custom_title: str = "",
        format_override: str = "auto",
        render_mode: Optional[str] = None,
        theme_name: str = "auto",
        fps: int = 24,
        reference_url: str = "",
        custom_code: Optional[str] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> Dict:
        if not render_mode:
            render_mode = "html_studio"
        chosen_voice = voice_override or str(self.settings.get("video_tts_voice", "auto") or "auto")
        ref_info = analyze_reference_url(reference_url) if (reference_url or "").strip() else {"ok": False}
        eff_prompt = prompt
        if ref_info.get("ok") and ref_info.get("title"):
            eff_prompt = f"{prompt} — Reference Inspiration: {ref_info['title']} ({' '.join(ref_info.get('keywords', []))})"
        variation_seed = int.from_bytes(os.urandom(2), "big")
        spec = parse_video_request(eff_prompt, custom_title=custom_title, format_override=format_override, voice_override=chosen_voice)
        profile = get_runtime_profile()
        preset_cfg = resolve_quality_preset(quality_preset, spec.aspect_ratio)
        spec.resolution = preset_cfg["resolution"]
        if fps == 24 and preset_cfg["fps"] != 24:
            fps = preset_cfg["fps"]
        if profile.is_cloud and preset_cfg["key"] == "high_quality":
            fps = min(fps, 24)

        dynamic_theme = synthesize_dynamic_theme(
            prompt=eff_prompt,
            variation_seed=variation_seed,
            aspect_ratio=spec.aspect_ratio,
            gemini_client=self.gemini,
        )
        theme_name = dynamic_theme.get("theme_id", "dynamic")

        project_id = f"vid_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        base_dir = self.settings.get("video_output_dir", "data/videos")
        project_dir = os.path.join(base_dir, project_id)
        os.makedirs(project_dir, exist_ok=True)
        free_mb = shutil.disk_usage(project_dir).free / (1024 * 1024)
        if free_mb < 200:
            return {
                "ok": False,
                "status": "FAILED",
                "project_id": project_id,
                "message": f"Disk space kam hai ({free_mb:.0f} MB free). Video rendering ke liye kam az kam 200 MB zaroori hai.",
            }
        now = self._now()

        self.db.execute(
            """
            INSERT INTO video_projects (
                project_id, title, video_type, target_duration_sec, aspect_ratio,
                stage, status, prompt, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (project_id, spec.title, spec.video_type, spec.target_duration_sec, spec.aspect_ratio, "TOPIC_RESEARCH", "RUNNING", prompt, now, now),
        )

        def _prog(msg: str):
            if on_progress:
                on_progress(msg)
            if self.logger:
                self.logger.info(f"[VideoStudio:{project_id}] {msg}")

        # Stage 1: Topic Research
        research_summary = ""
        if self.research is not None:
            try:
                _prog(f"Topic research chal rahi hai: {spec.topic}...")
                res = self.research.research(spec.topic, max_results=3)
                research_summary = res.get("summary", "")
            except Exception:
                research_summary = ""

        if cancel_check and cancel_check():
            return {"ok": False, "status": "CANCELLED", "project_id": project_id, "message": "Cancelled by Boss."}

        # Stage 2: Script & Storyboard
        _prog("Script aur storyboard tayar ho raha hai...")
        storyboard = build_script_and_storyboard(
            eff_prompt, spec, gemini_client=self.gemini, research_summary=research_summary, variation_seed=variation_seed
        )
        scenes = storyboard.get("scenes", [])
        self.db.execute(
            "UPDATE video_projects SET stage=?, script_json=?, storyboard_json=?, updated_at=? WHERE project_id=?",
            ("VOICEOVER", json.dumps(storyboard), json.dumps(scenes), self._now(), project_id),
        )

        # Stage 3: Voiceover, Ambient Music & Synced Captions
        _prog("Voiceover, background music aur synchronized captions ban rahe hain...")
        audio_path = os.path.join(project_dir, "narration.wav")
        srt_path = os.path.join(project_dir, "captions.srt")
        ass_path = os.path.join(project_dir, "captions.ass")
        audio_meta = generate_narration_audio(
            scenes,
            audio_path,
            voice_manager=self.voice,
            settings=self.settings.get_all(),
            language=spec.language,
            voice_override=chosen_voice,
            include_music=include_music,
            theme_name=theme_name,
            dynamic_theme=dynamic_theme,
        )
        generate_srt_file(scenes, srt_path)
        generate_ass_file(
            scenes,
            ass_path,
            resolution=spec.resolution,
            caption_style="viral" if spec.aspect_ratio == "9:16" else "auto",
            dynamic_theme=dynamic_theme,
        )
        _prog(
            f"Audio ready (TTS: {audio_meta.get('provider')} [{audio_meta.get('voice_gender', 'male')}], speech scenes: {audio_meta.get('real_speech_scenes')}/{len(scenes)}, music: {audio_meta.get('music_applied')})."
        )

        if cancel_check and cancel_check():
            return {"ok": False, "status": "CANCELLED", "project_id": project_id, "message": "Cancelled by Boss."}

        # Stage 4: Rendering Engine
        mp4_path = os.path.join(project_dir, f"{project_id}.mp4")
        ai_code = ""
        script_path = ""
        code_model = ""
        web_count = 0
        clip_count = len(scenes)

        if render_mode == "html_studio":
            assets_meta = [
                {
                    "scene_id": int(sc.get("scene_id", idx)),
                    "media_type": "html5_css3_js",
                    "source": f"ARIA HTML5/CSS3/JS Studio ({dynamic_theme.get('theme_label', 'Dynamic')})",
                    "license": "100% Bespoke HTML/CSS/JS Motion Graphics",
                    "resolution": f"{spec.resolution[0]}x{spec.resolution[1]}",
                }
                for idx, sc in enumerate(scenes, start=1)
            ]
            self.db.execute(
                "UPDATE video_projects SET stage=?, assets_json=?, audio_path=?, srt_path=?, updated_at=? WHERE project_id=?",
                ("RENDERING", json.dumps(assets_meta), audio_path, srt_path, self._now(), project_id),
            )
            html_res = render_html_studio_video(
                scenes=scenes,
                title=spec.title,
                audio_path=audio_path,
                output_mp4_path=mp4_path,
                work_dir=os.path.join(project_dir, "tmp_render"),
                resolution=spec.resolution,
                fps=max(15, min(60, int(fps))),
                gemini_client=self.gemini,
                prompt=eff_prompt,
                ass_path=ass_path,
                burn_captions=burn_captions,
                on_progress=_prog,
                cancel_check=cancel_check,
                variation_seed=variation_seed,
                dynamic_theme=dynamic_theme,
            )
            if html_res.get("fallback_needed"):
                _prog("Headless browser unavailable — fallback motion engine use ho raha hai...")
                render_mode = "ai_codex"
            else:
                ok_render = bool(html_res.get("ok"))
                render_msg = str(html_res.get("message", ""))
                ai_code = str(html_res.get("code", ""))
                script_path = str(html_res.get("script_path", ""))
                code_model = str(html_res.get("model", ""))

        if render_mode == "ai_codex":
            assets_meta = [
                {
                    "scene_id": int(sc.get("scene_id", idx)),
                    "media_type": "ai_codex_python",
                    "source": "ARIA Live AI Codex Engine",
                    "license": "100% AI-Coded Procedural Python",
                    "resolution": f"{spec.resolution[0]}x{spec.resolution[1]}",
                }
                for idx, sc in enumerate(scenes, start=1)
            ]
            self.db.execute(
                "UPDATE video_projects SET stage=?, assets_json=?, audio_path=?, srt_path=?, updated_at=? WHERE project_id=?",
                ("RENDERING", json.dumps(assets_meta), audio_path, srt_path, self._now(), project_id),
            )
            codex_res = render_ai_codex_video(
                scenes=scenes,
                title=spec.title,
                audio_path=audio_path,
                output_mp4_path=mp4_path,
                work_dir=os.path.join(project_dir, "tmp_render"),
                resolution=spec.resolution,
                fps=max(15, min(60, int(fps))),
                theme_name=theme_name,
                gemini_client=self.gemini,
                prompt=eff_prompt,
                custom_code=custom_code,
                ass_path=ass_path,
                burn_captions=burn_captions,
                on_progress=_prog,
                cancel_check=cancel_check,
                variation_seed=variation_seed,
                dynamic_theme=dynamic_theme,
            )
            ok_render = bool(codex_res.get("ok"))
            render_msg = str(codex_res.get("message", ""))
            ai_code = str(codex_res.get("code", ""))
            script_path = str(codex_res.get("script_path", ""))
            code_model = str(codex_res.get("model", ""))

        elif render_mode == "procedural_hd":
            assets_meta = [
                {
                    "scene_id": int(sc.get("scene_id", idx)),
                    "media_type": "procedural_code",
                    "source": f"ARIA Procedural HD Engine ({theme_name})",
                    "license": "100% Code-Generated (Zero Images)",
                    "resolution": f"{spec.resolution[0]}x{spec.resolution[1]}",
                }
                for idx, sc in enumerate(scenes, start=1)
            ]
            self.db.execute(
                "UPDATE video_projects SET stage=?, assets_json=?, audio_path=?, srt_path=?, updated_at=? WHERE project_id=?",
                ("RENDERING", json.dumps(assets_meta), audio_path, srt_path, self._now(), project_id),
            )
            _prog(f"Procedural code engine {len(scenes)} HD animated scenes ({spec.resolution[0]}x{spec.resolution[1]} @ {fps}fps) render kar raha hai...")
            ok_render, render_msg = render_procedural_video(
                scenes=scenes,
                title=spec.title,
                audio_path=audio_path,
                output_mp4_path=mp4_path,
                work_dir=os.path.join(project_dir, "tmp_render"),
                resolution=spec.resolution,
                fps=max(15, min(60, int(fps))),
                theme_name=theme_name,
                srt_path=srt_path,
                ass_path=ass_path,
                burn_captions=burn_captions,
            )
        else:
            _prog(f"{len(scenes)} scenes ke liye keyword-matched media aur motion assets prepare ho rahe hain...")
            pexels_key = str(self.settings.get("pexels_api_key", "") or "").strip()
            assets = prepare_scene_assets(
                project_dir,
                storyboard,
                resolution=spec.resolution,
                fetch_web_media=fetch_web_media,
                allow_video_clips=True,
                pexels_api_key=pexels_key,
                variation_seed=variation_seed,
            )
            web_count = sum(1 for a in assets if "ARIA Local" not in a.get("source", ""))
            clip_count = sum(1 for a in assets if a.get("media_type") == "video")
            self.db.execute(
                "UPDATE video_projects SET stage=?, assets_json=?, audio_path=?, srt_path=?, updated_at=? WHERE project_id=?",
                ("RENDERING", json.dumps(assets), audio_path, srt_path, self._now(), project_id),
            )
            _prog("Codex-Pro Hybrid Motion Engine rendering shuru ho gayi hai...")
            ok_render, render_msg = render_hybrid_pro_video(
                scenes=scenes,
                assets=assets,
                title=spec.title,
                audio_path=audio_path,
                output_mp4_path=mp4_path,
                work_dir=os.path.join(project_dir, "tmp_render"),
                resolution=spec.resolution,
                fps=max(15, min(60, int(fps))),
                burn_captions=burn_captions,
            )

        if not ok_render and render_mode == "ai_codex" and not (cancel_check and cancel_check()):
            _prog("Auto-Recovery: Procedural HD engine se video dobara render ho rahi hai...")
            ok_render, render_msg = render_procedural_video(
                scenes=scenes,
                title=spec.title,
                audio_path=audio_path,
                output_mp4_path=mp4_path,
                work_dir=os.path.join(project_dir, "tmp_render"),
                resolution=spec.resolution,
                fps=max(15, min(60, int(fps))),
                theme_name=theme_name,
                srt_path=srt_path,
                ass_path=ass_path,
                burn_captions=burn_captions,
            )
            if ok_render:
                code_model = (code_model + " -> Auto-Recovered Procedural HD").strip()

        if not ok_render:
            self.db.execute(
                "UPDATE video_projects SET stage=?, status=?, verification_json=?, updated_at=? WHERE project_id=?",
                ("RENDERING", "FAILED", json.dumps({"error": render_msg}), self._now(), project_id),
            )
            return {"ok": False, "status": "FAILED", "project_id": project_id, "message": render_msg, "ai_code": ai_code, "script_path": script_path}

        # Stage 5: Video Verification
        _prog("Final HD MP4 verify ho rahi hai...")
        report = verify_video_file(mp4_path, expected_aspect=spec.aspect_ratio, require_audio=True, srt_path=srt_path)
        if not report.ok and render_mode == "ai_codex" and not (cancel_check and cancel_check()):
            _prog("Verification auto-recovery: Procedural HD fallback render chal raha hai...")
            ok_rec, _ = render_procedural_video(
                scenes=scenes,
                title=spec.title,
                audio_path=audio_path,
                output_mp4_path=mp4_path,
                work_dir=os.path.join(project_dir, "tmp_render"),
                resolution=spec.resolution,
                fps=max(15, min(60, int(fps))),
                theme_name=theme_name,
                srt_path=srt_path,
                ass_path=ass_path,
                burn_captions=burn_captions,
            )
            if ok_rec:
                report = verify_video_file(mp4_path, expected_aspect=spec.aspect_ratio, require_audio=True, srt_path=srt_path)
        ver_dict = {
            "ok": report.ok,
            "status": report.status,
            "render_mode": render_mode,
            "code_model": code_model,
            "theme_name": theme_name,
            "theme_label": dynamic_theme.get("theme_label", ""),
            "theme_ai_generated": bool(dynamic_theme.get("ai_generated", False)),
            "fps": fps,
            "file_size_bytes": report.file_size_bytes,
            "width": report.width,
            "height": report.height,
            "duration_sec": report.duration_sec,
            "has_video": report.has_video,
            "has_audio": report.has_audio,
            "has_captions": report.has_captions,
            "decodes_cleanly": report.decodes_cleanly,
            "voice_provider": audio_meta.get("provider"),
            "music_applied": audio_meta.get("music_applied"),
            "web_media_count": web_count,
            "video_clip_count": clip_count,
            "issues": report.issues,
        }
        self.db.execute(
            "UPDATE video_projects SET stage=?, status=?, output_mp4_path=?, verification_json=?, updated_at=? WHERE project_id=?",
            ("COMPLETED" if report.ok else "VERIFYING", report.status, mp4_path, json.dumps(ver_dict), self._now(), project_id),
        )
        # Stage 6: Auto Post-Production (Thumbnail + SEO Publish Pack)
        thumb_path = ""
        publish_pack_path = ""
        if report.ok:
            _prog("Auto Post-Production: Thumbnail aur SEO publish pack ban raha hai...")
            try:
                thumb_path = auto_generate_thumbnail(
                    mp4_path=mp4_path,
                    title=spec.title,
                    out_png_path=os.path.join(project_dir, "thumbnail.png"),
                    resolution=spec.resolution,
                    duration_sec=report.duration_sec or spec.target_duration_sec,
                )
            except Exception:
                thumb_path = ""
            try:
                pack = auto_generate_publish_pack(
                    title=spec.title,
                    prompt=eff_prompt,
                    scenes=scenes,
                    duration_sec=report.duration_sec or spec.target_duration_sec,
                    aspect_ratio=spec.aspect_ratio,
                    out_dir=project_dir,
                    gemini_client=self.gemini,
                )
                publish_pack_path = pack.get("txt_path", "")
            except Exception:
                publish_pack_path = ""

        tmp_dir = os.path.join(project_dir, "tmp_render")
        if report.ok and os.path.isdir(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)
        return {
            "ok": report.ok,
            "status": report.status,
            "project_id": project_id,
            "project_dir": project_dir,
            "mp4_path": mp4_path,
            "thumbnail_path": thumb_path,
            "publish_pack_path": publish_pack_path,
            "srt_path": srt_path,
            "ass_path": ass_path,
            "ai_code": ai_code,
            "script_path": script_path,
            "code_model": code_model,
            "verification": ver_dict,
            "message": f"Boss, Codex AI animated HD video verify ho gayi hai: {mp4_path}" if report.ok else f"Video verification failed: {report.issues}",
        }

    def list_projects(self, limit: int = 25) -> List[Dict]:
        rows = self.db.fetch_all("SELECT * FROM video_projects ORDER BY created_at DESC LIMIT ?", (limit,))
        return [dict(r) for r in rows]

    @staticmethod
    def get_studio_status() -> Dict:
        profile = get_runtime_profile()
        has_pw = importlib.util.find_spec("playwright") is not None
        return {
            "environment": profile.mode,
            "active_renders": _ACTIVE_RENDERS,
            "max_concurrent_renders": profile.max_concurrent_renders,
            "presets": list(QUALITY_PRESETS.keys()),
            "playwright_available": has_pw,
        }
