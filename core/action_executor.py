"""
core/action_executor.py
ARIA 6.0 Pro Action Executor:
Integrates Deduplication, Validation, Permissions, Emergency STOP,
Application Adapters, CapCut Controller, Browser Controller, Window Snapping,
Codex AI Video Engine, Pro DevAssistant, Deep Research, Multitask Status, and 4-way Verification.
"""

from typing import Dict, List, Optional, Tuple

try:
    from applications.browser.browser_adapter import BrowserController
except ImportError:
    class BrowserController:
        def __init__(self, *args, **kwargs): pass

try:
    from applications.capcut.capcut_adapter import CapCutController
except ImportError:
    class CapCutController:
        def __init__(self, *args, **kwargs): pass

try:
    from computer import app_manager, keyboard_control, mouse_control, ui_automation, clipboard_tool
    from computer.screen_capture import map_image_to_desktop
except ImportError:
    app_manager = keyboard_control = mouse_control = ui_automation = clipboard_tool = None
    def map_image_to_desktop(*args, **kwargs): return (0, 0)

from computer.app_adapters import resolve_adapter
from core.plugin_loader import PluginManager
from core.undo_manager import UndoManager
from research.weather_tool import get_weather
try:
    from safety.action_validator import validate_action
except ImportError:
    def validate_action(*args, **kwargs): return (True, "ok")


class ActionExecutor:
    def __init__(
        self,
        permission_manager,
        emergency_stop,
        verifier,
        memory_manager,
        window_manager,
        deduplicator,
        ocr_engine=None,
        logger=None,
        video_studio=None,
        research_agent=None,
        file_doc_manager=None,
        dev_assistant=None,
        n8n_client=None,
        automation_center=None,
        youtube_workspace=None,
        multitask_scheduler=None,
        undo_manager=None,
        plugin_manager=None,
        gemini_client=None,
    ):
        self.permissions = permission_manager
        self.emergency_stop = emergency_stop
        self.verifier = verifier
        self.memory = memory_manager
        self.window_manager = window_manager
        self.deduplicator = deduplicator
        self.ocr_engine = ocr_engine
        self.logger = logger
        self.video_studio = video_studio
        self.research_agent = research_agent
        self.file_doc_manager = file_doc_manager
        self.dev_assistant = dev_assistant
        self.n8n_client = n8n_client
        self.automation_center = automation_center
        self.youtube_workspace = youtube_workspace
        self.multitask = multitask_scheduler
        self.undo = undo_manager or UndoManager()
        self.plugins = plugin_manager or PluginManager(logger=logger)
        self.plugins.discover_and_load()
        self.gemini = gemini_client
        self.capcut = CapCutController(window_manager, keyboard_control, mouse_control, ocr_engine=ocr_engine)
        self.browser = BrowserController(window_manager=window_manager)

    def execute_detailed(
        self,
        action: Dict,
        task_id: str = "manual",
        step_id: int = 1,
        screen_frame=None,
        ocr_text: str = "",
        uia_elements: Optional[List] = None,
        allow_repeat: bool = False,
    ) -> Tuple[bool, str, str]:
        if self.emergency_stop.is_triggered():
            return False, "BLOCKED", f"Action cancelled by Emergency STOP ({self.emergency_stop.last_reason})."

        allowed_new, rec, dedup_msg = self.deduplicator.register_or_check(
            task_id, step_id, action, allow_repeat=allow_repeat
        )
        if not allowed_new:
            return False, "FAILED", dedup_msg

        self.deduplicator.update_status(rec.action_id, "VALIDATING")
        valid, reason = validate_action(action)
        if not valid:
            self.deduplicator.update_status(rec.action_id, "BLOCKED", reason)
            return False, "BLOCKED", f"Validation blocked: {reason}"

        if not self.permissions.is_allowed(action):
            msg = f"Permission denied by Boss for '{action.get('type')}'."
            self.deduplicator.update_status(rec.action_id, "BLOCKED", msg)
            return False, "BLOCKED", msg

        atype = str(action["type"]).lower()

        def _coords(kx="x", ky="y"):
            x, y = int(action[kx]), int(action[ky])
            if screen_frame is not None and action.get("coord_space") == "image":
                return map_image_to_desktop(
                    x,
                    y,
                    screen_frame.img_width,
                    screen_frame.img_height,
                    screen_frame.monitor_left,
                    screen_frame.monitor_top,
                    screen_frame.monitor_width,
                    screen_frame.monitor_height,
                )
            return x, y

        self.deduplicator.update_status(rec.action_id, "RUNNING")
        try:
            if atype == "open_app":
                msg = app_manager.open_app(action["app_name"])
            elif atype == "close_app":
                target_app = str(action["app_name"]).strip()
                if any(s in target_app.lower() for s in ("aria", "python", "tkinter")):
                    return False, "BLOCKED", "ARIA cannot close itself."
                msg = app_manager.close_app(target_app)
            elif atype == "switch_window":
                target = str(action["title"])
                adapter = resolve_adapter(target)
                ok_act, msg = self.window_manager.activate_window(
                    target, exe_hints=adapter.process_names if adapter else None
                )
                if not ok_act:
                    self.deduplicator.update_status(rec.action_id, "FAILED", msg)
                    return False, "FAILED", msg
            elif atype in ("restore_window", "maximize_window", "minimize_window"):
                target = str(action["title"])
                adapter = resolve_adapter(target)
                mode = atype.replace("_window", "")
                ok_w, msg = self.window_manager.window_state_action(
                    target, mode, exe_hints=adapter.process_names if adapter else None
                )
                if not ok_w:
                    self.deduplicator.update_status(rec.action_id, "FAILED", msg)
                    return False, "FAILED", msg
            elif atype == "snap_window":
                target = str(action["title"])
                adapter = resolve_adapter(target)
                ok_s, msg = self.window_manager.snap_window(
                    target, side=str(action["side"]), exe_hints=adapter.process_names if adapter else None
                )
                if not ok_s:
                    self.deduplicator.update_status(rec.action_id, "FAILED", msg)
                    return False, "FAILED", msg
            elif atype == "move_window_to_monitor":
                target = str(action["title"])
                adapter = resolve_adapter(target)
                ok_m, msg = self.window_manager.move_window_to_monitor(
                    target,
                    monitor_index=int(action.get("monitor_index", 0)),
                    exe_hints=adapter.process_names if adapter else None,
                )
                if not ok_m:
                    self.deduplicator.update_status(rec.action_id, "FAILED", msg)
                    return False, "FAILED", msg
            elif atype == "capcut_action":
                res = self.capcut.execute_command(
                    sub_action=str(action["sub_action"]),
                    screen_frame=screen_frame,
                    ocr_text=ocr_text,
                    uia_elements=uia_elements,
                    dry_run=bool(action.get("dry_run", False)),
                )
                if res.status == "FAILED":
                    self.deduplicator.update_status(rec.action_id, "FAILED", res.message)
                    return False, "FAILED", res.message
                msg = f"{res.status}: {res.message}"
            elif atype in ("browser_action", "youtube_play"):
                res = self.browser.execute_command(action)
                if res.status in ("FAILED", "BLOCKED"):
                    self.deduplicator.update_status(rec.action_id, "FAILED" if res.status == "FAILED" else "BLOCKED", res.message)
                    return False, res.status, res.message
                msg = f"{res.status}: {res.message}"
            elif atype == "click_ui_element":
                ok_u, msg = ui_automation.click_ui_element_by_name(action["name"])
                if not ok_u:
                    self.deduplicator.update_status(rec.action_id, "FAILED", msg)
                    return False, "FAILED", msg
            elif atype == "open_url":
                msg = app_manager.open_url(action["url"])
            elif atype == "web_search":
                msg = app_manager.web_search(action["query"])
            elif atype == "move_mouse":
                x, y = _coords()
                msg = mouse_control.move_mouse(x, y)
            elif atype == "click":
                x, y = _coords()
                msg = mouse_control.click(x, y, button="left", clicks=1)
            elif atype == "double_click":
                x, y = _coords()
                msg = mouse_control.click(x, y, button="left", clicks=2)
            elif atype == "right_click":
                x, y = _coords()
                msg = mouse_control.click(x, y, button="right", clicks=1)
            elif atype == "drag_drop":
                x, y = _coords("x", "y")
                tx, ty = _coords("to_x", "to_y")
                msg = mouse_control.drag_drop(x, y, tx, ty)
            elif atype == "scroll":
                msg = mouse_control.scroll(int(action.get("amount", -300)))
            elif atype == "type_text":
                msg = keyboard_control.type_text(str(action["text"]))
            elif atype == "press_key":
                msg = keyboard_control.press_keys(action.get("keys") or action.get("key", "enter"))
            elif atype == "create_folder":
                msg = app_manager.create_folder(action["path"])
            elif atype == "create_file":
                msg = app_manager.create_file(action["path"], action.get("content", ""))
                self.undo.record("create_file", msg, "delete_created", dst_path=action["path"])
            elif atype == "rename_file":
                msg = app_manager.rename_file(action["src"], action["dst"])
                self.undo.record("rename_file", msg, "move_back", src_path=action["src"], dst_path=action["dst"])
            elif atype == "copy_file":
                msg = app_manager.copy_file(action["src"], action["dst"])
            elif atype == "move_file":
                msg = app_manager.move_file(action["src"], action["dst"])
                self.undo.record("move_file", msg, "move_back", src_path=action["src"], dst_path=action["dst"])
            elif atype == "delete_file":
                msg = app_manager.delete_file(action["path"])
            elif atype == "find_files":
                matches = app_manager.find_files(action["query"], action.get("root_dir", "~"))
                msg = f"Found {len(matches)} file(s): " + ", ".join(matches[:5])
            elif atype == "open_project":
                msg = app_manager.open_project(action["path"])
            elif atype == "remember_fact":
                msg = self.memory.remember(action["key"], action["value"], action.get("category", "preference"))
            elif atype == "forget_fact":
                msg = self.memory.forget(action["key"])
            elif atype in ("create_video", "ai_code_video"):
                if self.video_studio is None:
                    return False, "FAILED", "VideoStudioEngine unavailable."
                mode = "ai_codex" if atype == "ai_code_video" else str(action.get("render_mode", "ai_codex"))
                res_v = self.video_studio.create_or_run_project(
                    action["prompt"],
                    burn_captions=bool(action.get("burn_captions", True)),
                    render_mode=mode,
                    quality_preset=str(action.get("quality", "720p_fast")),
                    format_override=str(action.get("format", "auto")),
                    custom_title=str(action.get("title", "")),
                    voice_override=action.get("voice"),
                    fps=int(action.get("fps", 24)),
                )
                if not res_v.get("ok"):
                    return False, "FAILED", res_v.get("message", "Video creation failed.")
                msg = f"DONE: {res_v['mp4_path']} (mode={mode}, thumb={res_v.get('thumbnail_path', '')}, pack={res_v.get('publish_pack_path', '')})"
            elif atype == "auto_edit_video":
                from video_studio.auto_editor import auto_edit_video_file
                res_ed = auto_edit_video_file(
                    input_path=str(action["input_path"]),
                    output_mp4_path=str(action.get("output_path", "")),
                    title=str(action.get("title", "")),
                    target_aspect=str(action.get("target_aspect", "auto")),
                    remove_silence=bool(action.get("remove_silence", True)),
                    add_music=bool(action.get("add_music", False)),
                    normalize_audio=bool(action.get("normalize_audio", True)),
                    color_grade=bool(action.get("color_grade", True)),
                    gemini_client=getattr(self.video_studio, "gemini", None) if self.video_studio else None,
                )
                if not res_ed.get("ok"):
                    return False, "FAILED", res_ed.get("message", "Auto-edit failed.")
                msg = f"DONE: {res_ed['mp4_path']} (segments={res_ed.get('segments_kept')}, thumb={res_ed.get('thumbnail_path', '')})"
            elif atype in ("web_research", "deep_research"):
                if self.research_agent is None:
                    return False, "FAILED", "WebResearchAgent unavailable."
                res_r = self.research_agent.research(
                    action["query"],
                    max_results=int(action.get("max_results", 5)),
                    save_report_path=str(action.get("save_path", "")),
                    deep_fetch=(atype == "deep_research"),
                )
                if not res_r.get("ok"):
                    return False, "UNVERIFIED", res_r.get("summary", "Research unavailable.")
                msg = f"DONE: {len(res_r['sources'])} sources | {res_r.get('file_path') or res_r['report_id']}"
            elif atype == "generate_document":
                if self.file_doc_manager is None:
                    return False, "FAILED", "FileAndDocManager unavailable."
                ok_d, msg = self.file_doc_manager.generate_document(
                    action["path"], action["content"], title=str(action.get("title", "ARIA 6.0 Report"))
                )
                if not ok_d:
                    return False, "FAILED", msg
            elif atype == "n8n_trigger":
                if self.n8n_client is None:
                    return False, "FAILED", "N8nClient unavailable."
                res_n = self.n8n_client.trigger_workflow(action["workflow_id"], action.get("payload", {}))
                if not res_n.get("ok"):
                    return False, res_n.get("status", "FAILED"), res_n.get("message", "n8n trigger failed.")
                msg = f"DISPATCHED: {res_n.get('job_id')}"
            elif atype == "dev_inspect":
                if self.dev_assistant is None:
                    return False, "FAILED", "DevAssistant unavailable."
                info = self.dev_assistant.inspect_project(action["path"])
                if not info.get("ok"):
                    return False, "FAILED", info.get("error", "Project inspect failed.")
                msg = f"Stack={info['detected_stack']} | Files={info['file_count']}"
            elif atype == "dev_search":
                if self.dev_assistant is None:
                    return False, "FAILED", "DevAssistant unavailable."
                res_s = self.dev_assistant.search_code(action["path"], action["pattern"])
                if not res_s.get("ok"):
                    return False, "FAILED", res_s.get("error", "Code search failed.")
                msg = f"Found {len(res_s['matches'])} match(es) for '{action['pattern']}'"
            elif atype == "dev_generate":
                if self.dev_assistant is None:
                    return False, "FAILED", "DevAssistant unavailable."
                res_g = self.dev_assistant.generate_code(
                    action["prompt"],
                    language=str(action.get("language", "Python")),
                    output_path=str(action.get("output_path", "")),
                )
                if not res_g.get("ok"):
                    return False, "FAILED", res_g.get("error", "Code generation failed.")
                msg = f"DONE: Generated {action.get('language', 'Python')} code ({res_g.get('model')}) -> {res_g.get('output_path') or 'memory'}"
            elif atype == "dev_fix":
                if self.dev_assistant is None:
                    return False, "FAILED", "DevAssistant unavailable."
                res_f = self.dev_assistant.review_and_fix_file(action["path"], action["instruction"])
                if not res_f.get("ok"):
                    return False, "FAILED", res_f.get("error", "File fix failed.")
                if res_f.get("backup"):
                    self.undo.record("dev_fix", f"Fix {res_f['file']}", "restore_backup", dst_path=res_f["file"], backup_path=res_f["backup"])
                msg = f"DONE: Fixed {res_f['file']} (backup: {res_f.get('backup', 'none')})"
            elif atype == "multitask_status":
                if self.multitask is None:
                    msg = "MultitaskScheduler not attached."
                else:
                    st = self.multitask.get_stats()
                    msg = f"Workers={st['max_workers']} | Active={st['active']} | Queued={st['queued']} | Done={st['completed']}"
            elif atype == "undo_last":
                ok_un, msg = self.undo.undo_last()
                if not ok_un:
                    return False, "FAILED", msg
            elif atype == "clipboard_action":
                sub = str(action["sub_action"]).lower()
                if sub == "read":
                    ok_c, msg = clipboard_tool.read_clipboard()
                    if not ok_c:
                        return False, "FAILED", msg
                elif sub == "write":
                    ok_c, msg = clipboard_tool.write_clipboard(str(action.get("text", "")))
                    if not ok_c:
                        return False, "FAILED", msg
                else:
                    res_c = clipboard_tool.analyze_clipboard(mode=sub, gemini_client=self.gemini)
                    if not res_c.get("ok"):
                        return False, "FAILED", res_c.get("error", "Clipboard failed.")
                    msg = str(res_c.get("result", ""))
            elif atype == "list_plugins":
                items = self.plugins.list_summary()
                msg = f"Loaded {len(items)} plugin(s): " + ", ".join(p["name"] for p in items)
            elif atype == "run_plugin":
                ok_p, msg = self.plugins.execute(action["plugin_name"], action.get("payload", action))
                if not ok_p:
                    return False, "FAILED", msg
            elif atype == "get_weather":
                wres = get_weather(str(action.get("city", "Taunsa, Pakistan")))
                if not wres.get("ok"):
                    return False, "UNVERIFIED", wres.get("error", "Weather unavailable.")
                msg = wres["summary"]
            elif atype == "youtube_prepare":
                if self.youtube_workspace is None:
                    return False, "FAILED", "YouTubeWorkspace unavailable."
                yt_m = self.youtube_workspace.prepare_metadata(action["title"])
                msg = f"Prepared {yt_m['yt_id']} ({yt_m['approval_status']})"
            else:
                self.deduplicator.update_status(rec.action_id, "FAILED", f"Unsupported action: {atype}")
                return False, "FAILED", f"Unsupported action: {atype}"

            if self.logger:
                self.logger.action_executed(task_id, rec.action_id, f"{atype}: {msg}")

            self.deduplicator.update_status(rec.action_id, "VERIFYING")
            ver = self.verifier.verify(action, msg)
            ok = ver.ok
            self.deduplicator.update_status(
                rec.action_id, "SUCCEEDED" if ver.status == "DONE" else ("BLOCKED" if ver.status == "BLOCKED" else ver.status), ver.message
            )
            if ver.status == "DONE":
                self.deduplicator.record_completed_action_signature(task_id, action)
            if self.logger:
                self.logger.action_verified(task_id, rec.action_id, ok, f"[{ver.status}] {ver.message}")
            return ok, ver.status, ver.message

        except Exception as exc:
            err_msg = f"Action '{atype}' failed: {exc}"
            self.deduplicator.update_status(rec.action_id, "FAILED", err_msg)
            return False, "FAILED", err_msg

    def execute(
        self,
        action: Dict,
        task_id: str = "manual",
        step_id: int = 1,
        screen_frame=None,
        allow_repeat: bool = False,
    ) -> Tuple[bool, str]:
        ok, _status, msg = self.execute_detailed(
            action, task_id=task_id, step_id=step_id, screen_frame=screen_frame, allow_repeat=allow_repeat
        )
        return ok, msg
