import importlib
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


class _MockCFHandler(BaseHTTPRequestHandler):
    fail_once = True
    expected_key = "aria_sk_test_70"

    def log_message(self, format, *args):
        return

    def _check_auth(self):
        auth = self.headers.get("Authorization", "")
        return auth == f"Bearer {self.expected_key}"

    def do_GET(self):
        if self.path == "/health":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"ok": True, "version": "7.0.0"}).encode())
            return
        if self.path == "/v1/models":
            if not self._check_auth():
                self.send_response(401)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(
                json.dumps({"object": "list", "data": [{"id": "auto"}, {"id": "llama-3.1-8b"}, {"id": "qwen-2.5-72b"}]}).encode()
            )
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.send_response(404)
            self.end_headers()
            return
        if not self._check_auth():
            self.send_response(401)
            self.end_headers()
            return
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b'data: {"response":"Salam "}\n\n')
            self.wfile.write(b'data: {"response":"Boss!"}\n\n')
            self.wfile.write(b"data: [DONE]\n\n")
            return
        if body.get("messages") and sum(len(m.get("content", "")) for m in body["messages"]) > 6000:
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({
                "error": {
                    "code": 400,
                    "message": "request (2404 tokens) exceeds the available context size (2048 tokens), try increasing it",
                    "type": "exceed_context_size_error",
                    "n_prompt_tokens": 2404,
                    "n_ctx": 2048,
                }
            }).encode())
            return
        if _MockCFHandler.fail_once:
            _MockCFHandler.fail_once = False
            self.send_response(503)
            self.end_headers()
            self.wfile.write(b"Temporary overload")
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(
            json.dumps(
                {
                    "id": "chatcmpl-test",
                    "model": f"mock-{body.get('task_type', 'auto')}",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "Ji Boss, sab theek hai!"}}],
                }
            ).encode()
        )


class TestAria7ProMax(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _MockCFHandler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.port}/v1"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def test_01_all_module_imports(self):
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        for dirpath, _, files in os.walk(root):
            if "tests" in dirpath or "__pycache__" in dirpath:
                continue
            for f in sorted(files):
                if not f.endswith(".py") or f == "app.py":
                    continue
                rel = os.path.relpath(os.path.join(dirpath, f), root)
                mod = rel[:-3].replace(os.sep, ".")
                if mod.endswith(".__init__"):
                    mod = mod[:-9]
                if mod:
                    importlib.import_module(mod)

    def test_02_env_mode_separation(self):
        from utils.env_mode import get_runtime_profile

        get_runtime_profile.cache_clear()
        cloud = get_runtime_profile("cloud")
        self.assertTrue(cloud.is_cloud)
        self.assertFalse(cloud.desktop_automation_enabled)
        self.assertEqual(cloud.max_concurrent_renders, 1)
        self.assertEqual(cloud.ffmpeg_threads, 2)

        desk = get_runtime_profile("desktop")
        self.assertTrue(desk.is_desktop)
        self.assertGreaterEqual(desk.max_worker_threads, 2)
        self.assertEqual(desk.ffmpeg_threads, 0)

    def test_03_cloudflare_provider_retry_stream_health(self):
        from ai.multi_provider import OpenAICompatibleProvider

        prov = OpenAICompatibleProvider()
        _MockCFHandler.fail_once = True
        text, model = prov.generate(
            base_url=self.base_url,
            api_key="aria_sk_test_70",
            model_name="auto",
            system_prompt="You are ARIA",
            user_prompt="Hello Boss",
            task_type="roman_urdu",
        )
        self.assertEqual(text, "Ji Boss, sab theek hai!")
        self.assertIn("mock-roman_urdu", model)

        chunks = list(
            prov.stream_chat_completion(
                base_url=self.base_url,
                api_key="aria_sk_test_70",
                model_name="auto",
                messages=[{"role": "user", "content": "Hi"}],
            )
        )
        self.assertEqual("".join(chunks), "Salam Boss!")

        health_ok = prov.check_health(self.base_url, "aria_sk_test_70")
        self.assertTrue(health_ok["reachable"])
        self.assertTrue(health_ok["auth_ok"])
        self.assertEqual(health_ok["models_count"], 3)

        health_bad = prov.check_health(self.base_url, "wrong_key")
        self.assertTrue(health_bad["reachable"])
        self.assertFalse(health_bad["auth_ok"])

    def test_04_brain_router_intent_inference(self):
        from ai.brain_router import infer_task_type

        self.assertEqual(infer_task_type("Write a python script for API"), "coding")
        self.assertEqual(infer_task_type("Boss kya haal hai, samjhao"), "roman_urdu")
        self.assertEqual(infer_task_type("میرا کام مکمل کریں"), "urdu_script")
        self.assertEqual(infer_task_type("Make a 9:16 YouTube short video"), "video_script")
        self.assertEqual(infer_task_type("Hi there"), "general_fast")

    def test_05_scheduler_priority_dedup_retry_cancel(self):
        from core.multitask_scheduler import MultitaskScheduler, PRIORITY_HIGH, PRIORITY_LOW

        sched = MultitaskScheduler(max_workers=1)
        try:
            gate = threading.Event()
            t_hold = sched.submit("Hold", "test", lambda h: gate.wait(timeout=3))
            order = []
            t_low = sched.submit("Low", "test", lambda h: order.append("low"), priority=PRIORITY_LOW)
            t_high = sched.submit("High", "test", lambda h: order.append("high"), priority=PRIORITY_HIGH)
            t_dup1 = sched.submit("Dup", "test", lambda h: "ok", dedup_key="same_job")
            t_dup2 = sched.submit("Dup", "test", lambda h: "ok", dedup_key="same_job")
            self.assertEqual(t_dup1, t_dup2)

            gate.set()
            time.sleep(0.4)
            self.assertEqual(order[0], "high")
            self.assertEqual(order[1], "low")

            # Retry test
            attempts = {"n": 0}
            def flaky(h):
                attempts["n"] += 1
                if attempts["n"] < 2:
                    raise RuntimeError("transient")
                return "recovered"

            t_ret = sched.submit("Flaky", "test", flaky, max_retries=2, retry_delay_sec=0.1)
            for _ in range(30):
                if sched.get_task(t_ret)["status"] in ("COMPLETED", "FAILED"):
                    break
                time.sleep(0.1)
            self.assertEqual(sched.get_task(t_ret)["status"], "COMPLETED")

            # Cancel test
            def slow(h):
                for _ in range(40):
                    h.check_abort()
                    time.sleep(0.05)
                return "done"

            t_can = sched.submit("Slow", "test", slow)
            time.sleep(0.1)
            self.assertTrue(sched.cancel_task(t_can))
            for _ in range(20):
                if sched.get_task(t_can)["status"] == "CANCELLED":
                    break
                time.sleep(0.1)
            self.assertEqual(sched.get_task(t_can)["status"], "CANCELLED")
        finally:
            sched.shutdown(wait=False)

    def test_06_video_quality_presets_and_real_ffmpeg_render(self):
        from video_studio.studio_engine import resolve_quality_preset
        from video_studio.ffmpeg_renderer import render_procedural_video, verify_video_file

        p_eco = resolve_quality_preset("economy", "9:16")
        self.assertEqual(p_eco["resolution"], (480, 854))
        p_bal = resolve_quality_preset("720p_fast", "16:9")
        self.assertEqual(p_bal["key"], "balanced")
        self.assertEqual(p_bal["resolution"], (1280, 720))
        p_hq = resolve_quality_preset("high_quality", "16:9")
        self.assertEqual(p_hq["resolution"], (1920, 1080))

        tmp_dir = tempfile.mkdtemp(prefix="aria7_vid_")
        try:
            mp4_out = os.path.join(tmp_dir, "test_out.mp4")
            scenes = [{"scene_id": 1, "title": "ARIA 7.0", "narration": "Test scene", "duration_sec": 2.0}]
            ok, msg = render_procedural_video(
                scenes=scenes,
                title="ARIA 7.0 Test",
                audio_path="",
                output_mp4_path=mp4_out,
                work_dir=os.path.join(tmp_dir, "work"),
                resolution=(480, 854),
                fps=15,
                burn_captions=False,
            )
            self.assertTrue(ok, f"Procedural render failed: {msg}")
            self.assertTrue(os.path.exists(mp4_out))
            rep = verify_video_file(mp4_out, expected_aspect="9:16", require_audio=False)
            self.assertTrue(rep.ok, f"Verify failed: {rep.issues}")
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def test_07_real_diagnostics_and_secret_redaction(self):
        from storage.database import Database
        from utils.diagnostics import run_health_checks
        from utils.logger import redact_secrets

        masked = redact_secrets("Authorization: Bearer aria_sk_secret12345 AIzaSyDummyKey1234567890")
        self.assertNotIn("aria_sk_secret12345", masked)
        self.assertNotIn("AIzaSyDummyKey1234567890", masked)

        tmp_db = tempfile.mktemp(suffix=".db")
        try:
            db = Database(db_path=tmp_db)
            rep = run_health_checks(
                settings={"secondary_llm_url": self.base_url, "secondary_llm_key": "aria_sk_test_70"},
                db=db,
            )
            self.assertTrue(rep["cloudflare_connectivity"]["ok"])
            self.assertTrue(rep["cloudflare_auth"]["ok"])
            self.assertTrue(rep["model_availability"]["ok"])
            self.assertTrue(rep["ffmpeg_video"]["ok"])
            self.assertTrue(rep["video_studio"]["ok"])
            self.assertTrue(rep["task_manager"]["ok"])
            db.close()
        finally:
            if os.path.exists(tmp_db):
                os.remove(tmp_db)


    def test_08_context_size_overflow_auto_recovery(self):
        from ai.multi_provider import OpenAICompatibleProvider

        prov = OpenAICompatibleProvider()
        _MockCFHandler.fail_once = False
        text, _ = prov.generate(
            base_url=self.base_url,
            api_key="aria_sk_test_70",
            model_name="qwen2.5-1.5b",
            system_prompt="S" * 3500,
            user_prompt="U" * 4500,
        )
        self.assertEqual(text, "Ji Boss, sab theek hai!")


if __name__ == "__main__":
    unittest.main(verbosity=2)
