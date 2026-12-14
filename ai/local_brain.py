"""
ai/local_brain.py
Self-Downloading Built-in ~1 GB Brain Engine for Streamlit Cloud / Linux / Windows.
Auto-downloads prebuilt `llama-server` + Qwen2.5-1.5B-Instruct (~1.0 GB) on demand.
"""

import atexit
import os
import platform
import shutil
import socket
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import requests

LOCAL_BRAIN_CATALOG: Dict[str, Dict[str, str]] = {
    "qwen2.5-0.5b": {
        "label": "Qwen2.5 0.5B Instruct (~400 MB — Ultra-Fast Instant CPU)",
        "repo_id": "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
        "filename": "qwen2.5-0.5b-instruct-q4_k_m.gguf",
        "url": "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf",
        "size_hint": "400 MB",
    },
    "qwen2.5-3b": {
        "label": "Qwen2.5 3B Instruct (~2.1 GB — Best Built-in Urdu + Chat)",
        "repo_id": "Qwen/Qwen2.5-3B-Instruct-GGUF",
        "filename": "qwen2.5-3b-instruct-q4_k_m.gguf",
        "url": "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf",
        "size_hint": "2.1 GB",
    },
    "qwen2.5-coder-3b": {
        "label": "Qwen2.5-Coder 3B (~2.1 GB — Pro Built-in Coding)",
        "repo_id": "Qwen/Qwen2.5-Coder-3B-Instruct-GGUF",
        "filename": "qwen2.5-coder-3b-instruct-q4_k_m.gguf",
        "url": "https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct-GGUF/resolve/main/qwen2.5-coder-3b-instruct-q4_k_m.gguf",
        "size_hint": "2.1 GB",
    },
    "qwen2.5-1.5b": {
        "label": "Qwen2.5 1.5B Instruct (~1.0 GB — Light & Fast)",
        "repo_id": "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
        "filename": "qwen2.5-1.5b-instruct-q4_k_m.gguf",
        "url": "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf",
        "size_hint": "1.0 GB",
    },
    "qwen2.5-coder-1.5b": {
        "label": "Qwen2.5-Coder 1.5B (~1.0 GB — Fast Coding)",
        "repo_id": "Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF",
        "filename": "qwen2.5-coder-1.5b-instruct-q4_k_m.gguf",
        "url": "https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF/resolve/main/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf",
        "size_hint": "1.0 GB",
    },
}

DEFAULT_LOCAL_BRAIN_ID = "qwen2.5-1.5b"
_LLAMA_RELEASES_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=8"


def get_brain_dir(custom_dir: Optional[str] = None) -> Path:
    if custom_dir:
        p = Path(custom_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p
    local_models = Path(__file__).resolve().parent.parent / "models" / "brain"
    try:
        local_models.mkdir(parents=True, exist_ok=True)
        probe = local_models / ".writable"
        probe.write_text("", encoding="utf-8")
        probe.unlink()
        return local_models
    except Exception:
        fallback = Path("/tmp/aria_brain")
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def _is_port_open(host: str, port: int, timeout: float = 0.12) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _find_free_port(preferred_port: int) -> int:
    if not _is_port_open("127.0.0.1", preferred_port, timeout=0.08):
        return preferred_port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class LocalBrainEngine:
    def __init__(self, brain_dir: Optional[str] = None, server_port: int = 11439):
        self._lock = threading.RLock()
        self._brain_dir = brain_dir
        self._server_port = server_port
        self._active_port = server_port
        self._server_proc: Optional[subprocess.Popen] = None
        self._server_model_path: str = ""
        atexit.register(self.shutdown)

    def shutdown(self) -> None:
        proc = self._server_proc
        self._server_proc = None
        self._server_model_path = ""
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def resolve_spec(self, model_id: str = DEFAULT_LOCAL_BRAIN_ID) -> Dict[str, str]:
        key = (model_id or DEFAULT_LOCAL_BRAIN_ID).strip().lower()
        return LOCAL_BRAIN_CATALOG.get(key, LOCAL_BRAIN_CATALOG[DEFAULT_LOCAL_BRAIN_ID])

    def find_local_gguf(self, model_id: str = DEFAULT_LOCAL_BRAIN_ID) -> Optional[Path]:
        spec = self.resolve_spec(model_id)
        bdir = get_brain_dir(self._brain_dir)
        exact = bdir / spec["filename"]
        if exact.exists() and exact.is_file() and exact.stat().st_size > 1_000_000:
            return exact
        for f in sorted(bdir.glob("*.gguf")):
            if f.is_file() and f.stat().st_size > 1_000_000:
                return f
        return None

    def find_llama_server_bin(self) -> Optional[Path]:
        exe_name = "llama-server.exe" if platform.system() == "Windows" else "llama-server"
        bdir = get_brain_dir(self._brain_dir) / "bin"
        if bdir.exists():
            for match in bdir.rglob(exe_name):
                if match.is_file():
                    return match
        on_path = shutil.which(exe_name)
        return Path(on_path) if on_path else None

    def is_ready(self, model_id: str = DEFAULT_LOCAL_BRAIN_ID) -> bool:
        return self.find_local_gguf(model_id) is not None and self.find_llama_server_bin() is not None

    def get_status_summary(self, model_id: str = DEFAULT_LOCAL_BRAIN_ID) -> Dict[str, str]:
        gguf = self.find_local_gguf(model_id)
        srv = self.find_llama_server_bin()
        if gguf and srv:
            return {"ok": "1", "status": "READY", "detail": f"{gguf.name} ready"}
        missing = []
        if not srv:
            missing.append("llama-server")
        if not gguf:
            missing.append(self.resolve_spec(model_id)["filename"])
        return {"ok": "0", "status": "NOT DOWNLOADED", "detail": f"Missing: {', '.join(missing)}"}

    def _pick_release_asset_url(self, assets: list) -> Optional[str]:
        sys_name = platform.system()
        names_urls = [(str(a.get("name", "")).lower(), str(a.get("browser_download_url", ""))) for a in assets]
        if sys_name == "Windows":
            for n, u in names_urls:
                if n.endswith(".zip") and "bin-win-cpu-x64" in n:
                    return u
        elif sys_name == "Darwin":
            for n, u in names_urls:
                if n.endswith(".zip") and "bin-macos-arm64" in n:
                    return u
        else:
            for n, u in names_urls:
                if (n.endswith(".zip") or n.endswith(".tar.gz")) and "bin-ubuntu-x64" in n:
                    return u
        return None

    def ensure_runtime(self, on_progress: Optional[Callable[[str], None]] = None) -> bool:
        if self.find_llama_server_bin() is not None:
            return True
        if on_progress:
            on_progress("Downloading prebuilt llama-server runtime...")
        try:
            resp = requests.get(_LLAMA_RELEASES_API, headers={"User-Agent": "ARIA-Streamlit/6.0"}, timeout=20)
            asset_url = None
            if resp.status_code == 200:
                for rel in resp.json():
                    cand = self._pick_release_asset_url(rel.get("assets") or [])
                    if cand:
                        asset_url = cand
                        break
            if not asset_url:
                return False
            bin_dir = get_brain_dir(self._brain_dir) / "bin"
            bin_dir.mkdir(parents=True, exist_ok=True)
            archive_path = bin_dir / ("llama_bin.tar.gz" if asset_url.endswith(".tar.gz") else "llama_bin.zip")
            with requests.get(asset_url, stream=True, timeout=60) as dl:
                dl.raise_for_status()
                with open(archive_path, "wb") as f:
                    for chunk in dl.iter_content(chunk_size=512 * 1024):
                        if chunk:
                            f.write(chunk)
            if str(archive_path).endswith(".zip"):
                with zipfile.ZipFile(archive_path, "r") as zf:
                    zf.extractall(bin_dir)
            else:
                import tarfile
                with tarfile.open(archive_path, "r:gz") as tf:
                    tf.extractall(bin_dir)
            try:
                archive_path.unlink()
            except OSError:
                pass
            srv = self.find_llama_server_bin()
            if srv is not None and platform.system() != "Windows":
                os.chmod(srv, 0o755)
            return srv is not None
        except Exception:
            return False

    def download_brain(self, model_id: str = DEFAULT_LOCAL_BRAIN_ID, on_progress: Optional[Callable[[str], None]] = None) -> Path:
        spec = self.resolve_spec(model_id)
        bdir = get_brain_dir(self._brain_dir)
        dest = bdir / spec["filename"]
        if dest.exists() and dest.stat().st_size > 1_000_000:
            return dest
        if on_progress:
            on_progress(f"Downloading Built-in Brain: {spec['label']}...")
        try:
            from huggingface_hub import hf_hub_download
            downloaded = hf_hub_download(repo_id=spec["repo_id"], filename=spec["filename"], local_dir=str(bdir))
            return Path(downloaded)
        except Exception:
            pass
        part = bdir / (spec["filename"] + ".part")
        with requests.get(spec["url"], stream=True, timeout=90) as resp:
            resp.raise_for_status()
            with open(part, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
        part.replace(dest)
        return dest

    def _ensure_server_running(self, model_path: Path) -> str:
        with self._lock:
            p_str = str(model_path.resolve())
            if self._server_proc is not None and self._server_proc.poll() is None and self._server_model_path == p_str:
                return f"http://127.0.0.1:{self._active_port}/v1"
            self.shutdown()
            srv_bin = self.find_llama_server_bin()
            if srv_bin is None:
                raise RuntimeError("llama-server binary not found.")
            self._active_port = _find_free_port(self._server_port)
            threads = 1  # CPU-safe cap for Streamlit Cloud to prevent throttling
            cmd = [
                str(srv_bin),
                "-m", p_str,
                "--host", "127.0.0.1",
                "--port", str(self._active_port),
                "-c", "1536",
                "-b", "512",
                "-ub", "256",
                "--cont-batching",
                "-t", str(threads),
            ]
            creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
            self._server_proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=creationflags)
            self._server_model_path = p_str
            deadline = time.monotonic() + 35.0
            while time.monotonic() < deadline:
                if self._server_proc.poll() is not None:
                    raise RuntimeError("Built-in 1GB Brain server exited unexpectedly.")
                try:
                    if requests.get(f"http://127.0.0.1:{self._active_port}/health", timeout=0.5).status_code == 200:
                        return f"http://127.0.0.1:{self._active_port}/v1"
                except Exception:
                    pass
                time.sleep(0.3)
            raise RuntimeError("Timed out waiting for Built-in Brain server.")

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        model_id: str = DEFAULT_LOCAL_BRAIN_ID,
        temperature: float = 0.35,
        max_tokens: int = 1024,
        auto_download: bool = True,
        on_progress: Optional[Callable[[str], None]] = None,
    ) -> Tuple[str, str]:
        gguf = self.find_local_gguf(model_id)
        if gguf is None or not self.find_llama_server_bin():
            if not auto_download:
                raise RuntimeError("Built-in 1GB Brain not downloaded yet.")
            if not self.ensure_runtime(on_progress=on_progress):
                raise RuntimeError("Could not download llama-server runtime.")
            gguf = self.download_brain(model_id, on_progress=on_progress)
        base_url = self._ensure_server_running(gguf)
        from ai.multi_provider import OpenAICompatibleProvider
        prov = OpenAICompatibleProvider()
        reply, _ = prov.generate(
            base_url=base_url,
            api_key="",
            model_name=gguf.stem,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            extra_payload={"cache_prompt": True, "repeat_penalty": 1.18},
        )
        return reply, f"builtin_1gb:{gguf.stem}"


_GLOBAL_BRAIN: Optional[LocalBrainEngine] = None
_GLOBAL_LOCK = threading.Lock()


def get_local_brain() -> LocalBrainEngine:
    global _GLOBAL_BRAIN
    with _GLOBAL_LOCK:
        if _GLOBAL_BRAIN is None:
            _GLOBAL_BRAIN = LocalBrainEngine()
        return _GLOBAL_BRAIN

    def stream_generate(
        self,
        messages: list,
        model_id: str = DEFAULT_LOCAL_BRAIN_ID,
        temperature: float = 0.35,
        max_tokens: int = 512,
        auto_download: bool = True,
    ):
        gguf = self.find_local_gguf(model_id)
        if gguf is None or not self.find_llama_server_bin():
            if not auto_download:
                raise RuntimeError("Built-in Brain not downloaded yet.")
            if not self.ensure_runtime():
                raise RuntimeError("Could not download llama-server runtime.")
            gguf = self.download_brain(model_id)
        base_url = self._ensure_server_running(gguf)
        from ai.multi_provider import OpenAICompatibleProvider
        prov = OpenAICompatibleProvider()
        return prov.stream_chat_completion(
            base_url=base_url,
            api_key="",
            model_name=gguf.stem,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
