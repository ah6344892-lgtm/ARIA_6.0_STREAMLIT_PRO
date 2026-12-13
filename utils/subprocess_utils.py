"""
utils/subprocess_utils.py
Centralized Safe Subprocess Output & Process Management.
Fixes Windows UnicodeDecodeError in Python subprocess _readerthread by always
reading raw bytes (binary mode) and decoding safely with encoding fallback.
"""

import locale
import os
import platform
import subprocess
from dataclasses import dataclass
from typing import List, Optional, Sequence


@dataclass
class SafeSubprocessResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False
    error: str = ""

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out and not self.error


def decode_windows_bytes(data: Optional[bytes], preferred_encoding: str = "utf-8") -> str:
    if not data:
        return ""
    if isinstance(data, str):
        return data

    candidates: List[str] = []
    if preferred_encoding:
        candidates.append(preferred_encoding)
    sys_enc = locale.getpreferredencoding(False)
    if sys_enc and sys_enc.lower() not in [c.lower() for c in candidates]:
        candidates.append(sys_enc)
    for enc in ("utf-8", "cp1252", "cp850", "cp437", "latin-1"):
        if enc.lower() not in [c.lower() for c in candidates]:
            candidates.append(enc)

    for enc in candidates:
        try:
            return data.decode(enc, errors="strict")
        except (UnicodeDecodeError, LookupError):
            continue

    return data.decode("utf-8", errors="replace")


def run_safe_command(
    cmd: Sequence[str],
    input_bytes: Optional[bytes] = None,
    timeout: float = 15.0,
    preferred_encoding: str = "utf-8",
    cwd: Optional[str] = None,
) -> SafeSubprocessResult:
    """
    Executes a subprocess in binary mode (never text=True), preventing
    _readerthread UnicodeDecodeError crashes on Windows OEM/ANSI output.
    """
    proc: Optional[subprocess.Popen] = None
    try:
        proc = subprocess.Popen(
            list(cmd),
            stdin=subprocess.PIPE if input_bytes is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            shell=False,
            cwd=cwd,
        )
        out_bytes, err_bytes = proc.communicate(input=input_bytes, timeout=timeout)
        return SafeSubprocessResult(
            returncode=int(proc.returncode or 0),
            stdout=decode_windows_bytes(out_bytes, preferred_encoding=preferred_encoding),
            stderr=decode_windows_bytes(err_bytes, preferred_encoding=preferred_encoding),
            timed_out=False,
        )
    except subprocess.TimeoutExpired:
        if proc is not None:
            try:
                proc.kill()
            except Exception:
                pass
            try:
                out_bytes, err_bytes = proc.communicate(timeout=2.0)
            except Exception:
                out_bytes, err_bytes = b"", b""
        else:
            out_bytes, err_bytes = b"", b""
        return SafeSubprocessResult(
            returncode=-1,
            stdout=decode_windows_bytes(out_bytes, preferred_encoding=preferred_encoding),
            stderr=decode_windows_bytes(err_bytes, preferred_encoding=preferred_encoding),
            timed_out=True,
            error=f"Command timed out after {timeout}s",
        )
    except Exception as exc:
        if proc is not None:
            try:
                proc.kill()
                proc.wait(timeout=1.0)
            except Exception:
                pass
        return SafeSubprocessResult(
            returncode=-1,
            stdout="",
            stderr="",
            timed_out=False,
            error=str(exc),
        )


def spawn_detached(cmd: Sequence[str]) -> subprocess.Popen:
    kwargs = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "shell": False,
    }
    if platform.system() == "Windows":
        CREATE_NO_WINDOW = 0x08000000
        DETACHED_PROCESS = 0x00000008
        kwargs["creationflags"] = DETACHED_PROCESS | CREATE_NO_WINDOW
    return subprocess.Popen(list(cmd), **kwargs)
