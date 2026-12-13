"""
dev_assistant/dev_assistant.py
ARIA 6.0 Pro Coding & Development Powerhouse.
- Project stack inspection & multi-file regex/text search
- Safe .bak backups before any edit
- Live Gemini AI code generation, refactoring, and Python AST syntax verification
- Git status & safe unittest runner
"""

import ast
import difflib
import os
import re
import shutil
import sys
from datetime import datetime
from typing import Dict, List, Optional

from utils.subprocess_utils import run_safe_command


class DevAssistant:
    def __init__(self, gemini_client=None):
        self.gemini = gemini_client

    def inspect_project(self, project_dir: str, max_files: int = 120) -> Dict:
        root = os.path.expanduser(project_dir)
        if not os.path.isdir(root):
            return {"ok": False, "error": f"Project folder not found: {root}"}

        files: List[str] = []
        exts: Dict[str, int] = {}
        for dp, dirs, fnames in os.walk(root):
            dirs[:] = [d for d in dirs if d not in (".git", "node_modules", "__pycache__", ".venv", "vendor")]
            for f in fnames:
                rel = os.path.relpath(os.path.join(dp, f), root)
                files.append(rel)
                ext = os.path.splitext(f)[1].lower() or "(no_ext)"
                exts[ext] = exts.get(ext, 0) + 1
                if len(files) >= max_files:
                    break
            if len(files) >= max_files:
                break

        stack: List[str] = []
        if os.path.exists(os.path.join(root, "artisan")) or ".php" in exts:
            stack.append("PHP / Laravel" if os.path.exists(os.path.join(root, "artisan")) else "PHP")
        if ".py" in exts:
            stack.append("Python")
        if ".js" in exts or ".html" in exts or ".css" in exts:
            stack.append("Web (HTML/CSS/JS)")
        if ".sql" in exts:
            stack.append("SQL")

        return {
            "ok": True,
            "root": root,
            "detected_stack": stack or ["General"],
            "file_count": len(files),
            "extensions": exts,
            "sample_files": files[:40],
        }

    def search_code(self, project_dir: str, pattern: str, max_matches: int = 40) -> Dict:
        root = os.path.expanduser(project_dir)
        if not os.path.isdir(root):
            return {"ok": False, "error": f"Project folder not found: {root}", "matches": []}
        try:
            rx = re.compile(pattern, re.IGNORECASE)
        except re.error:
            rx = re.compile(re.escape(pattern), re.IGNORECASE)

        matches: List[Dict] = []
        code_exts = {".py", ".js", ".ts", ".tsx", ".jsx", ".php", ".html", ".css", ".sql", ".md", ".json", ".bat", ".ps1"}
        for dp, dirs, fnames in os.walk(root):
            dirs[:] = [d for d in dirs if d not in (".git", "node_modules", "__pycache__", ".venv", "vendor")]
            for fn in fnames:
                if os.path.splitext(fn)[1].lower() not in code_exts:
                    continue
                fpath = os.path.join(dp, fn)
                try:
                    with open(fpath, "r", encoding="utf-8", errors="replace") as fh:
                        for lineno, line in enumerate(fh, start=1):
                            if rx.search(line):
                                matches.append({
                                    "file": os.path.relpath(fpath, root),
                                    "line": lineno,
                                    "text": line.strip()[:160],
                                })
                                if len(matches) >= max_matches:
                                    return {"ok": True, "root": root, "pattern": pattern, "matches": matches}
                except OSError:
                    continue
        return {"ok": True, "root": root, "pattern": pattern, "matches": matches}

    def preview_diff(self, original_text: str, updated_text: str, filename: str = "file.py", max_lines: int = 80) -> str:
        lines = list(
            difflib.unified_diff(
                (original_text or "").splitlines(),
                (updated_text or "").splitlines(),
                fromfile=f"a/{filename}",
                tofile=f"b/{filename}",
                lineterm="",
            )
        )
        return "\n".join(lines[:max_lines])

    def backup_file(self, file_path: str) -> str:
        if not os.path.exists(file_path):
            return ""
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        bak_path = f"{file_path}.bak_{ts}"
        shutil.copy2(file_path, bak_path)
        return bak_path

    def generate_code(
        self,
        prompt: str,
        language: str = "Auto",
        output_path: str = "",
        gemini_client=None,
    ) -> Dict:
        client = gemini_client or self.gemini
        if client is None or not getattr(client, "has_api_key", lambda: False)():
            return {"ok": False, "error": "AI Brain configured nahi hai; Settings mein key save karein."}

        is_auto = not language or language.lower().startswith("auto")
        if is_auto:
            sys_p = (
                "You are ARIA Pro Dev Coder. Automatically detect the best programming language or web stack "
                "(Python, HTML/CSS/JS, PHP/Laravel, JavaScript, TypeScript, Bash, SQL, etc.) for the user's request. "
                "Write clean, complete, production-grade code. Return ONLY the code inside a single fenced code block "
                "with the language tag (e.g. ```python, ```html, ```php, ```javascript)."
            )
        else:
            sys_p = (
                f"You are ARIA Pro Dev Coder. Write clean, complete, production-grade {language} code. "
                "Return ONLY the complete code inside a single fenced code block."
            )

        ext_map = {
            "python": "py", "py": "py",
            "html": "html", "htm": "html",
            "php": "php", "laravel": "php",
            "javascript": "js", "js": "js",
            "typescript": "ts", "ts": "ts",
            "css": "css",
            "bash": "sh", "sh": "sh", "shell": "sh",
            "sql": "sql", "json": "json",
        }
        try:
            raw, model_used = client.generate_code(sys_p, prompt, temperature=0.2)
            m = re.search(r"```([a-zA-Z0-9_+-]*)\s*(.*?)```", raw, flags=re.S)
            tag = (m.group(1) or "").strip().lower() if m else ""
            code = (m.group(2) if m else raw).strip()

            if not is_auto:
                detected_lang = language.lower().split("/")[0].strip().split()[0]
            elif tag:
                detected_lang = tag
            elif "<!doctype html" in code.lower() or "<html" in code.lower():
                detected_lang = "html"
            elif "<?php" in code:
                detected_lang = "php"
            elif "def " in code or "import " in code:
                detected_lang = "python"
            else:
                detected_lang = "javascript" if ("function " in code or "const " in code) else "text"

            if detected_lang in ("python", "py"):
                ast.parse(code)
            ext = ext_map.get(detected_lang, "txt")

            if output_path:
                target = os.path.expanduser(output_path)
                os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
                if os.path.exists(target):
                    self.backup_file(target)
                with open(target, "w", encoding="utf-8") as fh:
                    fh.write(code + "\n")
            return {
                "ok": True,
                "code": code,
                "language": detected_lang,
                "ext": ext,
                "model": model_used,
                "output_path": output_path,
            }
        except Exception as exc:
            return {"ok": False, "error": f"Code generation error: {exc}"}

    def review_and_fix_file(
        self,
        file_path: str,
        instruction: str,
        gemini_client=None,
        apply_changes: bool = True,
    ) -> Dict:
        target = os.path.expanduser(file_path)
        if not os.path.exists(target):
            return {"ok": False, "error": f"File not found: {target}"}
        client = gemini_client or self.gemini
        if client is None or not getattr(client, "has_api_key", lambda: False)():
            return {"ok": False, "error": "Gemini API key configured nahi hai."}

        with open(target, "r", encoding="utf-8", errors="replace") as fh:
            orig = fh.read(28000)

        sys_p = (
            "You are ARIA Pro Senior Code Reviewer & Refactorer. "
            "Fix or upgrade the provided file strictly per instruction. Return ONLY the complete updated file code."
        )
        try:
            raw, model_used = client.generate_code(
                sys_p,
                f"File: {os.path.basename(target)}\nInstruction: {instruction}\n\nOriginal Code:\n```\n{orig}\n```",
                temperature=0.18,
            )
            m = re.search(r"```[a-zA-Z0-9_+-]*\s*(.*?)```", raw, flags=re.S)
            updated = m.group(1).strip() if m else raw.strip()
            if target.lower().endswith(".py"):
                ast.parse(updated)
            bak = ""
            if apply_changes:
                bak = self.backup_file(target)
                with open(target, "w", encoding="utf-8") as fh:
                    fh.write(updated + "\n")
            return {"ok": True, "file": target, "backup": bak, "model": model_used, "code": updated}
        except Exception as exc:
            return {"ok": False, "error": f"Review/fix failed: {exc}"}

    def git_status(self, project_dir: str) -> Dict:
        root = os.path.expanduser(project_dir)
        res = run_safe_command(["git", "status", "--short", "--branch"], cwd=root, timeout=15.0)
        return {"ok": res.ok, "output": (res.stdout or res.stderr).strip()}

    def run_python_tests(self, project_dir: str, test_dir: str = "tests") -> Dict:
        root = os.path.expanduser(project_dir)
        res = run_safe_command([sys.executable, "-m", "unittest", "discover", "-s", test_dir, "-v"], cwd=root, timeout=60.0)
        return {
            "ok": res.ok,
            "returncode": res.returncode,
            "stdout": res.stdout[-2000:],
            "stderr": res.stderr[-2000:],
        }
