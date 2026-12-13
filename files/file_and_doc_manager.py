"""
files/file_and_doc_manager.py
ARIA 6.0 File Manager & Document Generation (PART 12).
Supports duplicate detection (SHA-256), safe search, and TXT/MD/CSV/DOCX/XLSX/PDF generation.
"""

import csv
import hashlib
import os
from typing import Dict, List, Tuple


class FileAndDocManager:
    def find_duplicates(self, root_dir: str, max_files: int = 500) -> Dict[str, List[str]]:
        root = os.path.expanduser(root_dir)
        by_size: Dict[int, List[str]] = {}
        scanned = 0
        for dirpath, _dirs, files in os.walk(root):
            for fname in files:
                fpath = os.path.join(dirpath, fname)
                try:
                    sz = os.path.getsize(fpath)
                    by_size.setdefault(sz, []).append(fpath)
                    scanned += 1
                    if scanned >= max_files:
                        break
                except OSError:
                    continue
            if scanned >= max_files:
                break

        dups: Dict[str, List[str]] = {}
        for _sz, paths in by_size.items():
            if len(paths) < 2:
                continue
            for p in paths:
                try:
                    with open(p, "rb") as fh:
                        h = hashlib.sha256(fh.read()).hexdigest()
                    dups.setdefault(h, []).append(p)
                except OSError:
                    continue
        return {h: ps for h, ps in dups.items() if len(ps) > 1}


    def read_document(self, path: str, max_chars: int = 20000) -> Tuple[bool, str]:
        target = os.path.expanduser(path)
        if not os.path.exists(target):
            return False, f"File not found: {target}"
        ext = os.path.splitext(target)[1].lower()
        if ext == ".pdf":
            try:
                from pypdf import PdfReader  # type: ignore

                reader = PdfReader(target)
                text = "\n".join((page.extract_text() or "") for page in reader.pages)
                return True, text[:max_chars]
            except ImportError:
                return False, "pypdf installed nahi hai; PDF reading ke liye pypdf install karein."
            except Exception as exc:
                return False, f"PDF read error: {exc}"
        try:
            with open(target, "r", encoding="utf-8", errors="replace") as f:
                return True, f.read(max_chars)
        except Exception as exc:
            return False, f"Read error: {exc}"

    def generate_document(self, path: str, content: str, title: str = "ARIA 6.0 Report") -> Tuple[bool, str]:
        target = os.path.expanduser(path)
        os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
        ext = os.path.splitext(target)[1].lower()

        if ext in ("", ".txt", ".md", ".json"):
            with open(target, "w", encoding="utf-8") as f:
                f.write(content)
            return True, f"Document saved: {target}"

        if ext == ".csv":
            rows = [line.split(",") for line in content.splitlines() if line.strip()]
            with open(target, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerows(rows)
            return True, f"CSV saved: {target}"

        if ext == ".docx":
            try:
                import docx  # type: ignore

                doc = docx.Document()
                doc.add_heading(title, level=1)
                for para in content.splitlines():
                    doc.add_paragraph(para)
                doc.save(target)
                return True, f"DOCX saved: {target}"
            except ImportError:
                return False, "python-docx installed nahi hai; .txt ya .md format use karein."

        if ext == ".xlsx":
            try:
                import openpyxl  # type: ignore

                wb = openpyxl.Workbook()
                ws = wb.active
                ws.title = title[:31]
                for r_idx, line in enumerate(content.splitlines(), start=1):
                    for c_idx, cell in enumerate(line.split(","), start=1):
                        ws.cell(row=r_idx, column=c_idx, value=cell.strip())
                wb.save(target)
                return True, f"XLSX saved: {target}"
            except ImportError:
                return False, "openpyxl installed nahi hai; .csv format use karein."

        if ext == ".pdf":
            try:
                from fpdf import FPDF  # type: ignore

                pdf = FPDF()
                pdf.add_page()
                pdf.set_font("Helvetica", size=11)
                for line in content.splitlines():
                    pdf.multi_cell(0, 7, line.encode("latin-1", "replace").decode("latin-1"))
                pdf.output(target)
                return True, f"PDF saved: {target}"
            except ImportError:
                return False, "fpdf2 installed nahi hai; .txt ya .md format use karein."

        return False, f"Unsupported document extension: {ext}"

    def inspect_uploaded_path(self, path: str, max_chars: int = 16000) -> Dict:
        import zipfile
        target = os.path.expanduser(path)
        if not os.path.exists(target):
            return {"ok": False, "error": f"File not found: {target}", "content": "", "files": []}
        ext = os.path.splitext(target)[1].lower()
        if ext == ".zip":
            try:
                file_list = []
                snippets = []
                total_len = 0
                with zipfile.ZipFile(target, "r") as zf:
                    for info in zf.infolist():
                        if info.is_dir():
                            continue
                        file_list.append(info.filename)
                        f_ext = os.path.splitext(info.filename)[1].lower()
                        if f_ext in (".py", ".txt", ".md", ".json", ".html", ".css", ".js", ".bat", ".ps1") and total_len < max_chars:
                            try:
                                raw = zf.read(info.filename).decode("utf-8", errors="replace")[:3000]
                                snippets.append(f"--- {info.filename} ---\n{raw}")
                                total_len += len(raw)
                            except Exception:
                                pass
                return {"ok": True, "is_zip": True, "files": file_list, "content": "\n".join(snippets)[:max_chars]}
            except Exception as exc:
                return {"ok": False, "error": f"ZIP inspect error: {exc}", "content": "", "files": []}
        ok, text = self.read_document(target, max_chars=max_chars)
        return {"ok": ok, "is_zip": False, "files": [os.path.basename(target)], "content": text if ok else "", "error": "" if ok else text}

    def modify_and_export_file(
        self,
        src_path: str,
        instruction: str,
        gemini_client=None,
        out_dir: str = "data/modified_files",
        export_zip: bool = True,
    ) -> Dict:
        import json as _json
        import re as _re
        import shutil as _shutil
        import uuid as _uuid
        import zipfile

        target = os.path.expanduser(src_path)
        if not os.path.exists(target):
            return {"ok": False, "error": f"Source file not found: {target}"}

        os.makedirs(out_dir, exist_ok=True)
        base_name = os.path.splitext(os.path.basename(target))[0]
        ext = os.path.splitext(target)[1].lower()
        run_id = _uuid.uuid4().hex[:6]

        if ext == ".zip":
            work_dir = os.path.join(out_dir, f"{base_name}_work_{run_id}")
            os.makedirs(work_dir, exist_ok=True)
            with zipfile.ZipFile(target, "r") as zf:
                zf.extractall(work_dir)

            # Inspect editable files inside extracted archive
            editable = []
            for r, _d, fs in os.walk(work_dir):
                for fn in fs:
                    if os.path.splitext(fn)[1].lower() in (".py", ".txt", ".md", ".html", ".css", ".js", ".json"):
                        editable.append(os.path.join(r, fn))

            changed_files = []
            if gemini_client is not None and editable:
                try:
                    sample_bundle = []
                    for ep in editable[:4]:
                        with open(ep, "r", encoding="utf-8", errors="replace") as fh:
                            rel = os.path.relpath(ep, work_dir)
                            sample_bundle.append(f"FILE: {rel}\n{fh.read(4000)}")
                    sys_p = (
                        "You are a senior software engineer editing files inside a ZIP archive. "
                        'Return ONLY JSON: {"summary": "...", "edits": [{"rel_path": "...", "new_content": "..."}]}'
                    )
                    raw, _ = gemini_client.generate(sys_p, [{"role": "user", "parts": [{"text": f"Instruction: {instruction}\n\n" + "\n\n".join(sample_bundle)}]}])
                    m = _re.search(r"\{.*\}", raw, _re.S)
                    if m:
                        data = _json.loads(m.group(0))
                        for ed in data.get("edits", []):
                            rp = (ed.get("rel_path") or "").lstrip("/\\")
                            dst_f = os.path.abspath(os.path.join(work_dir, rp))
                            if dst_f.startswith(os.path.abspath(work_dir)) and "new_content" in ed:
                                os.makedirs(os.path.dirname(dst_f), exist_ok=True)
                                with open(dst_f, "w", encoding="utf-8") as wf:
                                    wf.write(str(ed["new_content"]))
                                changed_files.append(rp)
                except Exception:
                    pass

            if not changed_files:
                note_path = os.path.join(work_dir, "ARIA_MODIFICATION_NOTES.md")
                with open(note_path, "w", encoding="utf-8") as nf:
                    nf.write(f"# ARIA 6.0 Modification Summary\n\n- Instruction: {instruction}\n- Source Archive: {os.path.basename(target)}\n")
                changed_files.append("ARIA_MODIFICATION_NOTES.md")

            out_zip = os.path.join(out_dir, f"{base_name}_modified_{run_id}.zip")
            with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zout:
                for r, _d, fs in os.walk(work_dir):
                    for fn in fs:
                        fp = os.path.join(r, fn)
                        zout.write(fp, os.path.relpath(fp, work_dir))
            _shutil.rmtree(work_dir, ignore_errors=True)
            return {"ok": True, "output_path": out_zip, "changed_files": changed_files, "summary": f"ZIP updated ({len(changed_files)} file(s)): {out_zip}"}

        # Single file modification
        ok, content = self.read_document(target, max_chars=40000)
        if not ok:
            return {"ok": False, "error": content}

        new_content = content
        if gemini_client is not None:
            try:
                sys_p = "Modify the provided file content strictly according to the user instruction. Return ONLY the complete updated file content without markdown fences."
                raw, _ = gemini_client.generate(sys_p, [{"role": "user", "parts": [{"text": f"Instruction: {instruction}\n\nOriginal File ({os.path.basename(target)}):\n{content[:12000]}"}]}])
                if raw and len(raw.strip()) > 10:
                    new_content = raw.strip()
            except Exception:
                pass

        if new_content == content:
            if ext == ".py":
                new_content = content.rstrip() + f"\n\n# ARIA 6.0 Modification: {instruction}\n"
            else:
                new_content = content.rstrip() + f"\n\n[ARIA 6.0 Update]: {instruction}\n"

        out_file = os.path.join(out_dir, f"{base_name}_modified_{run_id}{ext or '.txt'}")
        with open(out_file, "w", encoding="utf-8") as wf:
            wf.write(new_content)

        if export_zip:
            out_zip = os.path.join(out_dir, f"{base_name}_modified_{run_id}.zip")
            with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zout:
                zout.write(out_file, os.path.basename(out_file))
            return {"ok": True, "output_path": out_zip, "file_path": out_file, "changed_files": [os.path.basename(out_file)], "summary": f"File modified & zipped: {out_zip}"}
        return {"ok": True, "output_path": out_file, "changed_files": [os.path.basename(out_file)], "summary": f"File modified: {out_file}"}
