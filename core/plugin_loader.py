"""
core/plugin_loader.py
ARIA 6.0 Pro Self-Describing Plugin Loader (inspired by Mark-LVIII).
Auto-discovers .py plugins in `plugins/` that expose:
  TOOL = {"name": "...", "description": "...", "risk": "LOW|MEDIUM", "required_fields": [...]}
  def handler(action: dict) -> tuple[bool, str]
"""

import importlib.util
import os
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple


@dataclass
class LoadedPlugin:
    name: str
    description: str
    risk: str
    required_fields: List[str]
    handler: Callable[[Dict], Tuple[bool, str]]
    file_path: str


class PluginManager:
    def __init__(self, plugins_dir: str = "plugins", logger=None):
        self.plugins_dir = plugins_dir
        self.logger = logger
        self.plugins: Dict[str, LoadedPlugin] = {}

    def discover_and_load(self) -> Dict[str, LoadedPlugin]:
        self.plugins.clear()
        if not os.path.isdir(self.plugins_dir):
            return self.plugins

        for fname in sorted(os.listdir(self.plugins_dir)):
            if not fname.endswith(".py") or fname.startswith("_"):
                continue
            fpath = os.path.join(self.plugins_dir, fname)
            mod_name = f"aria_plugin_{os.path.splitext(fname)[0]}"
            try:
                spec = importlib.util.spec_from_file_location(mod_name, fpath)
                if spec is None or spec.loader is None:
                    continue
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                tool_meta = getattr(mod, "TOOL", None)
                handler = getattr(mod, "handler", None)
                if not isinstance(tool_meta, dict) or not callable(handler):
                    continue
                tname = str(tool_meta.get("name", "")).strip().lower()
                if not tname:
                    continue
                self.plugins[tname] = LoadedPlugin(
                    name=tname,
                    description=str(tool_meta.get("description", f"Plugin tool {tname}")),
                    risk=str(tool_meta.get("risk", "LOW")).upper(),
                    required_fields=list(tool_meta.get("required_fields") or []),
                    handler=handler,
                    file_path=fpath,
                )
            except Exception as exc:
                if self.logger:
                    self.logger.warning(f"Plugin load skipped ({fname}): {exc}")
        return self.plugins

    def get(self, name: str) -> Optional[LoadedPlugin]:
        return self.plugins.get((name or "").strip().lower())

    def execute(self, name: str, action: Dict) -> Tuple[bool, str]:
        plug = self.get(name)
        if not plug:
            return False, f"Plugin '{name}' not found."
        for req in plug.required_fields:
            if req not in action or action[req] in (None, ""):
                return False, f"Plugin '{name}' missing required field '{req}'."
        try:
            res = plug.handler(action)
            if isinstance(res, tuple) and len(res) >= 2:
                return bool(res[0]), str(res[1])
            return True, str(res)
        except Exception as exc:
            return False, f"Plugin '{name}' error: {exc}"

    def list_summary(self) -> List[Dict]:
        return [
            {"name": p.name, "description": p.description, "risk": p.risk, "file": os.path.basename(p.file_path)}
            for p in self.plugins.values()
        ]
