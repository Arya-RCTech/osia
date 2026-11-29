"""
write_ops.py — File writing and exact-text patching tools for OSIA.
Extracted from file_ops.py (§2A File Operations).
"""

import os
from pathlib import Path
from typing import Any, Dict
from pydantic import BaseModel, Field


# ── Pydantic Schemas ────────────────────────────────────────────────────────

class WriteFileSchema(BaseModel):
    path: str = Field(description="Path to the file to write.")
    content: str = Field(description="Text content to write to the file.")
    mode: str = Field(default="overwrite", description="Write mode: 'overwrite' (default) or 'append'.")


class PatchFileSchema(BaseModel):
    path: str = Field(description="Path to the file to patch.")
    old_text: str = Field(description="Exact existing text snippet to replace.")
    new_text: str = Field(description="New text replacement snippet.")


# ── Tool Implementations ────────────────────────────────────────────────────

def write_file(path: str, content: str, mode: str = "overwrite") -> Dict[str, Any]:
    """Writes or appends text content to a file."""
    try:
        resolved = Path(os.path.expandvars(os.path.expanduser(path))).resolve()
        resolved.parent.mkdir(parents=True, exist_ok=True)
        file_mode = "a" if mode.lower() == "append" else "w"
        with open(resolved, file_mode, encoding="utf-8") as f:
            f.write(content)
        return {
            "ok": True,
            "path": str(resolved),
            "bytes_written": len(content.encode("utf-8")),
            "mode": mode
        }
    except Exception as e:
        return {"ok": False, "error": str(e)}


def patch_file(path: str, old_text: str, new_text: str) -> Dict[str, Any]:
    """Replaces exact occurrences of old_text with new_text in a file."""
    try:
        resolved = Path(os.path.expandvars(os.path.expanduser(path))).resolve()
        if not resolved.exists():
            return {"ok": False, "error": f"File '{path}' does not exist."}
        if not resolved.is_file():
            return {"ok": False, "error": f"Path '{path}' is not a file."}

        content = resolved.read_text(encoding="utf-8", errors="replace")
        if old_text not in content:
            return {"ok": False, "error": "Target old_text not found in file."}

        count = content.count(old_text)
        new_content = content.replace(old_text, new_text)
        resolved.write_text(new_content, encoding="utf-8")
        return {
            "ok": True,
            "path": str(resolved),
            "replacements": count
        }
    except Exception as e:
        return {"ok": False, "error": str(e)}
