"""
move_copy_ops.py — File and directory move, copy, and rename operations for OSIA.
Part of §2A File Operations from 6_Tools_Implementation_Plan.md.
"""

import os
import shutil
from pathlib import Path
from typing import Dict, Any
from pydantic import BaseModel, Field


# ── Pydantic Schemas ────────────────────────────────────────────────────────

class MoveFileSchema(BaseModel):
    src: str = Field(description="Source file or directory path.")
    dst: str = Field(description="Destination path or new name.")


class CopyFileSchema(BaseModel):
    src: str = Field(description="Source file or directory path.")
    dst: str = Field(description="Destination file or directory path.")


class RenameFileSchema(BaseModel):
    path: str = Field(description="Path to the file or directory to rename.")
    new_name: str = Field(description="New file name or destination path.")


# ── Tool Implementations ────────────────────────────────────────────────────

def move_file(src: str, dst: str) -> Dict[str, Any]:
    """Moves or renames a file or directory from src to dst."""
    try:
        src_resolved = Path(os.path.expandvars(os.path.expanduser(src))).resolve()
        if not src_resolved.exists():
            return {"ok": False, "error": f"Source path '{src}' does not exist."}

        # If dst is a pure filename without path separators and not a dir in cwd, rename in-place
        if "/" not in dst and "\\" not in dst and not (Path.cwd() / dst).is_dir():
            target = src_resolved.parent / dst
        else:
            dst_resolved = Path(os.path.expandvars(os.path.expanduser(dst))).resolve()
            # If dst exists and is a directory, the file/dir will be moved inside dst
            if dst_resolved.exists() and dst_resolved.is_dir():
                target = dst_resolved / src_resolved.name
            else:
                target = dst_resolved
                target.parent.mkdir(parents=True, exist_ok=True)

        new_path = shutil.move(str(src_resolved), str(target))
        return {"ok": True, "new_path": str(Path(new_path).resolve())}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def copy_file(src: str, dst: str) -> Dict[str, Any]:
    """Copies a file or directory from src to dst."""
    try:
        src_resolved = Path(os.path.expandvars(os.path.expanduser(src))).resolve()
        dst_resolved = Path(os.path.expandvars(os.path.expanduser(dst))).resolve()

        if not src_resolved.exists():
            return {"ok": False, "error": f"Source path '{src}' does not exist."}

        if src_resolved.is_dir():
            shutil.copytree(str(src_resolved), str(dst_resolved), dirs_exist_ok=True)
            return {"ok": True, "new_path": str(dst_resolved)}
        else:
            if dst_resolved.exists() and dst_resolved.is_dir():
                target = dst_resolved / src_resolved.name
            else:
                target = dst_resolved
                target.parent.mkdir(parents=True, exist_ok=True)
            res = shutil.copy2(str(src_resolved), str(target))
            return {"ok": True, "new_path": str(Path(res).resolve())}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def rename_file(path: str, new_name: str) -> Dict[str, Any]:
    """Renames a file or directory (delegates to move_file)."""
    return move_file(src=path, dst=new_name)
