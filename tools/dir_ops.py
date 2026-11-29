"""
dir_ops.py — Directory listing and creation tools for OSIA.
Extracted from file_ops.py (§2A File Operations).
"""

import os
from pathlib import Path
from typing import Any, Dict, List
from pydantic import BaseModel, Field

try:
    from tools.fs_common import NOISY_DIRS
except ImportError:
    from fs_common import NOISY_DIRS  # type: ignore[import-not-found]

try:
    from tools.search_ops import find_files
except ImportError:
    from search_ops import find_files  # type: ignore[import-not-found]


# ── Pydantic Schemas ────────────────────────────────────────────────────────

class ListDirectorySchema(BaseModel):
    path: str = Field(default="~", description="Directory path to list. Defaults to home directory '~'.")
    recursive: bool = Field(default=False, description="Whether to recursively list all subdirectories.")


class CreateDirectorySchema(BaseModel):
    path: str = Field(description="Directory path to create.")


# ── Tool Implementations ────────────────────────────────────────────────────

def list_directory(path: str = "~", recursive: bool = False) -> Dict[str, Any]:
    """Lists files and directories in a given path."""
    try:
        raw_resolved = Path(os.path.expandvars(os.path.expanduser(path))).resolve()
        resolved_path = raw_resolved
        resolved_from = None

        if not resolved_path.exists() or not resolved_path.is_dir():
            # If path does not exist directly, try resolving against common user directories
            candidate_roots = [
                Path.home(),
                Path.home() / "Desktop",
                Path.home() / "Documents",
                Path.home() / "Downloads"
            ]
            found = False
            for c_root in candidate_roots:
                target = c_root / path
                if target.exists() and target.is_dir():
                    resolved_path = target.resolve()
                    resolved_from = path
                    found = True
                    break

            if not found:
                # Try finding matching directory via quick find_files search
                search_res = find_files(pattern=path, root=str(Path.home()), max_results=5)
                matching_dirs = [m for m in search_res.get("matches", []) if os.path.isdir(m)]
                if matching_dirs:
                    resolved_path = Path(matching_dirs[0]).resolve()
                    resolved_from = path
                    found = True

            if not found:
                if not raw_resolved.exists():
                    return {"error": f"Path '{path}' does not exist."}
                if not raw_resolved.is_dir():
                    return {"error": f"Path '{path}' is not a directory."}

        files: List[str] = []
        dirs: List[str] = []
        truncated = False

        if not recursive:
            with os.scandir(resolved_path) as it:
                for entry in it:
                    try:
                        if entry.is_dir():
                            dirs.append(entry.name)
                        else:
                            files.append(entry.name)
                    except OSError:
                        continue
        else:
            total_items = 0
            MAX_RECURSIVE_ITEMS = 500
            for root, d_names, f_names in os.walk(resolved_path):
                # Prune noisy directories in-place
                d_names[:] = [d for d in d_names if d not in NOISY_DIRS]
                rel_root = os.path.relpath(root, resolved_path)
                for d in sorted(d_names):
                    d_path = d if rel_root == "." else os.path.join(rel_root, d)
                    dirs.append(d_path)
                    total_items += 1
                    if total_items >= MAX_RECURSIVE_ITEMS:
                        truncated = True
                        break
                if truncated:
                    break
                for f in sorted(f_names):
                    f_path = f if rel_root == "." else os.path.join(rel_root, f)
                    files.append(f_path)
                    total_items += 1
                    if total_items >= MAX_RECURSIVE_ITEMS:
                        truncated = True
                        break
                if truncated:
                    break

        files.sort()
        dirs.sort()
        res = {
            "files": files,
            "dirs": dirs,
            "file_count": len(files),
            "dir_count": len(dirs),
            "path": str(resolved_path)
        }
        if resolved_from:
            res["resolved_from"] = resolved_from
        if recursive:
            res["truncated"] = truncated
        return res
    except Exception as e:
        return {"error": str(e)}


def create_directory(path: str) -> Dict[str, Any]:
    """Creates a directory and any intermediate parent directories."""
    try:
        resolved = Path(os.path.expandvars(os.path.expanduser(path))).resolve()
        resolved.mkdir(parents=True, exist_ok=True)
        return {"ok": True, "path": str(resolved)}
    except Exception as e:
        return {"ok": False, "error": str(e)}
