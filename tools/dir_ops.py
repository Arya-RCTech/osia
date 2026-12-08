"""
dir_ops.py — Directory listing and creation tools for OSIA.
Extracted from file_ops.py (§2A File Operations).
"""

import os
from pathlib import Path
from typing import Any, Dict, List
from pydantic import BaseModel, Field

try:
    from tools.fs_common import NOISY_DIRS, get_global_search_roots
except ImportError:
    from fs_common import NOISY_DIRS, get_global_search_roots  # type: ignore[import-not-found]


def _find_exact_folder_in_user_roots(folder_name: str, max_depth: int = 2) -> Path | None:
    """Strictly match a bare folder name (case-insensitive) inside user/media roots.

    Never searches hidden directories (e.g. .vscode, .local, .config) or NOISY_DIRS,
    and never does loose token/substring matching that could return IDE extensions.
    """
    target_cf = folder_name.strip().casefold()
    if not target_cf:
        return None

    home = Path.home()
    roots: List[Path] = [
        home,
        home / "Desktop",
        home / "Documents",
        home / "Downloads",
        home / "Music",
        home / "Pictures",
        home / "Videos",
    ]
    for extra in get_global_search_roots():
        p = Path(extra)
        if p not in roots:
            roots.append(p)

    seen: set[str] = set()
    for base in roots:
        if not base.exists() or not base.is_dir():
            continue
        base_str = str(base.resolve())
        if base_str in seen:
            continue
        seen.add(base_str)

        # Depth 1 & Depth 2 BFS (pruning hidden dirs & NOISY_DIRS)
        frontier: List[tuple[Path, int]] = [(base, 0)]
        while frontier:
            curr, depth = frontier.pop(0)
            if depth >= max_depth:
                continue
            try:
                with os.scandir(curr) as it:
                    for entry in it:
                        try:
                            if not entry.is_dir(follow_symlinks=False):
                                continue
                        except OSError:
                            continue
                        name = entry.name
                        if name.startswith(".") or name in NOISY_DIRS:
                            continue
                        if name.casefold() == target_cf:
                            return Path(entry.path).resolve()
                        if depth + 1 < max_depth:
                            frontier.append((Path(entry.path), depth + 1))
            except OSError:
                continue
    return None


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
        raw_input = (path or "~").strip()
        expanded_input = os.path.expandvars(os.path.expanduser(raw_input))
        raw_resolved = Path(expanded_input).resolve()
        resolved_path = raw_resolved
        resolved_from = None

        if not resolved_path.exists() or not resolved_path.is_dir():
            is_abs = os.path.isabs(expanded_input)
            has_sep = ("/" in raw_input) or ("\\" in raw_input)
            found = False

            if not is_abs:
                # Try resolving relative paths against standard user directories first
                home = Path.home()
                candidate_roots = [
                    home,
                    home / "Desktop",
                    home / "Documents",
                    home / "Downloads",
                    home / "Music",
                    home / "Pictures",
                    home / "Videos",
                ]
                for c_root in candidate_roots:
                    target = c_root / raw_input
                    if target.exists() and target.is_dir():
                        resolved_path = target.resolve()
                        resolved_from = path
                        found = True
                        break

                # For a bare folder name (no slashes), allow exact case-insensitive match
                # inside user workspace/media roots only (never hidden IDE/extension dirs).
                if not found and not has_sep:
                    strict_match = _find_exact_folder_in_user_roots(raw_input, max_depth=2)
                    if strict_match is not None:
                        resolved_path = strict_match
                        resolved_from = path
                        found = True

            if not found:
                if not raw_resolved.exists():
                    err_payload: Dict[str, Any] = {"error": f"Path '{path}' does not exist."}
                    parent = raw_resolved.parent
                    if parent != raw_resolved and parent.exists() and parent.is_dir():
                        try:
                            siblings = sorted(
                                e.name for e in os.scandir(parent)
                                if e.is_dir(follow_symlinks=False)
                                and not e.name.startswith(".")
                                and e.name not in NOISY_DIRS
                            )[:20]
                            if siblings:
                                err_payload["parent_path"] = str(parent)
                                err_payload["available_dirs"] = siblings
                        except OSError:
                            pass
                    return err_payload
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
