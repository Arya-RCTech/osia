"""
delete_ops.py — Single and batch file/directory deletion operations for OSIA.
Part of §2A File Operations from 6_Tools_Implementation_Plan.md.
"""

import os
import shutil
from pathlib import Path
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field

try:
    from tools.fs_common import (
        _resolve_with_user_fallbacks,
        _build_dir_index,
        _resolve_batch_source,
    )
except ImportError:
    from fs_common import (  # type: ignore[import-not-found]
        _resolve_with_user_fallbacks,
        _build_dir_index,
        _resolve_batch_source,
    )


# ── Pydantic Schemas ────────────────────────────────────────────────────────

class DeleteFileSchema(BaseModel):
    path: str = Field(description="Path to the file or directory to delete.")


class BatchDeleteFilesSchema(BaseModel):
    paths: List[str] = Field(
        description="List of file or empty directory paths to delete."
    )
    base_dir: Optional[str] = Field(
        default=None,
        description="Optional base directory for resolving relative filenames.",
    )


# ── Tool Implementations ────────────────────────────────────────────────────

def delete_file(path: str) -> Dict[str, Any]:
    """Permanently deletes a file, symlink, or directory."""
    try:
        resolved = Path(os.path.expandvars(os.path.expanduser(path))).resolve()
        # Handle symlinks even if target is broken
        if not resolved.exists() and not os.path.islink(resolved):
            return {"ok": False, "error": f"Path '{path}' does not exist."}

        if resolved.is_dir() and not os.path.islink(resolved):
            shutil.rmtree(str(resolved))
        else:
            resolved.unlink()

        return {"ok": True, "deleted_path": str(resolved)}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def batch_delete_files(paths: List[str], base_dir: Optional[str] = None) -> Dict[str, Any]:
    """
    Permanently deletes multiple files or directories in a single call,
    guarding system/home roots against accidental deletion.
    """
    try:
        if not paths:
            return {"ok": False, "error": "No paths provided for deletion.", "deleted_count": 0, "deleted_paths": [], "errors": []}

        base_path: Optional[Path] = None
        dir_index: Optional[Dict[str, Any]] = None
        if base_dir:
            base_path = _resolve_with_user_fallbacks(base_dir)
            if not base_path.exists() or not base_path.is_dir():
                return {"ok": False, "error": f"Base directory '{base_dir}' does not exist.", "deleted_count": 0, "deleted_paths": [], "errors": []}
            dir_index = _build_dir_index(base_path)

        protected = {
            Path("/").resolve(),
            Path("/home").resolve(),
            Path.home().resolve(),
            Path("/etc").resolve(),
            Path("/usr").resolve(),
            Path("/var").resolve(),
            Path("/bin").resolve(),
            Path("/sbin").resolve(),
            Path("/lib").resolve(),
            Path("/lib64").resolve(),
            Path("/boot").resolve(),
            Path("/opt").resolve(),
            Path("/root").resolve(),
            Path("/proc").resolve(),
            Path("/sys").resolve(),
            Path("/dev").resolve(),
            Path("/run").resolve(),
        }
        if os.name == "nt":
            protected.add(Path.home().resolve().parent)
            for env_var in ("SystemRoot", "ProgramFiles", "ProgramFiles(x86)", "ProgramData"):
                env_val = os.environ.get(env_var)
                if env_val:
                    try:
                        protected.add(Path(env_val).resolve())
                    except Exception:
                        pass
            for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
                drv = f"{letter}:\\"
                if os.path.exists(drv):
                    try:
                        protected.add(Path(drv).resolve())
                    except Exception:
                        pass
        if base_path is not None:
            protected.add(base_path.resolve())
        protected_norm = {os.path.normcase(str(p)) for p in protected}

        seen_targets = set()
        deleted_paths: List[str] = []
        errors: List[str] = []

        for raw_p in paths:
            target, err = _resolve_batch_source(
                str(raw_p), base_path, dir_index, allow_fuzzy=False
            )
            if err or target is None:
                errors.append(err or f"Path '{raw_p}' does not exist.")
                continue

            key = str(target) if os.path.islink(target) else str(target.resolve())
            if key in seen_targets:
                continue
            seen_targets.add(key)

            if not os.path.islink(target) and os.path.normcase(str(target.resolve())) in protected_norm:
                errors.append(f"Refusing to delete protected directory '{target.resolve()}'.")
                continue

            try:
                if os.path.islink(target) or target.is_file():
                    target.unlink()
                elif target.is_dir():
                    if not any(os.scandir(target)):
                        target.rmdir()
                    else:
                        shutil.rmtree(str(target))
                else:
                    target.unlink()
                deleted_paths.append(key)
            except Exception as exc:
                errors.append(f"Failed to delete '{raw_p}': {exc}")

        return {
            "ok": (len(deleted_paths) > 0) and (len(errors) == 0),
            "deleted_count": len(deleted_paths),
            "deleted_paths": deleted_paths,
            "errors": errors,
        }
    except Exception as e:
        return {"ok": False, "error": str(e), "deleted_count": 0, "deleted_paths": [], "errors": [str(e)]}
