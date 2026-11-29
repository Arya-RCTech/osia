"""
batch_transfer_ops.py — Batch move/copy file operations for OSIA.
Part of §2A File Operations from 6_Tools_Implementation_Plan.md.
"""

import os
import shutil
from pathlib import Path
from typing import Optional, List, Dict, Any, Literal
from pydantic import BaseModel, Field

try:
    from tools.fs_common import (
        _resolve_with_user_fallbacks,
        _norm_filename,
        _build_dir_index,
        _resolve_batch_source,
    )
except ImportError:
    from fs_common import (  # type: ignore[import-not-found]
        _resolve_with_user_fallbacks,
        _norm_filename,
        _build_dir_index,
        _resolve_batch_source,
    )


# ── Pydantic Schemas ────────────────────────────────────────────────────────

class BatchMoveOrCopySchema(BaseModel):
    operation: Literal["move", "copy"] = Field(
        default="move",
        description="Whether to 'move' or 'copy' the files.",
    )
    base_dir: Optional[str] = Field(
        default=None,
        description="Base directory for relative filenames and destination group folders.",
    )
    groups: Optional[Dict[str, List[str]]] = Field(
        default=None,
        description="Map of destination subfolder -> list of source filenames.",
    )
    items: Optional[List[Dict[str, str]]] = Field(
        default=None,
        description="Fallback list of {'src': '...', 'dst': '...'} mappings.",
    )


# ── Tool Implementation ─────────────────────────────────────────────────────

def batch_move_or_copy(
    operation: Literal["move", "copy"] = "move",
    base_dir: Optional[str] = None,
    groups: Optional[Dict[str, List[str]]] = None,
    items: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """
    Moves or copies multiple files into categorized subfolders or explicit destinations
    in a single call, with deduplication and fuzzy filename matching.
    """
    try:
        op = str(operation or "move").strip().lower()
        if op not in ("move", "copy"):
            return {"ok": False, "error": f"Invalid operation '{operation}'. Expected 'move' or 'copy'."}

        if not groups and not items:
            return {"ok": False, "error": "Either 'groups' or 'items' must be provided."}

        base_path: Optional[Path] = None
        dir_index: Optional[Dict[str, Any]] = None
        if base_dir:
            base_path = _resolve_with_user_fallbacks(base_dir)
            if not base_path.exists() or not base_path.is_dir():
                return {"ok": False, "error": f"Base directory '{base_dir}' does not exist."}
            dir_index = _build_dir_index(base_path)

        seen_sources: Dict[str, str] = {}
        by_group: Dict[str, int] = {}
        errors: List[str] = []
        duplicates_skipped: List[str] = []
        succeeded_count = 0

        if groups:
            for group_name, file_list in groups.items():
                by_group.setdefault(group_name, 0)
                if not isinstance(file_list, list):
                    errors.append(f"Group '{group_name}' must map to a list of filenames.")
                    continue

                exp_group = os.path.expandvars(os.path.expanduser(str(group_name).strip()))
                if base_path is not None and not os.path.isabs(exp_group):
                    dest_dir = (base_path / exp_group).resolve()
                else:
                    dest_dir = Path(exp_group).resolve()

                for raw_file in file_list:
                    src_path, err = _resolve_batch_source(
                        str(raw_file), base_path, dir_index, allow_fuzzy=True, seen_sources=seen_sources
                    )
                    if err or src_path is None:
                        errors.append(err or f"Unable to resolve '{raw_file}'.")
                        continue

                    src_key = str(src_path.resolve())
                    if src_key in seen_sources:
                        prev_group = seen_sources[src_key]
                        if prev_group != group_name:
                            duplicates_skipped.append(
                                f"'{src_path.name}' skipped in '{group_name}' (already assigned to '{prev_group}')"
                            )
                        continue

                    seen_sources[src_key] = group_name
                    try:
                        target = dest_dir / src_path.name
                        if target.resolve() == src_path.resolve():
                            succeeded_count += 1
                            by_group[group_name] += 1
                            continue

                        dest_dir.mkdir(parents=True, exist_ok=True)
                        if op == "move":
                            shutil.move(str(src_path), str(target))
                        else:
                            if src_path.is_dir():
                                shutil.copytree(str(src_path), str(target), dirs_exist_ok=True)
                            else:
                                shutil.copy2(str(src_path), str(target))
                        succeeded_count += 1
                        by_group[group_name] += 1
                    except Exception as exc:
                        errors.append(f"{op} failed for '{src_path.name}': {exc}")

        if items:
            for entry in items:
                if not isinstance(entry, dict):
                    errors.append(f"Invalid item entry {entry!r}; expected dict with 'src' and 'dst'.")
                    continue
                raw_src = entry.get("src") or entry.get("source") or entry.get("from") or entry.get("path")
                raw_dst = (
                    entry.get("dst")
                    or entry.get("destination")
                    or entry.get("dest")
                    or entry.get("to")
                    or entry.get("new_name")
                    or entry.get("target")
                )
                if not raw_src or not raw_dst:
                    errors.append(f"Item missing 'src' or 'dst': {entry!r}")
                    continue

                src_path, err = _resolve_batch_source(
                    str(raw_src), base_path, dir_index, allow_fuzzy=True, seen_sources=seen_sources
                )
                if err or src_path is None:
                    errors.append(err or f"Unable to resolve '{raw_src}'.")
                    continue

                src_key = str(src_path.resolve())
                dst_str = str(raw_dst).strip()
                if src_key in seen_sources:
                    duplicates_skipped.append(
                        f"'{src_path.name}' skipped for '{dst_str}' (already processed in '{seen_sources[src_key]}')"
                    )
                    continue

                seen_sources[src_key] = dst_str
                try:
                    exp_dst = os.path.expandvars(os.path.expanduser(dst_str))
                    if "/" not in dst_str and "\\" not in dst_str and not os.path.isabs(exp_dst):
                        if base_path is not None and (base_path / exp_dst).is_dir():
                            target = (base_path / exp_dst / src_path.name).resolve()
                        else:
                            target = (src_path.parent / exp_dst).resolve()
                    elif base_path is not None and not os.path.isabs(exp_dst):
                        dst_candidate = (base_path / exp_dst).resolve()
                        target = (dst_candidate / src_path.name) if dst_candidate.is_dir() else dst_candidate
                    else:
                        dst_candidate = Path(exp_dst).resolve()
                        target = (dst_candidate / src_path.name) if dst_candidate.is_dir() else dst_candidate

                    if target.resolve() == src_path.resolve():
                        succeeded_count += 1
                        continue

                    target.parent.mkdir(parents=True, exist_ok=True)
                    if op == "move":
                        shutil.move(str(src_path), str(target))
                    else:
                        if src_path.is_dir():
                            shutil.copytree(str(src_path), str(target), dirs_exist_ok=True)
                        else:
                            shutil.copy2(str(src_path), str(target))
                    succeeded_count += 1
                except Exception as exc:
                    errors.append(f"{op} failed for '{src_path.name}' -> '{dst_str}': {exc}")

        count_key = "moved_count" if op == "move" else "copied_count"
        res: Dict[str, Any] = {
            "ok": (succeeded_count > 0) or (len(errors) == 0),
            "operation": op,
            count_key: succeeded_count,
            "by_group": by_group,
            "errors": errors,
        }
        if duplicates_skipped:
            res["duplicates_skipped"] = duplicates_skipped
        if base_path is not None:
            res["base_dir"] = str(base_path)
        return res
    except Exception as e:
        return {"ok": False, "error": str(e)}
