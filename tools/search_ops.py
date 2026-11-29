"""
search_ops.py — Cross-partition file discovery and content grep tools for OSIA.
Extracted from file_ops.py (§2A File Operations).
"""

import fnmatch
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

try:
    from tools.fs_common import (
        NOISY_DIRS,
        _get_dir_summary,
        _should_skip_dir,
        get_global_search_roots,
        get_unmounted_partitions,
    )
except ImportError:
    from fs_common import (  # type: ignore[import-not-found]
        NOISY_DIRS,
        _get_dir_summary,
        _should_skip_dir,
        get_global_search_roots,
        get_unmounted_partitions,
    )

try:
    from tools.tool_cancel import is_cancelled, run_cancellable_subprocess
except ImportError:
    from tool_cancel import is_cancelled, run_cancellable_subprocess  # type: ignore[import-not-found]


GREP_MAX_LINE_CHARS = 300
GREP_MAX_TOTAL_CHARS = 7000


# ── Pydantic Schemas ────────────────────────────────────────────────────────

class FindFilesSchema(BaseModel):
    pattern: str = Field(description="Search pattern or substring (e.g. '*.py', '*.flac', 'report', 'notes.txt').")
    root: str = Field(default="global", description="Root directory to search. Use 'global' for cross-partition search.")
    max_results: int = Field(default=20, description="Maximum number of matches to return.")


class GrepFilesSchema(BaseModel):
    pattern: str = Field(description="Regex or text pattern to search for in files.")
    path: str = Field(default="~", description="Directory or file path to search. Defaults to '~'.")
    include: Optional[str] = Field(default=None, description="Optional glob pattern to filter files (e.g. '*.py').")
    max_results: int = Field(default=30, description="Maximum number of matching lines to return.")


# ── Tool Implementations ────────────────────────────────────────────────────

def find_files(pattern: str, root: str = "global", max_results: int = 20) -> Dict[str, Any]:
    """Finds files matching pattern across storage roots or a specific directory."""
    try:
        if root in ("global", "*", "all", "", "/"):
            search_roots = get_global_search_roots()
            is_global = True
        else:
            expanded = str(Path(os.path.expandvars(os.path.expanduser(root))).resolve())
            if not os.path.exists(expanded):
                return {"matches": [], "searched_roots": [expanded], "truncated": False, "error": f"Root directory '{root}' does not exist."}
            search_roots = [expanded]
            is_global = False

        # Support multi-pattern queries separated by |, ,, or ' / '
        sub_patterns = []
        for part1 in pattern.split("|"):
            for part2 in part1.split(","):
                for part3 in part2.split(" / "):
                    p_clean = part3.strip()
                    if p_clean:
                        sub_patterns.append(p_clean)
        if not sub_patterns:
            sub_patterns = [pattern.strip()]

        def _to_glob(p: str) -> str:
            has_wc = any(c in p for c in ("*", "?", "["))
            return p.lower() if has_wc else f"*{p.lower()}*"

        active_glob_patterns = [_to_glob(p) for p in sub_patterns]

        matches: List[str] = []
        seen_matches = set()

        # 1. Fast plocate / locate query for BOTH global and local searches
        locate_bin = shutil.which("plocate") or shutil.which("locate")
        if locate_bin:
            for sp in sub_patterns:
                if is_cancelled():
                    return {"matches": [], "searched_roots": search_roots, "truncated": False, "cancelled": True, "error": "Search cancelled by user."}
                if len(matches) >= max_results:
                    break
                try:
                    rc, stdout_txt, _stderr_txt, _timed_out, was_cancelled = run_cancellable_subprocess(
                        [locate_bin, "-i", "-l", "200", "--", sp],
                        timeout=2.0,
                    )
                    if was_cancelled:
                        return {"matches": [], "searched_roots": search_roots, "truncated": False, "cancelled": True, "error": "Search cancelled by user."}
                    if rc == 0 and stdout_txt:
                        for line in stdout_txt.splitlines():
                            p = line.strip()
                            if not p or not os.path.exists(p) or p in seen_matches:
                                continue
                            inside_root = False
                            for sr in search_roots:
                                if p == sr or p.startswith(sr.rstrip(os.sep) + os.sep):
                                    inside_root = True
                                    break
                            if not inside_root:
                                continue
                            if any(part in NOISY_DIRS for part in Path(p).parts):
                                continue
                            base_lower = os.path.basename(p).lower()
                            if not any(fnmatch.fnmatch(base_lower, gp) for gp in active_glob_patterns):
                                continue

                            seen_matches.add(p)
                            matches.append(p)
                            if len(matches) >= max_results:
                                break
                except Exception:
                    pass

            # Stop-When-Found Rule
            if len(matches) > 0:
                directory_details = {}
                for m in matches[:max_results]:
                    if os.path.isdir(m):
                        directory_details[m] = _get_dir_summary(m)
                ret: Dict[str, Any] = {
                    "matches": matches[:max_results],
                    "searched_roots": search_roots,
                    "truncated": len(matches) >= max_results
                }
                if directory_details:
                    ret["directory_details"] = directory_details
                return ret

        # 2. Directory walk across search roots (bounded by 10s deadline + cooperative cancellation)
        walk_deadline = time.monotonic() + 10.0
        home_resolved = str(Path.home().resolve())
        walk_timed_out = False
        walk_cancelled = False

        def _search_roots_with_patterns(globs: List[str]):
            nonlocal walk_timed_out, walk_cancelled
            for search_root in search_roots:
                if is_cancelled():
                    walk_cancelled = True
                    return
                if time.monotonic() >= walk_deadline:
                    walk_timed_out = True
                    return
                if len(matches) >= max_results:
                    break
                skip_hidden = (os.path.realpath(search_root) == home_resolved)
                try:
                    for current_root, subdirs, files in os.walk(search_root, topdown=True):
                        if is_cancelled():
                            walk_cancelled = True
                            return
                        if time.monotonic() >= walk_deadline:
                            walk_timed_out = True
                            return
                        subdirs[:] = [d for d in subdirs if not _should_skip_dir(d, skip_hidden=skip_hidden)]

                        # Check subdirectories
                        for d in subdirs:
                            d_lower = d.lower()
                            if any(fnmatch.fnmatch(d_lower, gp) for gp in globs):
                                full_d = os.path.join(current_root, d)
                                if full_d not in seen_matches:
                                    seen_matches.add(full_d)
                                    matches.append(full_d)
                                    if len(matches) >= max_results:
                                        break
                        if len(matches) >= max_results:
                            break

                        # Check files
                        for f in files:
                            f_lower = f.lower()
                            if any(fnmatch.fnmatch(f_lower, gp) for gp in globs):
                                full_f = os.path.join(current_root, f)
                                if full_f not in seen_matches:
                                    seen_matches.add(full_f)
                                    matches.append(full_f)
                                    if len(matches) >= max_results:
                                        break
                        if len(matches) >= max_results:
                            break
                except (PermissionError, OSError):
                    continue

        if len(matches) < max_results:
            _search_roots_with_patterns(active_glob_patterns)

        # 3. Fuzzy initials & word token fallback if primary search returned 0 matches
        fallback_note = None
        if len(matches) == 0:
            fallback_globs = []
            for sp in sub_patterns:
                words = [w for w in re.split(r'[\s_\-]+', sp) if w]
                if len(words) >= 2:
                    initials = "".join(w[0] for w in words).lower()
                    if initials and len(initials) >= 2:
                        fallback_globs.append(f"*{initials}*")
                for w in words:
                    if len(w) >= 3 and not any(c in w for c in ("*", "?", "[")):
                        fallback_globs.append(f"*{w.lower()}*")

            if fallback_globs:
                _search_roots_with_patterns(fallback_globs)
                if matches:
                    fallback_note = f"No exact matches for '{pattern}'. Found matches using token/initials fallback ({', '.join(fallback_globs[:4])})."

        # 4. Generate directory summary details for any matched directories
        directory_details = {}
        for m in matches:
            if os.path.isdir(m):
                directory_details[m] = _get_dir_summary(m)

        res: Dict[str, Any] = {
            "matches": matches[:max_results],
            "searched_roots": search_roots,
            "truncated": len(matches) >= max_results
        }
        if directory_details:
            res["directory_details"] = directory_details
        if fallback_note:
            res["note"] = fallback_note

        # 5. Check for unmounted physical partitions if 0 matches were found
        if len(matches) == 0:
            unmounted = get_unmounted_partitions()
            if unmounted:
                parts_str = ", ".join(f"{p['name']} ({p.get('size', 'unknown')})" for p in unmounted)
                res["unmounted_partitions_hint"] = (
                    f"Found {len(unmounted)} unmounted storage partition(s): {parts_str}. "
                    "If the requested files/directories are located on a secondary or external drive, please mount it."
                )

        return res
    except Exception as e:
        return {"error": str(e), "matches": [], "searched_roots": []}


def _truncate_grep_line(text: str, pattern: str, max_chars: int = GREP_MAX_LINE_CHARS) -> tuple[str, bool]:
    """Truncate a long grep line around the first pattern match."""
    if len(text) <= max_chars:
        return text, False

    match_start = 0
    try:
        m = re.search(pattern, text, re.IGNORECASE)
    except re.error:
        m = None

    if m is not None:
        match_start = m.start()
    else:
        idx = text.lower().find(pattern.lower())
        if idx >= 0:
            match_start = idx

    if match_start > max_chars // 2:
        start = max(0, match_start - max_chars // 3)
        end = min(len(text), start + max_chars)
        if end == len(text):
            start = max(0, end - max_chars)
        clipped = text[start:end]
        if start > 0:
            clipped = "..." + clipped
        if end < len(text):
            clipped = clipped + "..."
    else:
        clipped = text[:max_chars] + "..."

    return clipped, True


def grep_files(pattern: str, path: str = "~", include: Optional[str] = None, max_results: int = 30) -> Dict[str, Any]:
    """Searches for pattern in files using ripgrep or a bounded, cancellable Python regex fallback."""
    try:
        if is_cancelled():
            return {"matches": [], "count": 0, "truncated": False, "cancelled": True, "error": "Search cancelled by user."}

        resolved = Path(os.path.expandvars(os.path.expanduser(path))).resolve()
        if not resolved.exists():
            return {"error": f"Path '{path}' does not exist.", "matches": [], "count": 0}

        matches: List[Dict[str, Any]] = []
        total_chars = 0
        char_capped = False
        any_line_truncated = False

        def _record_match(f_val: str, l_num: int, raw_txt: str) -> bool:
            """Applies per-line clipping and total char budget; returns False once char budget is exhausted."""
            nonlocal total_chars, char_capped, any_line_truncated
            clean_txt, line_trunc = _truncate_grep_line(raw_txt, pattern)
            if line_trunc:
                any_line_truncated = True
            entry_cost = len(f_val) + len(clean_txt) + 32
            if matches and total_chars + entry_cost > GREP_MAX_TOTAL_CHARS:
                char_capped = True
                return False
            if not matches and entry_cost > GREP_MAX_TOTAL_CHARS:
                avail = max(80, GREP_MAX_TOTAL_CHARS - len(f_val) - 35)
                clean_txt = clean_txt[:avail] + "..."
                entry_cost = len(f_val) + len(clean_txt) + 32
                char_capped = True
                any_line_truncated = True
            matches.append({
                "file": f_val,
                "line": l_num,
                "text": clean_txt,
            })
            total_chars += entry_cost
            return not char_capped

        home_resolved = Path.home().resolve()
        skip_hidden = (resolved == home_resolved)

        # 1. Prefer ripgrep (rg) on PATH or inside the active Python venv bin dir
        rg_name = "rg.exe" if os.name == "nt" else "rg"
        venv_rg = Path(os.path.abspath(sys.executable)).parent / rg_name
        rg_bin = shutil.which("rg") or (str(venv_rg) if venv_rg.is_file() else None)
        if rg_bin:
            cmd = [
                rg_bin, "-n", "-i", "--no-heading", "--color", "never",
                "--max-filesize", "2M", "-m", str(max_results),
            ]
            for noisy in sorted(NOISY_DIRS):
                cmd.extend(["-g", f"!{noisy}"])
            if include:
                cmd.extend(["-g", include])
            cmd.extend(["--", pattern, str(resolved)])
            try:
                _rc, stdout_txt, _stderr_txt, timed_out, cancelled = run_cancellable_subprocess(
                    cmd, timeout=8.0
                )
                if cancelled:
                    return {"matches": [], "count": 0, "truncated": False, "cancelled": True, "error": "Search cancelled by user."}

                if stdout_txt:
                    for line in stdout_txt.splitlines():
                        if not line.strip():
                            continue
                        if resolved.is_file():
                            head, sep, tail = line.partition(":")
                            if sep and head.isdigit():
                                f_val = str(resolved)
                                l_num = int(head)
                                txt = tail
                            else:
                                parts = line.split(":", 2)
                                if len(parts) >= 3:
                                    f_val = parts[0]
                                    try:
                                        l_num = int(parts[1])
                                        txt = parts[2]
                                    except ValueError:
                                        continue
                                else:
                                    continue
                        else:
                            parts = line.split(":", 2)
                            if len(parts) >= 3:
                                f_val = parts[0]
                                try:
                                    l_num = int(parts[1])
                                    txt = parts[2]
                                except ValueError:
                                    continue
                            else:
                                continue

                        if not _record_match(f_val, l_num, txt) or len(matches) >= max_results:
                            break

                result_dict: Dict[str, Any] = {
                    "matches": matches[:max_results],
                    "count": len(matches[:max_results]),
                    "truncated": len(matches) >= max_results or timed_out or char_capped or any_line_truncated,
                }
                if timed_out:
                    result_dict["timed_out"] = True
                if char_capped and "note" not in result_dict:
                    result_dict["note"] = f"Output capped at {GREP_MAX_TOTAL_CHARS} chars ({len(matches)} matches shown). Narrow your pattern or path for more."
                return result_dict
            except Exception:
                matches.clear()
                total_chars = 0
                char_capped = False
                any_line_truncated = False

        # 2. Bounded, cancellable Python fallback search
        try:
            regex = re.compile(pattern, re.IGNORECASE)
        except re.error:
            regex = None
            pat_lower = pattern.lower()

        deadline = time.monotonic() + 10.0
        max_files_to_scan = 5000
        files_scanned = 0
        timed_out = False
        cancelled = False

        def _search_single_file(f_path: Path):
            nonlocal matches, files_scanned, timed_out, cancelled
            if len(matches) >= max_results or timed_out or cancelled or char_capped:
                return
            if is_cancelled():
                cancelled = True
                return
            if time.monotonic() >= deadline or files_scanned >= max_files_to_scan:
                timed_out = True
                return
            if include and not fnmatch.fnmatch(f_path.name.lower(), include.lower()):
                return
            try:
                if f_path.is_symlink():
                    return
                if f_path.stat().st_size > 2 * 1024 * 1024:
                    return
                files_scanned += 1
                with open(f_path, "rb") as bf:
                    head = bf.read(1024)
                    if b"\x00" in head:
                        return
                with open(f_path, "r", encoding="utf-8", errors="replace") as tf:
                    for line_idx, line_str in enumerate(tf, 1):
                        if line_idx % 200 == 0:
                            if is_cancelled():
                                cancelled = True
                                return
                            if time.monotonic() >= deadline:
                                timed_out = True
                                return
                        matched = bool(regex.search(line_str)) if regex else (pat_lower in line_str.lower())
                        if matched:
                            if not _record_match(str(f_path), line_idx, line_str.rstrip("\r\n")) or len(matches) >= max_results:
                                return
            except Exception:
                pass

        if resolved.is_file():
            _search_single_file(resolved)
        elif resolved.is_dir():
            for root, dirs, files in os.walk(resolved):
                if is_cancelled():
                    cancelled = True
                    break
                if time.monotonic() >= deadline or files_scanned >= max_files_to_scan:
                    timed_out = True
                    break
                dirs[:] = [d for d in dirs if not _should_skip_dir(d, skip_hidden=skip_hidden)]
                for f in files:
                    _search_single_file(Path(root) / f)
                    if len(matches) >= max_results or timed_out or cancelled or char_capped:
                        break
                if len(matches) >= max_results or timed_out or cancelled or char_capped:
                    break

        if cancelled:
            return {
                "matches": [],
                "count": 0,
                "truncated": False,
                "cancelled": True,
                "error": "Search cancelled by user.",
            }

        ret_out: Dict[str, Any] = {
            "matches": matches[:max_results],
            "count": len(matches[:max_results]),
            "truncated": len(matches) >= max_results or timed_out or char_capped or any_line_truncated,
        }
        if timed_out:
            ret_out["timed_out"] = True
            ret_out["note"] = (
                f"Search stopped after scanning {files_scanned} files (10s / {max_files_to_scan}-file safety cap). "
                "Narrow the 'path' parameter to a specific subfolder for deeper results."
            )
        if char_capped and "note" not in ret_out:
            ret_out["note"] = f"Output capped at {GREP_MAX_TOTAL_CHARS} chars ({len(matches)} matches shown). Narrow your pattern or path for more."
        return ret_out
    except Exception as e:
        return {"error": str(e), "matches": [], "count": 0}
