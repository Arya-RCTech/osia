"""
fs_common.py — Shared filesystem discovery, path resolution, and formatting helpers for OSIA tools.
"""

import os
import sys
import json
import difflib
import subprocess
import unicodedata
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple


# ── Constants ───────────────────────────────────────────────────────────────

NOISY_DIRS = {
    '.git', 'node_modules', '__pycache__', '.cache', 'hf_cache',
    '.venv', 'venv', '.idea', '.vscode', 'build', '.dart_tool',
    '.pub-cache', 'proc', 'sys', 'dev', 'run', 'snap',
    '.local', '.config', '.mozilla', '.steam', '.var', '.npm',
    '.cargo', '.rustup', '.gradle', '.android', '.wine', '.gemini',
    '.Trash', '.Trash-1000', 'site-packages', 'dist', 'target',
    '.mypy_cache', '.pytest_cache',
    # Windows system / cache directories
    'Windows', 'Program Files', 'Program Files (x86)', 'ProgramData',
    '$Recycle.Bin', '$WinREAgent', 'System Volume Information',
    'Recovery', 'PerfLogs', 'MSOCache', 'AppData',
}


def _should_skip_dir(dirname: str, skip_hidden: bool = False) -> bool:
    if dirname in NOISY_DIRS:
        return True
    if skip_hidden and dirname.startswith('.'):
        return True
    return False


# ── Global Partition Discovery ──────────────────────────────────────────────

def get_global_search_roots() -> List[str]:
    """
    Discovers all accessible user search roots across physical storage partitions.
    Includes user home, external mount points (/mnt, /media, /run/media), and real
    block device mounts from /proc/mounts, while deduplicating device IDs (st_dev)
    to ignore sandbox/container bind mounts on the same filesystem.
    """
    home = str(Path.home().resolve())

    if sys.platform == "win32":
        roots: List[str] = [home]
        home_drive = os.path.splitdrive(home)[0].upper()
        drive_candidates: List[str] = []
        try:
            import psutil  # type: ignore[import-untyped]
            for part in psutil.disk_partitions(all=False):
                mp = part.mountpoint
                opts = (part.opts or "").lower()
                if "cdrom" in opts or not mp:
                    continue
                drive_candidates.append(mp)
        except Exception:
            if hasattr(os, "listdrives"):
                try:
                    drive_candidates.extend(os.listdrives())
                except Exception:
                    pass
        for mp in drive_candidates:
            drv = os.path.splitdrive(mp)[0].upper()
            if not drv or drv == home_drive:
                continue
            try:
                resolved_mp = str(Path(mp).resolve())
                if os.path.isdir(resolved_mp) and resolved_mp not in roots:
                    roots.append(resolved_mp)
            except Exception:
                continue
        return roots

    seen_devs = set()
    try:
        seen_devs.add(os.stat(home).st_dev)
    except Exception:
        pass
    roots = [home]

    # Check common external / secondary mount bases
    user = os.environ.get("USER") or os.environ.get("LOGNAME") or ""
    extra_scan_dirs = ["/mnt", "/media", "/run/media"]
    if user:
        extra_scan_dirs.extend([f"/media/{user}", f"/run/media/{user}"])

    for base in extra_scan_dirs:
        if os.path.exists(base) and os.path.isdir(base):
            try:
                for entry in os.scandir(base):
                    if entry.is_dir(follow_symlinks=False):
                        entry_path = str(Path(entry.path).resolve())
                        # Only consider non-empty directories
                        try:
                            has_items = any(os.scandir(entry_path))
                        except Exception:
                            has_items = False
                        if has_items:
                            try:
                                dev = os.stat(entry_path).st_dev
                            except Exception:
                                dev = None
                            if dev is not None and dev not in seen_devs:
                                seen_devs.add(dev)
                                roots.append(entry_path)
                            elif dev is None and entry_path not in roots:
                                roots.append(entry_path)
            except Exception:
                pass

    # Inspect /proc/mounts on Linux for real block filesystems
    REAL_FS_TYPES = {"ext4", "ntfs", "fuseblk", "vfat", "exfat", "btrfs", "xfs", "zfs", "apfs"}
    SYSTEM_DIR_PREFIXES = (
        "/proc", "/sys", "/dev", "/run", "/var", "/usr", "/lib", "/lib32", "/lib64",
        "/bin", "/sbin", "/etc", "/boot", "/snap", "/tmp", "/lost+found"
    )

    if os.path.exists("/proc/mounts"):
        try:
            with open("/proc/mounts", "r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 3:
                        _dev, mount_point, fs_type = parts[0], parts[1], parts[2]
                        if fs_type.lower() in REAL_FS_TYPES:
                            if mount_point == "/" or any(mount_point == p or mount_point.startswith(p + "/") for p in SYSTEM_DIR_PREFIXES):
                                continue
                            if not os.path.exists(mount_point) or not os.path.isdir(mount_point):
                                continue
                            try:
                                dev = os.stat(mount_point).st_dev
                                if dev in seen_devs:
                                    continue
                                seen_devs.add(dev)
                                roots.append(mount_point)
                            except Exception:
                                continue
        except Exception:
            pass

    # Deduplicate: resolve paths, remove duplicates or child paths already covered by a parent
    final_roots: List[str] = []
    unique_roots = sorted(list(set(str(Path(r).resolve()) for r in roots if os.path.exists(r))), key=len)
    for r in unique_roots:
        is_sub = False
        for parent in final_roots:
            if r == parent or r.startswith(parent.rstrip(os.sep) + os.sep):
                is_sub = True
                break
        if not is_sub:
            final_roots.append(r)

    return final_roots


# ── Directory Details & Partition Inspection Helpers ─────────────────────────

def get_unmounted_partitions() -> List[Dict[str, Any]]:
    """
    Checks for unmounted physical partitions (e.g. secondary NVMe/SATA drives)
    that are not mounted. Returns a list of partitions with their name, size, fstype, label.
    """
    if not sys.platform.startswith("linux"):
        return []
    try:
        res = subprocess.run(
            ["lsblk", "-J", "-o", "NAME,MOUNTPOINT,FSTYPE,SIZE,LABEL"],
            capture_output=True,
            text=True,
            timeout=1.0
        )
        if res.returncode != 0 or not res.stdout:
            return []
        data = json.loads(res.stdout)
        unmounted = []

        def _traverse(devices):
            for dev in devices:
                name = dev.get("name", "")
                if name.startswith("loop"):
                    continue
                children = dev.get("children")
                if children:
                    _traverse(children)
                else:
                    if dev.get("mountpoint") is None:
                        size = str(dev.get("size", ""))
                        if "M" in size or "K" in size or "B" in size:
                            try:
                                val = float(size.rstrip("MKGBBik "))
                                if "M" in size and val <= 100:
                                    continue
                                if "K" in size or "B" in size:
                                    continue
                            except Exception:
                                pass
                        unmounted.append({
                            "name": name,
                            "size": dev.get("size"),
                            "fstype": dev.get("fstype"),
                            "label": dev.get("label"),
                        })

        _traverse(data.get("blockdevices", []))
        return unmounted
    except Exception:
        return []


def _get_dir_summary(dir_path: str) -> Dict[str, int]:
    """Returns a quick summary of files and subdirectories count inside a directory."""
    files_count = 0
    dirs_count = 0
    try:
        with os.scandir(dir_path) as it:
            for entry in it:
                try:
                    if entry.is_dir(follow_symlinks=False):
                        dirs_count += 1
                    else:
                        files_count += 1
                except OSError:
                    pass
                if (files_count + dirs_count) >= 1000:
                    break
    except Exception:
        pass
    return {
        "files": files_count,
        "dirs": dirs_count,
    }


# ── Path Resolution & Formatting Helpers ────────────────────────────────────

def _resolve_with_user_fallbacks(raw_path: str) -> Path:
    """Expands ~/$VAR and resolves common user folder names if relative path is missing."""
    expanded = os.path.expandvars(os.path.expanduser(str(raw_path).strip()))
    candidate = Path(expanded).resolve()
    if candidate.exists():
        return candidate

    home = Path.home()
    for base in (
        home,
        home / "Desktop",
        home / "Documents",
        home / "Downloads",
        home / "Music",
        home / "Pictures",
        home / "Videos",
    ):
        alt = (base / str(raw_path).strip()).resolve()
        if alt.exists():
            return alt
    return candidate


def _format_compact_size(num_bytes: int) -> str:
    """Formats file byte sizes into concise human-readable strings."""
    if num_bytes < 1024:
        return f"{num_bytes}B"
    size_val = float(num_bytes)
    for unit in ("KB", "MB", "GB", "TB"):
        size_val /= 1024.0
        if size_val < 1024.0 or unit == "TB":
            return f"{size_val:.1f}{unit}"
    return f"{num_bytes}B"


def _sanitize_md_cell(val: Any, max_len: int = 80) -> str:
    """Formats a cell value safely for a compact Markdown pipe table."""
    if val is None:
        return "-"
    cleaned = " ".join(str(val).replace("|", "/").split())
    if not cleaned:
        return "-"
    if len(cleaned) > max_len:
        return cleaned[: max_len - 3].rstrip() + "..."
    return cleaned


def _norm_filename(s: str) -> str:
    """Normalizes filenames for case/whitespace/Unicode-tolerant matching."""
    return " ".join(unicodedata.normalize("NFC", s).casefold().split())


def _build_dir_index(base_path: Path) -> Dict[str, Any]:
    """Builds a fast single-scan filename index for exact and fuzzy batch resolution."""
    exact_map: Dict[str, Path] = {}
    sanitized_map: Dict[str, Path] = {}
    lower_map: Dict[str, Path] = {}
    stem_map: Dict[str, List[Path]] = {}

    with os.scandir(base_path) as it:
        for entry in it:
            p = Path(entry.path)
            exact_map[entry.name] = p
            san_key = entry.name.replace("|", "/")
            sanitized_map[san_key] = p
            norm_full = _norm_filename(entry.name)
            lower_map[norm_full] = p
            norm_san = _norm_filename(san_key)
            if norm_san not in lower_map:
                lower_map[norm_san] = p
            norm_stem = _norm_filename(Path(entry.name).stem)
            stem_map.setdefault(norm_stem, []).append(p)

    return {
        "exact_map": exact_map,
        "sanitized_map": sanitized_map,
        "lower_map": lower_map,
        "stem_map": stem_map,
    }


def _resolve_batch_source(
    src_str: str,
    base_path: Optional[Path],
    dir_index: Optional[Dict[str, Any]],
    allow_fuzzy: bool = True,
    seen_sources: Optional[Dict[str, str]] = None,
) -> Tuple[Optional[Path], Optional[str]]:
    """Resolves a source path or relative filename against base_dir with optional fuzzy matching."""
    raw = str(src_str or "").strip()
    if not raw:
        return (None, "Empty source path provided.")

    expanded = os.path.expandvars(os.path.expanduser(raw))
    if base_path is not None and not os.path.isabs(expanded):
        direct_rel = (base_path / expanded).resolve()
        if direct_rel.exists() or os.path.islink(direct_rel):
            return (direct_rel, None)

    direct_abs = Path(expanded).resolve()
    if direct_abs.exists() or os.path.islink(direct_abs):
        return (direct_abs, None)

    if dir_index is not None:
        base_name = os.path.basename(raw)
        if base_name in dir_index["exact_map"]:
            return (dir_index["exact_map"][base_name], None)
        if base_name in dir_index["sanitized_map"]:
            return (dir_index["sanitized_map"][base_name], None)

        norm_q = _norm_filename(base_name)
        if norm_q in dir_index["lower_map"]:
            return (dir_index["lower_map"][norm_q], None)

        stem_q = _norm_filename(Path(base_name).stem)
        for cand_key in (norm_q, stem_q):
            cands = dir_index["stem_map"].get(cand_key, [])
            if len(cands) == 1:
                return (cands[0], None)
            if len(cands) > 1 and seen_sources is not None:
                unseen = [c for c in cands if str(c.resolve()) not in seen_sources]
                if len(unseen) == 1:
                    return (unseen[0], None)

        if allow_fuzzy:
            close_full = difflib.get_close_matches(
                norm_q, list(dir_index["lower_map"].keys()), n=1, cutoff=0.86
            )
            if close_full:
                return (dir_index["lower_map"][close_full[0]], None)
            close_stem = difflib.get_close_matches(
                stem_q, list(dir_index["stem_map"].keys()), n=1, cutoff=0.86
            )
            if close_stem and len(dir_index["stem_map"][close_stem[0]]) == 1:
                return (dir_index["stem_map"][close_stem[0]][0], None)

    location_hint = f" in '{base_path}'." if base_path else "."
    return (None, f"Source file '{src_str}' not found{location_hint}")
