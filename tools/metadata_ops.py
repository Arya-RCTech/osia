"""
metadata_ops.py — Bulk metadata extraction and inspection tool for OSIA.
"""

import os
import json
import wave
import shutil
import tarfile
import zipfile
import subprocess
from pathlib import Path
from typing import Optional, List, Dict, Any, Union, Tuple
from pydantic import BaseModel, Field

try:
    from tools.fs_common import (
        NOISY_DIRS,
        _resolve_with_user_fallbacks,
        _format_compact_size,
        _sanitize_md_cell,
    )
except ImportError:
    from fs_common import (  # type: ignore[import-not-found]
        NOISY_DIRS,
        _resolve_with_user_fallbacks,
        _format_compact_size,
        _sanitize_md_cell,
    )


# ── Pydantic Schema ─────────────────────────────────────────────────────────

class InspectFileMetadataSchema(BaseModel):
    path_or_paths: Union[str, List[str]] = Field(
        description="Directory path (e.g. '~/Music') or list of file paths to inspect."
    )
    fields: Optional[List[str]] = Field(
        default=None,
        description="Optional metadata fields filter (e.g. ['title', 'artist', 'album', 'genre', 'language']).",
    )
    max_files: int = Field(
        default=50,
        description="Max files to inspect (default 50, clamped to 1-100).",
    )


# ── Metadata Extraction Constants & Helpers ─────────────────────────────────

_MEDIA_AUDIO_VIDEO_EXTS = {
    ".flac", ".mp3", ".m4a", ".aac", ".ogg", ".opus", ".wav", ".wma",
    ".mp4", ".mkv", ".webm", ".avi", ".mov",
}
_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tiff", ".tif"}
_CANONICAL_META_COLUMNS = [
    "file", "title", "artist", "album", "genre", "language", "date",
    "duration_sec", "dimensions", "camera", "page_count", "file_count",
    "author", "size",
]
_META_COLUMN_HEADERS = {
    "file": "File",
    "title": "Title",
    "artist": "Artist",
    "album": "Album",
    "genre": "Genre",
    "language": "Language",
    "date": "Date",
    "duration_sec": "Duration",
    "dimensions": "Dimensions",
    "camera": "Camera",
    "page_count": "Pages",
    "file_count": "Files",
    "author": "Author",
    "size": "Size",
}
_META_FIELD_ALIASES = {
    "filename": "file",
    "name": "file",
    "duration": "duration_sec",
    "length": "duration_sec",
    "lang": "language",
    "year": "date",
    "pages": "page_count",
    "files": "file_count",
    "dims": "dimensions",
    "resolution": "dimensions",
}
_TAG_KEY_TO_FIELD = {
    "title": "title",
    "tit2": "title",
    "tt2": "title",
    "inam": "title",
    "artist": "artist",
    "performer": "artist",
    "albumartist": "artist",
    "album_artist": "artist",
    "tpe1": "artist",
    "tp1": "artist",
    "iart": "artist",
    "composer": "artist",
    "album": "album",
    "talb": "album",
    "tal": "album",
    "iprd": "album",
    "genre": "genre",
    "tcon": "genre",
    "tco": "genre",
    "ignr": "genre",
    "language": "language",
    "lang": "language",
    "tlan": "language",
    "tla": "language",
    "date": "date",
    "year": "date",
    "tdrc": "date",
    "tyer": "date",
    "tye": "date",
    "icrd": "date",
}


def _assign_meta_tag(meta: Dict[str, str], raw_key: str, raw_val: Any) -> None:
    """Normalizes common media tag keys into canonical metadata fields."""
    if raw_val is None:
        return
    canonical = _TAG_KEY_TO_FIELD.get(str(raw_key).strip().lower())
    if not canonical:
        return

    if isinstance(raw_val, (list, tuple)):
        vals = [str(v).strip() for v in raw_val if v is not None and str(v).strip()]
        text = ", ".join(dict.fromkeys(vals))
    else:
        text = str(raw_val).strip()

    text = text.replace("\x00", "").strip()
    if text and not meta.get(canonical):
        meta[canonical] = text


def _parse_vorbis_comment_bytes(data: bytes, meta: Dict[str, str]) -> None:
    """Parses Vorbis comment blocks shared by FLAC, OGG Vorbis, and Opus headers."""
    if len(data) < 8:
        return
    vendor_len = int.from_bytes(data[0:4], "little")
    pos = 4 + vendor_len
    if pos + 4 > len(data):
        return
    num_comments = int.from_bytes(data[pos : pos + 4], "little")
    pos += 4
    for _ in range(min(num_comments, 512)):
        if pos + 4 > len(data):
            break
        clen = int.from_bytes(data[pos : pos + 4], "little")
        pos += 4
        if clen < 0 or pos + clen > len(data):
            break
        entry = data[pos : pos + clen].decode("utf-8", errors="replace")
        pos += clen
        if "=" in entry:
            k, v = entry.split("=", 1)
            _assign_meta_tag(meta, k, v)


def _decode_id3_text(payload: bytes) -> str:
    """Decodes ID3v2 text frame bytes according to its leading text encoding byte."""
    if not payload:
        return ""
    enc = payload[0]
    raw = payload[1:]
    try:
        if enc == 0:
            text = raw.decode("latin-1", errors="replace")
        elif enc == 1:
            text = raw.decode("utf-16", errors="replace")
        elif enc == 2:
            text = raw.decode("utf-16-be", errors="replace")
        elif enc == 3:
            text = raw.decode("utf-8", errors="replace")
        else:
            text = raw.decode("utf-8", errors="replace")
    except Exception:
        text = raw.decode("latin-1", errors="replace")
    return text.replace("\x00", " ").replace("\ufeff", "").strip()


def _parse_flac_native(file_path: Path, meta: Dict[str, str]) -> None:
    """Reads FLAC STREAMINFO duration and VORBIS_COMMENT tags without decoding audio."""
    with open(file_path, "rb") as f:
        if f.read(4) != b"fLaC":
            return
        seen_streaminfo = False
        seen_vorbis = False
        for _ in range(64):
            hdr = f.read(4)
            if len(hdr) < 4:
                break
            is_last = (hdr[0] & 0x80) != 0
            block_type = hdr[0] & 0x7F
            length = int.from_bytes(hdr[1:4], "big")
            if length > 16 * 1024 * 1024:
                break
            if block_type == 0 and length >= 18:
                block_data = f.read(length)
                if len(block_data) >= 18:
                    sample_rate = (block_data[10] << 12) | (block_data[11] << 4) | (block_data[12] >> 4)
                    total_samples = ((block_data[13] & 0x0F) << 32) | int.from_bytes(block_data[14:18], "big")
                    if sample_rate > 0 and total_samples > 0 and not meta.get("duration_sec"):
                        meta["duration_sec"] = f"{total_samples / sample_rate:.1f}s"
                    seen_streaminfo = True
            elif block_type == 4:
                block_data = f.read(length)
                _parse_vorbis_comment_bytes(block_data, meta)
                seen_vorbis = True
            else:
                f.seek(length, os.SEEK_CUR)
            if is_last or (seen_streaminfo and seen_vorbis):
                break


def _parse_mp3_native(file_path: Path, meta: Dict[str, str]) -> None:
    """Reads ID3v2 header frames and falls back to trailing ID3v1 128-byte tags."""
    file_size = file_path.stat().st_size
    with open(file_path, "rb") as f:
        hdr = f.read(10)
        if len(hdr) == 10 and hdr[:3] == b"ID3":
            ver_major = hdr[3]
            flags = hdr[5]
            tag_size = (
                ((hdr[6] & 0x7F) << 21)
                | ((hdr[7] & 0x7F) << 14)
                | ((hdr[8] & 0x7F) << 7)
                | (hdr[9] & 0x7F)
            )
            tag_data = f.read(min(tag_size, 1024 * 1024))
            pos = 0
            if (flags & 0x40) and len(tag_data) >= 4:
                if ver_major == 4:
                    ext_size = (
                        ((tag_data[0] & 0x7F) << 21)
                        | ((tag_data[1] & 0x7F) << 14)
                        | ((tag_data[2] & 0x7F) << 7)
                        | (tag_data[3] & 0x7F)
                    )
                    pos = ext_size
                elif ver_major == 3:
                    ext_size = int.from_bytes(tag_data[0:4], "big")
                    pos = 4 + ext_size

            while pos < len(tag_data):
                if ver_major == 2:
                    if pos + 6 > len(tag_data):
                        break
                    fid = tag_data[pos : pos + 3]
                    if fid == b"\x00\x00\x00":
                        break
                    fsize = int.from_bytes(tag_data[pos + 3 : pos + 6], "big")
                    pos += 6
                else:
                    if pos + 10 > len(tag_data):
                        break
                    fid = tag_data[pos : pos + 4]
                    if fid == b"\x00\x00\x00\x00":
                        break
                    raw_sz = tag_data[pos + 4 : pos + 8]
                    if ver_major == 4:
                        fsize = (
                            ((raw_sz[0] & 0x7F) << 21)
                            | ((raw_sz[1] & 0x7F) << 14)
                            | ((raw_sz[2] & 0x7F) << 7)
                            | (raw_sz[3] & 0x7F)
                        )
                    else:
                        fsize = int.from_bytes(raw_sz, "big")
                    pos += 10

                if fsize <= 0 or pos + fsize > len(tag_data):
                    break
                fid_str = fid.decode("latin-1", errors="ignore").lower()
                if fid_str in _TAG_KEY_TO_FIELD:
                    text = _decode_id3_text(tag_data[pos : pos + fsize])
                    _assign_meta_tag(meta, fid_str, text)
                pos += fsize

        if file_size >= 128 and not all(meta.get(k) for k in ("title", "artist", "album", "date")):
            f.seek(file_size - 128)
            v1 = f.read(128)
            if len(v1) == 128 and v1[:3] == b"TAG":
                _assign_meta_tag(meta, "title", v1[3:33].decode("latin-1", errors="replace"))
                _assign_meta_tag(meta, "artist", v1[33:63].decode("latin-1", errors="replace"))
                _assign_meta_tag(meta, "album", v1[63:93].decode("latin-1", errors="replace"))
                _assign_meta_tag(meta, "date", v1[93:97].decode("latin-1", errors="replace"))


def _parse_ogg_opus_native(file_path: Path, meta: Dict[str, str]) -> None:
    """Scans leading OGG/Opus pages for VorbisComment tag packets."""
    with open(file_path, "rb") as f:
        head = f.read(65536)
    for marker in (b"\x03vorbis", b"OpusTags"):
        idx = head.find(marker)
        if idx != -1:
            _parse_vorbis_comment_bytes(head[idx + len(marker) :], meta)
            break


def _parse_wav_native(file_path: Path, meta: Dict[str, str]) -> None:
    """Extracts WAV duration via stdlib wave and RIFF LIST/INFO text chunks."""
    try:
        with wave.open(str(file_path), "rb") as w:
            rate = w.getframerate()
            frames = w.getnframes()
            if rate > 0 and frames >= 0:
                meta["duration_sec"] = f"{frames / rate:.1f}s"
    except Exception:
        pass

    file_size = file_path.stat().st_size
    chunks: List[bytes] = []
    with open(file_path, "rb") as f:
        chunks.append(f.read(65536))
        if file_size > 65536:
            f.seek(max(0, file_size - 65536))
            chunks.append(f.read(65536))
    for buf in chunks:
        idx = buf.find(b"INFO")
        if idx == -1:
            continue
        pos = idx + 4
        while pos + 8 <= len(buf):
            cid = buf[pos : pos + 4]
            csize = int.from_bytes(buf[pos + 4 : pos + 8], "little")
            pos += 8
            if csize <= 0 or pos + csize > len(buf):
                break
            cid_str = cid.decode("latin-1", errors="ignore").lower()
            if cid_str in _TAG_KEY_TO_FIELD:
                val = buf[pos : pos + csize].decode("utf-8", errors="replace")
                _assign_meta_tag(meta, cid_str, val)
            pos += csize + (csize & 1)


def _parse_mp4_native(file_path: Path, meta: Dict[str, str]) -> None:
    """Scans leading/trailing ISO BMFF buffers for iTunes ilst metadata atoms."""
    atom_map = {
        b"\xa9nam": "title",
        b"\xa9ART": "artist",
        b"\xa9art": "artist",
        b"\xa9alb": "album",
        b"\xa9gen": "genre",
        b"\xa9day": "date",
    }
    file_size = file_path.stat().st_size
    bufs: List[bytes] = []
    with open(file_path, "rb") as f:
        bufs.append(f.read(262144))
        if file_size > 262144:
            f.seek(max(0, file_size - 262144))
            bufs.append(f.read(262144))

    for buf in bufs:
        ilst_idx = buf.find(b"ilst")
        if ilst_idx < 4:
            continue
        ilst_size = int.from_bytes(buf[ilst_idx - 4 : ilst_idx], "big")
        end_bound = min(len(buf), (ilst_idx - 4) + ilst_size) if ilst_size > 8 else len(buf)
        pos = ilst_idx + 4
        while pos + 8 <= end_bound:
            asize = int.from_bytes(buf[pos : pos + 4], "big")
            aname = buf[pos + 4 : pos + 8]
            if asize < 8 or pos + asize > len(buf):
                break
            field = atom_map.get(aname)
            if field:
                sub = buf[pos + 8 : pos + asize]
                d_idx = sub.find(b"data")
                if d_idx >= 4 and d_idx + 12 <= len(sub):
                    dsize = int.from_bytes(sub[d_idx - 4 : d_idx], "big")
                    d_end = min(len(sub), (d_idx - 4) + dsize)
                    dtype = int.from_bytes(sub[d_idx + 4 : d_idx + 8], "big") & 0xFFFFFF
                    if dtype == 1 and d_idx + 12 < d_end:
                        text = sub[d_idx + 12 : d_end].decode("utf-8", errors="replace")
                        _assign_meta_tag(meta, field, text)
            pos += asize


def _extract_single_file_metadata(file_path: Path) -> Dict[str, str]:
    """Extracts embedded headers and tags from audio, video, image, archive, or PDF files."""
    meta: Dict[str, str] = {}
    name_lower = file_path.name.lower()
    ext = file_path.suffix.lower()

    try:
        meta["size"] = _format_compact_size(file_path.stat().st_size)
    except Exception:
        pass

    # 1. Audio / Video
    if ext in _MEDIA_AUDIO_VIDEO_EXTS:
        # Attempt 1: mutagen if installed
        try:
            import mutagen  # type: ignore

            m_easy = mutagen.File(str(file_path), easy=True)
            if m_easy is not None:
                if getattr(m_easy, "info", None) and getattr(m_easy.info, "length", None):
                    meta["duration_sec"] = f"{float(m_easy.info.length):.1f}s"
                if getattr(m_easy, "tags", None):
                    for k, v in m_easy.tags.items():
                        _assign_meta_tag(meta, str(k), v)
            if not meta.get("language"):
                m_raw = mutagen.File(str(file_path), easy=False)
                if m_raw is not None and getattr(m_raw, "tags", None):
                    for k, v in m_raw.tags.items():
                        kl = str(k).lower()
                        if kl.startswith("tlan") or kl in ("language", "lang"):
                            _assign_meta_tag(meta, "language", getattr(v, "text", v))
        except Exception:
            pass

        # Attempt 2: Zero-dependency binary header parsers
        try:
            if ext == ".flac":
                _parse_flac_native(file_path, meta)
            elif ext == ".mp3":
                _parse_mp3_native(file_path, meta)
            elif ext in (".ogg", ".opus"):
                _parse_ogg_opus_native(file_path, meta)
            elif ext == ".wav":
                _parse_wav_native(file_path, meta)
            elif ext in (".m4a", ".mp4"):
                _parse_mp4_native(file_path, meta)
        except Exception:
            pass

        # Attempt 3: ffprobe fallback for containers or untagged media
        needs_ffprobe = ext in {".mp4", ".mkv", ".webm", ".avi", ".mov"} or (
            not meta.get("title") and not meta.get("artist") and not meta.get("duration_sec")
        )
        if needs_ffprobe and shutil.which("ffprobe"):
            try:
                proc = subprocess.run(
                    [
                        "ffprobe",
                        "-v", "quiet",
                        "-print_format", "json",
                        "-show_format",
                        str(file_path),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=1.5,
                )
                if proc.returncode == 0 and proc.stdout:
                    fmt = json.loads(proc.stdout).get("format", {})
                    if fmt.get("duration") and not meta.get("duration_sec"):
                        try:
                            meta["duration_sec"] = f"{float(fmt['duration']):.1f}s"
                        except Exception:
                            pass
                    for tk, tv in (fmt.get("tags") or {}).items():
                        _assign_meta_tag(meta, str(tk), tv)
            except Exception:
                pass

    # 2. Images
    elif ext in _IMAGE_EXTS:
        try:
            from PIL import Image

            with Image.open(file_path) as img:
                meta["dimensions"] = f"{img.width}x{img.height}"
                try:
                    exif = img.getexif()
                    if exif:
                        dt = exif.get(36867) or exif.get(306)
                        if dt:
                            meta["date"] = str(dt).strip()
                        make = str(exif.get(271) or "").strip()
                        model = str(exif.get(272) or "").strip()
                        if make and model:
                            cam = model if model.lower().startswith(make.lower()) else f"{make} {model}"
                        else:
                            cam = model or make
                        if cam:
                            meta["camera"] = cam
                except Exception:
                    pass
                info = getattr(img, "info", None) or {}
                for ik, iv in info.items():
                    ikl = str(ik).lower()
                    if ikl in ("title", "artist", "author") and isinstance(iv, (str, bytes)):
                        val_s = iv.decode("utf-8", errors="replace") if isinstance(iv, bytes) else iv
                        _assign_meta_tag(meta, "artist" if ikl == "author" else ikl, val_s)
        except Exception:
            pass

    # 3. Archives & PDFs
    elif ext == ".zip":
        try:
            with zipfile.ZipFile(file_path, "r") as zf:
                meta["file_count"] = str(sum(1 for info in zf.infolist() if not info.is_dir()))
        except Exception:
            pass
    elif ext == ".tar" or name_lower.endswith((".tar.gz", ".tgz", ".tar.bz2", ".tbz2", ".tar.xz", ".txz")):
        try:
            with tarfile.open(file_path, "r:*") as tf:
                meta["file_count"] = str(sum(1 for m in tf.getmembers() if m.isfile()))
        except Exception:
            pass
    elif ext == ".pdf":
        try:
            import pymupdf  # type: ignore

            with pymupdf.open(str(file_path)) as doc:
                meta["page_count"] = str(len(doc))
                pdf_meta = doc.metadata or {}
                if pdf_meta.get("title"):
                    meta["title"] = str(pdf_meta["title"]).strip()
                if pdf_meta.get("author"):
                    meta["author"] = str(pdf_meta["author"]).strip()
                if pdf_meta.get("creationDate"):
                    raw_dt = str(pdf_meta["creationDate"]).strip()
                    if raw_dt.startswith("D:") and len(raw_dt) >= 10:
                        meta["date"] = f"{raw_dt[2:6]}-{raw_dt[6:8]}-{raw_dt[8:10]}"
                    else:
                        meta["date"] = raw_dt
        except Exception:
            pass

    return meta


# ── Tool Implementation ─────────────────────────────────────────────────────

def inspect_file_metadata(
    path_or_paths: Union[str, List[str]],
    fields: Optional[List[str]] = None,
    max_files: int = 50,
) -> Dict[str, Any]:
    """
    Bulk-extracts embedded headers/tags from media, image, archive, or PDF files
    in a single call and returns a compact pipe-separated Markdown table.
    """
    try:
        cap = max(1, min(int(max_files or 50), 100))
        target_files: List[Tuple[Path, str]] = []
        resolved_base: Optional[Path] = None
        is_dir = False
        total_available = 0

        if isinstance(path_or_paths, str):
            resolved = _resolve_with_user_fallbacks(path_or_paths)
            if not resolved.exists():
                return {"ok": False, "error": f"Path '{path_or_paths}' does not exist."}

            if resolved.is_file():
                target_files = [(resolved, resolved.name)]
                total_available = 1
            elif resolved.is_dir():
                is_dir = True
                resolved_base = resolved
                immediate_files: List[Path] = []
                with os.scandir(resolved) as it:
                    for entry in it:
                        try:
                            if entry.is_file():
                                immediate_files.append(Path(entry.path))
                        except OSError:
                            continue
                immediate_files.sort(key=lambda p: p.name.lower())

                if immediate_files:
                    total_available = len(immediate_files)
                    for fp in immediate_files[:cap]:
                        target_files.append((fp, fp.name))
                else:
                    walked_files: List[Tuple[Path, str]] = []
                    for r_dir, d_names, f_names in os.walk(resolved):
                        d_names[:] = sorted(d for d in d_names if d not in NOISY_DIRS)
                        for fn in sorted(f_names):
                            full_p = Path(r_dir) / fn
                            rel_label = os.path.relpath(full_p, resolved)
                            walked_files.append((full_p, rel_label))
                            if len(walked_files) >= 2000:
                                break
                        if len(walked_files) >= 2000:
                            break
                    total_available = len(walked_files)
                    target_files = walked_files[:cap]
            else:
                return {"ok": False, "error": f"Path '{path_or_paths}' is neither a file nor directory."}

        elif isinstance(path_or_paths, list):
            collected: List[Tuple[Path, str]] = []
            for item in path_or_paths:
                p = _resolve_with_user_fallbacks(str(item))
                if not p.exists():
                    continue
                if p.is_file():
                    collected.append((p, p.name))
                elif p.is_dir():
                    dir_entries: List[Path] = []
                    with os.scandir(p) as it:
                        for entry in it:
                            try:
                                if entry.is_file():
                                    dir_entries.append(Path(entry.path))
                            except OSError:
                                continue
                    dir_entries.sort(key=lambda x: x.name.lower())
                    for df in dir_entries:
                        collected.append((df, f"{p.name}/{df.name}"))
            total_available = len(collected)
            if total_available == 0:
                return {"ok": False, "error": "None of the provided paths exist or contain files."}
            target_files = collected[:cap]
        else:
            return {"ok": False, "error": "'path_or_paths' must be a directory path or list of paths."}

        rows: List[Dict[str, str]] = []
        for file_path, label in target_files:
            row = _extract_single_file_metadata(file_path)
            row["file"] = label
            rows.append(row)

        if fields:
            selected_columns: List[str] = ["file"]
            seen_cols = {"file"}
            for f_raw in fields:
                key_f = f_raw.strip().lower()
                norm_f = _META_FIELD_ALIASES.get(key_f, key_f)
                if norm_f and norm_f not in seen_cols:
                    seen_cols.add(norm_f)
                    selected_columns.append(norm_f)
        else:
            selected_columns = ["file"]
            for col in _CANONICAL_META_COLUMNS:
                if col in ("file", "size"):
                    continue
                if any(r.get(col) for r in rows):
                    selected_columns.append(col)
            if len(selected_columns) == 1 and any(r.get("size") for r in rows):
                selected_columns.append("size")

        MAX_TABLE_CHARS = 6000
        headers = [_META_COLUMN_HEADERS.get(c, c.replace("_", " ").title()) for c in selected_columns]
        lines = [
            " | ".join(headers),
            " | ".join("---" for _ in headers),
        ]
        char_count = sum(len(l) + 1 for l in lines)
        shown_rows = 0
        char_truncated = False
        for row in rows:
            line = " | ".join(_sanitize_md_cell(row.get(c)) for c in selected_columns)
            if shown_rows > 0 and char_count + len(line) + 1 > MAX_TABLE_CHARS:
                char_truncated = True
                break
            lines.append(line)
            char_count += len(line) + 1
            shown_rows += 1

        is_truncated = char_truncated or (total_available > shown_rows)
        out: Dict[str, Any] = {
            "ok": True,
            "path": str(resolved_base) if is_dir and resolved_base else None,
            "inspected_count": shown_rows,
            "total_files": total_available,
            "truncated": is_truncated,
            "columns": selected_columns,
            "table": "\n".join(lines),
        }
        if is_truncated:
            out["note"] = (
                f"Showing {shown_rows}/{total_available} files (capped at {MAX_TABLE_CHARS} chars). "
                "Pass 'fields' or a narrower path list for more."
            )
        return out
    except Exception as e:
        return {"ok": False, "error": str(e)}
