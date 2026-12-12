"""
organizer_engine.py — Standalone, local-first Image Organizer worker.

Strict decoupling contract: this module NEVER imports or touches
context_engine, state_manager, memory_engine, db_manager (osia_ledger.db),
doc_rag_engine (doc_index.db), or ChromaDB (doc_vectors/). It talks only to
a local llama-server vision instance (gemma-4-12b-qat) over HTTP and to the
filesystem. There is NO cloud fallback — privacy first.

Flow:
  prepare_scan()  -> validate folder, discover images, resume-index manifest
  run_scan_job()  -> boot slim Gemma 4 vision, stateless single-shot calls,
                     append .osia_organize_manifest.jsonl, emit SSE events,
                     build dry-run proposals, restore the prior chat model
  apply_changes() -> Pass 2 sanitize + collision resolve, atomic renames/moves
                     with sidecar preservation, writes .osia_organize_undo.json
  undo_last()     -> reverse-order restore of the last apply transaction
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import os
import re
import sys
import time
import uuid
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import httpx

OrganizerMode = Literal["rename", "sort_fixed", "sort_auto"]

VISION_MODEL_ID = "gemma-4-12b-qat"
DEFAULT_VISION_MAX_RES = 2048
DEFAULT_VISION_MAX_TOKENS = 1120


def get_vision_limits() -> tuple[int, int]:
    """Return (vision_max_res, vision_max_tokens) from models.json (fallback 2048 / 1120)."""
    try:
        from model_registry import registry

        cfg = registry.get(VISION_MODEL_ID) or {}
        max_res = int(cfg.get("visionmaxres") or DEFAULT_VISION_MAX_RES)
        max_tok = int(cfg.get("image_max_tokens") or cfg.get("visionmaxtokens") or DEFAULT_VISION_MAX_TOKENS)
        return max(512, max_res), max(256, max_tok)
    except Exception:
        return DEFAULT_VISION_MAX_RES, DEFAULT_VISION_MAX_TOKENS

MANIFEST_NAME = ".osia_organize_manifest.jsonl"
UNDO_NAME = ".osia_organize_undo.json"

SUPPORTED_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
HEIC_EXT = {".heic", ".heif"}
SIDECAR_EXT = {".xmp", ".aae", ".thm", ".json", ".srt"}
RAW_COMPANIONS = {".dng", ".cr2", ".cr3", ".nef", ".arw", ".raf"}

# Internal / noise files that must never be treated as scan candidates or sidecars.
INTERNAL_FILES = {
    MANIFEST_NAME,
    UNDO_NAME,
    ".DS_Store",
    "Thumbs.db",
    "desktop.ini",
}

# Generic folder names the model must ignore / never echo verbatim.
GENERIC_FOLDER_NAMES = {
    "dcim", "camera", "downloads", "pictures", "photos", "images",
    "100apple", "100andromeda", "new folder", "untitled folder", "img", "dscn",
}

_WINDOWS_RESERVED = (
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)

# HEIC support is optional — registered only when pillow-heif is installed.
try:
    import pillow_heif  # type: ignore[import-not-found]

    pillow_heif.register_heif_opener()
    SUPPORTED_EXT |= HEIC_EXT
    _HEIC_SUPPORTED = True
except Exception:
    _HEIC_SUPPORTED = False

DEFAULT_PINNED_PROMPT = (
    "Name this image with a concise, descriptive snake_case title of 3-5 words "
    "that captures what the image shows."
)

SYSTEM_PROMPT_BASE = (
    "You are an image naming assistant for a local, privacy-preserving photo organizer. "
    "Look at the image and produce a short descriptive title in snake_case (3-5 words) "
    "capturing what the image shows. Ignore generic folder names such as DCIM, Camera, "
    "Downloads, Pictures, 100APPLE, or 'New Folder' — never repeat the folder name "
    "verbatim unless it is essential to describing the image. "
    "If the image is blurry, corrupt, or unrecognizable, return an empty string "
    "rather than guessing."
)

SYSTEM_PROMPT_SORT_FIXED = SYSTEM_PROMPT_BASE + (
    " Also assign the image to exactly one folder from the allowed list. "
    "If no folder clearly fits, choose \"Unsorted\"."
)

SYSTEM_PROMPT_SORT_AUTO = SYSTEM_PROMPT_BASE + (
    " Also write a one-line caption (max ~15 words) describing the scene, "
    "for later folder clustering."
)

CLUSTER_SYSTEM_PROMPT = (
    "You are a photo folder clusterer. Group the given image captions into at most "
    "8 short, descriptive folder names (PascalCase or snake_case, 1-3 words). "
    "Assign every image id to exactly one folder. If an image does not clearly fit "
    "any group, assign it to \"Unsorted\"."
)


# ---------------------------------------------------------------------------
# Shared state (singleton) — checked by /api/v1/chat/stream for 409 Conflict
# ---------------------------------------------------------------------------

class OrganizerState:
    """Live state of the Image Organizer scan job + SSE broadcast fan-out."""

    def __init__(self) -> None:
        self.is_running: bool = False
        self.job_id: str | None = None
        self.folder_path: Path | None = None  # set by begin_scan; narrowed by callers
        self.mode: OrganizerMode = "rename"
        self.cancel_event: asyncio.Event = asyncio.Event()
        self.suspended_models: list[str] = []
        self.vision_started: bool = False
        self.vision_port: int | None = None
        self.config: dict[str, Any] = {}
        self.images: list[Path] = []
        # rel_path -> manifest record (re-indexed with fresh ids by prepare_scan)
        self.resumed_records: dict[str, dict[str, Any]] = {}
        self.plan: list[dict[str, Any]] = []
        self.event_queues: list[asyncio.Queue] = []
        self.event_history: deque[dict[str, Any]] = deque(maxlen=400)
        self.progress: dict[str, Any] = {
            "processed": 0,
            "total": 0,
            "skipped": 0,
            "errors": 0,
            "eta_sec": None,
            "current_rel_path": None,
            "status": "idle",
        }
        self.rolling_durations: deque[float] = deque(maxlen=10)

    # -- lifecycle ----------------------------------------------------------
    def begin_scan(self, job_id: str, folder: Path, mode: OrganizerMode, config: dict[str, Any]) -> None:
        self.is_running = True
        self.job_id = job_id
        self.folder_path = folder
        self.mode = mode
        self.config = config
        self.cancel_event.clear()
        self.suspended_models = []
        self.vision_started = False
        self.vision_port = None
        self.plan = []
        self.event_history.clear()
        self.rolling_durations.clear()
        self.progress = {
            "processed": 0,
            "total": len(self.images),
            "skipped": 0,
            "errors": 0,
            "eta_sec": None,
            "current_rel_path": None,
            "status": "booting",
        }

    def finish(self) -> None:
        self.is_running = False
        self.job_id = None
        self.progress["status"] = "idle"

    # -- SSE broadcast -------------------------------------------------------
    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=2000)
        self.event_queues.append(q)
        # Replay recent history so late subscribers (SSE reconnects) stay current.
        for ev in list(self.event_history):
            try:
                q.put_nowait(ev)
            except asyncio.QueueFull:
                break
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        try:
            self.event_queues.remove(q)
        except ValueError:
            pass

    def emit(self, event: dict[str, Any]) -> None:
        self.event_history.append(event)
        for q in list(self.event_queues):
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                pass  # drop for slow consumers rather than blocking the worker

    def set_status(self, status: str, message: str = "") -> None:
        self.progress["status"] = status
        self.emit({"type": "status", "status": status, "message": message})


organizer_state = OrganizerState()


# ---------------------------------------------------------------------------
# Discovery, sidecars, EXIF, image preprocessing
# ---------------------------------------------------------------------------

def _is_hidden_or_internal(name: str) -> bool:
    return name in INTERNAL_FILES or name.startswith(".")


def _is_scan_candidate(path: Path) -> bool:
    if not path.is_file() or path.is_symlink():
        return False
    if _is_hidden_or_internal(path.name):
        return False
    ext = path.suffix.lower()
    return ext in SUPPORTED_EXT or ext in HEIC_EXT


def discover_images(folder: Path, recursive: bool) -> list[Path]:
    """Enumerate supported image files, skipping hidden/internal files and symlinks."""
    out: list[Path] = []
    if recursive:
        for dirpath, dirnames, filenames in os.walk(folder):
            dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
            for fn in sorted(filenames):
                p = Path(dirpath) / fn
                if _is_scan_candidate(p):
                    out.append(p)
    else:
        try:
            entries = sorted(folder.iterdir())
        except OSError:
            return out
        for p in entries:
            if _is_scan_candidate(p):
                out.append(p)
    return out


def collect_sidecars(img_path: Path) -> list[Path]:
    """Sibling files in the same directory sharing the exact image stem.

    Case-insensitive stem matching on Windows; RAW companions are only paired
    with JPEG images.
    """
    stem = img_path.stem
    ext = img_path.suffix.lower()
    case_insensitive = sys.platform == "win32"
    compare_stem = stem.lower() if case_insensitive else stem

    sidecars: list[Path] = []
    try:
        siblings = sorted(img_path.parent.iterdir())
    except OSError:
        return sidecars

    for sib in siblings:
        if sib == img_path or not sib.is_file() or sib.is_symlink():
            continue
        if _is_hidden_or_internal(sib.name):
            continue
        sib_ext = sib.suffix.lower()
        if sib_ext not in SIDECAR_EXT:
            if sib_ext in RAW_COMPANIONS:
                if ext in (".jpg", ".jpeg") and (
                    sib.stem.lower() == compare_stem if case_insensitive else sib.stem == stem
                ):
                    sidecars.append(sib)
            continue
        if case_insensitive:
            if sib.stem.lower() == compare_stem:
                sidecars.append(sib)
        elif sib.stem == stem:
            sidecars.append(sib)
    return sidecars


def extract_exif_ym(path: Path) -> str | None:
    """EXIF DateTimeOriginal -> DateTimeDigitized -> DateTime, formatted YYYY-MM.

    Checks EXIF SubIFD (0x8769 / ExifTags.IFD.Exif) first because real cameras
    store DateTimeOriginal (36867) and DateTimeDigitized (36868) there rather
    than in top-level IFD0.
    """
    try:
        from PIL import ExifTags

        with _open_image(path) as img:
            exif = img.getexif()
            sub_ifd = exif.get_ifd(ExifTags.IFD.Exif) if exif else {}
            for tag in (36867, 36868, 306):  # DateTimeOriginal, DateTimeDigitized, DateTime
                val = sub_ifd.get(tag) if sub_ifd else None
                if not val and exif:
                    val = exif.get(tag)
                if val:
                    m = re.match(r"(\d{4})[:/](\d{2})", str(val).strip())
                    if m:
                        return f"{m.group(1)}-{m.group(2)}"
    except Exception:
        pass
    return None


def _open_image(path: Path):
    from PIL import Image

    return Image.open(path)


def prepare_image(path: Path, max_res: int | None = None) -> tuple[str, str]:
    """In-memory preprocess: EXIF-transpose, RGB, Gemma mmproj max_res (default 2048px) + 160px UI thumb.

    Returns (model_b64, thumb_b64) as JPEG data (quality 85 / 70).
    """
    from PIL import Image, ImageOps

    target_res = max_res if max_res is not None else get_vision_limits()[0]
    with _open_image(path) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode != "RGB":
            img = img.convert("RGB")
        img.thumbnail((target_res, target_res), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=85)
        model_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        img.thumbnail((160, 160), Image.Resampling.LANCZOS)
        buf2 = io.BytesIO()
        img.save(buf2, "JPEG", quality=70)
        thumb_b64 = base64.b64encode(buf2.getvalue()).decode("ascii")
    return model_b64, thumb_b64


def make_thumbnail_only(path: Path) -> str | None:
    """Small UI thumbnail (base64 JPEG) — best-effort, None on failure."""
    try:
        from PIL import Image, ImageOps

        with _open_image(path) as img:
            img = ImageOps.exif_transpose(img)
            if img.mode != "RGB":
                img = img.convert("RGB")
            img.thumbnail((160, 160), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=70)
        return base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return None


def clean_breadcrumb(rel_parent: Path) -> str:
    """Cleaned folder breadcrumb for the model; '(none)' when only generic folders."""
    parts = [p for p in rel_parent.parts if p not in (".", "")]
    kept = [p for p in parts if p.lower() not in GENERIC_FOLDER_NAMES]
    return " / ".join(kept) if kept else ""


# ---------------------------------------------------------------------------
# Pass 2 sanitizer, target paths, collision resolution
# ---------------------------------------------------------------------------

def sanitize_stem(raw_title: str, max_len: int = 64) -> str:
    """Lowercase snake_case sanitizer with length cap + Windows reserved-name guard."""
    s = re.sub(r"[^a-z0-9]+", "_", (raw_title or "").strip().lower())
    s = re.sub(r"_+", "_", s).strip("_")
    if len(s) > max_len:
        s = s[:max_len].rstrip("_")
    if not s:
        return ""
    if s.upper() in _WINDOWS_RESERVED:
        s = f"{s}_"
    return s


_EXIF_PREFIX_RE = re.compile(r"^(\d{4}-\d{2})_(.*)$")


def sanitize_proposed_stem(raw_stem: str, max_len: int = 64) -> str:
    """Sanitize a proposed/edited filename stem while preserving a leading YYYY-MM_ prefix."""
    m = _EXIF_PREFIX_RE.match((raw_stem or "").strip())
    if m:
        ym, rest = m.group(1), m.group(2)
        clean_rest = sanitize_stem(rest, max_len=max_len)
        return f"{ym}_{clean_rest}" if clean_rest else ""
    return sanitize_stem(raw_stem, max_len=max_len)


def sanitize_folder_name(folder: str, max_len: int = 48) -> str:
    """Filesystem-safe folder name (keeps model's casing; strips invalid chars)."""
    s = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', "_", (folder or "").strip())
    s = re.sub(r"_+", "_", s).strip("_. ")
    if len(s) > max_len:
        s = s[:max_len].rstrip("_")
    return s or "Unsorted"


def _resolve_collision(base_rel: str, used: set[str], on_disk: set[str]) -> str:
    """Deterministic _01/_02… suffixing until the relative path is unique."""
    p = Path(base_rel)
    stem, suffix = p.stem, p.suffix
    parent = p.parent.as_posix() if str(p.parent) != "." else ""
    candidate = base_rel
    i = 1
    while candidate.lower() in used or candidate.lower() in on_disk:
        candidate = f"{parent}/{stem}_{i:02d}{suffix}" if parent else f"{stem}_{i:02d}{suffix}"
        i += 1
    return candidate


def compute_target(
    src_rel: str,
    raw_title: str,
    folder_rel: str,
    exif_prefix: bool,
    exif_ym: str | None,
    used: set[str],
    on_disk: set[str],
) -> tuple[str | None, str]:
    """Compute the final relative target path for one record.

    Returns (target_rel_path | None, reason). None target means skip.
    """
    src = Path(src_rel)
    stem = sanitize_stem(raw_title)
    if not stem:
        return None, "empty_title"
    if exif_prefix and exif_ym:
        stem = f"{exif_ym}_{stem}"
    ext = src.suffix  # preserve original extension casing (default)

    if folder_rel:
        base_rel = f"{folder_rel}/{stem}{ext}"
    else:
        # Rename-in-place: keep the file in its current directory.
        parent = src.parent.as_posix()
        base_rel = f"{parent}/{stem}{ext}" if parent not in (".", "") else f"{stem}{ext}"

    if base_rel == src_rel:
        return None, "no_change"

    final = _resolve_collision(base_rel, used, on_disk)
    return final, "ok"


# ---------------------------------------------------------------------------
# Manifest (resume support)
# ---------------------------------------------------------------------------

def _prompt_hash(mode: str, pinned_prompt: str, allowed_folders: list[str]) -> str:
    blob = f"{mode}|{pinned_prompt}|{','.join(allowed_folders)}"
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _manifest_header(mode: str, pinned_prompt: str, allowed_folders: list[str]) -> dict[str, Any]:
    return {
        "type": "header",
        "mode": mode,
        "prompt_hash": _prompt_hash(mode, pinned_prompt, allowed_folders),
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }


def load_manifest(
    root: Path,
    mode: str,
    pinned_prompt: str,
    allowed_folders: list[str],
    resume: bool,
) -> tuple[dict[tuple[str, int, int], dict[str, Any]], bool]:
    """Read an existing manifest; index 'ok' records by (rel_path, size, mtime_ns).

    Returns (index, is_resume). A matching mode/prompt-hash resumes automatically;
    a mismatch resumes only when the user explicitly requests resume.
    """
    manifest_path = root / MANIFEST_NAME
    if not manifest_path.is_file():
        return {}, False

    header_mode: str | None = None
    header_hash: str | None = None
    records: list[dict[str, Any]] = []
    try:
        with open(manifest_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if rec.get("type") == "header":
                    header_mode = rec.get("mode")
                    header_hash = rec.get("prompt_hash")
                else:
                    records.append(rec)
    except OSError:
        return {}, False

    current_hash = _prompt_hash(mode, pinned_prompt, allowed_folders)
    # Never resume records produced by an incompatible mode (e.g. rename -> sort_fixed).
    is_resume = (header_mode == mode) and ((header_hash == current_hash) or resume)
    if not is_resume:
        return {}, False

    index: dict[tuple[str, int, int], dict[str, Any]] = {}
    for rec in records:
        if rec.get("status") != "ok":
            continue
        rel = rec.get("rel_path")
        if not rel:
            continue
        key = (str(rel), int(rec.get("size", -1)), int(rec.get("mtime_ns", -1)))
        index[key] = rec
    return index, True


def write_manifest_header(root: Path, mode: str, pinned_prompt: str, allowed_folders: list[str], fresh: bool) -> None:
    """Ensure the manifest starts with a header line (truncate when starting fresh)."""
    manifest_path = root / MANIFEST_NAME
    if fresh or not manifest_path.is_file():
        with open(manifest_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(_manifest_header(mode, pinned_prompt, allowed_folders)) + "\n")
            f.flush()


def append_manifest_record(manifest_path: Path, record: dict[str, Any]) -> None:
    with open(manifest_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()


# ---------------------------------------------------------------------------
# Vision calls (stateless, prefix-cached, strict JSON grammar)
# ---------------------------------------------------------------------------

def build_system_prompt(mode: str, allowed_folders: list[str]) -> str:
    if mode == "sort_fixed":
        return SYSTEM_PROMPT_SORT_FIXED + f" Allowed folders: {', '.join(allowed_folders)}."
    if mode == "sort_auto":
        return SYSTEM_PROMPT_SORT_AUTO
    return SYSTEM_PROMPT_BASE


def build_messages(
    system_prompt: str,
    pinned_prompt: str,
    image_b64: str,
    breadcrumb: str,
) -> list[dict[str, Any]]:
    """Static system block + byte-identical pinned text, then image, then context.

    System + pinned text are identical across every image so llama-server hits
    ~100% KV prefix cache reuse.
    """
    context_text = f"Folder context: {breadcrumb}" if breadcrumb else "Folder context: (none)"
    return [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": pinned_prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
                {"type": "text", "text": context_text},
            ],
        },
    ]


def schema_for_mode(mode: str, allowed_folders: list[str]) -> dict[str, Any]:
    if mode == "sort_fixed":
        return {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "folder": {"type": "string", "enum": [*allowed_folders, "Unsorted"]},
            },
            "required": ["title", "folder"],
            "additionalProperties": False,
        }
    if mode == "sort_auto":
        return {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "caption": {"type": "string"},
            },
            "required": ["title", "caption"],
            "additionalProperties": False,
        }
    return {
        "type": "object",
        "properties": {"title": {"type": "string"}},
        "required": ["title"],
        "additionalProperties": False,
    }


def _extract_json(text: str) -> dict[str, Any]:
    """Robust JSON extraction from a model response (grammar-constrained, but be safe)."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    return {}


async def call_vision(
    client: httpx.AsyncClient,
    port: int,
    messages: list[dict[str, Any]],
    schema: dict[str, Any],
    max_tokens: int = 96,
    timeout: float = 180.0,
) -> dict[str, Any]:
    """Single stateless chat-completions call to the local slim vision server."""
    payload = {
        "messages": messages,
        "temperature": 0.1,
        "max_tokens": max_tokens,
        "cache_prompt": True,
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "organizer_result", "schema": schema},
        },
    }
    r = await client.post(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        json=payload,
        timeout=timeout,
    )
    r.raise_for_status()
    data = r.json()
    content = (data.get("choices") or [{}])[0].get("message", {}).get("content") or ""
    return _extract_json(content)


async def cluster_captions(
    client: httpx.AsyncClient,
    port: int,
    records: list[dict[str, Any]],
    batch_size: int = 24,
) -> dict[str, str]:
    """Pass 2 for sort_auto: text-only clustering of captions into <= 8 folders.

    Batched to stay inside the slim server's small context. Returns {record_id: folder}.
    """
    assignments: dict[str, str] = {}
    folder_names: list[str] = []  # insertion-ordered distinct folders (cap 8)
    folder_canon: dict[str, str] = {}  # lower -> canonical casing

    items = [
        {"id": r["id"], "caption": (r.get("caption") or r.get("raw_title") or "").strip()}
        for r in records
        if r.get("status") == "ok"
    ]

    schema = {
        "type": "object",
        "properties": {
            "assignments": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "folder": {"type": "string"},
                    },
                    "required": ["id", "folder"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["assignments"],
        "additionalProperties": False,
    }

    for i in range(0, len(items), batch_size):
        batch = items[i : i + batch_size]
        existing_hint = (
            f" Existing folders to reuse when applicable: {', '.join(folder_names)}."
            if folder_names
            else ""
        )
        messages = [
            {"role": "system", "content": CLUSTER_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "Group these images into at most 8 folders. Return one assignment "
                    f"per id.{existing_hint}\n" + json.dumps(batch, ensure_ascii=False)
                ),
            },
        ]
        max_tokens = min(4096, 64 * len(batch) + 96)
        try:
            result = await call_vision(client, port, messages, schema, max_tokens=max_tokens)
        except Exception as e:
            print(f"⚠️ [organizer] Clustering batch failed: {e}")
            for it in batch:
                assignments[it["id"]] = "Unsorted"
            continue
        for a in result.get("assignments", []):
            aid = str(a.get("id") or "")
            folder = str(a.get("folder") or "").strip()
            if not aid:
                continue
            low = folder.lower()
            if not folder or low == "unsorted":
                assignments[aid] = "Unsorted"
                continue
            if low in folder_canon:
                folder = folder_canon[low]
            elif len(folder_names) < 8:
                folder_names.append(folder)
                folder_canon[low] = folder
            else:
                folder = "Unsorted"
            assignments[aid] = folder

    # Anything unassigned (missing from model output) falls to Unsorted.
    for r in records:
        if r.get("status") == "ok" and r["id"] not in assignments:
            assignments[r["id"]] = "Unsorted"
    return assignments


# ---------------------------------------------------------------------------
# Scan worker
# ---------------------------------------------------------------------------

async def run_scan_job() -> None:
    """Background worker: boot slim vision, scan, cluster, propose, restore."""
    st = organizer_state
    try:
        await _scan_impl(st)
    except asyncio.CancelledError:
        raise
    except Exception as e:
        print(f"❌ [organizer] Scan job failed: {e}")
        st.emit({"type": "error", "message": str(e)})
    finally:
        # Restore the user's prior GPU chat model whenever something was
        # suspended or booted (never touch models when nothing changed).
        if st.vision_started or st.suspended_models:
            try:
                await asyncio.to_thread(_restore_models, VISION_MODEL_ID, st.suspended_models)
            except Exception as e:
                print(f"⚠️ [organizer] Model restore failed: {e}")
        st.finish()


def _restore_models(model_id: str, suspended: list[str]) -> None:
    import llama_server_manager

    llama_server_manager.restore_after_slim_vision(model_id, suspended)


async def _scan_impl(st: OrganizerState) -> None:
    cfg = st.config
    root = st.folder_path
    if root is None:
        raise RuntimeError("Organizer state has no folder path.")
    mode: str = st.mode
    pinned_prompt: str = cfg.get("pinned_prompt") or DEFAULT_PINNED_PROMPT
    allowed_folders: list[str] = cfg.get("allowed_folders") or []
    exif_prefix: bool = bool(cfg.get("exif_prefix"))
    eco_cooldown_ms: int = int(cfg.get("eco_cooldown_ms") or 0)

    # Nothing to do — skip booting the vision server entirely.
    if not st.images:
        st.emit({"type": "done", "cancelled": False, "summary": _summary(st), "plan": []})
        return

    # ── 1. Resume-index already-scanned records first (may skip model boot!) ──
    images: list[Path] = st.images
    resumed = st.resumed_records
    st.progress["total"] = len(images)

    used_lower: set[str] = set()  # in-batch collision tracking (tentative, for display)
    pending: list[tuple[str, Path, int]] = []
    resumed_emitted = 0
    for idx, img in enumerate(images):
        rel = img.relative_to(root).as_posix()
        try:
            img.stat()
        except OSError:
            st.progress["skipped"] += 1
            continue
        rec = resumed.get(rel)
        if rec is not None:
            # Cached result — emit straight to the review list (thumb regenerated).
            thumb = await asyncio.to_thread(make_thumbnail_only, img)
            proposed = rec.get("proposed_rel_path") or rel
            st.plan.append({
                "id": rec.get("id") or f"img_{idx:04d}",
                "rel_path": rel,
                "proposed_rel_path": proposed,
                "sidecars": rec.get("sidecars") or [],
                "exif_ym": rec.get("exif_ym"),
                "folder": rec.get("folder") or "",
                "raw_title": rec.get("raw_title") or "",
                "caption": rec.get("caption") or "",
                "status": "ok",
                "resumed": True,
            })
            used_lower.add(proposed.lower())
            st.progress["processed"] += 1
            resumed_emitted += 1
            st.emit({
                "type": "item_result",
                "item": st.plan[-1],
                "thumbnail_b64": thumb,
            })
            continue
        pending.append((rel, img, idx))

    if resumed_emitted > 0:
        st.emit({
            "type": "progress",
            "processed": st.progress["processed"],
            "total": st.progress["total"],
            "skipped": st.progress["skipped"],
            "errors": st.progress["errors"],
            "eta_sec": None,
            "current_rel_path": st.progress["current_rel_path"],
        })

    # ── 2. Boot slim vision server only if we actually need model inference ──
    needs_model = bool(pending) or (mode == "sort_auto" and any(p.get("status") == "ok" for p in st.plan))
    port: int | None = None
    if needs_model:
        st.set_status("booting", "Loading Gemma 4 Vision…")
        _, vision_max_tokens = get_vision_limits()
        ctx_size = 6144 if len(pinned_prompt) > 1200 else 4096
        ok, suspended, port = await asyncio.to_thread(
            _start_slim_vision, VISION_MODEL_ID, ctx_size, vision_max_tokens
        )
        st.suspended_models = suspended
        if not ok or port is None:
            raise RuntimeError(
                "Could not start the slim vision server (gemma-4-12b-qat). "
                "The Image Organizer runs local-only — no cloud fallback."
            )
        st.vision_started = True
        st.vision_port = port

        if st.cancel_event.is_set():
            final_plan = build_final_plan(st, exif_prefix)
            st.plan = final_plan
            st.emit({"type": "done", "cancelled": True, "summary": _summary(st), "plan": final_plan})
            return

    if pending and port is not None:
        st.set_status("scanning", "Scanning images…")

    manifest_path = root / MANIFEST_NAME
    system_prompt = build_system_prompt(mode, allowed_folders)
    schema = schema_for_mode(mode, allowed_folders)
    max_tokens = 160 if mode == "sort_auto" else 96

    if pending and port is not None:
        async with httpx.AsyncClient() as client:
            for rel, img, idx in pending:
                if st.cancel_event.is_set():
                    break
                t0 = time.perf_counter()
                st.progress["current_rel_path"] = rel

                try:
                    stat = img.stat()
                    size, mtime_ns = stat.st_size, stat.st_mtime_ns
                except OSError:
                    size, mtime_ns = -1, -1

                sidecar_rels = [s.relative_to(root).as_posix() for s in collect_sidecars(img)]
                breadcrumb = clean_breadcrumb(img.parent.relative_to(root))

                record: dict[str, Any] = {
                    "id": f"img_{idx:04d}",
                    "rel_path": rel,
                    "size": size,
                    "mtime_ns": mtime_ns,
                    "exif_ym": None,
                    "sidecars": sidecar_rels,
                    "raw_title": "",
                    "folder": "",
                    "caption": "",
                    "status": "ok",
                }

                try:
                    model_b64, thumb_b64 = await asyncio.to_thread(prepare_image, img)
                except Exception as e:
                    record["status"] = "error"
                    record["caption"] = f"preprocess failed: {e}"
                    append_manifest_record(manifest_path, record)
                    err_item = dict(record)
                    err_item["proposed_rel_path"] = rel
                    st.plan.append(err_item)
                    st.progress["errors"] += 1
                    st.emit({"type": "item_result", "item": err_item, "thumbnail_b64": None})
                    _update_progress(st, time.perf_counter() - t0)
                    continue

                record["exif_ym"] = await asyncio.to_thread(extract_exif_ym, img)

                messages = build_messages(system_prompt, pinned_prompt, model_b64, breadcrumb)

                try:
                    result = await call_vision(client, port, messages, schema, max_tokens=max_tokens)
                    raw_title = str(result.get("title") or "").strip()
                    if mode == "sort_fixed":
                        record["folder"] = str(result.get("folder") or "").strip()
                    if mode == "sort_auto":
                        record["caption"] = str(result.get("caption") or "").strip()
                    record["raw_title"] = raw_title
                    if not raw_title:
                        record["status"] = "skipped"
                        st.progress["skipped"] += 1
                except Exception as e:
                    record["status"] = "error"
                    record["caption"] = f"vision call failed: {e}"
                    st.progress["errors"] += 1

                append_manifest_record(manifest_path, record)

                # Tentative proposed path for live display (final collision resolve at done).
                folder_rel = sanitize_folder_name(record["folder"]) if (mode == "sort_fixed" and record["folder"]) else ""
                tentative, _reason = compute_target(
                    rel, record["raw_title"], folder_rel, exif_prefix, record["exif_ym"],
                    used_lower, set(),
                )
                plan_item = dict(record)
                plan_item["proposed_rel_path"] = tentative or rel
                st.plan.append(plan_item)
                used_lower.add(plan_item["proposed_rel_path"].lower())

                st.emit({
                    "type": "item_result",
                    "item": plan_item,
                    "thumbnail_b64": thumb_b64,
                })
                _update_progress(st, time.perf_counter() - t0)

                # Eco-mode cooldown — interruptible via cancel_event.
                if eco_cooldown_ms > 0 and not st.cancel_event.is_set():
                    try:
                        await asyncio.wait_for(st.cancel_event.wait(), timeout=eco_cooldown_ms / 1000.0)
                        break  # cancelled during cooldown
                    except asyncio.TimeoutError:
                        pass  # slept the full cooldown

    # ── 3. Pass 2 clustering (sort_auto only) ──
    if mode == "sort_auto" and port is not None and not st.cancel_event.is_set():
        st.set_status("clustering", "Clustering folders…")
        ok_records = [p for p in st.plan if p.get("status") == "ok"]
        if ok_records:
            async with httpx.AsyncClient() as client:
                assignments = await cluster_captions(client, port, ok_records)
            for p in ok_records:
                p["folder"] = assignments.get(p["id"], "Unsorted")

    # ── 4. Final proposals (Pass 2 sanitize + collision resolve) ──
    final_plan = build_final_plan(st, exif_prefix)
    st.plan = final_plan

    cancelled = st.cancel_event.is_set()
    st.emit({
        "type": "done",
        "cancelled": cancelled,
        "summary": _summary(st),
        "plan": final_plan,
    })


def _start_slim_vision(
    model_id: str,
    ctx_size: int,
    image_max_tokens: int | None = None,
) -> tuple[bool, list[str], int | None]:
    import llama_server_manager

    return llama_server_manager.start_slim_vision_server(
        model_id, ctx_size, image_max_tokens=image_max_tokens
    )


def _update_progress(st: OrganizerState, duration_sec: float) -> None:
    st.progress["processed"] += 1
    st.rolling_durations.append(duration_sec)
    remaining = max(0, st.progress["total"] - st.progress["processed"])
    if st.rolling_durations:
        avg = sum(st.rolling_durations) / len(st.rolling_durations)
        st.progress["eta_sec"] = round(avg * remaining, 1)
    st.emit({
        "type": "progress",
        "processed": st.progress["processed"],
        "total": st.progress["total"],
        "skipped": st.progress["skipped"],
        "errors": st.progress["errors"],
        "eta_sec": st.progress["eta_sec"],
        "current_rel_path": st.progress["current_rel_path"],
    })


def _summary(st: OrganizerState) -> dict[str, Any]:
    plan = st.plan
    ready = sum(1 for p in plan if p.get("status") == "ok" and p.get("proposed_rel_path") != p.get("rel_path"))
    skipped = sum(1 for p in plan if p.get("status") in ("skipped", "error"))
    sidecars = sum(len(p.get("sidecars") or []) for p in plan if p.get("status") == "ok")
    return {
        "total": len(plan),
        "ready": ready,
        "skipped": skipped,
        "sidecars": sidecars,
        "processed": st.progress["processed"],
        "errors": st.progress["errors"],
    }


def build_final_plan(st: OrganizerState, exif_prefix: bool) -> list[dict[str, Any]]:
    """Recompute every proposal with full collision resolution against disk."""
    root = st.folder_path
    if root is None:
        return []
    mode: str = st.mode

    batch_src_lower = {p["rel_path"].lower() for p in st.plan if p.get("status") == "ok"}
    on_disk_lower: set[str] = set()
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        for fn in filenames:
            if _is_hidden_or_internal(fn):
                continue
            rel = (Path(dirpath) / fn).relative_to(root).as_posix().lower()
            if rel not in batch_src_lower:
                on_disk_lower.add(rel)

    used: set[str] = set()
    final_plan: list[dict[str, Any]] = []
    for item in st.plan:
        out = dict(item)
        if item.get("status") != "ok":
            out["skip_reason"] = "refused" if item.get("status") == "skipped" else "error"
            final_plan.append(out)
            continue

        folder_rel = ""
        if mode in ("sort_fixed", "sort_auto") and item.get("folder"):
            folder_rel = sanitize_folder_name(str(item["folder"]))

        target, reason = compute_target(
            item["rel_path"],
            item.get("raw_title", ""),
            folder_rel,
            exif_prefix,
            item.get("exif_ym"),
            used,
            on_disk_lower,
        )
        if target is None:
            out["status"] = "skipped"
            out["skip_reason"] = reason
            final_plan.append(out)
            continue

        used.add(target.lower())
        # Sidecars inherit the exact same stem in the same target directory.
        dst = Path(target)
        sidecar_targets = [
            f"{dst.parent.as_posix()}/{dst.stem}{Path(sc).suffix}"
            if str(dst.parent) != "." else f"{dst.stem}{Path(sc).suffix}"
            for sc in (item.get("sidecars") or [])
        ]
        out["proposed_rel_path"] = target
        out["sidecar_targets"] = sidecar_targets
        final_plan.append(out)
    return final_plan


# ---------------------------------------------------------------------------
# Apply (atomic renames/moves + undo journal)
# ---------------------------------------------------------------------------

def _atomic_move(src: Path, dst: Path) -> None:
    """os.replace-based move; two-step temp bounce for Windows case-only renames."""
    if str(src).lower() == str(dst).lower() and src.name != dst.name:
        tmp = src.with_name(src.name + ".__osia_tmp__")
        os.replace(src, tmp)
        os.replace(tmp, dst)
    else:
        os.replace(src, dst)


def load_manifest_records(root: Path) -> dict[str, dict[str, Any]]:
    """Index manifest records by id (for /apply re-validation)."""
    manifest_path = root / MANIFEST_NAME
    records: dict[str, dict[str, Any]] = {}
    if not manifest_path.is_file():
        return records
    try:
        with open(manifest_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if rec.get("type") == "header" or not rec.get("id"):
                    continue
                records[str(rec["id"])] = rec
    except OSError:
        pass
    return records


def apply_changes(
    root: Path,
    items: list[dict[str, Any]],
    records: dict[str, dict[str, Any]],
    mode: str,
    allowed_folders: list[str],
    exif_prefix: bool,
) -> dict[str, Any]:
    """Execute the dry-run plan: sanitize, collision-resolve, move + sidecars, journal."""
    applied = 0
    sidecars_moved = 0
    applied_items: list[dict[str, str]] = []
    skipped: list[dict[str, Any]] = []
    operations: list[dict[str, str]] = []
    created_dirs: list[str] = []

    batch_src_lower = set()
    for item in items:
        rec = records.get(str(item.get("id")))
        if rec:
            batch_src_lower.add(rec["rel_path"].lower())

    on_disk_lower: set[str] = set()
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        for fn in filenames:
            if _is_hidden_or_internal(fn):
                continue
            rel = (Path(dirpath) / fn).relative_to(root).as_posix().lower()
            if rel not in batch_src_lower:
                on_disk_lower.add(rel)

    # Phase A: validate and resolve all target paths before touching disk, so
    # chain/cyclic renames (e.g. a.jpg -> b.jpg, b.jpg -> a.jpg) can be staged
    # safely without ever overwriting a source file.
    planned_moves: list[dict[str, Any]] = []
    used: set[str] = set()

    for item in items:
        item_id = str(item.get("id") or "")
        rec = records.get(item_id)
        if rec is None:
            skipped.append({"id": item_id, "reason": "unknown_item"})
            continue
        if rec.get("status") != "ok":
            skipped.append({"id": item_id, "rel_path": rec.get("rel_path"), "reason": "not_scanned_ok"})
            continue

        src = root / rec["rel_path"]
        if not src.is_file():
            skipped.append({"id": item_id, "rel_path": rec["rel_path"], "reason": "source_missing"})
            continue

        # Re-validate the (possibly user-edited) proposed path through Pass 2 rules.
        proposed = Path(str(item.get("proposed_rel_path") or ""))
        if not proposed.name or proposed.is_absolute() or ".." in proposed.parts:
            skipped.append({"id": item_id, "rel_path": rec["rel_path"], "reason": "invalid_target"})
            continue

        edited_stem = sanitize_proposed_stem(proposed.stem)
        if not edited_stem:
            skipped.append({"id": item_id, "rel_path": rec["rel_path"], "reason": "empty_title"})
            continue
        ext = proposed.suffix or src.suffix  # preserve original extension casing
        folder_rel = proposed.parent.as_posix() if str(proposed.parent) not in (".", "") else ""
        if mode in ("sort_fixed", "sort_auto") and folder_rel:
            folder_rel = sanitize_folder_name(folder_rel)

        base_rel = f"{folder_rel}/{edited_stem}{ext}" if folder_rel else f"{edited_stem}{ext}"
        if base_rel == rec["rel_path"]:
            skipped.append({"id": item_id, "rel_path": rec["rel_path"], "reason": "no_change"})
            continue

        final_rel = _resolve_collision(base_rel, used, on_disk_lower)
        used.add(final_rel.lower())
        planned_moves.append({
            "id": item_id,
            "rec": rec,
            "src_rel": rec["rel_path"],
            "src": src,
            "dst_rel": final_rel,
            "dst": root / final_rel,
            "folder_rel": folder_rel,
        })

    # Phase B: detect any destination that collides with another move's source
    # (chain or swap cycle) and stage conflicting sources to temp names first.
    all_dst_lower = {m["dst_rel"].lower() for m in planned_moves}
    staged_src: dict[int, Path] = {}
    stage_token = uuid.uuid4().hex[:6]
    for idx, m in enumerate(planned_moves):
        src_low = m["src_rel"].lower()
        dst_low = m["dst_rel"].lower()
        # Only need staging when another item targets our source path (not a self case-only rename).
        if src_low in all_dst_lower and src_low != dst_low:
            tmp_src = m["src"].with_name(f"{m['src'].name}.__osia_stage_{stage_token}_{idx}__")
            try:
                os.replace(m["src"], tmp_src)
                staged_src[idx] = tmp_src
            except OSError as e:
                skipped.append({"id": m["id"], "rel_path": m["src_rel"], "reason": f"stage_failed: {e}"})
                m["skip"] = True

    # Phase C: execute final moves + sidecars.
    for idx, m in enumerate(planned_moves):
        if m.get("skip"):
            continue
        rec = m["rec"]
        cur_src: Path = staged_src.get(idx, m["src"])
        dst: Path = m["dst"]
        folder_rel: str = m["folder_rel"]
        final_rel: str = m["dst_rel"]
        try:
            if folder_rel and not (root / folder_rel).is_dir():
                created_dirs.append(folder_rel)
            dst.parent.mkdir(parents=True, exist_ok=True)
            _atomic_move(cur_src, dst)
        except OSError as e:
            skipped.append({"id": m["id"], "rel_path": m["src_rel"], "reason": f"move_failed: {e}"})
            continue
        operations.append({"from": m["src_rel"], "to": final_rel})
        applied_items.append({"id": m["id"], "from": m["src_rel"], "to": final_rel})
        applied += 1

        # Sidecars move in lockstep with the parent image's new stem.
        dst_stem = dst.stem
        for sc_rel in rec.get("sidecars") or []:
            sc_src = root / sc_rel
            sc_dst = dst.parent / f"{dst_stem}{sc_src.suffix}"
            is_sc_case_only = str(sc_src).lower() == str(sc_dst).lower() and sc_src.name != sc_dst.name
            if not sc_src.is_file() or (sc_dst.exists() and not is_sc_case_only):
                continue
            try:
                _atomic_move(sc_src, sc_dst)
                operations.append({"from": sc_rel, "to": sc_dst.relative_to(root).as_posix()})
                sidecars_moved += 1
            except OSError:
                pass  # sidecar move failure is non-fatal; journal keeps image op

    # Undo journal (atomic write) + partial-apply-safe manifest update.
    # Only retire the manifest completely when no unapplied 'ok' records remain;
    # otherwise rewrite it without the just-applied IDs so the user can apply
    # remaining checked rows in a second pass without hitting 'unknown_item'.
    undo_available = False
    if operations:
        journal = {
            "transaction_id": f"tx_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            "applied_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "created_dirs": created_dirs,
            "operations": operations,
        }
        journal_path = root / UNDO_NAME
        tmp = journal_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(journal, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, journal_path)
        undo_available = True

        applied_id_set = {a["id"] for a in applied_items}
        manifest_path = root / MANIFEST_NAME
        if manifest_path.is_file():
            try:
                kept_lines: list[str] = []
                remaining_ok = 0
                with open(manifest_path, encoding="utf-8") as mf:
                    for line in mf:
                        raw = line.strip()
                        if not raw:
                            continue
                        try:
                            rec_obj = json.loads(raw)
                        except json.JSONDecodeError:
                            continue
                        if rec_obj.get("type") == "header":
                            kept_lines.append(raw)
                            continue
                        if str(rec_obj.get("id") or "") in applied_id_set:
                            continue
                        kept_lines.append(raw)
                        if rec_obj.get("status") == "ok":
                            remaining_ok += 1
                if remaining_ok == 0:
                    manifest_path.unlink(missing_ok=True)
                else:
                    m_tmp = manifest_path.with_suffix(".jsonl.tmp")
                    m_tmp.write_text("\n".join(kept_lines) + "\n", encoding="utf-8")
                    os.replace(m_tmp, manifest_path)
            except OSError:
                pass

    return {
        "applied_count": applied,
        "applied_items": applied_items,
        "sidecars_moved": sidecars_moved,
        "skipped": skipped,
        "undo_available": undo_available,
    }


def undo_last(root: Path) -> dict[str, Any]:
    """Reverse the last .osia_organize_undo.json transaction safely."""
    journal_path = root / UNDO_NAME
    if not journal_path.is_file():
        return {"restored_count": 0, "skipped": [], "error": "No undo journal found for this folder."}

    try:
        journal = json.loads(journal_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        return {"restored_count": 0, "skipped": [], "error": f"Undo journal unreadable: {e}"}

    restored = 0
    restored_ops: list[dict[str, str]] = []
    skipped: list[dict[str, Any]] = []
    for op in reversed(journal.get("operations", [])):
        frm_rel, to_rel = op.get("from", ""), op.get("to", "")
        frm, to = root / frm_rel, root / to_rel
        if not to.is_file():
            skipped.append({"from": frm_rel, "to": to_rel, "reason": "target_missing"})
            continue
        is_case_only = str(frm).lower() == str(to).lower() and frm.name != to.name
        if frm.exists() and not is_case_only:
            skipped.append({"from": frm_rel, "to": to_rel, "reason": "source_exists"})
            continue
        try:
            frm.parent.mkdir(parents=True, exist_ok=True)
            _atomic_move(to, frm)
            restored += 1
            restored_ops.append({"from": frm_rel, "to": to_rel})
        except OSError as e:
            skipped.append({"from": frm_rel, "to": to_rel, "reason": f"restore_failed: {e}"})

    # Remove directories that the transaction created (only if now empty).
    for dir_rel in journal.get("created_dirs", []):
        dp = root / dir_rel
        try:
            if dp.is_dir() and not any(dp.iterdir()):
                dp.rmdir()
        except OSError:
            pass

    try:
        journal_path.unlink()
    except OSError:
        pass

    return {"restored_count": restored, "restored_ops": restored_ops, "skipped": skipped}


def undo_available(root: Path) -> bool:
    return (root / UNDO_NAME).is_file()


# ---------------------------------------------------------------------------
# Scan preparation (called synchronously from the /start endpoint)
# ---------------------------------------------------------------------------

def prepare_scan(
    folder_path: str,
    recursive: bool,
    mode: str,
    pinned_prompt: str,
    allowed_folders: list[str],
    exif_prefix: bool,
    eco_cooldown_ms: int,
    resume: bool,
) -> dict[str, Any]:
    """Validate input, discover images, resume-index the manifest, arm organizer_state.

    Raises ValueError on invalid input. Sets organizer_state.is_running = True.
    Returns {job_id, total_discovered, resumed_count}.
    """
    if organizer_state.is_running:
        raise ValueError("A scan is already in progress.")
    if mode not in ("rename", "sort_fixed", "sort_auto"):
        raise ValueError(f"Invalid mode '{mode}'.")
    allowed_folders = [f.strip() for f in (allowed_folders or []) if f.strip()]
    if mode == "sort_fixed" and not allowed_folders:
        raise ValueError("sort_fixed mode requires a non-empty allowed_folders list.")
    if mode == "sort_auto" and allowed_folders:
        allowed_folders = []  # auto mode generates its own folders

    root = Path(folder_path).expanduser()
    try:
        root = root.resolve()
    except OSError:
        pass
    if not root.is_dir():
        raise ValueError(f"Folder not found: {root}")
    if not os.access(root, os.R_OK):
        raise ValueError(f"Folder is not readable: {root}")

    images = discover_images(root, recursive)
    resumed_index, is_resume = load_manifest(
        root, mode, pinned_prompt or DEFAULT_PINNED_PROMPT, allowed_folders, resume
    )
    if is_resume and not resumed_index:
        # Manifest existed but nothing matched — start fresh.
        is_resume = False

    effective_prompt = pinned_prompt or DEFAULT_PINNED_PROMPT
    resumed_by_rel: dict[str, dict[str, Any]] = {}
    if is_resume:
        # Re-issue fresh discovery-index IDs and rewrite the manifest atomically,
        # so stale rows from prior runs can never collide with current record IDs.
        resumed_rows: list[dict[str, Any]] = []
        for idx, img in enumerate(images):
            rel = img.relative_to(root).as_posix()
            try:
                stat = img.stat()
            except OSError:
                continue
            rec = resumed_index.get((rel, stat.st_size, stat.st_mtime_ns))
            if rec is None:
                continue
            rec = dict(rec)
            rec["id"] = f"img_{idx:04d}"
            resumed_by_rel[rel] = rec
            resumed_rows.append(rec)
        manifest_path = root / MANIFEST_NAME
        tmp = manifest_path.with_suffix(".jsonl.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(json.dumps(_manifest_header(mode, effective_prompt, allowed_folders)) + "\n")
            for rec in resumed_rows:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
        os.replace(tmp, manifest_path)
    else:
        write_manifest_header(root, mode, effective_prompt, allowed_folders, fresh=True)

    job_id = f"job_{uuid.uuid4().hex[:8]}"
    organizer_state.images = images
    organizer_state.resumed_records = resumed_by_rel
    organizer_state.begin_scan(
        job_id, root, mode,  # type: ignore[arg-type]
        {
            "recursive": recursive,
            "pinned_prompt": pinned_prompt,
            "allowed_folders": allowed_folders,
            "exif_prefix": exif_prefix,
            "eco_cooldown_ms": eco_cooldown_ms,
        },
    )
    return {
        "job_id": job_id,
        "total_discovered": len(images),
        "resumed_count": len(resumed_by_rel),
    }


# ---------------------------------------------------------------------------
# Phase 3 — lightweight structured NL parser for the chat handoff (no LLM)
# ---------------------------------------------------------------------------

_ORGANIZER_INTENT = re.compile(
    r"\b(?:organize|organise|rename|sort|tidy|clean\s*up)\b[^.!?]*"
    r"\b(?:photos?|images?|pics?|pictures?)\b",
    re.IGNORECASE,
)
_ORGANIZER_DIRECT = re.compile(r"\b(?:image|photo)\s+organizer\b", re.IGNORECASE)


_QUESTION_PREFIX = re.compile(
    r"^\s*(?:how\s+(?:do|can|should|to)\b|what\s+(?:is|are)\b|why\s+|"
    r"explain\b|tell\s+me\s+how\b|can\s+you\s+explain\b|describe\b)",
    re.IGNORECASE,
)


def is_organizer_persona(persona: dict[str, Any] | None) -> bool:
    """Return True when the active persona is the dedicated Image Organizer persona."""
    if not isinstance(persona, dict):
        return False
    if persona.get("organizer_mode") is True:
        return True
    name = str(persona.get("name") or "").strip().lower()
    return name in ("image organizer", "image_organizer", "photo organizer")


def parse_organizer_request(message: str, *, require_intent: bool = False) -> dict[str, Any]:
    """Extract {folder_path, recursive, mode, pinned_prompt, allowed_folders,
    exif_prefix, auto_start} from a user prompt sent to the Image Organizer persona.

    Returns {"matched": bool, "config": {...}, "reply": str}. No LLM call —
    when invoked under the Image Organizer persona (require_intent=False),
    any non-empty prompt is accepted and mapped to a dry-run scan config.
    If folder_path exists on disk, auto_start=True launches Gemma immediately.
    """
    text = (message or "").strip()
    if not text:
        return {"matched": False, "config": {}, "reply": ""}
    lower = text.lower()
    if require_intent:
        is_direct = bool(_ORGANIZER_DIRECT.search(text))
        if not is_direct and (_QUESTION_PREFIX.search(text) or text.endswith("?")):
            return {"matched": False, "config": {}, "reply": ""}
        if not (is_direct or _ORGANIZER_INTENT.search(text)):
            return {"matched": False, "config": {}, "reply": ""}

    # ── mode + allowed folders ──
    mode = "rename"
    allowed: list[str] = []
    m_into = re.search(r"\b(?:sort|move)\s+(?:them\s+)?into\s+([^.:!?\n]+)", lower)
    if not m_into and re.search(r"\bsort\b|\bmove\b", lower):
        m_into = re.search(r"\binto\s+([^.:!?\n]+)", lower)
    if m_into:
        # Slice the ORIGINAL text at the match offsets to preserve casing
        # (offsets are only valid when lowercasing didn't change the length).
        raw_list = (
            text[m_into.start(1) : m_into.end(1)]
            if len(text) == len(lower)
            else m_into.group(1)
        )
        # Strip trailing options like "without dates" / "with dates" from the folder list.
        raw_list = re.sub(r"\b(?:with|without|no)\s+dates?\b.*$", "", raw_list, flags=re.IGNORECASE).strip()
        allowed = [
            p.strip()
            for p in re.split(r"[,;/]|\band\b", raw_list, flags=re.IGNORECASE)
            if p.strip()
        ]
        # "sort them into folders" (no actual list) is not a folder name.
        if len(allowed) == 1 and allowed[0].lower() in {
            "folders", "folder", "subfolders", "new folders", "their own folders",
        }:
            allowed = []
    if allowed:
        mode = "sort_fixed"
    elif re.search(
        r"\b(?:auto|decide|figure\s*out|your\s+own)\b[^.!?]*\bfolders?\b", lower
    ) or re.search(
        r"\bfolders?\b[^.!?]*"
        r"\b(?:auto|decide|figure\s*out|themselves|yourself|by\s+itself)\b",
        lower,
    ) or re.search(r"\bsort\b|\bmove\b", lower):
        mode = "sort_auto"

    # ── folder path (quoted path, 'in <path>', or standalone path token) ──
    folder_path = ""
    m_quoted = re.search(r"""["'`]([^"'`\n]+)["'`]""", text)
    if m_quoted and ("/" in m_quoted.group(1) or "\\" in m_quoted.group(1)):
        folder_path = m_quoted.group(1).strip()
    if not folder_path:
        m_in = re.search(r"\bin\s+([~/\w][^\s]*[/\\][^\s]*)", text)
        if m_in:
            folder_path = m_in.group(1).rstrip(".,;:")
    if not folder_path:
        m_bare = re.search(r"(?:^|\s)((?:~?/|~/|[A-Za-z]:\\)[^\s,;\"']+)", text)
        if m_bare:
            folder_path = m_bare.group(1).rstrip(".,;:")

    # ── boolean hints ──
    recursive = not re.search(
        r"\b(?:only|just)\s+(?:this|the)\s+folder\b|\btop[- ]level only\b"
        r"|\bnot\s+recursive\b",
        lower,
    )
    exif_prefix = not re.search(r"\b(?:no|without)\s+dates?\b", lower)

    # ── pinned prompt (quoted text after a naming verb, or user's instructions) ──
    pinned_prompt = ""
    m_prompt = re.search(
        r"\b(?:call\s+them|named?|title\s+them)\s+[\"']([^\"']+)[\"']",
        text,
        re.IGNORECASE,
    )
    if m_prompt:
        pinned_prompt = m_prompt.group(1)
    elif not require_intent:
        # In Image Organizer persona mode, forward the user's instructions
        # (minus the raw path) as the pinned prompt for Gemma if non-trivial.
        remainder = text
        if folder_path:
            remainder = remainder.replace(folder_path, "").strip(" -—:,\"'`")
        if len(remainder) >= 4:
            pinned_prompt = remainder

    # Auto-start immediately when a valid existing folder was given (and mode config is valid).
    folder_exists = False
    if folder_path:
        try:
            folder_exists = Path(folder_path).expanduser().is_dir()
        except OSError:
            folder_exists = False
    auto_start = folder_exists and (mode != "sort_fixed" or bool(allowed))

    config: dict[str, Any] = {
        "folder_path": folder_path,
        "recursive": recursive,
        "mode": mode,
        "pinned_prompt": pinned_prompt,
        "allowed_folders": allowed,
        "exif_prefix": exif_prefix,
        "auto_start": auto_start,
    }
    reply_parts = []
    if folder_path:
        reply_parts.append(f"folder `{folder_path}`")
    reply_parts.append(f"mode: {mode.replace('_', ' ')}")
    if allowed:
        reply_parts.append("folders: " + ", ".join(allowed))
    if auto_start:
        reply = (
            "Starting Gemma 4 Image Organizer ("
            + ", ".join(reply_parts)
            + "). Opening live progress…"
        )
    else:
        reply = (
            "Opened the Image Organizer with your settings ("
            + ", ".join(reply_parts)
            + "). Pick your folder and click **Start dry-run scan**."
        )
    return {"matched": True, "config": config, "reply": reply}
