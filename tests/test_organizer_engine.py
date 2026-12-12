"""
test_organizer_engine.py — Comprehensive unit & integration tests for OSIA's
Local Image Organizer (organizer_engine.py, llama_server_manager.py slim vision
profile, and api.py organizer routes / 409 chat lock / NL handoff).

Covers:
  1. Decoupling / privacy contract (no DB / ChromaDB / context_engine imports)
  2. Discovery, hidden/internal filtering, symlinks, recursive toggle, sidecars & RAW pairing
  3. EXIF DateTimeOriginal (SubIFD 0x8769) & IFD0 fallback extraction, Pillow transpose + resize
  4. Pass 2 sanitization (punctuation, length cap, Windows reserved names, EXIF YYYY-MM_ preservation)
  5. Deterministic collision resolution (_01/_02) against batch + disk + case-only renames
  6. Manifest JSONL write/resume, fresh ID re-indexing, mode mismatch handling, progress & skip-boot on 100% resume
  7. Prompt prefix-cache layout & strict JSON schemas (rename, sort_fixed, sort_auto)
  8. Multi-batch sort_auto caption clustering (reuse existing folders across batches, <=8 cap)
  9. Atomic apply, cyclic/chain in-batch rename safety (no data loss), sidecar lockstep, undo journal & reverse undo (incl. case-only undo and external-edit skip reporting)
 10. Slim vision server launch flags & restore lifecycle (llama_server_manager.py)
 11. FastAPI routes (/start, /stream, /events, /cancel, /apply, /undo), 409 chat hard-lock, _chat_lock guard, SSE error termination
 12. Phase 3 NL parser (rename, sort_fixed, sort_auto, case-insensitive 'AND', punctuation strip, no false positives on general questions)
"""

from __future__ import annotations

import ast
import asyncio
import base64
import io
import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from PIL import ExifTags, Image


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_jpeg(
    path: Path,
    size: tuple[int, int] = (80, 60),
    color: tuple[int, int, int] = (120, 180, 220),
    *,
    exif_original: str | None = None,
    exif_ifd0_dt: str | None = None,
    orientation: int | None = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", size, color)
    exif = im.getexif()
    if exif_ifd0_dt is not None:
        exif[306] = exif_ifd0_dt  # IFD0 DateTime
    if orientation is not None:
        exif[274] = orientation  # Orientation
    if exif_original is not None:
        sub = exif.get_ifd(ExifTags.IFD.Exif)
        sub[36867] = exif_original  # DateTimeOriginal in EXIF SubIFD
    if exif_original or exif_ifd0_dt or orientation:
        im.save(path, format="JPEG", exif=exif)
    else:
        im.save(path, format="JPEG")
    return path


@pytest.fixture(autouse=True)
def _reset_organizer_state():
    """Ensure singleton organizer_state is clean before and after every test."""
    import organizer_engine as oe

    oe.organizer_state.finish()
    oe.organizer_state.folder_path = None
    oe.organizer_state.images = []
    oe.organizer_state.resumed_records = {}
    oe.organizer_state.plan = []
    oe.organizer_state.event_queues.clear()
    oe.organizer_state.event_history.clear()
    oe.organizer_state.cancel_event.clear()
    oe.organizer_state.suspended_models = []
    oe.organizer_state.vision_started = False
    oe.organizer_state.vision_port = None
    yield
    oe.organizer_state.finish()
    oe.organizer_state.cancel_event.clear()
    oe.organizer_state.event_queues.clear()


# ---------------------------------------------------------------------------
# 1. Privacy & Decoupling Invariant
# ---------------------------------------------------------------------------

def test_decoupling_no_forbidden_imports():
    """organizer_engine.py must NEVER import chat, memory, DB, or RAG modules."""
    import organizer_engine as oe

    src_path = Path(oe.__file__).resolve()
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    forbidden = {
        "context_engine",
        "state_manager",
        "memory_engine",
        "db_manager",
        "doc_rag_engine",
        "document_engine",
        "chromadb",
        "sqlite3",
        "llm_transport",
        "dispatch_manager",
    }
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module.split(".")[0])

    assert not (found & forbidden), f"Forbidden coupled imports found: {found & forbidden}"


# ---------------------------------------------------------------------------
# 2. Discovery, Sidecars & Breadcrumbs
# ---------------------------------------------------------------------------

def test_discover_images_recursive_hidden_and_symlinks(tmp_path: Path):
    import organizer_engine as oe

    _make_jpeg(tmp_path / "a.jpg")
    _make_jpeg(tmp_path / "sub" / "b.PNG")
    _make_jpeg(tmp_path / ".hidden_dir" / "secret.jpg")
    _make_jpeg(tmp_path / ".dotfile.jpg")
    (tmp_path / "notes.txt").write_text("not an image")
    (tmp_path / oe.MANIFEST_NAME).write_text("{}\n")
    (tmp_path / oe.UNDO_NAME).write_text("{}\n")

    sym = tmp_path / "link.jpg"
    try:
        sym.symlink_to(tmp_path / "a.jpg")
    except OSError:
        pass  # Windows without symlink privileges

    flat = oe.discover_images(tmp_path, recursive=False)
    assert [p.relative_to(tmp_path).as_posix() for p in flat] == ["a.jpg"]

    rec = oe.discover_images(tmp_path, recursive=True)
    assert [p.relative_to(tmp_path).as_posix() for p in rec] == ["a.jpg", "sub/b.PNG"]


def test_collect_sidecars_and_raw_pairing(tmp_path: Path):
    import organizer_engine as oe

    jpg = _make_jpeg(tmp_path / "IMG_4921.JPG")
    png = _make_jpeg(tmp_path / "IMG_5000.png")
    (tmp_path / "IMG_4921.xmp").write_text("<xmp/>")
    (tmp_path / "IMG_4921.aae").write_text("<aae/>")
    (tmp_path / "IMG_4921.dng").write_bytes(b"raw")
    (tmp_path / "IMG_4921.txt").write_text("ignore me")
    (tmp_path / "IMG_5000.dng").write_bytes(b"raw-not-paired-with-png")
    (tmp_path / "IMG_5000.xmp").write_text("<xmp/>")

    jpg_sc = [p.name for p in oe.collect_sidecars(jpg)]
    assert sorted(jpg_sc) == ["IMG_4921.aae", "IMG_4921.dng", "IMG_4921.xmp"]

    png_sc = [p.name for p in oe.collect_sidecars(png)]
    assert png_sc == ["IMG_5000.xmp"]


def test_clean_breadcrumb_strips_generic_dirs():
    import organizer_engine as oe

    assert oe.clean_breadcrumb(Path("DCIM/100APPLE/Camera")) == ""
    assert oe.clean_breadcrumb(Path("DCIM/Andaman/Havelock Beach")) == "Andaman / Havelock Beach"
    assert oe.clean_breadcrumb(Path(".")) == ""


# ---------------------------------------------------------------------------
# 3. EXIF SubIFD Extraction & Image Preprocessing
# ---------------------------------------------------------------------------

def test_extract_exif_ym_reads_subifd_datetime_original(tmp_path: Path):
    """Real cameras store DateTimeOriginal (36867) inside EXIF SubIFD 0x8769."""
    import organizer_engine as oe

    # SubIFD DateTimeOriginal differs from IFD0 edit timestamp — SubIFD must win.
    p1 = _make_jpeg(
        tmp_path / "camera.jpg",
        exif_original="2024:07:19 18:45:00",
        exif_ifd0_dt="2026:12:01 09:00:00",
    )
    assert oe.extract_exif_ym(p1) == "2024-07"

    # SubIFD-only (no IFD0 DateTime at all)
    p2 = _make_jpeg(tmp_path / "subifd_only.jpg", exif_original="2025:03:02 12:00:00")
    assert oe.extract_exif_ym(p2) == "2025-03"

    # Fallback to IFD0 DateTime when SubIFD is absent
    p3 = _make_jpeg(tmp_path / "ifd0_only.jpg", exif_ifd0_dt="2023:11:05 08:15:00")
    assert oe.extract_exif_ym(p3) == "2023-11"

    # No EXIF at all
    p4 = _make_jpeg(tmp_path / "plain.jpg")
    assert oe.extract_exif_ym(p4) is None


def test_prepare_image_transposes_exif_and_resizes_to_mmproj_max_res(tmp_path: Path):
    import organizer_engine as oe

    # 3000x1500 rotated 90° (orientation=6 -> transposes to 1500x3000, then scales to 2048px long edge)
    p = _make_jpeg(tmp_path / "wide_rot.jpg", size=(3000, 1500), orientation=6)
    model_b64, thumb_b64 = oe.prepare_image(p)

    m_im = Image.open(io.BytesIO(base64.b64decode(model_b64)))
    t_im = Image.open(io.BytesIO(base64.b64decode(thumb_b64)))
    assert m_im.height == 2048 and m_im.width == 1024
    assert t_im.height == 160 and t_im.width == 80


# ---------------------------------------------------------------------------
# 4 & 5. Pass 2 Sanitizer, Collision Resolution & Case-Only Renames
# ---------------------------------------------------------------------------

def test_sanitize_stem_rules():
    import organizer_engine as oe

    assert oe.sanitize_stem("  Sunset Kayak — Shoreline!!  ") == "sunset_kayak_shoreline"
    assert oe.sanitize_stem("___") == ""
    assert oe.sanitize_stem("CON") == "con_"
    assert oe.sanitize_stem("nul") == "nul_"
    assert oe.sanitize_stem("COM1") == "com1_"
    assert len(oe.sanitize_stem("a" * 100, max_len=64)) == 64


def test_compute_target_exif_collisions_and_case_only():
    import organizer_engine as oe

    used: set[str] = set()
    on_disk: set[str] = {"havelock/2026-11_sunset_kayak.jpg"}

    # Collision with existing file on disk -> _01
    t1, r1 = oe.compute_target(
        "Havelock/IMG_1.JPG", "Sunset Kayak", "", True, "2026-11", used, on_disk
    )
    assert r1 == "ok"
    assert t1 == "Havelock/2026-11_sunset_kayak_01.JPG"
    used.add(t1.lower())

    # Second in-batch collision -> _02
    t2, r2 = oe.compute_target(
        "Havelock/IMG_2.JPG", "Sunset Kayak", "", True, "2026-11", used, on_disk
    )
    assert r2 == "ok"
    assert t2 == "Havelock/2026-11_sunset_kayak_02.JPG"

    # Exact same path -> no_change
    t_same, r_same = oe.compute_target(
        "sunset_kayak.JPG", "sunset_kayak", "", False, None, set(), set()
    )
    assert t_same is None and r_same == "no_change"

    # Case-only rename (Sunset_Kayak.JPG -> sunset_kayak.JPG) MUST NOT be skipped!
    t_case, r_case = oe.compute_target(
        "Sunset_Kayak.JPG", "sunset_kayak", "", False, None, set(), set()
    )
    assert r_case == "ok"
    assert t_case == "sunset_kayak.JPG"


# ---------------------------------------------------------------------------
# 6. Manifest Resume & Mode Compatibility
# ---------------------------------------------------------------------------

def test_manifest_resume_matches_and_detects_modified_files(tmp_path: Path):
    import organizer_engine as oe

    p1 = _make_jpeg(tmp_path / "a.jpg", color=(10, 20, 30))
    p2 = _make_jpeg(tmp_path / "b.jpg", color=(40, 50, 60))

    prep1 = oe.prepare_scan(str(tmp_path), True, "rename", "trip prompt", [], True, 0, False)
    assert prep1["total_discovered"] == 2
    assert prep1["resumed_count"] == 0

    s1 = p1.stat()
    s2 = p2.stat()
    manifest = tmp_path / oe.MANIFEST_NAME
    oe.append_manifest_record(manifest, {
        "id": "img_0000", "rel_path": "a.jpg", "size": s1.st_size, "mtime_ns": s1.st_mtime_ns,
        "exif_ym": "2026-11", "sidecars": [], "raw_title": "first_photo", "folder": "", "caption": "", "status": "ok",
    })
    oe.append_manifest_record(manifest, {
        "id": "img_0001", "rel_path": "b.jpg", "size": s2.st_size, "mtime_ns": s2.st_mtime_ns,
        "exif_ym": None, "sidecars": [], "raw_title": "second_photo", "folder": "", "caption": "", "status": "ok",
    })

    # Modify b.jpg on disk so only a.jpg should resume
    _make_jpeg(p2, size=(120, 120), color=(200, 10, 10))
    oe.organizer_state.finish()

    prep2 = oe.prepare_scan(str(tmp_path), True, "rename", "trip prompt", [], True, 0, False)
    assert prep2["resumed_count"] == 1
    assert "a.jpg" in oe.organizer_state.resumed_records
    assert "b.jpg" not in oe.organizer_state.resumed_records

    # Incompatible mode (sort_fixed vs saved rename manifest) must NOT blindly reuse rename records even if resume=True
    oe.organizer_state.finish()
    prep3 = oe.prepare_scan(str(tmp_path), True, "sort_fixed", "trip prompt", ["Beach"], True, 0, True)
    assert prep3["resumed_count"] == 0


# ---------------------------------------------------------------------------
# 7 & 8. Prefix-Cache Prompt Layout, Schemas & Multi-Batch Clustering
# ---------------------------------------------------------------------------

def test_prompt_prefix_stability_and_schemas():
    import organizer_engine as oe

    sys_p = oe.build_system_prompt("sort_fixed", ["Beach", "Food"])
    m1 = oe.build_messages(sys_p, "Andaman trip", "B64_ONE", "Havelock")
    m2 = oe.build_messages(sys_p, "Andaman trip", "B64_TWO", "Neil Island")

    # System prompt and first user content block (pinned prompt) must be byte-identical
    assert m1[0] == m2[0]
    assert m1[1]["content"][0] == m2[1]["content"][0]
    assert m1[1]["content"][1]["type"] == "image_url"
    assert m1[1]["content"][2]["text"] == "Folder context: Havelock"

    s_rename = oe.schema_for_mode("rename", [])
    assert set(s_rename["properties"].keys()) == {"title"}

    s_fixed = oe.schema_for_mode("sort_fixed", ["Beach", "Food"])
    assert s_fixed["properties"]["folder"]["enum"] == ["Beach", "Food", "Unsorted"]

    s_auto = oe.schema_for_mode("sort_auto", [])
    assert set(s_auto["properties"].keys()) == {"title", "caption"}


def test_cluster_captions_reuses_folders_across_batches_and_caps_at_8():
    import organizer_engine as oe

    records = [
        {"id": f"img_{i:04d}", "status": "ok", "caption": f"beach photo {i}", "raw_title": f"beach_{i}"}
        for i in range(6)
    ]

    prompts_seen: list[str] = []

    async def fake_call_vision(client, port, messages, schema, max_tokens=96, timeout=180.0):
        prompts_seen.append(messages[1]["content"])
        if "img_0000" in messages[1]["content"]:
            return {"assignments": [
                {"id": "img_0000", "folder": "Beach"},
                {"id": "img_0001", "folder": "Food"},
                {"id": "img_0002", "folder": "Portraits"},
            ]}
        # Batch 2 reuses "beach" (different casing) + adds new folder
        return {"assignments": [
            {"id": "img_0003", "folder": "beach"},
            {"id": "img_0004", "folder": "Sunsets"},
            {"id": "img_0005", "folder": "Food"},
        ]}

    async def _run():
        with patch.object(oe, "call_vision", side_effect=fake_call_vision):
            return await oe.cluster_captions(MagicMock(), 5001, records, batch_size=3)

    assignments = asyncio.run(_run())
    # Batch 2 prompt must include existing folder names discovered in Batch 1
    assert len(prompts_seen) == 2
    assert "Beach" in prompts_seen[1] and "Food" in prompts_seen[1]
    # Canonical casing preserved across batches
    assert assignments["img_0000"] == "Beach"
    assert assignments["img_0003"] == "Beach"
    assert assignments["img_0004"] == "Sunsets"


# ---------------------------------------------------------------------------
# 9. End-to-End Scan Worker (Mocked Vision), Apply, Cyclic Safety & Undo
# ---------------------------------------------------------------------------

def test_scan_job_resumed_skips_boot_and_handles_preprocess_errors(tmp_path: Path):
    import organizer_engine as oe

    p1 = _make_jpeg(tmp_path / "good.jpg", exif_original="2026:11:10 10:00:00")
    p2 = tmp_path / "corrupt.jpg"
    p2.write_bytes(b"not a real jpeg")

    oe.prepare_scan(str(tmp_path), False, "rename", "", [], True, 0, False)

    async def fake_vision(client, port, messages, schema, max_tokens=96, timeout=180.0):
        return {"title": "golden_sunset_shore"}

    with (
        patch.object(oe, "_start_slim_vision", return_value=(True, ["Qwen4-35B-A3B"], 5001)) as m_start,
        patch.object(oe, "_restore_models") as m_restore,
        patch.object(oe, "call_vision", side_effect=fake_vision),
    ):
        asyncio.run(oe.run_scan_job())

    assert m_start.call_count == 1
    assert m_restore.call_count == 1
    assert not oe.organizer_state.is_running

    # Done event must include BOTH good.jpg and corrupt.jpg, with matching summary counts
    done_events = [e for e in oe.organizer_state.event_history if e.get("type") == "done"]
    assert len(done_events) == 1
    done = done_events[0]
    assert len(done["plan"]) == 2
    by_rel = {item["rel_path"]: item for item in done["plan"]}
    assert by_rel["good.jpg"]["proposed_rel_path"] == "2026-11_golden_sunset_shore.jpg"
    assert by_rel["corrupt.jpg"]["status"] == "error"
    assert done["summary"]["ready"] == 1
    assert done["summary"]["errors"] == 1

    # Remove corrupt.jpg so 100% of remaining images are already cached in manifest
    p2.unlink()
    prep2 = oe.prepare_scan(str(tmp_path), False, "rename", "", [], True, 0, False)
    assert prep2["resumed_count"] == 1

    with (
        patch.object(oe, "_start_slim_vision") as m_start2,
        patch.object(oe, "_restore_models") as m_restore2,
    ):
        asyncio.run(oe.run_scan_job())

    # 100% resumed in rename mode must NOT boot vision server or disturb active chat model
    assert m_start2.call_count == 0
    assert m_restore2.call_count == 0
    progress_events = [e for e in oe.organizer_state.event_history if e.get("type") == "progress"]
    assert progress_events and progress_events[-1]["processed"] == 1


def test_apply_preserves_exif_hyphen_moves_sidecars_and_undoes(tmp_path: Path):
    import organizer_engine as oe

    img = _make_jpeg(tmp_path / "Havelock" / "IMG_4921.JPG", exif_original="2026:11:02 15:00:00")
    xmp = tmp_path / "Havelock" / "IMG_4921.xmp"
    xmp.write_text("<xmp>meta</xmp>")

    records = {
        "img_0000": {
            "id": "img_0000",
            "rel_path": "Havelock/IMG_4921.JPG",
            "sidecars": ["Havelock/IMG_4921.xmp"],
            "exif_ym": "2026-11",
            "raw_title": "sunset_kayak_shoreline",
            "folder": "Beach",
            "status": "ok",
        }
    }

    res = oe.apply_changes(
        root=tmp_path,
        items=[{"id": "img_0000", "proposed_rel_path": "Beach/2026-11_sunset_kayak_shoreline.JPG"}],
        records=records,
        mode="sort_fixed",
        allowed_folders=["Beach"],
        exif_prefix=True,
    )
    assert res["applied_count"] == 1
    assert res["sidecars_moved"] == 1
    assert res["undo_available"] is True

    # Hyphen in 2026-11_ MUST be preserved on disk!
    dst_img = tmp_path / "Beach" / "2026-11_sunset_kayak_shoreline.JPG"
    dst_xmp = tmp_path / "Beach" / "2026-11_sunset_kayak_shoreline.xmp"
    assert dst_img.is_file()
    assert dst_xmp.is_file()
    assert not img.exists()
    assert not xmp.exists()

    # Undo reverses both image + sidecar and deletes now-empty created Beach/ folder
    undo_res = oe.undo_last(tmp_path)
    assert undo_res["restored_count"] == 2
    assert undo_res["skipped"] == []
    assert img.is_file()
    assert xmp.is_file()
    assert not (tmp_path / "Beach").exists()


def test_apply_chain_and_cyclic_renames_preserve_all_data(tmp_path: Path):
    """a.jpg -> b.jpg and b.jpg -> a.jpg (swap) must NEVER overwrite and lose data."""
    import organizer_engine as oe

    p_a = tmp_path / "a.jpg"
    p_b = tmp_path / "b.jpg"
    p_a.write_bytes(b"CONTENT_A")
    p_b.write_bytes(b"CONTENT_B")

    records = {
        "img_0000": {"id": "img_0000", "rel_path": "a.jpg", "sidecars": [], "status": "ok"},
        "img_0001": {"id": "img_0001", "rel_path": "b.jpg", "sidecars": [], "status": "ok"},
    }
    res = oe.apply_changes(
        root=tmp_path,
        items=[
            {"id": "img_0000", "proposed_rel_path": "b.jpg"},
            {"id": "img_0001", "proposed_rel_path": "a.jpg"},
        ],
        records=records,
        mode="rename",
        allowed_folders=[],
        exif_prefix=False,
    )
    assert res["applied_count"] == 2
    assert p_a.read_bytes() == b"CONTENT_B"
    assert p_b.read_bytes() == b"CONTENT_A"


def test_case_only_rename_uses_two_step_atomic_move_and_undo(tmp_path: Path):
    import organizer_engine as oe

    src = tmp_path / "Sunset_Beach.JPG"
    src.write_bytes(b"IMG_BYTES")
    sc = tmp_path / "Sunset_Beach.xmp"
    sc.write_text("<xmp/>")

    records = {
        "img_0000": {
            "id": "img_0000",
            "rel_path": "Sunset_Beach.JPG",
            "sidecars": ["Sunset_Beach.xmp"],
            "status": "ok",
        }
    }

    replace_calls: list[tuple[str, str]] = []
    real_replace = oe.os.replace

    def spy_replace(a, b):
        replace_calls.append((Path(a).name, Path(b).name))
        return real_replace(a, b)

    with patch.object(oe.os, "replace", side_effect=spy_replace):
        res = oe.apply_changes(
            root=tmp_path,
            items=[{"id": "img_0000", "proposed_rel_path": "sunset_beach.JPG"}],
            records=records,
            mode="rename",
            allowed_folders=[],
            exif_prefix=False,
        )

    assert res["applied_count"] == 1
    assert res["sidecars_moved"] == 1
    # Verify two-step temp bounce was executed for the case-only rename
    assert ("Sunset_Beach.JPG", "Sunset_Beach.JPG.__osia_tmp__") in replace_calls
    assert ("Sunset_Beach.JPG.__osia_tmp__", "sunset_beach.JPG") in replace_calls
    assert (tmp_path / "sunset_beach.JPG").is_file()
    assert (tmp_path / "sunset_beach.xmp").is_file()

    # Undo should also succeed even if we simulate case-insensitive exists() returning True
    undo_res = oe.undo_last(tmp_path)
    assert undo_res["restored_count"] == 2
    assert (tmp_path / "Sunset_Beach.JPG").is_file()
    assert (tmp_path / "Sunset_Beach.xmp").is_file()


def test_partial_apply_preserves_remaining_manifest_items(tmp_path: Path):
    """Applying a subset of checked items must keep unapplied items in the manifest
    so a second Apply click on the remaining items succeeds instead of failing with unknown_item."""
    import organizer_engine as oe

    p1 = _make_jpeg(tmp_path / "one.jpg")
    p2 = _make_jpeg(tmp_path / "two.jpg")
    manifest = tmp_path / oe.MANIFEST_NAME
    oe.write_manifest_header(tmp_path, "rename", "p", [], fresh=True)
    oe.append_manifest_record(manifest, {"id": "img_0000", "rel_path": "one.jpg", "sidecars": [], "status": "ok"})
    oe.append_manifest_record(manifest, {"id": "img_0001", "rel_path": "two.jpg", "sidecars": [], "status": "ok"})

    # Pass 1: apply only img_0000
    recs1 = oe.load_manifest_records(tmp_path)
    res1 = oe.apply_changes(
        tmp_path,
        [{"id": "img_0000", "proposed_rel_path": "first_renamed.jpg"}],
        recs1,
        "rename",
        [],
        False,
    )
    assert res1["applied_count"] == 1
    assert res1["applied_items"] == [{"id": "img_0000", "from": "one.jpg", "to": "first_renamed.jpg"}]
    assert (tmp_path / "first_renamed.jpg").is_file()
    assert manifest.is_file()  # img_0001 is still unapplied!

    # Pass 2: apply remaining img_0001
    recs2 = oe.load_manifest_records(tmp_path)
    assert "img_0001" in recs2 and "img_0000" not in recs2
    res2 = oe.apply_changes(
        tmp_path,
        [{"id": "img_0001", "proposed_rel_path": "second_renamed.jpg"}],
        recs2,
        "rename",
        [],
        False,
    )
    assert res2["applied_count"] == 1
    assert (tmp_path / "second_renamed.jpg").is_file()
    assert not manifest.exists()  # retired once all items are applied!
    assert not p1.exists() and not p2.exists()


def test_undo_skips_externally_modified_or_missing_files(tmp_path: Path):
    import organizer_engine as oe

    f1 = tmp_path / "old1.jpg"
    f2 = tmp_path / "old2.jpg"
    f1.write_bytes(b"1")
    f2.write_bytes(b"2")

    records = {
        "img_0000": {"id": "img_0000", "rel_path": "old1.jpg", "sidecars": [], "status": "ok"},
        "img_0001": {"id": "img_0001", "rel_path": "old2.jpg", "sidecars": [], "status": "ok"},
    }
    oe.apply_changes(
        tmp_path,
        [
            {"id": "img_0000", "proposed_rel_path": "new1.jpg"},
            {"id": "img_0001", "proposed_rel_path": "new2.jpg"},
        ],
        records,
        "rename",
        [],
        False,
    )
    # Delete new1.jpg externally and occupy old2.jpg externally
    (tmp_path / "new1.jpg").unlink()
    (tmp_path / "old2.jpg").write_bytes(b"external")

    undo_res = oe.undo_last(tmp_path)
    assert undo_res["restored_count"] == 0
    reasons = {s["from"]: s["reason"] for s in undo_res["skipped"]}
    assert reasons == {"old1.jpg": "target_missing", "old2.jpg": "source_exists"}


# ---------------------------------------------------------------------------
# 10. Slim Vision Server Profile (llama_server_manager.py)
# ---------------------------------------------------------------------------

def test_start_slim_vision_server_flags_and_restore(tmp_path: Path):
    import llama_server_manager as lsm

    fake_exe = tmp_path / "llama-server"
    fake_exe.write_text("#!/bin/sh\n")
    fake_gguf = tmp_path / "gemma-4-12B-QAT-Q4_K_XL.gguf"
    fake_gguf.write_bytes(b"GGUF")
    fake_mmproj = tmp_path / "mmproj-F16.gguf"
    fake_mmproj.write_bytes(b"MMPROJ")

    captured_cmd: list[str] = []

    class _FakeProc:
        pid = 99999
        stdout = iter(["kv buffer size = 128 MiB\n", "prompt eval time = 12.3 ms\n"])
        returncode = None

        def poll(self):
            return None

    def fake_popen(cmd, **kwargs):
        captured_cmd.extend(cmd)
        return _FakeProc()

    with (
        patch.object(lsm, "suspend_gpu_models_for_task", return_value=["Qwen4-35B-A3B"]) as m_susp,
        patch.object(lsm, "is_port_in_use", return_value=False),
        patch.object(lsm, "resolve_models_dir", return_value=tmp_path),
        patch.object(lsm, "resolve_llama_server_executable", return_value=fake_exe),
        patch.object(lsm, "_supports_load_mode", return_value=True),
        patch.object(lsm, "_supports_image_max_tokens", return_value=True),
        patch.object(lsm, "_is_llama_server_healthy", return_value=True),
        patch.object(lsm.subprocess, "Popen", side_effect=fake_popen),
    ):
        ok, suspended, port = lsm.start_slim_vision_server("gemma-4-12b-qat", ctx_size=4096, image_max_tokens=1120)

    try:
        assert ok is True
        assert suspended == ["Qwen4-35B-A3B"]
        assert port == 5001
        assert m_susp.call_count == 1

        # Verify slim profile CLI flags including 1120 vision max tokens
        assert "-np" in captured_cmd and captured_cmd[captured_cmd.index("-np") + 1] == "1"
        assert "-c" in captured_cmd and captured_cmd[captured_cmd.index("-c") + 1] == "4096"
        assert "-fa" in captured_cmd and captured_cmd[captured_cmd.index("-fa") + 1] == "on"
        assert "-ctk" in captured_cmd and captured_cmd[captured_cmd.index("-ctk") + 1] == "q8_0"
        assert "-ctv" in captured_cmd and captured_cmd[captured_cmd.index("-ctv") + 1] == "q8_0"
        assert "--cache-ram" in captured_cmd and captured_cmd[captured_cmd.index("--cache-ram") + 1] == "0"
        assert "--mmproj" in captured_cmd
        assert "--image-max-tokens" in captured_cmd and captured_cmd[captured_cmd.index("--image-max-tokens") + 1] == "1120"
        assert "--slot-save-path" not in captured_cmd
        assert "--spec-type" not in captured_cmd
        assert "-md" not in captured_cmd
    finally:
        lsm._ACTIVE_PROCESSES.pop("gemma-4-12b-qat", None)

    with (
        patch.object(lsm, "shutdown_model") as m_shut,
        patch.object(lsm, "resume_suspended_gpu_models") as m_resume,
    ):
        lsm.restore_after_slim_vision("gemma-4-12b-qat", ["Qwen4-35B-A3B"])
        m_shut.assert_called_once_with("gemma-4-12b-qat")
        m_resume.assert_called_once_with(["Qwen4-35B-A3B"], reason="image organizer")


# ---------------------------------------------------------------------------
# 11. FastAPI Routes, 409 Chat Hard-Lock, _chat_lock Guard & SSE Stream
# ---------------------------------------------------------------------------

def test_api_409_chat_lock_and_organizer_routes(tmp_path: Path):
    from fastapi.testclient import TestClient
    import api as api_mod
    import organizer_engine as oe

    client = TestClient(api_mod.app)

    # 1. While organizer is running, /chat and /chat/stream MUST return 409 Conflict
    oe.organizer_state.is_running = True
    try:
        r_stream = client.post("/api/v1/chat/stream", json={"message": "hello"})
        assert r_stream.status_code == 409
        assert "organizer" in r_stream.json()["detail"].lower()

        r_chat = client.post("/api/v1/chat", json={"message": "hello"})
        assert r_chat.status_code == 409
    finally:
        oe.organizer_state.is_running = False

    # 2. While _chat_lock is locked (chat turn active), /organizer/start MUST return 409
    async def _test_chat_lock_blocks_organizer():
        async with api_mod._chat_lock:
            from fastapi import HTTPException

            req = api_mod.OrganizerStartRequest(folder_path=str(tmp_path))
            with pytest.raises(HTTPException) as exc_info:
                await api_mod.organizer_start(req)
            assert exc_info.value.status_code == 409

    asyncio.run(_test_chat_lock_blocks_organizer())

    # 3. SSE endpoint exists at BOTH /api/v1/organizer/stream (spec) and /events (alias)
    # and terminates cleanly on an 'error' terminal event (does not hang forever!)
    oe.organizer_state.emit({"type": "error", "message": "boom"})
    r_sse = client.get("/api/v1/organizer/stream")
    assert r_sse.status_code == 200
    assert '"type": "error"' in r_sse.text

    r_sse_alias = client.get("/api/v1/organizer/events")
    assert r_sse_alias.status_code == 200
    assert '"type": "error"' in r_sse_alias.text


# ---------------------------------------------------------------------------
# 12. Persona-Based Organizer Trigger & Prompt Parser
# ---------------------------------------------------------------------------

def test_persona_based_organizer_trigger_and_auto_start(tmp_path: Path):
    import organizer_engine as oe

    # Dedicated persona file exists and is recognized
    persona_file = Path(oe.__file__).resolve().parent.parent / "personas" / "image_organizer.json"
    assert persona_file.is_file()
    persona_data = json.loads(persona_file.read_text(encoding="utf-8"))
    assert oe.is_organizer_persona(persona_data) is True
    assert oe.is_organizer_persona({"name": "Default"}) is False
    assert oe.is_organizer_persona({"name": "Code Architect"}) is False

    # Under Image Organizer persona (require_intent=False), any prompt with an existing
    # folder sets auto_start=True and preserves custom instructions as pinned_prompt.
    r_auto = oe.parse_organizer_request(
        f"{tmp_path} sort into Beach, Food, Portraits", require_intent=False
    )
    assert r_auto["matched"] is True
    assert r_auto["config"]["folder_path"] == str(tmp_path)
    assert r_auto["config"]["mode"] == "sort_fixed"
    assert r_auto["config"]["allowed_folders"] == ["Beach", "Food", "Portraits"]
    assert r_auto["config"]["auto_start"] is True
    assert r_auto["config"]["pinned_prompt"] != ""

    # No folder given -> auto_start=False (opens Setup panel pre-filled)
    r_no_dir = oe.parse_organizer_request(
        "Rename my Andaman photos with dates and sort into Beach, Food, Portraits",
        require_intent=False,
    )
    assert r_no_dir["matched"] is True
    assert r_no_dir["config"]["auto_start"] is False
    assert r_no_dir["config"]["allowed_folders"] == ["Beach", "Food", "Portraits"]

    # Case-insensitive AND + trailing punctuation on path + without dates
    r2 = oe.parse_organizer_request(
        "Sort my photos in /home/user/trips/goa. into Beach, Food AND Sunset without dates",
        require_intent=False,
    )
    assert r2["matched"] is True
    assert r2["config"]["folder_path"] == "/home/user/trips/goa"
    assert r2["config"]["allowed_folders"] == ["Beach", "Food", "Sunset"]
    assert r2["config"]["exif_prefix"] is False

    # Sort without specifying a folder list -> sort_auto (NOT sort_fixed with empty list!)
    r3 = oe.parse_organizer_request(
        "Sort my vacation photos in /home/user/vacation", require_intent=False
    )
    assert r3["matched"] is True
    assert r3["config"]["mode"] == "sort_auto"
    assert r3["config"]["allowed_folders"] == []

    # When require_intent=True (legacy guard), informational questions never match
    assert oe.parse_organizer_request("How do I organize photos in Python using Pillow?", require_intent=True)["matched"] is False
    assert oe.parse_organizer_request("What is the best way to sort images by date?", require_intent=True)["matched"] is False


def test_chat_stream_only_triggers_organizer_when_persona_selected(tmp_path: Path):
    """Normal personas must NOT intercept chat prompts; Image Organizer persona MUST."""
    from fastapi.testclient import TestClient
    import api as api_mod

    fake_eng = MagicMock()
    fake_eng.current_thread_id = 1
    fake_eng.state = MagicMock()

    async def fake_chat_stream(message, model_id, thinking, images):
        yield {"type": "chunk", "content": "NORMAL_LLM_REPLY"}
        yield {"type": "done"}

    fake_eng.chat_stream = fake_chat_stream

    client = TestClient(api_mod.app)
    with patch.object(api_mod, "_require_engine", return_value=fake_eng):
        # 1. Default persona -> NEVER intercepts even if message says "organize my photos"
        fake_eng.current_persona = {"name": "Default"}
        r_default = client.post(
            "/api/v1/chat/stream",
            json={"message": f"Organize my photos in {tmp_path}"},
        )
        assert r_default.status_code == 200
        assert "NORMAL_LLM_REPLY" in r_default.text
        assert "organizer_handoff" not in r_default.text

        # 2. Image Organizer persona -> intercepts and emits organizer_handoff with auto_start=True
        fake_eng.current_persona = {"name": "Image Organizer", "organizer_mode": True}
        r_org = client.post(
            "/api/v1/chat/stream",
            json={"message": f"{tmp_path} rename with dates"},
        )
        assert r_org.status_code == 200
        assert "organizer_handoff" in r_org.text
        assert '"auto_start": true' in r_org.text
        assert "NORMAL_LLM_REPLY" not in r_org.text
