# Project OSIA — Local Image Organizer (Feature Sheet & Architecture Overview)

A local-first, privacy-preserving batch photo organizer built into **Project OSIA**. Powered by **Gemma 4 12B (`gemma-4-12b-qat` + `mmproj-F16.gguf`)** running locally on `llama-server`, it inspects folders of images, proposes descriptive `snake_case` filenames and optional category folders, streams live thumbnails and ETA to the Flutter UI, and applies atomic, reversible file operations with sidecar preservation.

---

## Key Features

- **100% Local & Privacy-Preserving:** Runs exclusively on local `llama-server`. Never sends images or filenames to cloud providers (`google`, `groq`, `nvidia`) and never writes to `osia_ledger.db`, `doc_index.db`, ChromaDB, or conversation memory.
- **Persona-Based Workflow:** Select the **Image Organizer** persona from the top bar and send a prompt (with or without a folder path) to launch immediately — or open the Organizer directly from the sidebar. Normal chat personas are never intercepted.
- **Three Organizing Modes:**
  - **Rename in place (`rename`):** Generates descriptive 3–5 word `snake_case` filenames while keeping files in their original directories.
  - **Sort · Fixed (`sort_fixed`):** Renames and sorts images into a user-defined folder list (strictly enforced via JSON Schema `enum` + `"Unsorted"` fallback).
  - **Sort · Auto (`sort_auto`):** Two-pass clustering — Pass 1 captions each image; Pass 2 clusters captions into ≤ 8 descriptive folders across batches.
- **Full Gemma 4 `mmproj` Vision Fidelity:** Preprocesses images in memory with EXIF auto-orientation (`ImageOps.exif_transpose`), downscales to Gemma 4's max resolution (`2048px` long edge), and launches `llama-server` with `--image-max-tokens 1120`.
- **Single-Resident GPU Handoff:** Automatically flushes and suspends any active GPU chat model (e.g., `Ternary-Bonsai-2.5` or `Qwen4-35B-A3B`), boots a slim stateless Gemma 4 vision instance, leaves the CPU `Embedder` (`-ngl 0`) untouched, and reloads the prior chat model when the scan finishes or cancels.
- **Crash-Safe Resume & Partial Apply:** Appends each scanned image to `.osia_organize_manifest.jsonl` on disk. Resumes unchanged files by `(rel_path, size, mtime_ns)` and skips booting Gemma entirely if 100% of files are already cached. Partial applies retain remaining unapplied items in the manifest.
- **EXIF Dates, Sidecars & Safe Atomic Moves:**
  - Optional `YYYY-MM_` prefix read from EXIF SubIFD `DateTimeOriginal` (`0x9003`) → `DateTimeDigitized` (`0x9004`) → IFD0 `DateTime` (`0x0132`).
  - Moves sidecars (`.xmp`, `.aae`, `.thm`, `.json`, `.srt`) and paired RAW companions (`.dng`, `.cr2`, `.cr3`, `.nef`, `.arw`, `.raf` for JPEGs) in lockstep.
  - Deterministic `_01`/`_02` collision resolution, Windows reserved-name protection (`CON`, `NUL`, etc.), Windows two-step case-only renames, and two-phase staging for cyclic/chain renames (`a.jpg ↔ b.jpg`) to guarantee zero data loss.
- **Full Transaction Undo:** Every apply writes an atomic `.osia_organize_undo.json` journal. One-click undo reverses moves in order, restores sidecars, removes empty created folders, and reports any externally modified files without aborting the rest.
- **Interactive Dry-Run Review & Image Preview:** Filter by `All`, `Pending`, `Applied`, or `Skipped`; inline-edit any proposed filename; click any thumbnail to open a centered high-res zoomable lightbox (`Esc` or `X` to close); apply selected subsets or all at once.

---

## End-to-End Process Flow

### High-Level Lifecycle

```mermaid
flowchart TD
    A["User Entry<br/>(Select 'Image Organizer' persona + send prompt<br/>OR click Image Organizer in sidebar)"] --> B{"Valid folder path<br/>in prompt?"}
    B -- "Yes (auto_start)" --> D["POST /api/v1/organizer/start"]
    B -- "No" --> C["OrganizerScreen: Setup Panel<br/>(Browse folder, mode, EXIF, eco cooldown)"]
    C --> D

    D --> E["Validate folder & acquire lock<br/>(409 blocks /chat & /chat/stream)"]
    E --> F["Discover images + sidecars<br/>Check .osia_organize_manifest.jsonl for resume"]
    F --> G{"Any uncached images<br/>(or sort_auto clustering)?"}

    G -- "No (100% resumed)" --> L["Build final dry-run plan<br/>(Pass 2 sanitize + collision resolve)"]
    G -- "Yes" --> H["llama_server_manager:<br/>Flush dirty KV slot & suspend active GPU chat model"]
    H --> I["Boot slim Gemma 4 Vision<br/>(-np 1 -c 4096 -fa on -ctk/-ctv q8_0<br/>--mmproj --image-max-tokens 1120)"]
    I --> J["Per-Image Loop (Stateless, Prefix-Cached)<br/>EXIF transpose -> 2048px JPEG + 160px thumb<br/>Strict JSON Schema -> append .jsonl -> SSE progress/ETA"]
    J --> K{"mode == sort_auto?"}
    K -- "Yes" --> K2["Pass 2 Text-Only Clustering<br/>(<= 8 folders, reused across batches)"]
    K -- "No" --> L
    K2 --> L

    L --> M["Shut down slim Gemma 4 &<br/>auto-reload suspended GPU chat model"]
    M --> N["SSE 'done' -> OrganizerScreen: Dry-Run Review<br/>(Click thumbs to preview, inline edit, select/filter)"]
    N --> O["POST /api/v1/organizer/apply<br/>(Two-phase staging + atomic moves + sidecars<br/>+ write .osia_organize_undo.json)"]
    O --> P{"User Action"}
    P -- "Undo" --> Q["POST /api/v1/organizer/undo<br/>(Reverse operations + clean empty dirs)"]
    Q --> N
    P -- "Done" --> R["Return to Chat"]
```

### Runtime Interaction Sequence

```mermaid
sequenceDiagram
    actor User
    participant UI as Flutter UI (OrganizerScreen)
    participant API as FastAPI (api.py)
    participant Eng as organizer_engine.py
    participant LSM as llama_server_manager.py
    participant LLM as llama-server (Gemma 4 Vision)

    User->>UI: Select "Image Organizer" persona & send prompt
    UI->>API: POST /api/v1/chat/stream
    API-->>UI: SSE organizer_handoff {config, auto_start}
    UI->>API: POST /api/v1/organizer/start
    API->>Eng: prepare_scan() (discover + resume manifest)
    API-->>UI: {job_id, total_discovered, resumed_count}

    UI->>API: GET /api/v1/organizer/stream (SSE)
    Eng->>LSM: start_slim_vision_server(gemma-4-12b-qat, ctx=4096, img_tok=1120)
    LSM->>LSM: Flush KV slot & suspend active GPU model (e.g. Bonsai/Qwen4)
    LSM->>LLM: Spawn slim llama-server on port 5001

    loop Each pending image (interruptible by cancel_event)
        Eng->>LLM: POST /v1/chat/completions (cache_prompt=true, json_schema)
        LLM-->>Eng: {"title": "...", "folder"/"caption": "..."}
        Eng->>Eng: Append line to .osia_organize_manifest.jsonl
        Eng-->>UI: SSE item_result (thumb + proposal) & progress (ETA)
    end

    Eng->>Eng: build_final_plan() (Pass 2 sanitize + disk collision check)
    Eng-->>UI: SSE done {summary, plan}
    Eng->>LSM: restore_after_slim_vision() (stop Gemma, reload prior GPU model)

    User->>UI: Preview thumbnails, tweak filenames, click Apply selected
    UI->>API: POST /api/v1/organizer/apply
    API->>Eng: apply_changes() (stage cycles, atomic moves, sidecars, undo journal)
    API-->>UI: {applied_count, applied_items, sidecars_moved, skipped, undo_available}
```

---

## Architecture Overview

### Core Invariants
1. **Strict Decoupling:** `backend/organizer_engine.py` has zero imports from `context_engine`, `state_manager`, `memory_engine`, `db_manager`, `doc_rag_engine`, `document_engine`, `chromadb`, `sqlite3`, `llm_transport`, or `dispatch_manager` (enforced by an AST unit test).
2. **Mutual Exclusion (`409 Conflict`):**
   - While `organizer_state.is_running` is `True`, `/api/v1/chat` and `/api/v1/chat/stream` immediately return `HTTP 409`.
   - While `_chat_lock.locked()` is `True`, `/api/v1/organizer/start` returns `HTTP 409` so a scan can never evict VRAM mid-generation.
3. **100% KV Prefix Reuse:** Every vision request places the static `system` prompt and the byte-identical `pinned_prompt` text block *before* the per-image base64 JPEG and cleaned folder breadcrumb, with `cache_prompt: true` and `enable_thinking: false`.

---

## Component Map

### Backend (`osia v0/backend/` & `osia v0/personas/`)

| File | Responsibility |
|---|---|
| `personas/image_organizer.json` | Dedicated persona (`"organizer_mode": true`, `tools: []`) shown in the top-bar persona dropdown. |
| `backend/llama_server_manager.py` | `start_slim_vision_server()` (suspends active GPU chat model, probes `--image-max-tokens`, launches slim Gemma 4 at `ctx=4096`, `q8_0` KV, FA on, `--cache-ram 0`, `--mmproj`, `--image-max-tokens 1120`, no MTP, no slot cache) and `restore_after_slim_vision()`. |
| `backend/organizer_engine.py` | Standalone async worker: `OrganizerState` SSE fan-out, image & sidecar/RAW discovery, EXIF SubIFD `YYYY-MM` extraction, Pillow `2048px` + `160px` pipeline, stateless grammar-constrained vision calls, multi-batch `sort_auto` clustering, `.osia_organize_manifest.jsonl` resume & partial-apply updates, Pass 2 sanitizer + collision resolver, two-phase cyclic-safe apply, Windows case-only two-step move, `.osia_organize_undo.json` rollback, and persona prompt parser. |
| `backend/api.py` | Organizer REST/SSE routes, `409` chat/organizer mutual exclusion, `organizer_running` in `/api/v1/health`, persona-gated `organizer_handoff` in `/api/v1/chat/stream`, and graceful cancel on server shutdown. |
| `backend/models.json` | Configures `gemma-4-12b-qat` with `port: 5001`, `mmproj_filename: "mmproj-F16.gguf"`, `visionmaxres: 2048`, and `visionmaxtokens: 1120`. |

### API Surface

| Endpoint | Method | Purpose |
|---|---|---|
| `/api/v1/organizer/start` | `POST` | Validates folder, checks locks (`409` if busy), discovers images + resume manifest, spawns background scan. |
| `/api/v1/organizer/stream` *(alias: `/events`)* | `GET` (SSE) | Streams `status`, `progress` (with rolling 10-image ETA), `item_result` (proposal + thumbnail), `done`, and `error` events. |
| `/api/v1/organizer/cancel` | `POST` | Signals `cancel_event`; stops cleanly after the current image, preserves manifest for resume, and restores the prior GPU model. |
| `/api/v1/organizer/apply` | `POST` | Re-validates selected/edited paths, stages cyclic collisions, executes atomic moves + sidecars, updates manifest, and writes `.osia_organize_undo.json`. |
| `/api/v1/organizer/undo` | `POST` | Reverses the last `.osia_organize_undo.json` transaction in reverse order, restores sidecars, removes empty created directories, and reports any externally modified files. |

### Frontend (`osia v0/flutter_ui/lib/`)

| File | Responsibility |
|---|---|
| `models/organizer_models.dart` | `OrganizerMode`, `OrganizerItem` (tracks `selected`, `editedProposed`, `applied`, `appliedRelPath`, `applyError`), and `OrganizerSummary`. |
| `services/organizer_service.dart` | HTTP + SSE client for `/api/v1/organizer/*`. |
| `providers/organizer_provider.dart` | `ChangeNotifier` managing `setup` / `scanning` / `review` phases, notifying setters, SSE handling, Select All/None, per-row apply/undo state, and filter tabs (`All`, `Pending`, `Applied`, `Skipped`). |
| `screens/organizer_screen.dart` | Three-phase UI: Setup panel (Browse, recursive, mode, allowed folders, pinned prompt, EXIF prefix, eco cooldown), Live Progress panel (progress bar, ETA, thumbnail grid, Cancel), and Dry-Run Review panel (inline filename edit, per-row applied checkmarks, clickable thumbnail lightbox with `InteractiveViewer`, `Esc` key & `X` close, Apply, Undo, Done). |
| `main.dart`, `providers/chat_provider.dart`, `screens/widgets/thread_sidebar.dart` | Registers `OrganizerProvider`, wires persona-based `organizer_handoff` (with `auto_start` when a valid folder is given), and provides the sidebar shortcut button. |

---

## On-Disk Artifacts (Inside Target Folder)

### 1. Scan Manifest (`.osia_organize_manifest.jsonl`)
Append-only JSON Lines file (header + one record per scanned image) enabling crash/cancel resume and partial applies:
```json
{"type": "header", "mode": "sort_fixed", "prompt_hash": "a1b2c3d4e5f60718", "created_at": "2026-12-12T10:30:00+05:30"}
{"id": "img_0042", "rel_path": "Havelock/IMG_4921.JPG", "size": 4120981, "mtime_ns": 1733841200000000000, "exif_ym": "2026-11", "sidecars": ["Havelock/IMG_4921.xmp"], "raw_title": "sunset_kayak_shoreline", "folder": "Beach", "caption": "", "status": "ok"}
```
Automatically retired once all scanned items are applied.

### 2. Undo Journal (`.osia_organize_undo.json`)
Atomically written (`.tmp` + `os.replace`) on every apply:
```json
{
  "transaction_id": "tx_20261212_104500",
  "applied_at": "2026-12-12T10:45:00+05:30",
  "created_dirs": ["Beach", "Food"],
  "operations": [
    {"from": "Havelock/IMG_4921.JPG", "to": "Beach/2026-11_sunset_kayak_shoreline.JPG"},
    {"from": "Havelock/IMG_4921.xmp", "to": "Beach/2026-11_sunset_kayak_shoreline.xmp"}
  ]
}
```

---

## Test Coverage

Covered by 21 automated unit & integration tests in `osia v0/tests/test_organizer_engine.py`:
- AST decoupling check (no DB/memory/chat/RAG imports)
- Recursive discovery, hidden/internal filtering, symlink skipping, sidecar & RAW pairing
- EXIF SubIFD `DateTimeOriginal` vs IFD0 precedence & `2048px` EXIF-transposed preprocessing
- Pass 2 sanitization, Windows reserved names, EXIF `YYYY-MM_` hyphen preservation, `_01`/`_02` collisions
- Windows two-step case-only rename & undo, cyclic/chain swap safety (`a.jpg ↔ b.jpg`)
- Manifest resume, modified-file invalidation, mode-mismatch guard, 100%-resumed boot skip, and partial-apply manifest retention
- Multi-batch `sort_auto` folder reuse & 8-folder cap
- Slim vision server CLI flags (`-c 4096`, `--image-max-tokens 1120`, no MTP, no slot cache) & GPU restore
- FastAPI `409` chat/organizer mutual exclusion, SSE stream termination on `done`/`error`, and persona-gated chat handoff
