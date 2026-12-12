# Project OSIA — Codebase for Agents (Lean Reference)

**Purpose:** A compressed, agent-ready map of the OSIA codebase. Enough detail to jump straight into any file and fix things. No diagrams. Trust this doc as the source of truth for architecture; verify only when changing behavior.

**Stack:** Flutter desktop UI ↔ FastAPI backend (Python) ↔ local `llama-server` model fleet (+ optional cloud providers). Migrated off KoboldCpp onto `llama-server`; `kobold_manager.py` kept as opt-in legacy fallback (`OSIA_BACKEND=koboldcpp`).

---

## 0. Directory Map (`osia v0/`)

| Dir | What it is |
|---|---|
| `backend/` | Python brain. FastAPI app, context engine, memory, RAG, model routing, llama-server managers. |
| `flutter_ui/` | Flutter desktop/web frontend (chat UI, model dropdown, settings). |
| `tools/` | The agent's tool set (file ops, web, math, music, memory). Modular, registered via `tool_registry.py`. |
| `llama_rocm/` | Self-contained `llama-server` binary + ROCm/HIP libs (`gfx103X`). Gitignored. |
| `llm_models/` | All `.gguf` weights, `--mmproj` projectors, MTP draft weights, prefix-stable Jinja templates. |
| `database/` | `osia_ledger.db`, `doc_index.db` (FTS5), `doc_vectors/` (ChromaDB), `slot_cache/`, `secrets.vault`, `settings.json`, `attachments/`. |
| `config/` | App config (`extensions.json` for supported attachment/file types). |
| `personas/` | Persona definitions & tool allowlists (`default.json`, `coder.json`, `file_ops.json`, `bestie.json`). |
| `benchmarks/`, `tests/`, `documentation/`, `release/` | Perf harnesses (`test_qwen4_runner.py`, `bench_longmemeval.py`, `bench_beir.py`), pytest suite, docs, builds. |

---

## 1. End-to-End Call Flow (the backbone)

```
Flutter UI  →  HTTP/SSE  →  api.py
  api.py  →  context_engine.py (facade orchestrator, MAX_TOOL_ITERATIONS = 26)
    context_engine.py  →  state_manager.py   (session buffer, scratchpad, rolling summary)
                       →  prompt_builder.py  (assembles prompt from state/registry/memory/rag/db)
                       →  model_router.py    (picks a model — see §5, currently fragile)
                       →  context_trimmer.py (token budgeting vs model max_ctx + attachments)
                       →  dispatch_manager.py(TPM limits + provider fallback chains)
                       →  llm_transport.py   (async stream to llama-server / Gemini / Groq)
                       →  stream_processor.py(28-char buffer, tag suppression)
                       →  tools/tool_registry.py (tool calls, confirmation gate)
    emits SSE: text deltas, "Sources", "confirm" events
```

Local model lifecycle is owned by `llama_server_manager.py` (and the Qwen-4 profile), which boots/saves/restores each model's KV slot to SSD.

---

## 2. Backend Files (`backend/`)

### Orchestration & routing
- **`api.py`** — FastAPI entry. REST + SSE. Settings/secrets/system endpoints (`/api/v1/settings*`, `/api/v1/settings/secrets*`, `/api/v1/system/capabilities`). `EndpointFilter` mutes `/health` and `/system/metrics` polling noise; disables FastAPI `_native_telemetry` (ChromaDB OTEL conflict).
- **`context_engine.py`** — Facade orchestrator. Runs the agentic tool loop (`MAX_TOOL_ITERATIONS = 26`), accumulates intermediate visible prose across tool iterations (`turn_visible_parts` / `prior_visible_text`) + persists partial turns on cancel/error (`_persist_partial_turn`), yields Sources + tool `confirm` SSE events, hydrates `rcache` from slot sidecars, appends intervening history so nothing is dropped on model/thread switch.
- **`model_router.py`** — "Semantic Max + RouteLLM" switchboard (uses `prompt_type_seeds.json` + cached embeddings). **⚠ Known fragile:** breaks when models are added to `models.json` without registering them here (orphans). Auto-routing is a cloud luxury; for local it triggers cold-boot + KV invalidation, so prefer explicit hotswap. See §5.
- **`dispatch_manager.py`** — TPM budgeting + provider fallback chains. Uses HuggingFace Gemma 4 tokenizer / tiktoken. Exposes `call_cheap_model(...)` for delta summarisation via the `summariser` group, and `summarize_document(text, filename, target_model)` (gpt-oss-120b for <7k tok, gemini-3.5-flash-lite for ≥7k up to 16k).
- **`context_trimmer.py`** — Dynamic context budgeter. Trims RAG budget for big attachments (`trim_rag_for_attachments`), validates requests against model `max_context_tokens` / `attachment_max_tokens`.
- **`verify_routing.py`** — routing verification helpers.

### Session, prompt, transport
- **`state_manager.py`** — In-memory session state: `active_session` buffer, `rolling_summary`, `summary_pointer`, `history_anchor`, volatile `scratchpad`, `_summary_busy`/`_summary_generation`. Binds `doc_rag_engine.bind_runtime(memory_engine, db_manager)` and `thaw_thread()` on init so persisted summary/scratchpad survive restarts. Reentrant safety via `threading.RLock`.
- **`prompt_builder.py`** — Assembles the prompt from state + registry + memory + router + db + doc-rag.
- **`llm_transport.py`** — Async HTTP streaming to local `llama-server` and cloud SDKs (Google `genai`, Groq). Talks to `thinking_manager.py` and `kobold_manager.py`. `reload_clients()` hot-reloads after secret changes.
- **`stream_processor.py`** — Streaming delta buffering (28-char buffer), suppresses hidden tags before display (`<scratchpad>`, `<thread_title>` including Qwen 4's bracket/mixed `[thread_title>...]` variants, `<doc_description>`), ignores title updates once a thread has a non-default title, combines `prior_visible_text` across tool iterations, and persists partial/token-exhausted responses on cancel or error.
- **`thinking_manager.py`** — Thinking/reasoning toggle handling; maps to per-model valid effort levels.

### Memory & retrieval
- **`memory_engine.py`** — 4-Domain conversation memory. In-process GGUF embedder (Harrier OSS 0.6b). Ranks deduped candidates with **Bounded Asymptotic RFM + Soft Domain Boost** (combined boost capped at 0.25):
  - `R(t) = 0.82 + 0.18·exp(-Δt_days/30)` (recency, 30-day half-life)
  - `F = min(0.05, 0.02·ln(1+refs))` (frequency), domain boost 0.03 if domain matches
  - `Score = S_sem·R(t) + min(0.25, F + D + kw_boost + window_boost)`
  - MMR rerank (`top_k=15, λ=0.75`), packs with `PACK_MAX_AI_TOKENS=140`, 2-Pass Budget Packing (Pass 1 breadth: 1 turn/session up to 4 sessions / 0.60 budget; Pass 2 depth: up to 3 turns/session). Stores `domain_seeds.json`.
- **`db_manager.py`** — `osia_ledger.db` (SQLite): `chat_history`, thread titles, pins, attachments dir.
- **`document_engine.py`** — 4-tier ingestion + SHA-256 dedup. Tier 1 PyMuPDF4LLM → Tier 2 pdfplumber → Tier 3 Docling (local CPU) → Tier 4 LlamaCloud (auto). Facade delegation.
- **`doc_rag_engine.py`** — Parent-child RAG with RRF + ONNX rerank. Backed by `doc_index.db` (FTS5) + `doc_vectors/` (ChromaDB). `bind_runtime()` from state_manager.
- **`onnx_reranker.py`** — CPU cross-encoder (`Alibaba-NLP/gte-reranker-modernbert-base`, int8 ONNX). `RERANK_MAX_TOKENS=512`, batch 4, idle-unloads after 600s (reclaims ~350–440 MiB). No torch/transformers import.

### Local model runtime (the engine room)
- **`model_registry.py`** — Loads `models.json`: per-model limits, `model_groups`, providers.
- **`llama_server_manager.py`** — PRIMARY. Process lifecycle + parallel pre-warm + Gen 4 SSD KV/DeltaNet **slot cache**. Single-resident GPU policy (CPU embedder stays resident), `-np 1` deterministic prefix caching, Flash Attention, q8_0 KV. Slot save/restore via `POST /slots/0?action=restore` (~0.3–0.5s), `restore_slot_after_cancel()` on turn abort, throttled saves (`slot_save_interval`, `slot_save_idle_s`, `slot_save_large_ctx_tokens`, `flush_dirty_slot()` on thread switch/shutdown), `begin_generation_turn()`/`end_generation_turn()` + `pending_tools` guard to prevent mid-turn/mid-confirm idle saves, `_STOPPING_MODELS` (`is_model_stopping()`) so `/health` doesn't resurrect the Evict button during slot flush, and Linux `POSIX_FADV_DONTNEED` page-cache eviction after `.bin` writes. Windows `CREATE_NO_WINDOW|CREATE_NEW_PROCESS_GROUP` + `taskkill /F /T` + psutil port cleanup; Linux `RADV_PERFTEST=nogttspill` + `wake_gpu_clocks()` + `lsof`/`kill -9`. Slot files: `database/slot_cache/t{thread_id}_{model_id}.bin` + `.rcache.json` sidecar, LRU-capped (`slot_cache_max_gb`, default **5.0 GB**).
- **`qwen4_profile.py`** — Qwen 4 35B-A3B (MoE) launcher profile. Keeps MoE/Engram/MTP flags isolated from the generic manager. Auto-tunes `--moe-cache-mib` per backend (ROCm ~5100, avoids {2048,4096,6144} which abort ROCm alloc → bumps +128; Vulkan 3500). Detects backend by sniffing binary dir (`ggml-hip`/`amdhip`=ROCm, `ggml-vulkan`=Vulkan, `ggml-cuda`=CUDA). Runnable standalone: `python qwen4_profile.py --dry-run` / `--serve`. Env: `LLAMA_MOE_CACHE_DIRECT_IO=1` (default), `OSIA_QWEN4_MOE_CACHE_MIB`, `OSIA_QWEN4_MMPROJ`, `OSIA_QWEN4_DIRECT_IO`.
- **`kobold_manager.py`** — Legacy fallback; delegates to `llama_server_manager` whenever llama-server is present.

### Secrets, settings, hardware
- **`secrets_vault.py`** — `SecretsVault` singleton (`vault`). API keys as an AES-256-GCM envelope in `database/secrets.vault`; 32-byte master key protected by Win32 DPAPI (`crypt32.dll`, entropy `osia-secrets-vault-v1`) on Windows, Linux Keyring (GNOME/KWallet) with 0600 file fallback. `SECRET_KEY_SPECS` = 6 keys (GEMINI, GROQ, NVIDIA, TAVILY, LLAMA_CLOUD, HF_TOKEN). `mask_secret()` gives non-reversible previews; status reports backend label, `vault_exists`, per-key `is_set`/`source` (vault|env|none)/`masked_preview`/`updated_at` (env fallback). Raw secrets never leave over HTTP. Saving/deleting hot-reloads `LLMTransport.reload_clients()`.
- **`app_settings.py`** — `AppSettingsStore` singleton (`app_settings`). Thread-safe (RLock) JSON store for `database/settings.json`; atomic writes via `.tmp`+`os.replace`. `DEFAULT_SETTINGS`: `models_dir`, `default_local_model` (gemma-4-12b-qat), `ocr_engine` (rapidocr|unlimited_ocr|docling), `ocr_device` (gpu|cpu), `auto_reload_chat_after_ocr`, `low_ram_mode` (auto|on|off), `reranker_idle_unload_s` (120 win/600 linux), `slot_cache_max_gb` (5.0), `privacy_mode_default` (true), `default_thinking_enabled` (false), `ui_zoom_scale` (1.0). `update()` validates enums + clamps (reranker 30–1800, slot_cache 0.5–12, zoom 0.8–1.4) and runs `_apply_runtime_env()` (sets `OSIA_MODELS_DIR`, `OSIA_LOW_RAM`). Plus `user_profile.json` get/update helpers.
- **`hardware_monitor.py`** — CPU/RAM/VRAM telemetry. Windows: `dxgi.dll` + `pdh.dll` + AMD ADL2 (`atiadlxx.dll`) for live RX 6700 XT util% + hotspot °C. Linux: DRM sysfs (`amdgpu`/`i915`/`xe`) + NVIDIA `pynvml`.

---

## 3. Tools (`tools/`) — 24 registered (23 persona tools)

**Registry:** `tools/tool_registry.py` — domain packs, slim schemas, coercion + projection, Gemma tool-call parsing.
**Safety:** `tools/safety_gate.py` — async/sync confirmation events.
**Facade:** `tools/file_ops.py` re-exports 17 filesystem/metadata/batch/shell/memory/library tools, modularized (≤2 related tools/module) over shared `tools/fs_common.py` (`NOISY_DIRS`, cross-partition roots, fuzzy dir index) and `tools/tool_cancel.py` (`request_cancel`, `run_cancellable_subprocess`).

Modules: `dir_ops` (list_directory, create_directory), `search_ops` (find_files, grep_files), `read_ops` (read_file), `write_ops` (write_file, patch_file), `move_copy_ops` (move_file, copy_file, rename_file→move_file), `batch_transfer_ops` (batch_move_or_copy), `delete_ops` (delete_file, batch_delete_files), `metadata_ops` (inspect_file_metadata), `shell_ops` (run_shell), `doc_memory_ops` (list_library_documents, search_document), `memory_ops` (memory_query). Plus `web_ops` (web_search, fetch_url), `math_ops` (eval_math), `music_ops` (music_control, music_library), and `search_tools` + `get_time` (domain="time", non-core) in the registry.

**Tool packs / gates:**
- **Core pack (`18` tools, always loaded at Token 0):** `search_tools`, `memory_query`, `web_search`, `eval_math`, `music_control`, `music_library`, plus all `fs_read` (`list_directory`, `find_files`, `read_file`, `inspect_file_metadata`) and `fs_write` (`write_file`, `patch_file`, `move_file`, `copy_file`, `delete_file`, `create_directory`, `batch_move_or_copy`, `batch_delete_files`) tools. Gated packs: `web` (`fetch_url`), `doc_rag`, `grep` (`grep_files`), `shell` (`run_shell`).
- **Safe (auto-execute):** `get_time`, `memory_query`, `web_search`, `fetch_url`, `eval_math`, `list_library_documents`, `search_document`, `list_directory`, `find_files`, `read_file`, `grep_files`, `inspect_file_metadata`, `copy_file`, `create_directory`.
- **Confirmation gate (destructive):** `write_file`, `patch_file`, `delete_file`, `batch_delete_files`, `move_file`, `batch_move_or_copy`, `run_shell`, etc.

**Gemma 4 tool-call parsing (`tool_registry.py`):**
- `_find_gemma_tool_spans(text)` — balanced-brace depth scanner (respects `"..."`, `'...'`, `<|"|>`/`<|'|>` quoted strings) so nested JSON/code never truncates at first `}`. Matches `<|tool_call|>...`, `call:name{...}`, and bare `:known_tool{...}` verified against registered names.
- `_parse_gemma_args(args_str)` — 6-stage sanitizer: `json.loads` → normalize pipe-quotes → quote unquoted keys → retry `json.loads`/`ast.literal_eval` → regex fallback.
- `parse_gemma_tool_call` / `strip_gemma_tool_calls` — extract valid calls, strip syntax before display.

**Prefix-stable Jinja:** `llm_models/gemma4_prefix_stable.jinja` (Gemma) and `bonsai_prefix_stable.jinja` (Bonsai) override GGUF-embedded templates via `--chat-template-file` so multi-iteration tool-loop prompts stay byte-for-byte prefixes (preserves KV cache across iterations).

### Confirmation gate workflow
1. **Pre-validate first** (`validate_and_coerce_call`) — Pydantic-coerce args before prompting, so malformed calls bounce back to the model without bugging the user.
2. **Register task** (`create_pending_confirmation`) — 10-char `task_id`, human-readable preview (`format_tool_preview`, incl. batch summaries), `threading.Event`, status `pending`.
3. **SSE emit** — `{"type":"confirm","task_id":...,"action":...,"preview":...,"args":{...}}`; `chat_bubble.dart` renders inline Approve/Deny card.
4. **Pause/resume** — `await wait_for_confirmation(task_id, timeout=300.0)`; both async/sync waiters pop `pending_tools[task_id]`. UI posts to `tools/api.py` (`/confirm`, `/pending`).

---

## 4. Frontend (`flutter_ui/lib/`)

- **`main.dart`** — entry + desktop process supervisor. Bootstraps providers, auto-spawns Python `api.py` on launch (PID tracking), terminates cleanly on exit.
- **`providers/chat_provider.dart`** — central `ChangeNotifier` state. Privacy Mode (default `true`, local-first), thread pinning (`pinnedMessageId`, `pinnedDocHash`), **live active context window tracker** (`activeContextTokens` / `maxContextTokens` updated from SSE `token_usage` + `done` events, including mid-turn tool outputs), `_stoppingLocalModels` guard on 20s health polling (prevents Evict button flicker), staged attachments with 3-tier routing (small ≤2.5k / medium 2.5k–16k with Verbatim↔RAG toggle / large), interactive RAG mode toggle, clipboard image paste (`wl-paste`/`xclip`).
- **`screens/chat_screen.dart`** — main chat layout, scroll anchoring, composer wiring.
- **`screens/settings_screen.dart`** — Settings UI with drill-down sub-pages (`root`, `apiKeys`, `localModels`, `profile`). Loads settings + capabilities + local models + slot cache + user profile + secrets vault via `SettingsService`; optimistic `_patchSetting` with reversion.
- **`services/api_service.dart`** — HTTP/SSE client; posts `confirmTool`, `stopModel` (25s timeout), uploads docs with privacy flag.
- **`services/settings_service.dart`** — `http.Client` REST wrapper (base `http://127.0.0.1:8000`, 5s default timeout). Maps to `/api/v1` routes: `fetchSettings`→GET `/settings`; `updateSettings`→PATCH `/settings`; `clearSlotCache`→DELETE `/settings/slot-cache` (10s); `updateUserProfile`→PUT `/settings/profile`; `fetchSecretsStatus`→GET `/settings/secrets`; `saveSecret`→PUT `/settings/secrets/{id}`; `deleteSecret`→DELETE `/settings/secrets/{id}`; `clearAllSecrets`→DELETE `/settings/secrets`; `testSecret`→POST `/settings/secrets/{id}/test` (12s). Throws on non-200.
- **widgets:** `chat_bubble.dart` (anchors inline `confirm` Approve/Deny cards in-stream so subsequent text flows below), `tool_chain.dart`, `message_input.dart` (attachment bar, send disabled while uploading/indexing), `thread_sidebar.dart`, `top_bar.dart` (centered model/persona selectors + compact active-context token counter & usage ring with click/hover popover), `hardware_monitor_card.dart` (sidebar CPU/RAM/GPU/VRAM/hotspot/TTFT telemetry).
- **`models/chat_message.dart`** — `ChatMessage` data model (`id`, `role`, `content`, `thinkContent`, `timestamp`, `isStreaming`, `attachments`, `metadata` for sources/tool events/confirmations).
- **`osia_theme.dart`** — theming/zoom.

---

## 5. Model Roster & Routing (CURRENT — from live `backend/models.json`)

> This section reflects the **current** `models.json` and is newer than the prose in `2_codebase_windows.md`. Defaults: `chat_model = gemma-4-12b-qat`, `cheap_model = gemini-3.5-flash-lite`.

**Providers:** `llama_server` (local, no key), `groq` (`GROQ_API_KEY`), `google` (`GEMINI_API_KEY`), `nvidia` (`NVIDIA_API_KEY`).

**Local (`provider: llama_server`):**

| Model | Port | Ctx | Notes |
|---|---|---|---|
| `gemma-4-12b-qat` | 5001 | 32,768 | Default chat model. `-fa on`, q8_0 KV, `--load-mode dio`, MTP `--spec-draft-n-max 4`, mmproj F16, slot-save. |
| `Qwen4-35B-A3B` | 5007 | 131,072 | MoE 35B-A3B, 2-shard GGUF (`...-00001-of-00002`). MTP `draft_max 2`, `spec_draft_ubatch 128`, `threads 6`, `moe_cache_mib 5100` (ROCm) / `3500` (Vulkan), `moe_cache_cpu_share 0.95`, `tensor_override per_layer_token_embd=CPU`, `reasoning_format deepseek`, `direct_io true`, `mmproj_enabled false` (text-only, RAM saver), `slot_save_interval 5` / `slot_save_idle_s 180` / `slot_save_large_ctx_tokens 32768`, `recurrent_prefix_cache true`, `dynamic_tool_packs true` (`core` pack = 18 tools incl. `fs_read` + `fs_write`; `web`/`doc_rag`/`grep`/`shell` unlock on demand via `search_tools` and are retained monotonically once warm `rcache ≥ 6,000` tok; `STICKY_TOOL_PACK_TTL` 12→3). |
| `Ternary-Bonsai-2.5` | 5004 | 65,536 | `thinking_level medium`, MTP `draft_max 2`, `ubatchsize 128`, `--noshift`, `--min-p 0`, mmproj Q8_0 on CPU (`mmproj_offload false`). |
| `Qwen3.5-9B` | 5006 | 16,384 | `thinking_level medium`, `--noshift`, `--min-p 0`. **(slated for deletion)** |
| `Embedder` (Harrier OSS 0.6b) | 5003 | 8,192 | CPU (`-ngl 0`), `--embedding --pooling last`. Used by `memory_engine`. |
| `Unlimited-OCR` | 5005 | 16,384 | On-demand; suspends/reloads the active chat model. mmproj F16. **(slated for deletion)** |

**Cloud:** `gemini-3.8-flash` (google, 128k, multimodal), `gemini-3.5-flash-lite` (summariser/cheap), `gemma-4-31b-it` + `gemma-4-26b-a4b-it` (google), `openai/gpt-oss-120b` + `qwen/qwen3.8-27b` (groq), `deepseek-ai/deepseek-v4-pro-0813` + `nvidia/nemotron-3-super-120b-a12b` + `moonshotai/kimi-k3` (nvidia). **Model groups:** `gemma_cloud`, `gemini_flash`, `summariser`.

**⚠ Routing gotchas for agents:**
1. **Adding a model = TWO edits.** Drop a block in `models.json` AND register it in `model_router.py`'s switchboard. Miss step 2 → orphan → 503.
2. **Auto-routing is for full-cloud, not local.** Local auto picks pay a cold-boot + KV-invalidation tax. Explicit hotswap is faster and more predictable.
3. **KV cache lives per-slot.** Switching models can invalidate the cache; the slot cache (SSD `.bin`/`.rcache.json`) is the mitigation. Don't assume prefix reuse across model switches.
4. **mmproj off by default for Qwen 4** to save ~0.9 GB RAM and avoid ~150s CPU BF16 vision stalls; image turns auto-route to Gemma 4 12B. Opt in via `mmproj_enabled: true` or `OSIA_QWEN4_MMPROJ=1`.

---

## 6. Agent Gotchas (read before editing)

- **`read_file` truncation:** display caps at ~10k chars. To read a big file fully, call with `lines=[start, end]` in chunks and stitch. (This is a display cap, not a data limit.)
- **Tool-output budget:** `project_tool_output()` trims oversized tool results down to per-tool token caps (e.g., `memory_query` / `read_file` 2,500 tok) rather than passing unbounded dumps. Account for head/tail trimming when a large file or command output is truncated.
- **Privacy Mode default = `true`** (local-first). Batch image/doc features must NEVER pollute `osia_ledger.db`, `doc_index.db`, ChromaDB, or conversation memory, and must NEVER fall back to cloud.
- **Prefix-stable templates** exist to keep tool-loop prompts byte-stable across iterations (KV reuse). Don't casually change `gemma4_prefix_stable.jinja` / `bonsai_prefix_stable.jinja` or you break prefix caching.
- **Qwen 4 Think-toggle invalidates the prefix:** flipping `Think` ON/OFF mid-thread forces a full DeltaNet re-prefill — Qwen 4's embedded Jinja bakes `"Reasoning effort is set to {effort}."` near token 0, so a mid-thread switch breaks the whole prefix. Observed misses: 19,747 tok/52.0s and 29,197 tok/75.9s; Think held constant → 100% prefix hits. Guarded by `_local_turn_in_flight` + a `[qwen4] Think toggled` diagnostic in `context_engine.py`.
- **Single-resident GPU policy:** one GPU chat/OCR model at a time (loading another GPU model shuts down the active one first). Harrier `Embedder` runs on CPU (`-ngl 0`) and stays resident without evicting the GPU chat model.
- **Secrets** are never hardcoded or in `.env`; they live in the AES-256-GCM vault. Add keys via the settings endpoints, not files.
- **Qwen 4 MoE cache:** never set ROCm `moe_cache_mib` to exactly 2048/4096/6144 — ROCm allocation aborts. The profile auto-bumps +128; keep that guard intact.

---

## 7. Where to start, by task

| Want to change… | Open |
|---|---|
| A model's flags / context / ports | `backend/models.json` (+ `qwen4_profile.py` for Qwen 4 specifics) |
| Which model runs for a task | `backend/model_router.py`, `dispatch_manager.py` |
| Prompt assembly / context budget | `prompt_builder.py`, `context_trimmer.py`, `context_engine.py` |
| Memory ranking / RAG | `memory_engine.py`, `doc_rag_engine.py`, `onnx_reranker.py` |
| A tool's behavior / schema | `tools/<module>.py` + registration in `tools/tool_registry.py` |
| Confirmation/safety flow | `tools/safety_gate.py`, `tools/api.py` |
| Settings / secrets / hardware | `app_settings.py`, `secrets_vault.py`, `hardware_monitor.py` |
| UI state / streaming / pins | `flutter_ui/lib/providers/chat_provider.dart`, `services/api_service.dart` |
| Slot cache / process lifecycle | `llama_server_manager.py` |

*End of agent reference. Keep this lean — add detail only where it changes behavior.*