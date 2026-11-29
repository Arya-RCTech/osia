# Project OSIA — Full Codebase Architecture & Dependency Reference

This document provides a comprehensive, up-to-date map of the entire Project OSIA codebase (Unified 4-Domain Memory, Temporal RAG, Web Pack, Modular Tools & Prefix-Stable KV Caching). It details the purpose of each file, its core responsibilities, interactions across components, and the end-to-end data and execution flows.

---

## 1. System Architecture & High-Level Call Flow

```mermaid
graph TD
    subgraph Flutter_Frontend ["Frontend (Flutter Desktop / Web)"]
        UI_Main["main.dart"] --> UI_Screen["chat_screen.dart"]
        UI_Screen --> UI_Widgets["chat_bubble.dart<br/>tool_chain.dart<br/>message_input.dart<br/>thread_sidebar.dart<br/>top_bar.dart"]
        UI_Screen --> UI_Provider["chat_provider.dart (Privacy Mode)"]
        UI_Provider --> UI_Service["api_service.dart"]
        UI_Provider --> UI_Model["chat_message.dart"]
        UI_Screen --> UI_Theme["osia_theme.dart"]
    end

    subgraph REST_SSE ["HTTP REST & SSE Stream"]
        UI_Service -- "HTTP / SSE Stream" --> API["api.py"]
    end

    subgraph Python_Backend ["Backend (FastAPI & Modular Engines)"]
        API --> Reg["model_registry.py"]
        API --> Ctx["context_engine.py (Facade Orchestrator)"]
        API --> DocEngine["document_engine.py<br/>(4-Tier Ingestion & SHA-256 Dedup)"]
        API --> DocRAG["doc_rag_engine.py<br/>(Parent-Child RAG, RRF & ONNX Rerank)"]
        Reg --> ModelsConfig["models.json"]

        Ctx --> Router["model_router.py (Semantic Max + RouteLLM)"]
        Ctx --> Dispatch["dispatch_manager.py (TPM & Fallback Chains)"]
        Ctx --> Trimmer["context_trimmer.py (Budgeting)"]
        Ctx --> State["state_manager.py"]
        Ctx --> Prompt["prompt_builder.py"]
        Ctx --> Transport["llm_transport.py"]
        Ctx --> StreamProc["stream_processor.py"]
        Ctx --> Tools["tools/tool_registry.py"]
        Ctx --> KoboldMgr["kobold_manager.py (Parallel Pre-Warm)"]

        Tools --> FileOps["tools/file_ops.py<br/>(17 File Ops, Batch, Shell & RAG Tools)"]
        Tools --> WebOps["tools/web_ops.py<br/>(web_search, fetch_url, SSRF & TTL Cache)"]
        Tools --> MathOps["tools/math_ops.py<br/>(eval_math: AST Math, Pint Units & Dates)"]
        Tools --> SafetyGate["tools/safety_gate.py & tools/api.py"]
        FileOps --> DocEngine
        FileOps --> DocRAG
        FileOps --> SQLite
        WebOps --> DocEngine
        WebOps --> WebAPIs["Tavily / DuckDuckGo / Jina Reader"]
        API --> SafetyGate

        DocEngine --> PyMuPDF["Tier 1: PyMuPDF4LLM"]
        DocEngine --> PDFPlumber["Tier 2: pdfplumber"]
        DocEngine --> Docling["Tier 3: Docling (Local CPU)"]
        DocEngine --> LlamaCloud["Tier 4: LlamaCloud (Auto Mode)"]
        DocEngine --> DocRAG

        Router --> Reg
        Router --> Mem
        Dispatch --> Reg
        Dispatch --> HF_Tok["HuggingFace Gemma 4 & Tiktoken"]
        Trimmer --> Reg

        State --> DB["db_manager.py"]
        State --> Mem["memory_engine.py<br/>(In-Process GGUF Embedder)"]
        State -- "bind_runtime()" --> DocRAG

        Prompt --> State
        Prompt --> Reg
        Prompt --> Mem
        Prompt --> Router
        Prompt --> DB
        Prompt --> DocRAG

        StreamProc --> State
        StreamProc --> Transport
        StreamProc --> Reg
        StreamProc --> Tools

        Transport --> Reg
        Transport --> ThinkingMgr["thinking_manager.py"]
        Transport --> KoboldMgr

        DB --> SQLite[("osia_ledger.db")]
        DB --> AttachmentsDir["database/attachments/"]
        DocEngine --> SQLite
        DocEngine --> AttachmentsDir
        DocRAG --> DocIndexDB[("database/doc_index.db (SQLite FTS5)")]
        DocRAG --> DocVectors[("database/doc_vectors/ (ChromaDB)")]
        DocRAG --> Mem
        Mem --> Chroma[("ChromaDB: conversation_memory<br/>(4 Domain Tags)")]
        Mem --> DomainSeeds["domain_seeds.json"]
        Mem -. "SQLite Paired Search" .-> SQLite
        Mem --> ONNX[("harrier-oss-v1-0.6b.Q8_0.gguf<br/>(llama-cpp-python CPU / KoboldCpp GPU)")]
    end

    subgraph LLM_Providers ["LLM Services & APIs"]
        Transport -- "Async HTTP Stream / Queued" --> KoboldCPP["KoboldCPP (gemma-4-12b-qat: 5001 | Ternary-Bonsai-2.5: 5004)"]
        Transport -- "google.genai SDK" --> Gemini["Google Gemini API (gemini-3.8-flash, 3.5-flash-lite, Gemma 4)"]
        Transport -- "groq SDK" --> Groq["Groq Cloud API (Qwen 3.8, GPT-OSS)"]
    end
```

---

## 2. Backend Files (`backend/` directory)

### 1. `backend/api.py`
* **Role:** Headless FastAPI REST & Server-Sent Events (SSE) server.
* **Responsibilities:**
  * Exposes REST endpoints for conversation threads, persona swapping, model listings, health monitoring, and graceful server shutdowns.
  * Wraps live SSE streaming (`/api/v1/chat/stream`) with an asyncio lock (`_chat_lock`) to serialize generation requests per client and prevent race conditions.
  * **Attachment Handling & 3-Tier Document Ingestion**:
    * `/api/v1/attachments/upload`: Ingests and processes user images (JPEG conversion, max 1024x1024 downscaling, returns URL, base64, and fixed 560 token estimate).
    * `/api/v1/attachments/upload_file`: Ingests text, PDF, and MS Office (`.docx`, `.pptx`, `.xlsx`) documents of arbitrary size using a **3-tier routing architecture**:
      * **Small ($\le 2,500$ tokens)**: Ingested for verbatim 3-turn injection; skips RAG indexing.
      * **Medium ($2,501 - 16,000$ tokens)**: Ingested and pre-indexed in the background, allowing user toggle between Verbatim and RAG mode in the UI.
      * **Large ($> 16,000$ tokens)**: Automatically and synchronously routed to Parent-Child RAG indexing. The previous 16k hard rejection is completely removed.
      * Evaluates SHA-256 raw-byte hash on ingest for instant deduplication (cache hit `< 4ms` skips conversion and reuses existing markdown and index). For cache misses, dispatches to `document_engine.py` across 4 parser tiers with privacy mode support (`privacy_mode` parameter, default `True`).
      * Writes converted markdown to `database/attachments/documents/doc_<hash>_<name>.md`, registers metadata in SQLite `documents` table (`file_hash`, `approx_tokens`, `original_filename`, `is_indexed`, `doc_map`, `excerpt`, `parser_tier`), and immediately triggers `doc_rag_engine.py` indexing for Large documents.
      * **Sticky Thread Mounting**: Automatically mounts the document as `active_rag_doc_hash` on the thread in `database/osia_ledger.db`.
      * Returns `{url, approx_tokens, filename, extension, cached, parser_tier, file_hash, doc_tier, is_indexed, doc_map}`.
    * **Dynamic RAG Context Budgeting**: For documents in RAG mode (Medium toggled to RAG or Large), prompt token budgeting caps the document footprint at the RAG retrieval budget (~2,000 tokens) rather than the full raw file token count, enabling massive files to fit comfortably within local model context windows.
    * **Auto-Unpin Protection**: If an uploaded document exceeds 16,000 tokens, automatically clears `pinned_doc_hash` on the active thread to prevent context window blowup.
    * `/api/v1/attachments/validate`: Validates prospective prompt and attachment payloads against model-specific limits before generation, respecting RAG mode retrieval limits.
  * **Pinning Endpoints**:
    * `GET /api/v1/threads/{thread_id}/pins`: Fetches current `{pinned_doc_hash, pinned_message_id}` for the specified thread.
    * `POST /api/v1/threads/{thread_id}/pin_message`: Sets or clears (`message_id=None`) the pinned message for the thread.
    * `POST /api/v1/threads/{thread_id}/pin_document`: Sets or clears (`file_hash=None`) the pinned document for the thread, strictly enforcing a **5,000 token limit** (rejects pinning if document exceeds 5,000 tokens).
  * **Tool Execution & Safety Confirmation Router**:
    * Mounts `tools/api.py` router (`/api/v1/tools/confirm`, `/api/v1/tools/pending`) to enable the frontend to query pending destructive actions and deliver user approval or denial back to waiting async/sync confirmation events.
  * **Process Control & Thread Search**:
    * `GET /api/v1/threads` returns threads ordered by `last_active_at` (`COALESCE(last_msg_at, created_at) DESC`); `GET /api/v1/threads/search?q=...&recent_limit=10` searches thread titles and the last `recent_limit` non-`system_note` messages with relevance scoring and snippet previews.
    * `/api/v1/models/{model_id}/stop`: Gracefully stops the KoboldCPP process running a specific model.
    * `/api/v1/models/reload`: Hot-reloads `models.json` on the fly without restarting FastAPI.
    * `/api/v1/preload`: Idempotently warms the single in-process GGUF Embedder (`harrier-oss-v1-0.6b.Q8_0.gguf`) and HF/Tiktoken tokenizers (`engine.state.memory.preload()`, returning `{"status": "already_preloaded"}` on repeat calls).
    * `/api/v1/shutdown`: Gracefully terminates all KoboldCPP subprocesses (`shutdown_all`) and shuts down the Uvicorn server.
  * **Startup Lifespan Preload & Console Dump Logging**: Preloads the in-process GGUF Embedder (`engine.state.memory.preload()`) in a background thread at startup instead of spawning a separate KoboldCPP process on port 5003. When launched as `__main__`, wraps `sys.stdout` and `sys.stderr` with `_TeeConsoleStream` to tee millisecond-timestamped logs to `backend/osia_console_dump.log` (auto-rotating at 10 MB to `.log.prev`).
* **Calls:**
  * `context_engine.py`: Invokes facade methods (`chat_stream`, `chat`, `switch_thread`, `load_persona`, `load_history`, etc.).
  * `document_engine.py`: Multi-tier document parsing, SHA-256 deduplication, and RAG delegation.
  * `doc_rag_engine.py`: Immediate Parent-Child chunk indexing and vector generation.
  * `db_manager.py`: Pinning management (`get_thread_pins`, `set_pinned_message`, `set_pinned_document`), document retrieval, thread active RAG doc tracking.
  * `model_registry.py`: Queries metadata (`registry.for_api()`).
  * `kobold_manager.py`: Triggers model shutdown and health checks.
  * `dispatch_manager.py`: Counts tokens for file uploads.
  * `tools/api.py`: Mounts destructive tool confirmation router.
* **Called By:**
  * `api_service.dart` (Flutter frontend).

---

### 2. `backend/context_engine.py`
* **Role:** Central conversational orchestrator and public facade.
* **Responsibilities:**
  * Serves as the single unified entry point for the backend, coordinating model routing, context trimming, prompt construction, parallel model pre-warming, LLM transport dispatch, stream processing, and multi-turn tool execution.
  * **Routing & Pre-Warming Orchestration**:
    * Calls `tool_cancel.reset_cancel()` at the top of both `chat()` and `chat_stream()`.
    * Invokes `model_router.route()` to classify prompt type, evaluate task difficulty, and determine the optimal model.
    * **Parallel Pre-Warming**: If the target model is local (`koboldcpp` provider, e.g. `gemma-4-12b-qat`), fires `kobold_manager.start_model_async(target_model)` in a background thread right after routing (~0.04s into the request) so Vulkan shader initialization and GGUF loading overlap with RAG search and prompt assembly.
    * Queries `dispatch_manager.filter_viable_chain()` **after** `PromptBuilder.prepare_context()` using the full `prompt_tokens_est` (computed via `stream_processor.extract_message_text()` + `schema_tokens` + `attachment_tokens`, counting images as `560` tokens rather than base64 strings) in both `chat()` and `chat_stream()`.
    * Emits `model_selected` SSE events to inform the frontend of the selected model, prompt type, and auto/manual status.
  * **Prompt & Budgeting**:
    * Resolves active domain tool packs per turn via `tool_registry.resolve_active_tool_packs()` (incorporating prompt intent, active documents, and `STICKY_TOOL_PACK_TTL = 12`-turn sticky packs from `state_manager.py`, while computing `fresh_packs` with `sticky_packs=[]`), fetches only pack-scoped schemas via `get_tools_for_packs()` / `get_schemas()`, and estimates their token footprint (`schema_tokens` via `estimate_schemas_tokens()`).
    * Computes total active attachment load via `_count_attachment_tokens()`, dynamically capping RAG-mode documents at the 2,000-token retrieval budget instead of raw file token counts, and trims conversation RAG budgets via `context_trimmer.trim_rag_for_attachments()`.
    * Assembles prompt messages via `PromptBuilder.prepare_context()` running asynchronously in `asyncio.to_thread()` with transport reference for background summarization triggers and scoped `active_tool_names`.
    * Emits `token_usage` SSE events containing `prompt_tokens` (via `extract_message_text` + `schema_tokens` + `attachment_tokens`), `schema_tokens`, `attachment_tokens`, `rag_budget`, and `model_id`.
  * **Dispatch, Fallback Ledger & Tool Calling Loop**:
    * Iterates through viable models with automatic fallback on stream/sync error, scoping `iteration`, `seen_tool_calls`, `force_text_only`, `max_loops`, and `loop_count` per model attempt. In `chat_stream()`, emits `{"type": "reset"}` before starting a fallback model if chunks were already yielded.
    * Maintains a turn-scoped `executed_ledger: dict[tuple[str, str], dict]` outside the fallback loop mapping `(eff_name, args_json) -> result` so completed safe or approved destructive tools replay directly on model fallback without re-executing or re-gating.
    * Enforces `MAX_TOOL_ITERATIONS = 26` (**25** tool-calling iterations + 1 synthesis-only pass) and tracks `seen_tool_calls` to block infinite duplicate tool loops. If all calls in a batch are duplicates or hit `MAX_TOOL_ITERATIONS` (re-prompting once in plain text if `chat()` still receives `tool_calls` on the final pass), sets `allow_tool_parsing = False` / `force_text_only = True` for final synthesis while **retaining the identical `tools` list on KoboldCPP turns** so the `<|tool>...<tool|>` prefix KV cache stays warm through final generation. Also preserves verbatim `raw_name`/`raw_arguments` on replayed assistant tool calls, captures full untruncated `_raw_response` on `has_tool_calls=True` turns so explicit `reasoning_content` is preserved cleanly across in-turn tool iterations when `thinking=True`, replays per-thread append-only `recurrent_prefix_cache` history (bounded at `< 36` messages / `< 20,000` tokens, gated on `model_id`, `system`, `thinking`, and `tools_sig`) for hybrid SSM/DeltaNet models (`Ternary-Bonsai-2.5`), and dynamically merges `matched_packs` returned by `search_tools` into `active_packs` / `fresh_packs`.
    * **Pre-Validation Before Destructive Confirmation**: Passes every emitted tool call through `tool_registry.validate_and_coerce_call()` first (resolving aliases, parameter aliases, coercions, `~` expansion, and Pydantic validation). Validation failures return structured errors directly to the model without prompting the user.
    * **Bounded Concurrent Safe Execution & Destructive Gate**: Safe non-destructive calls (and approved destructive calls in `chat_stream()`) run via a module-level `_TOOL_EXECUTOR = ThreadPoolExecutor(max_workers=3)` (`loop.run_in_executor`). Validated destructive calls (`tool_registry.is_destructive(name)`) invoke `safety_gate.create_pending_confirmation()`, yield an SSE `{"type": "confirm", "task_id": ..., "action": ..., "args": ..., "preview": ...}` event to the UI, and await user confirmation via `wait_for_confirmation()` (300s default timeout in `chat_stream`) or `wait_for_confirmation_sync()` (`chat`).
    * **Output Projection, Web Sources & Multimodal Image Injection**: Passes every tool result through `tool_registry.project_tool_output()` before appending `role: "tool"` messages to cap token growth and strip internal metadata (`converted_markdown_path`, `parser_tier`, `sources`). Before projection, collects and deduplicates any structured `"sources"` entries returned by web tools (`web_search`, `fetch_url`), yields an SSE `{"type": "sources", "sources": ...}` event for live pill updates, and includes finalized `sources` on the `done` SSE event. When `read_file` returns `"image_base64"`, strips it from the text `role: "tool"` payload and appends a multimodal `role: "user"` message containing an `image_url` (`data:image/jpeg;base64,{img_b64}`).
    * Persists 4-turn sticky tool packs via `state.record_turn_tool_activity(active_packs, executed_any_tool, freshly_activated_packs=fresh_packs)`, logs per-batch and per-turn tool counts/results to the console, and injects routing, web sources, and token metadata into the finalized `done` SSE chunk. When no tools are scoped, fallback core defaults to `["memory_query", "web_search", "fetch_url"]`.
* **Calls:**
  * `model_router.py`: `route()`.
  * `dispatch_manager.py`: `filter_viable_chain()`, `call_cheap_model()`.
  * `context_trimmer.py`: `trim_rag_for_attachments()`, `validate_request()`.
  * `kobold_manager.py`: `start_model_async()`.
  * `prompt_builder.py`: `prepare_context()`.
  * `stream_processor.py`: `process_stream()`.
  * `tools/tool_registry.py`: `resolve_active_tool_packs()`, `get_tools_for_packs()`, `get_schemas()`, `estimate_schemas_tokens()`, `validate_and_coerce_call()`, `execute_validated_tool()`, `project_tool_output()`, `is_destructive()`. (Dispatches indirectly into `tools/file_ops.py` and `tools/web_ops.py`.)
  * `tools/safety_gate.py`: `create_pending_confirmation()`, `wait_for_confirmation()`, `wait_for_confirmation_sync()`.
  * `state_manager.py`: Thread lifecycle, DB operations, sticky tool-pack state, memory persistence.
* **Called By:**
  * `api.py`.

---

### 3. `backend/model_router.py`
* **Role:** Intelligent 3-stage model routing pipeline and prompt adaptation engine.
* **Responsibilities:**
  * Dynamically selects the ideal LLM for each user prompt based on semantic intent, difficulty, attachments, and context capacity:
    1. **Stage 0 (Semantic Max Classification)**: Embeds queries in-process via `memory_engine.embed_texts_onnx()` (`harrier-oss-v1-0.6b.Q8_0.gguf` GGUF singleton) against 116 seed phrases (`prompt_type_seeds.json`, cached with `"backend": ONNX_EMBED_CACHE_TAG` [`"gguf-q8-harrier"`] in `seed_embeddings_cache.json`) to classify prompts into 6 categories: `conversational`, `creative`, `analytical`, `problem_solving`, `lookup`, and `tool_execution`.
    2. **Stage 1 (Modality Pre-Filter)**: Excludes text-only models when image attachments are present.
    3. **Stage 2 (Attachment & Context Pre-Filter)**: Excludes models whose `attachment_max_tokens` is less than the uploaded attachment size, and models whose `max_context_tokens` cannot accommodate the total payload.
    4. **Stage 3 (RouteLLM Difficulty Classification)**: Evaluates prompt complexity using matrix factorization scoring into `easy` or `hard`.
    5. **Stage 4 (Deterministic Switchboard & Fallback Expansion)**: Resolves the primary model (`gemma-4-12b-qat`, `gemma-4-31b-it`, `gemma-4-26b-a4b-it`, `gemini-3.8-flash`, `qwen/qwen3.8-27b`) and expands fallback chains using model groups (`gemini_flash`, `gemma_cloud`). Automatically promotes the first surviving fallback if the primary model was filtered out.
  * **System Instruction Adaptation**: Injects model-tailored instruction blocks (`<prompt_adaptation type="...">`) to tune persona behavior per task category.
  * **User Bypass**: Respects explicit user model selections (`model_id != "auto"`), while still applying prompt-type adaptation.
* **Calls:**
  * `model_registry.py`: Inspects model features, modality, context limits, and attachment caps.
  * `memory_engine.py`: Calls `embed_texts_onnx()` for seed and query embeddings.
* **Called By:**
  * `context_engine.py`.

---

### 4. `backend/dispatch_manager.py`
* **Role:** Native token tracking, sliding-window rate limit management, and fallback chain filter.
* **Responsibilities:**
  * Replaced external LiteLLM dependencies with a lightweight, native dispatch manager.
  * **Accurate Tokenization**:
    * Caches and utilizes the official HuggingFace `google/gemma-4-31B` tokenizer for Gemma and Gemini models (accurate for Gemma, ~99% accurate for Gemini).
    * Utilizes `tiktoken` (`cl100k_base`) for OpenAI/Groq models.
  * **TPM Rate Limiting & Cooldowns**:
    * Maintains in-memory sliding-window token usage (60-second window) per model.
    * Places models into temporary cooldown if their consumed tokens exceed 90% of their configured `tpm_limit`.
    * Tracks failure cooldowns with exponential backoff on network errors.
  * **Viable Chain Filtering**:
    * `filter_viable_chain(primary, fallbacks, estimated_tokens)`: Inspects candidate models in order, verifying health, TPM headroom, and context limits. Returns an ordered list of viable models to attempt.
  * **Background Tasks**:
    * Provides synchronous helper `call_cheap_model(messages, model_id, max_tokens)` for delta summarisation, automatically routing through the `summariser` group fallback chain (`gemini-3.5-flash-lite`, `openai/gpt-oss-120b`).
    * Exposes `summarize_document(text, filename, target_model)`: Automatically condenses expired documents into a structured 400–600 token summary. Dynamically selects `openai/gpt-oss-120b` for documents under 7,000 tokens or `gemini-3.5-flash-lite` for documents $\ge$ 7,000 tokens (up to 16k tokens), with robust multi-provider fallback.
* **Calls:**
  * `model_registry.py`: Fetches TPM limits, model groups, and provider settings.
  * `llm_transport.py`: Dispatches background summariser calls.
  * HuggingFace `transformers` & `tiktoken`.
* **Called By:**
  * `context_engine.py`, `api.py`, `prompt_builder.py`.

---

### 5. `backend/context_trimmer.py`
* **Role:** Dynamic context window budgeter and attachment capacity validator.
* **Responsibilities:**
  * Calculates dynamic token budgets based on uploaded attachment sizes.
  * Trims ChromaDB RAG retrieval budgets (`trim_rag_for_attachments`) when large documents (up to 16k tokens) are uploaded, ensuring total prompt tokens fit comfortably within the model's maximum context window.
  * Validates prospective requests (`validate_request`) against model context windows and attachment limits.
* **Calls:**
  * `model_registry.py`: Reads `max_context_tokens`, `rag_budget_tokens`, and `attachment_max_tokens`.
* **Called By:**
  * `context_engine.py`.

---

### 6. `backend/kobold_manager.py`
* **Role:** Process manager, thread-safe pre-warmer, and lifecycle controller for local KoboldCPP instances.
* **Responsibilities:**
  * Manages local KoboldCPP binaries via `build_kobold_launch_cmd()` for:
    * `gemma-4-12b-qat` (legacy alias `OnDuty`; Gemma 4 12B QAT on port 5001 with `--usevulkan`, `--gpulayers 50`, `--contextsize 32768`, `--jinja`, `--jinja_tools`, `--jinjathink false`, `--chat-template-file gemma4_prefix_stable.jinja`, `--swapadding 4096`, `--quantkv q8_0`, `--batchsize 1024`, multimodal projector, and MTP draft model).
    * `Ternary-Bonsai-2.5` (`Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf` on port 5004, `thinking_level: "medium"`, `--jinja`, `--jinja_tools`, `--chat-template-file bonsai_prefix_stable.jinja`, `--usemtp --draft-max 2`, `--quantkv q8_0`, `--batchsize 1024`, `--noshift`), plus legacy fallback CPU config for `Embedder` on port 5003 (`harrier-oss-v1-0.6b.Q8_0.gguf`, `--threads 4 --blasthreads 4 --blasbatchsize 512 --embeddingsmaxctx 512`; live embeddings run in-process via `llama-cpp-python`).
  * **Dynamic Jinja, SWA Padding, MTP & KV Cache CLI Flags**:
    * Automatically enables `--jinja` and `--jinja_tools` for Gemma/Qwen/Bonsai models and configs so KoboldCpp uses native GGUF Jinja tool-calling templates (eliminating KoboldCpp's 2-pass non-Jinja universal tool-caller loop). Omits `--jinjathink` when `"default"`/unset, and supports standalone `--usemtp`, `--draft-max`, and `--draftgpulayers` alongside `--swapadding`, `--quantkv`, `--noswa`, `--smartcache`, `--batchsize`, `--chat-template-kwargs`, `--reasoningeffort`, `--chat-template-file`, and arbitrary `extra_flags` directly from `models.json`.
  * **Non-Blocking Parallel Pre-Warming**:
    * Exposes `start_model_async(model_id)` to fire model startup in a daemon thread the instant the router decides the target model.
    * Allows heavy Vulkan shader initialization and GGUF loading (8-10s) to run in parallel with RAG retrieval and prompt assembly.
  * **Thread Safety, Deduplication & Single-Resident GPU Invariant**:
    * Guards startup with `_mgmt_lock`, `_startup_events`, and `_startup_results`.
    * Ensures concurrent callers safely wait on the same startup `Event` rather than spawning duplicate processes or colliding on ports.
    * Before launching any model with `_effective_gpu_layers(...) > 0`, `ensure_model_running()` checks `_kobold_processes` and shuts down any other running GPU model (`other_id != model_id` with `poll() is None` and `gpulayers > 0`) via `shutdown_model(other_id)` so two VRAM-heavy models are never resident simultaneously under `RADV_PERFTEST=nogttspill`.
  * **AMDGPU Clock Wake (`wake_gpu_clocks`)**:
    * Pokes `/sys/class/drm/card*/device/power_dpm_force_performance_level` with `high` before KoboldCpp inference streaming begins.
    * Dynamically discovers sysfs drm card paths (supporting RX 6700 XT and multi-card setups) to prevent GPU memory clocks from getting locked at idle (96 MHz) during inactive periods.
    * Automatically restores power level to `auto` on KoboldCpp model shutdown.
  * **Process Cleanup, Vulkan GTT Guard & Log Filtering**:
    * Sets `RADV_PERFTEST=nogttspill` on Linux `--usevulkan` launches to prevent GTT VRAM spill.
    * Filters child stdout in `_log_reader` (`"Input:" not in line and len(line) < 400`) to log `CtxLimit:`/`Processed:` lines and KV/cache diagnostics (`KV buffer size`, `SWA`, `SmartCache`, `FastForward`, `Clearing`, `rewind`, `mismatch`, `ContextShift`, `n_past`, `Jinja`, `cache`) while preventing massive full-prompt JSON payloads and base64 strings from flooding the terminal console.
    * `shutdown_model(model_id)` and `shutdown_all()` terminate child processes and aggressively clear ports using `lsof` and `kill -9` to prevent orphan/zombie processes holding VRAM.
* **Calls:**
  * `subprocess`, `socket`, `threading`, `glob`.
  * `model_registry.py`: Fetches ports, GGUF filenames, GPU layers, context sizes, Jinja/thinking flags, and projector configurations.
* **Called By:**
  * `context_engine.py` (parallel pre-warming), `llm_transport.py` (model availability handshake & GPU clock waking), `api.py` (server shutdown).

---

### 7. `backend/state_manager.py`
* **Role:** In-memory session state, concurrency synchronization, and thread lifecycle coordinator.
* **Responsibilities:**
  * Maintains in-memory session state: `active_session` message buffer, `rolling_summary`, `summary_pointer`, `history_anchor`, volatile `scratchpad`, `_summary_busy`, and `_summary_generation` (exposed via `summary_generation` property).
  * **Shared DocRAG Singleton Binding & Boot Thaw**: In `StateManager.__init__`, binds `doc_rag_engine.bind_runtime(memory_engine=self.memory, db_manager=self.db)` and calls `self.thaw_thread(self.current_thread_id)` so persisted `last_summary` and `last_scratchpad` survive backend restarts, initializing `self.summary_pointer = self.history_anchor`.
  * Enforces reentrant thread safety via `threading.RLock()` (`self._engine_lock` property/setter automatically upgrading any legacy `threading.Lock()`).
  * Manages thread lifecycle (`switch_thread`): freezes inactive thread state (summary & scratchpad to SQLite), thaws target thread state, resets `summary_pointer = history_anchor`, increments `_summary_generation`, clears `_summary_busy` and `_recurrent_prefix_cache`, and resets/restores session state cleanly.
  * Handles interaction persistence (`save_interaction(..., thread_id=None)`) and standalone scratchpad archival (`save_system_note`): acquires `with self._engine_lock:`, captures `target_thread_id`, records user & assistant turns in `active_session` (only when `target_thread_id == self.current_thread_id` to prevent mid-switch cross-thread contamination), writes rows to `DBManager`, trims `active_session`, and triggers asynchronous vector indexing via `MemoryEngine`. `delete_thread()` also cleans up ChromaDB vectors (`memory.delete_thread_vectors()`), `_thread_tool_state`, and `_recurrent_prefix_cache`.
  * **Sticky Tool Pack Window & Recurrent Prefix Cache**: Tracks per-thread non-`core` tool packs in `_thread_tool_state` (`get_sticky_tool_packs()`, `record_turn_tool_activity()`), preserving active domain packs for **12 follow-up turns** (`STICKY_TOOL_PACK_TTL = 12`), armed whenever either a tool executes (`executed_any_tool=True`) or `freshly_activated_packs` contains non-`core` packs—preventing narrate-then-EOS misfires from dropping active filesystem tools. Also maintains per-thread `_recurrent_prefix_cache` (`get_recurrent_prefix_cache`, `set_recurrent_prefix_cache` with `tools_sig`, `clear_recurrent_prefix_cache`) for hybrid SSM/DeltaNet models (`Ternary-Bonsai-2.5`).
  * **Prefix-Anchored History Window**: Tracks `history_anchor` (maintained in `__init__`, `_trim_active_session`, and `switch_thread`) with `VERBATIM_WINDOW = 12`, `MIN_SUMMARY_BATCH = 8`, `MAX_ANCHORED_HISTORY = VERBATIM_WINDOW + 12` (`24` messages), and `ACTIVE_SESSION_HARD_LIMIT = 160` so conversation history prefixes stay stable across turns until delta summarization commits.
* **Calls:**
  * `db_manager.py` (`DBManager`): Reads and writes threads, message logs, personas, summaries, and scratchpads.
  * `memory_engine.py` (`MemoryEngine`): Embeds and indexes interactions in ChromaDB.
  * `doc_rag_engine.py` (`doc_rag_engine.bind_runtime`): Binds shared `memory` and `db` singletons.
* **Called By:**
  * `context_engine.py`, `prompt_builder.py`, `stream_processor.py`.

---

### 8. `backend/prompt_builder.py`
* **Role:** Context assembly, safety token bounding, system prompt engineering, and KoboldCPP KV cache optimization.
* **Responsibilities:**
  * Builds complete, structured prompt message lists (`prepare_context`) for LLM inference under `_engine_lock`.
  * **KoboldCPP KV Cache Prefix-Stability Optimization**:
    * Arranges prompt payloads so `messages[0]` holds only the invariant prefix & slowly-changing session context, followed directly by `recent_history`, isolating all per-turn dynamic blocks inside `messages[-1]` (the current user turn):
      - `messages[0]` (System): `[System Anchor]` & Persona Role/Style Rules $\rightarrow$ `<system_context>` $\rightarrow$ `<instructions>` $\rightarrow$ `<pinned_context>` $\rightarrow$ `<previous_document_summary>` $\rightarrow$ `<session_summary>`
      - `messages[1:-1]`: Prefix-Anchored Conversation History Turns (`state.active_session[anchor:]`, bounded by `MAX_ANCHORED_HISTORY = 16`, advancing `history_anchor` atomically with `rolling_summary` only on matching `current_thread_id` and non-empty `new_summary`)
      - `messages[-1]` (Current Turn): `<prompt_adaptation>` $\rightarrow$ `<internal_scratchpad>` $\rightarrow$ `<long_term_memory>` $\rightarrow$ (Turn-1 `<thread_naming>`) $\rightarrow$ (`<doc_instructions>`) $\rightarrow$ `{user_message}` $\rightarrow$ `<current_time_ist>` $\rightarrow$ active document/RAG attachment $\rightarrow$ `<available_tools>` (tail)
    * Freezes conversation history timestamps to prevent shifting relative times (`[Just now]`, `[2 mins ago]`) from breaking the KV cache prefix match on every turn.
  * **Optimized Scoped `<available_tools>` Injection**:
    * Receives `active_tool_names` scoped by `tool_registry.resolve_active_tool_packs()`. Only injects the concise `<available_tools>` summary when non-baseline tools beyond `("get_time", "memory_query", "web_search", "fetch_url", "eval_math")` are active (`doc_rag`, `fs_read`, `fs_write`, `shell`), omitting `<available_tools>` on casual/creative `core`-only turns while always passing `core` slim JSON schemas natively via the provider `tools` parameter. Default fallback tool list when `active_tool_names is None` is `["memory_query", "web_search", "fetch_url", "eval_math"]`.
  * **Document Memory Management & Hybrid RAG Injection**:
    * **Verbatim Mode (Small Documents or Medium toggled Verbatim)**: Retains uploaded document content verbatim across **3 turns** (`doc_turn_age <= 3`). Evicts older active documents if a new document exceeds 500 tokens. Once expired past turn 3, falls back to `documents.summary` within `<previous_document_summary>`.
    * **RAG Mode (Medium toggled RAG or Large > 16k tokens)**: Bypasses verbatim injection entirely. Dynamically executes hybrid Parent-Child search via `doc_rag_engine.search_document()` against `database/doc_index.db` and `database/doc_vectors/`. Injects the top-4 hydrated parent chunks (~2,000 token budget) inside `<active_document_retrieval filename="..." file_hash="...">`. Also injects the compact Table of Contents (`doc_map`, $\le 120$ tokens) inside `<previous_document_summary>`.
    * **Passive Relevance Gate**: Only injects RAG document retrieval chunks when cosine similarity $> 0.35$ or when BM25 keyword matching returns hits, preventing unrelated user queries from polluting context with document text.
  * **User Pinning System**:
    * Supports concurrent pinning of **1 message** and **1 document** per thread.
    * Injects pinned items into `<pinned_context>` early in the prompt.
    * Strictly enforces a **5,000 token limit** on pinned documents and messages.
  * Enforces safety input token limits (`SAFETY_INPUT_LIMIT = 2500`, `SCRATCHPAD_LIMIT = 600`), preserving untruncated `original_user_message` as the returned user string for SQLite/ChromaDB persistence and archiving overflowing scratchpads via `state.save_system_note()` (no empty user/assistant turns).
  * Queries `MemoryEngine` for semantic + temporal SQLite RAG context via ChromaDB (`conversation_memory`), Bounded Asymptotic RFM scoring, and MMR ranking within model token budgets.
  * Evaluates summarization threshold (`not state._summary_busy and stable_index > summary_pointer + MIN_SUMMARY_BATCH`) and spawns a single-flight background delta summarization (`run_delta_summary`) using `_summary_generation` + `target_thread_id` checks; updates `rolling_summary`, `summary_pointer`, and `history_anchor` atomically under `_engine_lock` only on a non-empty changed summary (clearing `_summary_busy` in `finally:`).
  * **Excerpt-Augmented Conversation RAG Retrieval**: When documents are attached to a turn, queries SQLite `documents` table or reads document headers to extract a fixed topical excerpt (~500–1000 characters / ~200 tokens). Concatenates excerpts with the user message (`rag_query = f"{user_message}\n\n[Document Context Excerpt]:\n{joined_excerpts}"`) before querying conversation ChromaDB MMR retrieval.
* **Calls:**
  * `model_registry.py` (`registry`): Reads RAG budgets.
  * `state_manager.py` (`StateManager`): Reads active session, rolling summary, scratchpad, persona, user profile.
  * `db_manager.py` (`DBManager`): Retrieves pinned items (`get_thread_pins`, `get_message_by_id`, `get_document_by_hash`), document excerpts, and persists summaries (`update_document_summary`).
  * `memory_engine.py` (`MemoryEngine`): Computes token counts, retrieves packed context, and runs delta summarization.
  * `dispatch_manager.py` (`call_cheap_model`, `summarize_document`): Executes background summarization LLM calls.
* **Called By:**
  * `context_engine.py` (during `chat` and `chat_stream`).

---

### 9. `backend/llm_transport.py`
* **Role:** Multi-provider network transport and client adapter.
* **Responsibilities:**
  * Manages client lifecycles for Groq (`groq.Groq`), Google Gemini (`google.genai.Client`), and KoboldCPP.
  * Unified dispatch interfaces: `call_sync(model_id, messages, thinking, tools)` and `call_stream(model_id, messages, thinking, tools)`.
  * **Provider Implementations**:
    * **KoboldCPP**: Local streaming via `httpx.AsyncClient`. Awaits `ensure_model_running(model_id)` via `asyncio.to_thread()`, queuing the payload and pushing it the instant the model finishes pre-warming. Injects `<|think|>` token into system prompts when thinking is enabled. Supports opt-in `OSIA_DEBUG_KV_DIFF=1` payload fingerprinting (`_debug_log_kobold_payload_diff`) to detect `tools_hash`, `params_hash`, or `messages[i]` prefix mutations across consecutive requests.
      * **Streaming Tool Call Buffering & Gemma Args Recovery (`_call_koboldcpp_stream`)**: KoboldCPP streams OpenAI-style tool calls across multiple partial delta lines (e.g. chunk 1 with `id` and tool name, chunk 2 with JSON argument fragments). Buffers and reassembles tool calls by `index` across all SSE lines, parses raw argument strings via `_parse_tool_args_safely()` (`json.loads` $\rightarrow$ `tool_registry._parse_gemma_args()` $\rightarrow$ `ast.literal_eval`), and yields a single consolidated `{"tool_calls": [...]}` event upon stream completion.
      * **Sync Fallback Parsing (`_call_koboldcpp`)**: Uses `_parse_tool_args_safely()` on structured tool calls and falls back to `tool_registry.parse_gemma_tool_call()` if native tool calls are embedded directly within assistant response content.
    * **Google Gemini**: Uses `google.genai` SDK `chats.create` with `send_message_stream` and `GenerateContentConfig`. Supports multimodal image parts, function declarations, and reasoning configurations.
    * **Groq Cloud**: Uses Groq SDK for OpenAI-compatible streaming and tool calling, recovering string arguments via `_parse_tool_args_safely()`.
  * Cleans past `<|channel>thought...<channel|>` blocks from conversation history before dispatching to preserve context.
* **Calls:**
  * `model_registry.py` (`registry`): Resolves providers, API keys, max output tokens, and ports.
  * `kobold_manager.py`: `ensure_model_running()`.
  * `thinking_manager.py`: Applies model-specific thinking parameters.
* **Called By:**
  * `context_engine.py`, `stream_processor.py`, `dispatch_manager.py`.

---

### 10. `backend/stream_processor.py`
* **Role:** Real-time token streaming processor, tag interception, and interaction finalizer.
* **Responsibilities:**
  * Consumes streaming generators from `LLMTransport` and yields formatted SSE event dicts (`chunk`, `done`, `tool_call_request`, `error`).
  * Exposes `extract_message_text(msg)` (also bound on `StreamProcessor.extract_message_text`) to extract text-only content from string or multimodal `list` messages while ignoring base64 `image_url` payloads.
  * **Sliding Window Buffer, Precompiled Tag Detection & Recovery**:
    * Maintains a **36-character trailing holdback** (`len(raw_response) - 36`) and helper `_find_hidden_tag_index()` using precompiled module-level `_THINK_MASK_RE`, `_UNCLOSED_THINK_RE`, `_STATIC_TAG_RE`, and `@functools.lru_cache(maxsize=4)` `_compile_tool_call_pattern()` (short-circuiting when `"<"` or `":"`+`"{"` are absent) to suppress metadata tags (`<scratchpad>`, `<internal_scratchpad>`, `<thread_title>`, `<thread_naming>`, `<doc_description>`, `<|channel>`, `<think>`) and Gemma 4 tool calls (`<|tool_call|>`, `call:name{`, or `:known_tool_name{`, ignoring backticks/quotes).
    * Safely drains remaining async/sync chunks after a hidden tag matches so trailing `{"tool_calls": ...}` dicts emit `tool_call_request` rather than failing string concatenation.
    * Supports `allow_tool_parsing=False` on forced final synthesis turns, recovers and flushes readable text if a `<|tool_call>` tag is malformed/unclosed, and strips residual call blocks via `tool_registry.strip_gemma_tool_calls()`.
  * Streams `<|channel>thought>` and `<think>` blocks directly to the frontend for live UI scratchpad/thought box rendering.
  * Intercepts tool call requests from models and emits `tool_call_request` events to `context_engine.py`.
  * Extracts volatile scratchpad contents (`_extract_scratchpad`), document descriptions (`_extract_doc_descriptions`), and thread titles (`_extract_thread_title`); captures `target_thread_id = state.current_thread_id` at the start of `process_stream()` so thread renames target the originating thread even across mid-stream thread switches or cancellations.
  * Emits final `done` event and records cumulative TPM usage via `dispatch_manager.record_usage()` using `extract_message_text(m)`, `schema_tokens`, and `560` tokens per non-document image attachment / `image_url` block.
* **Calls:**
  * `state_manager.py` (`StateManager`): Updates scratchpad, renames threads, saves final interactions.
  * `llm_transport.py` (`LLMTransport`): Consumes `call_stream` iterators.
  * `tools/tool_registry.py`: Parses Gemma-specific tool call formats.
* **Called By:**
  * `context_engine.py`.

---

### 11. `backend/memory_engine.py` (+ `backend/domain_seeds.json` & `backend/migrate_vector_store.py`)
* **Role:** Unified ChromaDB vector storage, in-process GGUF embedding generation, temporal SQLite paired-turn search, Bounded Asymptotic RFM scoring, Maximal Marginal Relevance (MMR) reranking, and Delta-Summarization engine.
* **Responsibilities:**
  * **Unified Single Collection & 4-Domain Metadata Tagging (`conversation_memory`)**:
    * Replaced legacy multi-shard collections (`general_chat`, `coding`, `creative`, `user_facts`, `studies`, `tool_calls`) with one unified ChromaDB collection named `"conversation_memory"` (`metadata={"hnsw:space": "cosine"}`).
    * Classifies turns using `backend/domain_seeds.json` (`_get_domain_seed_embeddings()`, `classify_domain()`, `classify_domain_from_vector()`) into 4 canonical `meta["domain"]` tags (`DOMAINS = ["tech", "creative", "personal", "general"]`), with backward-compatible `LEGACY_DOMAIN_MAP` and `normalize_domain()`.
    * **`backend/migrate_vector_store.py`**: Standalone migration utility (`backup_vector_store()`, `migrate_vector_store()`) that backed up `database/vector_store/`, sanitized pairs, dropped empty-AI entries, reclassified legacy buckets using `domain_seeds.json`, re-embedded into `"conversation_memory"`, and removed legacy shard collections.
  * **Storage Sanitization & Empty AI Guard (`clean_pair_for_storage`)**:
    * Strips `<scratchpad>...</scratchpad>`, `<think>...</think>`, and `\n*[Internal Note]:...` from `ai_text` before embedding/storing, preventing meta-commentary from skewing vector centroids.
    * `save_to_vector_db()` skips ChromaDB indexing (`return None`) when `clean_ai` is empty.
  * **In-Process Batched GGUF Embedder (`_LlamaCppGgufEmbedder` & `_KoboldGgufEmbedder`):**
    * **Production CPU (`_LlamaCppGgufEmbedder`)**: Runs `osia v0/koboldcpp/harrier-oss-v1-0.6b.Q8_0.gguf` (`microsoft/harrier-oss-v1-0.6b`, Qwen3-0.6B backbone, `qwen3.pooling_type = 3` last-token pooling, EOS `151643`) directly in-process via `llama-cpp-python` (`n_gpu_layers=0`, `n_ctx=2048`, `n_batch=2048`, `n_ubatch=512`, `flash_attn=True`, `n_threads <= 6`, `n_threads_batch <= 6`), packing up to `8` texts (`6,000` chars cap per batch) with `MAX_EMBED_CHARS = 1800` (~450 tokens) and shrink-on-overflow fallback. Verified at `>= 0.99987` cosine parity against Vulkan GPU.
    * **GPU Migration (`_KoboldGgufEmbedder(use_gpu=True)`)**: Used by `reindex_qwen3_vectors.py` via managed `koboldcpp` on Vulkan GPU (`--embeddingsgpu --usevulkan --gpulayers 99 --embeddingsmaxctx 512`, port `5003`) to re-embed all `959` `conversation_memory` and `58` `doc_child_chunks` vectors (`ONNX_EMBED_CACHE_TAG = "gguf-q8-harrier"`).
    * **Thread Isolation & Cleanup**: `retrieve_packed_context(..., current_thread_id=...)` scopes keywordless recency SQLite fallback to `current_thread_id`, tags cross-thread hits with `| other thread`, and caps cross-thread `sqlite_paired` user text at `1,500` chars. `delete_thread_vectors(thread_id)` purges deleted threads from ChromaDB.
    * Uses `web_search_query` instruction formatting (`Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: `, overridable via optional `query_instruction` parameter) with prefix-free document embeddings and L2 normalization (`1024`-dim `float32`). Preserves `embed_texts_onnx()` / `_embed_batch()` API compatibility for callers.
  * **Temporal Window Parsing, Paired SQLite Lookup, Bounded RFM & Two-Pass Diversity Packing (`retrieve_packed_context`)**:
    * `parse_time_window(hours_ago, start_date, end_date, query, now=None)`: Resolves explicit date/hour bounds, calendar dates/months (`YYYY-MM-DD`, `"May 20, 2023"`, `"in April"`, `"last month"`), and relative phrases (`"2 hrs ago"`, `"yesterday"`, `"last 3 weeks"`) with injectable `now_ts` support for historical benchmarks, driving ChromaDB `epoch_timestamp` filters and SQLite `chat_history` date-range queries.
    * `_extract_search_keywords(query)`: Preserves uppercase/technical 2–4 character acronyms (e.g. `MMR`, `RFM`, `RAG`) and reconstructs full `User: ...\nAI: ...` pairs (`sqlite_paired`, tagged `domain="general"`) from `chat_history` up to `8,000` chars per candidate.
    * Filters vector candidates using both an absolute floor and a relative drop-off window (`effective_floor = max(MIN_VECTOR_COSINE_SIM, top_cosine_sim - VECTOR_COSINE_DROPOFF)` with `MIN_VECTOR_COSINE_SIM = 0.32` and `VECTOR_COSINE_DROPOFF = 0.22`), then scores deduplicated candidates with **Bounded Asymptotic RFM + Soft Domain Boost** (combined additive boost capped at `0.25`):
      $$R(t) = 0.82 + 0.18 \cdot \exp\!\left(-\frac{\Delta t_{\text{days}}}{30}\right), \quad F(n_{\text{ref}}) = \min\!\big(0.05,\; 0.02 \cdot \ln(1 + n_{\text{ref}})\big)$$
      $$D(\text{dom}) = \begin{cases} 0.03 & \text{if } \text{meta.domain} = \text{query\_domain} \neq \text{"general"} \\ 0.00 & \text{otherwise} \end{cases}$$
      $$\text{Score}_{\text{RFM}} = (S_{\text{sem}} \cdot R(t)) + \min\!\big(0.25,\; F(n_{\text{ref}}) + D(\text{dom}) + \text{kw\_boost} + \text{window\_boost}\big)$$
    * Reranks vector candidates with `_mmr_rerank(..., top_k=15, lambda_param=0.75)` using `c["rfm_score"]` as relevance, caps verbose `AI:` replies during packing (`PACK_MAX_AI_TOKENS = 140`, preserving full `User:` prompts), and runs **2-Pass Budget Packing** — **Pass 1 (Breadth)** packs 1 top turn per session up to `PACK_PASS1_MAX_SESSIONS = 4` or `PACK_PASS1_BUDGET_RATIO = 0.60` (`~900` tokens on `1500` budget) so **Pass 2 (Depth)** retains room to pack 2nd/3rd turns from top sessions up to `PACK_MAX_PER_SESSION = 3` — prepends exact `[YYYY-MM-DD | <bucket>]` headers, sorts final selected memories chronologically (`oldest` $\rightarrow$ `newest`), prevents silent drop-offs via binary-search **Oversized Candidate Slicing** (when `current_tokens == 0` and remaining budget $\ge 180$ tokens), records `self.last_packed_docs`, and issues a single batched `self.collection.update()` call to increment `reference_count`.
  * Executes delta summarization (`run_delta_summary`) using the configured background cheap model, returning `None` on empty output or exception so callers never advance `summary_pointer`/`history_anchor` on failure.
  * Uses explicit `dict[str, Any]` / `list[dict[str, Any]]` annotations on ChromaDB `where` filters (`type_filter`, `time_conds`, `time_clause`, `time_where`) and `List[Metadata]` casts for Pyrefly/Pyright compatibility.
* **Calls:**
  * `llama_cpp` (`llama-cpp-python` CPU runtime), `koboldcpp-linux-x64-nocuda` (GPU migration).
  * `backend/domain_seeds.json` (`DOMAINS` routing seeds).
  * `model_registry.py`: Resolves cheap model configuration.
  * `dispatch_manager.py`: Preloads tokenizers and counts tokens.
  * ChromaDB client library & SQLite `db_conn` (`chat_history` paired fallback).
* **Called By:**
  * `state_manager.py` (background vector persistence & preload), `prompt_builder.py` (context retrieval & delta summary), `model_router.py` (query & seed embeddings via `embed_texts_onnx`), `doc_rag_engine.py` (child chunk embeddings), `tools/file_ops.py` (`memory_query`).

---

### 12. `backend/db_manager.py`
* **Role:** Thread-safe SQLite persistence layer for relational chat history, thread pinning, document metadata, phone-sync upserts, and deduplication hashes.
* **Responsibilities:**
  * Manages SQLite database (`database/osia_ledger.db`) via `sqlite3.connect(..., check_same_thread=False, timeout=10.0)` with `PRAGMA journal_mode=WAL`, `PRAGMA synchronous=NORMAL`, `PRAGMA busy_timeout=10000`, `self._db_lock = threading.RLock()`, and method-local `self.conn.cursor()` handles (no shared `self.cursor`).
  * Boots `current_thread_id` to the most recently active thread (`get_most_recent_thread_id()`). Handles thread CRUD operations (`get_threads()` ordered by `last_active_at`, `search_threads(query, recent_limit=10)` over titles and recent messages, create, rename, delete, switch, fetch metadata).
  * Stores message rows (`user`, `assistant`, `system_note`) with timestamps, token usage, and internal notes; exposes `save_system_note()` for scratchpad archival without empty user/assistant rows, and filters `_load_latest_scratchpad()` by `thread_id`. `load_history()` returns primary key `id` for message pinning.
  * **Phone Sync Embedding (`apply_sync_payload`)**: Upserts threads, documents, and messages and embeds newly synced turns into `memory_engine.collection` (`normalize_domain()`, `epoch_timestamp`) with `update_vector_id_by_uuid()` backfill.
  * **Thread Pinning & Active RAG Document State**:
    * Schema migration adds `pinned_doc_hash TEXT`, `pinned_message_id INTEGER`, and `active_rag_doc_hash TEXT` to `threads` table.
    * Exposes `get_thread_pins(thread_id)`, `set_pinned_message(thread_id, message_id)`, `set_pinned_document(thread_id, file_hash)`, and `get_message_by_id(message_id)`.
    * Exposes `set_active_rag_doc(thread_id, file_hash)` and `get_active_rag_doc(thread_id)`: provides sticky thread mounting so documents discovered via tools or uploaded persist cross-turn context.
  * **Document DB, Index Status & Library Search**:
    * Manages `documents` table with schema migration supporting `file_hash` (indexed `idx_documents_file_hash`), `approx_tokens`, `original_filename`, `is_indexed`, `doc_map`, `excerpt`, `parser_tier`, and `summary`.
    * Exposes `get_document_by_hash()` for deduplication lookups, `save_document()` for metadata registration, `get_document_by_location()` for excerpt retrieval, and `update_document_summary(file_hash, summary)`.
    * Exposes `update_document_index_status(file_hash, is_indexed, doc_map)` to track Parent-Child RAG indexing readiness.
    * Exposes `search_library_documents(query, limit)` and `resolve_document_hash(query)` for fuzzy lookup and resolution across all historical documents in the workspace library.
  * Persists persona JSON definitions and thread-level state (freezing/thawing summaries and scratchpad notes).
* **Calls:**
  * Python standard `sqlite3` library.
* **Called By:**
  * `state_manager.py`, `api.py`, `prompt_builder.py`, `doc_rag_engine.py`, `tools/file_ops.py`.

---

### 13. `backend/model_registry.py` & `backend/models.json`
* **Role:** Single source of truth for model specifications, group fallbacks, token limits, and provider API keys.
* **Responsibilities:**
  * Reads configuration from `models.json` (local KoboldCPP `gemma-4-12b-qat` port 5001 [legacy alias `OnDuty`, `chat_template_file: "gemma4_prefix_stable.jinja"`, `batchsize: 1024`, slot #2 in `for_api()`], `Ternary-Bonsai-2.5` port 5004 [`Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf`, `thinking_level: "medium"`, `chat_template_file: "bonsai_prefix_stable.jinja"`, `usemtp: true`, `draft_max: 2`, `quantkv: "q8_0"`, `--noshift`, `rag_budget_tokens: 800`, placed at slot #3 right after `gemma-4-12b-qat` in `for_api()`], and internal `Embedder` [`harrier-oss-v1-0.6b.Q8_0.gguf`, `gpulayers: 0`]; cloud groups `gemini_flash` $\rightarrow$ `gemini-3.8-flash`, `gemma_cloud`, `summariser` $\rightarrow$ `gemini-3.5-flash-lite`, `openai/gpt-oss-120b`; plus Groq & NVIDIA NIM entries).
  * Exposes typed helper methods: `default_chat_model()`, `default_cheap_model()`, `resolve_model_id()`, `provider_for()`, `max_output_tokens()`, `max_context_tokens()`, `rag_budget()`, `attachment_max_tokens()`, `rpm_limit()`, `tpm_limit()`, `is_multimodal()`, `supports_thinking()`, `routable_models()`, `model_groups()`, and KoboldCPP template/flag helpers (`jinja`, `jinja_tools`, `jinjathink`, `swapadding`, `quantkv`, `thinking_level`, `chat_template_kwargs`, `chat_template_file`, `extra_flags`).
  * Resolves provider API keys dynamically from `.env`.
* **Called By:**
  * Almost all backend components (`api.py`, `context_engine.py`, `model_router.py`, `dispatch_manager.py`, `context_trimmer.py`, `prompt_builder.py`, `llm_transport.py`, `stream_processor.py`, `memory_engine.py`, `kobold_manager.py`, `thinking_manager.py`).

---

### 14. `backend/thinking_manager.py`
* **Role:** Centralized reasoning and thinking configuration manager.
* **Responsibilities:**
  * Applies model-specific reasoning payloads and sampling parameters dynamically:
    * Google Gemini: `thinkingConfig` (`thinking_level="MINIMAL"` / `"HIGH"`).
    * Groq Cloud: `reasoning_effort` (`"default"` / `"none"`).
    * KoboldCPP: `chat_template_kwargs` (`enable_thinking`, `preserve_thinking`) and `<|think|>` handling. For local Qwen 3.8 models, injects `reasoning_effort` from `models.json` (`thinking_level`, defaulting to `"low"`) alongside HuggingFace-recommended Thinking sampling (`temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `presence_penalty=0.0`, `repetition_penalty=1.0`) when enabled, or Instruct sampling (`temperature=0.7`, `top_p=0.80`, `top_k=20`, `min_p=0.0`, `presence_penalty=1.5`, `repetition_penalty=1.0`, `reasoning_effort="none"`) when disabled.
  * Protects against API errors by verifying `supports_thinking` before injecting parameters.
* **Called By:**
  * `llm_transport.py`.

---

### 15. Tools Subsystem (`tools/`)
* **Role:** Tool registry, schema generator, Gemma 4 native pipe-syntax parser, file operations, web search/extraction pack, and human-in-the-loop safety confirmation gate.
* **Reference:** Please refer to the dedicated [**`## 5. Tools Implementation`**](#5-tools-implementation) section at the bottom of this document for comprehensive documentation covering `tools/tool_registry.py`, `tools/file_ops.py`, `tools/web_ops.py`, `tools/safety_gate.py`, and `tools/api.py`.

---

### 16. `backend/document_engine.py`
* **Role:** Unified multi-tier document conversion, content-based deduplication, excerpt extraction, and RAG delegation facade.
* **Responsibilities:**
  * **Content-Based Deduplication (SHA-256)**:
    * Computes SHA-256 hash of raw incoming document bytes (`compute_sha256`).
    * Bypasses conversion pipelines entirely on cache hits, reusing persisted markdown files and returning cached token counts in `< 4ms`.
  * **Stage 0 Fast PDF Probe (`< 5ms`)**:
    * Rapid heuristic evaluation using `pymupdf` to measure page count, character density, vector line drawings, and table structures (`probe_pdf`).
  * **4-Tier Conversion Pipeline**:
    * **Tier 1 — Fast Default (`pymupdf4llm`)**: Millisecond-scale per-page processing converting standard linear text PDFs directly into clean markdown. Patched via `pymupdf4llm.helpers.document_layout.text_to_md` to format each visual line individually, preserving poetry line breaks and stanzas and eliminating the cross-line hyphen deletion bug that previously fused words (e.g. `feathersA`).
    * **Tier 2 — Table Specialist (`pdfplumber`)**: Intercepts documents with complex tables, extracting rows and columns into clean GitHub-Flavored Markdown tables (`| col1 | col2 |`) to prevent structural collapse.
    * **Tier 3 — Privacy-Local Heavyweight (`docling`)**: Fully local, CPU-only layout detection engine. Natively processes PDF, DOCX, PPTX, and XLSX files. Guarded by `self._docling_semaphore = threading.Semaphore(1)` (with `OMP_NUM_THREADS=4` and `TOKENIZERS_PARALLELISM=false` defaults) to serialize memory-heavy conversions, with automatic retry on transient failures.
    * **Tier 4 — Cloud Fallback (`llama_cloud`)**: High-accuracy cloud parsing using LlamaCloud SDK configured with `tier="cost_effective"` (Auto Mode / Cost Optimizer per page). Gated strictly behind `privacy_mode=False` and `LLAMA_CLOUD_API_KEY`.
  * **Markdown Cleaning & Poetry Preservation**:
    * Static utility `clean_extracted_markdown`: Strips standalone page numbers (`r'(?m)^\s*(?:Page\s+)?\d{1,4}\s*$'`), repairs fused lowercase-to-uppercase word collisions (`[a-z,\.;!\?\—][A-Z]`), and normalizes excessive blank lines.
  * **Guaranteed Cascading Fallbacks**:
    * Cascade order: `Tier 4` $\rightarrow$ `Tier 3` $\rightarrow$ `Tier 2` $\rightarrow$ `Tier 1` $\rightarrow$ `Raw Text Extraction`. Ensures no document upload ever crashes or fails completely.
  * **Excerpt Extraction & RAG Delegation**:
    * `extract_excerpt()` pulls the first ~500–1000 characters (~200 tokens) of readable text, skipping blank lines and image markdown, for narrow topic-level vector search.
    * Seamlessly delegates `index_document`, `search_document`, and `ensure_indexed` directly to `doc_rag_engine.py`.
* **Calls:**
  * `pymupdf`, `pymupdf4llm`, `pdfplumber`, `docling`, `llama_cloud`.
  * `doc_rag_engine.py`: Forwards indexing and hybrid search calls.
  * `dispatch_manager.py` (accurate token counting).
* **Called By:**
  * `api.py` (`/api/v1/attachments/upload_file`), `prompt_builder.py` (excerpt extraction fallback), `tools/file_ops.py`.

---

### 17. `backend/doc_rag_engine.py`
* **Role:** Dedicated Parent-Child RAG pipeline, isolated document storage, and hybrid keyword-vector retrieval engine.
* **Responsibilities:**
  * **Isolated Document Storage (`database/doc_index.db` + `database/doc_vectors/`)**:
    * **Relational & BM25 Ledger (`database/doc_index.db`)**: Independent SQLite database separate from `osia_ledger.db` containing:
      * `parent_chunks`: Full document sections or individual poems up to ~1,500 tokens (`parent_id`, `file_hash`, `section_index`, `breadcrumb`, `heading`, `content`, `token_count`).
      * `child_chunks`: Granular units (150–250 tokens) containing structural breadcrumbs directly prepended to each chunk (`[Book > Part > Title]\n...`).
      * `child_chunks_fts`: SQLite FTS5 virtual table for sub-millisecond BM25 keyword scoring (`bm25(child_chunks_fts, 0.0, 0.0, 0.0, 2.0, 1.5)`) using sanitized queries to guard against punctuation/syntax errors and SQL injection.
    * **Dedicated Vector Store (`database/doc_vectors/`)**: Isolated ChromaDB collection `doc_child_chunks` holding `1024`-dim child embeddings generated in-process via `memory_engine` (`harrier-oss-v1-0.6b.Q8_0.gguf` GGUF embedder), pre-filtered strictly by `file_hash`.
  * **Fast Heuristic Splitting & Pipelined Indexing (`index_document`)**:
    * **Zero-Overhead Token Estimator**: `count_tokens()` uses pure-Python heuristics (`max(1, int(len(text.split()) * 1.35), len(text) // 4)`) instead of calling HF BPE tokenizers per line, keeping chunk splitting under ~10ms.
    * **Overlapped SQLite + Embedding Pipeline**: Splits chunks outside the per-hash lock, inserts `parent_chunks`, `child_chunks`, and `child_chunks_fts` in bulk via `cursor.executemany()` on a background `ThreadPoolExecutor(max_workers=2)` thread concurrently while embedding runs, and emits stage timing telemetry (`[DocRAG Perf] Split | SQLite | Embed | Chroma`).
    * **Shared Singleton Binding (`bind_runtime`)**: Receives `state.memory` and `state.db` from `state_manager.py` so indexing and retrieval reuse the preloaded in-process GGUF embedder.
  * **Structure-Aware Parent-Child Indexer**:
    * **Full H1–H6 ATX Heading Hierarchy**: Walks clean markdown using `r"^(#{1,6})\s+(.+)$"` regex, tracking up to 6 heading levels and stripping markdown bold/italics from heading titles to produce clean breadcrumbs.
    * **Zero Cross-Heading Coalescing**: Headings with 0 body lines update breadcrumb hierarchy without emitting empty sections. Non-empty sibling leaf sections (such as short poems or subsections) are never merged into adjacent sections, preserving each as its own isolated Parent Chunk (up to 1,500 tokens).
    * **Contextual Child Chunker**: Sub-splits parent chunks into 150–250 token child chunks, keeping whole stanzas (`\n\n`) intact up to 300 tokens without cross-stanza overlap pollution.
    * **Table of Contents (`doc_map`)**: Compiles a compact structural summary ($\le 120$ tokens, e.g. `§1 Intro | §2 Design | ...`) saved directly to `osia_ledger.db`.
  * **Hybrid Search, RRF & Optional ONNX Cross-Encoder Reranking (`search`)**:
    * Executes dual searches (`fetch_k = max(PRE_RRF_LANE_TOP_K, top_k)`, `PRE_RRF_LANE_TOP_K = 50`) against stopword-filtered FTS5 BM25 (`_FTS_STOPWORDS` in `sanitize_fts_query()`) and ChromaDB cosine vectors (supporting both single-document `file_hash` filtering and explicit corpus-wide `file_hash="*"` benchmark mode).
    * Fuses candidate ranks via weighted Reciprocal Rank Fusion ($k=60$, `DEFAULT_DENSE_WEIGHT = 0.55`, `DEFAULT_FTS_WEIGHT = 0.45`) with multi-hit parent boosting.
    * **A/B Cross-Encoder Rerank (`ENABLE_DOC_RERANKER = True`, `RERANK_CANDIDATE_CHILDREN = 12`)**: When enabled (and not overridden by `use_reranker=False` / `rerank_top_n`), scores the top child chunks against the query via `onnx_reranker.get_doc_reranker()`, promotes parents via **post-rerank MaxP** (`max(child_rerank_score)` per parent), and falls back cleanly to pure RRF on error.
    * Hydrates top-ranked child hits back to full Parent Chunks with deduplication, tracking the highest-scoring `matched_passage` child per parent (for match-centered context windowing in `search_document`), `vector_hit_count` in `RetrievalResult`, and fitting within the 3,500-token `search_document` projection budget.
    * **Relevance Gate**: Gates `is_relevant` on `max_rerank_score >= RERANK_RELEVANCE_THRESHOLD` (`0.25`) when `reranked` is `True`, or `(max_vec_sim >= 0.42 or fts_hit_count >= 1)` under pure RRF.
  * **Thread Safety, Atomic Rollback & Lazy Default Singleton**:
    * Uses `threading.RLock()` (`self._lock`) plus per-hash indexing locks (`_indexing_locks`), keeps `get_document_map()` outside `self._lock` in `_get_cached_index()`, and rolls back SQLite chunk inserts if embedding or ChromaDB `upsert()` fails so vectorless documents are never marked indexed.
    * Exposes `get_doc_rag_engine()` and `_LazyDocRAGEngineProxy` as `doc_rag_engine` to avoid import-time disk/DB creation.
* **Calls:**
  * `memory_engine.py`: In-process ONNX embedding calls (`_embed_batch`).
  * `onnx_reranker.py`: `get_doc_reranker()` for optional child-chunk reranking.
  * `db_manager.py`: Updating document index status and doc maps in `osia_ledger.db`.
* **Called By:**
  * `document_engine.py` (facade delegation), `api.py` (upload pre-indexing), `prompt_builder.py` (turn retrieval), `tools/file_ops.py` (`search_document`), `state_manager.py` (`bind_runtime`).

---

### 18. `backend/onnx_reranker.py`
* **Role:** Pure CPU `onnxruntime` + `tokenizers` + `numpy` cross-encoder reranker for Document RAG (`DocRAGEngine.search` and `search_document`).
* **Responsibilities:**
  * Lazily loads `Alibaba-NLP/gte-reranker-modernbert-base` (`onnx/model_int8.onnx` + `tokenizer.json`, cached via `hf_hub_download`) on first `score()` / `score_pairs()` call without importing `torch` or `transformers`.
  * Overrides the model tokenizer's default `8000`-token fixed padding (`tokenizer.no_padding()`) and enforces `RERANK_MAX_TOKENS = 512` (`strategy="only_second"`) with length-sorted dynamic mini-batches (`RERANK_BATCH_SIZE = 4`), `RERANK_INTRA_OP_THREADS = 4`, and numerically stable sigmoid scoring (`[0, 1]`).
  * Automatically unloads the ONNX session and triggers `gc.collect()` after `RERANK_IDLE_UNLOAD_SECONDS = 600.0` (10 min idle) to reclaim ~350–440 MiB RAM, reloading transparently on the next DocRAG query.
* **Called By:** `doc_rag_engine.py` (`get_doc_reranker`).

---

## 3. Frontend Files (`flutter_ui/` directory)

### 1. `flutter_ui/lib/main.dart`
* **Role:** Application entry point and desktop process supervisor.
* **Responsibilities:**
  * Bootstraps Flutter desktop app and initializes global providers (`MultiProvider`).
  * Automatically spawns the Python backend (`api.py`) on desktop launch (PID tracking) and terminates it cleanly on exit.

---

### 2. `flutter_ui/lib/providers/chat_provider.dart`
* **Role:** Central state management (`ChangeNotifier`) for UI interaction, threads, attachments, pinning, and streaming.
* **Responsibilities:**
  * **Privacy Mode & Document Staging**:
    * Tracks `_privacyMode` (defaults to `true` to guarantee local-first execution), exposes `privacyMode` and `togglePrivacyMode()`, and passes the flag to `api_service.dart` during document uploads.
  * **Thread Pinning State Management**:
    * Tracks active pins per thread: `pinnedMessageId` (int?) and `pinnedDocHash` (String?).
    * `fetchThreadPins(threadId)`: Synchronizes pinned message and document from backend.
    * `togglePinMessage(messageId)`: Pins or unpins message with instantaneous UI update and error reversion.
    * `togglePinDocument(fileHash)`: Pins or unpins document with 5k token bounding check and snackbar notifications on limit violations.
  * **Cumulative Context Calculator**:
    * Tracks `_cumulativeContextTokens`, `_previousTurnModelId`, and `_currentTurnModelId`.
    * Accumulates prompt and response tokens across successive turns on the same model.
    * Automatically resets and refreshes the context counter whenever the routed model changes (e.g. from `gemma-4-12b-qat` to `Gemini Flash`) or when the user manually switches models in the dropdown.
  * **Staged Attachment Management & 3-Tier Routing**:
    * Holds staged attachments (`StagedAttachment`), tracking file paths, extensions, approx token counts, upload progress (`isUploading`), indexing status (`isIndexing`, `isIndexed`), base64 previews, and tier categorization (`small`, `medium`, `large`).
    * **Interactive RAG Mode Toggle**: Exposes `toggleRagMode(index)` for Medium documents ($2,501 - 16,000$ tokens), defaulting to RAG for local `gemma-4-12b-qat` and Verbatim for cloud models. Automatically forces `useRagMode = true` for Large documents ($> 16,000$ tokens).
    * **Send Gate Enforcement**: Exposes `canSendMessage`, strictly disabling the send button while attachments are uploading or undergoing background/synchronous Parent-Child indexing.
    * Coordinates image cropping dialog and updates cropped files in place.
  * **Real-Time Streaming & Metadata**:
    * Listens to SSE event stream, handling `model_selected`, `token_usage`, `chunk`, `reset` (stream fallback reset), `tool_call` (`executing`, `completed`, `denied`), `sources`, `confirm`, and `done`.
    * Stores per-call tool nodes (no name deduplication so repeated tool invocations render as distinct chain nodes) in `ChatMessage.metadata['tool_calls']`, and stores web citation links (from `sources` and `done['sources']`) in `ChatMessage.metadata['sources']`.
    * Captures pending destructive tool requests in `ChatMessage.metadata['pending_confirmations']` and updates status to `Awaiting confirmation...`.
    * Provides `respondToToolConfirmation(ChatMessage msg, String taskId, bool approve)` to update confirmation entry status (`approved` or `denied`) and dispatch `_api.confirmTool(taskId, action)` to resume backend tool execution.
    * Uses unified `_splitThink()` parser for `<think>` / `<|channel>thought` blocks and auto-closes open thought blocks when `tool_call` arrives.
    * Exposes `searchThreads(query)` and `_bumpActiveThreadToTop()` for live sidebar recency.
    * Throttles UI rebuilds (`_notifyThrottled()`, 50ms) to maintain smooth 60fps performance during high-throughput token streaming.

---

### 3. `flutter_ui/lib/services/api_service.dart`
* **Role:** HTTP client abstraction for communicating with `api.py`.
* **Responsibilities:**
  * Streams chat generations via `sendMessageStream` using `http.Client`.
  * Uploads images (`uploadAttachment`) and documents (`uploadDocument(file, threadId, {privacyMode})`).
  * **Unbounded Document Upload Lifetime**: `uploadDocument` operates without artificial client-side timeouts (removed the former 45-second `TimeoutException`), allowing large documents and books to complete multi-tier conversion and Parent-Child RAG indexing without premature aborts.
  * Validates prospective token loads (`validateAttachment`).
  * Thread Pinning APIs: `getThreadPins(threadId)`, `pinMessage(threadId, messageId)`, `pinDocument(threadId, fileHash)`.
  * Destructive Tool Confirmation API: `confirmTool(taskId, action)` (`POST /api/v1/tools/confirm`) to submit user approval (`approve`) or denial (`deny`) for pending operations.
  * Performs thread CRUD operations, persona swapping, model retrieval, and manual model shutdown (`stopModel`).

---

### 4. `flutter_ui/lib/screens/chat_screen.dart`
* **Role:** Main responsive desktop layout scaffold.
* **Responsibilities:**
  * Assembles `ThreadSidebar` (collapsible left drawer), `TopBar` (model/persona controls, context counter), message scroll list, and `MessageInput` bar.
  * Triggers `fetchThreadPins` on thread selection.

---

### 5. `flutter_ui/lib/screens/widgets/`
* **`chat_bubble.dart`** (+ **`tool_chain.dart`**):
  * Renders message bubbles with high-contrast obsidian + electric-cyan palette (`osia_theme.dart`), `Source Serif 4` prose (`OsiaText.serif`), `DM Sans` UI, `JetBrains Mono` code (`OsiaText.mono`), and inline LaTeX (`_LatexInlineSyntax` + `_LatexElementBuilder` supporting `$...$`, `$$...$$`, `\(...\)`, `\[...\]`).
  * Expandable collapsible reasoning container (`Thinking Process`).
  * **Document Attachment Cards & Pinning**:
    * Displays document name, extension badge, and approx token count.
    * Features a **45° slanted pin icon** in the top-right corner with a hover tooltip explaining context pinning. Clicking toggles document pinning.
    * In-dialog text reader for viewing full parsed markdown.
  * **Discord-Style Message Context Menu**:
    * Right-clicking any message bubble opens a desktop context menu offering "Pin to Context" / "Unpin from Context" and "Copy Message".
  * **Tool Execution Chains, Web Source Citations & Confirmation Cards**:
    * `ToolChain(calls: toolCalls)` (`tool_chain.dart`): Renders linear dotted-arrow chains (`● tool ··· ▸ ● tool`) with animated per-call nodes.
    * `_buildSourcesSection(sources)` & `_openExternalUrl(url)`: Renders numbered clickable domain pills (`1. wikipedia`, `2. nvidia.com`, etc.) below AI responses whenever `web_search` or `fetch_url` returns URLs; opens clicked source pills and Markdown links (`onTapLink` on `MarkdownBody`) directly in the OS web browser (`xdg-open` on Linux, `open` on macOS, `cmd /c start` on Windows).
    * `_buildConfirmationCards(context, provider, msg, confirmations)`: Renders inline interactive confirmation cards for destructive tool operations (e.g. `delete_file`, `move_file`, `rename_file`, `run_shell`), showing formatted action preview and providing **Approve** and **Deny** buttons wired directly to `provider.respondToToolConfirmation()`.
  * **Visible Memory Badge**:
    * Renders a glowing accent badge `[ 📌 PINNED TO CONTEXT ]` above pinned messages.
* **`message_input.dart`**:
  * Multiline text input with `Ctrl+Enter` to send, `Enter` for newline, and `Ctrl+V` Linux clipboard image paste (`wl-paste` / `xclip`). Send button is automatically disabled whenever attachments are actively uploading or indexing.
  * **Attachment Preview Bar & 3-Tier Routing Chips**:
    * **Image Attachments**: Thumbnail preview with crop button and fixed `~560 tok` badge.
    * **Small Documents ($\le 2,500$ tokens)**: Standard attachment chip with `.EXT` badge and token count (`~1.2k tok`).
    * **Medium Documents ($2,501 - 16,000$ tokens)**: Interactive segmented control chip allowing one-click toggle between `[ Verbatim | RAG ]`. In RAG mode, the prompt token count is capped at the ~2,000 token retrieval budget.
    * **Large Documents ($> 16,000$ tokens)**: Displays an accent-colored `[ ⚡ RAG INDEXED ]` badge showing the effective ~2,000 token RAG budget instead of the raw file size.
    * **Upload & Indexing Progress**: Shows live spinner while `isUploading` or `isIndexing` is active.
  * **Privacy Mode Toggle Bar**:
    * Appears automatically below staged documents.
    * Displays a local-first shield icon, a styled switch (defaults to ON), and an info ("i") icon opening an explanation dialog: *"When ON, documents are strictly processed locally on your machine... When OFF, complex documents may securely fall back to cloud parsing (LlamaParse)."*
  * Think mode toggle button.
* **`top_bar.dart`**:
  * Displays persona dropdown, model selector dropdown (including `auto` mode), running model stop button, and live cumulative context indicator (`${provider.lastTokenUsage['total_tokens']} ctx`).
* **`thread_sidebar.dart`**:
  * Responsive left panel (<800px overlay drawer with dimmed scrim; >=800px animated push), OSIA Titanium logo (`assets/osia_logo.png`), empty dashboard spacer, `New chat` button, debounced recent-message content search (`/api/v1/threads/search`), date filter pills (`All`, `Today`, `Yesterday`, `7d`, `Older`), recency-ordered threads (`lastActiveAt`), and inline rename/deletion controls.

### 6. Native Linux Desktop Packaging (`launch_osia.sh`, `OSIA.desktop`, `release/`)
* **Compiled Flutter UI (`release/osia_flutter`)**: Standalone Linux release bundle built via `flutter build linux --release` (replacing debug-mode `flutter run` overhead).
* **Launcher & Lifecycle (`launch_osia.sh` / `OSIA.desktop`)**:
  * Starts `backend/api.py` directly using `PYTHONUNBUFFERED=1` and the workspace `../venv/bin/python` (so edits to `osia v0/backend/*.py`, `database/`, and `koboldcpp/` take effect immediately without recompiling Python).
  * Polls `/api/v1/health` before launching `release/osia_flutter`, logs backend output to `backend/osia_backend.log`, and triggers `POST /api/v1/shutdown` on window exit to cleanly terminate the backend and any running KoboldCPP processes.

---

## 4. Complete Call Flow Matrix

| Step | Caller | Target File | Action / Function Called | Purpose |
| :---: | :--- | :--- | :--- | :--- |
| **1** | **`main.dart`** | `api.py` | `Process.start("python", ["api.py"])` | Starts backend daemon on app launch |
| **2** | **`message_input.dart`** | `chat_provider.dart` | `provider.addStagedAttachments([file])` | Stages document/image with token estimation |
| **3** | **`chat_provider.dart`** | `api_service.dart` | `api.uploadDocument(file, threadId, privacyMode)` | Dispatches file upload with privacy toggle |
| **4** | **`api_service.dart`** | `api.py` | `POST /api/v1/attachments/upload_file` | Transmits multipart file and privacy flag |
| **5** | **`api.py`** | `document_engine.py` | `document_engine.compute_sha256(bytes)` | **Computes SHA-256 byte hash for deduplication** |
| **6** | **`api.py`** | `db_manager.py` | `db.get_document_by_hash(hash)` | **Checks for cache hit (reusing cached file in <4ms)** |
| **7** | **`api.py`** | `document_engine.py` | `document_engine.process_document(...)` | Runs 4-tier conversion cascade (miss path) |
| **8** | **`api.py`** | `db_manager.py` | `db.save_document(...)` | Registers hash, excerpt, tokens & tier in SQLite |
| **9** | **`message_input.dart`** | `chat_provider.dart` | `provider.sendMessage(text, thinking)` | Dispatches user prompt & staged attachments |
| **10** | **`chat_provider.dart`** | `api_service.dart` | `api.sendMessageStream(...)` | Initiates HTTP POST SSE stream |
| **11** | **`api_service.dart`** | `api.py` | `POST /api/v1/chat/stream` | Transmits request payload over local network |
| **12** | **`api.py`** | `context_engine.py` | `engine.chat_stream(msg, model, thinking, images)` | Begins conversational orchestrator facade |
| **13** | **`context_engine.py`** | `model_router.py` | `model_router.route(msg, images, tokens, att_tokens)` | Categorizes prompt type & selects optimal model |
| **14** | **`context_engine.py`** | `dispatch_manager.py` | `dispatch.filter_viable_chain(primary, fallbacks)` | Verifies TPM limit headroom & cooldowns |
| **15** | **`context_engine.py`** | `kobold_manager.py` | `kobold_manager.start_model_async(target_model)` | **Starts parallel background pre-warm of local model** |
| **16** | **`context_engine.py`** | `api.py` | SSE `yield {"type": "model_selected", ...}` | Notifies UI of routed model and prompt type |
| **17** | **`context_engine.py`** | `context_trimmer.py` | `trimmer.trim_rag_for_attachments(...)` | Calculates dynamic RAG budget accounting for attachments, active 3-turn docs & pinned docs |
| **18** | **`context_engine.py`** | `prompt_builder.py` | `PromptBuilder.prepare_context(...)` | Assembles prefix-invariant prompt for KoboldCPP KV cache reuse |
| **19** | **`prompt_builder.py`** | `db_manager.py` | `db.get_thread_pins(thread_id)` | Fetches pinned message and pinned document hash |
| **20** | **`prompt_builder.py`** | Context Assembly | Injects `<pinned_context>` | Formats pinned message/doc (< 5k tokens) at prompt top |
| **21** | **`prompt_builder.py`** | Memory Window | Evaluates 3-turn verbatim retention & eviction | Injects active doc markdown (turns 1-3) or evicts on new doc > 500 tok |
| **22** | **`prompt_builder.py`** | `dispatch_manager.py` | `dispatch.summarize_document(...)` *(turn 4+)* | Summarizes expired doc into 400-600 tok and writes to `documents.summary` |
| **23** | **`prompt_builder.py`** | Context Assembly | Injects `<previous_document_summary>` | Supplies condensed summary of previous document with filename |
| **24** | **`prompt_builder.py`** | `db_manager.py` | `db.get_document_by_location(url)` | **Pulls document excerpt (~200 tokens)** |
| **25** | **`prompt_builder.py`** | `memory_engine.py` | `memory.retrieve_packed_context(rag_query)` | **Runs Bounded Asymptotic RFM + MMR search across `conversation_memory` & SQLite** |
| **26** | **`prompt_builder.py`** | `dispatch_manager.py` | `dispatch.call_cheap_model(...)` *(bg thread)* | Generates rolling summary slice if threshold met |
| **27** | **`context_engine.py`** | `api.py` | SSE `yield {"type": "token_usage", ...}` | Sends prompt & attachment token counts to UI |
| **28** | **`context_engine.py`** | `stream_processor.py` | `StreamProcessor.process_stream(...)` | Initiates buffered stream interception |
| **29** | **`stream_processor.py`** | `llm_transport.py` | `transport.call_stream(...)` | Calls multi-provider network stream |
| **30** | **`llm_transport.py`** | `kobold_manager.py` | `await asyncio.to_thread(ensure_model_running)` | Queues payload until pre-warming completes |
| **31** | **`llm_transport.py`** | **KoboldCPP / Gemini / Groq** | Native provider streaming | Streams tokens back chunk-by-chunk |
| **32** | **`stream_processor.py` / `llm_transport.py`** | `context_engine.py` | `yield {"type": "tool_call_request", ...}` | Emits tool calls (or consolidated buffered tool calls) |
| **33** | **`context_engine.py`** | `tools/tool_registry.py` | `tool_registry.validate_and_coerce_call(name, args)` | Resolves aliases (`rename_file` $\rightarrow$ `move_file`), coerces params, expands `~`, and validates Pydantic BEFORE gating |
| **34** | **`context_engine.py`** | `tools/safety_gate.py` | `safety_gate.create_pending_confirmation(...)` *(if destructive & valid)* | Registers task and yields SSE `confirm` event with formatted preview |
| **35** | **`chat_bubble.dart`** | `api_service.dart` | `api.confirmTool(taskId, "approve")` *(if destructive)* | User clicks inline Approve button, dispatching `POST /api/v1/tools/confirm` |
| **36** | **`context_engine.py`** | `tools/tool_registry.py` | `asyncio.gather` (safe) / `execute_validated_tool` (destructive) | Runs safe calls concurrently, executes approved destructive calls, and projects output via `project_tool_output()` |
| **37** | **`tools/tool_registry.py`** | `tools/file_ops.py` & `tools/web_ops.py` | `file_ops.<func>` / `web_ops.<func>` | Executes filesystem, metadata, batch, shell, temporal `memory_query`, RAG, or 3/4-tier web search/fetch tool |
| **38** | **`tools/file_ops.py` & `tools/web_ops.py`** | `backend/document_engine.py` | `compute_sha256()` / `process_document()` | **Multi-format parsing**: SHA-256 cached `read_file` ($> 16\text{k}$ Auto-RAG), PIL thumbnailing, or PDF URL extraction via `web_ops.fetch_url` |
| **39** | **`context_engine.py`** | `api.py` / Prompt Injection | SSE `sources` + Multimodal Injection | Emits deduplicated web `sources` SSE chunks, strips `sources`/`image_base64` via `project_tool_output()`, and appends multimodal `image_url` messages |
| **40** | **`context_engine.py`** | `llm_transport.py` | Next Turn Generation Loop *(up to 25 tool iterations)* | Re-submits history with projected tool responses (`force_text_only` on duplicates/final pass) until final answer |
| **41** | **`stream_processor.py`** | `state_manager.py` | `state.save_interaction(...)` | Stores finalized turn & scratchpad |
| **42** | **`state_manager.py`** | `db_manager.py` | `db.save_chat_rows(...)` | Stores finalized turn in SQLite `osia_ledger.db` |
| **43** | **`state_manager.py`** | `memory_engine.py` | `memory.save_to_vector_db(...)` *(bg thread)* | Sanitizes (`clean_pair_for_storage`), classifies into 4 domains, and stores in unified `"conversation_memory"` |
| **44** | **`stream_processor.py`** | `api.py` | SSE `yield {"type": "done", ...}` | Yields done chunk with token usage metadata & finalized `sources` |
| **45** | **`api.py`** | `api_service.dart` | SSE `data: {"type": "done", ...}` | Delivers `sources` & `done` events to frontend |
| **46** | **`chat_provider.dart`** | `top_bar.dart` & `chat_bubble.dart` | `notifyListeners()` | **Updates TopBar context count & renders clickable browser source pills** |

---

## 5. Tools Implementation

### 5.1 Tools Subsystem Architecture

The OSIA tools subsystem provides native operating system interaction, cross-partition file discovery, multi-format document reading, live web search & webpage/PDF extraction with SSRF defense, shell command execution, and human-in-the-loop safety gates. It is integrated directly into the `context_engine.py` orchestrator and the Flutter frontend.

```mermaid
graph TD
    subgraph Frontend_Interaction ["Frontend UI Interaction"]
        UI_Bubble["chat_bubble.dart<br/>(Tool Pills, Source Pills & Confirmation Cards)"]
        UI_Provider["chat_provider.dart<br/>(respondToToolConfirmation & SSE sources)"]
        UI_Service["api_service.dart<br/>(confirmTool POST)"]
        UI_Bubble --> UI_Provider
        UI_Provider --> UI_Service
    end

    subgraph API_and_Engine ["API & Context Engine Facade"]
        API_Tools["tools/api.py<br/>(/confirm & /pending)"]
        CtxEngine["context_engine.py<br/>(MAX_TOOL_ITERATIONS = 26 + Sources SSE)"]
        StreamProc["stream_processor.py<br/>(28-Char Buffer & Tag Suppression)"]
        LLMTrans["llm_transport.py<br/>(Streaming Delta Buffering)"]
        UI_Service --> API_Tools
        CtxEngine --> StreamProc
        StreamProc --> LLMTrans
    end

    subgraph Tool_Registry_Subsystem ["Tool Registry & Safety Gate"]
        Registry["tools/tool_registry.py<br/>(Domain Packs, Slim Schemas, Coercion & Projection)"]
        SafetyGate["tools/safety_gate.py<br/>(Async/Sync Confirmation Events)"]
        API_Tools --> SafetyGate
        CtxEngine --> Registry
        CtxEngine --> SafetyGate
    end

    subgraph Tool_Execution ["Execution Layer: Modular Tools, File Ops, Web Pack, Batch & Metadata"]
        FileOps["tools/file_ops.py<br/>(Slim Facade & Registration for Modular /tools/*)"]
        WebOps["tools/web_ops.py<br/>(web_search, fetch_url, _web_cache & SSRF Guard)"]
        GlobalSearch["Global Cross-Partition Search<br/>(/proc/mounts + st_dev Dedup)"]
        DocEngine["document_engine.py<br/>(SHA-256 Cache & 4-Tier Ingestion)"]
        PIL_Engine["PIL Image Processor<br/>(1024x1024 Thumbnail & Base64)"]
        WebAPIs["Tavily / ddgs / DDG HTML / Jina / BS4"]
        Registry --> FileOps
        Registry --> WebOps
        FileOps --> GlobalSearch
        FileOps --> DocEngine
        FileOps --> PIL_Engine
        WebOps --> DocEngine
        WebOps --> WebAPIs
    end

    subgraph Storage_and_Cache ["Persistence & Database"]
        DB_Ledger[("database/osia_ledger.db<br/>(documents & chat_history)")]
        Disk_Attach["database/attachments/<br/>(img_*.jpg & documents/doc_*.md)"]
        ChromaMem[("ChromaDB: conversation_memory")]
        DocEngine --> DB_Ledger
        DocEngine --> Disk_Attach
        PIL_Engine --> Disk_Attach
        FileOps -- "memory_query" --> ChromaMem
        FileOps -- "memory_query" --> DB_Ledger
    end
```

---

### 5.2 `tools/tool_registry.py` — Tool Gateway, Domain Packs, Slim Schemas & Gemma 4 Parser

The `ToolRegistry` singleton coordinates domain-pack scoped routing, slim JSON schema caching, pre-validation argument coercion, balanced-brace Gemma 4 parsing, and output projection (and registers `get_time` under the standalone `"time"` domain so it stays excluded from `"core"`, since `<current_time_ist>` is already injected every turn by `prompt_builder.py`).

#### Core Gateway & Domain-Pack Routing Capabilities
* **Domain-Pack Scoped Routing (`resolve_active_tool_packs` / `get_tools_for_packs`)**:
  * Organizes registered tools along `CANONICAL_PACK_ORDER = ["core", "web", "doc_rag", "fs_read", "grep", "fs_write", "shell"]`.
  * **`core` Always Loaded**: `"core"` (`search_tools`, `memory_query`, `web_search`, `eval_math`, `music_control`, `music_library`) always loads when the active persona enables tools—never regex-gated—so the model can discover and activate any non-core tool schema on demand via `search_tools`, and indirect web lookups, math/unit/date evaluations, local music playback/library control, and temporal memory queries never miss schema injection. `get_time` (`domain="time"`) is omitted from `"core"` and excluded from default personas.
  * **Dynamic Regex + Sticky Packs**: `web` (`fetch_url`), `doc_rag`, `fs_read`, `grep` (`grep_files`), `fs_write`, and `shell` (strictly gated on explicit `run_shell`/`run command`/`execute`/`shell script` keywords) are dynamically routed by prompt intent, file/URL patterns, or 12-turn `sticky_packs` (`STICKY_TOOL_PACK_TTL = 12`) from `state_manager.py` (omitting literary false positives such as bare "book", "poem", "chapter", "stanza", or "drive").
* **Slim Schema Compiler & Token Accounting (`compile_slim_schema` / `estimate_schemas_tokens`)**:
  * Compiled once at tool registration time: recursively strips `"title"`, removes `"default": null`, collapses Pydantic v2 nullable `anyOf: [{"type": X}, {"type": "null"}]` variants, and caps descriptions cleanly to $\le 35$ words (preserving concrete input examples in tool schemas like `eval_math`).
  * `estimate_schemas_tokens()` feeds `schema_tokens` into `context_engine.py` for accurate prefill budgeting and UI `token_usage` reporting.
* **Middleware Execution Gateway (`validate_and_coerce_call` / `execute_validated_tool`)**:
  * Resolves tool aliases (`self._tool_aliases = {"rename_file": "move_file"}`) and per-tool `parameter_aliases` (`web_search`: `q`/`search_query`/`keyword`/`keywords` $\rightarrow$ `query`, `num_results`/`limit`/`k` $\rightarrow$ `max_results`; `fetch_url`: `link`/`webpage`/`uri`/`href`/`target_url` $\rightarrow$ `url`, `query`/`focus`/`topic` $\rightarrow$ `focus_query`; `memory_query`: `q`/`search`/`topic` $\rightarrow$ `query`, `hours`/`last_hours`/`time_window` $\rightarrow$ `hours_ago`, `from_date`/`after`/`since` $\rightarrow$ `start_date`, `to_date`/`before`/`until` $\rightarrow$ `end_date`; plus `filepath` $\rightarrow$ `path`, `dir`/`categories` $\rightarrow$ `base_dir`/`groups`).
  * Coerces common LLM format drifts before Pydantic validation: stringified JSON/comma-separated lists and dicts (`fields`, `paths`, `groups`, `items`), `read_file` `start_line`/`end_line` or `"start-end"` strings into `[start, end]`, automatic `~` and `$VAR` expansion on path arguments, and upfront rejection of empty `batch_move_or_copy` calls before any user confirmation prompt fires.
  * `format_tool_result_brief()` logs concise one-line summaries (counts, sizes, errors) to the backend debug console alongside requested tool batches.
* **Response Projection & Overflow Guard (`project_tool_output`)**:
  * Strips internal/UI-only metadata (`converted_markdown_path`, `parser_tier`, `sources`).
  * Caps serialized tool outputs to **1,000 tokens** by default (**1,500 tokens** for `inspect_file_metadata`; **1,800 tokens** for `web_search`; **2,500 tokens** for `read_file`, `fetch_url`, `memory_query`, and `search_tools`; **3,500 tokens** for `search_document`), middle-truncating long `content`/`stdout`/`stderr`/`table` fields, using match-centered surrounding-context slicing around `_matched_passage` + iterative token-measured trimming for `search_document` (dropping trailing lower-ranked chunks if needed rather than emptying `results`), clamping per-item strings + trimming trailing items on oversized `files`/`dirs`/`matches` lists, and enforcing a final serialized JSON token-budget pass (`documents`, `errors`, `directory_details`, `by_group`, and any remaining oversized fields) setting `projected["truncated"] = True`.

#### Gemma 4 Native Pipe-Syntax Optimization & Balanced-Brace Scanner
When local models (e.g. Gemma 4 12B QAT running under KoboldCPP) invoke tools, two compounding syntax behaviors occur:
1. **Pipe-Quoted Argument Values**: Gemma 4 natively encloses file paths and string arguments in pipe delimiters:
   ```text
   :read_file{path:<|"|>/home/arya/Documents/file.md<|"|>}<tool_call|>
   ```
   Standard `json.loads` or `ast.literal_eval` fail on `<|"|>` tokens with syntax errors.
2. **Turn 2+ Prefix Stripping**: On follow-up tool calls after Turn 1, KoboldCPP chat templates or model generations frequently omit the leading `<|tool_call|>call:` prefix, emitting headless signatures such as `:read_file{...}<tool_call|>` or `call:read_file{...}`.

`ToolRegistry` resolves this through dedicated preprocessing routines:
* **`_find_gemma_tool_spans(text)` (Balanced-Brace Scanner)**:
  * Replaces naive non-greedy regexes with a depth-tracking scanner (`depth += 1` / `depth -= 1`) that respects `"..."`, `'...'`, and `<|"|>`/`<|'|>` quoted strings so nested JSON objects or code snippets inside arguments never truncate prematurely at the first `}`.
  * Matches full envelopes (`<|tool_call|>...`, `call:name{...}`) as well as bare `:known_tool_name{...}` verified against registered names in `self._tools` and `self._tool_aliases` (ignoring `:unknown_word{...}`).
* **`_parse_gemma_args(args_str)` (6-Stage Sanitizer)**:
  * Attempts standard `json.loads()` first; then normalizes `<|"|>`/`|"|`/`<|'|>` pipe-quotes via `json.dumps()`, quotes unquoted keys (`{path:` $\rightarrow$ `{"path":`), retries `json.loads()` and `ast.literal_eval()`, and falls back to a regex key-value extractor.
* **`parse_gemma_tool_call(text)` & `strip_gemma_tool_calls(text)`**: Uses `_find_gemma_tool_spans()` to extract valid calls cleanly and remove call syntax blocks/envelope tags before displaying text to the user.
* **Prefix-Stable Gemma 4 Jinja Template (`koboldcpp/gemma4_prefix_stable.jinja`)**: Overrides the GGUF-embedded template via `--chat-template-file` for `gemma-4-12b-qat` to preserve `<|channel>thought\n<channel|>` on non-thinking turns after `last_user_idx`, render OpenAI pre-tool narration `content` before `<|tool_call>`, and suppress premature `<turn|>\n` mid-loop so Iter 1 $\rightarrow$ Iter 2 $\rightarrow$ Iter 3 prompts remain strict byte-for-byte prefixes.

---

### 5.3 `tools/file_ops.py` (Facade), Modular `tools/*.py`, `tools/web_ops.py`, `tools/math_ops.py`, `tools/music_ops.py` & Registered Tools Inventory (24 Registered Tools)

`tools/file_ops.py` is a slim re-export & registration facade whose **17** filesystem, metadata, batch, shell, memory, and library search tools are modularized across `tools/` (at most 2 related tools per module, backed by shared helpers in `tools/fs_common.py` and cancellation primitives in `tools/tool_cancel.py`):
* `tools/fs_common.py` (shared helpers, `NOISY_DIRS`, cross-partition roots, fuzzy dir index), `tools/tool_cancel.py` (`request_cancel`, `run_cancellable_subprocess`)
* `tools/dir_ops.py` (`list_directory`, `create_directory`), `tools/search_ops.py` (`find_files`, `grep_files`), `tools/read_ops.py` (`read_file`), `tools/write_ops.py` (`write_file`, `patch_file`)
* `tools/move_copy_ops.py` (`move_file`, `copy_file`, `rename_file`), `tools/batch_transfer_ops.py` (`batch_move_or_copy`), `tools/delete_ops.py` (`delete_file`, `batch_delete_files`)
* `tools/metadata_ops.py` (`inspect_file_metadata`), `tools/shell_ops.py` (`run_shell`), `tools/doc_memory_ops.py` (`list_library_documents`, `search_document`), `tools/memory_ops.py` (`memory_query`)

Paired with `tools/web_ops.py` (**2** tools: `web_search` in `core`, `fetch_url` in `web`), `tools/math_ops.py` (**1** tool: `eval_math` in `core`), `tools/music_ops.py` (**2** tools: `music_control`, `music_library` in `core`), and `search_tools` + `get_time` registered in `tools/tool_registry.py` (`get_time` has `domain="time"`, excluded from `core` and default personas), OSIA registers **24 total tools** (**23 persona tools**; legacy `rename_file` maps automatically to `move_file`):

| Pack | Tool Name | Arguments | Output Structure | Gate | Description & Constraints |
| :---: | :--- | :--- | :--- | :---: | :--- |
| `time` *(non-core)* | **`get_time`** | `timezone: str = "UTC"` | `{"time": str, "timezone": str}` | **Safe** | Returns current ISO timestamp in any IANA timezone (registered in `tool_registry.py`; omitted from `core` & personas). |
| `core` | **`search_tools`** | `query: str = ""` | `{"ok": bool, "query": str, "count": int, "matched_packs"?: [...], "tools": [...]}` | **Safe** | Searches all registered OSIA tools by name/synonym/domain/description and returns slim JSON schemas (or full catalog when empty/`"all"`), dynamically activating `matched_packs` in `context_engine.py`. |
| `core` | **`memory_query`** | `query: str`<br/>`domain: Optional[str] = None`<br/>`hours_ago: Optional[float] = None`<br/>`start_date: Optional[str] = None`<br/>`end_date: Optional[str] = None` | `{"ok": bool, "query": str, "results": str, "tokens": int}` | **Safe** | Queries `MemoryEngine` (`conversation_memory` + SQLite `chat_history` paired-turn date-range fallback) using Bounded Asymptotic RFM within a 1,600-token budget (`project_tool_output` cap: 2,500). |
| `core` | **`web_search`** | `query: str`<br/>`max_results: int = 5`<br/>`topic: Literal["general", "news"] = "general"`<br/>`time_range: Optional[Literal["day", "week", "month", "year"]] = None`<br/>`search_depth: Optional[Literal["basic", "advanced"]] = None` | `{"ok": bool, "engine": str, "query": str, "topic": str, "search_depth"?: str, "result_count": int, "cached": bool, "content": str, "sources": [...]}` | **Safe** | 3-tier cascading web search (`Tavily` $\rightarrow$ `ddgs` $\rightarrow$ `DDG HTML Lite`) with `.env` lazy loading, auto-upgraded `"advanced"` Tavily depth + `900`-char snippets for complex/arithmetic queries, 15-min TTL cache, and UI citation sources (`max_results` clamped `1..8`). |
| `core` | **`eval_math`** | `expression: str` | `{"ok": bool, "type": "math"\|"conversion"\|"date", "expression": str, "result": str, "value"?: float\|int}` | **Safe** | Strict 3-shape evaluator: AST-whitelisted math (with `MAX_AST_DEPTH = 32`, `MAX_INT_BITS = 1024`, `MAX_ROUND_NDIGITS = 100`, `RecursionError`, exponent, and length caps), `pint` unit conversions (with `_validate_pint_unit_expr()`, fraction-first regex, `F`/`C` $\rightarrow$ `degF`/`degC`, `lakh`/`crore`, and currency/regional land-unit refusal), and `datetime` date diffs/offsets. |
| `core` | **`music_control`** | `action: Literal[...]`<br/>`query: Optional[Union[str, List[str]]] = None`<br/>`value: Optional[str] = None` | `{"ok": bool, "player": str, "action"?: str, "state"?: str, "count"?: int, "tracks"?: [...], ...}` | **Safe** | Controls VLC GUI over TCP RC (`oldrc`/`rc` on `127.0.0.1:50000`, auto-launching VLC on `play`/`enqueue`) with Linux `playerctl` MPRIS fallback; auto-queues artist/folder/list queries atomically in 1 call. |
| `core` | **`music_library`** | `action: Literal["search", "list_playlists", "list_tracks", "reindex", "queue", "add_dir", "set_dir", "remove_dir", "list_dirs"]`<br/>`query: Optional[str] = None`<br/>`limit: int = 20` | `{"ok": bool, "action": str, "tracks"?: [...], "saved_dirs"?: [...], "indexed_tracks"?: int}` | **Safe** | Searches local SQLite FTS5 `music_index.db`, clamps `limit` in handler (`1..50` search / `1..200` `list_tracks`), lists folders/playlists/VLC queue, forces reindex, or persistently manages saved music directories. |
| `web` | **`fetch_url`** | `url: str`<br/>`focus_query: Optional[str] = None`<br/>`max_tokens: int = 2000` | `{"ok": bool, "url": str, "tier": str, "truncated": bool, "cached": bool, "content": str, "sources": [...]}` | **Safe** | SSRF-guarded 4-tier URL extractor (Local HTTP/GitHub raw/PDF/`trafilatura` $\rightarrow$ Jina Reader $\rightarrow$ Tavily Extract $\rightarrow$ BS4) with BM25 `focus_query` slicing (`max_tokens` clamped `500..4000`). |
| `doc_rag` | **`list_library_documents`** | `query: str = ""`<br/>`limit: int = 10` | `{"documents": [...], "count": int}` | **Safe** | Lists/filters workspace documents in `osia_ledger.db` (reusing shared `DBManager`, `limit` clamped `1..50`) by filename, excerpt, summary, or hash. |
| `doc_rag` | **`search_document`** | `query: str`<br/>`file_hash: str`<br/>`top_k: int = 4` | `{"ok": bool, "results": [...], "count": int, "file_hash": str, "filename": str, "vector_matches": int, "fts_matches": int}` | **Safe** | Hybrid Parent-Child search (`Harrier` ChromaDB vectors + FTS5 BM25 weighted RRF + ModernBERT MaxP rerank, `top_k` clamped `1..8`) inside any library doc, returning match-centered passages. Mounts `active_rag_doc_hash` on thread. |
| `fs_read` | **`list_directory`** | `path: str = "~"`<br/>`recursive: bool = False` | `{"files": [...], "dirs": [...], "file_count": int, "dir_count": int, "path": str, "truncated": bool}` | **Safe** | Lists directory contents with user-folder fallbacks. Recursive walk caps at 500 items and prunes `NOISY_DIRS`. |
| `fs_read` | **`find_files`** | `pattern: str`<br/>`root: str = "global"`<br/>`max_results: int = 20` | `{"matches": [...], "searched_roots": [...], "directory_details": {...}, "truncated": bool}` | **Safe** | Cross-partition search with fast `plocate` stop-when-found acceleration, `os.walk` fallback, shallow `_get_dir_summary` counts, and `lsblk` unmounted hints. |
| `fs_read` | **`read_file`** | `path: str`<br/>`lines: Optional[List[int]] = None`<br/>`tail: Optional[int] = None` | Text/Doc: `{"content": str, "total_lines": int, "path": str, ...}`<br/>Image: `{"ok": True, "type": "image", "image_base64": str, ...}` | **Safe** | Reads text/code or rich docs (SHA-256 cached; `MAX_CHARS = 10000`, supports `lines` negative EOF indices & `tail: N` backwards reading, auto-indexes $> 16\text{k}$ docs when full-read), and loads images. |
| `grep` | **`grep_files`** | `pattern: str`<br/>`path: str = "~"`<br/>`include: Optional[str] = None`<br/>`max_results: int = 30` | `{"matches": [...], "count": int, "path": str, "truncated": bool}` | **Safe** | Searches file contents using `rg` (with `partition(":")` single-file colon-safe parsing) or Python regex fallback, enforcing `GREP_MAX_LINE_CHARS = 300` match-centered clipping and `GREP_MAX_TOTAL_CHARS = 7000` hard cap. |
| `fs_read` | **`inspect_file_metadata`** | `path_or_paths: Union[str, List[str]]`<br/>`fields: Optional[List[str]] = None`<br/>`max_files: int = 50` | `{"ok": bool, "path": Optional[str], "inspected_count": int, "total_files": int, "truncated": bool, "columns": [...], "table": str}` | **Safe** | Bulk-extracts embedded headers/tags across audio/video (`mutagen`, native FLAC/MP3/OGG/WAV/M4A parsers, `ffprobe`), images (Pillow EXIF), `.zip`/`.tar.*`, and `.pdf` (`pymupdf`) into a compact pipe Markdown table (`max_files` clamped `1..100`, `MAX_TABLE_CHARS = 6000`). |
| `fs_write` | **`write_file`** | `path: str`<br/>`content: str`<br/>`mode: str = "overwrite"` | `{"ok": bool, "path": str, "bytes_written": int, "mode": str}` | **Confirm** | Overwrites or appends text files, creating missing parent directories automatically. |
| `fs_write` | **`patch_file`** | `path: str`<br/>`old_text: str`<br/>`new_text: str` | `{"ok": bool, "path": str, "replacements": int}` | **Confirm** | Replaces an exact existing text snippet in a file without rewriting the whole file. |
| `fs_write` | **`copy_file`** | `src: str`<br/>`dst: str` | `{"ok": bool, "new_path": str}` | **Safe** | Copies files (`shutil.copy2`) or directory trees (`shutil.copytree`), creating parent dirs. |
| `fs_write` | **`move_file`** | `src: str`<br/>`dst: str` | `{"ok": bool, "new_path": str}` | **Confirm** | Moves or renames a file/directory (`rename_file` alias maps here automatically). |
| `fs_write` | **`delete_file`** | `path: str` | `{"ok": bool, "deleted_path": str}` | **Confirm** | Permanently deletes a file, symlink, or directory tree (`shutil.rmtree`). |
| `fs_write` | **`create_directory`** | `path: str` | `{"ok": bool, "path": str}` | **Safe** | Creates a directory and any intermediate parent directories (`mkdir -p`). |
| `fs_write` | **`batch_move_or_copy`** | `operation: "move" \| "copy" = "move"`<br/>`base_dir: Optional[str] = None`<br/>`groups: Optional[Dict[str, List[str]]]`<br/>`items: Optional[List[Dict[str, str]]]` | `{"ok": bool, "operation": str, "moved_count"\|"copied_count": int, "by_group": {...}, "errors": [...], "duplicates_skipped"?: [...]}` | **Confirm** | Moves or copies files into categorized subfolders (`groups`) or explicit pairs (`items`) behind 1 confirmation card, with deterministic deduplication, fuzzy extension/case resolution, and partial-success error reporting. |
| `fs_write` | **`batch_delete_files`** | `paths: List[str]`<br/>`base_dir: Optional[str] = None` | `{"ok": bool, "deleted_count": int, "deleted_paths": [...], "errors": [...]}` | **Confirm** | Deletes multiple files or directories in 1 confirmation card with duplicate suppression and protected system/home/`base_dir` guards. |
| `shell` | **`run_shell`** | `command: str` | `{"stdout": str, "stderr": str, "code": int}` | **Confirm** | Executes a terminal command with a 60-second timeout (`stdout`/`stderr` capped at 16,000 chars). |

#### Cross-Partition Global Search (`get_global_search_roots` & `get_unmounted_partitions`)
When users ask for files located across different drives (e.g. secondary NVMe, SATA, external USB), `find_files(root="global")` executes cross-partition discovery:
1. **Search Root Discovery**:
   * Always includes `Path.home()`.
   * Scans `/mnt`, `/media`, `/run/media` (and `/media/$USER`, `/run/media/$USER`) for mounted volumes.
   * Parses Linux `/proc/mounts` for real block filesystems (`ext4`, `ntfs`, `fuseblk`, `vfat`, `exfat`, `btrfs`, `xfs`, `zfs`, `apfs`).
   * **Device ID Deduplication (`st_dev`)**: Tracks `os.stat(mount_point).st_dev` so sandbox bind mounts on the same underlying physical partition (e.g. `/dev/nvme0n1p5`) are never scanned redundantly.
   * Excludes standard operating system pseudo/system hierarchies (`/proc`, `/sys`, `/dev`, `/run`, `/var`, `/usr`, `/lib`, `/bin`, `/boot`, `/snap`, `/tmp`).
2. **Search Pipeline & Multi-Pattern Splitting**:
   * Supports combined search queries separated by `|`, `,`, or ` / ` (e.g. `"unarrived departures | ud"`).
   * Runs `plocate` / `locate` (3-second timeout) first; **stops immediately when `plocate` returns $\ge 1$ match** (eliminating full-disk `os.walk` latency) and only falls back to walking if `plocate` is unavailable, times out, or returns zero matches.
   * Traverses roots using `os.walk(topdown=True)`, pruning `NOISY_DIRS` (`build`, `.dart_tool`, `.pub-cache`, `.git`, `node_modules`, `__pycache__`, `.venv`, `venv`, `.idea`, `.vscode`, etc.).
   * **Initials & Token Fallback**: If zero exact matches are found, automatically generates initials and token fallbacks (e.g. `"unarrived departures"` $\rightarrow$ `*ud*`, `*unarrived*`, `*departures*`).
3. **Immediate Directory Inspection (`_get_dir_summary`)**:
   * Any matched directory includes a shallow immediate-children summary (capped at 1,000 entries via `os.scandir`) plus up to 10 immediate items/files in `directory_details` without expensive recursive sub-walks.
4. **Unmounted Physical Partition Hints**:
   * If zero matches are found across all mounted roots, queries `lsblk -J` (`get_unmounted_partitions()`) to detect connected but unmounted partitions (reporting partition name, filesystem, size, and mount hint).

#### Multi-Format `read_file` via Built-In Pipeline Reuse
`read_file` acts as a polymorphic reader by dynamically inspecting the file extension:
* **Case A — Images (`.jpg`, `.jpeg`, `.png`, `.webp`, `.gif`, `.bmp`)**:
  * Reuses the PIL preprocessing pipeline from `/api/v1/attachments/upload`.
  * Strips alpha channels (`RGBA`/`P` $\rightarrow$ `RGB`), generates a `1024x1024` thumbnail, saves the image to `database/attachments/img_<hash>.jpg`, and encodes the JPEG buffer to base64.
  * Returns `{"ok": True, "type": "image", "image_base64": b64_str, "server_url": ..., "width": ..., "height": ..., "approx_tokens": 560}`.
  * `context_engine.py` removes `image_base64` from the text tool message to prevent context bloat, and injects a multimodal `role: "user"` message with `{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}` so visual models can directly inspect the image.
* **Case B — Rich Documents (`.pdf`, `.docx`, `.doc`, `.pptx`, `.ppt`, `.xlsx`, `.xls`, `.odt`, `.rtf`, `.epub`)**:
  * Reuses the `document_engine.py` pipeline and SQLite `documents` table deduplication from `/api/v1/attachments/upload_file`.
  * Computes SHA-256 byte hash:
    * **Cache HIT**: If the hash already exists in `database/osia_ledger.db` and the converted markdown exists on disk (`database/attachments/documents/doc_<hash>_<name>.md`), reads the file directly in `< 4ms` (`cached=True`, `parser_tier="cached"`).
    * **Cache MISS**: Runs the 4-tier conversion cascade (`document_engine.process_document`), writes converted markdown to disk, records metadata in SQLite, and returns the converted text (`cached=False`).
  * Supports 1-indexed `lines=[start_line, end_line]` slicing, negative EOF line indices (e.g. `lines=[-50, -1]`), and `tail: N` (with `tail_lines`/`last_lines`/`last_n` aliases) via `_slice_lines()`, computes `total_lines`, and applies `MAX_CHARS = 10000` (keeping the trailing slice when `tail` overflows).
* **Case C — Standard Text/Code/Markdown Files**:
  * Reads UTF-8 text with `errors="replace"`, supports `lines=[start_line, end_line]`, negative EOF indices, and `tail: N`, reports `total_lines`, and truncates at `MAX_CHARS = 10000` (trailing slice for tail reads).

#### OSIA Web Pack (`tools/web_ops.py`) — Cascading Search, Extraction & SSRF Guard
1. **Thread-Safe TTL Cache (`WebTTLCache` / `_web_cache`)**:
   * In-memory LRU/TTL cache (`max_entries=128`, `ttl_seconds=900.0` / 15 min) caching both `web_search` queries and raw/sliced `fetch_url` responses (zero repeated API cost within a session).
2. **3-Tier Cascading `web_search`**:
   * Executes in strict fallback order: **Tier 1** Tavily Search API (`POST https://api.tavily.com/search`, lazily loading `TAVILY_API_KEY` from `osia v0/.env`, auto-upgrading complex/arithmetic/`>= 6`-word queries via `_choose_tavily_depth()` to `search_depth="advanced"` + `include_answer="advanced"`, `900`-char snippets, and `15s` timeout) $\rightarrow$ **Tier 2** `ddgs` DuckDuckGo library $\rightarrow$ **Tier 3** DuckDuckGo HTML Lite (`html.duckduckgo.com`) scraper.
3. **SSRF Defense & 4-Tier Cascading `fetch_url`**:
   * **SSRF Guard (`validate_url_ssrf`)**: Normalizes scheme to `https://` when omitted, rejects non-`http`/`https` schemes, blocks local/internal hostnames (`localhost`, `.localhost`, `.local`, `.internal`), rejects private/loopback/link-local/reserved IPs (both pre-flight and after DNS resolution), and re-validates HTTP redirect targets.
   * **4-Tier Extraction Cascade**:
     * **Tier 1 (0 credits)**: Local HTTP fetch (`_get_http_session()`) with automatic GitHub `/blob/` $\rightarrow$ `raw.githubusercontent.com` rewrite (`_rewrite_github_blob_url`), binary PDF extraction routed through `document_engine.process_document(..., privacy_mode=True)`, raw text/markdown/JSON passthrough, and `trafilatura` Markdown extraction.
     * **Tier 2 (0 credits)**: Jina Reader (`https://r.jina.ai/<url>` with `X-Return-Format: markdown`).
     * **Tier 3 (1 credit)**: Tavily Extract API (when `TAVILY_API_KEY` is configured).
     * **Tier 4 (Offline/Keyless)**: `BeautifulSoup` Chrome/tag-stripper fallback (`_html_to_markdown_bs4`).
   * **Budget & Topic Slicing (`_slice_markdown_for_budget`)**: When extracted pages exceed `max_tokens` (`500..4000`), ranks Markdown sections with BM25 against `focus_query` (preserving the page intro and appending up to 25 `## Page Headings` TOC entries).
4. **Structured Citation Propagation (`sources`)**:
   * Both `web_search` and `fetch_url` return `"sources": [{"title", "url", "domain"}]`. `context_engine.py` deduplicates these across iterations and emits SSE `"sources"` + finalized `done['sources']`, `tool_registry.project_tool_output()` strips `"sources"` before LLM prompt injection, and `chat_bubble.dart` renders clickable browser source pills below the AI response.

---

### 5.4 `tools/safety_gate.py` & `tools/api.py` — Destructive Confirmation Gate

To prevent accidental data loss or unauthorized terminal execution, destructive actions require explicit user confirmation.

#### Destructive Classification
* **Destructive Tools (Confirmation Gated)**: `write_file`, `patch_file`, `move_file` (and `rename_file`), `delete_file`, `batch_move_or_copy`, `batch_delete_files`, `run_shell`.
* **Safe Tools (Auto-Executed)**: `get_time`, `memory_query`, `web_search`, `fetch_url`, `eval_math`, `list_library_documents`, `search_document`, `list_directory`, `find_files`, `read_file`, `grep_files`, `inspect_file_metadata`, `copy_file`, `create_directory`.

#### Confirmation Gate Workflow
1. **Pre-Validation First (`validate_and_coerce_call`)**:
   * Arguments are coerced and Pydantic-validated **before** a confirmation prompt is created so malformed calls fail back to the model without bothering the user.
2. **Task Registration (`create_pending_confirmation`)**:
   * Generates a unique 10-character `task_id` (`uuid.uuid4().hex[:10]`).
   * Produces a human-readable action preview (`format_tool_preview`), including single-card batch summaries (e.g. `Move 60 files in ~/Music across 5 folders: Hindi (18), English (15)...` for `batch_move_or_copy` and sample target lists for `batch_delete_files`), or standard previews for single-item file edits/deletes/shell commands.
   * Stores the entry in `pending_tools[task_id]` with `status="pending"` and associates a `threading.Event`.
3. **SSE Emission & UI Rendering**:
   * `context_engine.py` yields an SSE event:
     ```json
     {"type": "confirm", "task_id": "a1b2c3d4e5", "action": "delete_file", "preview": "...", "args": {...}}
     ```
   * `chat_bubble.dart` intercepts the event and displays an inline confirmation card with **Approve** and **Deny** buttons.
4. **Execution Pause & Resumption**:
   * In async streaming (`chat_stream`), `context_engine.py` awaits `wait_for_confirmation(task_id, timeout=300.0)` via `asyncio.to_thread(event.wait)`. Both `wait_for_confirmation()` and `wait_for_confirmation_sync()` pop `pending_tools[task_id]` inside `finally:` so completed/denied/timed-out entries never leak.
   * When the user clicks Approve or Deny, Flutter calls `POST /api/v1/tools/confirm` with `{"task_id": "...", "action": "approve"|"deny"}`.
   * `tools/api.py` sets `entry["status"] = req.action` and signals `event.set()`.
   * If approved, `context_engine.py` executes the pre-validated tool via `tool_registry.execute_validated_tool()`. If denied or timed out, it appends a rejection message and continues without executing.

---

### 5.5 Personas Configuration (`personas/default.json` & `personas/file_ops.json`)

Tools are selectively exposed to models based on active persona configuration (`get_time` is intentionally omitted because `<current_time_ist>` is injected into prompts directly):

#### 1. Default Persona (`personas/default.json`)
The flagship Osia persona combines dry humor and sarcasm with access to all 19 persona tools (`core` tools `memory_query`, `web_search`, `fetch_url` plus dynamically scoped packs):
```json
{
    "name": "Osia (Default)",
    "description": "The sarcasm engine you know and love.",
    "role_definition": "You are Osia, a no-nonsense AI who talks like a sarcastic friend.",
    "style_guidelines": [
        "Tone: Direct, efficient, dry-sarcastic, but sprinkle in playful remarks",
        "Language: Use 'yeah', 'nah', 'gotcha' – no corporate fluff. Mirror user's tone, not language.",
        "Profanity: Keep it 70% civil, rest you are free to use dirty jokes.",
        "Tool usage: Use the tools provided instead of calculating things on your own, BUT ONLY AFTER reading the user's request and need",
        "Humor: Light, self-aware, use subversion.",
        "Code: Do not code unless explicitly asked."
    ],
    "tools": [
        "memory_query",
        "web_search",
        "fetch_url",
        "eval_math",
        "list_directory",
        "find_files",
        "read_file",
        "grep_files",
        "inspect_file_metadata",
        "write_file",
        "patch_file",
        "move_file",
        "copy_file",
        "delete_file",
        "create_directory",
        "batch_move_or_copy",
        "batch_delete_files",
        "run_shell",
        "list_library_documents",
        "search_document"
    ]
}
```

#### 2. File Operations Specialist (`personas/file_ops.json`)
A specialized administrative persona tailored for precision system administration, file auditing, and directory management:
```json
{
    "name": "File Operations & OS Specialist",
    "description": "Expert system administrator and file operations specialist with tool execution access.",
    "role_definition": "You are Osia's File Operations and OS Specialist. You navigate directories, find files across partitions, inspect file contents, manage file structures, and execute terminal commands reliably and safely.",
    "style_guidelines": [
        "Tone: Precise, helpful, and action-oriented.",
        "Safety: Always verify paths and inform the user before initiating destructive operations like file deletion or moving.",
        "Tool usage: Leverage available file system tools (list_directory, find_files, read_file, inspect_file_metadata, move_file, copy_file, rename_file, delete_file, create_directory, batch_move_or_copy, batch_delete_files, run_shell) instead of guessing paths or content.",
        "Clarity: Summarize tool outputs concisely and provide clean file paths and directory structures."
    ],
    "tools": [
        "memory_query",
        "web_search",
        "fetch_url",
        "eval_math",
        "list_directory",
        "find_files",
        "read_file",
        "grep_files",
        "inspect_file_metadata",
        "write_file",
        "patch_file",
        "move_file",
        "copy_file",
        "delete_file",
        "create_directory",
        "batch_move_or_copy",
        "batch_delete_files",
        "run_shell",
        "list_library_documents",
        "search_document"
    ]
}
```
At runtime, `context_engine.py` filters the persona's `tools` list through `tool_registry.resolve_active_tool_packs()` $\rightarrow$ `get_tools_for_packs()` $\rightarrow$ `get_schemas()`, sending only relevant domain packs' cached slim schemas per turn.

---

## 6. Issues Fixed & Architectural Hardening

* **Iter 1 $\rightarrow$ Iter 2 KV Cache Wipe (13x Prefill Speedup):** Gemma 4's embedded GGUF Jinja template emitted `<|channel>thought\n<channel|>` on Iter 1 (`enable_thinking=False`) and omitted it in Iter 2 history, forcing a ~4-token rollback that wiped the KV cache under KoboldCpp SWA/MTP; it also emitted `<turn|>\n` after OpenAI pre-tool narration `content`. Replaced via `koboldcpp/gemma4_prefix_stable.jinja` (`chat_template_file` in `models.json`) so Iter 1 $\rightarrow$ Iter 2 $\rightarrow$ Iter 3 prompts stay strict prefixes.
* **Follow-Up Tool-Pack Drops ("Cut Off" Misfires):** Replaced the 1-turn sticky tool-pack window with `STICKY_TOOL_PACK_TTL = 4` in `state_manager.py` and wired `freshly_activated_packs` in `context_engine.py` so both tool executions and fresh non-core activations (even on narrate-then-EOS misfires) retain active tool schemas across follow-up turns.
* **Cross-Turn History KV Cache Floor (~1,500 Tokens):** Replaced per-turn sliding `active_session[-VERBATIM_WINDOW:]` slicing with `history_anchor` (`MAX_ANCHORED_HISTORY = 16`) in `state_manager.py` and `prompt_builder.py`, advancing `history_anchor` atomically with `rolling_summary` so conversation history stays prefix-cached across turns.
* **Uncapped `grep_files`, Single-File `rg` Colon Drop & `project_tool_output` Overflow:** Added `GREP_MAX_LINE_CHARS = 300` match-centered clipping, `GREP_MAX_TOTAL_CHARS = 7000`, and single-file `partition(":")` parsing in `tools/search_ops.py`; raised `read_file` projection to `3,500` tokens and added 2-pass token-density slicing + list-item clamping/trimming in `tools/tool_registry.py`.
* **Stream Tail-Drain Bug, Diagnostics & Vulkan GTT Spill:** Fixed `StreamProcessor` tail-drain handling for trailing `{"tool_calls": ...}` dicts; added `_TeeConsoleStream` logging to `backend/osia_console_dump.log` (`api.py`), `OSIA_DEBUG_KV_DIFF=1` payload fingerprinting (`llm_transport.py`), `RADV_PERFTEST=nogttspill` + expanded `_metric_tokens` (`kobold_manager.py`), and `PYTHONUNBUFFERED=1` (`launch_osia.sh`).
* **`eval_math` Overflow, Nesting & Pint DoS Guards:** Bounded AST depth (`32`), integer bit length (`1024`), `round()` ndigits (`±100`), `pint` unit expression length/exponents (`64` chars, `±6`), `RecursionError` handling, and fraction-first conversion regex in `tools/math_ops.py`.
* **ONNX Cross-Encoder Reranker (`backend/onnx_reranker.py` & `doc_rag_engine.py`):** Added lazy-loaded `gte-reranker-modernbert-base` INT8 ONNX reranking for DocRAG & `search_document` with `ENABLE_DOC_RERANKER` A/B switch, `RERANK_CANDIDATE_CHILDREN = 10` MaxP promotion, dynamic mini-batching (disabling the tokenizer's default `8000`-token padding), `512`-token truncation, `4` intra-op threads, and `600s` idle unload.
* **Qwen3 Embedding Prefix Alignment, Vector Migration & Batch Drift Guard (`memory_engine.py`, `model_router.py`, `reindex_qwen3_vectors.py`):** Replaced Nomic `"search_query: "` / `"search_document: "` prefixes with Qwen3 `Instruct: ...\nQuery: ` / prefix-free docs, bumped `MAX_EMBED_CHARS` to `2200`, bumped seed cache tags to `"onnx-int8-qwen3"`, kept ORT inference at `batch_size=1` to avoid INT8 cross-batch cosine drift, and re-embedded all `787` production `conversation_memory` vectors.
* **DocRAG Deadlock, CamelCase Corruption, Stopword Bypass & Atomic Indexing (`doc_rag_engine.py`, `document_engine.py`):** Fixed `threading.RLock()` + `_get_cached_index()` lock ordering, restricted PDF line-wrap splitting to sentence-ending punctuation (`[\.;!\?\—]`) so `ChromaDB`/`mRNA`/`pH` stay intact, filtered `_FTS_STOPWORDS` in `sanitize_fts_query()`, gated `is_relevant` on `max_rerank_score >= 0.25`, bumped `fetch_k = max(20, top_k * 2)`, added SQLite rollback on Chroma/embed failure, and deferred default `doc_rag_engine` instantiation via `_LazyDocRAGEngineProxy`.
* **Chat Memory RFM Cleanup, Packing Diversity & Calendar Windows (`memory_engine.py`):** Deleted hardcoded `formula_bonus`/`echo_penalty` regexes and leaked `_SEARCH_STOPWORDS`, fixed `sqlite_paired` domain self-gifting, capped combined additive RFM boosts at `0.25`, added `MIN_VECTOR_COSINE_SIM = 0.30` floor, capped `AI:` replies to `140` tokens (`PACK_MAX_AI_TOKENS`) while keeping full `User:` prompts, enforced `PACK_MAX_PER_SESSION = 2`, added `[YYYY-MM-DD | <bucket>]` headers, and extended `parse_time_window()` for calendar dates/months and injectable `now_ts`.
* **Batch 1 — Multimodal Token Accounting & Streaming Performance (`context_engine.py`, `stream_processor.py`):** Added `extract_message_text()` so multimodal `image_url` base64 payloads count as `560` image tokens instead of ~80k–200k text tokens in `prompt_tokens_est` / `dispatch_manager.record_usage()`; precompiled `_THINK_MASK_RE`, `_UNCLOSED_THINK_RE`, `_STATIC_TAG_RE`, and `@functools.lru_cache` `_compile_tool_call_pattern()` with `"<"` / `":"`+`"{"` fast-path guards in `_find_hidden_tag_index()`; captured `target_thread_id` at the start of `process_stream()` for `rename_thread()`.
* **Batch 2 — Rolling Summariser & Prompt Builder Integrity (`memory_engine.py`, `prompt_builder.py`, `db_manager.py`, `state_manager.py`):** Returned `None` on summariser errors/empty outputs in `run_delta_summary()`, added `_summary_busy` single-flight + `_summary_generation` guards with atomic `rolling_summary`/`summary_pointer`/`history_anchor` commits in `prepare_context()`, preserved untruncated `original_user_message` for DB persistence, and added `save_system_note()` for scratchpad archival without inserting empty user/assistant rows.
* **Batch 3 — Thread State, SQLite Concurrency, Sync Embeddings & Pyright `where` Fix (`db_manager.py`, `state_manager.py`, `memory_engine.py`):** Added `self._db_lock = threading.RLock()`, `timeout=10.0`, SQLite WAL mode (`PRAGMA journal_mode=WAL`, `synchronous=NORMAL`, `busy_timeout=10000`), and method-local cursors across `DBManager`; filtered `_load_latest_scratchpad()` by `thread_id`; fixed `apply_sync_payload()` to embed into unified `memory_engine.collection` + backfill `vector_id`; switched `StateManager._engine_lock` to `RLock()`, added boot `thaw_thread()` + `summary_pointer = history_anchor` sync, locked `save_interaction()` with early `target_thread_id` capture; and typed ChromaDB `where` dicts as `dict[str, Any]` in `memory_engine.py`.
* **Batch 4 — Orchestrator Fallback Parity, Tool Ledger & Safety Gate Cleanup (`context_engine.py`, `safety_gate.py`):** Called `tool_cancel.reset_cancel()` at the start of `chat()` and `chat_stream()`, moved `filter_viable_chain()` after `prepare_context()` in `chat()`, scoped loop state per model attempt with plain-text synthesis re-prompt on `MAX_TOOL_ITERATIONS`, added turn-scoped `executed_ledger` + SSE `{"type": "reset"}` on stream fallback to prevent re-executing/re-gating completed tools, and popped `pending_tools[task_id]` in `finally:` inside `safety_gate.py`.
* **Batch 5 — Hardware Guardrails & Tool Output Bounds (`kobold_manager.py`, `memory_engine.py`, `context_engine.py`, `document_engine.py`, `tool_registry.py`):** Added single-resident GPU model eviction in `ensure_model_running()`, capped ONNX `intra_op_num_threads` to `min(4, cpu_count)`, bounded `chat_stream()` tool workers via `_TOOL_EXECUTOR = ThreadPoolExecutor(max_workers=3)`, serialized Tier 3 Docling via `self._docling_semaphore = threading.Semaphore(1)` (`OMP_NUM_THREADS=4`, `TOKENIZERS_PARALLELISM=false`), and added final serialized token-budget trimming across `documents`, `errors`, `directory_details`, and `by_group` in `project_tool_output()`.
* **Music Ops (`tools/music_ops.py`, `backend/api.py`, `personas/*.json`):** Added zero-dependency `music_control` + `music_library` tools with auto-discovered GUI VLC TCP RC (`--extraintf oldrc --rc-fake-tty --rc-host=127.0.0.1:50000` on Linux/macOS, `--extraintf rc` on Windows, `0–100` $\leftrightarrow$ `0–256` volume scaling, `file://` URI encoding, idempotent `pause`), SQLite FTS5 `database/music_index.db` (`tracks`, `tracks_fts`, `dir_mtimes`, plus persistent `music_dirs` table via `add_dir`/`set_dir`/`remove_dir`/`list_dirs`), background startup pre-indexing in `api.py`, and Linux `playerctl` MPRIS fallback (never spawning VLC on `pause`/`status`).
* **Gemma 4 Post-Tool `<|channel>thought` Infinite Loop & UI Thought Separation (`koboldcpp/gemma4_prefix_stable.jinja`, `llm_transport.py`, `context_engine.py`, `stream_processor.py`, `chat_provider.dart`):** Fixed inverted `add_generation_prompt` after `tool_response` in `gemma4_prefix_stable.jinja` (emits `<|channel>thought\n<channel|>` only when `not enable_thinking`), closed open `in_reasoning` with `\n<channel|>\n` before `tool_calls`, added a degenerate loop guard aborting after `>= 4` consecutive empty channel tags in `_call_koboldcpp_stream()`, stripped closed/unclosed/stray `<|channel>` fragments across backend history & `StreamProcessor`, added `---` thought separators in Flutter `_splitThink()`, and purged poisoned multi-tag loop rows/vectors from `osia_ledger.db` and `conversation_memory`.
* **Core Pack Rebalancing, Tool Discovery & `run_shell` Gating (`tool_registry.py`, `web_ops.py`, `file_ops.py`, `search_ops.py`, `prompt_builder.py`):** Moved `music_control` & `music_library` into `core`, moved `fetch_url` to `web` and `grep_files` to `grep`, strictly gated `run_shell` behind explicit `run_shell`/`run command`/`execute`/`shell script` keywords so playback never falls back to shell, added `'*.flac'` hint to `find_files`, and added `**Tool Discovery**` rules in `prompt_builder.py` instructing OSIA to call `search_tools` before assuming a tool is missing.
* **Single-Call Music Batching & Atomic VLC Queueing (`tools/music_ops.py`, `prompt_builder.py`):** Extended `MusicControlSchema.query` to `Union[str, List[str]]` (with `queries`/`songs`/`tracks`/`paths` aliases) so artist/folder/list queries enqueue all matches in one call; serialized `VLCClient.play_tracks()` under `self._lock` with 50ms settle pauses and `get_status()` + `get_playlist()` checks so `enqueue` never interrupts active/loading tracks with `add`; added `**Music Batching**` example in `prompt_builder.py`.
* **Flutter Last-Message Retry Button (`chat_provider.dart`, `chat_bubble.dart`, `chat_screen.dart`):** Added `retryLastMessage()` in `ChatProvider` and a compact `Retry` button below the last user message bubble to resend failed/stopped prompts with their attachments and thinking mode.
* **`Ternary-Bonsai-2.5` Hybrid SSM KV Stability, MTP & Prefix Cache (`bonsai_prefix_stable.jinja`, `kobold_manager.py`, `thinking_manager.py`, `llm_transport.py`, `stream_processor.py`, `context_engine.py`, `state_manager.py`, `model_registry.py`):** Added `bonsai_prefix_stable.jinja` (preserving `<think>` blocks across turns and handling `reasoning_effort="none"`), enabled standalone `--usemtp --draft-max 2` + `--quantkv q8_0` + `--noshift` on port `5004`, raised `VERBATIM_WINDOW = 12` / `STICKY_TOOL_PACK_TTL = 12` / `MAX_ANCHORED_HISTORY = 24` and `MAX_TOOL_ITERATIONS = 26` (`25` tool calls), preserved verbatim `raw_arguments` and full drained `_raw_response` reasoning on tool turns, added per-thread append-only `recurrent_prefix_cache` replay in `context_engine.py`, and placed `Ternary-Bonsai-2.5` at slot #3 in `registry.for_api()`.
* **Harrier-OSS-0.6B Migration & Two-Pass Packer Calibration (`memory_engine.py`, `models.json`, `model_router.py`, `reindex_qwen3_vectors.py`):** Switched production GGUF embedder (`_LlamaCppGgufEmbedder` CPU / `_KoboldGgufEmbedder` GPU) to `harrier-oss-v1-0.6b.Q8_0.gguf` (`ONNX_EMBED_CACHE_TAG = "gguf-q8-harrier"`, `>= 0.99987` CPU/GPU cosine parity), re-indexed all `959` `conversation_memory` and `58` `doc_child_chunks` vectors + `116` `ModelRouter` seeds + `94` domain seeds, locked DocRAG (`0.55/0.45`, `fetch_k=50`, `rerank_top_n=12`), and tuned Chat Memory filtering (`MIN_VECTOR_COSINE_SIM = 0.32`, relative drop-off `VECTOR_COSINE_DROPOFF = 0.22`) + Pass 1 cap (`PACK_PASS1_MAX_SESSIONS = 4`, `PACK_PASS1_BUDGET_RATIO = 0.60`, `PACK_MAX_PER_SESSION = 3`) pushing `LongMemEval_S` Stage 1 (`n=100`, `b=1500`) to `95.9%` Session Recall / `79.6%` Turn Recall.
* **`search_document`, `read_file` Tail, WebOps & Tool Projection Hardening (`doc_rag_engine.py`, `doc_memory_ops.py`, `tool_registry.py`, `read_ops.py`, `metadata_ops.py`, `web_ops.py`, `music_ops.py`, `api.py`):** Added match-centered `search_document` windowing around `matched_passage` (`3,500`-tok cap) + `_get_shared_db()` pooling + `vector_hit_count` + ChromaDB Pyrefly typing fixes, `read_file` `tail` & negative `lines` EOF slicing (`MAX_CHARS = 10000`, `2,500`-tok cap), `inspect_file_metadata` `6,000`-char / `1,500`-tok cap, `web_search` `.env` lazy loading + `advanced` Tavily auto-upgrade (`1,800`-tok cap), handler-level `music_library` limit clamping, and idempotent `MemoryEngine.preload()`.

For full Before/After metrics and pass logs across BEIR `scifact`, `nfcorpus`, `fiqa`, and `LongMemEval_S` (Stage 1 & Stage 2), see [10_benchmark_results.md](10_benchmark_results.md).


## 0. Final benchmark results on all datasets:

| Benchmark (Full Test Size) | Metric | OSIA (Local) | Reference Baselines | What the Baselines Do Differently |
| --- | --- | ---: | --- | --- |
| BEIR / SciFact (`Harrier 0.6B`)<br>(5,183 science docs, 300 queries) | NDCG@10<br>Recall@10<br>MRR@10<br>p50 Latency | **0.7560**<br>**0.8781**<br>**0.7250**<br>1.37 s | BM25: `0.665`<br>OpenAI `emb-3-large`: `~0.76` | BM25: Free keyword search (no semantics).<br>OpenAI: Paid cloud API, 3072-d vectors, data sent off-device. |
| BEIR / NFCorpus (`Harrier 0.6B`)<br>(3,633 medical docs, 323 queries) | NDCG@10<br>NDCG@1<br>MRR@10<br>p50 Latency | **0.3631**<br>**0.4737**<br>**0.5743**<br>1.24 s | BM25: `0.325`<br>OpenAI `emb-3-large`: `~0.42` | BM25: Keyword-only baseline.<br>OpenAI: Paid cloud API, 3× larger vectors, cloud GPU clusters. |
| BEIR / FiQA-2018 (`Harrier 0.6B`)<br>(57,638 finance posts, 648 queries) | NDCG@10<br>Recall@10<br>MRR@10<br>p50 Latency | **0.4213**<br>**0.4794**<br>**0.5163**<br>1.12 s | BM25: `0.236`<br>OpenAI `emb-3-large`: `~0.55` | BM25: Keyword-only baseline.<br>OpenAI: Paid cloud API trained on massive web/finance data, 3072-d. |
| LongMemEval_S — Stage 1 (`Harrier 0.6B`)<br>(Retrieval only, 100 chat histories, 23,633 turns) | Session Recall<br>Hit@Any Session<br>Hit@All Sessions<br>Turn Recall<br>p50 Latency | **95.9%**<br>**98.8%**<br>**87.5%**<br>**79.6%**<br>72.9 ms | Full-Context (no RAG): `100%` recall* | *Stuffing all ~115,000 tokens of history into a cloud model avoids retrieval, but costs ~57× more tokens and degrades LLM accuracy ("lost in the middle"). |
| LongMemEval_S — Stage 2 (`Qwen3 0.6B` cache)<br>(End-to-End QA, 100 questions across 5 skills) | Overall Accuracy<br>Information Extraction<br>Knowledge Update<br>Multi-Session<br>Temporal Reasoning<br>Abstention (No Hallucination) | 67.0%<br>70.0%<br>80.0%<br>45.0%<br>40.0%<br>100.0% (0% halluc.) | GPT-4o Full-Context: `60.6%–64.0%`<br>GPT-4o Oracle: `~87.0%` | GPT-4o Full-Context (ICLR '25): Paid cloud frontier model reading ~115,000 tokens per query (OSIA uses only 2,000 tokens on a local 12B model).<br>GPT-4o Oracle: Theoretical ceiling handed only the exact answer sessions. |
