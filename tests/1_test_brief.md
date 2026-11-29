# OSIA — Pre-Push Test Brief (v0.9 / codebase ref v2.0)

## Context for whoever writes the tests
Local-first AI companion, FastAPI backend + Flutter frontend, multi-provider
(Ollama local / Gemini / Groq). Goal: integration + unit tests that catch
regressions in areas that have historically broken, before pushing to
GitHub. Prioritize interaction/timing/format bugs over pure logic — that's
been the actual failure pattern here, not bad functions in isolation.

## Architecture (for reference while writing tests)
`api.py` → `context_engine.py` (facade) → `state_manager.py` /
`prompt_builder.py` / `llm_transport.py` / `stream_processor.py`.
`state_manager.py` owns `db_manager.py` (SQLite) and triggers
`memory_engine.py` (ChromaDB + FastEmbed/ONNX) in a background thread.
`model_registry.py` is the shared config source everything else reads from.
`thinking_manager.py` sits between `llm_transport.py` and per-provider
reasoning config. Frontend: `chat_provider.dart` does SSE parsing +
regex tag-stripping, mirroring server-side tag handling in `llm_transport.py`.

## Known-risk areas, mapped to actual files/functions

### 1. Concurrency & locking (`state_manager.py`, `api.py`)
Two separate locks exist: `api.py`'s `_chat_lock` (serializes generation per
client) and `StateManager._engine_lock` (guards in-memory session state,
also taken by `prompt_builder.py` during `prepare_context`). Test:
- Two lock holders interacting: a request in `prepare_context` (holds
  `_engine_lock`) while another completion is finishing and calling
  `save_interaction` — confirm no deadlock, no lost writes.
- Multi-turn sessions specifically (not just single message) — prior bugs
  only surfaced on turn 2+.
- Stop-generation mid-stream, including immediately after start, while
  `_chat_lock` is held — confirm it releases cleanly and doesn't wedge the
  next request.
- `switch_thread`'s freeze/thaw (writes summary + scratchpad to SQLite via
  `db_manager.py`, then reloads target thread) — test switching mid-stream,
  and rapid switch-switch-switch, for state bleed between threads.

### 2. Reasoning/tag parsing — now a two-sided problem
There are **two independent parsers** that must agree:
- Server-side: `llm_transport.py` extracts `<think>` (Ollama) and wraps
  Gemini reasoning into `<|channel>thought>...<channel|>` blocks; also
  strips past thought-blocks from history before re-sending (context
  economy). `thinking_manager.py` gates whether reasoning params get
  injected per-model via `supports_thinking` — test that a model without
  thinking support never gets a reasoning payload (this is the "prevents
  API crashes" contract; a false positive here is a hard crash, not a
  wrong answer).
- Client-side: `chat_provider.dart`'s regex pulls `<think>` AND
  `<|channel>thought`/`<channel|>` into `thinkContent`, and separately
  strips `<scratchpad>`, `<thread_title>`, and `[Just now]` markers.
  Test: a stream where a tag is split across two SSE chunks (e.g.
  `<thi` + `nk>`) — regex-per-chunk is a classic place this breaks silently.
- Cross-check test: for each provider (Ollama/Gemini/Groq with reasoning),
  confirm server output → client regex round-trips into the correct
  `thinkContent` vs `content` split, not just that each side works alone.

### 3. Memory/RAG (`memory_engine.py`)
- ONNX `threading.Lock()` (`_embed_lock`) exists specifically to prevent
  C++-level race conditions/segfaults — write a concurrent-embedding-call
  test (multiple threads hitting `retrieve_packed_context` /
  `save_to_vector_db` simultaneously) since this is the one bug class here
  that crashes the process rather than returning wrong data.
- MMR reranking reuses pre-cached ChromaDB embeddings — regression test
  that it doesn't silently fall back to recomputing embeddings (the
  original ~6s→0.22s fix regressing back would be a performance-only
  failure, easy to miss without an explicit timing assertion).
- `run_delta_summary` background summarization — test it triggers at the
  correct threshold and uses the cheap/background model
  (`model_registry.default_cheap_model()`), not the main chat model.

### 4. Persistence across model/thread swaps (`state_manager.py` + `db_manager.py`)
- Freeze a thread (switch away), thaw it back — confirm `rolling_summary`,
  `summary_pointer`, and scratchpad all round-trip exactly, including when
  a background `save_to_vector_db` thread is still in flight during the
  switch.
- `ACTIVE_SESSION_HARD_LIMIT = 160` / `VERBATIM_WINDOW = 6` trimming
  (`_trim_active_session`) — test the boundary exactly at 160 and just
  over, and confirm trimmed messages are still retrievable via RAG (i.e.
  trimming from active session shouldn't mean data loss, just a tier change).

### 5. Multi-provider transport (`llm_transport.py`)
- Ollama: async streaming vs the stateless manager call
  (`/api/generate` with `keep_alive: 0`) — confirm the stateless path
  never leaks into session state meant for the stateful path.
- Groq: native streaming vs the Pydantic non-streaming fallback path
  (used for reasoning-effort/DeepSeek models) — test that a model
  requiring the fallback path doesn't silently get routed through the
  streaming path instead.
- Provider failure/timeout on one provider — confirm it doesn't corrupt
  `_chat_lock` state such that the *next* request (possibly to a
  different provider) hangs.

### 6. Config-as-contract (`model_registry.py` / `models.json`)
- `supports_thinking`, `max_context_tokens`, `rag_budget` per model are
  read in multiple places (`prompt_builder`, `llm_transport`,
  `thinking_manager`, `memory_engine`). A single test that asserts all
  consumers see the same value for a given model_id would catch config
  drift bugs early — this is the same class of "silent, not crashy" bug
  as the sampling-params issue from earlier versions.

## Suggested order
Concurrency/locking → tag-parsing round-trip (server+client) → memory/ONNX
concurrency → thread freeze/thaw persistence → multi-provider transport →
config-consistency check.
This follows: process-crashing risks first, then silent-wrong-data risks,
then silent-slow/config-drift risks last.

(written by sonnet 5-high)