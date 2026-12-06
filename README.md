# OSIA

> **O.S.I.A.** — *On-device Sovereign Intent Agent*

OSIA started with a simple, annoying question: why does every AI assistant forget you the moment you switch models, close the tab, or run out of free credits?

It is a **local-first AI agent and desktop cockpit** built to run on consumer hardware, remember you across sessions and models, ingest and search large documents, and execute real OS/web tasks safely — without handing your data or your wallet to a cloud provider by default.

---

## Why OSIA exists

Building this meant living inside the constraints most AI demos quietly assume away: a single 12 GB consumer GPU (AMD RX 6700 XT over Vulkan), 16 GB system RAM, KV-cache invalidation killing multi-turn tool latency, and local models hallucinating tool formats nobody documented.

Everything in this repo is tuned and benchmarked under those exact hardware constraints. For the full architecture, Windows ROCm port details, and every benchmark pass (including what failed and why), see:
- [`documentation/1_codebase_architecture_reference.md`](documentation/1_codebase_architecture_reference.md) — Base Linux architecture & complete subsystem reference
- [`documentation/2_codebase_windows.md`](documentation/2_codebase_windows.md) — Cross-platform & Windows ROCm architecture, `llama-server` migration, encrypted vault, and recent tool upgrades
- [`documentation/10_benchmark_results.md`](documentation/10_benchmark_results.md) — Full BEIR & LongMemEval\_S benchmark tables and methodology
- [`SETUP.md`](SETUP.md) — Cross-platform installation, model setup, and launcher instructions

---

## What it does (`v2.6.0` Linux / `v0.8.2` Windows)

- **Local-first inference, optional cloud fallback.** Runs local GGUF models (**Gemma 4 12B QAT**, **Ternary-Bonsai-2.5 27B** with vision `mmproj`) via **ROCm `llama-server`** (with legacy KoboldCpp fallback), parallel pre-warming, on-demand thinking toggle, Gen 4 SSD KV/DeltaNet slot caching (`--slot-save-path`), and prefix-stable Jinja templates for near-100% KV-cache reuse across multi-turn tool calls. Optional BYOK cloud fallbacks (Google Gemini, Groq) are routed through a 3-stage semantic + RouteLLM auto-router.
- **Persistent 4-domain memory across models & threads.** Combines SQLite (structured ledger & recency) and ChromaDB (semantic vectors) using a local **Harrier-OSS-v1-0.6B (`Q8_0` GGUF)** embedder (in-process on Linux, `llama-server --embedding` CPU sidecar on Windows), bounded asymptotic RFM + MMR scoring, 2-pass breadth-then-depth packing, and chronological injection.
- **3-tier document ingestion & Parent-Child RAG.** Ingests PDFs, Office docs (`.docx`, `.pptx`, `.xlsx`), code, and images through a 4-tier parser cascade (`PyMuPDF4LLM` → `pdfplumber` → local `Docling` → optional `LlamaCloud` when Privacy Mode is OFF), with SHA-256 deduplication (`<4 ms` cache hits), hybrid SQLite FTS5 + ChromaDB RRF, lazy-loaded **ModernBERT INT8 ONNX** MaxP reranking, deterministic page/question range lookup, and thread-level message/document pinning.
- **Modular OS, Web & Media tools with a hard safety gate.** 17+ cross-platform filesystem & batch transfer ops, AST + Pint unit/date math (`eval_math`), STEM/math-aware web search & URL fetching (paywall filtering, StackExchange API fast-path, LaTeX/MathML/Parsoid preservation, SSRF guard, stemmed BM25 focus slicing, live citation pills), non-hijacking VLC media queue control (`music_ops`), and inline **Approve / Deny** confirmation cards for any destructive action (`delete_file`, `move_file`, `run_shell`, etc.).
- **Native Flutter desktop UI (Linux & Windows).** Slate-obsidian + amber interface with a zero-`.env` **Settings & Encrypted Secrets Vault** screen, live portable hardware monitor in the sidebar (CPU, GPU, RAM, VRAM, AMD ADL2/sysfs GPU hotspot temp, rolling mean TTFT), native GTK3/Win32 clipboard image paste, draggable sidebar, Ctrl+scroll text zoom (`1.10x` base zoom), inline LaTeX, and animated tool-call chains.

---

## Major Windows & Cross-Platform Changes (`v0.8.2`)

Full implementation details live in [`documentation/2_codebase_windows.md`](documentation/2_codebase_windows.md). Highlights of what changed in this release:

- **ROCm `llama-server` Migration (`backend/llama_server_manager.py`):** Replaced KoboldCpp as the primary local inference engine using `lemonade-sdk/llamacpp-rocm` (`gfx103X`). On an undervolted RX 6700 XT (12 GB), Gemma 4 12B cold prefill jumped from `~152 T/s` (Win Vulkan) to **`~621 T/s`** (`~4.9 s` boot), Ternary-Bonsai-2.5 27B hit **`~295 T/s`**, and `--cache-ram 0 --ctx-checkpoints 1` eliminated system RAM creep across turns. CPU embeddings (`Harrier-OSS-0.6B`, port `5003`, `~2.8 s` boot) and `Unlimited-OCR` also run on `llama-server`.
- **Gen 4 SSD KV/DeltaNet Slot Cache (`database/slot_cache/`):** Warm thread states restore from SSD in `~0.3–0.6 s` with `last_db_msg_id` cross-model safety and a configurable LRU disk cap (default `2 GB`) with live usage readout and one-click clear in Settings.
- **Zero-`.env` Encrypted Secrets Vault & Settings UI (`backend/secrets_vault.py`, `backend/app_settings.py`):** API keys (Gemini, Groq, Tavily, LlamaCloud) are encrypted at rest (Windows DPAPI / AES-256-GCM) and managed from the Flutter Settings page with instant client hot-reload — no plaintext `.env` required.
- **Prefix Stability & Transport Hardening:** Persistent loopback `httpx.AsyncClient` eliminates per-request Windows SSL cert-store overhead (~195 ms/call); unconditional `<|think|>` / thought-channel Jinja formatting keeps Gemma 4 and Bonsai at `99.9–100%` warm KV reuse across tool turns; Bonsai uses Qwen3.8 recommended sampling (`--min-p 0`, `repeat_penalty=1.0`, medium reasoning).
- **Windows Hardware Telemetry & Desktop Polish:** AMD ADL2 GPU junction/hotspot temp + VRAM monitoring (`hardware_monitor.py`), Win32 clipboard image paste, `launch_osia.bat` / PowerShell support, and Windows-safe paths/protected roots across all filesystem & shell tools.
- **Hardened Web Research & VLC Queue Fix:** `tools/web_ops.py` now filters hard-paywall homework mills, fast-paths StackExchange Q&A via v2.3 API with intact LaTeX, preserves Wikipedia Parsoid/MathJax/KaTeX equations, rejects JS/anti-bot interstitials, relaxes empty queries, and uses stemmed BM25 focus slicing; `tools/music_ops.py` fixes VLC RC `play state: 3` detection so queuing songs never interrupts the currently playing track.

---

## Benchmarks (Consumer Hardware: Ryzen 5 5600 + RX 6700 XT 12 GB + 16gb DDR4 RAM)

All retrieval and local QA runs below were executed **100% on-device** using OSIA's production retrieval config (`0.55` dense / `0.45` FTS5 RRF, `fetch_k = 50`, `rerank_top_n = 12` ModernBERT INT8 MaxP) and `Harrier-OSS-v1-0.6B` (`Q8_0` GGUF).

| Benchmark | Metric | OSIA (Local) | Reference Baselines |
| :--- | :--- | ---: | :--- |
| **BEIR / SciFact**<br>*(5,183 science docs, 300 queries)* | NDCG@10<br>Recall@10<br>MRR@10 | **0.7560**<br>**0.8781**<br>**0.7250** | BM25: `0.665`<br>OpenAI `emb-3-large` (cloud, 3072-d): `~0.76` |
| **BEIR / NFCorpus**<br>*(3,633 medical docs, 323 queries)* | NDCG@10<br>NDCG@1<br>MRR@10 | **0.3631**<br>**0.4737**<br>**0.5743** | BM25: `0.325`<br>OpenAI `emb-3-large`: `~0.42` |
| **BEIR / FiQA-2018**<br>*(57,638 finance posts, 648 queries)* | NDCG@10<br>Recall@10<br>MRR@10 | **0.4213**<br>**0.4794**<br>**0.5163** | BM25: `0.236`<br>OpenAI `emb-3-large`: `~0.55` |
| **LongMemEval\_S — Stage 1**<br>*(Retrieval, n=100, 23,633 turns, 1,500-tok budget)* | Session Recall<br>Hit@Any Session<br>Hit@All Sessions<br>Turn Recall | **95.9%**<br>**98.8%**<br>**87.5%**<br>**79.6%** | `p50` latency: **72.9 ms**<br>*(vs. stuffing ~115k tokens into cloud full-context)* |
| **LongMemEval\_S — Stage 2\***<br>*(End-to-End QA, n=100, local Gemma 4 12B QAT, 2,000-tok budget)* | Overall Accuracy<br>Knowledge Update<br>Information Extraction<br>Abstention (No Hallucination) | **67.0%**<br>**80.0%**<br>**70.0%**<br>**100.0%** *(0% halluc.)* | GPT-4o Full-Context (~115k tok): `60.6%–64.0%`<br>GPT-4o Oracle ceiling: `~87.0%` |

*\*Note: Stage 2 End-to-End QA (`67.0%`) was measured on the previous `Qwen3-Embedding-0.6B` baseline (`89.2%` Stage 1 session recall). A full Stage 2 re-run on the upgraded `Harrier-OSS-v1-0.6B` retriever (`95.9%` session recall / `79.6%` turn recall) is next.*

### Highlighted Charts

<p align="center">
  <img src="benchmarks/Graphs/01_BEIR_NDCG10_BM25_Qwen_Harrier.png" alt="BEIR NDCG@10: BM25 vs Qwen3 vs Harrier-OSS 0.6B" width="88%" />
</p>

<p align="center">
  <img src="benchmarks/Graphs/05_LongMemEval_Overall_Session_Metrics.png" alt="LongMemEval_S Stage 1 Overall Session Metrics" width="88%" />
</p>

All 10 benchmark plots live in [`benchmarks/Graphs/`](benchmarks/Graphs/), and full tables/methodology are in [`documentation/10_benchmark_results.md`](documentation/10_benchmark_results.md).

---

## Architecture & Repository Layout

- **`flutter_ui/`** — Flutter desktop frontend for Linux & Windows (streaming chat, Settings & vault UI, inline LaTeX, tool chains, hardware monitor, native GTK3/Win32 clipboard bridge).
- **`backend/`** — FastAPI + SSE server (`api.py`), orchestrator (`context_engine.py`), 3-stage router (`model_router.py`), memory & doc RAG engines (`memory_engine.py`, `doc_rag_engine.py`, `document_engine.py`, `onnx_reranker.py`), primary `llama-server` & legacy KoboldCpp managers (`llama_server_manager.py`, `kobold_manager.py`), encrypted vault & settings (`secrets_vault.py`, `app_settings.py`), and cross-platform telemetry (`hardware_monitor.py`).
- **`tools/`** — Modular tool packs (filesystem, batch transfer, shell, math/units, STEM-ready web search/fetch, VLC music control, memory/doc search, safety confirmation gate).
- **`llm_models/`** — Prefix-stable Jinja templates (`gemma4_prefix_stable.jinja`, `bonsai_prefix_stable.jinja`); place `.gguf` weights & `mmproj` files here locally (`llama_rocm/` holds the Windows ROCm `llama-server` build).
- **`documentation/`** — Architecture references ([Linux baseline](documentation/1_codebase_architecture_reference.md), [Windows & ROCm architecture](documentation/2_codebase_windows.md)), cross-platform plan, and [benchmark results](documentation/10_benchmark_results.md).
- **`benchmarks/`** — Reproducible BEIR & LongMemEval\_S evaluation harnesses + generated charts (`Graphs/`).
- **`tests/`** — Isolated `pytest` suite covering config contracts, DB/thread lifecycle, encrypted vault, memory RAG, document pipeline, web/music packs, tool safety, KV cache guards, and streaming.

See [`SETUP.md`](SETUP.md) for full installation, model setup, and launcher instructions.

---

## Getting Started (Quick Start — Windows & Linux)

No Flutter SDK is required on Windows if you use the prebuilt UI release pack — all Python backend & tool files stay native and editable:

1. **Clone & install Python backend:**
   ```powershell
   git clone https://github.com/Arya-RCTech/osia.git
   cd osia
   python -m venv venv
   .\venv\Scripts\Activate.ps1        # Linux: source venv/bin/activate
   pip install -r requirements.txt
   ```
2. **Add the Desktop UI:** Download `osia_flutter_windows_x64.zip` from **Releases** and extract it into `osia/release/` (so `release/osia_flutter.exe` exists), or build from source with `flutter build windows --release`.
3. **Add `llama-server`:**
   - **NVIDIA CUDA (e.g., RTX 4050/4070):** Extract the Windows CUDA build from [`ggml-org/llama.cpp` Releases](https://github.com/ggml-org/llama.cpp/releases) into `llama_server/`.
   - **AMD ROCm (RX 6000/7000):** Extract the `gfx103X`/`gfx110X` build from [`lemonade-sdk/llamacpp-rocm` Releases](https://github.com/lemonade-sdk/llamacpp-rocm/releases) into `llama_rocm/`.
4. **Add GGUF weights to `llm_models/`:** Download `harrier-oss-v1-0.6b.Q8_0.gguf` (required local embedder) and your chosen chat GGUF(s) — see [`llm_models/README.md`](llm_models/README.md) for links & 6 GB / 12 GB VRAM options. Missing local models are automatically hidden from the UI dropdown.
5. **Launch & configure:** Run `launch_osia.bat` / `.\launch_osia.ps1` (or `./launch_osia.sh` on Linux), then open **Settings** in the app to add optional cloud API keys (stored encrypted in `database/secrets.vault`) and set your user profile.

---

## Status & Limitations

This is a solo project under active development. Expect rough edges and fast-moving refactors. Version numbers follow a personal scheme (`major` = big architectural overhaul, `minor` = features/fixes, `patch` = save-points) rather than strict semver.

## License

All rights reserved for now — no license granted. This will be revisited once the project is further along.

---
*OSIA — version 2.6.0 (release linux)/0.8.2 (windows release)*
