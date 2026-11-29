# OSIA

> **O.S.I.A.** — *On-device Sovereign Intent Agent*

OSIA started with a simple, annoying question: why does every AI assistant forget you the moment you switch models, close the tab, or run out of free credits?

It is a **local-first AI agent and desktop cockpit** built to run on consumer hardware, remember you across sessions and models, ingest and search large documents, and execute real OS/web tasks safely — without handing your data or your wallet to a cloud provider by default.

---

## Why OSIA exists

Building this meant living inside the constraints most AI demos quietly assume away: a single 12 GB consumer GPU (AMD RX 6700 XT over Vulkan), 16 GB system RAM, KV-cache invalidation killing multi-turn tool latency, and local models hallucinating tool formats nobody documented.

Everything in this repo is tuned and benchmarked under those exact hardware constraints. For the full architecture and every benchmark pass (including what failed and why), see:
- [`documentation/1_codebase_architecture_reference.md`](documentation/1_codebase_architecture_reference.md)
- [`documentation/10_benchmark_results.md`](documentation/10_benchmark_results.md)

---

## What it does (`v0.5.0`)

- **Local-first inference, optional cloud fallback.** Runs local GGUF models (**Gemma 4 12B QAT**, **Ternary-Bonsai-2.5 27B**) via KoboldCpp with parallel pre-warming, on-demand thinking toggle, and prefix-stable Jinja templates for KV-cache reuse across multi-turn tool calls. Optional BYOK cloud fallbacks (Google Gemini, Groq) are routed through a 3-stage semantic + RouteLLM auto-router.
- **Persistent 4-domain memory across models & threads.** Combines SQLite (structured ledger & recency) and ChromaDB (semantic vectors) using an in-process **Harrier-OSS-v1-0.6B (`Q8_0` GGUF)** embedder, bounded asymptotic RFM + MMR scoring, 2-pass breadth-then-depth packing, and chronological injection.
- **3-tier document ingestion & Parent-Child RAG.** Ingests PDFs, Office docs (`.docx`, `.pptx`, `.xlsx`), code, and images through a 4-tier parser cascade (`PyMuPDF4LLM` → `pdfplumber` → local `Docling` → optional `LlamaCloud` when Privacy Mode is OFF), with SHA-256 deduplication (`<4 ms` cache hits), hybrid SQLite FTS5 + ChromaDB RRF, lazy-loaded **ModernBERT INT8 ONNX** MaxP reranking, and thread-level message/document pinning.
- **Modular OS, Web & Media tools with a hard safety gate.** 17+ filesystem & batch transfer ops, AST + Pint unit/date math (`eval_math`), web search & URL fetching with SSRF protection and live citation pills, local media playback control (`music_ops`), and inline **Approve / Deny** confirmation cards for any destructive action (`delete_file`, `move_file`, `run_shell`, etc.).
- **Native Flutter Linux desktop UI.** Slate-obsidian + amber interface with a live portable hardware monitor in the sidebar (CPU, GPU, RAM, VRAM, GPU hotspot/junction temp, rolling mean TTFT), native GTK3 clipboard image paste (X11 & Wayland), draggable sidebar, Ctrl+scroll text zoom, inline LaTeX, and animated tool-call chains.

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

- **`flutter_ui/`** — Flutter desktop frontend (streaming chat, inline LaTeX, tool chains, hardware monitor, native GTK3 clipboard bridge).
- **`backend/`** — FastAPI + SSE server (`api.py`), orchestrator (`context_engine.py`), 3-stage router (`model_router.py`), memory & doc RAG engines (`memory_engine.py`, `doc_rag_engine.py`, `document_engine.py`, `onnx_reranker.py`), KoboldCpp lifecycle manager (`kobold_manager.py`), and portable telemetry (`hardware_monitor.py`).
- **`tools/`** — Modular tool packs (filesystem, batch transfer, shell, math/units, web search/fetch, music control, memory/doc search, safety confirmation gate).
- **`koboldcpp/`** — Prefix-stable Jinja templates (`*.jinja`); place KoboldCpp binary & `.gguf` weights here locally.
- **`benchmarks/`** — Reproducible BEIR & LongMemEval\_S evaluation harnesses + generated charts (`Graphs/`).
- **`tests/`** — Isolated `pytest` suite covering config contracts, DB/thread lifecycle, memory RAG, document pipeline, tool safety, KV cache guards, and streaming.

See [`SETUP.md`](SETUP.md) for installation, model setup, and running `./launch_osia.sh`.

---

## Status & Limitations

This is a solo project under active development. Expect rough edges and fast-moving refactors. Version numbers follow a personal scheme (`major` = big architectural overhaul, `minor` = features/fixes, `patch` = save-points) rather than strict semver.

## License

All rights reserved for now — no license granted. This will be revisited once the project is further along.

---
*OSIA — version 2.6.0 (local)*
