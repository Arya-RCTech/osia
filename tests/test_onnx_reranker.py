"""Tests for the pure-ONNX cross-encoder reranker and DocRAG integration."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import pytest

OSIA_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = OSIA_ROOT / "backend"
TOOLS_DIR = OSIA_ROOT / "tools"

for path_entry in (str(OSIA_ROOT), str(BACKEND_DIR), str(TOOLS_DIR)):
    if path_entry not in sys.path:
        sys.path.insert(0, path_entry)

import doc_rag_engine as doc_rag_engine_module
from doc_rag_engine import DocRAGEngine
from onnx_reranker import OnnxCrossEncoderReranker, get_doc_reranker, rerank_texts


def _get_process_rss_mb() -> float:
    """Return current process resident set size (VmRSS) in MiB cross-platform."""
    status_path = Path("/proc/self/status")
    if status_path.exists():
        for line in status_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    return int(parts[1]) / 1024.0
    try:
        import psutil  # type: ignore[import-untyped]
        return psutil.Process().memory_info().rss / (1024.0 * 1024.0)
    except Exception:
        return 0.0


class _FakeMemoryEngine:
    """Deterministic lightweight embedder for DocRAGEngine tests without Qwen3."""

    def _embed_batch(
        self,
        texts: List[str],
        is_query: bool = False,
        batch_size: int = 128,
        **kwargs,
    ) -> List[List[float]]:
        vectors: List[List[float]] = []
        for text in texts:
            lower = text.lower()
            if is_query:
                vectors.append([1.0, 0.0, 0.0, 0.0])
            elif "disclaimer" in lower or "glossary" in lower:
                # Deliberately highest cosine similarity (=1.0) to test reranker promotion.
                vectors.append([1.0, 0.0, 0.0, 0.0])
            elif "24.5%" in lower or "q4 financial targets" in lower:
                vectors.append([0.8, 0.6, 0.0, 0.0])
            else:
                vectors.append([0.0, 0.0, 1.0, 0.0])
        return vectors


class _FakeDBManager:
    """Minimal DBManager stub for testing tools/doc_memory_ops.search_document."""

    doc_record: Dict[str, Any] = {}

    def __init__(self, *args, **kwargs):
        self.current_thread_id = None

    def resolve_document_hash(self, file_hash: str) -> Dict[str, Any]:
        return dict(self.doc_record)

    def update_document_index_status(self, file_hash: str, is_indexed: bool, doc_map: str = "") -> None:
        return None

    def close(self) -> None:
        return None


def test_real_onnx_scoring_and_16_chunk_benchmark():
    """Verify real INT8 ONNX relevance ordering, RSS delta, and 16-chunk CPU latency."""
    reranker = OnnxCrossEncoderReranker(idle_unload_seconds=0.0)
    rss_before = _get_process_rss_mb()

    query = "How does OSIA prevent context overflow during document search?"
    passages = [
        "OSIA uses Parent-Child RAG with a 512-token cross-encoder reranker and returns top parent sections to avoid overflowing context.",
        "The cafeteria serves espresso, croissants, and seasonal fruit every Tuesday morning.",
        "The Pacific Ocean covers more than thirty percent of Earth's surface and reaches depths over ten kilometers.",
    ]

    t0 = time.perf_counter()
    scores = reranker.score(query, passages)
    first_call_ms = (time.perf_counter() - t0) * 1000.0
    rss_after = _get_process_rss_mb()

    print(
        f"\n[Test] Initial load+score (3 passages): {first_call_ms:.1f}ms | "
        f"scores={[round(s, 4) for s in scores]} | "
        f"RSS before={rss_before:.1f} MiB, after={rss_after:.1f} MiB (delta={rss_after - rss_before:+.1f} MiB)"
    )

    assert len(scores) == 3
    assert all(0.0 <= s <= 1.0 for s in scores)
    assert scores[0] > scores[1] + 0.25
    assert scores[0] > scores[2] + 0.25

    # Benchmark 16 realistic ~250-token child chunks.
    filler_sentence = (
        "Distributed storage engines replicate write-ahead logs across quorum nodes "
        "to ensure durability during regional network partitions and planned restarts. "
    )
    chunks_16 = [
        (filler_sentence * 10) + f"Chunk index {i}."
        for i in range(15)
    ]
    chunks_16.append(
        (filler_sentence * 8)
        + "OSIA prevents context overflow by reranking 16 child chunks and promoting only the top parent sections."
    )

    t_bench = time.perf_counter()
    bench_scores = reranker.score(query, chunks_16)
    bench_ms = (time.perf_counter() - t_bench) * 1000.0
    rss_post_bench = _get_process_rss_mb()

    print(
        f"[Test] 16x ~250-token child chunk benchmark: {bench_ms:.1f}ms | "
        f"top_score={max(bench_scores):.4f} | RSS={rss_post_bench:.1f} MiB"
    )

    assert len(bench_scores) == 16
    assert bench_scores[-1] == max(bench_scores)
    assert bench_ms < 3500.0

    reranker.unload()


def test_truncation_guardrail_over_2000_tokens():
    """Verify >2000-token documents are truncated cleanly at <=512 tokens without crashing."""
    reranker = OnnxCrossEncoderReranker(max_tokens=512, idle_unload_seconds=0.0)
    huge_doc = " ".join(["tokenword"] * 2400)

    reranker._ensure_loaded()
    assert reranker._tokenizer is not None
    enc = reranker._tokenizer.encode("short query", huge_doc)
    assert len(enc.ids) <= 512

    t0 = time.perf_counter()
    scores = reranker.score("short query", [huge_doc])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert len(scores) == 1
    assert 0.0 <= scores[0] <= 1.0
    assert elapsed_ms < 1500.0
    reranker.unload()


def test_lazy_load_unload_and_transparent_reload():
    """Verify is_loaded transitions False -> True -> False -> True cleanly."""
    reranker = OnnxCrossEncoderReranker(idle_unload_seconds=0.0)
    assert reranker.is_loaded is False

    first_scores = reranker.score_pairs("capital of France", ["Paris is the capital of France."])
    assert reranker.is_loaded is True
    assert len(first_scores) == 1

    reranker.unload()
    assert reranker.is_loaded is False

    second_scores = reranker.score("capital of France", ["Paris is the capital of France."])
    assert reranker.is_loaded is True
    assert abs(first_scores[0] - second_scores[0]) < 1e-6

    reranker.unload()
    assert reranker.is_loaded is False


def test_doc_rag_engine_ab_switch_and_promotion(tmp_path, monkeypatch):
    """Verify DocRAGEngine A/B switch, zero-load bypass, and MaxP parent promotion."""
    singleton = get_doc_reranker()
    if singleton.is_loaded:
        singleton.unload()

    engine = DocRAGEngine(
        db_path=str(tmp_path / "doc_index.db"),
        vector_dir=str(tmp_path / "doc_vectors"),
        memory_engine=_FakeMemoryEngine(),
        db_manager=_FakeDBManager(),
    )

    markdown_doc = (
        "# Overview & Glossary\n\n"
        "Disclaimer: Q4 operating margin target glossary entry. Q4 operating margin target definitions "
        "are maintained by corporate finance and do not specify the Q4 operating margin target figure.\n\n"
        "# Engineering Roadmap\n\n"
        "Database sharding and Kubernetes autoscaling improvements are scheduled for next year.\n\n"
        "# Q4 Financial Targets\n\n"
        "The Q4 operating margin target is 24.5%, driven by lower compute spend and higher enterprise renewals.\n"
    )
    file_hash = "abc123def456"
    engine.index_document(file_hash, markdown_doc, "q4_plan.md")

    query = "What is the Q4 operating margin target?"

    # 1. Explicit use_reranker=False: pure RRF baseline, singleton stays unloaded.
    res_off = engine.search(file_hash, query, top_k=3, use_reranker=False)
    assert res_off.reranked is False
    assert res_off.max_rerank_score is None
    assert singleton.is_loaded is False
    assert len(res_off.parent_chunks) >= 2
    assert res_off.parent_chunks[0]["heading"] == "Overview & Glossary"
    assert "rerank_score" not in res_off.parent_chunks[0]

    # 2. Explicit use_reranker=True: promotes Q4 Financial Targets to rank 1.
    res_on = engine.search(file_hash, query, top_k=3, use_reranker=True)
    assert res_on.reranked is True
    assert res_on.max_rerank_score is not None
    assert singleton.is_loaded is True
    assert res_on.parent_chunks[0]["heading"] == "Q4 Financial Targets"
    assert "rerank_score" in res_on.parent_chunks[0]

    # 3. Module-level A/B switch ENABLE_DOC_RERANKER = False disables reranking when use_reranker=None.
    singleton.unload()
    monkeypatch.setattr(doc_rag_engine_module, "ENABLE_DOC_RERANKER", False)
    res_flag_off = engine.search(file_hash, query, top_k=3)
    assert res_flag_off.reranked is False
    assert res_flag_off.max_rerank_score is None
    assert singleton.is_loaded is False


def test_search_document_tool_surfaces_rerank_fields(tmp_path, monkeypatch):
    """Verify tools/doc_memory_ops.search_document surfaces reranked and max_rerank_score."""
    import db_manager as db_manager_module
    import doc_memory_ops

    md_file = tmp_path / "notes.md"
    md_text = (
        "# Glossary\n\n"
        "Disclaimer: Q4 operating margin target definitions are listed elsewhere.\n\n"
        "# Q4 Financial Targets\n\n"
        "The Q4 operating margin target is 24.5% for the fiscal quarter.\n"
    )
    md_file.write_text(md_text, encoding="utf-8")

    file_hash = "deadbeef1234"
    _FakeDBManager.doc_record = {
        "file_hash": file_hash,
        "original_filename": "notes.md",
        "location": str(md_file),
    }

    temp_engine = DocRAGEngine(
        db_path=str(tmp_path / "doc_index.db"),
        vector_dir=str(tmp_path / "doc_vectors"),
        memory_engine=_FakeMemoryEngine(),
        db_manager=_FakeDBManager(),
    )
    temp_engine.index_document(file_hash, md_text, "notes.md")

    monkeypatch.setattr(db_manager_module, "DBManager", _FakeDBManager)
    monkeypatch.setattr(doc_rag_engine_module, "doc_rag_engine", temp_engine)
    monkeypatch.setattr(doc_rag_engine_module, "ENABLE_DOC_RERANKER", True)

    out = doc_memory_ops.search_document(
        query="What is the Q4 operating margin target?",
        file_hash=file_hash,
        top_k=2,
    )

    assert out["ok"] is True
    assert out["reranked"] is True
    assert isinstance(out["max_rerank_score"], float)
    assert len(out["results"]) >= 1
    assert "rerank_score" in out["results"][0]
    assert out["results"][0]["heading"] == "Q4 Financial Targets"

    # Also verify helper rerank_texts works and clean up singleton.
    helper_scores = rerank_texts("capital of France", ["Paris is the capital.", "Bananas are yellow."])
    assert len(helper_scores) == 2
    assert helper_scores[0] > helper_scores[1]
    get_doc_reranker().unload()


def test_doc_rag_defaults_and_post_rerank_maxp_dedup(tmp_path, monkeypatch):
    """Verify locked retrieval defaults and post-rerank MaxP parent collapse."""
    import memory_engine as memory_engine_module

    assert doc_rag_engine_module.DEFAULT_DENSE_WEIGHT == 0.55
    assert doc_rag_engine_module.DEFAULT_FTS_WEIGHT == 0.45
    assert doc_rag_engine_module.RERANK_CANDIDATE_CHILDREN == 12
    assert doc_rag_engine_module.PRE_RRF_LANE_TOP_K == 50
    assert (
        memory_engine_module.QWEN3_QUERY_INSTRUCTION
        == "Given a web search query, retrieve relevant passages that answer the query"
    )

    engine = DocRAGEngine(
        db_path=str(tmp_path / "doc_index.db"),
        vector_dir=str(tmp_path / "doc_vectors"),
        memory_engine=_FakeMemoryEngine(),
        db_manager=_FakeDBManager(),
    )

    # Multi-chunk parent where the true answer lives in a later child chunk;
    # post-rerank MaxP lets the cross-encoder score all top-ranked child chunks
    # and promotes the parent by its max child score.
    long_filler = (
        "Disclaimer glossary entry regarding Q4 operating margin target definitions and policy. "
        * 35
    )
    markdown_doc = (
        f"# Overview & Glossary\n\n{long_filler}\n\n"
        "Final appendix note: confirmed Q4 operating margin target is 24.5%.\n\n"
        "# Engineering Roadmap\n\n"
        "Database sharding and Kubernetes autoscaling improvements are scheduled.\n"
    )
    file_hash = "maxp_test_hash"
    engine.index_document(file_hash, markdown_doc, "maxp_test.md")

    scored_passages_seen: List[str] = []

    class _RecordingReranker:
        def score(self, query: str, passages: List[str]) -> List[float]:
            scored_passages_seen.extend(passages)
            return [0.95 if "24.5%" in p else 0.10 for p in passages]

    import onnx_reranker as onnx_reranker_module

    monkeypatch.setattr(onnx_reranker_module, "get_doc_reranker", lambda: _RecordingReranker())

    res = engine.search(
        file_hash,
        "What is the Q4 operating margin target?",
        top_k=2,
        use_reranker=True,
        rerank_top_n=12,
    )
    assert res.reranked is True
    # Multiple child chunks of Overview & Glossary enter the reranker (no pre-dedup)
    assert len(scored_passages_seen) >= 2
    assert any("24.5%" in p for p in scored_passages_seen)
    # Collapsed post-rerank by parent_id using max child score (0.95)
    assert res.parent_chunks[0]["heading"] == "Overview & Glossary"
    assert res.parent_chunks[0]["rerank_score"] == 0.95
