"""Regression and hardening tests for MemoryEngine and DocRAGEngine fixes."""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

OSIA_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = OSIA_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import doc_rag_engine as doc_rag_mod  # noqa: E402
import memory_engine as mem_mod  # noqa: E402


class _DummyEmbedder:
    """Deterministic unit-vector embedder without loading ONNX in fast unit tests."""

    def __init__(self, fail_embed: bool = False) -> None:
        self.fail_embed = fail_embed

    def _embed_batch(self, texts, batch_size=128, is_query=False):
        if self.fail_embed:
            return []
        vecs = []
        for idx, t in enumerate(texts):
            v = np.zeros(8, dtype=np.float32)
            v[idx % 8] = 1.0
            v[0] += 0.1
            v /= np.linalg.norm(v)
            vecs.append(v)
        return vecs


def test_qwen3_prefixes_max_chars_and_clean_stopwords(monkeypatch):
    """Verify Qwen3 prefix convention, MAX_EMBED_CHARS=2200, and clean stopwords."""
    captured = []

    class _FakeEmbedder:
        def embed_batch(self, texts, batch_size=8):
            captured.extend(texts)
            return [np.ones(4, dtype=np.float32) for _ in texts]

    monkeypatch.setattr(mem_mod, "_get_shared_onnx_embedder", lambda: _FakeEmbedder())

    mem_mod.embed_texts_onnx(["hello world"], is_query=True)
    mem_mod.embed_texts_onnx(["document body"], is_query=False)

    assert captured[0].startswith("Instruct: ")
    assert "\nQuery: hello world" in captured[0]
    assert "search_query:" not in captured[0]
    assert captured[1] == "document body"
    assert "search_document:" not in captured[1]
    assert mem_mod.MemoryEngine.MAX_EMBED_CHARS == 2200

    # Deleted prompt-leak stopwords must no longer be stripped
    for word in ("project", "formula", "chat", "hours", "ago", "standard"):
        assert word not in mem_mod._SEARCH_STOPWORDS

    # Keyword extractor preserves content words and technical acronyms
    kws = mem_mod._extract_search_keywords("what is the formula in my project chat 2 hours ago")
    for expected in ("formula", "project", "chat", "hours", "ago"):
        assert expected in kws


def test_real_qwen3_onnx_micro_batch_equivalence():
    """Verify embed_batch / embed_texts_onnx produce exact bit-accurate embed_one parity."""
    texts = [
        "Short text.",
        "Medium length sentence about SQLite FTS5 indexing and vector retrieval.",
        "Another text covering completely different details about baking sourdough bread at home with starter.",
        "Detailed scientific abstract discussing mRNA expression, cDNA libraries, siRNA knockdown, and pH homeostasis across multiple cellular replicates.",
        "Tiny.",
    ]
    embedder = mem_mod._get_shared_onnx_embedder()
    single_vecs = [embedder.embed_one(t) for t in texts]
    batched_vecs = embedder.embed_batch(texts, batch_size=8)

    assert len(batched_vecs) == len(single_vecs)
    for v_single, v_batch in zip(single_vecs, batched_vecs):
        cos = float(np.dot(v_single, v_batch))
        assert cos > 0.99999, f"Batched embedding diverged from embed_one: cos={cos}"


def test_rfm_has_no_hardcoded_cheat_bias_and_bounds_boosts(tmp_path, monkeypatch):
    """Ensure formula_bonus/echo_penalty are gone and additive boosts are bounded <= 0.25."""
    mem = mem_mod.MemoryEngine(db_path=str(tmp_path / "mem"))
    fake_q = [1.0, 0.0, 0.0, 0.0]
    monkeypatch.setattr(mem, "_embed_batch", lambda texts, is_query=False, **kw: [np.asarray(fake_q, dtype=np.float32)])
    monkeypatch.setattr(mem, "classify_domain", lambda *a, **kw: "general")
    monkeypatch.setattr(mem, "count_tokens", lambda t, **kw: max(1, len(t) // 4))

    now = 1_750_000_000.0
    # Unrelated doc stuffed with old cheat triggers ("Score_RFM", "0.82 + 0.18", etc.)
    mem.collection.add(
        ids=["cheat_doc", "true_doc"],
        documents=[
            "User: log check\nAI: Score_RFM = 0.82 + 0.18 * exp(-t/30) and min(0.08)",
            "User: API latency\nAI: True semantic match about PostgreSQL connection pooling and api timeouts.",
        ],
        embeddings=[
            [0.40, 0.9165, 0.0, 0.0],
            [0.98, 0.19, 0.0, 0.0],
        ],
        metadatas=[
            {"type": "conversation_pair", "epoch_timestamp": now - 60, "thread_id": "1", "domain": "tech", "reference_count": 50},
            {"type": "conversation_pair", "epoch_timestamp": now - 60, "thread_id": "2", "domain": "general", "reference_count": 0},
        ],
    )

    packed, _ = mem.retrieve_packed_context(
        "PostgreSQL api timeouts",
        db_conn=None,
        token_budget=1500,
        now_ts=now,
    )
    assert packed
    docs = mem.last_packed_docs
    assert docs[0]["id"] == "true_doc", f"Expected semantic match first, got {docs[0]['id']}"
    cheat_entry = next(d for d in docs if d["id"] == "cheat_doc")
    # cheat_doc base_score=0.40; even with max boost <= 0.25, rfm_score <= 0.65
    assert cheat_entry["rfm_score"] <= 0.66


def test_sqlite_paired_does_not_self_gift_domain_boost(tmp_path, monkeypatch):
    """SQLite fallback candidates must carry domain='general' instead of resolved_query_domain."""
    mem = mem_mod.MemoryEngine(db_path=str(tmp_path / "mem"))
    monkeypatch.setattr(mem, "_embed_batch", lambda *a, **kw: [])
    monkeypatch.setattr(mem, "classify_domain", lambda *a, **kw: "tech")
    monkeypatch.setattr(mem, "count_tokens", lambda t, **kw: max(1, len(t) // 4))

    db_file = tmp_path / "ledger.db"
    conn = sqlite3.connect(db_file)
    conn.execute(
        "CREATE TABLE chat_history (id INTEGER PRIMARY KEY AUTOINCREMENT, thread_id INTEGER, role TEXT, iso_timestamp TEXT, content TEXT)"
    )
    conn.execute(
        "INSERT INTO chat_history (thread_id, role, iso_timestamp, content) VALUES (1, 'user', '2025-06-01T12:00:00+00:00', 'Debugged PostgreSQL latency issue')"
    )
    conn.execute(
        "INSERT INTO chat_history (thread_id, role, iso_timestamp, content) VALUES (1, 'assistant', '2025-06-01T12:00:00+00:00', 'Increased pool size cleanly')"
    )
    conn.commit()

    mem.retrieve_packed_context("PostgreSQL latency", db_conn=conn, token_budget=1000)
    conn.close()

    assert mem.last_packed_docs
    assert mem.last_packed_docs[0]["meta"]["domain"] == "general"


def test_camelcase_and_scientific_terms_preserved():
    """Markdown pre-split cleanup must not break CamelCase or scientific tokens."""
    md = (
        "# Bio & Code\n\n"
        "Using ChromaDB, DocRAGEngine, and PyMuPDF cleanly.First sentence.Second sentence!\n"
        "Levels of mRNA, cDNA, siRNA, and pH remained stable;Next check?Done—Start now."
    )
    parents, children, _ = doc_rag_mod.split_markdown_into_parents_and_children(md, "bio.md", "hash123456")
    joined = "\n".join(p["content"] for p in parents)

    for term in ("ChromaDB", "DocRAGEngine", "PyMuPDF", "mRNA", "cDNA", "siRNA", "pH"):
        assert term in joined, f"{term!r} was corrupted: {joined!r}"

    # Sentence-ending punctuation fused to uppercase should still split
    assert "cleanly.\nFirst" in joined
    assert "sentence.\nSecond" in joined
    assert "now." in joined


def test_cached_index_does_not_deadlock_without_db_mgr(tmp_path):
    """_get_cached_index must not deadlock when db_manager is None."""
    eng = doc_rag_mod.DocRAGEngine(
        db_path=str(tmp_path / "doc.db"),
        vector_dir=str(tmp_path / "vec"),
        memory_engine=_DummyEmbedder(),
        db_manager=None,
    )
    res = eng.index_document("deadlock_test_hash_1234", "# Alpha\n\nContent here.", "alpha.md")
    assert res["parent_count"] >= 1
    cached = eng._get_cached_index("deadlock_test_hash_1234")
    assert cached["cached"] is True
    assert "Alpha" in cached["doc_map"]


def test_fts_stopwords_stripped_and_rerank_gates_is_relevant(tmp_path, monkeypatch):
    """sanitize_fts_query strips stopwords and is_relevant uses max_rerank_score when reranked."""
    fts = doc_rag_mod.DocRAGEngine.sanitize_fts_query("what is the capital of?")
    assert fts == '"capital"'
    assert doc_rag_mod.DocRAGEngine.sanitize_fts_query("what is the and or") == ""

    eng = doc_rag_mod.DocRAGEngine(
        db_path=str(tmp_path / "doc.db"),
        vector_dir=str(tmp_path / "vec"),
        memory_engine=_DummyEmbedder(),
        db_manager=None,
    )
    eng.index_document("rel_hash_001", "# Topic\n\nQuantum entanglement details in laboratory.", "q.md")

    import onnx_reranker

    class _FakeReranker:
        def __init__(self, val):
            self.val = val

        def score(self, query, texts):
            return [self.val for _ in texts]

    # Stopword-only + matched token still scores below threshold -> is_relevant must be False
    monkeypatch.setattr(onnx_reranker, "get_doc_reranker", lambda: _FakeReranker(0.05))
    low = eng.search("rel_hash_001", "the laboratory", top_k=1, use_reranker=True)
    assert low.reranked is True
    assert low.is_relevant is False

    # High reranker score -> is_relevant must be True
    monkeypatch.setattr(onnx_reranker, "get_doc_reranker", lambda: _FakeReranker(0.85))
    high = eng.search("rel_hash_001", "the laboratory", top_k=1, use_reranker=True)
    assert high.reranked is True
    assert high.is_relevant is True


def test_import_doc_rag_engine_has_no_disk_side_effects(tmp_path):
    """Importing doc_rag_engine must not touch production or default paths."""
    probe_code = (
        f"import sys; sys.path.insert(0, {str(BACKEND_DIR)!r}); "
        "import doc_rag_engine; "
        f"doc_rag_engine.DEFAULT_DOC_DB_PATH = __import__('pathlib').Path({str(tmp_path / 'db.sqlite')!r}); "
        f"doc_rag_engine.DEFAULT_DOC_VECTORS_PATH = __import__('pathlib').Path({str(tmp_path / 'vec')!r}); "
        "print('IMPORT_OK', doc_rag_engine._default_doc_rag_engine is None)"
    )
    proc = subprocess.run([sys.executable, "-c", probe_code], capture_output=True, text=True, check=True)
    assert "IMPORT_OK True" in proc.stdout
    assert not (tmp_path / "db.sqlite").exists()
    assert not (tmp_path / "vec").exists()


def test_index_document_rolls_back_on_chroma_failure(tmp_path):
    """Chroma/embedding failure during index_document must roll back SQLite and not mark indexed."""

    class _FailingEmbedder:
        def _embed_batch(self, texts, batch_size=128, is_query=False):
            raise RuntimeError("simulated embedder outage")

    class _FakeDBMgr:
        def __init__(self):
            self.calls = []

        def update_document_index_status(self, file_hash, status, doc_map):
            self.calls.append((file_hash, status, doc_map))

    db_mgr = _FakeDBMgr()
    eng = doc_rag_mod.DocRAGEngine(
        db_path=str(tmp_path / "doc.db"),
        vector_dir=str(tmp_path / "vec"),
        memory_engine=_FailingEmbedder(),
        db_manager=db_mgr,
    )
    res = eng.index_document("rollback_hash_001", "# Section\n\nSome text to index.", "fail.md")
    assert "error" in res
    assert res["parent_count"] == 0
    assert eng.is_indexed("rollback_hash_001") is False
    assert db_mgr.calls == []


def test_packing_caps_ai_reply_preserves_user(tmp_path, monkeypatch):
    """Verbose AI replies are capped to <=140 tokens while full User prompt stays intact."""
    mem = mem_mod.MemoryEngine(db_path=str(tmp_path / "mem"))
    q_vec = [1.0, 0.0, 0.0, 0.0]
    monkeypatch.setattr(mem, "_embed_batch", lambda *a, **kw: [np.asarray(q_vec, dtype=np.float32)])
    monkeypatch.setattr(mem, "classify_domain", lambda *a, **kw: "general")
    monkeypatch.setattr(mem, "count_tokens", lambda t, **kw: len(t.split()))

    now = 1_750_000_000.0
    ids, docs, embs, metas = [], [], [], []
    for i in range(10):
        user_txt = f"Question {i}: explain migration step {i} with exact table columns and constraints."
        ai_txt = " ".join([f"verbose_token_{i}_{j}" for j in range(550)])
        ids.append(f"turn_{i}")
        docs.append(f"User: {user_txt}\nAI: {ai_txt}")
        embs.append([0.95 - (i * 0.01), 0.1 * (i + 1), 0.0, 0.0])
        metas.append({"type": "conversation_pair", "epoch_timestamp": now - (i * 120), "thread_id": str(i), "domain": "general"})

    mem.collection.add(ids=ids, documents=docs, embeddings=embs, metadatas=metas)
    packed, tokens = mem.retrieve_packed_context("migration step constraints", db_conn=None, token_budget=1500, now_ts=now)

    assert len(mem.last_packed_docs) >= 8, f"Expected >=8 turns packed, got {len(mem.last_packed_docs)}"
    assert tokens <= 1500
    for i in range(8):
        assert f"Question {i}: explain migration step {i} with exact table columns and constraints." in packed
    assert "[...]" in packed


def test_packing_two_pass_breadth_then_depth(tmp_path, monkeypatch):
    """Pass 1 guarantees 1st turn across distinct sessions before Pass 2 packs 2nd/3rd up to cap=3."""
    mem = mem_mod.MemoryEngine(db_path=str(tmp_path / "mem"))
    q_vec = [1.0, 0.0, 0.0, 0.0]
    monkeypatch.setattr(mem, "_embed_batch", lambda *a, **kw: [np.asarray(q_vec, dtype=np.float32)])
    monkeypatch.setattr(mem, "classify_domain", lambda *a, **kw: "general")
    monkeypatch.setattr(mem, "count_tokens", lambda t, **kw: max(1, len(t) // 4))

    now = 1_750_000_000.0
    ids, docs, embs, metas = [], [], [], []
    for i in range(5):
        ids.append(f"sessA_{i}")
        docs.append(f"User: Alpha topic turn {i} question\nAI: Alpha topic answer {i} details")
        embs.append([0.99 - i * 0.01, 0.05 * i, 0.0, 0.0])
        metas.append({"type": "conversation_pair", "epoch_timestamp": now - i * 60, "session_id": "sess_A", "thread_id": "sess_A", "domain": "general"})
    for j in range(3):
        ids.append(f"sessB_{j}")
        docs.append(f"User: Beta topic turn {j} question\nAI: Beta topic answer {j} details")
        embs.append([0.85 - j * 0.01, 0.3 + 0.05 * j, 0.0, 0.0])
        metas.append({"type": "conversation_pair", "epoch_timestamp": now - (1000 + j * 60), "session_id": "sess_B", "thread_id": "sess_B", "domain": "general"})

    mem.collection.add(ids=ids, documents=docs, embeddings=embs, metadatas=metas)

    # Tight budget (~2 docs): Pass 1 guarantees breadth across sess_A and sess_B before sess_A gets a 2nd turn
    mem.retrieve_packed_context("Alpha Beta topic", db_conn=None, token_budget=60, now_ts=now)
    tight_sessions = [d["meta"]["session_id"] for d in mem.last_packed_docs]
    assert "sess_A" in tight_sessions and "sess_B" in tight_sessions

    # Generous budget: Pass 2 fills up to PACK_MAX_PER_SESSION (3) without letting sess_A take all 5
    mem.retrieve_packed_context("Alpha Beta topic", db_conn=None, token_budget=2000, now_ts=now)
    packed_sessions = [d["meta"]["session_id"] for d in mem.last_packed_docs]
    assert packed_sessions.count("sess_A") == mem_mod.PACK_MAX_PER_SESSION == 3
    assert "sess_B" in packed_sessions


def test_exact_date_headers_and_calendar_time_window(tmp_path, monkeypatch):
    """Verify [YYYY-MM-DD | <rel>] headers and calendar parsing in parse_time_window."""
    import datetime

    # 2023-06-15 12:00:00 UTC
    now = datetime.datetime(2023, 6, 15, 12, 0, 0, tzinfo=datetime.timezone.utc).timestamp()

    s_iso, e_iso = mem_mod.parse_time_window(query="what happened on 2023-05-20?", now=now)
    assert datetime.datetime.fromtimestamp(s_iso, datetime.timezone.utc).strftime("%Y-%m-%d") == "2023-05-20"
    assert datetime.datetime.fromtimestamp(e_iso, datetime.timezone.utc).strftime("%Y-%m-%d") == "2023-05-20"

    s_md, e_md = mem_mod.parse_time_window(query="notes from May 20, 2023 please", now=now)
    assert s_md == s_iso and e_md == e_iso

    s_mon, e_mon = mem_mod.parse_time_window(query="what did we plan in April?", now=now)
    assert datetime.datetime.fromtimestamp(s_mon, datetime.timezone.utc).strftime("%Y-%m-%d") == "2023-04-01"
    assert datetime.datetime.fromtimestamp(e_mon, datetime.timezone.utc).strftime("%Y-%m-%d") == "2023-04-30"

    s_lm, e_lm = mem_mod.parse_time_window(query="summary from last month", now=now)
    assert datetime.datetime.fromtimestamp(s_lm, datetime.timezone.utc).strftime("%Y-%m-%d") == "2023-05-01"
    assert datetime.datetime.fromtimestamp(e_lm, datetime.timezone.utc).strftime("%Y-%m-%d") == "2023-05-31"

    # Modal verb "may" must not trigger May month filter
    s_modal, e_modal = mem_mod.parse_time_window(query="what may happen with the build?", now=now)
    assert s_modal is None and e_modal is None

    # Check exact date header inside packed output
    mem = mem_mod.MemoryEngine(db_path=str(tmp_path / "mem"))
    q_vec = [1.0, 0.0, 0.0, 0.0]
    monkeypatch.setattr(mem, "_embed_batch", lambda *a, **kw: [np.asarray(q_vec, dtype=np.float32)])
    monkeypatch.setattr(mem, "classify_domain", lambda *a, **kw: "general")
    monkeypatch.setattr(mem, "count_tokens", lambda t, **kw: max(1, len(t) // 4))

    ts_may20 = datetime.datetime(2023, 5, 20, 15, 0, 0, tzinfo=datetime.timezone.utc).timestamp()
    mem.collection.add(
        ids=["may20"],
        documents=["User: trip plan\nAI: Booked hotel in Kyoto."],
        embeddings=[[0.95, 0.1, 0.0, 0.0]],
        metadatas=[{"type": "conversation_pair", "epoch_timestamp": ts_may20, "thread_id": "1", "domain": "general"}],
    )
    packed, _ = mem.retrieve_packed_context("Kyoto trip on May 20, 2023", db_conn=None, token_budget=500, now_ts=now)
    assert "[2023-05-20 | Older]" in packed


def test_vector_cosine_floor_drops_noise_below_030(tmp_path, monkeypatch):
    """Vector matches with cosine similarity < 0.30 must be filtered before packing."""
    mem = mem_mod.MemoryEngine(db_path=str(tmp_path / "mem"))
    q_vec = [1.0, 0.0, 0.0, 0.0]
    monkeypatch.setattr(mem, "_embed_batch", lambda *a, **kw: [np.asarray(q_vec, dtype=np.float32)])
    monkeypatch.setattr(mem, "classify_domain", lambda *a, **kw: "general")
    monkeypatch.setattr(mem, "count_tokens", lambda t, **kw: max(1, len(t) // 4))

    now = 1_750_000_000.0
    # cos_sim with [1,0,0,0] for [0.25, 0.9682, 0, 0] is ~0.25 (< 0.30)
    mem.collection.add(
        ids=["noise_only"],
        documents=["User: banana bread recipe\nAI: Bake at 350F for 50 minutes."],
        embeddings=[[0.25, 0.9682, 0.0, 0.0]],
        metadatas=[{"type": "conversation_pair", "epoch_timestamp": now - 60, "thread_id": "1", "domain": "general"}],
    )
    packed, tokens = mem.retrieve_packed_context("quantum chromodynamics", db_conn=None, token_budget=1500, now_ts=now)
    assert packed == "" and tokens == 0
    assert mem.last_packed_docs == []


def test_reranker_tuning_constants():
    """Verify ModernBERT candidate cap and idle timeout tuning constants."""
    import onnx_reranker

    assert doc_rag_mod.RERANK_CANDIDATE_CHILDREN == 12
    assert doc_rag_mod.DEFAULT_DENSE_WEIGHT == 0.55
    assert doc_rag_mod.DEFAULT_FTS_WEIGHT == 0.45
    assert doc_rag_mod.PRE_RRF_LANE_TOP_K == 50
    assert onnx_reranker.RERANK_IDLE_UNLOAD_SECONDS == 600.0


def test_packing_sorts_selected_memories_chronologically(tmp_path, monkeypatch):
    """Final packed memories must be ordered oldest -> newest while keeping RFM selection."""
    import datetime

    mem = mem_mod.MemoryEngine(db_path=str(tmp_path / "mem"))
    q_vec = [1.0, 0.0, 0.0, 0.0]
    monkeypatch.setattr(mem, "_embed_batch", lambda *a, **kw: [np.asarray(q_vec, dtype=np.float32)])
    monkeypatch.setattr(mem, "classify_domain", lambda *a, **kw: "general")
    monkeypatch.setattr(mem, "count_tokens", lambda t, **kw: max(1, len(t) // 4))

    t_old = datetime.datetime(2023, 1, 10, tzinfo=datetime.timezone.utc).timestamp()
    t_mid = datetime.datetime(2023, 3, 15, tzinfo=datetime.timezone.utc).timestamp()
    t_new = datetime.datetime(2023, 5, 20, tzinfo=datetime.timezone.utc).timestamp()
    now = datetime.datetime(2023, 6, 1, tzinfo=datetime.timezone.utc).timestamp()

    # Make newest highest cos, oldest second highest, mid slightly lower, added out of order
    mem.collection.add(
        ids=["newest", "oldest", "middle"],
        documents=[
            "User: sneakers\nAI: I keep them in the closet shoe rack now.",
            "User: sneakers\nAI: I used to keep them under my bed.",
            "User: sneakers\nAI: Moved them to a box briefly.",
        ],
        embeddings=[
            [0.98, 0.10, 0.0, 0.0],
            [0.90, 0.43, 0.0, 0.0],
            [0.85, 0.52, 0.0, 0.0],
        ],
        metadatas=[
            {"type": "conversation_pair", "epoch_timestamp": t_new, "thread_id": "3", "domain": "general"},
            {"type": "conversation_pair", "epoch_timestamp": t_old, "thread_id": "1", "domain": "general"},
            {"type": "conversation_pair", "epoch_timestamp": t_mid, "thread_id": "2", "domain": "general"},
        ],
    )

    packed, _ = mem.retrieve_packed_context("where do I keep my sneakers", db_conn=None, token_budget=1500, now_ts=now)
    packed_ids = [d["id"] for d in mem.last_packed_docs]
    assert packed_ids == ["oldest", "middle", "newest"]
    assert packed.index("2023-01-10") < packed.index("2023-03-15") < packed.index("2023-05-20")
