"""
test_09_doc_rag_integration.py — Integration tests for Task 2:
Backend Integration, Lifecycle & Agentic Tools for Document RAG Pipeline.
"""

import os
import json
import tempfile
import sqlite3
from pathlib import Path
import pytest

from backend.document_engine import document_engine, DocumentEngine
from backend.doc_rag_engine import doc_rag_engine, DocRAGEngine, DEFAULT_DOC_DB_PATH, DEFAULT_DOC_VECTORS_PATH
from backend.db_manager import DBManager
from backend.context_engine import ContextEngine
from backend.prompt_builder import PromptBuilder
from tools.file_ops import (
    list_library_documents,
    search_document,
    read_file,
    ListLibraryDocumentsSchema,
    SearchDocumentSchema,
)
from tools.tool_registry import tool_registry


@pytest.fixture(autouse=True, scope="module")
def ensure_clean_doc_index():
    """Ensure default doc_index.db and doc_vectors remain completely empty and clean."""
    yield
    if DEFAULT_DOC_DB_PATH.exists():
        with sqlite3.connect(DEFAULT_DOC_DB_PATH) as conn:
            conn.execute("DELETE FROM parent_chunks")
            conn.execute("DELETE FROM child_chunks")
            conn.execute("DELETE FROM child_chunks_fts")
            conn.commit()
    try:
        import chromadb
        client = chromadb.PersistentClient(path=str(DEFAULT_DOC_VECTORS_PATH))
        for col in client.list_collections():
            client.delete_collection(col.name)
            client.create_collection(col.name, metadata={"hnsw:space": "cosine"})
    except Exception:
        pass


class TestDocumentEngineDelegation:
    def test_delegated_methods_exist(self):
        assert hasattr(document_engine, "index_document")
        assert hasattr(document_engine, "search_document")
        assert hasattr(document_engine, "is_document_indexed")

    def test_index_and_search_delegation(self):
        content = """# Executive Summary
The OSIA platform incorporates a local-first RAG pipeline.

## System Architecture
The Document Engine coordinates with DocRAGEngine for hierarchical parent-child indexing.
"""
        test_hash = "mock_hash_test_delegation_001"
        try:
            res = document_engine.index_document(test_hash, content, "exec_summary.md")
            assert res.get("parent_count", 0) >= 1
            assert res.get("child_count", 0) >= 1
            assert "doc_map" in res
            assert document_engine.is_document_indexed(test_hash) is True

            # Test search delegation
            search_res = document_engine.search_document(test_hash, "local-first RAG pipeline", top_k=1)
            assert hasattr(search_res, "parent_chunks")
            assert len(search_res.parent_chunks) >= 1
        finally:
            doc_rag_engine.delete_document(test_hash)


class TestContextEngineTokenCountAndTools:
    def test_should_enable_tools_pattern(self):
        from tools.tool_registry import tool_registry

        assert ContextEngine._should_enable_tools(
            "Can you list the library documents?", "general", ["list_library_documents"]
        ) is True
        assert "doc_rag" in tool_registry.resolve_active_tool_packs(
            "Can you list the library documents?", "general", ["list_library_documents"]
        )
        assert "doc_rag" in tool_registry.resolve_active_tool_packs(
            "Use search_document for section 3 of the pdf", "general", ["search_document"]
        )
        assert "doc_rag" in tool_registry.resolve_active_tool_packs(
            "Summarize the uploaded documents", "general", ["search_document"]
        )
        assert tool_registry.resolve_active_tool_packs(
            "Hello, what can you do?", "general", ["search_document"]
        ) == ["core"]
        assert ContextEngine._should_enable_tools(
            "Hello, what can you do?", "general", []
        ) is False

    def test_count_attachment_tokens_rag_vs_verbatim(self, monkeypatch):
        ce = ContextEngine()
        # Mock DB document lookup
        monkeypatch.setattr(
            ce.state.db,
            "get_document_by_location",
            lambda loc: {"approx_tokens": 25000, "is_indexed": True, "file_hash": "hash_large_001"}
        )
        monkeypatch.setattr(
            ce.state.db,
            "get_thread_pins",
            lambda tid: {"pinned_doc_hash": None, "pinned_message_id": None}
        )

        # 1. RAG mode via large token count / is_indexed
        tokens = ce._count_attachment_tokens(["/attachments/documents/large_file.md"])
        assert tokens == 2000, f"Expected RAG budget of 2000, got {tokens}"

        # 2. Explicit mode=rag in query param
        tokens_explicit_rag = ce._count_attachment_tokens(["/attachments/documents/file.md?mode=rag"])
        assert tokens_explicit_rag == 2000

        # 3. Explicit mode=verbatim override
        monkeypatch.setattr(
            ce.state.db,
            "get_document_by_location",
            lambda loc: {"approx_tokens": 1200, "is_indexed": False, "file_hash": "hash_small_001"}
        )
        tokens_verbatim = ce._count_attachment_tokens(["/attachments/documents/file.md?mode=verbatim"])
        assert tokens_verbatim == 1200 or tokens_verbatim == 500


class TestPromptBuilderRAGMode:
    def test_prompt_builder_indexed_doc_injection(self, monkeypatch):
        ce = ContextEngine()
        doc_hash = "mock_hash_prompt_test_002"
        doc_content = """# Section 1
Alpha beta gamma delta.

# Section 2
Epsilon zeta eta theta.
"""
        try:
            document_engine.index_document(doc_hash, doc_content, "test_doc.md")

            monkeypatch.setattr(
                ce.state.db,
                "get_document_by_location",
                lambda loc: {
                    "file_hash": doc_hash,
                    "approx_tokens": 18000,
                    "is_indexed": True,
                    "original_filename": "test_doc.md",
                    "doc_map": "§1 Section 1 | §2 Section 2",
                    "location": "/attachments/documents/test_doc.md"
                }
            )
            monkeypatch.setattr(
                ce.state.db,
                "get_document_by_hash",
                lambda h: {
                    "file_hash": doc_hash,
                    "approx_tokens": 18000,
                    "is_indexed": True,
                    "original_filename": "test_doc.md",
                    "doc_map": "§1 Section 1 | §2 Section 2",
                    "location": "/attachments/documents/test_doc.md"
                }
            )

            messages, _ = PromptBuilder.prepare_context(
                state=ce.state,
                user_message="Summarize Section 1 please",
                model_id="google/gemma-4-31B",
                cheap_model="google/gemma-4-31B",
                call_cheap_model_fn=lambda msgs, mid, max_tokens: "summary",
                images=["/attachments/documents/test_doc.md?mode=rag"],
                enable_tools=True,
            )

            sys_content = messages[0]["content"]
            user_content = messages[-1]["content"]
            if isinstance(user_content, list):
                user_content = user_content[0].get("text", "")

            # 1. Prefix-Stable Document Map in system message
            assert "<previous_document_summary" in sys_content
            assert 'mode="indexed_rag"' in sys_content
            assert "Active Indexed Doc: test_doc.md" in sys_content

            # 2. Retrieved context injected into user message on upload turn
            assert "<retrieved_document_context" in user_content
            assert f'file_hash="{doc_hash}"' in user_content

            # 3. Full document text is NOT injected verbatim
            assert "<attached_file" not in user_content
        finally:
            doc_rag_engine.delete_document(doc_hash)


class TestToolRegistryAndFileOps:
    def test_tool_registry_contains_new_tools(self):
        names = tool_registry.get_all_tool_names()
        assert "list_library_documents" in names
        assert "search_document" in names
        assert tool_registry.is_destructive("list_library_documents") is False
        assert tool_registry.is_destructive("search_document") is False

    def test_list_library_documents(self):
        res = list_library_documents(query="", limit=5)
        assert "documents" in res
        assert "count" in res
        assert isinstance(res["documents"], list)

    def test_search_document_not_found(self):
        res = search_document(query="test", file_hash="non_existent_hash_999")
        assert "error" in res

    def test_personas_tool_definitions(self):
        proj_root = Path(__file__).resolve().parent.parent
        with open(proj_root / "personas" / "default.json", "r", encoding="utf-8") as f:
            default_p = json.load(f)
        with open(proj_root / "personas" / "file_ops.json", "r", encoding="utf-8") as f:
            file_ops_p = json.load(f)

        assert "list_library_documents" in default_p["tools"]
        assert "search_document" in default_p["tools"]
        assert "list_library_documents" in file_ops_p["tools"]
        assert "search_document" in file_ops_p["tools"]


class TestDocRAGRefinements:
    class MockMemEngine:
        def _embed_batch(self, texts, batch_size=32, is_query=False):
            return [[0.1] * 384 for _ in texts]

    class MockDBManager:
        def update_document_index_status(self, *args, **kwargs):
            pass

        def get_document_by_hash(self, file_hash: str):
            return {"doc_map": "§1 Test"}

    def test_fts5_bm25_query_execution(self, tmp_path):
        """Test FTS5 bm25 query execution returns valid hits without throwing sqlite3.OperationalError."""
        db_file = tmp_path / "test_fts5.db"
        vec_dir = tmp_path / "test_fts5_vec"
        engine = DocRAGEngine(
            db_path=str(db_file),
            vector_dir=str(vec_dir),
            memory_engine=self.MockMemEngine(),
            db_manager=self.MockDBManager(),
        )

        test_hash = "mock_hash_fts5_bm25_test"
        content = """# Section Alpha
Deep in the forest the wolves howling loudly at the bright moon.

# Section Beta
High on the mountain the eagles soaring freely in the blue sky.
"""
        engine.index_document(test_hash, content, "wildlife.md")

        # Directly run FTS5 search query
        with sqlite3.connect(engine.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT child_id, parent_id, (-1.0 * bm25(child_chunks_fts, 0.0, 0.0, 0.0, 2.0, 1.5)) AS bm25_score
                FROM child_chunks_fts
                WHERE child_chunks_fts MATCH 'wolves' AND file_hash = ?
                ORDER BY bm25_score DESC
            """, (test_hash,))
            rows = cursor.fetchall()

        assert len(rows) >= 1
        assert rows[0][0].startswith("child_")
        assert isinstance(rows[0][2], float)

    def test_poetry_stanzas_no_duplicate_lines(self):
        """Test poetry stanzas keep line boundaries and do not duplicate lines across chunks."""
        poem = """# The Road Not Taken

Two roads diverged in a yellow wood,
And sorry I could not travel both
And be one traveler, long I stood
And looked down one as far as I could
To where it bent in the undergrowth;

Then took the other, as just as fair,
And having perhaps the better claim,
Because it was grassy and wanted wear;
Though as for that the passing there
Had worn them really about the same,

And both that morning equally lay
In leaves no step had trodden black.
Oh, I kept the first for another day!
Yet knowing how way leads on to way,
I doubted if I should ever come back.

I shall be telling this with a sigh
Somewhere ages and ages hence:
Two roads diverged in a wood, and I—
I took the one less traveled by,
And that has made all the difference.
"""
        parents, children, doc_map = doc_rag_engine.split_document(
            poem, "poem.md", "mock_poem_hash_001"
        )
        assert len(parents) >= 1
        assert len(children) >= 1

        # Check line breaks and verify no duplicate stanzas/lines across chunks
        seen_lines = []
        for c in children:
            lines = [l.strip() for l in c["content"].splitlines() if l.strip() and not l.startswith("[")]
            for l in lines:
                seen_lines.append(l)

        # In poetry, stanzas shouldn't duplicate lines across chunk boundaries
        last_line_s1 = "To where it bent in the undergrowth;"
        assert seen_lines.count(last_line_s1) == 1

    def test_concurrent_indexing_no_collision(self, tmp_path):
        """Test concurrent indexing with _get_hash_lock does not collide or duplicate records."""
        from concurrent.futures import ThreadPoolExecutor

        db_file = tmp_path / "test_concurrent.db"
        vec_dir = tmp_path / "test_concurrent_vec"
        engine = DocRAGEngine(
            db_path=str(db_file),
            vector_dir=str(vec_dir),
            memory_engine=self.MockMemEngine(),
            db_manager=self.MockDBManager(),
        )

        doc_hash = "mock_hash_concurrent_001"
        doc_content = """# Concurrency Test
This document tests thread synchronization during background indexing.

## Details
Multiple threads attempting to index the same document hash must not create duplicates.
"""
        def _index():
            return engine.index_document(doc_hash, doc_content, "concurrency.md")

        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = [executor.submit(_index) for _ in range(4)]
            results = [f.result() for f in futures]

        assert len(results) == 4
        # Verify counts in SQLite are clean and not multiplied
        with sqlite3.connect(engine.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT count(*) FROM parent_chunks WHERE file_hash = ?", (doc_hash,))
            p_count = cursor.fetchone()[0]
            cursor.execute("SELECT count(*) FROM child_chunks WHERE file_hash = ?", (doc_hash,))
            c_count = cursor.fetchone()[0]
            cursor.execute("SELECT count(*) FROM child_chunks_fts WHERE file_hash = ?", (doc_hash,))
            fts_count = cursor.fetchone()[0]

        assert p_count == results[0]["parent_count"]
        assert c_count == results[0]["child_count"]
        assert fts_count == c_count

    def test_cross_chat_discovery_mounting_sticks(self, monkeypatch):
        """Test cross-chat discovery mounting sticks into subsequent turns."""
        ce = ContextEngine()
        target_hash = "mock_hash_cross_chat_003"
        doc_content = """# Manual
Detailed operational manual for cross-chat discovery testing.
"""
        try:
            doc_rag_engine.index_document(target_hash, doc_content, "manual.md")

            # 1. Test db_manager get/set active rag doc
            ce.state.db.set_active_rag_doc(ce.state.current_thread_id, target_hash)
            assert ce.state.db.get_active_rag_doc(ce.state.current_thread_id) == target_hash

            # 2. Test state_manager set_active_rag_doc
            ce.state.set_active_rag_doc(target_hash)
            assert ce.state.active_rag_doc_hash == target_hash

            # 3. Test freeze / thaw preserves active_rag_doc_hash
            ce.state.switch_thread(2)
            assert ce.state.active_rag_doc_hash is None or ce.state.active_rag_doc_hash != target_hash
            ce.state.switch_thread(1)
            assert ce.state.active_rag_doc_hash == target_hash

            # 4. Test PromptBuilder mounts active_rag_doc into <previous_document_summary>
            monkeypatch.setattr(
                ce.state.db,
                "get_document_by_hash",
                lambda h: {
                    "file_hash": target_hash,
                    "approx_tokens": 5000,
                    "is_indexed": True,
                    "original_filename": "manual.md",
                    "doc_map": "§1 Manual",
                    "location": "/attachments/documents/manual.md"
                } if h == target_hash else None
            )

            messages, _ = PromptBuilder.prepare_context(
                state=ce.state,
                user_message="Tell me more about the manual",
                model_id="google/gemma-4-31B",
                cheap_model="google/gemma-4-31B",
                call_cheap_model_fn=lambda msgs, mid, max_tokens: "summary",
                images=None,
                enable_tools=True,
            )

            sys_content = messages[0]["content"]
            assert "<previous_document_summary" in sys_content
            assert 'mode="indexed_rag"' in sys_content
            assert "Active Indexed Doc: manual.md" in sys_content
            assert target_hash[:12] in sys_content
        finally:
            doc_rag_engine.delete_document(target_hash)

    def test_poetry_leaf_sections_not_merged_and_h4_breadcrumbs(self):
        """
        Fix 1 & Fix 2: Verify that H4-H6 headings are detected, markdown bold/italic
        in headings is cleanly stripped, sibling leaf sections (#### Poem 1 and #### Poem 2)
        are NEVER coalesced or merged together, and breadcrumbs include full H1-H6 hierarchy.
        """
        book_content = """# Book
## Part I

#### **Poem 1: Dawn**
The golden morning breaks across the silent bay.
Gently the waves whisper to the early sun.

#### Poem 2: Dusk
The shadows lengthen over the twilight hills.
A lonely star appears in the purple dusk.
"""
        test_hash = "mock_hash_h4_poetry_001"
        parents, children, doc_map = doc_rag_engine.split_document(
            book_content, "book.pdf", test_hash
        )

        assert len(parents) == 2, f"Expected 2 separate parent chunks for sibling poems, got {len(parents)}"
        assert parents[0]["heading"] == "Poem 1: Dawn"
        assert parents[0]["breadcrumb"] == "[book.pdf > Book > Part I > Poem 1: Dawn]"
        assert "golden morning" in parents[0]["content"]
        assert "twilight hills" not in parents[0]["content"]

        assert parents[1]["heading"] == "Poem 2: Dusk"
        assert parents[1]["breadcrumb"] == "[book.pdf > Book > Part I > Poem 2: Dusk]"
        assert "twilight hills" in parents[1]["content"]
        assert "golden morning" not in parents[1]["content"]

    def test_markdown_cleaning_standalone_page_numbers_and_word_fusion(self):
        """
        Verify standalone page numbers (e.g. 29, 30, Page 42) and sentence-punctuation
        line-wrap fusions are cleaned while CamelCase and scientific tokens stay intact.
        """
        dirty_content = """# The Raven

Once upon a midnight dreary,
ChromaDB and mRNA stayed intact.And DocRAGEngine handled pH balance;Next step!Done
Page 29
And the silence was unbroken.
30

#### The End
"""
        test_hash = "mock_hash_cleaning_002"
        parents, children, doc_map = doc_rag_engine.split_document(
            dirty_content, "raven.pdf", test_hash
        )

        p0_content = parents[0]["content"]
        assert "ChromaDB" in p0_content
        assert "DocRAGEngine" in p0_content
        assert "mRNA" in p0_content
        assert "pH" in p0_content
        assert "intact.\nAnd" in p0_content
        assert "balance;\nNext" in p0_content

        lines = [l.strip() for l in p0_content.splitlines()]
        assert "29" not in lines
        assert "Page 29" not in lines
        assert "30" not in lines

        # Also test DocumentEngine static helper directly
        raw = "Line one.Next sentence\n29\nUsing cDNA and siRNA,PyMuPDF works.\nPage 42\nLine three."
        cleaned = DocumentEngine.clean_extracted_markdown(raw)
        assert "29" not in cleaned.splitlines()
        assert "Page 42" not in cleaned.splitlines()
        assert "one.\nNext" in cleaned
        assert "cDNA" in cleaned
        assert "siRNA" in cleaned
        assert "PyMuPDF" in cleaned
