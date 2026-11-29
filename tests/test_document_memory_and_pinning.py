import os
import sys
import tempfile
import pytest
from pathlib import Path

# Add backend directory to sys.path
backend_dir = Path(__file__).parent.parent / "backend"
sys.path.insert(0, str(backend_dir))

from db_manager import DBManager
from dispatch_manager import dispatch_manager
from prompt_builder import PromptBuilder


class DummyMemory:
    def count_tokens(self, text, model_id=None):
        return max(1, len(text) // 4)

    def retrieve_packed_context(self, query, conn, budget):
        return "mock retrieved context", 50

    def run_delta_summary(self, slice_, current, completion_fn, cheap_model):
        return "new summary"


class DummyState:
    def __init__(self, db):
        import threading
        self._engine_lock = threading.Lock()
        self.db = db
        self.memory = DummyMemory()
        self.current_thread_id = 1
        self.current_persona = {
            "role_definition": "Test Assistant",
            "style_guidelines": ["Be brief"],
        }
        self.user_profile = "Test user"
        self.scratchpad = "Internal notes"
        self.rolling_summary = "Thread summary"
        self.summary_pointer = 0
        self.active_session = []

    def save_interaction(self, user_msg, ai_msg, internal_note=None):
        pass


def test_db_thread_pins_migration_and_crud():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test.db")
        db = DBManager(sql_db_path=db_path)

        # Verify initial default state
        pins = db.get_thread_pins(1)
        assert pins["pinned_doc_hash"] is None
        assert pins["pinned_message_id"] is None

        # Set pins
        db.set_pinned_message(1, 42)
        db.set_pinned_document(1, "hash_abc_123")

        pins = db.get_thread_pins(1)
        assert pins["pinned_message_id"] == 42
        assert pins["pinned_doc_hash"] == "hash_abc_123"

        # Clear pins
        db.set_pinned_message(1, None)
        pins = db.get_thread_pins(1)
        assert pins["pinned_message_id"] is None
        assert pins["pinned_doc_hash"] == "hash_abc_123"

        db.close()


def test_document_summary_update():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test.db")
        db = DBManager(sql_db_path=db_path)

        # Insert a document
        doc_id = db.save_document(
            category="document",
            location="/tmp/test.md",
            summary=None,
            file_hash="testhash123",
            approx_tokens=1500,
        )
        assert doc_id is not None

        # Update its summary
        db.update_document_summary("testhash123", "Dense 400-token summary of document.")
        doc = db.get_document_by_hash("testhash123")
        assert doc is not None
        assert doc["summary"] == "Dense 400-token summary of document."
        db.close()


def test_prompt_builder_pinned_context_and_kv_ordering():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test.db")
        doc_file = Path(tmpdir) / "doc_test.md"
        doc_file.write_text("# Pinned Project Architecture Notes\nKey architectural facts.", encoding="utf-8")

        db = DBManager(sql_db_path=db_path)
        # Register doc
        db.save_document(
            category="document",
            location=str(doc_file),
            summary="Pre-computed summary",
            file_hash="pinned_doc_hash_999",
            approx_tokens=200,
        )
        # Pin the doc
        db.set_pinned_document(1, "pinned_doc_hash_999")

        state = DummyState(db)

        # Prepare context
        messages, user_msg = PromptBuilder.prepare_context(
            state=state,
            user_message="Hello, can you see my pinned document?",
            model_id="gemini-3.5-flash-lite",
            cheap_model="gemini-3.5-flash-lite",
            call_cheap_model_fn=lambda m, mod, **kw: "",
        )

        assert len(messages) >= 2
        sys_content = messages[0]["content"]
        user_content = messages[-1]["content"]

        # Check KV Cache ordered layout:
        # System Anchor -> Pinned Context -> Rolling Summary in messages[0];
        # Per-turn Scratchpad -> Long-Term Memory in messages[-1]
        assert "[System Anchor]" in sys_content
        assert '<pinned_context type="document"' in sys_content
        assert "Pinned Project Architecture Notes" in sys_content
        assert "<session_summary>" in sys_content

        assert "</internal_scratchpad>" not in sys_content
        assert "</long_term_memory>" not in sys_content
        assert "<internal_scratchpad>" in user_content
        assert "<long_term_memory>" in user_content

        # Pinned context in system prompt strictly precedes session summary & per-turn dynamic memory
        pin_idx = sys_content.find("<pinned_context")
        sum_idx = sys_content.find("<session_summary>")
        assert pin_idx < sum_idx, "Pinned context must appear in stable system prefix before rolling summary"

        db.close()


def test_document_eviction_policy():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test.db")
        db = DBManager(sql_db_path=db_path)
        state = DummyState(db)

        # Create doc 1 (old, 1200 tokens)
        doc1_path = Path(tmpdir) / "doc1.md"
        doc1_path.write_text("Document 1 content " * 100, encoding="utf-8")
        db.save_document(
            category="document",
            location=str(doc1_path),
            file_hash="doc1_hash",
            approx_tokens=1200,
        )

        # Simulate doc 1 attached in turn 1
        state.active_session.append({
            "role": "user",
            "content": "Look at doc 1",
            "attachments": [f"/attachments/documents/{doc1_path.name}"],
        })
        state.active_session.append({
            "role": "assistant",
            "content": "I see doc 1.",
        })

        # Turn 2: User uploads doc 2 (> 500 tokens -> 1500 tokens)
        doc2_path = Path(__file__).parent.parent / "database" / "attachments" / "documents"
        doc2_path.mkdir(parents=True, exist_ok=True)
        doc2_file = doc2_path / "doc_new_test.md"
        doc2_file.write_text("Document 2 new content " * 150, encoding="utf-8")

        db.save_document(
            category="document",
            location=str(doc2_file),
            file_hash="doc2_hash",
            approx_tokens=1500,
        )

        messages, user_msg = PromptBuilder.prepare_context(
            state=state,
            user_message="Now look at doc 2",
            model_id="gemini-3.5-flash-lite",
            cheap_model="gemini-3.5-flash-lite",
            call_cheap_model_fn=lambda m, mod, **kw: "",
            images=[f"/attachments/documents/{doc2_file.name}"],
        )

        user_content = messages[-1]["content"]
        # New doc 2 must be attached
        assert doc2_file.name in user_content
        # Doc 1 was evicted from verbatim injection
        assert "doc1.md" not in user_content

        # Cleanup
        if doc2_file.exists():
            doc2_file.unlink()
        db.close()


def test_summarization_routing_logic():
    # Verify dispatch_manager chooses gpt-oss-120b for < 7k and flash-lite for >= 7k
    class MockTransport:
        def __init__(self):
            self.last_model = None

        def call_cheap_model(self, messages, model_id, max_tokens=400):
            self.last_model = model_id
            return "Test summary output"

    mock_transport = MockTransport()

    # Small doc (< 7000 tokens) -> gpt-oss-120b
    res_small = dispatch_manager.summarize_document("Short doc content", "short.pdf", 4500, mock_transport)
    assert mock_transport.last_model == "openai/gpt-oss-120b"
    assert res_small == "Test summary output"

    # Large doc (>= 7000 tokens) -> gemini-3.5-flash-lite
    res_large = dispatch_manager.summarize_document("Long doc content", "long.pdf", 9500, mock_transport)
    assert mock_transport.last_model == "gemini-3.5-flash-lite"
    assert res_large == "Test summary output"
