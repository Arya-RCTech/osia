"""
doc_memory_ops.py — Document library listing and hybrid RAG search tools for OSIA.
Part of §2A File Operations from 6_Tools_Implementation_Plan.md.
"""

import sys
import threading
from pathlib import Path
from typing import Dict, Any, Optional
from pydantic import BaseModel, Field

_SHARED_DB_LOCK = threading.Lock()
_FALLBACK_DB: Optional[Any] = None


def _get_shared_db() -> Any:
    """Reuse the live FastAPI engine.db singleton (or a cached fallback DBManager)
    so search_document / list_library_documents never boot/close SQLite per call."""
    global _FALLBACK_DB
    for mod_name in ("api", "backend.api"):
        mod = sys.modules.get(mod_name)
        eng = getattr(mod, "engine", None) if mod is not None else None
        db_obj = getattr(eng, "db", None) if eng is not None else None
        if db_obj is not None:
            return db_obj

    with _SHARED_DB_LOCK:
        if _FALLBACK_DB is None:
            backend_dir = Path(__file__).resolve().parent.parent / "backend"
            if str(backend_dir) not in sys.path:
                sys.path.insert(0, str(backend_dir))
            try:
                from db_manager import DBManager
            except ImportError:
                from backend.db_manager import DBManager
            db_path = Path(__file__).resolve().parent.parent / "database" / "osia_ledger.db"
            _FALLBACK_DB = DBManager(str(db_path))
        return _FALLBACK_DB


# ── Pydantic Schemas ────────────────────────────────────────────────────────

class ListLibraryDocumentsSchema(BaseModel):
    query: str = Field(
        default="",
        description="Filter query for filename, excerpt, summary, or hash. Empty lists recent."
    )
    limit: int = Field(
        default=10,
        description="Maximum number of documents to return (default 10, max 50)."
    )


class SearchDocumentSchema(BaseModel):
    query: str = Field(
        description="Semantic or keyword query to search inside the document."
    )
    file_hash: str = Field(
        description="Document identifier: full SHA-256 hash, short prefix (>=4 chars), or filename."
    )
    top_k: int = Field(
        default=4,
        description="Number of relevant parent sections to retrieve (default 4, clamped 1-8)."
    )


# ── Tool Implementations ────────────────────────────────────────────────────

def list_library_documents(query: str = "", limit: int = 10) -> Dict[str, Any]:
    """
    Lists or filters documents stored in the OSIA library database.
    Query filters by filename, excerpt, summary, or file hash.
    """
    db = _get_shared_db()
    try:
        safe_limit = max(1, min((limit or 10), 50))
        docs = db.search_library_documents(query=query, limit=safe_limit)
        return {
            "documents": docs,
            "count": len(docs)
        }
    except Exception as e:
        return {"error": str(e), "documents": [], "count": 0}


def search_document(query: str, file_hash: str, top_k: int = 4) -> Dict[str, Any]:
    """
    Searches an indexed document using hybrid vector (ChromaDB) and lexical (FTS5 BM25) retrieval.
    Accepts full SHA-256 hash, short prefix, or document filename.
    """
    backend_dir = Path(__file__).resolve().parent.parent / "backend"
    if str(backend_dir) not in sys.path:
        sys.path.insert(0, str(backend_dir))
    try:
        from doc_rag_engine import doc_rag_engine
    except ImportError:
        from backend.doc_rag_engine import doc_rag_engine

    db = _get_shared_db()
    try:
        doc_info = db.resolve_document_hash(file_hash)
        if not doc_info:
            return {"error": f"Document '{file_hash}' not found in library."}

        target_hash = doc_info.get("file_hash") or file_hash
        filename = doc_info.get("original_filename") or doc_info.get("filename") or doc_info.get("location") or "Document"
        if getattr(db, "current_thread_id", None) and hasattr(db, "set_active_rag_doc"):
            db.set_active_rag_doc(db.current_thread_id, target_hash)

        # Ensure indexed (if not indexed, index its markdown from doc_info["location"])
        if not doc_rag_engine.is_indexed(target_hash):
            loc = doc_info.get("location")
            if loc and Path(loc).exists():
                md_content = Path(loc).read_text(encoding="utf-8", errors="replace")
                doc_rag_engine.index_document(target_hash, md_content, filename)
                print(f"🔧 [Tool/Implicit] doc_rag_engine.index_document(doc={filename!r}) -> indexed ({len(md_content)} chars)")
            else:
                return {"error": f"Document '{filename}' ({target_hash[:8]}) markdown file not found on disk for indexing."}

        safe_top_k = max(1, min(top_k or 4, 8))
        retrieval = doc_rag_engine.search(target_hash, query, top_k=safe_top_k)

        results = []
        for p in retrieval.parent_chunks:
            item: Dict[str, Any] = {
                "section_index": p.get("section_index", 0),
                "breadcrumb": p.get("breadcrumb", ""),
                "heading": p.get("heading", ""),
                "content": p.get("content", ""),
                "token_count": p.get("token_count", 0),
            }
            if p.get("matched_passage"):
                item["_matched_passage"] = p["matched_passage"]
            if "rerank_score" in p:
                item["rerank_score"] = p["rerank_score"]
            results.append(item)

        return {
            "ok": True,
            "filename": doc_info.get("original_filename") or doc_info.get("location") or filename,
            "file_hash": target_hash,
            "results": results,
            "max_similarity": round(float(retrieval.max_vector_sim), 4),
            "vector_matches": getattr(retrieval, "vector_hit_count", 0),
            "bm25_matches": retrieval.fts_hit_count,
            "reranked": retrieval.reranked,
            "max_rerank_score": retrieval.max_rerank_score,
        }
    except Exception as e:
        return {"error": str(e), "ok": False}
