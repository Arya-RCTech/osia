"""
memory_ops.py — Semantic memory query tool for OSIA.
Part of §2A File Operations from 6_Tools_Implementation_Plan.md.
"""

import sys
from pathlib import Path
from typing import Optional, Dict, Any
from pydantic import BaseModel, Field


# ── Pydantic Schema ─────────────────────────────────────────────────────────

class MemoryQuerySchema(BaseModel):
    query: str = Field(description="Search query for user facts, preferences, or past conversation context.")
    domain: Optional[str] = Field(default=None, description="Optional memory domain (e.g. tech, creative, personal, general).")
    hours_ago: Optional[float] = Field(default=None, description="Optional relative time window in hours (e.g. 2, 4, 24).")
    start_date: Optional[str] = Field(default=None, description="Optional start date/time (e.g. 'YYYY-MM-DD', 'today', 'yesterday').")
    end_date: Optional[str] = Field(default=None, description="Optional end date/time (e.g. 'YYYY-MM-DD').")


# ── Tool Implementation ─────────────────────────────────────────────────────

def memory_query(
    query: str,
    domain: Optional[str] = None,
    hours_ago: Optional[float] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> Dict[str, Any]:
    """Queries OSIA semantic memory engine for user facts and past context."""
    backend_dir = Path(__file__).resolve().parent.parent / "backend"
    if str(backend_dir) not in sys.path:
        sys.path.insert(0, str(backend_dir))
    try:
        try:
            from doc_rag_engine import doc_rag_engine
        except ImportError:
            from backend.doc_rag_engine import doc_rag_engine

        try:
            from memory_engine import normalize_domain
        except ImportError:
            from backend.memory_engine import normalize_domain

        mem = doc_rag_engine._get_memory_engine()
        if mem is None:
            return {"ok": False, "error": "MemoryEngine is unavailable."}
        db = doc_rag_engine._get_db_manager()

        target_domains = [normalize_domain(domain)] if domain else None

        conn = db.conn if db and hasattr(db, "conn") else None
        packed, tok_count = mem.retrieve_packed_context(
            query,
            conn,
            token_budget=1600,
            domains=target_domains,
            hours_ago=hours_ago,
            start_date=start_date,
            end_date=end_date,
        )
        return {
            "ok": True,
            "query": query,
            "results": packed or "No matching memories found.",
            "tokens": tok_count
        }
    except Exception as e:
        return {"ok": False, "error": str(e)}
