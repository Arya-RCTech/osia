# doc_rag_engine.py — Core Document RAG Engine for OSIA
#
# Isolated document storage and Parent-Child RAG pipeline:
#   - SQLite persistence in database/doc_index.db (parent_chunks, child_chunks, child_chunks_fts)
#   - Vector indexing in database/doc_vectors/ (ChromaDB collection: doc_child_chunks)
#   - Header-Tree Splitter & Markdown table-preserving Child Chunker
#   - Batched embedding via MemoryEngine
#   - Hybrid Search (ChromaDB Vector + SQLite FTS5 BM25) with Reciprocal Rank Fusion (RRF)
#   - Parent Promotion for high-context synthesis

import os
import re
import time
import sqlite3
import threading
import concurrent.futures
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional, Dict, Any, List, Tuple
from collections import defaultdict

import chromadb
from chromadb.api.types import Metadata


# --- CONFIGURATION PATHS ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DOC_DB_PATH = PROJECT_ROOT / "database" / "doc_index.db"
DEFAULT_DOC_VECTORS_PATH = PROJECT_ROOT / "database" / "doc_vectors"

# --- A/B RERANKER SWITCH & RETRIEVAL DEFAULTS ---
# Flip to False to exclude the ONNX cross-encoder reranker (pure Hybrid RRF baseline for A/B testing).
ENABLE_DOC_RERANKER = True
RERANK_CANDIDATE_CHILDREN = 12  # Top RRF child chunks (~150-300 tokens each) fed to cross-encoder (post-rerank MaxP)
RERANK_RELEVANCE_THRESHOLD = 0.25
DEFAULT_DENSE_WEIGHT = 0.55
DEFAULT_FTS_WEIGHT = 0.45
PRE_RRF_LANE_TOP_K = 50  # Pre-RRF candidate pool per lane (ChromaDB dense & SQLite FTS5 BM25)

_FTS_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "else", "when",
    "at", "by", "for", "with", "about", "against", "between", "into", "through",
    "during", "before", "after", "above", "below", "to", "from", "up", "down",
    "in", "out", "on", "off", "over", "under", "again", "further", "once",
    "here", "there", "where", "why", "how", "all", "any", "both", "each",
    "few", "more", "most", "other", "some", "such", "no", "nor", "not", "only",
    "own", "same", "so", "than", "too", "very", "can", "will", "just", "don",
    "should", "now", "what", "whats", "have", "you", "me", "my", "your", "we",
    "our", "he", "she", "it", "they", "them", "his", "her", "its", "their",
    "is", "am", "are", "was", "were", "be", "been", "being", "do", "does",
    "did", "doing", "would", "could", "that", "this", "these", "those", "as",
    "of", "which", "who", "whom", "whose"
}


# --- TOKEN COUNTING HELPER ---
def count_tokens(text: str) -> int:
    """Fast pure-Python zero-overhead token estimator for soft chunk boundaries."""
    if not text:
        return 0
    return max(1, int(len(text.split()) * 1.35), len(text) // 4)


@dataclass
class RetrievalResult:
    """Structured result returned by the DocRAGEngine retriever."""
    parent_chunks: List[Dict[str, Any]]
    max_vector_sim: float
    fts_hit_count: int
    max_rrf_score: float
    is_relevant: bool
    max_rerank_score: Optional[float] = None
    reranked: bool = False
    vector_hit_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def __getitem__(self, key):
        return getattr(self, key)


# -----------------------------------------------------------------------------
# TABLE & OVERLAP UTILITIES
# -----------------------------------------------------------------------------
def _is_table_separator(line: str) -> bool:
    s = line.strip()
    if not (s.startswith("|") and s.endswith("|")):
        return False
    cells = [c.strip() for c in s.split("|")[1:-1]]
    if not cells:
        return False
    return all(re.match(r"^:?-+:?$", c) for c in cells)


def _is_table_row(line: str) -> bool:
    s = line.strip()
    return s.startswith("|") and s.endswith("|") and "|" in s[1:-1]


def _extract_overlap(text: str, max_tokens: int = 25) -> str:
    """Extract trailing sentence or words from previous chunk for smooth continuation."""
    if not text:
        return ""
    if text.rstrip().endswith("|"):
        return ""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    if sentences:
        last_s = sentences[-1].strip()
        words = last_s.split()
        if len(words) <= max_tokens:
            return last_s
        return " ".join(words[-max_tokens:])
    return ""


# -----------------------------------------------------------------------------
# MARKDOWN SPLITTING & CHUNKING
# -----------------------------------------------------------------------------
def split_markdown_into_parents_and_children(
    markdown_text: str,
    filename: str,
    file_hash: str
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], str]:
    """
    Split Markdown into hierarchical Parent Chunks and granular Child Chunks.
    
    1. Header-Tree Splitter:
       - Detects ATX headings (# to ######) outside code blocks.
       - Builds breadcrumbs like [filename > Section 1 > Subsection A].
       - Preserves sibling sections independently (no cross-heading coalescing).
       - Splits sections > 1500 tokens on \n\n into ~1000-1400 token Parent Chunks.
       - Generates compact doc_map (max ~120 tokens, e.g. §1 Intro | §2 Design | ...).
       
    2. Child Chunker:
       - Sub-splits each Parent Chunk into 150-250 token Child Chunks.
       - Keeps markdown table rows intact; repeats the table header row on each table slice.
       - Prepends [Breadcrumb]\\n directly to child chunk content.
    """
    clean_filename = Path(filename).name if filename else "Document"

    # Pre-split Cleanup (Fix 3 & Fix 4):
    # 1. Strip standalone page numbers (1 to 4 digits or Page \d+ on their own line)
    markdown_text = re.sub(r'(?m)^\s*(?:Page\s+)?\d{1,4}\s*$', '', markdown_text)
    # 2. Fix fused sentence-ending punctuation-to-uppercase breaks from PDF line wraps
    markdown_text = re.sub(r'([\.;!\?\—])([A-Z])', r'\1\n\2', markdown_text)
    # 3. Collapse 3+ consecutive newlines into \n\n
    markdown_text = re.sub(r'\n{3,}', '\n\n', markdown_text)

    lines = markdown_text.splitlines()

    # Step 1: Detect ATX Headings (H1 to H6) and extract raw sections
    in_code_block = False
    current_headers: List[Optional[str]] = [None] * 6

    raw_sections: List[Dict[str, Any]] = []
    current_lines: List[str] = []
    current_heading = ""
    current_breadcrumb = f"[{clean_filename}]"

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code_block = not in_code_block
            current_lines.append(line)
            continue

        if not in_code_block:
            m = re.match(r"^(#{1,6})\s+(.+)$", stripped)
            if m:
                if current_lines:
                    content = "\n".join(current_lines).strip()
                    if content:
                        raw_sections.append({
                            "breadcrumb": current_breadcrumb,
                            "heading": current_heading,
                            "content": content,
                            "tokens": count_tokens(content),
                        })
                    current_lines = []

                level = len(m.group(1))
                heading_raw = m.group(2).strip()
                heading_text = re.sub(r"^[*_]+|[*_]+$", "", heading_raw).strip()
                current_heading = heading_text

                current_headers[level - 1] = heading_text
                for l_idx in range(level, 6):
                    current_headers[l_idx] = None

                parts = [clean_filename] + [h for h in current_headers if h]
                current_breadcrumb = f"[{' > '.join(parts)}]"
                continue

        current_lines.append(line)

    if current_lines:
        content = "\n".join(current_lines).strip()
        if content:
            raw_sections.append({
                "breadcrumb": current_breadcrumb,
                "heading": current_heading,
                "content": content,
                "tokens": count_tokens(content),
            })

    if not raw_sections:
        if markdown_text.strip():
            raw_sections.append({
                "breadcrumb": f"[{clean_filename}]",
                "heading": "",
                "content": markdown_text.strip(),
                "tokens": count_tokens(markdown_text.strip()),
            })
        else:
            return [], [], ""

    # Step 3: Split sections exceeding 1500 tokens (or document with no headings) into 1000-1400 token Parent Chunks
    # Sibling leaf sections are NEVER merged/coalesced (Fix 2)
    parent_chunks: List[Dict[str, Any]] = []
    parent_section_idx = 0

    for sec in raw_sections:
        s_content = sec["content"]
        s_tokens = sec["tokens"]
        s_bc = sec["breadcrumb"]
        s_heading = sec["heading"]

        if s_tokens <= 1500:
            p_id = f"parent_{file_hash[:8]}_{parent_section_idx}"
            parent_chunks.append({
                "parent_id": p_id,
                "file_hash": file_hash,
                "section_index": parent_section_idx,
                "breadcrumb": s_bc,
                "heading": s_heading,
                "content": s_content,
                "token_count": s_tokens,
            })
            parent_section_idx += 1
        else:
            # Sub-split into ~1000-1400 token parent chunks on double newlines
            paragraphs = [p.strip() for p in s_content.split("\n\n") if p.strip()]
            cur_p_paras: List[str] = []
            cur_p_tokens = 0

            for para in paragraphs:
                p_toks = count_tokens(para)
                if p_toks > 1400:
                    if cur_p_paras:
                        p_body = "\n\n".join(cur_p_paras)
                        p_id = f"parent_{file_hash[:8]}_{parent_section_idx}"
                        parent_chunks.append({
                            "parent_id": p_id,
                            "file_hash": file_hash,
                            "section_index": parent_section_idx,
                            "breadcrumb": s_bc,
                            "heading": s_heading,
                            "content": p_body,
                            "token_count": count_tokens(p_body),
                        })
                        parent_section_idx += 1
                        cur_p_paras = []
                        cur_p_tokens = 0

                    # Line split large paragraph
                    line_acc: List[str] = []
                    line_toks = 0
                    for line in para.splitlines():
                        lt = count_tokens(line)
                        if line_toks + lt > 1400 and line_acc:
                            p_body = "\n".join(line_acc)
                            p_id = f"parent_{file_hash[:8]}_{parent_section_idx}"
                            parent_chunks.append({
                                "parent_id": p_id,
                                "file_hash": file_hash,
                                "section_index": parent_section_idx,
                                "breadcrumb": s_bc,
                                "heading": s_heading,
                                "content": p_body,
                                "token_count": count_tokens(p_body),
                            })
                            parent_section_idx += 1
                            line_acc = [line]
                            line_toks = lt
                        else:
                            line_acc.append(line)
                            line_toks += lt

                    if line_acc:
                        p_body = "\n".join(line_acc)
                        p_id = f"parent_{file_hash[:8]}_{parent_section_idx}"
                        parent_chunks.append({
                            "parent_id": p_id,
                            "file_hash": file_hash,
                            "section_index": parent_section_idx,
                            "breadcrumb": s_bc,
                            "heading": s_heading,
                            "content": p_body,
                            "token_count": count_tokens(p_body),
                        })
                        parent_section_idx += 1
                    continue

                if cur_p_tokens + p_toks > 1400 and cur_p_paras:
                    p_body = "\n\n".join(cur_p_paras)
                    p_id = f"parent_{file_hash[:8]}_{parent_section_idx}"
                    parent_chunks.append({
                        "parent_id": p_id,
                        "file_hash": file_hash,
                        "section_index": parent_section_idx,
                        "breadcrumb": s_bc,
                        "heading": s_heading,
                        "content": p_body,
                        "token_count": count_tokens(p_body),
                    })
                    parent_section_idx += 1
                    cur_p_paras = [para]
                    cur_p_tokens = p_toks
                else:
                    cur_p_paras.append(para)
                    cur_p_tokens += p_toks

            if cur_p_paras:
                p_body = "\n\n".join(cur_p_paras)
                p_id = f"parent_{file_hash[:8]}_{parent_section_idx}"
                parent_chunks.append({
                    "parent_id": p_id,
                    "file_hash": file_hash,
                    "section_index": parent_section_idx,
                    "breadcrumb": s_bc,
                    "heading": s_heading,
                    "content": p_body,
                    "token_count": count_tokens(p_body),
                })
                parent_section_idx += 1

    # Step 4: Compile compact doc_map (max ~120 tokens, e.g. §1 Intro | §2 Design | ...)
    headings: List[str] = []
    for s in raw_sections:
        h = s.get("heading", "").strip()
        if h and h not in headings:
            headings.append(h)

    doc_map_parts: List[str] = []
    if headings:
        for i, h in enumerate(headings, 1):
            clean_h = re.sub(r"^[#\s]+", "", h).strip()
            part = f"§{i} {clean_h}"
            candidate = " | ".join(doc_map_parts + [part])
            if count_tokens(candidate) > 120:
                break
            doc_map_parts.append(part)
        doc_map = " | ".join(doc_map_parts) if doc_map_parts else f"§1 {headings[0][:80]}"
    else:
        for i, p in enumerate(parent_chunks, 1):
            first_line = p["content"].splitlines()[0][:45].strip()
            part = f"§{i} {first_line or f'Section {i}'}"
            candidate = " | ".join(doc_map_parts + [part])
            if count_tokens(candidate) > 120:
                break
            doc_map_parts.append(part)
        doc_map = " | ".join(doc_map_parts) if doc_map_parts else "§1 Overview"

    # Step 5: Child Chunker
    # Sub-split each Parent Chunk into granular Child Chunks.
    # Keep whole stanzas/paragraphs (\n\n blocks) intact inside a Child Chunk up to 300 tokens without splitting into sentences or lines.
    # Only if a single continuous block without \n\n exceeds 300 tokens:
    #   - If it has lines (\n), split on complete line boundaries (\n) up to 250 tokens without breaking lines in half.
    #   - If unbroken text, split on sentence/word boundaries.
    #   - Only apply the 25-token overlap between slices of that single sliced block.
    # NEVER apply _extract_overlap across separate stanzas (\n\n). When moving to a new stanza, start the new chunk cleanly without duplicating the last line of the previous stanza.
    child_chunks: List[Dict[str, Any]] = []
    global_child_idx = 0

    for p in parent_chunks:
        p_id = p["parent_id"]
        p_bc = p["breadcrumb"]
        p_content = p["content"]

        blocks = _parse_content_blocks(p_content)

        def _emit_child(body_text: str):
            nonlocal global_child_idx
            clean_body = body_text.strip()
            if not clean_body:
                return
            full_child = f"{p_bc}\n{clean_body}"
            c_id = f"child_{file_hash[:8]}_{global_child_idx}"
            child_chunks.append({
                "child_id": c_id,
                "parent_id": p_id,
                "file_hash": file_hash,
                "chunk_index": global_child_idx,
                "breadcrumb": p_bc,
                "content": full_child,
                "token_count": count_tokens(full_child),
            })
            global_child_idx += 1

        cur_units: List[str] = []
        cur_unit_toks = 0

        def _flush_cur_units():
            nonlocal cur_units, cur_unit_toks
            if cur_units:
                _emit_child("\n\n".join(cur_units))
                cur_units = []
                cur_unit_toks = 0

        for block_type, b_content, meta in blocks:
            if block_type == "table":
                _flush_cur_units()
                t_header = meta["header"]
                t_rows = meta["rows"]
                row_slice: List[str] = []
                for row in t_rows:
                    row_slice.append(row)
                    slice_text = f"{t_header}\n" + "\n".join(row_slice)
                    if count_tokens(slice_text) >= 180:
                        _emit_child(slice_text)
                        row_slice = []
                if row_slice:
                    _emit_child(f"{t_header}\n" + "\n".join(row_slice))
            else:
                stanza = b_content.strip()
                if not stanza:
                    continue
                s_toks = count_tokens(stanza)

                if s_toks <= 300:
                    # Keep whole stanza/paragraph intact up to 300 tokens without splitting into sentences or lines
                    if cur_units and (cur_unit_toks + s_toks > 250):
                        _flush_cur_units()
                    cur_units.append(stanza)
                    cur_unit_toks += s_toks
                else:
                    # Single continuous block without \n\n exceeds 300 tokens: slice it
                    _flush_cur_units()

                    if "\n" in stanza:
                        # Split on complete line boundaries (\n) up to 250 tokens without breaking lines in half
                        lines = stanza.splitlines()
                        cur_slice_lines: List[str] = []
                        cur_slice_toks = 0

                        for line in lines:
                            lt = count_tokens(line)
                            if lt > 250:
                                # A single huge unbroken line > 250 tokens
                                if cur_slice_lines:
                                    _emit_child("\n".join(cur_slice_lines))
                                    cur_slice_lines = []
                                    cur_slice_toks = 0
                                words = line.split()
                                w_accum = []
                                w_toks = 0
                                for w in words:
                                    wt = count_tokens(w)
                                    if w_toks + wt > 250 and w_accum:
                                        _emit_child(" ".join(w_accum))
                                        overlap_w = w_accum[-25:] if len(w_accum) >= 25 else w_accum
                                        w_accum = list(overlap_w) + [w]
                                        w_toks = count_tokens(" ".join(w_accum))
                                    else:
                                        w_accum.append(w)
                                        w_toks += wt
                                if w_accum:
                                    _emit_child(" ".join(w_accum))
                                continue

                            if cur_slice_toks + lt > 250 and cur_slice_lines:
                                slice_text = "\n".join(cur_slice_lines)
                                _emit_child(slice_text)

                                # Trailing line overlap up to 25 tokens between slices of this block
                                overlap_lines: List[str] = []
                                overlap_toks = 0
                                for prev_l in reversed(cur_slice_lines):
                                    plt = count_tokens(prev_l)
                                    if overlap_toks + plt <= 25:
                                        overlap_lines.insert(0, prev_l)
                                        overlap_toks += plt
                                    else:
                                        break
                                cur_slice_lines = list(overlap_lines) + [line]
                                cur_slice_toks = count_tokens("\n".join(cur_slice_lines))
                            else:
                                cur_slice_lines.append(line)
                                cur_slice_toks += lt

                        if cur_slice_lines:
                            _emit_child("\n".join(cur_slice_lines))
                    else:
                        # Unbroken text without \n: split on sentence/word boundaries
                        sentences = re.split(r"(?<=[.!?])\s+", stanza)
                        cur_slice_sents: List[str] = []
                        cur_slice_toks = 0

                        for s in sentences:
                            s_clean = s.strip()
                            if not s_clean:
                                continue
                            st = count_tokens(s_clean)
                            if st > 250:
                                if cur_slice_sents:
                                    _emit_child(" ".join(cur_slice_sents))
                                    cur_slice_sents = []
                                    cur_slice_toks = 0
                                words = s_clean.split()
                                w_accum = []
                                w_toks = 0
                                for w in words:
                                    wt = count_tokens(w)
                                    if w_toks + wt > 250 and w_accum:
                                        _emit_child(" ".join(w_accum))
                                        overlap_w = w_accum[-25:] if len(w_accum) >= 25 else w_accum
                                        w_accum = list(overlap_w) + [w]
                                        w_toks = count_tokens(" ".join(w_accum))
                                    else:
                                        w_accum.append(w)
                                        w_toks += wt
                                if w_accum:
                                    _emit_child(" ".join(w_accum))
                                continue

                            if cur_slice_toks + st > 250 and cur_slice_sents:
                                slice_text = " ".join(cur_slice_sents)
                                _emit_child(slice_text)
                                overlap = _extract_overlap(slice_text, max_tokens=25)
                                cur_slice_sents = [overlap, s_clean] if overlap else [s_clean]
                                cur_slice_toks = count_tokens(" ".join(cur_slice_sents))
                            else:
                                cur_slice_sents.append(s_clean)
                                cur_slice_toks += st

                        if cur_slice_sents:
                            _emit_child(" ".join(cur_slice_sents))

        _flush_cur_units()

    return parent_chunks, child_chunks, doc_map


def _parse_content_blocks(content: str) -> List[Tuple[str, str, Dict[str, Any]]]:
    """Parse text into list of (block_type, block_content, metadata)."""
    blocks = []
    lines = content.splitlines()
    idx = 0
    num_lines = len(lines)
    text_lines: List[str] = []

    def _flush_text():
        if text_lines:
            t = "\n".join(text_lines).strip()
            if t:
                for para in t.split("\n\n"):
                    p_clean = para.strip()
                    if p_clean:
                        blocks.append(("text", p_clean, {}))
            text_lines.clear()

    while idx < num_lines:
        line = lines[idx]
        stripped = line.strip()

        # Check for start of markdown table (table header line followed by separator line)
        if _is_table_row(stripped) and (idx + 1 < num_lines) and _is_table_separator(lines[idx + 1]):
            _flush_text()
            header_line = stripped
            sep_line = lines[idx + 1].strip()
            table_header = f"{header_line}\n{sep_line}"
            idx += 2
            table_rows = []
            while idx < num_lines and _is_table_row(lines[idx].strip()):
                table_rows.append(lines[idx].strip())
                idx += 1
            blocks.append(("table", "", {"header": table_header, "rows": table_rows}))
            continue
        else:
            text_lines.append(line)
            idx += 1

    _flush_text()
    return blocks


# -----------------------------------------------------------------------------
# CORE DOC RAG ENGINE CLASS
# -----------------------------------------------------------------------------
class DocRAGEngine:
    """
    Core Document RAG Engine owning isolated document storage and the Parent-Child RAG pipeline:
    - SQLite persistence in database/doc_index.db
    - ChromaDB vector collection in database/doc_vectors/
    - Hybrid Search (ChromaDB + SQLite FTS5) with RRF
    """

    def __init__(
        self,
        db_path: Optional[str] = None,
        vector_dir: Optional[str] = None,
        memory_engine=None,
        db_manager=None,
    ):
        self.db_path = Path(db_path) if db_path else DEFAULT_DOC_DB_PATH
        self.vector_dir = Path(vector_dir) if vector_dir else DEFAULT_DOC_VECTORS_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.vector_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._indexing_locks: Dict[str, threading.Lock] = {}
        self._indexing_locks_guard = threading.Lock()
        self.memory_engine = memory_engine
        self.db_manager = db_manager

        self._init_sqlite()
        self._init_chroma()

    def _get_hash_lock(self, file_hash: str) -> threading.Lock:
        with self._indexing_locks_guard:
            if file_hash not in self._indexing_locks:
                self._indexing_locks[file_hash] = threading.Lock()
            return self._indexing_locks[file_hash]

    def _init_sqlite(self):
        """Initialize SQLite tables and FTS5 index in database/doc_index.db."""
        with self._lock:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("PRAGMA synchronous=NORMAL;")
                conn.execute("PRAGMA foreign_keys=ON;")

                # 1. parent_chunks table
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS parent_chunks (
                        parent_id TEXT PRIMARY KEY,
                        file_hash TEXT NOT NULL,
                        section_index INTEGER NOT NULL,
                        breadcrumb TEXT NOT NULL,
                        heading TEXT DEFAULT '',
                        content TEXT NOT NULL,
                        token_count INTEGER NOT NULL
                    );
                """)
                conn.execute("""
                    CREATE INDEX IF NOT EXISTS idx_parent_file_hash 
                    ON parent_chunks(file_hash, section_index);
                """)

                # 2. child_chunks table
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS child_chunks (
                        child_id TEXT PRIMARY KEY,
                        parent_id TEXT NOT NULL,
                        file_hash TEXT NOT NULL,
                        chunk_index INTEGER NOT NULL,
                        breadcrumb TEXT NOT NULL,
                        content TEXT NOT NULL,
                        token_count INTEGER NOT NULL,
                        FOREIGN KEY(parent_id) REFERENCES parent_chunks(parent_id)
                    );
                """)
                conn.execute("""
                    CREATE INDEX IF NOT EXISTS idx_child_file_hash 
                    ON child_chunks(file_hash);
                """)
                conn.execute("""
                    CREATE INDEX IF NOT EXISTS idx_child_parent_id 
                    ON child_chunks(parent_id);
                """)

                # 3. child_chunks_fts FTS5 virtual table
                conn.execute("""
                    CREATE VIRTUAL TABLE IF NOT EXISTS child_chunks_fts USING fts5(
                        child_id UNINDEXED,
                        parent_id UNINDEXED,
                        file_hash UNINDEXED,
                        breadcrumb,
                        content,
                        tokenize='porter unicode61'
                    );
                """)
                conn.commit()

    def _init_chroma(self):
        """Initialize ChromaDB client and collection."""
        try:
            self.chroma_client = chromadb.PersistentClient(path=str(self.vector_dir))
            self.chroma_collection = self.chroma_client.get_or_create_collection(
                name="doc_child_chunks",
                metadata={"hnsw:space": "cosine"}
            )
        except Exception as e:
            print(f"⚠️ DocRAGEngine: Failed to initialize ChromaDB: {e}")
            self.chroma_client = None
            self.chroma_collection = None

    def bind_runtime(self, memory_engine=None, db_manager=None):
        """Bind shared StateManager MemoryEngine and DBManager singletons."""
        if memory_engine is not None:
            self.memory_engine = memory_engine
        if db_manager is not None:
            self.db_manager = db_manager

    def _get_memory_engine(self):
        if self.memory_engine is None:
            try:
                from memory_engine import MemoryEngine
                self.memory_engine = MemoryEngine()
            except Exception as e:
                print(f"⚠️ DocRAGEngine: Failed to load MemoryEngine: {e}")
        return self.memory_engine

    def _get_db_manager(self):
        if self.db_manager is None:
            try:
                from db_manager import DBManager
                self.db_manager = DBManager()
            except Exception as e:
                print(f"⚠️ DocRAGEngine: Failed to load DBManager: {e}")
        return self.db_manager

    def split_document(
        self,
        markdown_text: str,
        filename: str,
        file_hash: str
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], str]:
        """Wrapper for splitting markdown text into parent and child chunks."""
        return split_markdown_into_parents_and_children(markdown_text, filename, file_hash)

    # -------------------------------------------------------------------------
    # INDEXING
    # -------------------------------------------------------------------------
    def _get_cached_index(self, file_hash: str) -> Dict[str, Any]:
        with self._lock:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT count(*) FROM child_chunks WHERE file_hash = ?", (file_hash,))
                c_count = cursor.fetchone()[0]
                cursor.execute("SELECT count(*) FROM parent_chunks WHERE file_hash = ?", (file_hash,))
                p_count = cursor.fetchone()[0]
        doc_map = self.get_document_map(file_hash)
        return {
            "file_hash": file_hash,
            "doc_map": doc_map or "",
            "parent_count": p_count,
            "child_count": c_count,
            "cached": True
        }

    def index_document(self, file_hash: str, markdown_text: str, filename: str) -> Dict[str, Any]:
        """
        Indexes a document into Parent-Child RAG storage.
        
        1. Checks if file_hash is already indexed in doc_index.db. If so, returns existing summary/doc_map.
        2. Generates parent and child chunks outside the per-hash lock.
        3. Inserts chunks into parent_chunks, child_chunks, and child_chunks_fts via executemany in a background thread.
        4. Simultaneously embeds child chunks using memory_engine._embed_batch (batch_size=128) and upserts to ChromaDB.
        5. Updates db_manager.update_document_index_status(file_hash, True, doc_map).
        6. Prints stage-by-stage timing telemetry and returns index stats.
        """
        if not file_hash or not markdown_text:
            return {"file_hash": file_hash, "doc_map": "", "parent_count": 0, "child_count": 0}

        # 1a. Fast pre-split cache check
        if self.is_indexed(file_hash):
            return self._get_cached_index(file_hash)

        # 2. Split document into parent and child chunks outside per-hash lock
        t_split_start = time.perf_counter()
        parents, children, doc_map = self.split_document(markdown_text, filename, file_hash)
        t_split = time.perf_counter() - t_split_start

        if not parents or not children:
            return {
                "file_hash": file_hash,
                "doc_map": doc_map,
                "parent_count": len(parents),
                "child_count": len(children)
            }

        with self._get_hash_lock(file_hash):
            # 1b. Double-checked cache check inside per-hash lock
            if self.is_indexed(file_hash):
                return self._get_cached_index(file_hash)

            # 3. Prepare SQLite batch insert helper
            def _write_sqlite() -> float:
                t_sq_start = time.perf_counter()
                parent_rows = [
                    (
                        p["parent_id"], p["file_hash"], p["section_index"],
                        p["breadcrumb"], p["heading"], p["content"], p["token_count"]
                    )
                    for p in parents
                ]
                child_rows = [
                    (
                        c["child_id"], c["parent_id"], c["file_hash"],
                        c["chunk_index"], c["breadcrumb"], c["content"], c["token_count"]
                    )
                    for c in children
                ]
                fts_rows = [
                    (
                        c["child_id"], c["parent_id"], c["file_hash"],
                        c["breadcrumb"], c["content"]
                    )
                    for c in children
                ]
                with self._lock:
                    with sqlite3.connect(self.db_path) as conn:
                        cursor = conn.cursor()
                        cursor.executemany("""
                            INSERT OR REPLACE INTO parent_chunks (
                                parent_id, file_hash, section_index, breadcrumb, heading, content, token_count
                            ) VALUES (?, ?, ?, ?, ?, ?, ?)
                        """, parent_rows)

                        cursor.execute("DELETE FROM child_chunks_fts WHERE file_hash = ?", (file_hash,))

                        cursor.executemany("""
                            INSERT OR REPLACE INTO child_chunks (
                                child_id, parent_id, file_hash, chunk_index, breadcrumb, content, token_count
                            ) VALUES (?, ?, ?, ?, ?, ?, ?)
                        """, child_rows)

                        cursor.executemany("""
                            INSERT INTO child_chunks_fts (
                                child_id, parent_id, file_hash, breadcrumb, content
                            ) VALUES (?, ?, ?, ?, ?)
                        """, fts_rows)
                        conn.commit()
                return time.perf_counter() - t_sq_start

            # 4. Run SQLite insertion in background thread while embedding runs in-process via ONNX Runtime
            t_sqlite = 0.0
            t_embed = 0.0
            t_chroma = 0.0
            vector_err: Optional[Exception] = None
            mem_engine = self._get_memory_engine()

            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
                sqlite_future = executor.submit(_write_sqlite)

                if mem_engine and self.chroma_collection:
                    child_texts = [c["content"] for c in children]
                    try:
                        t_emb_start = time.perf_counter()
                        embeddings = mem_engine._embed_batch(child_texts, batch_size=128, is_query=False)
                        t_embed = time.perf_counter() - t_emb_start
                        if not embeddings or len(embeddings) != len(children):
                            raise RuntimeError(
                                f"Embedding count mismatch: got {len(embeddings) if embeddings else 0}, expected {len(children)}"
                            )

                        t_chr_start = time.perf_counter()
                        chroma_batch_size = 200
                        for i in range(0, len(children), chroma_batch_size):
                            batch_c = children[i:i + chroma_batch_size]
                            batch_emb = embeddings[i:i + chroma_batch_size]
                            batch_metadatas: List[Metadata] = [{
                                "child_id": str(c["child_id"]),
                                "parent_id": str(c["parent_id"]),
                                "file_hash": file_hash,
                                "chunk_index": int(c["chunk_index"]),
                                "breadcrumb": str(c["breadcrumb"]),
                            } for c in batch_c]
                            self.chroma_collection.upsert(
                                ids=[str(c["child_id"]) for c in batch_c],
                                embeddings=[e.tolist() if hasattr(e, "tolist") else e for e in batch_emb],
                                documents=[str(c["content"]) for c in batch_c],
                                metadatas=batch_metadatas,
                            )
                        t_chroma = time.perf_counter() - t_chr_start
                    except Exception as e:
                        vector_err = e
                        print(f"⚠️ DocRAGEngine: Failed to embed or store child chunks in ChromaDB: {e}")

                t_sqlite = sqlite_future.result()

            if vector_err is not None:
                with self._lock:
                    with sqlite3.connect(self.db_path) as conn:
                        conn.execute("DELETE FROM child_chunks_fts WHERE file_hash = ?", (file_hash,))
                        conn.execute("DELETE FROM child_chunks WHERE file_hash = ?", (file_hash,))
                        conn.execute("DELETE FROM parent_chunks WHERE file_hash = ?", (file_hash,))
                        conn.commit()
                if self.chroma_collection:
                    try:
                        self.chroma_collection.delete(where={"file_hash": file_hash})
                    except Exception:
                        pass
                return {
                    "file_hash": file_hash,
                    "doc_map": "",
                    "parent_count": 0,
                    "child_count": 0,
                    "error": str(vector_err),
                }

            print(f"[DocRAG Perf] Split: {t_split:.2f}s | SQLite: {t_sqlite:.2f}s | Embed ({len(children)} chunks): {t_embed:.2f}s | Chroma: {t_chroma:.2f}s")

            # 5. Update SQLite documents table in db_manager
            db_mgr = self._get_db_manager()
            if db_mgr:
                try:
                    db_mgr.update_document_index_status(file_hash, True, doc_map)
                except Exception as e:
                    print(f"⚠️ DocRAGEngine: Failed to update DBManager index status: {e}")

            return {
                "file_hash": file_hash,
                "doc_map": doc_map,
                "parent_count": len(parents),
                "child_count": len(children)
            }

    # -------------------------------------------------------------------------
    # HYBRID RETRIEVAL & RRF
    # -------------------------------------------------------------------------
    @staticmethod
    def sanitize_fts_query(query: str) -> str:
        """Extract non-stopword alphanumeric tokens and format for safe SQLite FTS5 query."""
        if not query:
            return ""
        tokens = [
            tok for tok in re.findall(r"\b[a-zA-Z0-9_]{2,}\b", query)
            if tok.lower() not in _FTS_STOPWORDS
        ]
        if not tokens:
            return ""
        return " OR ".join(f'"{tok}"' for tok in tokens)

    def _try_range_lookup(
        self, file_hash: str, query: str, top_k: int = 3
    ) -> Optional[RetrievalResult]:
        """
        Deterministic sequential retrieval for explicit page ranges (e.g. 'pages 6-9')
        or numbered item/question ranges (e.g. 'solve questions 42-60', 'Q42 to Q60').
        Vector/BM25 top-K search misses intermediate numbers in a range; this fetches
        the contiguous parent_chunks span in exact document order.
        """
        q_low = query.lower()
        page_range_m = re.search(
            r"\b(?:pages?|pp\.?)\s*(\d{1,4})\s*(?:-|–|—|to|through)\s*(\d{1,4})\b",
            q_low,
        )
        single_page_m = None if page_range_m else re.search(r"\bpage\s*(\d{1,4})\b", q_low)

        item_range_m = re.search(
            r"\b(?:questions?|qs?|problems?|items?|exercises?|nos?\.?|numbers?)\s*#?\s*(\d{1,4})\s*(?:-|–|—|to|through)\s*#?\s*(\d{1,4})\b",
            q_low,
        )
        if not item_range_m and not page_range_m and not single_page_m:
            if re.search(r"\b(?:solve|answer|explain|list|show|do|complete)\b", q_low):
                item_range_m = re.search(r"\b(\d{1,4})\s*(?:-|–|—|to)\s*(\d{1,4})\b", q_low)

        if not page_range_m and not single_page_m and not item_range_m:
            return None

        try:
            with self._lock:
                with sqlite3.connect(self.db_path) as conn:
                    cursor = conn.cursor()
                    cursor.execute(
                        """
                        SELECT parent_id, file_hash, section_index, breadcrumb, heading, content, token_count
                        FROM parent_chunks
                        WHERE file_hash = ?
                        ORDER BY section_index ASC
                        """,
                        (file_hash,),
                    )
                    rows = cursor.fetchall()
        except Exception as e:
            print(f"⚠️ DocRAGEngine: range lookup SQLite read failed: {e}")
            return None

        if not rows:
            return None

        max_span = max(int(top_k or 3), 6)
        selected_rows: List[Tuple[Any, ...]] = []

        if page_range_m or single_page_m:
            if page_range_m:
                start_p, end_p = int(page_range_m.group(1)), int(page_range_m.group(2))
            else:
                assert single_page_m is not None
                start_p = end_p = int(single_page_m.group(1))
            if start_p > end_p:
                start_p, end_p = end_p, start_p
            target_pages = set(range(start_p, min(end_p, start_p + 20) + 1))
            for row in rows:
                heading_str = f"{row[3] or ''} {row[4] or ''}"
                pm = re.search(r"\bPage\s+(\d{1,4})\b", heading_str, flags=re.IGNORECASE)
                if pm and int(pm.group(1)) in target_pages:
                    selected_rows.append(row)
        elif item_range_m:
            start_n, end_n = int(item_range_m.group(1)), int(item_range_m.group(2))
            if start_n > end_n:
                start_n, end_n = end_n, start_n
            # Ignore year ranges like 2020-2025
            if start_n >= 1900 or (end_n - start_n) > 100:
                return None
            target_nums = set(range(start_n, end_n + 1))
            num_pat = re.compile(r"(?m)^\s*(?:Q\.?\s*)?(\d{1,4})\s*[\.\):]")
            matched_indices: List[int] = []
            for idx, row in enumerate(rows):
                content_str = str(row[5] or "")
                found_in_chunk = {int(m.group(1)) for m in num_pat.finditer(content_str)}
                if found_in_chunk & target_nums:
                    matched_indices.append(idx)
            if matched_indices:
                lo, hi = matched_indices[0], matched_indices[-1]
                selected_rows = rows[lo : hi + 1]

        if not selected_rows:
            return None

        selected_rows = selected_rows[:max_span]
        winning_parents: List[Dict[str, Any]] = [
            {
                "parent_id": row[0],
                "file_hash": row[1],
                "section_index": row[2],
                "breadcrumb": row[3],
                "heading": row[4],
                "content": row[5],
                "token_count": row[6],
                "rrf_score": 1.0,
            }
            for row in selected_rows
        ]
        print(
            f"🎯 [DocRAG Range] Matched {len(winning_parents)} sequential section(s) for query: {query!r}"
        )
        return RetrievalResult(
            parent_chunks=winning_parents,
            max_vector_sim=1.0,
            fts_hit_count=len(winning_parents),
            max_rrf_score=1.0,
            is_relevant=True,
            max_rerank_score=None,
            reranked=False,
        )

    def search(
        self,
        file_hash: str,
        query: str,
        top_k: int = 3,
        use_reranker: Optional[bool] = None,
        rerank_top_n: Optional[int] = None,
        dense_weight: float = DEFAULT_DENSE_WEIGHT,
        fts_weight: float = DEFAULT_FTS_WEIGHT,
        query_instruction: Optional[str] = None,
    ) -> RetrievalResult:
        """
        Hybrid search combining semantic ChromaDB vector query and lexical SQLite FTS5 BM25 query.
        Applies Reciprocal Rank Fusion (k=60) with parent hit booster and optional ONNX reranking.
        """
        if not file_hash or not query or not query.strip():
            return RetrievalResult(
                parent_chunks=[],
                max_vector_sim=0.0,
                fts_hit_count=0,
                max_rrf_score=0.0,
                is_relevant=False,
                max_rerank_score=None,
                reranked=False,
            )

        corpus_wide = (file_hash == "*")
        fetch_k = max(PRE_RRF_LANE_TOP_K, top_k)
        rerank_enabled = ENABLE_DOC_RERANKER if use_reranker is None else bool(use_reranker)
        clean_query = query.strip()

        # 0. Deterministic Page-Range / Numbered-Item Range Lookup (e.g. "questions 42-60", "pages 6-9")
        if not corpus_wide:
            range_result = self._try_range_lookup(file_hash, clean_query, top_k=top_k)
            if range_result is not None:
                return range_result

        vec_hits: List[Tuple[str, str, float, int]] = []  # (child_id, parent_id, sim, rank_vec)
        child_texts: Dict[str, str] = {}
        max_vec_sim = 0.0

        # 1. ChromaDB Vector Search
        mem_engine = self._get_memory_engine()
        if mem_engine and self.chroma_collection:
            try:
                if query_instruction is not None:
                    query_embeddings = mem_engine._embed_batch(
                        [clean_query], is_query=True, query_instruction=query_instruction
                    )
                else:
                    query_embeddings = mem_engine._embed_batch([clean_query], is_query=True)
                if query_embeddings:
                    q_emb = query_embeddings[0]
                    total_count = self.chroma_collection.count()
                    if total_count > 0:
                        query_kwargs: Dict[str, Any] = {
                            "query_embeddings": [q_emb.tolist() if hasattr(q_emb, "tolist") else q_emb],
                            "n_results": min(fetch_k, total_count),
                            "include": ["distances", "metadatas", "documents"],
                        }
                        if not corpus_wide:
                            query_kwargs["where"] = {"file_hash": file_hash}
                        res = self.chroma_collection.query(**query_kwargs)
                        raw_ids = res.get("ids") if res else None
                        if res and raw_ids and raw_ids[0]:
                            raw_docs = res.get("documents")
                            docs = raw_docs[0] if raw_docs else []
                            raw_dists = res.get("distances")
                            dists = raw_dists[0] if raw_dists else []
                            raw_metas = res.get("metadatas")
                            metas = raw_metas[0] if raw_metas else []
                            for idx, c_id in enumerate(raw_ids[0]):
                                dist = float(dists[idx]) if idx < len(dists) else 1.0
                                sim = max(0.0, 1.0 - dist)
                                meta = metas[idx] if idx < len(metas) and metas[idx] is not None else {}
                                p_id = str(meta.get("parent_id") or "")
                                rank_vec = idx + 1
                                vec_hits.append((str(c_id), p_id, sim, rank_vec))
                                if idx < len(docs) and docs[idx] is not None:
                                    child_texts[str(c_id)] = str(docs[idx])
                                if sim > max_vec_sim:
                                    max_vec_sim = sim
            except Exception as e:
                print(f"⚠️ DocRAGEngine: Chroma vector search failed: {e}")

        # 2. SQLite FTS5 Lexical Search
        fts_hits: List[Tuple[str, str, float, int]] = []  # (child_id, parent_id, bm25, rank_fts)
        sanitized_fts = self.sanitize_fts_query(clean_query)

        if sanitized_fts:
            try:
                with self._lock:
                    with sqlite3.connect(self.db_path) as conn:
                        cursor = conn.cursor()
                        if corpus_wide:
                            cursor.execute("""
                                SELECT child_id, parent_id, (-1.0 * bm25(child_chunks_fts, 0.0, 0.0, 0.0, 2.0, 1.5)) AS bm25_score
                                FROM child_chunks_fts
                                WHERE child_chunks_fts MATCH ?
                                ORDER BY bm25_score DESC
                                LIMIT ?
                            """, (sanitized_fts, fetch_k))
                        else:
                            cursor.execute("""
                                SELECT child_id, parent_id, (-1.0 * bm25(child_chunks_fts, 0.0, 0.0, 0.0, 2.0, 1.5)) AS bm25_score
                                FROM child_chunks_fts
                                WHERE child_chunks_fts MATCH ? AND file_hash = ?
                                ORDER BY bm25_score DESC
                                LIMIT ?
                            """, (sanitized_fts, file_hash, fetch_k))
                        rows = cursor.fetchall()
                        for idx, row in enumerate(rows):
                            c_id, p_id, bm25_score = row[0], row[1], row[2]
                            rank_fts = idx + 1
                            fts_hits.append((c_id, p_id, bm25_score, rank_fts))
            except Exception as e:
                print(f"⚠️ DocRAGEngine: SQLite FTS5 search failed: {e}")

        fts_hit_count = len(fts_hits)

        # 3. Weighted RRF Math (k=60)
        k = 60
        child_rrf: Dict[str, float] = defaultdict(float)
        child_to_parent: Dict[str, str] = {}

        for c_id, p_id, sim, rank_vec in vec_hits:
            child_rrf[c_id] += float(dense_weight) * (1.0 / (k + rank_vec))
            if p_id:
                child_to_parent[c_id] = p_id

        for c_id, p_id, bm25_score, rank_fts in fts_hits:
            child_rrf[c_id] += float(fts_weight) * (1.0 / (k + rank_fts))
            if p_id:
                child_to_parent[c_id] = p_id

        # 4. Parent Score Calculation: max(child_rrf in parent) * (1.0 + 0.12 * min(hits - 1, 4))
        parent_child_scores: Dict[str, List[float]] = defaultdict(list)
        for c_id, score in child_rrf.items():
            p_id = child_to_parent.get(c_id)
            if p_id:
                parent_child_scores[p_id].append(score)

        parent_scores: Dict[str, float] = {}
        for p_id, scores in parent_child_scores.items():
            hits = len(scores)
            max_c_rrf = max(scores)
            p_score = max_c_rrf * (1.0 + 0.12 * min(hits - 1, 4))
            parent_scores[p_id] = p_score

        sorted_parent_ids = sorted(parent_scores.keys(), key=lambda pid: parent_scores[pid], reverse=True)
        max_rrf_score = max(parent_scores.values()) if parent_scores else 0.0

        # 4b. Optional ONNX Cross-Encoder Reranking (MaxP parent promotion)
        parent_rerank_score: Dict[str, float] = {}
        max_rerank_score: Optional[float] = None
        reranked = False
        scored_cids: List[str] = []
        rerank_scores: List[float] = []

        if rerank_enabled and child_rrf:
            cand_limit = rerank_top_n if rerank_top_n is not None else RERANK_CANDIDATE_CHILDREN
            candidate_cids = sorted(
                child_rrf.keys(),
                key=lambda cid: child_rrf[cid],
                reverse=True,
            )[:cand_limit]

            missing_cids = [cid for cid in candidate_cids if cid not in child_texts]
            if missing_cids:
                try:
                    placeholders = ",".join("?" for _ in missing_cids)
                    with self._lock:
                        with sqlite3.connect(self.db_path) as conn:
                            cursor = conn.cursor()
                            cursor.execute(
                                f"SELECT child_id, content FROM child_chunks WHERE child_id IN ({placeholders})",
                                tuple(missing_cids),
                            )
                            for cid, content in cursor.fetchall():
                                if content is not None:
                                    child_texts[cid] = content
                except Exception as e:
                    print(f"⚠️ DocRAGEngine: Failed to fetch missing child texts for reranking: {e}")

            scored_cids = [cid for cid in candidate_cids if cid in child_texts]
            if scored_cids:
                candidate_texts = [child_texts[cid] for cid in scored_cids]
                try:
                    try:
                        from onnx_reranker import get_doc_reranker
                    except ImportError:
                        from backend.onnx_reranker import get_doc_reranker

                    t_rerank = time.perf_counter()
                    rerank_scores = get_doc_reranker().score(clean_query, candidate_texts)
                    rerank_ms = (time.perf_counter() - t_rerank) * 1000.0

                    if rerank_scores and len(rerank_scores) == len(scored_cids):
                        max_rerank_score = max(rerank_scores)
                        print(
                            f"[DocRAG Rerank] Scored {len(scored_cids)} child chunks in "
                            f"{rerank_ms:.0f}ms (max_score={max_rerank_score:.3f})"
                        )
                        parent_rerank_lists: Dict[str, List[float]] = defaultdict(list)
                        for cid, r_score in zip(scored_cids, rerank_scores):
                            pid = child_to_parent.get(cid)
                            if pid:
                                parent_rerank_lists[pid].append(r_score)

                        parent_rerank_score = {
                            pid: max(vals)
                            for pid, vals in parent_rerank_lists.items()
                            if vals
                        }
                        reranked_pids = sorted(
                            [pid for pid in sorted_parent_ids if pid in parent_rerank_score],
                            key=lambda pid: (parent_rerank_score[pid], parent_scores[pid]),
                            reverse=True,
                        )
                        unreranked_pids = [
                            pid for pid in sorted_parent_ids if pid not in parent_rerank_score
                        ]
                        sorted_parent_ids = reranked_pids + unreranked_pids
                        reranked = True
                except Exception as e:
                    print(f"⚠️ DocRAGEngine: ONNX reranking failed, falling back to RRF: {e}")
                    parent_rerank_score = {}
                    max_rerank_score = None
                    reranked = False

        # Track the highest-scoring child chunk per parent for match-centered context windowing
        best_child_for_parent: Dict[str, str] = {}
        child_score_map: Dict[str, float] = dict(child_rrf)
        if reranked and scored_cids and rerank_scores:
            for cid, r_score in zip(scored_cids, rerank_scores):
                child_score_map[cid] = float(r_score) + 1000.0  # Prioritize reranked children

        for c_id, p_id in child_to_parent.items():
            if not p_id:
                continue
            prev_cid = best_child_for_parent.get(p_id)
            if prev_cid is None or child_score_map.get(c_id, -1e9) > child_score_map.get(prev_cid, -1e9):
                best_child_for_parent[p_id] = c_id

        # 5. Parent Promotion
        winning_parents: List[Dict[str, Any]] = []
        target_pids = sorted_parent_ids[:top_k]

        if target_pids:
            with self._lock:
                with sqlite3.connect(self.db_path) as conn:
                    cursor = conn.cursor()
                    for pid in target_pids:
                        cursor.execute("""
                            SELECT parent_id, file_hash, section_index, breadcrumb, heading, content, token_count
                            FROM parent_chunks
                            WHERE parent_id = ?
                        """, (pid,))
                        row = cursor.fetchone()
                        if row:
                            matched_passage = ""
                            best_cid = best_child_for_parent.get(pid)
                            if best_cid:
                                matched_passage = child_texts.get(best_cid, "")
                                if not matched_passage:
                                    cursor.execute(
                                        "SELECT content FROM child_chunks WHERE child_id = ?",
                                        (best_cid,),
                                    )
                                    c_row = cursor.fetchone()
                                    if c_row and c_row[0]:
                                        matched_passage = str(c_row[0])
                            parent_dict: Dict[str, Any] = {
                                "parent_id": row[0],
                                "file_hash": row[1],
                                "section_index": row[2],
                                "breadcrumb": row[3],
                                "heading": row[4],
                                "content": row[5],
                                "token_count": row[6],
                                "rrf_score": parent_scores.get(pid, 0.0),
                            }
                            if matched_passage:
                                parent_dict["matched_passage"] = matched_passage
                            if pid in parent_rerank_score:
                                parent_dict["rerank_score"] = round(parent_rerank_score[pid], 4)
                            winning_parents.append(parent_dict)

        # Relevance threshold check
        if reranked and max_rerank_score is not None:
            is_relevant = max_rerank_score >= RERANK_RELEVANCE_THRESHOLD
        else:
            is_relevant = (max_vec_sim >= 0.42 or fts_hit_count >= 1)

        return RetrievalResult(
            parent_chunks=winning_parents,
            max_vector_sim=max_vec_sim,
            fts_hit_count=fts_hit_count,
            max_rrf_score=max_rrf_score,
            is_relevant=is_relevant,
            max_rerank_score=max_rerank_score,
            reranked=reranked,
            vector_hit_count=len(vec_hits),
        )

    # Aliases
    retrieve = search
    hybrid_search = search

    def is_indexed(self, file_hash: str) -> bool:
        """Check whether a document's chunks exist in the SQLite index."""
        if not file_hash:
            return False
        with self._lock:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT 1 FROM parent_chunks WHERE file_hash = ? LIMIT 1", (file_hash,))
                return cursor.fetchone() is not None

    # -------------------------------------------------------------------------
    # UTILITY METHODS
    # -------------------------------------------------------------------------
    def get_document_map(self, file_hash: str) -> Optional[str]:
        """Fetch doc_map from DBManager or recompile from indexed parent headings."""
        db_mgr = self._get_db_manager()
        if db_mgr:
            doc = db_mgr.get_document_by_hash(file_hash)
            if doc and doc.get("doc_map"):
                return doc["doc_map"]

        with self._lock:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT heading FROM parent_chunks 
                    WHERE file_hash = ? AND heading != '' 
                    ORDER BY section_index ASC
                """, (file_hash,))
                rows = cursor.fetchall()
                if rows:
                    parts = [f"§{i} {r[0]}" for i, r in enumerate(rows, 1)]
                    return " | ".join(parts[:8])
        return None

    def get_parent_chunk(self, parent_id: str) -> Optional[Dict[str, Any]]:
        """Fetch a specific parent chunk by ID."""
        with self._lock:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT parent_id, file_hash, section_index, breadcrumb, heading, content, token_count
                    FROM parent_chunks
                    WHERE parent_id = ?
                """, (parent_id,))
                row = cursor.fetchone()
                if not row:
                    return None
                return {
                    "parent_id": row[0],
                    "file_hash": row[1],
                    "section_index": row[2],
                    "breadcrumb": row[3],
                    "heading": row[4],
                    "content": row[5],
                    "token_count": row[6],
                }

    def delete_document(self, file_hash: str) -> bool:
        """Purge document chunks from SQLite tables and ChromaDB vector store."""
        if not file_hash:
            return False
        with self._lock:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("DELETE FROM child_chunks_fts WHERE file_hash = ?", (file_hash,))
                conn.execute("DELETE FROM child_chunks WHERE file_hash = ?", (file_hash,))
                conn.execute("DELETE FROM parent_chunks WHERE file_hash = ?", (file_hash,))
                conn.commit()

        if self.chroma_collection:
            try:
                self.chroma_collection.delete(where={"file_hash": file_hash})
            except Exception as e:
                print(f"⚠️ Failed to delete vectors from ChromaDB for {file_hash}: {e}")

        db_mgr = self._get_db_manager()
        if db_mgr:
            try:
                db_mgr.update_document_index_status(file_hash, False, None)
            except Exception:
                pass
        return True


# Lazy global default instance (avoids import-time disk/DB creation)
_doc_rag_engine_lock = threading.Lock()
_default_doc_rag_engine: Optional[DocRAGEngine] = None


def get_doc_rag_engine() -> DocRAGEngine:
    """Return the lazily initialized process-wide DocRAGEngine singleton."""
    global _default_doc_rag_engine
    if _default_doc_rag_engine is None:
        with _doc_rag_engine_lock:
            if _default_doc_rag_engine is None:
                _default_doc_rag_engine = DocRAGEngine()
    return _default_doc_rag_engine


class _LazyDocRAGEngineProxy:
    """Backwards-compatible proxy that defers DocRAGEngine instantiation until first attribute use."""

    def __getattr__(self, name: str) -> Any:
        return getattr(get_doc_rag_engine(), name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(get_doc_rag_engine(), name, value)


doc_rag_engine = _LazyDocRAGEngineProxy()
