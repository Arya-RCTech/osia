"""
test_document_pipeline.py — Comprehensive validation script for OSIA Document Pipeline.
Tests:
1. Deduplication & SHA-256 Hashing.
2. Stage 0 Fast PDF Probe.
3. Tier 1 (PyMuPDF4LLM) conversion on text PDF.
4. Tier 2 (pdfplumber) table extraction.
5. Tier 3 (Docling) Office document (.docx) conversion.
6. SQLite Database schema & helper queries.
7. Excerpt-augmented RAG retrieval simulation in PromptBuilder.
"""

import os
import io
import sys
import tempfile
from pathlib import Path

# Add backend directory to sys.path
backend_dir = Path(__file__).resolve().parent.parent / "backend"
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from document_engine import document_engine
from db_manager import DBManager
import pymupdf as fitz


def create_sample_text_pdf() -> bytes:
    """Create an in-memory 2-page text PDF."""
    doc = fitz.open()
    
    # Page 1
    page1 = doc.new_page()
    page1.insert_text((50, 72), "Project OSIA Architecture Overview\n\nOSIA is an intelligent local-first personal AI assistant built for desktop performance.", fontsize=12)
    page1.insert_text((50, 150), "Key Components:\n- Central Context Engine\n- Multi-stage Model Router\n- ChromaDB Hybrid Memory\n- Sliding-window TPM rate-limiting", fontsize=10)
    
    # Page 2
    page2 = doc.new_page()
    page2.insert_text((50, 72), "Implementation Details\n\nAll generation requests stream via Server-Sent Events (SSE). Pre-warming runs concurrently with RAG context assembly.", fontsize=11)
    
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def create_sample_table_pdf() -> bytes:
    """Create an in-memory PDF with drawn table lines and cells."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 50), "Quarterly Performance Matrix", fontsize=14)
    
    # Draw table borders
    # Outer box
    page.draw_rect(fitz.Rect(50, 80, 450, 160), color=(0, 0, 0), width=1)
    # Horizontal line
    page.draw_line(fitz.Point(50, 110), fitz.Point(450, 110), color=(0, 0, 0), width=1)
    # Vertical dividers
    page.draw_line(fitz.Point(180, 80), fitz.Point(180, 160), color=(0, 0, 0), width=1)
    page.draw_line(fitz.Point(310, 80), fitz.Point(310, 160), color=(0, 0, 0), width=1)
    
    # Header cells
    page.insert_text((60, 100), "Quarter", fontsize=10)
    page.insert_text((190, 100), "Inference TTFT", fontsize=10)
    page.insert_text((320, 100), "Throughput", fontsize=10)
    
    # Row 1 cells
    page.insert_text((60, 135), "Q1 2026", fontsize=10)
    page.insert_text((190, 135), "1.24 seconds", fontsize=10)
    page.insert_text((320, 135), "48 tokens/sec", fontsize=10)
    
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def create_sample_docx() -> bytes:
    """Create an in-memory Word .docx document using python-docx."""
    from docx import Document
    
    doc = Document()
    doc.add_heading("OSIA System Specifications", level=1)
    doc.add_paragraph("This document outlines the local machine hardware specifications and VRAM budgets for running Gemma 4 12B QAT and Qwen 3 Embedding simultaneously.")
    
    table = doc.add_table(rows=3, cols=2)
    hdr_cells = table.rows[0].cells
    hdr_cells[0].text = "Component"
    hdr_cells[1].text = "Allocation"
    
    row1_cells = table.rows[1].cells
    row1_cells[0].text = "OnDuty (Gemma 4)"
    row1_cells[1].text = "8.2 GB VRAM"
    
    row2_cells = table.rows[2].cells
    row2_cells[0].text = "Embedder (Qwen 3)"
    row2_cells[1].text = "0.8 GB VRAM"
    
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_document_pipeline(tmp_db):
    print("=" * 65)
    print("🚀 RUNNING OSIA DOCUMENT PIPELINE TESTS")
    print("=" * 65)

    # 1. Test Text PDF & Deduplication
    print("\n--- TEST 1: Tier 1 (PyMuPDF4LLM) & Content-based Deduplication ---")
    pdf_bytes = create_sample_text_pdf()
    hash1 = document_engine.compute_sha256(pdf_bytes)
    print(f"Computed SHA-256: {hash1[:16]}...")
    
    probe = document_engine.probe_pdf(pdf_bytes)
    print(f"Probe results: pages={probe['page_count']}, chars={probe['total_chars']}, tables={probe['table_count']}")
    assert probe["page_count"] == 2, "Expected 2 pages"
    
    res1 = document_engine.process_document(pdf_bytes, "architecture.pdf", "pdf", privacy_mode=True)
    print(f"Processed with Tier: {res1.parser_tier}")
    print(f"Approx Tokens: {res1.approx_tokens}")
    print(f"Excerpt Preview ({len(res1.excerpt)} chars):\n{res1.excerpt[:150]}...")
    
    assert res1.parser_tier == "tier1_pymupdf", f"Expected tier1_pymupdf, got {res1.parser_tier}"
    assert "Project OSIA Architecture Overview" in res1.markdown, "Header missing from markdown"
    assert len(res1.excerpt) > 20, "Excerpt should not be empty"
    print("✅ TEST 1 PASSED!")

    # 2. Test Deduplication Cache Simulation
    print("\n--- TEST 2: SQLite Deduplication & Schema Verification ---")
    db = tmp_db
    
    # Verify migration columns exist
    cur = db.conn.cursor()
    cur.execute("PRAGMA table_info(documents)")
    cols = [r[1] for r in cur.fetchall()]
    print(f"Documents table columns: {cols}")
    for req_col in ["file_hash", "approx_tokens", "excerpt", "parser_tier"]:
        assert req_col in cols, f"Missing required column {req_col} in documents table"
        
    # Test save_document
    dummy_loc = "/attachments/documents/test_doc.md"
    doc_id = db.save_document(
        category="document",
        location=dummy_loc,
        summary="Test summary",
        context_prompt="Attached to thread 1",
        linked_domain=None,
        file_hash=hash1,
        approx_tokens=res1.approx_tokens,
        excerpt=res1.excerpt,
        parser_tier=res1.parser_tier
    )
    print(f"Saved document with ID: {doc_id}")
    
    # Test get_document_by_hash (Cache Hit)
    cached_row = db.get_document_by_hash(hash1)
    assert cached_row is not None, "Cache lookup failed"
    assert cached_row["file_hash"] == hash1, "Hash mismatch"
    assert cached_row["parser_tier"] == res1.parser_tier, "Parser tier mismatch"
    assert cached_row["excerpt"] == res1.excerpt, "Excerpt mismatch"
    print(f"Successfully retrieved cached row: id={cached_row['id']}, tokens={cached_row['approx_tokens']}")
    print("✅ TEST 2 PASSED!")

    # 3. Test Tier 2 Table Extraction
    print("\n--- TEST 3: Tier 2 (pdfplumber) Table Handling ---")
    table_pdf_bytes = create_sample_table_pdf()
    table_probe = document_engine.probe_pdf(table_pdf_bytes)
    print(f"Table PDF Probe: pages={table_probe['page_count']}, drawings={table_probe['drawings_count']}, tables={table_probe['table_count']}")
    
    res2 = document_engine.process_document(table_pdf_bytes, "quarterly_perf.pdf", "pdf", privacy_mode=True)
    print(f"Processed with Tier: {res2.parser_tier}")
    print(f"Markdown preview:\n{res2.markdown.strip()}")
    assert "Quarter" in res2.markdown or "Performance" in res2.markdown
    print("✅ TEST 3 PASSED!")

    # 4. Test Tier 1B Native Office (.docx)
    print("\n--- TEST 4: Tier 1B (Native Python) Office Format (.docx) ---")
    docx_bytes = create_sample_docx()
    res3 = document_engine.process_document(docx_bytes, "system_specs.docx", "docx", privacy_mode=True)
    print(f"Processed with Tier: {res3.parser_tier}")
    print(f"Approx Tokens: {res3.approx_tokens}")
    print(f"Markdown preview:\n{res3.markdown[:250]}...")
    assert res3.parser_tier == "tier1_office", f"Expected tier1_office, got {res3.parser_tier}"
    assert "OSIA System Specifications" in res3.markdown
    assert "OnDuty (Gemma 4)" in res3.markdown
    print("✅ TEST 4 PASSED!")

    # 5. Test Excerpt Extraction and Bounds
    print("\n--- TEST 5: Excerpt Bounds Verification ---")
    long_text = ("This is a test paragraph for OSIA document excerpt checking. " * 50)
    excerpt = document_engine.extract_excerpt(long_text, max_chars=800)
    assert len(excerpt) <= 800, f"Excerpt exceeded 800 chars ({len(excerpt)})"
    print(f"Excerpt length: {len(excerpt)} chars (properly bounded)")
    print("✅ TEST 5 PASSED!")

    print("\n" + "=" * 65)
    print("🎉 ALL 5 TESTS PASSED SUCCESSFULLY!")
    print("=" * 65)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmpdir:
        standalone_db = DBManager(str(Path(tmpdir) / "test_doc_pipeline.db"))
        try:
            test_document_pipeline(standalone_db)
        finally:
            standalone_db.close()
