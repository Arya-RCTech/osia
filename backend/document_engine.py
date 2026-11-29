import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import io
import re
import time
import hashlib
import tempfile
import threading
from pathlib import Path
from typing import Optional, Tuple, Dict, Any, List
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()

try:
    from doc_rag_engine import doc_rag_engine
except ImportError:
    from backend.doc_rag_engine import doc_rag_engine


@dataclass
class DocumentResult:
    markdown: str
    file_hash: str
    excerpt: str
    approx_tokens: int
    parser_tier: str
    summary: Optional[str] = None
    page_count: int = 1
    metadata: Optional[Dict[str, Any]] = None


class DocumentEngine:
    """
    Unified multi-tier document conversion and deduplication engine.
    Supports PDF, DOCX, PPTX, XLSX, and text files.
    """

    def __init__(self):
        self._docling_converter = None
        self._docling_semaphore = threading.Semaphore(1)

    @staticmethod
    def compute_sha256(content_bytes: bytes) -> str:
        """Compute SHA-256 hash of raw bytes for content-based deduplication."""
        return hashlib.sha256(content_bytes).hexdigest()

    @staticmethod
    def clean_extracted_markdown(md_text: str) -> str:
        """
        Clean extracted markdown text by removing standalone page numbers,
        rejoining words fused by PDF line wraps, and normalizing whitespace.
        """
        if not md_text:
            return ""
        # 1. Strips standalone page numbers (1 to 4 digits or Page \d+ on their own line)
        md_text = re.sub(r'(?m)^\s*(?:Page\s+)?\d{1,4}\s*$', '', md_text)
        # 2. Fixes fused sentence-ending punctuation-to-uppercase breaks from PDF line wraps
        md_text = re.sub(r'([\.;!\?\—])([A-Z])', r'\1\n\2', md_text)
        # 3. Collapses 3+ newlines to \n\n
        md_text = re.sub(r'\n{3,}', '\n\n', md_text)
        return md_text.strip()

    @staticmethod
    def extract_excerpt(text: str, max_chars: int = 800) -> str:
        """
        Extract the first ~500-1000 chars (approx 150-250 tokens) of readable text.
        Skips empty lines and markdown image tags to get high-signal topical context
        for augmented RAG retrieval.
        """
        if not text:
            return ""
        lines = text.split("\n")
        cleaned_lines = []
        char_count = 0
        for line in lines:
            stripped = line.strip()
            if not stripped:
                continue
            # Skip image lines or table borders
            if stripped.startswith("![") or stripped.startswith("| ---"):
                continue
            cleaned_lines.append(stripped)
            char_count += len(stripped)
            if char_count >= max_chars:
                break
        excerpt = "\n".join(cleaned_lines)
        if len(excerpt) > max_chars:
            excerpt = excerpt[:max_chars].rsplit(" ", 1)[0] + "..."
        return excerpt

    # ── Stage 0: Fast PDF Probe (< 5ms) ──────────────────────────────────────

    @staticmethod
    def probe_pdf(content_bytes: bytes) -> Dict[str, Any]:
        """
        Fast heuristic inspection of PDF properties using PyMuPDF (fitz).
        Evaluates page count, text density, table count, and layout complexity.
        """
        import pymupdf

        info = {
            "page_count": 0,
            "total_chars": 0,
            "has_tables": False,
            "table_count": 0,
            "is_scanned": False,
            "is_complex_layout": False,
            "drawings_count": 0,
        }

        try:
            with pymupdf.open(stream=content_bytes, filetype="pdf") as doc:
                info["page_count"] = len(doc)
                total_drawings = 0

                for page_num in range(len(doc)):
                    page = doc[page_num]
                    page_text = page.get_text()
                    info["total_chars"] += len(page_text)

                    # Check for vector paths / drawings indicative of tables or diagrams
                    drawings = page.get_drawings()
                    total_drawings += len(drawings)

                    # Table finder if available in pymupdf
                    try:
                        tables = page.find_tables()
                        if tables and len(tables.tables) > 0:
                            info["has_tables"] = True
                            info["table_count"] += len(tables.tables)
                    except Exception:
                        pass

            info["drawings_count"] = total_drawings
            avg_chars = info["total_chars"] / max(info["page_count"], 1)

            # Scanned document detection (few characters despite pages)
            if info["page_count"] > 0 and avg_chars < 50:
                info["is_scanned"] = True

            # Complex layout detection (high vector line density or high drawings)
            if total_drawings > (info["page_count"] * 25) or info["table_count"] >= 2:
                info["is_complex_layout"] = True

        except Exception as e:
            print(f"⚠️ PDF probe error: {e}")

        return info

    # ── Tier 1: Fast Default (PyMuPDF4LLM) ────────────────────────────────────

    def _convert_tier1_pymupdf(self, content_bytes: bytes, _filename: str = "") -> str:
        """Lightweight, millisecond-scale markdown conversion for standard text documents."""
        import pymupdf
        import pymupdf4llm

        orig_text_to_md = None
        has_layout = hasattr(pymupdf4llm, "helpers") and hasattr(pymupdf4llm.helpers, "document_layout")
        if has_layout:
            dl = pymupdf4llm.helpers.document_layout
            orig_text_to_md = getattr(dl, "text_to_md", None)

            def patched_text_to_md(textlines, ignore_code: bool = False):
                if not textlines:
                    return ""
                if dl.is_superscripted(textlines[0]):
                    return dl.footnote_to_md(textlines)
                if not ignore_code and dl.is_monospaced(textlines):
                    return dl.code_block_to_md(textlines)

                line_mds = []
                for l in textlines:
                    spans = l.get("spans", [])
                    if spans:
                        styled, _ = dl.get_styled_text(spans)
                        s = styled.strip()
                        if s:
                            line_mds.append(s)
                if not line_mds:
                    return ""
                return "\n".join(line_mds) + "\n\n"

            dl.text_to_md = patched_text_to_md

        try:
            with pymupdf.open(stream=content_bytes, filetype="pdf") as doc:
                try:
                    md_text = pymupdf4llm.to_markdown(doc, footer=False, header=False)
                except (TypeError, Exception):
                    md_text = pymupdf4llm.to_markdown(doc)
                return str(md_text or "")
        finally:
            if has_layout and orig_text_to_md is not None:
                dl.text_to_md = orig_text_to_md

    # ── Tier 2: Table Specialist (pdfplumber) ─────────────────────────────────

    def _convert_tier2_pdfplumber(self, content_bytes: bytes, _filename: str = "") -> str:
        """
        Table-focused extraction using pdfplumber.
        Extracts tabular sections and renders clean GitHub-Flavored Markdown tables
        to prevent column collapse.
        """
        import pdfplumber

        sections: List[str] = []

        with pdfplumber.open(io.BytesIO(content_bytes)) as pdf:
            for i, page in enumerate(pdf.pages):
                page_num = i + 1
                sections.append(f"## Page {page_num}\n")

                tables = page.extract_tables()
                if tables:
                    for table in tables:
                        if not table:
                            continue
                        cleaned_rows = []
                        for row in table:
                            cleaned_row = [
                                (cell or "").strip().replace("\n", " ") for cell in row
                            ]
                            cleaned_rows.append(cleaned_row)

                        if not cleaned_rows or len(cleaned_rows) == 0:
                            continue

                        # Header
                        header = cleaned_rows[0]
                        header_cols = [c if c else f"Col_{idx+1}" for idx, c in enumerate(header)]
                        md_table = "| " + " | ".join(header_cols) + " |\n"
                        md_table += "| " + " | ".join(["---"] * len(header_cols)) + " |\n"

                        # Data rows
                        for row in cleaned_rows[1:]:
                            padded = row + [""] * max(0, len(header_cols) - len(row))
                            md_table += "| " + " | ".join(padded[: len(header_cols)]) + " |\n"

                        sections.append(md_table + "\n")

                # Extract remaining non-table text
                raw_text = page.extract_text()
                if raw_text:
                    sections.append(raw_text.strip() + "\n")

        return "\n".join(sections)

    # ── Tier 3: Privacy-Local Heavyweight (Docling) ───────────────────────────

    def _get_docling_converter(self):
        if self._docling_converter is None:
            from docling.document_converter import DocumentConverter
            self._docling_converter = DocumentConverter()
        return self._docling_converter

    def _convert_tier3_docling(self, content_bytes: bytes, filename: str, ext: str) -> str:
        """
        Fully local, CPU-only layout detection and conversion.
        Natively processes PDF, DOCX, PPTX, and XLSX.
        Wrapped in retry logic in case of transient model/conversion failure.
        """
        converter = self._get_docling_converter()

        # Docling requires a file path or stream with appropriate extension
        suffix = f".{ext.lstrip('.')}" if ext else ".pdf"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(content_bytes)
            tmp_path = Path(tmp.name)

        try:
            with self._docling_semaphore:
                # First attempt
                try:
                    conv_res = converter.convert(tmp_path)
                    return conv_res.document.export_to_markdown()
                except Exception as first_err:
                    print(f"⚠️ Docling attempt 1 failed ({first_err}), retrying Docling...")
                    time.sleep(0.5)
                    # Second attempt (retry as requested)
                    conv_res = converter.convert(tmp_path)
                    return conv_res.document.export_to_markdown()
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except Exception:
                    pass

    # ── Tier 4: Cloud Fallback (LlamaCloud / LlamaParse) ──────────────────────

    def _convert_tier4_llamaparse(self, content_bytes: bytes, filename: str, ext: str) -> str:
        """
        Cloud parsing via LlamaCloud with Auto Mode (cost optimizer).
        Only triggered when privacy toggle is OFF and LLAMA_CLOUD_API_KEY is present.
        """
        api_key = os.getenv("LLAMA_CLOUD_API_KEY")
        if not api_key or api_key.strip() == "":
            raise ValueError("LLAMA_CLOUD_API_KEY not configured in environment.")

        from llama_cloud import LlamaCloud

        client = LlamaCloud(api_key=api_key)

        suffix = f".{ext.lstrip('.')}" if ext else ".pdf"
        file_tuple = (filename or f"doc{suffix}", content_bytes, "application/octet-stream")

        # Auto Mode / Cost Optimizer tier: picks the most cost-effective tier per page
        response = client.parsing.parse(
            upload_file=file_tuple,
            tier="cost_effective",
            version="latest",
        )

        md_val = getattr(response, "markdown", None)
        if md_val is not None:
            return str(md_val)
        txt_val = getattr(response, "text", None)
        if txt_val is not None:
            return str(txt_val)
        pages = getattr(response, "pages", None)
        if pages:
            return "\n\n".join([
                str(getattr(p, "markdown", getattr(p, "text", "")))
                for p in pages
            ])
        return str(response)

    # ── Unified Pipeline Process Method ──────────────────────────────────────

    def process_document(
        self,
        content_bytes: bytes,
        filename: str,
        ext: str,
        privacy_mode: bool = True,
    ) -> DocumentResult:
        """
        Execute the multi-tier conversion pipeline with intelligent tier routing,
        deduplication, and automatic cascading fallbacks.
        """
        file_hash = self.compute_sha256(content_bytes)
        ext = ext.lower().lstrip(".")
        t0 = time.time()

        selected_tier = "tier1_pymupdf"
        markdown_output = ""
        page_count = 1

        # Case 1: Office formats (docx, pptx, xlsx)
        if ext in ["docx", "pptx", "xlsx"]:
            print(f"📄 Processing Office file ({ext}) via Tier 3 (Docling)...")
            try:
                markdown_output = self._convert_tier3_docling(content_bytes, filename, ext)
                selected_tier = "tier3_docling"
            except Exception as e:
                print(f"⚠️ Docling failed for {filename} ({e})")
                if not privacy_mode:
                    print("🌐 Attempting Tier 4 (LlamaCloud) fallback for Office file...")
                    try:
                        markdown_output = self._convert_tier4_llamaparse(content_bytes, filename, ext)
                        selected_tier = "tier4_llamaparse"
                    except Exception as le:
                        print(f"⚠️ Tier 4 LlamaCloud failed ({le})")
                        raise RuntimeError(f"Failed to convert Office file {filename}: {e}")
                else:
                    raise RuntimeError(f"Local Docling conversion failed for {filename}: {e}")

        # Case 2: PDF documents
        elif ext == "pdf":
            probe = self.probe_pdf(content_bytes)
            page_count = probe.get("page_count", 1)
            has_tables = probe.get("has_tables", False)
            is_complex = probe.get("is_complex_layout", False)
            is_scanned = probe.get("is_scanned", False)

            print(
                f"📄 PDF Probe [{filename}]: pages={page_count}, chars={probe['total_chars']}, "
                f"tables={probe['table_count']}, complex={is_complex}, scanned={is_scanned}"
            )

            # Routing heuristic:
            # 1. If scanned or complex layout:
            if is_scanned or is_complex:
                if not privacy_mode and os.getenv("LLAMA_CLOUD_API_KEY"):
                    print(f"🌐 Routing complex PDF to Tier 4 (LlamaCloud Auto Mode)...")
                    try:
                        markdown_output = self._convert_tier4_llamaparse(content_bytes, filename, ext)
                        selected_tier = "tier4_llamaparse"
                    except Exception as le:
                        print(f"⚠️ Tier 4 LlamaCloud error ({le}), falling back to Tier 3 (Docling)...")
                        try:
                            markdown_output = self._convert_tier3_docling(content_bytes, filename, ext)
                            selected_tier = "tier3_docling"
                        except Exception as de:
                            print(f"⚠️ Tier 3 Docling error ({de}), falling back to Tier 2...")
                            markdown_output = self._convert_tier2_pdfplumber(content_bytes, filename)
                            selected_tier = "tier2_pdfplumber"
                else:
                    print(f"🔒 Privacy Mode ON: Routing complex PDF to Tier 3 (Docling Local)...")
                    try:
                        markdown_output = self._convert_tier3_docling(content_bytes, filename, ext)
                        selected_tier = "tier3_docling"
                    except Exception as de:
                        print(f"⚠️ Tier 3 Docling error ({de}), falling back to Tier 2 (pdfplumber)...")
                        try:
                            markdown_output = self._convert_tier2_pdfplumber(content_bytes, filename)
                            selected_tier = "tier2_pdfplumber"
                        except Exception as pe:
                            print(f"⚠️ Tier 2 error ({pe}), falling back to Tier 1...")
                            markdown_output = self._convert_tier1_pymupdf(content_bytes, filename)
                            selected_tier = "tier1_pymupdf"

            # 2. If tables detected:
            elif has_tables:
                print(f"📊 Routing table-dense PDF to Tier 2 (pdfplumber)...")
                try:
                    markdown_output = self._convert_tier2_pdfplumber(content_bytes, filename)
                    selected_tier = "tier2_pdfplumber"
                except Exception as pe:
                    print(f"⚠️ Tier 2 pdfplumber error ({pe}), falling back to Tier 1...")
                    markdown_output = self._convert_tier1_pymupdf(content_bytes, filename)
                    selected_tier = "tier1_pymupdf"

            # 3. Standard text PDF (Fast default):
            else:
                print(f"⚡ Routing standard text PDF to Tier 1 (PyMuPDF4LLM)...")
                try:
                    markdown_output = self._convert_tier1_pymupdf(content_bytes, filename)
                    selected_tier = "tier1_pymupdf"
                except Exception as me:
                    print(f"⚠️ Tier 1 PyMuPDF error ({me}), attempting Docling...")
                    try:
                        markdown_output = self._convert_tier3_docling(content_bytes, filename, ext)
                        selected_tier = "tier3_docling"
                    except Exception:
                        # Raw text extraction fallback as last resort
                        import pymupdf
                        with pymupdf.open(stream=content_bytes, filetype="pdf") as doc:
                            markdown_output = "\n\n".join([str(page.get_text()) for page in doc])
                        selected_tier = "tier0_raw_text"

        # Case 3: Plain text / code formats (.py, .txt, .md, etc.)
        else:
            try:
                markdown_output = content_bytes.decode("utf-8")
                selected_tier = "raw_text"
            except UnicodeDecodeError:
                markdown_output = content_bytes.decode("latin-1", errors="replace")
                selected_tier = "raw_text"

        # Post-process PDF extracted markdown (Fix 3 & 4)
        if ext == "pdf" and markdown_output:
            markdown_output = self.clean_extracted_markdown(markdown_output)

        # Count tokens accurately using dispatch_manager
        try:
            from dispatch_manager import dispatch_manager
            approx_tokens = dispatch_manager.count_tokens(markdown_output)
        except Exception:
            approx_tokens = len(markdown_output) // 4

        excerpt = self.extract_excerpt(markdown_output)
        summary = None
        lines = markdown_output.split("\n")
        if len(lines) < 60:
            summary = markdown_output

        elapsed = time.time() - t0
        print(
            f"✅ Document processed [{filename}]: tier={selected_tier}, "
            f"tokens={approx_tokens}, time={elapsed:.2f}s"
        )

        return DocumentResult(
            markdown=markdown_output,
            file_hash=file_hash,
            excerpt=excerpt,
            approx_tokens=approx_tokens,
            parser_tier=selected_tier,
            summary=summary,
            page_count=page_count,
        )

    def index_document(self, file_hash: str, markdown: str, filename: str) -> Dict[str, Any]:
        """Delegate document indexing to doc_rag_engine."""
        return doc_rag_engine.index_document(file_hash, markdown, filename)

    def search_document(self, file_hash: str, query: str, top_k: int = 3):
        """Delegate hybrid search to doc_rag_engine."""
        return doc_rag_engine.search(file_hash, query, top_k=top_k)

    def is_document_indexed(self, file_hash: str) -> bool:
        """Delegate indexed check to doc_rag_engine."""
        return doc_rag_engine.is_indexed(file_hash)


# Global singleton instance
document_engine = DocumentEngine()
