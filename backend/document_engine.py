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
        self._rapidocr: Any = None
        self._docling_converter: Any = None
        self._docling_semaphore = threading.Semaphore(1)

    @staticmethod
    def compute_sha256(content_bytes: bytes) -> str:
        """Compute SHA-256 hash of raw bytes for content-based deduplication."""
        return hashlib.sha256(content_bytes).hexdigest()

    @staticmethod
    def strip_unlimited_ocr_grounding_tags(md_text: str) -> str:
        """
        Strip Unlimited-OCR v1 grounding tags (<|ref|>...<|/ref|>, <|det|>...<|/det|>)
        and coordinate prefixes (e.g. `title [x1, y1, x2, y2]...`, `text [x1, y1, x2, y2]...`)
        before DocRAG chunking, promoting title blocks to Markdown headings.
        """
        if not md_text:
            return ""
        md_text = re.sub(r"<\|ref\|>.*?<\|/ref\|>\s*<\|det\|>.*?<\|/det\|>\s*", "", md_text, flags=re.DOTALL)
        md_text = re.sub(r"<\|det\|>.*?<\|/det\|>", "", md_text, flags=re.DOTALL)
        md_text = re.sub(r"<\|ref\|>.*?<\|/ref\|>", "", md_text, flags=re.DOTALL)
        md_text = re.sub(r"<\|grounding\|>", "", md_text)

        # Convert Unlimited-OCR v1 layout block prefixes: `<block_type> [x1, y1, x2, y2]<content>`
        cleaned_lines: List[str] = []
        coord_re = re.compile(
            r"^\s*([a-zA-Z_]+)\s*\[\s*\d+\s*,\s*\d+\s*,\s*\d+\s*,\s*\d+\s*\]\s*(.*)$"
        )
        for line in md_text.splitlines():
            m = coord_re.match(line)
            if not m:
                cleaned_lines.append(line)
                continue
            block_type = m.group(1).lower()
            content = m.group(2).strip()
            if not content or content in ("[EMPTY]", "[Non-Text]"):
                continue
            if block_type == "title":
                cleaned_lines.append(f"## {content}")
            elif block_type in ("sub_title", "subtitle", "section_title", "heading"):
                cleaned_lines.append(f"### {content}")
            elif block_type in ("page_number", "header", "footer"):
                # Keep non-numeric headers/footers; drop bare page numbers
                if not re.fullmatch(r"(?:Page\s+)?\d{1,4}", content, flags=re.IGNORECASE):
                    cleaned_lines.append(content)
            else:
                cleaned_lines.append(content)

        # Collapse runaway consecutive duplicate lines (decoder repetition loop safety net)
        deduped_lines: List[str] = []
        last_norm = ""
        repeat_count = 0
        for line in cleaned_lines:
            norm = line.strip()
            if norm and norm == last_norm:
                repeat_count += 1
                if repeat_count >= 2:
                    continue
            else:
                last_norm = norm
                repeat_count = 0
            deduped_lines.append(line)
        return "\n".join(deduped_lines)

    @staticmethod
    def clean_extracted_markdown(md_text: str) -> str:
        """
        Clean extracted markdown text by removing standalone page numbers,
        rejoining words fused by PDF line wraps, and normalizing whitespace.
        """
        if not md_text:
            return ""
        md_text = DocumentEngine.strip_unlimited_ocr_grounding_tags(md_text)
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

        helpers_mod = getattr(pymupdf4llm, "helpers", None)
        dl: Any = getattr(helpers_mod, "document_layout", None) if helpers_mod is not None else None
        orig_text_to_md = None
        if dl is not None:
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
            if dl is not None and orig_text_to_md is not None:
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

    # ── Tier 1B: Lightweight Native Office Converters (< 20 MB RAM) ─────────

    @staticmethod
    def _rows_to_gfm_table(rows: List[List[str]]) -> str:
        cleaned_rows = [
            [" ".join(str(cell or "").split()).replace("|", "\\|") for cell in row]
            for row in rows
            if any(str(cell or "").strip() for cell in row)
        ]
        if not cleaned_rows:
            return ""
        width = max(len(r) for r in cleaned_rows)
        header = cleaned_rows[0] + [""] * (width - len(cleaned_rows[0]))
        header_cols = [c if c else f"Col_{idx + 1}" for idx, c in enumerate(header)]
        lines = [
            "| " + " | ".join(header_cols) + " |",
            "| " + " | ".join(["---"] * width) + " |",
        ]
        for row in cleaned_rows[1:]:
            padded = row + [""] * (width - len(row))
            lines.append("| " + " | ".join(padded[:width]) + " |")
        return "\n".join(lines)

    def _convert_office_native(self, content_bytes: bytes, _filename: str, ext: str) -> str:
        """Pure-Python Office extraction using python-docx, python-pptx, and openpyxl (zero PyTorch)."""
        ext = ext.lower().lstrip(".")
        if ext == "docx":
            from docx import Document
            from docx.oxml.table import CT_Tbl
            from docx.oxml.text.paragraph import CT_P
            from docx.table import Table
            from docx.text.paragraph import Paragraph

            doc = Document(io.BytesIO(content_bytes))
            parts: List[str] = []
            for child in doc.element.body.iterchildren():
                if isinstance(child, CT_P):
                    para = Paragraph(child, doc)
                    txt = para.text.strip()
                    if not txt:
                        continue
                    style_name = (para.style.name or "").lower() if para.style else ""
                    if style_name.startswith("heading"):
                        lvl = 1
                        for ch in style_name:
                            if ch.isdigit():
                                lvl = max(1, min(6, int(ch)))
                                break
                        parts.append(f"{'#' * lvl} {txt}")
                    elif "list" in style_name:
                        parts.append(f"- {txt}")
                    else:
                        parts.append(txt)
                elif isinstance(child, CT_Tbl):
                    tbl = Table(child, doc)
                    rows = [[cell.text for cell in row.cells] for row in tbl.rows]
                    md_tbl = self._rows_to_gfm_table(rows)
                    if md_tbl:
                        parts.append(md_tbl)
            return "\n\n".join(parts)

        if ext == "pptx":
            from pptx import Presentation

            prs = Presentation(io.BytesIO(content_bytes))
            slides_md: List[str] = []
            for idx, slide in enumerate(prs.slides, start=1):
                slide_parts: List[str] = [f"## Slide {idx}"]
                for shape in slide.shapes:
                    text_frame = getattr(shape, "text_frame", None) if getattr(shape, "has_text_frame", False) else None
                    if text_frame is not None:
                        txt = text_frame.text.strip()
                        if txt:
                            slide_parts.append(txt)
                    tbl = getattr(shape, "table", None) if getattr(shape, "has_table", False) else None
                    if tbl is not None:
                        rows = [[cell.text for cell in row.cells] for row in tbl.rows]
                        md_tbl = self._rows_to_gfm_table(rows)
                        if md_tbl:
                            slide_parts.append(md_tbl)
                if getattr(slide, "has_notes_slide", False) and slide.notes_slide and slide.notes_slide.notes_text_frame:
                    notes = slide.notes_slide.notes_text_frame.text.strip()
                    if notes:
                        slide_parts.append(f"*Notes:* {notes}")
                slides_md.append("\n\n".join(slide_parts))
            return "\n\n".join(slides_md)

        if ext == "xlsx":
            from openpyxl import load_workbook

            wb = load_workbook(io.BytesIO(content_bytes), read_only=True, data_only=True)
            try:
                sheets_md: List[str] = []
                for sheet_name in wb.sheetnames:
                    ws = wb[sheet_name]
                    rows: List[List[str]] = []
                    for row in ws.iter_rows(values_only=True):
                        str_row = ["" if v is None else str(v) for v in row]
                        if any(c.strip() for c in str_row):
                            rows.append(str_row)
                    md_tbl = self._rows_to_gfm_table(rows)
                    if md_tbl:
                        sheets_md.append(f"## Sheet: {sheet_name}\n\n{md_tbl}")
                return "\n\n".join(sheets_md)
            finally:
                wb.close()

        raise ValueError(f"Unsupported Office extension: {ext}")

    # ── Tier 2A: RapidOCR-ONNX (Default Local OCR — Zero PyTorch, Zero VRAM) ──

    @staticmethod
    def _normalize_ocr_line(line: str) -> str:
        """Fix common OCR quirks on numbered list prefixes (e.g. '4o.ldentify' -> '40. ldentify', '42.Fill' -> '42. Fill')."""
        s = line.strip()
        if not s:
            return ""
        # Fix '3o.' / '4o.' / '5O.' at start of numbered questions -> '30.' / '40.' / '50.'
        s = re.sub(r"^(\d)[oO]\.", r"\g<1>0.", s)
        # Ensure space after numbered prefix like '42.Fill' -> '42. Fill'
        s = re.sub(r"^(\d{1,3})\.([A-Za-z\"'(])", r"\1. \2", s)
        return s

    def _convert_tier2_rapidocr(self, content_bytes: bytes, _filename: str = "") -> str:
        """
        Primary local OCR for scanned/noisy PDFs using RapidOCR-ONNX (PaddleOCR ONNX).
        Zero PyTorch, zero VRAM (never unloads local GPU chat models), deterministic
        line-sorted extraction with explicit `## Page N` headers and zero hallucination loops.
        """
        import pymupdf
        from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-untyped]

        with self._docling_semaphore:
            if self._rapidocr is None:
                self._rapidocr = RapidOCR()
            ocr_engine = self._rapidocr

            pages_md: List[str] = []
            with pymupdf.open(stream=content_bytes, filetype="pdf") as pdf_doc:
                for page_idx, page in enumerate(pdf_doc, start=1):
                    pix = page.get_pixmap(dpi=200)
                    res, _ = ocr_engine(pix.tobytes("png"))
                    lines: List[str] = []
                    if res:
                        items: List[Tuple[float, float, str]] = []
                        for entry in res:
                            if not entry or len(entry) < 2:
                                continue
                            box, text = entry[0], str(entry[1] or "").strip()
                            if not text:
                                continue
                            y_mid = sum(float(pt[1]) for pt in box) / 4.0
                            x_min = min(float(pt[0]) for pt in box)
                            items.append((y_mid, x_min, text))

                        items.sort(key=lambda t: (round(t[0] / 14.0), t[1]))
                        cur_y: Optional[float] = None
                        cur_line: List[str] = []
                        for y, _x, txt in items:
                            if cur_y is None or abs(y - cur_y) <= 14.0:
                                cur_line.append(txt)
                                if cur_y is None:
                                    cur_y = y
                            else:
                                norm = self._normalize_ocr_line(" ".join(cur_line))
                                if norm:
                                    lines.append(norm)
                                cur_line = [txt]
                                cur_y = y
                        if cur_line:
                            norm = self._normalize_ocr_line(" ".join(cur_line))
                            if norm:
                                lines.append(norm)

                    if lines:
                        pages_md.append(f"## Page {page_idx}\n\n" + "\n".join(lines))

            return "\n\n".join(pages_md)

    # ── Tier 3A: Optional Docling Fallback (Lazy-Imported Only If Installed) ──

    def _convert_tier3_docling(self, content_bytes: bytes, filename: str, ext: str = "pdf") -> str:
        """
        Optional local Docling fallback. Only runs if `docling` is installed in the
        environment (kept optional so production installers stay free of ~2.5 GB PyTorch).
        """
        from docling.document_converter import DocumentConverter  # type: ignore[import-not-found]

        suffix = f".{ext.lstrip('.')}" if ext else ".pdf"
        with self._docling_semaphore:
            if self._docling_converter is None:
                self._docling_converter = DocumentConverter()
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(content_bytes)
                tmp_path = Path(tmp.name)
            try:
                conv_res = self._docling_converter.convert(str(tmp_path))
                return str(conv_res.document.export_to_markdown() or "")
            finally:
                tmp_path.unlink(missing_ok=True)

    # ── Tier 2B: Unlimited-OCR v1 (Q5_K_M) Optional Local VLM OCR ───────────

    @staticmethod
    def _resolve_unlimited_ocr_files() -> Tuple[Path, Path]:
        """Locate Unlimited-OCR v1 (deepseek2-ocr, Q5_K_M) GGUF and mmproj via models.json or models dir."""
        from kobold_manager import resolve_kobold_dir
        from model_registry import registry

        env_gguf = os.environ.get("OSIA_OCR_GGUF", "").strip()
        env_mmproj = os.environ.get("OSIA_OCR_MMPROJ", "").strip()
        if env_gguf and env_mmproj:
            gp, mp = Path(env_gguf).expanduser(), Path(env_mmproj).expanduser()
            if gp.is_file() and mp.is_file():
                return gp, mp

        models_dir = resolve_kobold_dir()
        if not models_dir.is_dir():
            raise FileNotFoundError(f"Models directory not found: {models_dir}")

        ocr_cfg = registry.get("Unlimited-OCR") or {}
        cfg_gguf = ocr_cfg.get("gguf_filename")
        cfg_mmproj = ocr_cfg.get("mmproj_filename")
        if cfg_gguf and cfg_mmproj:
            gp, mp = models_dir / cfg_gguf, models_dir / cfg_mmproj
            if gp.is_file() and mp.is_file():
                return gp, mp

        gguf_candidates = [
            p for p in sorted(models_dir.glob("*.gguf"))
            if "unlimited" in p.name.lower()
            and "ocr" in p.name.lower()
            and "mmproj" not in p.name.lower()
            and "ocr-2" not in p.name.lower()
            and "ocr2" not in p.name.lower()
        ]
        # Prefer Q5_K_M as required (avoid Q4_K_M repetition cliff)
        gguf_candidates.sort(key=lambda p: (0 if "q5_k_m" in p.name.lower() else 1, p.name.lower()))

        mmproj_candidates = [
            p for p in sorted(models_dir.glob("*.gguf"))
            if "mmproj" in p.name.lower()
            and ("unlimited" in p.name.lower() or "ocr" in p.name.lower() or "deepseek" in p.name.lower())
        ]

        if not gguf_candidates or not mmproj_candidates:
            raise FileNotFoundError(
                f"Unlimited-OCR v1 Q5_K_M GGUF/mmproj not found in {models_dir}."
            )
        return gguf_candidates[0], mmproj_candidates[0]

    def _convert_tier2_unlimited_ocr(
        self,
        content_bytes: bytes,
        filename: str,
        force_device: Optional[str] = None,
    ) -> str:
        """
        On-demand local OCR via Unlimited-OCR v1 (Q5_K_M, mainline deepseek2-ocr).
        Suspends active GPU chat models on 12 GB VRAM cards before running, uses
        embedded passthrough --jinja + loop-guard decoding (temp=0, rep_pen=1.05,
        max_tokens=4096), and strips <|ref|>/<|det|> grounding tags.
        """
        import base64
        import shutil
        import subprocess
        import pymupdf
        import requests
        from kobold_manager import (
            is_port_in_use,
            resolve_kobold_dir,
            resolve_kobold_executable,
            resume_suspended_gpu_models,
            suspend_gpu_models_for_task,
        )
        from hardware_monitor import hardware_monitor
        from model_registry import registry

        ocr_gguf, ocr_mmproj = self._resolve_unlimited_ocr_files()
        ocr_cfg = registry.get("Unlimited-OCR") or {}
        mtmd_cli = os.environ.get("OSIA_MTMD_CLI", "").strip() or shutil.which("llama-mtmd-cli")
        mtmd_prompt = "document parsing."
        # KoboldCpp /api/v1/generate raw prompt: avoids --jinja stringifying OpenAI multimodal lists
        kobold_raw_prompt = "(Attached Image 1)document parsing.\n"

        device_pref = (force_device or os.environ.get("OSIA_OCR_DEVICE", "")).strip().lower()

        with self._docling_semaphore:
            if device_pref == "cpu":
                use_gpu = False
            elif device_pref == "gpu":
                use_gpu = True
            else:
                # GPU-first policy: CPU OCR is ~3.6x slower and peaks >5.4 GB RAM.
                # Always run Unlimited-OCR on GPU whenever a >= 4 GB GPU is present.
                snap = hardware_monitor.snapshot()
                vram_total = snap.get("gpu_vram_total_gb") or 0
                use_gpu = bool(vram_total >= 4.0)
                if not use_gpu:
                    print(
                        f"⚠️ [Unlimited-OCR] No >= 4 GB GPU detected (vram={vram_total} GB); "
                        "falling back to CPU OCR (slow, high RAM usage)."
                    )

            suspended_models: List[str] = []
            if use_gpu:
                suspended_models = suspend_gpu_models_for_task(f"Unlimited-OCR v1 ({filename})")

            try:
                with pymupdf.open(stream=content_bytes, filetype="pdf") as pdf_doc:
                    page_images: List[bytes] = []
                    for page in pdf_doc:
                        pix = page.get_pixmap(dpi=150)
                        page_images.append(pix.tobytes("png"))

                if not page_images:
                    return ""

                # Path A: llama-mtmd-cli (stock mainline llama.cpp) if available
                if mtmd_cli and Path(mtmd_cli).is_file():
                    pages_md: List[str] = []
                    for idx, img_bytes in enumerate(page_images, start=1):
                        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp_img:
                            tmp_img.write(img_bytes)
                            img_path = Path(tmp_img.name)
                        try:
                            cmd = [
                                mtmd_cli,
                                "-m", str(ocr_gguf),
                                "--mmproj", str(ocr_mmproj),
                                "--image", str(img_path),
                                "-p", mtmd_prompt,
                                "--temp", "0",
                                "--repeat-penalty", "1.1",
                                "--repeat-last-n", "512",
                                "-n", "4096",
                                "-ngl", "99" if use_gpu else "0",
                            ]
                            popen_kw: Dict[str, Any] = {"capture_output": True, "text": True, "errors": "replace", "timeout": 180}
                            if os.name == "nt":
                                popen_kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
                            res = subprocess.run(cmd, **popen_kw)
                            if res.returncode != 0:
                                raise RuntimeError(f"llama-mtmd-cli failed on page {idx}: {res.stderr[-300:]}")
                            pages_md.append(self.strip_unlimited_ocr_grounding_tags(res.stdout).strip())
                        finally:
                            img_path.unlink(missing_ok=True)
                    return "\n\n".join(p for p in pages_md if p)

                # Path B: Ephemeral llama-server (primary) or legacy KoboldCpp worker on port 5005
                import llama_server_manager
                kobold_dir = resolve_kobold_dir()
                ocr_port = int(os.environ.get("OSIA_OCR_PORT", str(ocr_cfg.get("port", 5005))))
                ctx_size = str(ocr_cfg.get("max_context_tokens", 16384))
                gpu_layers = str(ocr_cfg.get("gpulayers", 99)) if use_gpu else "0"

                llama_exe = (
                    llama_server_manager.resolve_llama_server_executable()
                    if llama_server_manager.is_llama_server_enabled()
                    else None
                )
                use_llama_ocr = bool(llama_exe is not None and llama_exe.is_file())

                if use_llama_ocr and llama_exe is not None:
                    cmd = [
                        str(llama_exe),
                        "-m", str(ocr_gguf),
                        "--mmproj", str(ocr_mmproj),
                        "-np", "1",
                        "-c", ctx_size,
                        "-ngl", gpu_layers,
                        "-fa", "off",
                        "--no-context-shift",
                        "--host", "127.0.0.1",
                        "--port", str(ocr_port),
                    ]
                    if os.name == "nt":
                        cmd.extend(["--load-mode", "dio"])
                    worker_cwd = str(llama_exe.parent)
                else:
                    kobold_exe = resolve_kobold_executable(kobold_dir, ocr_cfg)
                    if kobold_exe is None or not kobold_exe.is_file():
                        raise FileNotFoundError(f"Neither llama-server nor KoboldCpp found in {kobold_dir}")
                    vision_res = str(ocr_cfg.get("visionmaxres", 2048))
                    cmd = [
                        str(kobold_exe),
                        str(ocr_gguf),
                        "--mmproj", str(ocr_mmproj),
                        "--contextsize", ctx_size,
                        "--port", str(ocr_port),
                        "--gpulayers", gpu_layers,
                        "--noflashattention",
                        "--noshift",
                        "--visionmaxres", vision_res,
                        "--quiet",
                    ]
                    if use_gpu:
                        cmd.append("--usevulkan")
                    else:
                        cmd.extend(["--usecpu", "--mmprojcpu"])
                    if os.name == "nt":
                        cmd.extend(["--usedirectio", "--skiplauncher", "--singleinstance", "--host", "127.0.0.1"])
                    worker_cwd = str(kobold_dir)

                popen_kw: Dict[str, Any] = {
                    "cwd": worker_cwd,
                    "stdout": subprocess.PIPE,
                    "stderr": subprocess.STDOUT,
                    "text": True,
                    "errors": "replace",
                }
                if os.name == "nt":
                    popen_kw["creationflags"] = (
                        getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
                        | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
                    )

                proc = subprocess.Popen(cmd, **popen_kw)
                from collections import deque
                recent_lines: deque[str] = deque(maxlen=25)

                def _drain_ocr_stdout(p):
                    try:
                        if p.stdout:
                            for line in iter(p.stdout.readline, ""):
                                if not line:
                                    break
                                s = line.strip()
                                if s:
                                    recent_lines.append(s)
                    except Exception:
                        pass

                threading.Thread(target=_drain_ocr_stdout, args=(proc,), daemon=True).start()
                try:
                    deadline = time.monotonic() + 90.0
                    while True:
                        if use_llama_ocr:
                            try:
                                if requests.get(f"http://127.0.0.1:{ocr_port}/health", timeout=0.6).status_code == 200:
                                    break
                            except Exception:
                                pass
                        elif is_port_in_use(ocr_port):
                            break
                        if proc.poll() is not None:
                            tail = "\n".join(list(recent_lines)[-15:])
                            raise RuntimeError(
                                f"Unlimited-OCR worker exited early (code={proc.returncode}):\n{tail}"
                            )
                        if time.monotonic() >= deadline:
                            raise TimeoutError(f"Timed out waiting for Unlimited-OCR server on port {ocr_port}")
                        time.sleep(0.3)

                    pages_md = []
                    for idx, img_bytes in enumerate(page_images, start=1):
                        b64 = base64.b64encode(img_bytes).decode("ascii")
                        if use_llama_ocr:
                            payload = {
                                "messages": [
                                    {
                                        "role": "user",
                                        "content": [
                                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                                            {"type": "text", "text": "document parsing."},
                                        ],
                                    }
                                ],
                                "max_tokens": int(ocr_cfg.get("max_output_tokens", 4096)),
                                "temperature": 0.0,
                                "repeat_penalty": 1.1,
                                "repeat_last_n": 512,
                                "cache_prompt": False,
                            }
                            resp = requests.post(
                                f"http://127.0.0.1:{ocr_port}/v1/chat/completions",
                                json=payload,
                                timeout=300,
                            )
                            resp.raise_for_status()
                            data = resp.json()
                            raw_txt = (((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
                        else:
                            payload = {
                                "prompt": kobold_raw_prompt,
                                "images": [b64],
                                "temperature": 0.0,
                                "rep_pen": 1.1,
                                "rep_pen_range": 512,
                                "max_length": int(ocr_cfg.get("max_output_tokens", 4096)),
                            }
                            resp = requests.post(
                                f"http://127.0.0.1:{ocr_port}/api/v1/generate",
                                json=payload,
                                timeout=300,
                            )
                            resp.raise_for_status()
                            raw_txt = resp.json()["results"][0]["text"]
                        cleaned_page = self.strip_unlimited_ocr_grounding_tags(raw_txt).strip()
                        if cleaned_page:
                            pages_md.append(f"## Page {idx}\n\n{cleaned_page}")
                    return "\n\n".join(pages_md)
                finally:
                    if proc.poll() is None:
                        if os.name == "nt":
                            subprocess.run(
                                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
                                timeout=5,
                            )
                        else:
                            proc.terminate()
                            try:
                                proc.wait(timeout=4)
                            except Exception:
                                proc.kill()
                    # Wait briefly for OCR port/VRAM to release before reloading chat model
                    release_deadline = time.monotonic() + 3.0
                    while is_port_in_use(ocr_port) and time.monotonic() < release_deadline:
                        time.sleep(0.15)
            finally:
                if suspended_models:
                    resume_suspended_gpu_models(suspended_models, reason=f"Unlimited-OCR v1 ({filename})")

    # ── Tier 4: Cloud Fallback (LlamaCloud / LlamaParse) ──────────────────────

    def _convert_tier4_llamaparse(self, content_bytes: bytes, filename: str, ext: str) -> str:
        """
        Cloud parsing via LlamaCloud with Auto Mode (cost optimizer).
        Only triggered when privacy toggle is OFF and LLAMA_CLOUD_API_KEY is present.
        """
        try:
            from secrets_vault import vault
            api_key = vault.get_secret("LLAMA_CLOUD_API_KEY")
        except Exception:
            api_key = os.getenv("LLAMA_CLOUD_API_KEY")
        if not api_key or api_key.strip() == "":
            raise ValueError("LLAMA_CLOUD_API_KEY not configured in vault or environment.")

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

        # Case 1: Office formats (docx, pptx, xlsx) — Pure-Python native converters
        if ext in ["docx", "pptx", "xlsx"]:
            print(f"📄 Processing Office file ({ext}) via Tier 1B (Native Python)...")
            try:
                markdown_output = self._convert_office_native(content_bytes, filename, ext)
                selected_tier = "tier1_office"
            except Exception as e:
                print(f"⚠️ Native Office parser failed for {filename} ({e})")
                if not privacy_mode:
                    print("🌐 Attempting Tier 3 (LlamaCloud) fallback for Office file...")
                    try:
                        markdown_output = self._convert_tier4_llamaparse(content_bytes, filename, ext)
                        selected_tier = "tier3_llamaparse"
                    except Exception as le:
                        print(f"⚠️ Tier 3 LlamaCloud failed ({le})")
                        raise RuntimeError(f"Failed to convert Office file {filename}: {e}")
                else:
                    raise RuntimeError(f"Local Office conversion failed for {filename}: {e}")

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
            # 1. Only route to local OCR when the PDF actually lacks a digital text layer (scanned).
            #    Digital PDFs with tables/drawings (is_scanned=False) go to pdfplumber (~0.2s)
            #    instead of wasting 10+ seconds on RapidOCR.
            if is_scanned:
                def _run_local_ocr_chain() -> Tuple[str, str]:
                    default_ocr = "rapidocr"
                    try:
                        from app_settings import app_settings
                        default_ocr = str(app_settings.get("ocr_engine", "rapidocr"))
                    except Exception:
                        pass
                    pref = os.environ.get("OSIA_PDF_OCR_BACKEND", default_ocr).strip().lower()
                    chain = {
                        "docling": ["docling", "rapidocr", "unlimited_ocr"],
                        "unlimited_ocr": ["unlimited_ocr", "rapidocr", "docling"],
                    }.get(pref, ["rapidocr", "docling", "unlimited_ocr"])

                    last_err: Optional[Exception] = None
                    for backend in chain:
                        try:
                            if backend == "rapidocr":
                                print("🔎 Routing scanned/complex PDF to Tier 2 (RapidOCR-ONNX)...")
                                out = self._convert_tier2_rapidocr(content_bytes, filename)
                                if out.strip():
                                    return out, "tier2_rapidocr"
                            elif backend == "docling":
                                print("📄 Attempting optional Tier 3 (Docling) fallback...")
                                out = self._convert_tier3_docling(content_bytes, filename, ext)
                                if out.strip():
                                    return out, "tier3_docling"
                            elif backend == "unlimited_ocr":
                                print("🧠 Attempting optional Tier 2B (Unlimited-OCR v1) fallback...")
                                out = self._convert_tier2_unlimited_ocr(content_bytes, filename)
                                if out.strip():
                                    return out, "tier2_unlimited_ocr"
                        except Exception as be:
                            last_err = be
                            print(f"⚠️ Local OCR backend '{backend}' unavailable/failed ({be})")

                    print(f"⚠️ All local OCR backends failed ({last_err}), falling back to pdfplumber/pymupdf...")
                    try:
                        return self._convert_tier2_pdfplumber(content_bytes, filename), "tier2_pdfplumber"
                    except Exception as pe:
                        print(f"⚠️ Tier 2 pdfplumber error ({pe}), falling back to Tier 1...")
                        return self._convert_tier1_pymupdf(content_bytes, filename), "tier1_pymupdf"

                llama_key = None
                try:
                    from secrets_vault import vault
                    llama_key = vault.get_secret("LLAMA_CLOUD_API_KEY")
                except Exception:
                    llama_key = os.getenv("LLAMA_CLOUD_API_KEY")

                if not privacy_mode and llama_key:
                    print("🌐 Routing complex PDF to Tier 3 (LlamaCloud Auto Mode)...")
                    try:
                        markdown_output = self._convert_tier4_llamaparse(content_bytes, filename, ext)
                        selected_tier = "tier3_llamaparse"
                    except Exception as le:
                        print(f"⚠️ Tier 3 LlamaCloud error ({le}), falling back to local OCR chain...")
                        markdown_output, selected_tier = _run_local_ocr_chain()
                else:
                    markdown_output, selected_tier = _run_local_ocr_chain()

            # 2. Digital PDF with tables or complex vector layout -> fast pdfplumber table parser:
            elif has_tables or is_complex:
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
                    print(f"⚠️ Tier 1 PyMuPDF error ({me}), attempting Unlimited-OCR v1...")
                    try:
                        markdown_output = self._convert_tier2_unlimited_ocr(content_bytes, filename)
                        selected_tier = "tier2_unlimited_ocr"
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
