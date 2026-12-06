"""
read_ops.py — Multi-format file reading tool (text, rich documents, images) for OSIA.
Extracted from file_ops.py (§2A File Operations).
"""

import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


# ── Pydantic Schema ─────────────────────────────────────────────────────────

class ReadFileSchema(BaseModel):
    path: str = Field(description="Path to file to read (supports text, rich docs, and images).")
    lines: Optional[List[int]] = Field(
        default=None,
        description=(
            "Optional 1-indexed [start_line, end_line] range. Supports negative indices from end of file "
            "(e.g. lines=[-50, -1] or lines=[-100] for the last 50/100 lines)."
        ),
    )
    tail: Optional[int] = Field(
        default=None,
        description="Optional: read the last N lines of the file (e.g. tail=50 or tail=100 for recent log entries).",
    )


def _slice_lines(
    all_lines: List[str],
    lines: Optional[List[int]],
    tail: Optional[int],
) -> tuple[str, Optional[List[int]], bool]:
    """Slice lines supporting positive ranges, negative EOF indices, and tail=N.
    Returns (content, [start_line, end_line] or None, is_tail_mode).
    """
    total = len(all_lines)
    if total == 0:
        return "", None, False

    if tail is not None and tail > 0:
        n = min(tail, total)
        start_line = total - n + 1
        end_line = total
        return "".join(all_lines[start_line - 1:end_line]), [start_line, end_line], True

    if lines:
        if len(lines) == 1:
            raw = lines[0]
            if raw < 0:
                start_line = max(1, total + raw + 1)
                return "".join(all_lines[start_line - 1:total]), [start_line, total], True
            start_line = max(1, raw)
            if start_line > total:
                return "", [start_line, total], False
            return "".join(all_lines[start_line - 1:total]), [start_line, total], False

        raw_start, raw_end = lines[0], lines[1]
        is_tail = raw_start < 0 or raw_end < 0
        start_line = (total + raw_start + 1) if raw_start < 0 else raw_start
        end_line = (total + raw_end + 1) if raw_end < 0 else raw_end
        start_line = max(1, start_line)
        end_line = min(total, end_line)
        if start_line > total or end_line < start_line:
            return "", [start_line, end_line], is_tail
        return "".join(all_lines[start_line - 1:end_line]), [start_line, end_line], is_tail

    return "".join(all_lines), None, False


# ── Tool Implementation ─────────────────────────────────────────────────────

def read_file(
    path: str,
    lines: Optional[List[int]] = None,
    tail: Optional[int] = None,
) -> Dict[str, Any]:
    """Reads file contents with optional line range [start_line, end_line] (1-indexed,
    negative indices from EOF supported) or tail=N for the last N lines.
    Automatically converts rich documents (.pdf, .docx, .pptx, .xlsx) to Markdown with SHA-256 caching,
    and loads images (.jpg, .png, .webp, .gif, .bmp) into visual context.
    """
    try:
        resolved = Path(os.path.expandvars(os.path.expanduser(path))).resolve()
        if not resolved.exists():
            return {"error": f"File '{path}' does not exist."}
        if not resolved.is_file():
            return {"error": f"Path '{path}' is not a file."}

        ext = resolved.suffix.lstrip(".").lower()

        # Case A: Images (PIL preprocessing logic reused from /api/v1/attachments/upload)
        if ext in {"jpg", "jpeg", "png", "webp", "gif", "bmp"}:
            import hashlib
            import io
            import base64
            from PIL import Image

            content_bytes = resolved.read_bytes()
            file_hash = hashlib.sha256(content_bytes).hexdigest()[:8]

            img = Image.open(io.BytesIO(content_bytes))
            if img.mode in ("RGBA", "P") or img.mode != "RGB":
                img = img.convert("RGB")
            img.thumbnail((1024, 1024))

            attachments_dir = Path(__file__).resolve().parent.parent / "database" / "attachments"
            attachments_dir.mkdir(parents=True, exist_ok=True)
            filename = f"img_{file_hash}.jpg"
            filepath = attachments_dir / filename
            img.save(filepath, format="JPEG", quality=85)

            buffer = io.BytesIO()
            img.save(buffer, format="JPEG", quality=85)
            b64_str = base64.b64encode(buffer.getvalue()).decode("utf-8")

            return {
                "ok": True,
                "type": "image",
                "path": str(resolved),
                "server_url": f"/attachments/{filename}",
                "image_base64": b64_str,
                "width": img.width,
                "height": img.height,
                "approx_tokens": 560,
                "message": f"Image '{resolved.name}' ({img.width}x{img.height}) loaded and attached to visual context."
            }

        # Case B: Rich Documents (.pdf, .docx, .pptx, etc. converted via document_engine + deduplication)
        elif ext in {"pdf", "docx", "doc", "pptx", "ppt", "xlsx", "xls", "odt", "rtf", "epub"}:
            import sqlite3
            import datetime

            backend_dir = Path(__file__).resolve().parent.parent / "backend"
            if str(backend_dir) not in sys.path:
                sys.path.insert(0, str(backend_dir))
            try:
                from document_engine import document_engine
            except ImportError:
                from backend.document_engine import document_engine

            content_bytes = resolved.read_bytes()
            file_hash = document_engine.compute_sha256(content_bytes)

            db_path = Path(__file__).resolve().parent.parent / "database" / "osia_ledger.db"
            db_path.parent.mkdir(parents=True, exist_ok=True)

            # Lightweight direct sqlite3 lookup avoids re-initializing DBManager + Persona on every read_file call
            cached_doc = None
            try:
                with sqlite3.connect(str(db_path), timeout=3.0) as conn:
                    conn.row_factory = sqlite3.Row
                    row = conn.execute(
                        "SELECT location, parser_tier, approx_tokens FROM documents WHERE file_hash = ? LIMIT 1",
                        (file_hash,),
                    ).fetchone()
                    if row is not None:
                        cached_doc = dict(row)
            except Exception:
                pass

            if cached_doc and cached_doc.get("location") and Path(cached_doc["location"]).exists():
                md_filepath = Path(cached_doc["location"])
                md_text = md_filepath.read_text(encoding="utf-8", errors="replace")
                parser_tier = cached_doc.get("parser_tier", "cached")
                cached = True
                approx_tokens = cached_doc.get("approx_tokens", 0) or len(md_text) // 4
            else:
                doc_result = document_engine.process_document(
                    content_bytes=content_bytes,
                    filename=resolved.name,
                    ext=ext,
                    privacy_mode=True
                )
                attachments_dir = Path(__file__).resolve().parent.parent / "database" / "attachments" / "documents"
                attachments_dir.mkdir(parents=True, exist_ok=True)
                clean_name = "".join(c for c in resolved.name if c.isalnum() or c in "._- ")
                saved_filename = f"doc_{file_hash[:8]}_{clean_name}.md"
                md_filepath = attachments_dir / saved_filename
                md_filepath.write_text(doc_result.markdown, encoding="utf-8")

                try:
                    ts_now = datetime.datetime.now(datetime.timezone.utc).isoformat()
                    with sqlite3.connect(str(db_path), timeout=3.0) as conn:
                        conn.execute(
                            """
                            INSERT OR IGNORE INTO documents
                            (category, location, summary, context_prompt, linked_domain,
                             file_hash, approx_tokens, excerpt, parser_tier, original_filename, timestamp)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                "document",
                                str(md_filepath),
                                doc_result.summary,
                                "Converted via read_file tool",
                                None,
                                file_hash,
                                doc_result.approx_tokens,
                                doc_result.excerpt,
                                doc_result.parser_tier,
                                resolved.name,
                                ts_now,
                            ),
                        )
                        conn.commit()
                except Exception:
                    pass

                md_text = doc_result.markdown
                parser_tier = doc_result.parser_tier
                cached = False
                approx_tokens = doc_result.approx_tokens

            if approx_tokens > 16000 and lines is None:
                try:
                    from doc_rag_engine import doc_rag_engine
                except ImportError:
                    from backend.doc_rag_engine import doc_rag_engine
                index_res = doc_rag_engine.index_document(file_hash, md_text, resolved.name)
                print(f"🔧 [Tool/Implicit] doc_rag_engine.index_document(doc={resolved.name!r}) -> indexed ({len(md_text)} chars)")
                return {
                    "ok": True,
                    "content": md_text[:24000],
                    "total_lines": len(md_text.splitlines()),
                    "size": len(md_text),
                    "approx_tokens": approx_tokens,
                    "path": str(resolved),
                    "converted_markdown_path": str(md_filepath),
                    "parser_tier": parser_tier,
                    "cached": cached,
                    "truncated": True,
                    "file_hash": file_hash,
                    "doc_map": index_res.get("doc_map"),
                    "note": "Document exceeds 16,000 tokens. It has been automatically indexed into the Document RAG Engine. You can use search_document(query, file_hash) to retrieve any section with full context."
                }

            all_lines = md_text.splitlines(keepends=True)
            total_lines = len(all_lines)
            content, resolved_range, is_tail = _slice_lines(all_lines, lines, tail)

            MAX_CHARS = 24000
            truncated = False
            if len(content) > MAX_CHARS:
                content = content[-MAX_CHARS:] if is_tail else content[:MAX_CHARS]
                truncated = True

            res_doc: Dict[str, Any] = {
                "content": content,
                "total_lines": total_lines,
                "size": len(md_text),
                "path": str(resolved),
                "converted_markdown_path": str(md_filepath),
                "parser_tier": parser_tier,
                "cached": cached,
                "truncated": truncated
            }
            if resolved_range is not None:
                res_doc["line_range"] = resolved_range
            if truncated:
                res_doc["note"] = "Output truncated at 24,000 chars. Use lines=[start, end] (or negative indices / tail=N) to read specific ranges."
            return res_doc

        # Case C: Standard Text/Code/Markdown Files
        else:
            file_size = resolved.stat().st_size
            with open(resolved, "r", encoding="utf-8", errors="replace") as f:
                all_lines = f.readlines()
            total_lines = len(all_lines)

            content, resolved_range, is_tail = _slice_lines(all_lines, lines, tail)

            MAX_CHARS = 24000
            truncated = False
            if len(content) > MAX_CHARS:
                content = content[-MAX_CHARS:] if is_tail else content[:MAX_CHARS]
                truncated = True

            res_txt: Dict[str, Any] = {
                "content": content,
                "total_lines": total_lines,
                "size": file_size,
                "path": str(resolved),
                "truncated": truncated
            }
            if resolved_range is not None:
                res_txt["line_range"] = resolved_range
            if truncated:
                res_txt["note"] = "Output truncated at 10,000 chars. Use lines=[start, end] (or negative indices / tail=N) to read specific ranges."
            return res_txt
    except Exception as e:
        return {"error": str(e)}
