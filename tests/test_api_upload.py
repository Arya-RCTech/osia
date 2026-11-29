"""
test_api_upload.py — Integration test for FastAPI upload_file endpoint with deduplication.
"""

import sys
import io
import uuid
from pathlib import Path
from fastapi.testclient import TestClient

backend_dir = Path(__file__).resolve().parent.parent / "backend"
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from api import app
import pymupdf as fitz


def test_api_upload_deduplication():
    print("Testing /api/v1/attachments/upload_file endpoint...")

    # 1. Create a unique test PDF so first upload is always a cache miss
    token = uuid.uuid4().hex
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text(
        (50, 80),
        f"API Deduplication Test Document ({token})\n\nVerifying SHA-256 caching over HTTP.",
        fontsize=12,
    )
    pdf_bytes = doc.tobytes()
    doc.close()

    created_md = None
    created_hash = None
    with TestClient(app) as client:
        try:
            # First upload: Cache Miss
            files = {"file": ("api_test.pdf", io.BytesIO(pdf_bytes), "application/pdf")}
            data = {"thread_id": "1", "privacy_mode": "true"}
            resp1 = client.post("/api/v1/attachments/upload_file", files=files, data=data)
            assert resp1.status_code == 200, f"Upload 1 failed: {resp1.text}"
            body1 = resp1.json()
            print("Upload 1 response:", body1)
            created_hash = body1.get("file_hash")
            if body1.get("url"):
                created_md = backend_dir.parent / "database" / body1["url"].lstrip("/")
            assert body1["cached"] is False
            assert "doc_" in body1["url"]
            assert body1["approx_tokens"] > 0

            # Second upload: Cache Hit
            files2 = {"file": ("api_test_renamed.pdf", io.BytesIO(pdf_bytes), "application/pdf")}
            data2 = {"thread_id": "1", "privacy_mode": "true"}
            resp2 = client.post("/api/v1/attachments/upload_file", files=files2, data=data2)
            assert resp2.status_code == 200, f"Upload 2 failed: {resp2.text}"
            body2 = resp2.json()
            print("Upload 2 (Deduplicated) response:", body2)
            assert body2["cached"] is True
            assert body2["url"] == body1["url"], "Deduplicated URL should match original cached file"
            assert body2["approx_tokens"] == body1["approx_tokens"]
        finally:
            if created_hash:
                from api import engine
                if engine is not None:
                    engine.state.db.cursor.execute(
                        "DELETE FROM documents WHERE file_hash = ?", (created_hash,)
                    )
                    engine.state.db.conn.commit()
            if created_md and created_md.exists():
                created_md.unlink()

    print("\n✅ API Upload & Deduplication Test PASSED!")


if __name__ == "__main__":
    test_api_upload_deduplication()
