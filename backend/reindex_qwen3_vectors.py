#!/usr/bin/env python3
"""
One-time migration script: re-embed all production ChromaDB vectors using
Qwen3-Embedding-0.6B INT8 (no document prefix, MAX_EMBED_CHARS=2200) and clear
stale Nomic-prefixed seed embedding caches.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import chromadb
import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent
OSIA_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from memory_engine import ONNX_EMBED_CACHE_TAG, embed_texts_onnx, shutdown_gguf_embedder  # noqa: E402


COLLECTIONS = [
    (OSIA_ROOT / "database" / "vector_store", "conversation_memory"),
    (OSIA_ROOT / "database" / "doc_vectors", "doc_child_chunks"),
]

SEED_CACHES = [
    BACKEND_DIR / "domain_seed_embeddings_cache.json",
    BACKEND_DIR / "seed_embeddings_cache.json",
]


def clear_stale_seed_caches() -> None:
    for path in SEED_CACHES:
        if not path.exists():
            continue
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if data.get("backend") != ONNX_EMBED_CACHE_TAG:
                path.unlink()
                print(f"🧹 Removed stale seed cache: {path.name} (backend={data.get('backend')!r})")
            else:
                print(f"✅ Seed cache already up to date: {path.name}")
        except Exception as e:
            print(f"⚠️ Could not inspect {path.name}, removing it: {e}")
            path.unlink(missing_ok=True)


def reindex_collection(db_dir: Path, col_name: str, batch_size: int = 64) -> None:
    if not db_dir.exists():
        print(f"⏭️  Skipping missing ChromaDB directory: {db_dir}")
        return

    client = chromadb.PersistentClient(path=str(db_dir))
    existing = {c.name for c in client.list_collections()}
    if col_name not in existing:
        print(f"⏭️  Skipping missing collection: {db_dir.name}/{col_name}")
        return

    col = client.get_collection(name=col_name)
    total = col.count()
    if total == 0:
        print(f"✅ {db_dir.name}/{col_name}: 0 items (nothing to re-embed)")
        return

    print(f"🔄 Re-embedding {db_dir.name}/{col_name} ({total} items)...")
    t0 = time.perf_counter()
    offset = 0
    updated = 0
    last_norm = None

    while offset < total:
        page = col.get(
            limit=batch_size,
            offset=offset,
            include=["documents", "metadatas"],
        )
        ids = page.get("ids") or []
        docs = page.get("documents") or []
        if not ids:
            break

        valid_ids = []
        valid_docs = []
        for item_id, doc_text in zip(ids, docs):
            if isinstance(doc_text, str) and doc_text.strip():
                valid_ids.append(item_id)
                valid_docs.append(doc_text)

        if valid_ids:
            vecs = embed_texts_onnx(valid_docs, is_query=False, use_gpu=True)
            if len(vecs) != len(valid_ids):
                raise RuntimeError(
                    f"Embedding count mismatch in {col_name}: got {len(vecs)} for {len(valid_ids)} docs"
                )
            col.update(
                ids=valid_ids,
                embeddings=[v.tolist() for v in vecs],
            )
            updated += len(valid_ids)
            last_norm = float(np.linalg.norm(vecs[-1]))

        offset += len(ids)
        if offset % 100 < batch_size or offset >= total:
            elapsed = time.perf_counter() - t0
            rate = updated / max(elapsed, 1e-6)
            print(f"   [{col_name}] {min(offset, total)}/{total} processed ({updated} updated, {elapsed:.1f}s, {rate:.2f} docs/s)")

    final_count = col.count()
    assert final_count == total, f"Collection count changed for {col_name}: {total} -> {final_count}"
    print(f"✅ Finished {db_dir.name}/{col_name}: {updated}/{final_count} updated, sample norm={last_norm:.6f}")


def main() -> None:
    try:
        clear_stale_seed_caches()
        for db_dir, col_name in COLLECTIONS:
            reindex_collection(db_dir, col_name)
    finally:
        shutdown_gguf_embedder()


if __name__ == "__main__":
    main()
