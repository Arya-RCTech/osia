"""
One-time migration script for OSIA ChromaDB vector store:
1. Backs up database/vector_store -> database/vector_store_backup_20261115
2. Extracts all records from the 8 legacy domain shard collections
3. Strips <scratchpad>, <think>, and [Internal Note]: blocks & drops empty-AI records
4. Remaps legacy domains and re-classifies general_chat / factual via 4-domain semantic seeds
5. Re-embeds cleaned documents using Qwen3-Embedding-0.6B ONNX and upserts into "conversation_memory"
6. Verifies target count before deleting legacy collections
"""

from collections import Counter
import os
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Any, Dict, List, Tuple

import chromadb

BACKEND_DIR = Path(__file__).resolve().parent
OSIA_ROOT = BACKEND_DIR.parent
DEFAULT_DB_PATH = OSIA_ROOT / "database" / "vector_store"
DEFAULT_BACKUP_PATH = OSIA_ROOT / "database" / "vector_store_backup_20261115"

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from memory_engine import (
    LEGACY_DOMAIN_MAP,
    clean_pair_for_storage,
    classify_domain_from_vector,
    embed_texts_onnx,
    normalize_domain,
)

LEGACY_COLLECTIONS = [
    "general_chat",
    "personal",
    "coding",
    "tool_calls",
    "creative",
    "factual",
    "studies",
    "user_facts",
]

TARGET_COLLECTION = "conversation_memory"


def parse_pair_document(doc: str) -> Tuple[str, str]:
    """Split a stored 'User: ...\nAI: ...' pair into raw (user_text, ai_text)."""
    match = re.match(r"^User:\s?([\s\S]*?)\nAI:\s?([\s\S]*)$", doc or "")
    if match:
        return match.group(1), match.group(2)
    return doc or "", ""


def sanitize_metadata(meta: Dict[str, Any], domain: str) -> Dict[str, Any]:
    """Preserve existing metadata fields without None values and set canonical domain."""
    cleaned: Dict[str, Any] = {}
    for k, v in (meta or {}).items():
        if v is not None:
            cleaned[k] = v
    cleaned["domain"] = normalize_domain(domain)
    cleaned.setdefault("type", "conversation_pair")
    cleaned["reference_count"] = int(cleaned.get("reference_count", 0) or 0)
    return cleaned


def backup_vector_store(src_path: Path, backup_path: Path) -> None:
    """Copy vector_store directory to backup_path if backup_path does not already exist."""
    if not src_path.exists():
        raise FileNotFoundError(f"Source vector store not found: {src_path}")
    if backup_path.exists():
        print(f"Backup already exists at {backup_path}; preserving existing backup.")
        return
    shutil.copytree(src_path, backup_path)
    print(f"Created backup at {backup_path}")


def migrate_vector_store(
    db_path: Path = DEFAULT_DB_PATH,
    backup_path: Path = DEFAULT_BACKUP_PATH,
    embed_batch_size: int = 32,
    upsert_batch_size: int = 100,
) -> Dict[str, Any]:
    """Execute the full backup, sanitize, reclassify, re-embed, upsert, and cleanup pipeline."""
    t0 = time.time()
    backup_vector_store(db_path, backup_path)

    client = chromadb.PersistentClient(path=str(db_path))
    existing_names = {col.name for col in client.list_collections()}
    shards_to_read = [name for name in LEGACY_COLLECTIONS if name in existing_names]

    extracted_counts: Dict[str, int] = {}
    dropped_empty: List[Tuple[str, str]] = []
    seen_records: Dict[str, Dict[str, Any]] = {}
    ambiguous_indices: List[str] = []

    for shard_name in shards_to_read:
        col = client.get_collection(name=shard_name)
        data = col.get(include=["documents", "metadatas"])
        ids = data.get("ids") or []
        docs = data.get("documents") or []
        metas = data.get("metadatas") or []
        extracted_counts[shard_name] = len(ids)

        for rec_id, raw_doc, raw_meta in zip(ids, docs, metas):
            raw_user, raw_ai = parse_pair_document(raw_doc)
            clean_user, clean_ai = clean_pair_for_storage(raw_user, raw_ai)
            if not clean_ai:
                dropped_empty.append((shard_name, rec_id))
                continue

            if shard_name in ("general_chat", "factual"):
                target_domain = None  # Classify semantically in batch below
                ambiguous_indices.append(rec_id)
            else:
                target_domain = LEGACY_DOMAIN_MAP.get(shard_name, "general")

            clean_doc = f"User: {clean_user}\nAI: {clean_ai}"
            classify_input = (
                clean_user
                if len(clean_user) >= 12
                else f"{clean_user} {clean_ai[:250]}".strip()
            )
            seen_records[rec_id] = {
                "id": rec_id,
                "source_shard": shard_name,
                "doc": clean_doc,
                "classify_input": classify_input,
                "raw_meta": raw_meta or {},
                "domain": target_domain,
            }

    # Re-classify general_chat & factual entries using the 4-domain semantic seed classifier
    reclassified_counts: Counter = Counter()
    reclassified_to_tech_samples: List[Tuple[str, str, str]] = []

    if ambiguous_indices:
        ambiguous_texts = [seen_records[rid]["classify_input"] for rid in ambiguous_indices]
        query_vecs: List[Any] = []
        for i in range(0, len(ambiguous_texts), embed_batch_size):
            batch_vecs = embed_texts_onnx(
                ambiguous_texts[i : i + embed_batch_size], is_query=True
            )
            query_vecs.extend(batch_vecs)

        for rid, qvec in zip(ambiguous_indices, query_vecs):
            rec = seen_records[rid]
            new_dom = classify_domain_from_vector(qvec)
            rec["domain"] = new_dom
            reclassified_counts[f"{rec['source_shard']} -> {new_dom}"] += 1
            if new_dom == "tech":
                reclassified_to_tech_samples.append(
                    (rid, rec["source_shard"], rec["doc"].replace("\n", " | ")[:140])
                )

    ordered_records = list(seen_records.values())
    all_docs = [r["doc"] for r in ordered_records]

    # Batch embed clean documents for storage (is_query=False)
    doc_embeddings: List[List[float]] = []
    for i in range(0, len(all_docs), embed_batch_size):
        vecs = embed_texts_onnx(all_docs[i : i + embed_batch_size], is_query=False)
        doc_embeddings.extend(v.tolist() for v in vecs)

    target_col = client.get_or_create_collection(
        name=TARGET_COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )

    for i in range(0, len(ordered_records), upsert_batch_size):
        chunk = ordered_records[i : i + upsert_batch_size]
        chunk_embs = doc_embeddings[i : i + upsert_batch_size]
        target_col.upsert(
            ids=[r["id"] for r in chunk],
            documents=[r["doc"] for r in chunk],
            embeddings=chunk_embs,
            metadatas=[sanitize_metadata(r["raw_meta"], r["domain"]) for r in chunk],
        )

    final_count = target_col.count()
    expected_count = len(ordered_records)
    if final_count != expected_count:
        raise RuntimeError(
            f"Verification failed: conversation_memory.count()={final_count} != expected {expected_count}. "
            "Legacy collections were NOT deleted."
        )

    deleted_shards: List[str] = []
    for shard_name in shards_to_read:
        client.delete_collection(name=shard_name)
        deleted_shards.append(shard_name)

    domain_distribution = Counter(r["domain"] for r in ordered_records)
    elapsed = time.time() - t0
    remaining_collections = [c.name for c in client.list_collections()]

    summary = {
        "total_extracted": sum(extracted_counts.values()),
        "extracted_by_shard": extracted_counts,
        "dropped_empty_ai_count": len(dropped_empty),
        "dropped_empty_ids": dropped_empty,
        "reclassified_general_factual": dict(reclassified_counts),
        "domain_distribution": dict(domain_distribution),
        "final_collection_count": final_count,
        "deleted_shards": deleted_shards,
        "remaining_collections": remaining_collections,
        "elapsed_sec": round(elapsed, 2),
        "tech_samples": reclassified_to_tech_samples,
    }
    return summary


def main() -> None:
    report = migrate_vector_store()
    print("\n=== Vector Store Migration Report ===")
    print(f"Elapsed: {report['elapsed_sec']}s")
    print(f"Extracted total: {report['total_extracted']} across {report['extracted_by_shard']}")
    print(f"Dropped empty-AI entries: {report['dropped_empty_ai_count']}")
    for shard, rid in report["dropped_empty_ids"]:
        print(f"  - dropped [{shard}] {rid}")
    print(f"Reclassified general_chat/factual: {report['reclassified_general_factual']}")
    print(f"Final domain distribution: {report['domain_distribution']}")
    print(f"Deleted legacy collections: {report['deleted_shards']}")
    print(f"Remaining collections: {report['remaining_collections']}")
    print(f"Verified conversation_memory.count(): {report['final_collection_count']}")

    tech_samples = report["tech_samples"]
    highlighted = [s for s in tech_samples if ("doc_rag_engine" in s[2] or "MMR" in s[2])]
    print(f"\nSample general_chat/factual -> tech entries ({len(tech_samples)} total):")
    for rid, src, preview in (highlighted + tech_samples)[:10]:
        print(f"  * [{src} -> tech] {rid}: {preview}")


if __name__ == "__main__":
    main()
