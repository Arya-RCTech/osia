#!/usr/bin/env python3
"""
OSIA Benchmark 1: BEIR Document Retrieval & ONNX Reranker Evaluation.

Compares:
  Arm A: OSIA Hybrid Search (ChromaDB cosine + SQLite FTS5 BM25 + RRF k=60)
  Arm B: OSIA Hybrid Search + ONNX Cross-Encoder MaxP Reranker

Outputs comparison table to stdout and writes detailed JSON results to
benchmarks/results_beir_<dataset>.json.
"""

import argparse
import contextlib
import io
import json
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import psutil
from chromadb.api.types import Metadata

OSIA_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = OSIA_ROOT / "backend"
if str(OSIA_ROOT) not in sys.path:
    sys.path.insert(0, str(OSIA_ROOT))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from beir import util  # noqa: E402
from beir.datasets.data_loader import GenericDataLoader  # noqa: E402
from beir.retrieval.evaluation import EvaluateRetrieval  # noqa: E402

from benchmarks.llama_embed_server import (  # noqa: E402
    DEFAULT_GGUF_MODEL,
    GGUF_EMBED_CACHE_TAG,
    LlamaEmbedServer,
    cache_key_for_text,
    embed_texts_gguf,
    install_gguf_embed_hook,
)

from doc_rag_engine import (  # noqa: E402
    DEFAULT_DENSE_WEIGHT,
    DEFAULT_FTS_WEIGHT,
    DocRAGEngine,
    PRE_RRF_LANE_TOP_K,
    RERANK_CANDIDATE_CHILDREN,
    split_markdown_into_parents_and_children,
)
from memory_engine import MemoryEngine, ONNX_EMBED_CACHE_TAG, QWEN3_QUERY_INSTRUCTION  # noqa: E402


def get_rss_mib() -> float:
    return psutil.Process().memory_info().rss / (1024.0 * 1024.0)


def get_indexed_hashes(db_path: Path) -> set[str]:
    if not db_path.exists():
        return set()
    with sqlite3.connect(db_path) as conn:
        cur = conn.cursor()
        cur.execute("SELECT DISTINCT file_hash FROM parent_chunks")
        return {row[0] for row in cur.fetchall() if row[0]}


def index_beir_corpus(
    corpus: Dict[str, Dict[str, str]],
    mem: MemoryEngine,
    doc_rag: DocRAGEngine,
    doc_batch_size: int = 500,
) -> Dict[str, Any]:
    """
    Index remaining BEIR corpus documents into doc_rag using OSIA's exact
    split_markdown_into_parents_and_children + MemoryEngine._embed_batch +
    SQLite parent_chunks/child_chunks/child_chunks_fts + Chroma doc_child_chunks.
    """
    already_indexed = get_indexed_hashes(doc_rag.db_path)
    pending_ids = [doc_id for doc_id in corpus.keys() if doc_id not in already_indexed]

    total_docs = len(corpus)
    skipped_docs = len(already_indexed)
    if not pending_ids:
        print(f"[Index] All {total_docs} documents already indexed; skipping indexing.")
        return {
            "total_docs": total_docs,
            "skipped_docs": skipped_docs,
            "newly_indexed_docs": 0,
            "parents_inserted": 0,
            "children_inserted": 0,
            "elapsed_sec": 0.0,
        }

    print(
        f"[Index] Indexing {len(pending_ids)}/{total_docs} corpus docs "
        f"(skipping {skipped_docs} already indexed)..."
    )
    t_start = time.perf_counter()
    parents_inserted = 0
    children_inserted = 0
    docs_done = 0

    chroma_col = doc_rag.chroma_collection
    if chroma_col is None:
        raise RuntimeError("DocRAGEngine ChromaDB collection is not initialized")

    for start in range(0, len(pending_ids), doc_batch_size):
        batch_doc_ids = pending_ids[start : start + doc_batch_size]
        batch_parents: List[Dict[str, Any]] = []
        batch_children: List[Dict[str, Any]] = []

        for doc_id in batch_doc_ids:
            doc = corpus[doc_id]
            title = (doc.get("title") or "").strip()
            text = (doc.get("text") or "").strip()
            markdown_text = f"# {title}\n\n{text}" if title else text
            if not markdown_text:
                continue

            parents, children, _ = split_markdown_into_parents_and_children(
                markdown_text, doc_id, doc_id
            )
            batch_parents.extend(parents)
            batch_children.extend(children)

        if batch_children:
            child_texts = [c["content"] for c in batch_children]
            embeddings = mem._embed_batch(child_texts, batch_size=128, is_query=False)
            if len(embeddings) != len(batch_children):
                raise RuntimeError(
                    f"Embedding count mismatch: {len(embeddings)} vs {len(batch_children)}"
                )

            parent_rows = [
                (
                    p["parent_id"],
                    p["file_hash"],
                    p["section_index"],
                    p["breadcrumb"],
                    p["heading"],
                    p["content"],
                    p["token_count"],
                )
                for p in batch_parents
            ]
            child_rows = [
                (
                    c["child_id"],
                    c["parent_id"],
                    c["file_hash"],
                    c["chunk_index"],
                    c["breadcrumb"],
                    c["content"],
                    c["token_count"],
                )
                for c in batch_children
            ]
            fts_rows = [
                (
                    c["child_id"],
                    c["parent_id"],
                    c["file_hash"],
                    c["breadcrumb"],
                    c["content"],
                )
                for c in batch_children
            ]

            with doc_rag._lock:
                with sqlite3.connect(doc_rag.db_path) as conn:
                    cursor = conn.cursor()
                    cursor.executemany(
                        """
                        INSERT OR REPLACE INTO parent_chunks (
                            parent_id, file_hash, section_index, breadcrumb, heading, content, token_count
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        parent_rows,
                    )
                    cursor.executemany(
                        """
                        INSERT OR REPLACE INTO child_chunks (
                            child_id, parent_id, file_hash, chunk_index, breadcrumb, content, token_count
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        child_rows,
                    )
                    cursor.executemany(
                        """
                        INSERT INTO child_chunks_fts (
                            child_id, parent_id, file_hash, breadcrumb, content
                        ) VALUES (?, ?, ?, ?, ?)
                        """,
                        fts_rows,
                    )
                    conn.commit()

            chroma_batch_size = 200
            for i in range(0, len(batch_children), chroma_batch_size):
                sub_c = batch_children[i : i + chroma_batch_size]
                sub_e = embeddings[i : i + chroma_batch_size]
                metadatas_batch: List[Metadata] = [
                    {
                        "child_id": str(c["child_id"]),
                        "parent_id": str(c["parent_id"]),
                        "file_hash": str(c["file_hash"]),
                        "chunk_index": int(c["chunk_index"]),
                        "breadcrumb": str(c["breadcrumb"]),
                    }
                    for c in sub_c
                ]
                chroma_col.upsert(
                    ids=[c["child_id"] for c in sub_c],
                    embeddings=[e.tolist() if hasattr(e, "tolist") else e for e in sub_e],
                    documents=[c["content"] for c in sub_c],
                    metadatas=metadatas_batch,
                )

            parents_inserted += len(batch_parents)
            children_inserted += len(batch_children)

        docs_done += len(batch_doc_ids)
        elapsed = time.perf_counter() - t_start
        rate = docs_done / elapsed if elapsed > 0 else 0.0
        print(
            f"[Index] {docs_done}/{len(pending_ids)} docs | "
            f"parents={parents_inserted} children={children_inserted} | "
            f"{elapsed:.1f}s ({rate:.1f} docs/s) | RSS={get_rss_mib():.1f} MiB"
        )

    total_elapsed = time.perf_counter() - t_start
    return {
        "total_docs": total_docs,
        "skipped_docs": skipped_docs,
        "newly_indexed_docs": len(pending_ids),
        "parents_inserted": parents_inserted,
        "children_inserted": children_inserted,
        "elapsed_sec": round(total_elapsed, 2),
    }


def _dedup_parents_to_doc_scores(
    parent_chunks: List[Dict[str, Any]],
    top_k: int,
    prefer_rerank: bool,
) -> Dict[str, float]:
    if not prefer_rerank:
        doc_scores: Dict[str, float] = {}
        for p in parent_chunks:
            fh = p["file_hash"]
            sc = float(p.get("rrf_score", 0.0))
            if fh not in doc_scores or sc > doc_scores[fh]:
                doc_scores[fh] = sc
        ranked = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return {doc_id: score for doc_id, score in ranked}

    reranked_scores: Dict[str, float] = {}
    fallback_scores: Dict[str, float] = {}
    for p in parent_chunks:
        fh = p["file_hash"]
        if "rerank_score" in p and p["rerank_score"] is not None:
            sc = float(p["rerank_score"])
            if fh not in reranked_scores or sc > reranked_scores[fh]:
                reranked_scores[fh] = sc
        else:
            sc = float(p.get("rrf_score", 0.0))
            if fh not in fallback_scores or sc > fallback_scores[fh]:
                fallback_scores[fh] = sc

    combined: Dict[str, float] = dict(reranked_scores)
    if reranked_scores:
        min_rerank = min(reranked_scores.values())
        for fh, rrf_sc in fallback_scores.items():
            if fh not in combined:
                # Keep unreranked fallback documents strictly below reranked ones.
                combined[fh] = min_rerank - 1.0 + rrf_sc
    else:
        combined.update(fallback_scores)

    ranked = sorted(combined.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return {doc_id: score for doc_id, score in ranked}


def run_arm(
    arm_name: str,
    queries: Dict[str, str],
    doc_rag: DocRAGEngine,
    top_k: int,
    use_reranker: bool,
    rerank_top_n: int = RERANK_CANDIDATE_CHILDREN,
    dense_weight: float = DEFAULT_DENSE_WEIGHT,
    fts_weight: float = DEFAULT_FTS_WEIGHT,
    query_instruction: str | None = None,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, float]]:
    search_k = max(top_k, 30)
    results: Dict[str, Dict[str, float]] = {}
    latencies_ms: List[float] = []
    rss_before = get_rss_mib()
    peak_rss = rss_before

    total_q = len(queries)
    print(
        f"[{arm_name}] Running {total_q} queries "
        f"(top_k={top_k}, search_k={search_k}, dense_w={dense_weight}, fts_w={fts_weight}, "
        f"use_reranker={use_reranker}, rerank_top_n={rerank_top_n if use_reranker else 'N/A'})..."
    )

    for idx, (qid, qtext) in enumerate(queries.items(), start=1):
        t0 = time.perf_counter()
        with contextlib.redirect_stdout(io.StringIO()):
            if use_reranker:
                res = doc_rag.search(
                    "*",
                    qtext,
                    top_k=search_k,
                    use_reranker=True,
                    rerank_top_n=rerank_top_n,
                    dense_weight=dense_weight,
                    fts_weight=fts_weight,
                    query_instruction=query_instruction,
                )
            else:
                res = doc_rag.search(
                    "*",
                    qtext,
                    top_k=search_k,
                    use_reranker=False,
                    dense_weight=dense_weight,
                    fts_weight=fts_weight,
                    query_instruction=query_instruction,
                )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        results[qid] = _dedup_parents_to_doc_scores(
            res.parent_chunks, top_k=top_k, prefer_rerank=use_reranker
        )

        cur_rss = get_rss_mib()
        if cur_rss > peak_rss:
            peak_rss = cur_rss

        if idx % 50 == 0 or idx == total_q:
            p50_so_far = float(np.percentile(latencies_ms, 50))
            print(
                f"[{arm_name}] {idx}/{total_q} queries | "
                f"p50={p50_so_far:.1f}ms | RSS={cur_rss:.1f} MiB"
            )

    rss_after = get_rss_mib()
    peak_rss = max(peak_rss, rss_after)
    lat_arr = np.asarray(latencies_ms, dtype=np.float64) if latencies_ms else np.asarray([0.0])
    stats = {
        "num_queries": total_q,
        "p50_ms": round(float(np.percentile(lat_arr, 50)), 2),
        "p95_ms": round(float(np.percentile(lat_arr, 95)), 2),
        "mean_ms": round(float(np.mean(lat_arr)), 2),
        "rss_before_mib": round(rss_before, 2),
        "rss_after_mib": round(rss_after, 2),
        "peak_rss_mib": round(peak_rss, 2),
    }
    return results, stats


def evaluate_arm(
    qrels: Dict[str, Dict[str, int]],
    results: Dict[str, Dict[str, float]],
    k_values: List[int],
) -> Dict[str, float]:
    ndcg, _map, recall, _precision = EvaluateRetrieval.evaluate(qrels, results, k_values)
    mrr_raw: Any = EvaluateRetrieval.evaluate_custom(qrels, results, k_values, metric="mrr")
    mrr_dict: Dict[str, float] = mrr_raw[0] if isinstance(mrr_raw, tuple) else mrr_raw
    metrics: Dict[str, float] = {}
    metrics.update(ndcg)
    metrics.update(recall)
    metrics.update(_map)
    metrics.update(mrr_dict)
    return {k: round(float(v), 5) for k, v in metrics.items()}


def print_comparison_table(
    dataset: str,
    metrics_a: Dict[str, float],
    stats_a: Dict[str, float],
    metrics_b: Dict[str, float],
    stats_b: Dict[str, float],
) -> None:
    print(f"\n=== BEIR '{dataset}' Comparison (Arm A: Hybrid RRF vs Arm B: +ONNX Reranker) ===")
    header = f"{'Metric':<18} | {'Arm A (RRF)':>12} | {'Arm B (+Rerank)':>15} | {'Delta':>10}"
    print(header)
    print("-" * len(header))

    metric_keys = [
        "NDCG@1", "NDCG@3", "NDCG@5", "NDCG@10",
        "Recall@1", "Recall@3", "Recall@5", "Recall@10",
        "MAP@10", "MRR@10",
    ]
    for mk in metric_keys:
        va = metrics_a.get(mk, 0.0)
        vb = metrics_b.get(mk, 0.0)
        delta = vb - va
        print(f"{mk:<18} | {va:>12.4f} | {vb:>15.4f} | {delta:>+10.4f}")

    perf_rows = [
        ("p50 latency (ms)", "p50_ms"),
        ("p95 latency (ms)", "p95_ms"),
        ("Peak RSS (MiB)", "peak_rss_mib"),
    ]
    for label, key in perf_rows:
        va = stats_a[key]
        vb = stats_b[key]
        delta = vb - va
        print(f"{label:<18} | {va:>12.2f} | {vb:>15.2f} | {delta:>+10.2f}")


def _materialize_beir_from_hf(dataset: str, dataset_dir: Path) -> str:
    """Fallback loader when public.ukp.informatik.tu-darmstadt.de is unreachable."""
    import shutil
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    repo_id = f"BeIR/{dataset}"
    qrels_repo_id = f"BeIR/{dataset}-qrels"
    print(f"[BEIR] Falling back to HuggingFace Hub ({repo_id}, {qrels_repo_id}) ...")

    api = HfApi()
    repo_files = api.list_repo_files(repo_id, repo_type="dataset")
    corpus_files = sorted(f for f in repo_files if f.startswith("corpus/") and f.endswith(".parquet"))
    query_files = sorted(f for f in repo_files if f.startswith("queries/") and f.endswith(".parquet"))

    dataset_dir.mkdir(parents=True, exist_ok=True)
    qrels_dir = dataset_dir / "qrels"
    qrels_dir.mkdir(parents=True, exist_ok=True)

    with open(dataset_dir / "corpus.jsonl", "w", encoding="utf-8") as cf:
        for rf in corpus_files:
            local_pq = hf_hub_download(repo_id, rf, repo_type="dataset")
            table = pq.read_table(local_pq)
            for row in table.to_pylist():
                cf.write(
                    json.dumps(
                        {
                            "_id": str(row["_id"]),
                            "title": row.get("title") or "",
                            "text": row.get("text") or "",
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    with open(dataset_dir / "queries.jsonl", "w", encoding="utf-8") as qf:
        for rf in query_files:
            local_pq = hf_hub_download(repo_id, rf, repo_type="dataset")
            table = pq.read_table(local_pq)
            for row in table.to_pylist():
                qf.write(
                    json.dumps(
                        {
                            "_id": str(row["_id"]),
                            "text": row.get("text") or "",
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    qrels_local = hf_hub_download(qrels_repo_id, "test.tsv", repo_type="dataset")
    shutil.copyfile(qrels_local, qrels_dir / "test.tsv")
    return str(dataset_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="OSIA BEIR Benchmark (Arm A vs Arm B)")
    parser.add_argument("--dataset", default="scifact", help="BEIR dataset name (default: scifact)")
    parser.add_argument(
        "--bench-dir",
        default=str(OSIA_ROOT / "benchmarks" / ".bench_cache"),
        help="Persistent benchmark vector cache directory (default: benchmarks/.bench_cache)",
    )
    parser.add_argument("--top-k", type=int, default=20, help="Top-K docs to evaluate")
    parser.add_argument(
        "--rerank-top-n",
        type=int,
        default=RERANK_CANDIDATE_CHILDREN,
        help=f"Top RRF child candidates reranked in Arm B (default: {RERANK_CANDIDATE_CHILDREN})",
    )
    parser.add_argument("--max-queries", type=int, default=0, help="Max queries to evaluate (0 = all)")
    parser.add_argument("--rebuild", action="store_true", help="Wipe and rebuild the temp BEIR index")
    parser.add_argument(
        "--embed-backend",
        choices=["gguf", "onnx"],
        default="gguf",
        help="Embedding backend: Vulkan llama-server GGUF (default) or CPU ONNX",
    )
    parser.add_argument(
        "--gguf-model",
        default=DEFAULT_GGUF_MODEL,
        help="Path to GGUF embedding model for --embed-backend gguf",
    )
    parser.add_argument(
        "--embed-tag",
        default="",
        help="Cache tag override (e.g. gguf-q8-harrier) to isolate vector store & domain seed caches",
    )
    parser.add_argument(
        "--dense-weight",
        type=float,
        default=DEFAULT_DENSE_WEIGHT,
        help=f"RRF dense vector weight (default: {DEFAULT_DENSE_WEIGHT})",
    )
    parser.add_argument(
        "--fts-weight",
        type=float,
        default=DEFAULT_FTS_WEIGHT,
        help=f"RRF FTS5 lexical weight (default: {DEFAULT_FTS_WEIGHT})",
    )
    parser.add_argument(
        "--query-instruction",
        default="",
        help="Optional Qwen3 query instruction override (e.g. 'Given a web search query, retrieve relevant passages that answer the query')",
    )
    parser.add_argument("--out-suffix", default="", help="Optional output filename suffix")
    args = parser.parse_args()
    q_inst: str | None = args.query_instruction.strip() or None

    bench_root = Path(args.bench_dir)
    data_root = OSIA_ROOT / "benchmarks" / "beir_data"
    dataset_dir = data_root / args.dataset
    if not (
        (dataset_dir / "corpus.jsonl").exists()
        and (dataset_dir / "queries.jsonl").exists()
        and (dataset_dir / "qrels" / "test.tsv").exists()
    ):
        url = f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{args.dataset}.zip"
        print(f"[BEIR] Downloading {args.dataset} from {url} ...")
        try:
            import requests
            requests.head(url, timeout=5, allow_redirects=True).raise_for_status()
            data_path = util.download_and_unzip(url, str(data_root))
        except Exception as e:
            print(f"[BEIR] Primary UKP download unavailable ({type(e).__name__}: {e})")
            data_path = _materialize_beir_from_hf(args.dataset, dataset_dir)
    else:
        data_path = str(dataset_dir)
        print(f"[BEIR] Using cached dataset at {data_path}")

    corpus, queries, qrels = GenericDataLoader(data_folder=data_path).load(split="test")
    if args.max_queries and args.max_queries > 0:
        selected_qids = list(queries.keys())[: args.max_queries]
        queries = {qid: queries[qid] for qid in selected_qids}
        qrels = {qid: qrels[qid] for qid in selected_qids if qid in qrels}

    print(
        f"[BEIR] Loaded '{args.dataset}' (split=test): "
        f"{len(corpus)} docs, {len(queries)} queries, {len(qrels)} qrels"
    )

    embed_tag = (
        args.embed_tag.strip()
        if args.embed_tag.strip()
        else (GGUF_EMBED_CACHE_TAG if args.embed_backend == "gguf" else ONNX_EMBED_CACHE_TAG)
    )
    store_dir = bench_root / f"beir_{args.dataset}_{embed_tag}_{MemoryEngine.MAX_EMBED_CHARS}"
    if args.rebuild and store_dir.exists():
        import shutil as _shutil
        _shutil.rmtree(store_dir, ignore_errors=True)
    elif not args.rebuild and not store_dir.exists():
        cached_candidates = sorted(
            bench_root.glob(f"beir_{args.dataset}_{embed_tag}_*"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for cand in cached_candidates:
            if (cand / "doc_index.db").exists() and (cand / "doc_vectors").exists():
                store_dir = cand
                print(f"[BEIR] Reusing cached vector/doc store: {store_dir.name}")
                break
    store_dir.mkdir(parents=True, exist_ok=True)
    mem = MemoryEngine(db_path=str(store_dir / "mem_chroma"))
    doc_rag = DocRAGEngine(
        db_path=str(store_dir / "doc_index.db"),
        vector_dir=str(store_dir / "doc_vectors"),
        memory_engine=mem,
    )

    k_values = [1, 3, 5, 10]
    embed_srv: LlamaEmbedServer | None = None
    restore_hook = None
    query_mem_cache: Dict[str, np.ndarray] = {}
    try:
        if args.embed_backend == "gguf":
            embed_srv = LlamaEmbedServer(
                model_path=args.gguf_model, bench_dir=str(bench_root)
            ).start()
            restore_hook = install_gguf_embed_hook(
                server=embed_srv,
                mem_cache=query_mem_cache,
                bench_dir=str(bench_root),
                embed_tag=embed_tag,
            )

        index_stats = index_beir_corpus(corpus, mem, doc_rag)

        if args.embed_backend == "gguf" and embed_srv is not None:
            unique_q_texts = list(dict.fromkeys(queries.values()))
            print(f"[BEIR] Pre-embedding {len(unique_q_texts)} unique queries on Vulkan GPU (64-slot batch, q_inst={bool(q_inst)})...")
            t_q0 = time.perf_counter()
            q_vecs = embed_texts_gguf(
                unique_q_texts, is_query=True, batch_size=64, server=embed_srv, query_instruction=q_inst
            )
            for qt, qv in zip(unique_q_texts, q_vecs):
                query_mem_cache[cache_key_for_text(qt, is_query=True, query_instruction=q_inst)] = qv
            print(f"[BEIR] Pre-embedded {len(unique_q_texts)} queries in {time.perf_counter() - t_q0:.2f}s; stopping llama-server.")
            embed_srv.stop()
            embed_srv = None
            if restore_hook is not None:
                restore_hook()
            restore_hook = install_gguf_embed_hook(
                server=None,
                mem_cache=query_mem_cache,
                bench_dir=str(bench_root),
                embed_tag=embed_tag,
            )

        results_a, stats_a = run_arm(
            "Arm A (RRF)",
            queries,
            doc_rag,
            top_k=args.top_k,
            use_reranker=False,
            dense_weight=args.dense_weight,
            fts_weight=args.fts_weight,
            query_instruction=q_inst,
        )
        metrics_a = evaluate_arm(qrels, results_a, k_values)

        results_b, stats_b = run_arm(
            "Arm B (+Rerank)",
            queries,
            doc_rag,
            top_k=args.top_k,
            use_reranker=True,
            rerank_top_n=args.rerank_top_n,
            dense_weight=args.dense_weight,
            fts_weight=args.fts_weight,
            query_instruction=q_inst,
        )
        metrics_b = evaluate_arm(qrels, results_b, k_values)
    finally:
        if restore_hook is not None:
            restore_hook()
        if embed_srv is not None:
            embed_srv.stop()

    print_comparison_table(args.dataset, metrics_a, stats_a, metrics_b, stats_b)

    suffix = "_gguf" if args.embed_backend == "gguf" else ""
    out_path = OSIA_ROOT / "benchmarks" / f"results_beir_{args.dataset}{suffix}{args.out_suffix}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": args.dataset,
        "top_k": args.top_k,
        "pre_rrf_lane_top_k": PRE_RRF_LANE_TOP_K,
        "rerank_top_n": args.rerank_top_n,
        "dense_weight": args.dense_weight,
        "fts_weight": args.fts_weight,
        "query_instruction": q_inst or QWEN3_QUERY_INSTRUCTION,
        "embed_backend": args.embed_backend,
        "gguf_model": args.gguf_model if args.embed_backend == "gguf" else None,
        "embed_cache_tag": embed_tag,
        "max_embed_chars": MemoryEngine.MAX_EMBED_CHARS,
        "num_corpus_docs": len(corpus),
        "num_queries": len(queries),
        "indexing": index_stats,
        "arm_a_rrf": {
            "metrics": metrics_a,
            "perf": stats_a,
        },
        "arm_b_reranked": {
            "metrics": metrics_b,
            "perf": stats_b,
        },
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[BEIR] Saved results JSON to {out_path}")


if __name__ == "__main__":
    main()
