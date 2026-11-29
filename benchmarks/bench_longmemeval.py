#!/usr/bin/env python3
"""
Benchmark 2: LongMemEval_S Stage 1 (Pure Retrieval Recall, zero LLM calls).

Evaluates OSIA MemoryEngine retrieval recall, packing efficiency, query latency,
and abstention similarity separation across a deterministic stratified sample
of LongMemEval_S questions.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import hashlib
import io
import json
import os
import random
import re
import shutil
import sqlite3
import statistics
import sys
import time
from typing import Any, Callable

from chromadb.api.types import Metadata
import numpy as np

# Ensure backend/ and osia root are importable
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_DIR = os.path.dirname(_SCRIPT_DIR)
_BACKEND_DIR = os.path.join(_REPO_DIR, "backend")
if _REPO_DIR not in sys.path:
    sys.path.insert(0, _REPO_DIR)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from benchmarks.llama_embed_server import (  # noqa: E402
    DEFAULT_GGUF_MODEL,
    GGUF_EMBED_CACHE_TAG,
    LlamaEmbedServer,
    cache_key_for_text,
    embed_texts_gguf,
    install_gguf_embed_hook,
    precache_queries,
)
from memory_engine import (  # noqa: E402
    MIN_VECTOR_COSINE_SIM,
    ONNX_EMBED_CACHE_TAG,
    PACK_MAX_AI_TOKENS,
    PACK_MAX_PER_SESSION,
    MemoryEngine,
    classify_domain_from_vector,
    clean_pair_for_storage,
    embed_texts_onnx,
)

CATEGORIES = [
    "information_extraction",
    "multi_session",
    "knowledge_update",
    "temporal_reasoning",
    "abstention",
]
ANSWERABLE_CATEGORIES = [
    "information_extraction",
    "multi_session",
    "knowledge_update",
    "temporal_reasoning",
]

DEFAULT_DATA_PATH = os.path.join(
    _SCRIPT_DIR, "LongMemEval", "data", "longmemeval_s_cleaned.json"
)


def map_category(item: dict[str, Any]) -> str:
    """Map LongMemEval question_id / question_type to the 5 evaluation buckets."""
    if str(item.get("question_id", "")).endswith("_abs"):
        return "abstention"
    qt = item.get("question_type", "")
    if qt in (
        "single-session-user",
        "single-session-assistant",
        "single-session-preference",
    ):
        return "information_extraction"
    if qt == "multi-session":
        return "multi_session"
    if qt == "knowledge-update":
        return "knowledge_update"
    if qt == "temporal-reasoning":
        return "temporal_reasoning"
    return str(qt)


def parse_lme_date(date_str: str) -> float:
    """Parse LongMemEval date strings like '2023/05/20 (Sat) 02:21' to UTC epoch seconds."""
    cleaned = re.sub(r"\s*\([^)]*\)\s*", " ", date_str).strip()
    for fmt in ("%Y/%m/%d %H:%M", "%Y/%m/%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S"):
        try:
            dt = datetime.datetime.strptime(cleaned, fmt)
            return dt.replace(tzinfo=datetime.timezone.utc).timestamp()
        except ValueError:
            continue
    dt = datetime.datetime.fromisoformat(cleaned.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.timezone.utc)
    return dt.timestamp()


def stratified_sample(
    data: list[dict[str, Any]], sample_size: int, seed: int
) -> list[dict[str, Any]]:
    """
    Deterministically sample sample_size // 5 questions per category.

    Each category pool is sorted by question_id and shuffled with its own
    per-category RNG derived from `seed`, so smaller sample sizes (e.g. 25)
    are an exact prefix of larger sample sizes (e.g. 100).
    """
    if sample_size % len(CATEGORIES) != 0:
        raise ValueError(
            f"--sample ({sample_size}) must be divisible by {len(CATEGORIES)}"
        )
    per_cat = sample_size // len(CATEGORIES)

    by_cat: dict[str, list[dict[str, Any]]] = {c: [] for c in CATEGORIES}
    for item in data:
        cat = map_category(item)
        if cat in by_cat:
            by_cat[cat].append(item)

    rng = random.Random(seed)
    sampled: list[dict[str, Any]] = []
    for cat in CATEGORIES:
        pool = sorted(by_cat[cat], key=lambda x: str(x["question_id"]))
        if len(pool) < per_cat:
            raise ValueError(
                f"Category '{cat}' has only {len(pool)} items, requested {per_cat}"
            )
        rng.shuffle(pool)
        sampled.extend(pool[:per_cat])
    return sampled


def build_question_pairs(item: dict[str, Any]) -> list[dict[str, Any]]:
    """Pair consecutive user+assistant turns per session while preserving has_answer."""
    sessions = item["haystack_sessions"]
    session_ids = item["haystack_session_ids"]
    dates = item["haystack_dates"]

    pairs: list[dict[str, Any]] = []
    for s_idx, turns in enumerate(sessions):
        session_id = str(session_ids[s_idx])
        ts = parse_lme_date(dates[s_idx])
        pair_idx = 0
        i = 0
        while i < len(turns):
            t0 = turns[i]
            r0 = t0.get("role", "")
            c0 = t0.get("content", "")
            h0 = bool(t0.get("has_answer", False))

            if (
                r0 == "user"
                and i + 1 < len(turns)
                and turns[i + 1].get("role", "") == "assistant"
            ):
                t1 = turns[i + 1]
                c1 = t1.get("content", "")
                h1 = bool(t1.get("has_answer", False))
                clean_u, clean_a = clean_pair_for_storage(c0, c1)
                if clean_u and clean_a:
                    text = f"User: {clean_u}\nAI: {clean_a}"
                elif clean_u:
                    text = f"User: {clean_u}"
                elif clean_a:
                    text = f"AI: {clean_a}"
                else:
                    text = f"User: {c0}\nAI: {c1}"
                has_ans = h0 or h1
                i += 2
            else:
                if r0 == "user":
                    clean_u, _ = clean_pair_for_storage(c0, "")
                    text = f"User: {clean_u or c0}"
                else:
                    _, clean_a = clean_pair_for_storage("", c0)
                    text = f"AI: {clean_a or c0}"
                has_ans = h0
                i += 1

            pairs.append(
                {
                    "turn_id": f"s{s_idx}_{session_id}__p{pair_idx}",
                    "session_id": session_id,
                    "epoch_timestamp": ts,
                    "text": text,
                    "has_answer": has_ans,
                }
            )
            pair_idx += 1
    return pairs


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def open_emb_cache(cache_path: str) -> sqlite3.Connection:
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    conn = sqlite3.connect(cache_path)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS emb_cache ("
        "text_hash TEXT PRIMARY KEY, "
        "vec BLOB NOT NULL)"
    )
    conn.commit()
    return conn


def fetch_cached_vectors(
    conn: sqlite3.Connection, hashes: list[str]
) -> dict[str, np.ndarray]:
    cached: dict[str, np.ndarray] = {}
    chunk_size = 900
    for i in range(0, len(hashes), chunk_size):
        chunk = hashes[i : i + chunk_size]
        placeholders = ",".join("?" for _ in chunk)
        cur = conn.execute(
            f"SELECT text_hash, vec FROM emb_cache WHERE text_hash IN ({placeholders})",
            chunk,
        )
        for h, blob in cur.fetchall():
            cached[h] = np.frombuffer(blob, dtype=np.float32).copy()
    return cached


def preembed_unique_turns(
    conn: sqlite3.Connection,
    unique_texts_by_hash: dict[str, str],
    commit_every: int = 100,
    progress_every: int = 250,
    embed_fn: Callable[..., list[np.ndarray]] = embed_texts_onnx,
    batch_size: int = 32,
) -> dict[str, np.ndarray]:
    all_hashes = list(unique_texts_by_hash.keys())
    vectors = fetch_cached_vectors(conn, all_hashes)
    missing_hashes = [h for h in all_hashes if h not in vectors]

    print(
        f"Embedding cache status: {len(vectors)}/{len(all_hashes)} cached, "
        f"{len(missing_hashes)} to embed."
    )
    if not missing_hashes:
        return vectors

    # Sort missing turns by truncated embedding length for fast padding parity
    missing_hashes.sort(key=lambda h: len(unique_texts_by_hash[h][: MemoryEngine.MAX_EMBED_CHARS]))

    t0 = time.time()
    newly_embedded = 0

    for start in range(0, len(missing_hashes), batch_size):
        batch_hashes = missing_hashes[start : start + batch_size]
        batch_texts = [unique_texts_by_hash[h] for h in batch_hashes]
        batch_vecs = embed_fn(batch_texts, is_query=False)
        if len(batch_vecs) != len(batch_hashes):
            raise RuntimeError(
                f"Expected {len(batch_hashes)} embeddings, got {len(batch_vecs)}"
            )

        rows = []
        for h, vec in zip(batch_hashes, batch_vecs):
            arr = np.asarray(vec, dtype=np.float32)
            vectors[h] = arr
            rows.append((h, arr.tobytes()))

        conn.executemany(
            "INSERT OR REPLACE INTO emb_cache (text_hash, vec) VALUES (?, ?)", rows
        )
        newly_embedded += len(rows)
        if newly_embedded % commit_every < batch_size or start + batch_size >= len(
            missing_hashes
        ):
            conn.commit()

        if (
            newly_embedded % progress_every < batch_size
            or start + batch_size >= len(missing_hashes)
        ):
            elapsed = time.time() - t0
            rate = newly_embedded / max(elapsed, 1e-6)
            eta = (len(missing_hashes) - newly_embedded) / max(rate, 1e-6)
            print(
                f"  Embedded {newly_embedded}/{len(missing_hashes)} new turns "
                f"({rate:.2f} texts/s, elapsed {elapsed/60:.1f}m, ETA {eta/60:.1f}m)",
                flush=True,
            )

    conn.commit()
    return vectors


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    if f == c:
        return float(sorted_vals[f])
    return float(sorted_vals[f] + (k - f) * (sorted_vals[c] - sorted_vals[f]))


def summarize_answerable(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    latencies = [r["latency_ms"] for r in rows]
    top_sims = [r["top_cosine_sim"] for r in rows]
    turn_rows = [r for r in rows if r["gold_answer_turns"] > 0]
    return {
        "n": len(rows),
        "session_recall": float(statistics.mean(r["session_recall"] for r in rows)),
        "session_hit_any": float(statistics.mean(1.0 if r["session_hit_any"] else 0.0 for r in rows)),
        "session_hit_all": float(statistics.mean(1.0 if r["session_hit_all"] else 0.0 for r in rows)),
        "turn_has_answer_recall": (
            float(statistics.mean(r["turn_recall"] for r in turn_rows)) if turn_rows else 0.0
        ),
        "turn_has_answer_hit_any": (
            float(statistics.mean(1.0 if r["turn_hit_any"] else 0.0 for r in turn_rows))
            if turn_rows
            else 0.0
        ),
        "mean_packed_docs": float(statistics.mean(r["num_packed_docs"] for r in rows)),
        "mean_packed_tokens": float(statistics.mean(r["packed_tokens"] for r in rows)),
        "p50_latency_ms": percentile(latencies, 50.0),
        "p95_latency_ms": percentile(latencies, 95.0),
        "mean_top_cosine_sim": float(statistics.mean(top_sims)),
        "median_top_cosine_sim": float(statistics.median(top_sims)),
        "min_top_cosine_sim": float(min(top_sims)),
        "max_top_cosine_sim": float(max(top_sims)),
    }


def summarize_abstention(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    latencies = [r["latency_ms"] for r in rows]
    top_sims = [r["top_cosine_sim"] for r in rows]
    top_rfms = [r["top_rfm_score"] for r in rows]
    return {
        "n": len(rows),
        "injection_rate": float(statistics.mean(1.0 if r["injected"] else 0.0 for r in rows)),
        "mean_packed_docs": float(statistics.mean(r["num_packed_docs"] for r in rows)),
        "mean_packed_tokens": float(statistics.mean(r["packed_tokens"] for r in rows)),
        "p50_latency_ms": percentile(latencies, 50.0),
        "p95_latency_ms": percentile(latencies, 95.0),
        "mean_top_cosine_sim": float(statistics.mean(top_sims)),
        "median_top_cosine_sim": float(statistics.median(top_sims)),
        "min_top_cosine_sim": float(min(top_sims)),
        "max_top_cosine_sim": float(max(top_sims)),
        "mean_top_rfm_score": float(statistics.mean(top_rfms)),
        "median_top_rfm_score": float(statistics.median(top_rfms)),
        "min_top_rfm_score": float(min(top_rfms)),
        "max_top_rfm_score": float(max(top_rfms)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="LongMemEval_S Stage 1 Retrieval Benchmark")
    parser.add_argument("--data", default=DEFAULT_DATA_PATH, help="Path to longmemeval_s_cleaned.json")
    parser.add_argument("--sample", type=int, default=25, help="Stratified sample count (divisible by 5)")
    parser.add_argument("--budget", type=int, default=1500, help="Token budget passed to retrieve_packed_context")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic sampling")
    parser.add_argument(
        "--bench-dir",
        default=os.path.join(_SCRIPT_DIR, ".bench_cache"),
        help="Persistent cache and ChromaDB root (default: benchmarks/.bench_cache)",
    )
    parser.add_argument("--sim-threshold", type=float, default=None, help="Optional cosine similarity threshold to evaluate")
    parser.add_argument("--rebuild-cache", action="store_true", help="Wipe and rebuild the SQLite embedding cache")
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
        help="Cache tag override (e.g. gguf-q8-harrier) to isolate SQLite & domain seed caches",
    )
    parser.add_argument(
        "--query-instruction",
        default="",
        help="Optional query instruction override (pre-embeds queries only without touching doc cache)",
    )
    parser.add_argument("--max-ai-tokens", type=int, default=PACK_MAX_AI_TOKENS, help="Max AI tokens per packed turn")
    parser.add_argument("--out-suffix", default="", help="Optional output filename suffix")
    args = parser.parse_args()
    q_inst: str | None = args.query_instruction.strip() or None

    t_wall_start = time.time()
    print(f"Loading LongMemEval_S from {args.data} ...")
    with open(args.data, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    sampled = stratified_sample(dataset, args.sample, args.seed)
    print(f"Sampled {len(sampled)} questions ({args.sample // 5} per category, seed={args.seed}).")

    # Build turn-pairs and deduplicate texts across sampled questions
    question_pairs: dict[str, list[dict[str, Any]]] = {}
    unique_texts_by_hash: dict[str, str] = {}
    total_pairs = 0

    for item in sampled:
        qid = str(item["question_id"])
        pairs = build_question_pairs(item)
        question_pairs[qid] = pairs
        total_pairs += len(pairs)
        for p in pairs:
            h = sha256_text(p["text"])
            p["text_hash"] = h
            if h not in unique_texts_by_hash:
                unique_texts_by_hash[h] = p["text"]

    print(
        f"Total turn-pairs: {total_pairs} | Unique turn-pairs: {len(unique_texts_by_hash)}"
    )

    embed_tag = (
        args.embed_tag.strip()
        if args.embed_tag.strip()
        else (GGUF_EMBED_CACHE_TAG if args.embed_backend == "gguf" else ONNX_EMBED_CACHE_TAG)
    )
    cache_filename = f"longmemeval_emb_cache_{embed_tag}_{MemoryEngine.MAX_EMBED_CHARS}.sqlite"
    cache_path = os.path.join(args.bench_dir, cache_filename)
    if args.rebuild_cache and os.path.exists(cache_path):
        os.remove(cache_path)
    elif not args.rebuild_cache and not os.path.exists(cache_path):
        legacy_2200 = os.path.join(args.bench_dir, f"longmemeval_emb_cache_{embed_tag}_2200.sqlite")
        if os.path.exists(legacy_2200):
            cache_path = legacy_2200
            print(f"[Cache] Reusing cached embeddings: {os.path.basename(cache_path)}")

    restore_hook = None
    query_vecs: dict[str, np.ndarray] = {}
    conn = open_emb_cache(cache_path)
    try:
        if args.embed_backend == "gguf":
            sampled_questions = [str(it["question"]) for it in sampled]
            q_hashes = [
                cache_key_for_text(q, is_query=True, query_instruction=q_inst)
                for q in sampled_questions
            ]
            seed_cache_file = os.path.join(
                args.bench_dir, f"domain_seed_embeddings_cache_{embed_tag}.json"
            )
            cached_turns = fetch_cached_vectors(conn, list(unique_texts_by_hash.keys()))
            cached_q = fetch_cached_vectors(conn, list(dict.fromkeys(q_hashes)))
            need_server = (
                len(cached_turns) < len(unique_texts_by_hash)
                or len(cached_q) < len(set(q_hashes))
                or not os.path.exists(seed_cache_file)
            )
            if need_server:
                with LlamaEmbedServer(model_path=args.gguf_model, bench_dir=args.bench_dir) as embed_srv:
                    vectors = preembed_unique_turns(
                        conn,
                        unique_texts_by_hash,
                        embed_fn=lambda batch, is_query=False: embed_texts_gguf(
                            batch, is_query=is_query, batch_size=64, server=embed_srv
                        ),
                        batch_size=256,
                    )
                    query_vecs = precache_queries(
                        conn, sampled_questions, server=embed_srv, query_instruction=q_inst
                    )
                    restore_hook = install_gguf_embed_hook(
                        server=embed_srv,
                        mem_cache=query_vecs,
                        bench_dir=args.bench_dir,
                        embed_tag=embed_tag,
                    )
                # Rebind hook after server stop so evaluation reads strictly from mem_cache
                if restore_hook is not None:
                    restore_hook()
                restore_hook = install_gguf_embed_hook(
                    server=None,
                    mem_cache=query_vecs,
                    bench_dir=args.bench_dir,
                    embed_tag=embed_tag,
                )
            else:
                vectors = cached_turns
                query_vecs = cached_q
                restore_hook = install_gguf_embed_hook(
                    server=None,
                    mem_cache=query_vecs,
                    bench_dir=args.bench_dir,
                    embed_tag=embed_tag,
                )
        else:
            vectors = preembed_unique_turns(conn, unique_texts_by_hash)
    finally:
        conn.close()

    # Pre-classify domain once per unique vector (fast in-memory cosine against 4-bucket seeds)
    print("Classifying domain tags for unique turns ...")
    domain_by_hash: dict[str, str] = {
        h: classify_domain_from_vector(vec) for h, vec in vectors.items()
    }

    # Preload tokenizers/embedder once before timing queries
    chroma_root = os.path.join(args.bench_dir, "longmemeval_chroma")
    os.makedirs(chroma_root, exist_ok=True)
    warmup_dir = os.path.join(chroma_root, "_warmup")
    shutil.rmtree(warmup_dir, ignore_errors=True)
    with contextlib.redirect_stdout(io.StringIO()):
        warm_mem = MemoryEngine(db_path=warmup_dir)
        warm_mem.count_tokens("warmup tokenizer")
        if args.embed_backend == "onnx":
            embed_texts_onnx(["warmup query"], is_query=True)
    shutil.rmtree(warmup_dir, ignore_errors=True)

    # Evaluate each sampled question in an isolated ChromaDB instance
    per_question_results: list[dict[str, Any]] = []
    print(f"Evaluating {len(sampled)} questions (token_budget={args.budget}) ...")

    for idx, item in enumerate(sampled, start=1):
        qid = str(item["question_id"])
        cat = map_category(item)
        pairs = question_pairs[qid]
        q_ts = parse_lme_date(item["question_date"])
        answer_sessions = [str(s) for s in item.get("answer_session_ids", [])]
        answer_session_set = set(answer_sessions)
        gold_answer_turn_ids = {p["turn_id"] for p in pairs if p["has_answer"]}

        q_chroma_dir = os.path.join(chroma_root, qid)
        shutil.rmtree(q_chroma_dir, ignore_errors=True)

        try:
            with contextlib.redirect_stdout(io.StringIO()):
                mem = MemoryEngine(db_path=q_chroma_dir)

            if mem.collection is None:
                raise RuntimeError(f"ChromaDB collection failed to initialize at {q_chroma_dir}")

            # Batch insert into ChromaDB (chunks of 500 to stay well under SQLite parameter limits)
            batch_sz = 500
            for b in range(0, len(pairs), batch_sz):
                chunk = pairs[b : b + batch_sz]
                metadatas_batch: list[Metadata] = [
                    {
                        "type": "conversation_pair",
                        "epoch_timestamp": float(p["epoch_timestamp"]),
                        "thread_id": str(p["session_id"]),
                        "domain": domain_by_hash[p["text_hash"]],
                        "session_id": str(p["session_id"]),
                        "turn_id": str(p["turn_id"]),
                        "has_answer": bool(p["has_answer"]),
                    }
                    for p in chunk
                ]
                mem.collection.add(
                    ids=[str(p["turn_id"]) for p in chunk],
                    documents=[str(p["text"]) for p in chunk],
                    embeddings=[vectors[p["text_hash"]].tolist() for p in chunk],
                    metadatas=metadatas_batch,
                )

            t_q0 = time.perf_counter()
            with contextlib.redirect_stdout(io.StringIO()):
                _, packed_tokens = mem.retrieve_packed_context(
                    item["question"],
                    db_conn=None,
                    token_budget=args.budget,
                    now_ts=q_ts,
                    pack_max_ai_tokens=args.max_ai_tokens,
                    query_instruction=q_inst,
                )
            latency_ms = (time.perf_counter() - t_q0) * 1000.0
        finally:
            shutil.rmtree(q_chroma_dir, ignore_errors=True)

        docs = mem.last_packed_docs
        retrieved_sessions = {
            str(d["meta"]["session_id"])
            for d in docs
            if d.get("meta", {}).get("session_id")
        }
        retrieved_answer_turn_ids = {
            str(d["meta"]["turn_id"])
            for d in docs
            if d.get("meta", {}).get("has_answer") and d.get("meta", {}).get("turn_id")
        }

        top_cos = max((float(d.get("score", 0.0)) for d in docs), default=0.0)
        top_rfm = max((float(d.get("rfm_score", 0.0)) for d in docs), default=0.0)

        if cat == "abstention":
            sess_recall = None
            sess_hit_any = None
            sess_hit_all = None
            turn_recall = None
            turn_hit_any = None
        else:
            if answer_session_set:
                sess_hits = len(retrieved_sessions & answer_session_set)
                sess_recall = sess_hits / len(answer_session_set)
                sess_hit_any = sess_hits > 0
                sess_hit_all = sess_hits == len(answer_session_set)
            else:
                sess_recall = 0.0
                sess_hit_any = False
                sess_hit_all = False

            if gold_answer_turn_ids:
                t_hits = len(retrieved_answer_turn_ids & gold_answer_turn_ids)
                turn_recall = t_hits / len(gold_answer_turn_ids)
                turn_hit_any = t_hits > 0
            else:
                turn_recall = 0.0
                turn_hit_any = False

        packed_doc_summaries = [
            {
                "turn_id": d.get("meta", {}).get("turn_id"),
                "session_id": d.get("meta", {}).get("session_id"),
                "has_answer": bool(d.get("meta", {}).get("has_answer", False)),
                "score": float(d.get("score", 0.0)),
                "rfm_score": float(d.get("rfm_score", 0.0)),
            }
            for d in docs
        ]

        per_question_results.append(
            {
                "question_id": qid,
                "category": cat,
                "question_type": item.get("question_type"),
                "num_pairs": len(pairs),
                "answer_session_ids": answer_sessions,
                "gold_answer_turns": len(gold_answer_turn_ids),
                "retrieved_sessions": sorted(retrieved_sessions),
                "retrieved_answer_turns": sorted(retrieved_answer_turn_ids),
                "session_recall": sess_recall,
                "session_hit_any": sess_hit_any,
                "session_hit_all": sess_hit_all,
                "turn_recall": turn_recall,
                "turn_hit_any": turn_hit_any,
                "injected": len(docs) > 0,
                "num_packed_docs": len(docs),
                "packed_tokens": int(packed_tokens),
                "latency_ms": round(latency_ms, 2),
                "top_cosine_sim": round(top_cos, 6),
                "top_rfm_score": round(top_rfm, 6),
                "packed_docs": packed_doc_summaries,
            }
        )

        if idx % 5 == 0 or idx == len(sampled):
            print(f"  Progress: {idx}/{len(sampled)} questions evaluated", flush=True)

    if restore_hook is not None:
        restore_hook()

    # Aggregate summaries
    answerable_rows = [r for r in per_question_results if r["category"] != "abstention"]
    abstention_rows = [r for r in per_question_results if r["category"] == "abstention"]

    summary_by_category: dict[str, Any] = {}
    for cat in ANSWERABLE_CATEGORIES:
        cat_rows = [r for r in per_question_results if r["category"] == cat]
        summary_by_category[cat] = summarize_answerable(cat_rows)
    summary_by_category["abstention"] = summarize_abstention(abstention_rows)
    overall_answerable = summarize_answerable(answerable_rows)

    # Threshold sweep diagnostic (using packed_docs scores)
    thresholds = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
    if args.sim_threshold is not None and args.sim_threshold not in thresholds:
        thresholds = sorted(thresholds + [args.sim_threshold])

    threshold_sweep = []
    for thr in thresholds:
        abs_inj = sum(
            1 for r in abstention_rows if r["top_cosine_sim"] >= thr
        ) / max(1, len(abstention_rows))
        ans_hit_any_kept = 0
        for r in answerable_rows:
            ans_set = set(r["answer_session_ids"])
            kept_sess = {
                str(d["session_id"])
                for d in r["packed_docs"]
                if d["score"] >= thr and d["session_id"]
            }
            if kept_sess & ans_set:
                ans_hit_any_kept += 1
        threshold_sweep.append(
            {
                "threshold": thr,
                "abstention_injection_rate": abs_inj,
                "answerable_session_hit_any": ans_hit_any_kept / max(1, len(answerable_rows)),
            }
        )

    total_wall_s = time.time() - t_wall_start
    report = {
        "benchmark": "LongMemEval_S_Stage1",
        "config": {
            "data": args.data,
            "sample": args.sample,
            "budget": args.budget,
            "seed": args.seed,
            "bench_dir": args.bench_dir,
            "sim_threshold": args.sim_threshold,
            "embed_backend": args.embed_backend,
            "gguf_model": args.gguf_model if args.embed_backend == "gguf" else None,
            "embed_cache_tag": embed_tag,
            "max_embed_chars": MemoryEngine.MAX_EMBED_CHARS,
            "pack_max_ai_tokens": args.max_ai_tokens,
            "pack_max_per_session": PACK_MAX_PER_SESSION,
            "min_vector_cosine_sim": MIN_VECTOR_COSINE_SIM,
            "query_instruction": q_inst,
            "total_pairs": total_pairs,
            "unique_pairs": len(unique_texts_by_hash),
            "wall_time_sec": round(total_wall_s, 2),
        },
        "overall_answerable": overall_answerable,
        "by_category": summary_by_category,
        "threshold_sweep": threshold_sweep,
        "per_question": per_question_results,
    }

    suffix = "_gguf" if args.embed_backend == "gguf" else ""
    out_path = os.path.join(_SCRIPT_DIR, f"results_longmemeval_s{args.sample}{suffix}{args.out_suffix}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Print crisp category-sliced tables
    print("\n" + "=" * 116)
    print(f"LongMemEval_S Stage 1 (Zero LLM) — Sample={args.sample}, Budget={args.budget}, Seed={args.seed}")
    print("=" * 116)
    header = (
        f"{'Category':<24} {'N':>3} {'SessRec':>8} {'Hit@Any':>8} {'Hit@All':>8} "
        f"{'TurnRec':>8} {'TurnAny':>8} {'Docs':>5} {'Tok':>6} {'p50ms':>7} {'p95ms':>7} {'TopSim':>7}"
    )
    print(header)
    print("-" * 116)

    def _fmt_row(name: str, s: dict[str, Any]) -> str:
        return (
            f"{name:<24} {s['n']:>3} "
            f"{s['session_recall']*100:>7.1f}% "
            f"{s['session_hit_any']*100:>7.1f}% "
            f"{s['session_hit_all']*100:>7.1f}% "
            f"{s['turn_has_answer_recall']*100:>7.1f}% "
            f"{s['turn_has_answer_hit_any']*100:>7.1f}% "
            f"{s['mean_packed_docs']:>5.1f} "
            f"{s['mean_packed_tokens']:>6.0f} "
            f"{s['p50_latency_ms']:>7.1f} "
            f"{s['p95_latency_ms']:>7.1f} "
            f"{s['mean_top_cosine_sim']:>7.3f}"
        )

    print(_fmt_row("OVERALL (Answerable)", overall_answerable))
    print("-" * 108)
    for cat in ANSWERABLE_CATEGORIES:
        print(_fmt_row(cat, summary_by_category[cat]))

    abs_s = summary_by_category["abstention"]
    print("-" * 108)
    print(
        f"ABSTENTION (n={abs_s['n']}): "
        f"InjectionRate={abs_s['injection_rate']*100:.1f}% | "
        f"MeanTok={abs_s['mean_packed_tokens']:.0f} | "
        f"p50={abs_s['p50_latency_ms']:.1f}ms p95={abs_s['p95_latency_ms']:.1f}ms"
    )
    print(
        f"  TopCosineSim: mean={abs_s['mean_top_cosine_sim']:.3f}, "
        f"median={abs_s['median_top_cosine_sim']:.3f}, "
        f"min={abs_s['min_top_cosine_sim']:.3f}, "
        f"max={abs_s['max_top_cosine_sim']:.3f}  "
        f"(vs Answerable mean={overall_answerable['mean_top_cosine_sim']:.3f}, "
        f"median={overall_answerable['median_top_cosine_sim']:.3f}, "
        f"min={overall_answerable['min_top_cosine_sim']:.3f})"
    )
    print(
        f"  TopRFMScore:  mean={abs_s['mean_top_rfm_score']:.3f}, "
        f"median={abs_s['median_top_rfm_score']:.3f}, "
        f"min={abs_s['min_top_rfm_score']:.3f}, "
        f"max={abs_s['max_top_rfm_score']:.3f}"
    )

    print("\nCosine Threshold Diagnostic (from packed docs):")
    for row in threshold_sweep:
        print(
            f"  thr>={row['threshold']:.2f}: "
            f"Abstention Inj={row['abstention_injection_rate']*100:5.1f}% | "
            f"Answerable Sess Hit@Any={row['answerable_session_hit_any']*100:5.1f}%"
        )

    print(f"\nSaved JSON report to: {out_path}")
    print(f"Total wall time: {total_wall_s/60.0:.2f} min ({total_wall_s:.1f}s)")


if __name__ == "__main__":
    main()
