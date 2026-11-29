#!/usr/bin/env python3
"""
Vulkan llama-server GPU Embedding Backend & ONNX vs GGUF Parity Check.

Provides:
- LlamaEmbedServer: lifecycle manager for official llama.cpp Vulkan build
  (llama-b12651) on AMD RX 6700 XT (--embedding --pooling last --embd-normalize 2
  -ngl 99 -np 64 -kvu -c 32768 -b 4096 -ub 2048 -fa on --cache-ram 0 --port 8081).
- embed_texts_gguf: exact-parity tokenization (HF Qwen3 tokenizer -> [:511] +
  [151643] <|endoftext|>) batched (64 texts / up to 16384 tokens per request)
  to /v1/embeddings.
- install_gguf_embed_hook: monkey-patches memory_engine.embed_texts_onnx and
  domain seed cache in-process (zero edits to backend/) so MemoryEngine and
  DocRAGEngine embed with gguf-q8-qwen3, or serve pre-cached vectors when
  llama-server has already been stopped before Stage 2 KoboldCpp launch.
- CLI: runs a 20-chunk + 20-query parity check plus a 128-text sustained
  throughput benchmark comparing CPU ONNX (onnx-int8-qwen3) against Vulkan
  llama-server (gguf-q8-qwen3).
"""

from __future__ import annotations

import argparse
import atexit
import hashlib
import json
import os
import random
import sqlite3
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
_OSIA_ROOT = _SCRIPT_DIR.parent
_BACKEND_DIR = _OSIA_ROOT / "backend"
if str(_OSIA_ROOT) not in sys.path:
    sys.path.insert(0, str(_OSIA_ROOT))
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

import memory_engine  # noqa: E402
from memory_engine import (  # noqa: E402
    DOMAINS,
    MemoryEngine,
    QWEN3_QUERY_INSTRUCTION,
    QWEN3_QUERY_PREFIX,
)

QWEN3_TOKENIZER_REPO = "onnx-community/Qwen3-Embedding-0.6B-ONNX"
QWEN3_TOKENIZER_FILE = "tokenizer.json"

GGUF_EMBED_CACHE_TAG = "gguf-q8-qwen3"

OFFICIAL_VULKAN_DIR = str(_SCRIPT_DIR / "llama_vulkan" / "llama-b12651")
TMP_VULKAN_DIR = "/tmp/osia_bench/llama_vulkan/llama-b12651"
OLLAMA_VULKAN_DIR = "/usr/local/lib/ollama/vulkan"
OLLAMA_LIB_DIR = "/usr/local/lib/ollama"

DEFAULT_GGUF_MODEL = str(_OSIA_ROOT / "koboldcpp" / "Qwen3-Embedding-0.6B-Q8_0.gguf")
DEFAULT_LLAMA_PORT = 8081
QWEN3_EOS_TOKEN_ID = 151643
MAX_SEQ_TOKENS = 512

_TOKENIZER_CACHE: Any = None
_ACTIVE_SERVER: LlamaEmbedServer | None = None
_ORIG_EMBED_TEXTS_ONNX = memory_engine.embed_texts_onnx
_ORIG_GET_DOMAIN_SEED_EMBEDDINGS = memory_engine._get_domain_seed_embeddings


def resolve_llama_server_binary() -> tuple[str, str, list[str]]:
    """Return (server_bin, cwd_dir, ld_library_dirs) preferring official llama-b12651 Vulkan."""
    for v_dir in (OFFICIAL_VULKAN_DIR, TMP_VULKAN_DIR):
        cand = os.path.join(v_dir, "llama-server")
        if os.path.exists(cand):
            return cand, v_dir, [v_dir]
    ollama_bin = os.path.join(OLLAMA_LIB_DIR, "llama-server")
    if os.path.exists(ollama_bin):
        return ollama_bin, OLLAMA_VULKAN_DIR, [OLLAMA_VULKAN_DIR, OLLAMA_LIB_DIR]
    raise FileNotFoundError(
        f"No llama-server binary found in {OFFICIAL_VULKAN_DIR}, {TMP_VULKAN_DIR}, or {OLLAMA_LIB_DIR}"
    )


def _get_qwen3_tokenizer() -> Any:
    """Load the HF Qwen3 tokenizer locally without creating an ONNX session."""
    global _TOKENIZER_CACHE
    if _TOKENIZER_CACHE is not None:
        return _TOKENIZER_CACHE

    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    try:
        tok_path = hf_hub_download(
            repo_id=QWEN3_TOKENIZER_REPO,
            filename=QWEN3_TOKENIZER_FILE,
            local_files_only=True,
        )
    except Exception:
        tok_path = hf_hub_download(
            repo_id=QWEN3_TOKENIZER_REPO,
            filename=QWEN3_TOKENIZER_FILE,
        )
    _TOKENIZER_CACHE = Tokenizer.from_file(tok_path)
    return _TOKENIZER_CACHE


def format_embed_input(
    text: str,
    is_query: bool,
    query_instruction: str | None = None,
) -> str:
    if is_query:
        prefix = (
            f"Instruct: {query_instruction}\nQuery: "
            if query_instruction
            else QWEN3_QUERY_PREFIX
        )
    else:
        prefix = ""
    return prefix + (text[: MemoryEngine.MAX_EMBED_CHARS] if text else "")


def cache_key_for_text(
    text: str,
    is_query: bool,
    query_instruction: str | None = None,
) -> str:
    if is_query:
        effective_inst = query_instruction or QWEN3_QUERY_INSTRUCTION
        tag = f"QUERY[{effective_inst}]::"
    else:
        tag = ""
    payload = tag + (text[: MemoryEngine.MAX_EMBED_CHARS] if text else "")
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def encode_qwen3_token_ids(formatted_text: str) -> list[int]:
    """Encode identically to memory_engine._OnnxQwenEmbedder: [:511] + [151643]."""
    tok = _get_qwen3_tokenizer()
    ids = tok.encode(formatted_text, add_special_tokens=False).ids[: MAX_SEQ_TOKENS - 1]
    return list(ids) + [QWEN3_EOS_TOKEN_ID]


def _l2_normalize(vec: Iterable[float]) -> np.ndarray:
    arr = np.asarray(list(vec), dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        arr = arr / norm
    return arr


class LlamaEmbedServer:
    """Manages Vulkan llama-server for high-throughput batched Qwen3-Embedding-0.6B-Q8_0 inference."""

    def __init__(
        self,
        model_path: str = DEFAULT_GGUF_MODEL,
        port: int = DEFAULT_LLAMA_PORT,
        parallel_slots: int = 64,
        ctx_size: int = 32768,
        batch_size: int = 4096,
        ubatch_size: int = 2048,
        max_req_tokens: int = 16384,
        ngl: int = 99,
        bench_dir: str = "/tmp/osia_bench",
    ) -> None:
        self.model_path = os.path.abspath(model_path)
        self.port = int(port)
        self.parallel_slots = int(parallel_slots)
        self.ctx_size = int(ctx_size)
        self.batch_size = int(batch_size)
        self.ubatch_size = int(ubatch_size)
        self.max_req_tokens = int(max_req_tokens)
        self.ngl = int(ngl)
        self.bench_dir = bench_dir
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.proc: subprocess.Popen[str] | None = None
        self._log_fh: Any = None
        self._atexit_registered = False
        self.server_bin: str = ""

    def is_running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self, timeout_s: float = 45.0) -> LlamaEmbedServer:
        global _ACTIVE_SERVER
        if self.is_running():
            _ACTIVE_SERVER = self
            return self

        server_bin, cwd_dir, ld_dirs = resolve_llama_server_binary()
        self.server_bin = server_bin
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"GGUF embedding model not found at {self.model_path}")

        os.makedirs(self.bench_dir, exist_ok=True)
        log_path = os.path.join(self.bench_dir, f"llama_embed_server_{self.port}.log")
        self._log_fh = open(log_path, "w", encoding="utf-8")

        env = os.environ.copy()
        ld_paths = list(ld_dirs)
        existing_ld = env.get("LD_LIBRARY_PATH", "")
        if existing_ld:
            ld_paths.append(existing_ld)
        env["LD_LIBRARY_PATH"] = ":".join(ld_paths)

        cmd = [
            server_bin,
            "-m",
            self.model_path,
            "--embedding",
            "--pooling",
            "last",
            "--embd-normalize",
            "2",
            "-ngl",
            str(self.ngl),
            "-np",
            str(self.parallel_slots),
            "-kvu",
            "-c",
            str(self.ctx_size),
            "-b",
            str(self.batch_size),
            "-ub",
            str(self.ubatch_size),
            "-fa",
            "on",
            "--cache-ram",
            "0",
            "--port",
            str(self.port),
        ]
        self.proc = subprocess.Popen(
            cmd,
            cwd=cwd_dir,
            env=env,
            stdout=self._log_fh,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if not self._atexit_registered:
            atexit.register(self.stop)
            self._atexit_registered = True

        deadline = time.time() + timeout_s
        last_err: Exception | None = None
        while time.time() < deadline:
            if self.proc.poll() is not None:
                self._close_log()
                with open(log_path, "r", encoding="utf-8", errors="replace") as lf:
                    tail = lf.read()[-2000:]
                raise RuntimeError(
                    f"llama-server exited prematurely (code={self.proc.returncode}):\n{tail}"
                )
            try:
                with urllib.request.urlopen(f"{self.base_url}/health", timeout=1.0) as resp:
                    if resp.status == 200:
                        _ACTIVE_SERVER = self
                        return self
            except Exception as e:
                last_err = e
                time.sleep(0.2)

        self.stop()
        raise TimeoutError(
            f"llama-server failed health check on port {self.port} within {timeout_s}s: {last_err}"
        )

    def _close_log(self) -> None:
        if self._log_fh is not None:
            try:
                self._log_fh.close()
            except Exception:
                pass
            self._log_fh = None

    def stop(self) -> None:
        global _ACTIVE_SERVER
        if self.proc is not None:
            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=8.0)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=4.0)
            self.proc = None
        self._close_log()
        if _ACTIVE_SERVER is self:
            _ACTIVE_SERVER = None

    def __enter__(self) -> LlamaEmbedServer:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

    def _post_embeddings(self, inputs: list[Any], timeout_s: float = 180.0) -> list[np.ndarray]:
        payload = json.dumps({"input": inputs}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/v1/embeddings",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        items = sorted(body["data"], key=lambda d: int(d["index"]))
        return [_l2_normalize(item["embedding"]) for item in items]

    def embed_token_batches(
        self,
        token_lists: list[list[int]],
        batch_size: int = 64,
    ) -> list[np.ndarray]:
        """
        Embed pre-tokenized ID lists across the 64 unified KV slots.
        Packs up to `batch_size` (default 64) items and `<= max_req_tokens` (16384)
        tokens per /v1/embeddings HTTP call.
        """
        if not token_lists:
            return []

        dedup_keys: list[tuple[int, ...]] = []
        seen: set[tuple[int, ...]] = set()
        for toks in token_lists:
            k = tuple(toks)
            if k not in seen:
                seen.add(k)
                dedup_keys.append(k)

        dedup_sorted = sorted(dedup_keys, key=len)
        vec_by_key: dict[tuple[int, ...], np.ndarray] = {}

        cur_batch: list[list[int]] = []
        cur_keys: list[tuple[int, ...]] = []
        cur_toks = 0
        max_items = max(1, min(int(batch_size), self.parallel_slots))

        def _flush() -> None:
            nonlocal cur_batch, cur_keys, cur_toks
            if not cur_batch:
                return
            vecs = self._post_embeddings(cur_batch)
            for k, v in zip(cur_keys, vecs):
                vec_by_key[k] = v
            cur_batch = []
            cur_keys = []
            cur_toks = 0

        for k in dedup_sorted:
            t_len = max(1, len(k))
            if cur_batch and (
                len(cur_batch) >= max_items or cur_toks + t_len > self.max_req_tokens
            ):
                _flush()
            cur_batch.append(list(k))
            cur_keys.append(k)
            cur_toks += t_len
        _flush()

        return [vec_by_key[tuple(toks)] for toks in token_lists]

    def embed_raw_strings(
        self,
        strings: list[str],
        batch_size: int = 64,
    ) -> list[np.ndarray]:
        """Embed raw strings via /v1/embeddings (for parity comparison only)."""
        if not strings:
            return []
        out: list[np.ndarray] = []
        step = max(1, min(int(batch_size), self.parallel_slots))
        for i in range(0, len(strings), step):
            out.extend(self._post_embeddings(strings[i : i + step]))
        return out


def embed_texts_gguf(
    texts: list[str],
    is_query: bool = False,
    batch_size: int = 64,
    server: LlamaEmbedServer | None = None,
    query_instruction: str | None = None,
) -> list[np.ndarray]:
    """Embed texts using exact HF Qwen3 tokenization + Vulkan llama-server."""
    if not texts:
        return []
    srv = server or _ACTIVE_SERVER
    if srv is None or not srv.is_running():
        raise RuntimeError(
            "LlamaEmbedServer is not running; start LlamaEmbedServer before calling embed_texts_gguf."
        )
    formatted = [format_embed_input(t, is_query=is_query, query_instruction=query_instruction) for t in texts]
    unique_fmt = list(dict.fromkeys(formatted))
    tok_lists = [encode_qwen3_token_ids(t) for t in unique_fmt]
    vecs = srv.embed_token_batches(tok_lists, batch_size=batch_size)
    emb_map = dict(zip(unique_fmt, vecs))
    return [emb_map[t] for t in formatted]


def _load_or_build_gguf_domain_seeds(
    bench_dir: str,
    server: LlamaEmbedServer | None,
    embed_tag: str = GGUF_EMBED_CACHE_TAG,
) -> dict[str, list[np.ndarray]]:
    """Build or load GGUF domain seed vectors in bench_dir (never touching backend/)."""
    seeds_path = _BACKEND_DIR / "domain_seeds.json"
    with open(seeds_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    seeds = {d: raw[d] for d in DOMAINS if isinstance(raw.get(d), list)}
    seeds_hash = hashlib.md5(
        json.dumps({"seeds": seeds, "instruction": QWEN3_QUERY_INSTRUCTION}, sort_keys=True).encode("utf-8")
    ).hexdigest()

    os.makedirs(bench_dir, exist_ok=True)
    cache_path = os.path.join(bench_dir, f"domain_seed_embeddings_cache_{embed_tag}.json")
    if os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                cached = json.load(f)
            if cached.get("hash") == seeds_hash and cached.get("backend") == embed_tag:
                return {
                    d: [np.asarray(v, dtype=np.float32) for v in vecs]
                    for d, vecs in cached.get("embeddings", {}).items()
                    if d in DOMAINS
                }
        except Exception:
            pass

    if server is None or not server.is_running():
        raise RuntimeError(
            f"Missing GGUF domain seed cache at {cache_path} while LlamaEmbedServer is stopped."
        )

    seed_embs: dict[str, list[np.ndarray]] = {}
    for d, phrases in seeds.items():
        seed_embs[d] = embed_texts_gguf(phrases, is_query=True, batch_size=64, server=server) if phrases else []

    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "hash": seeds_hash,
                "backend": embed_tag,
                "embeddings": {d: [v.tolist() for v in vecs] for d, vecs in seed_embs.items()},
            },
            f,
        )
    return seed_embs


def install_gguf_embed_hook(
    server: LlamaEmbedServer | None = None,
    cache_conn: sqlite3.Connection | None = None,
    mem_cache: dict[str, np.ndarray] | None = None,
    bench_dir: str = "/tmp/osia_bench",
    embed_tag: str = GGUF_EMBED_CACHE_TAG,
) -> Callable[[], None]:
    """
    Monkey-patch memory_engine.embed_texts_onnx + domain seeds in-process to use GGUF embeddings.
    Overrides MemoryEngine._embed_batch's micro_batch=16 cap with batch_size=64.
    Returns a restore() callback.
    """
    seed_embs = _load_or_build_gguf_domain_seeds(
        bench_dir=bench_dir, server=server, embed_tag=embed_tag
    )
    in_mem = mem_cache if mem_cache is not None else {}

    def _gguf_or_cached_embed(
        texts: list[str],
        is_query: bool = False,
        batch_size: int = 64,
        query_instruction: str | None = None,
    ) -> list[np.ndarray]:
        if not texts:
            return []
        keys = [cache_key_for_text(t, is_query=is_query, query_instruction=query_instruction) for t in texts]
        out: dict[str, np.ndarray] = {}
        missing_idx: list[int] = []

        for idx, k in enumerate(keys):
            if k in in_mem:
                out[k] = in_mem[k]
            else:
                missing_idx.append(idx)

        if missing_idx and cache_conn is not None:
            missing_keys = list(dict.fromkeys(keys[i] for i in missing_idx))
            for i in range(0, len(missing_keys), 900):
                chunk_k = missing_keys[i : i + 900]
                ph = ",".join("?" for _ in chunk_k)
                cur = cache_conn.execute(
                    f"SELECT text_hash, vec FROM emb_cache WHERE text_hash IN ({ph})",
                    chunk_k,
                )
                for h, blob in cur.fetchall():
                    arr = np.frombuffer(blob, dtype=np.float32).copy()
                    in_mem[h] = arr
                    out[h] = arr
            missing_idx = [i for i in missing_idx if keys[i] not in out]

        if missing_idx:
            srv = server or _ACTIVE_SERVER
            if srv is None or not srv.is_running():
                sample_t = texts[missing_idx[0]][:80]
                raise RuntimeError(
                    f"GGUF embedding cache miss ({len(missing_idx)} texts, e.g. {sample_t!r}) "
                    "while LlamaEmbedServer is stopped."
                )
            miss_texts = [texts[i] for i in missing_idx]
            miss_vecs = embed_texts_gguf(
                miss_texts,
                is_query=is_query,
                batch_size=max(batch_size, 64),
                server=srv,
                query_instruction=query_instruction,
            )
            rows: list[tuple[str, bytes]] = []
            for idx, vec in zip(missing_idx, miss_vecs):
                k = keys[idx]
                in_mem[k] = vec
                out[k] = vec
                rows.append((k, vec.astype(np.float32).tobytes()))
            if cache_conn is not None and rows:
                cache_conn.executemany(
                    "INSERT OR REPLACE INTO emb_cache (text_hash, vec) VALUES (?, ?)", rows
                )
                cache_conn.commit()

        return [out[k] for k in keys]

    memory_engine.embed_texts_onnx = _gguf_or_cached_embed  # type: ignore[assignment]
    setattr(memory_engine, "_DOMAIN_SEED_CACHE", seed_embs)
    memory_engine._get_domain_seed_embeddings = lambda: seed_embs  # type: ignore[assignment]

    def _restore() -> None:
        memory_engine.embed_texts_onnx = _ORIG_EMBED_TEXTS_ONNX
        memory_engine._get_domain_seed_embeddings = _ORIG_GET_DOMAIN_SEED_EMBEDDINGS
        memory_engine._DOMAIN_SEED_CACHE = None

    return _restore


def precache_queries(
    conn: sqlite3.Connection,
    queries: list[str],
    server: LlamaEmbedServer,
    batch_size: int = 64,
    query_instruction: str | None = None,
) -> dict[str, np.ndarray]:
    """Pre-embed and cache all unique is_query=True question strings before stopping llama-server."""
    unique_q_by_key: dict[str, str] = {}
    for q in queries:
        k = cache_key_for_text(q, is_query=True, query_instruction=query_instruction)
        if k not in unique_q_by_key:
            unique_q_by_key[k] = q

    all_keys = list(unique_q_by_key.keys())
    cached: dict[str, np.ndarray] = {}
    for i in range(0, len(all_keys), 900):
        chunk_k = all_keys[i : i + 900]
        ph = ",".join("?" for _ in chunk_k)
        cur = conn.execute(
            f"SELECT text_hash, vec FROM emb_cache WHERE text_hash IN ({ph})",
            chunk_k,
        )
        for h, blob in cur.fetchall():
            cached[h] = np.frombuffer(blob, dtype=np.float32).copy()

    missing_keys = [k for k in all_keys if k not in cached]
    if missing_keys:
        missing_texts = [unique_q_by_key[k] for k in missing_keys]
        vecs = embed_texts_gguf(
            missing_texts,
            is_query=True,
            batch_size=batch_size,
            server=server,
            query_instruction=query_instruction,
        )
        rows = []
        for k, v in zip(missing_keys, vecs):
            arr = np.asarray(v, dtype=np.float32)
            cached[k] = arr
            rows.append((k, arr.tobytes()))
        conn.executemany("INSERT OR REPLACE INTO emb_cache (text_hash, vec) VALUES (?, ?)", rows)
        conn.commit()
    return cached


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a0 = a - np.mean(a)
    b0 = b - np.mean(b)
    denom = float(np.linalg.norm(a0) * np.linalg.norm(b0))
    return float(np.dot(a0, b0) / denom) if denom > 0.0 else 0.0


def _rankdata(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(x), dtype=np.float64)
    return ranks


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    return _pearson(_rankdata(a), _rankdata(b))


def _cos_stats(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    sims = np.sum(a * b, axis=1)
    return {
        "mean": round(float(np.mean(sims)), 6),
        "median": round(float(np.median(sims)), 6),
        "min": round(float(np.min(sims)), 6),
        "max": round(float(np.max(sims)), 6),
        "std": round(float(np.std(sims)), 6),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="ONNX INT8 vs Vulkan llama-server GGUF Parity & Throughput Check")
    parser.add_argument(
        "--data",
        default=str(_SCRIPT_DIR / "LongMemEval" / "data" / "longmemeval_s_cleaned.json"),
        help="Path to longmemeval_s_cleaned.json",
    )
    parser.add_argument("--sample-count", type=int, default=20, help="Number of chunks & queries for ONNX parity check")
    parser.add_argument("--throughput-count", type=int, default=128, help="Number of queries & chunks for GPU throughput test")
    parser.add_argument("--model", default=DEFAULT_GGUF_MODEL, help="Path to Qwen3-Embedding-0.6B-Q8_0.gguf")
    parser.add_argument("--port", type=int, default=DEFAULT_LLAMA_PORT, help="llama-server port")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--out",
        default=str(_SCRIPT_DIR / "results_embedding_parity.json"),
        help="Output JSON report path",
    )
    args = parser.parse_args()

    from benchmarks.bench_longmemeval import build_question_pairs

    with open(args.data, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    rng = random.Random(args.seed)
    items = list(dataset)
    rng.shuffle(items)

    chunks: list[str] = []
    queries: list[str] = []
    bench_chunks: list[str] = []
    bench_queries: list[str] = []

    for item in items:
        q = str(item.get("question", "")).strip()
        pairs = build_question_pairs(item)
        non_empty = [p["text"] for p in pairs if p.get("text", "").strip()]
        if q and non_empty:
            if len(chunks) < args.sample_count:
                queries.append(q)
                chunks.append(non_empty[len(non_empty) // 2])
            if len(bench_queries) < args.throughput_count:
                bench_queries.append(q)
            for p_txt in non_empty:
                if len(bench_chunks) < args.throughput_count:
                    bench_chunks.append(p_txt)
        if len(chunks) >= args.sample_count and len(bench_queries) >= args.throughput_count and len(bench_chunks) >= args.throughput_count:
            break

    n = len(chunks)
    print(f"Sampled {n} turn-pair chunks & {n} queries for ONNX parity; {len(bench_chunks)} chunks & {len(bench_queries)} queries for GPU throughput.")

    # Warmup ONNX once before timing
    _ORIG_EMBED_TEXTS_ONNX(["warmup text"], is_query=False)
    _get_qwen3_tokenizer()

    t0 = time.perf_counter()
    onnx_chunks = np.asarray(_ORIG_EMBED_TEXTS_ONNX(chunks, is_query=False), dtype=np.float32)
    onnx_queries = np.asarray(_ORIG_EMBED_TEXTS_ONNX(queries, is_query=True), dtype=np.float32)
    onnx_sec = time.perf_counter() - t0

    srv = LlamaEmbedServer(model_path=args.model, port=args.port)
    try:
        t_boot0 = time.perf_counter()
        srv.start()
        boot_sec = time.perf_counter() - t_boot0

        # Warmup Vulkan kernels once
        embed_texts_gguf(["warmup text"], is_query=False, batch_size=64, server=srv)

        t1 = time.perf_counter()
        gguf_chunks = np.asarray(
            embed_texts_gguf(chunks, is_query=False, batch_size=64, server=srv), dtype=np.float32
        )
        gguf_queries = np.asarray(
            embed_texts_gguf(queries, is_query=True, batch_size=64, server=srv), dtype=np.float32
        )
        gguf_sec = time.perf_counter() - t1

        raw_chunks = np.asarray(
            srv.embed_raw_strings([format_embed_input(c, False) for c in chunks], batch_size=64),
            dtype=np.float32,
        )
        raw_queries = np.asarray(
            srv.embed_raw_strings([format_embed_input(q, True) for q in queries], batch_size=64),
            dtype=np.float32,
        )
        trap_chunks = np.asarray(
            srv.embed_raw_strings(
                [format_embed_input(c, False) + "<|endoftext|>" for c in chunks], batch_size=64
            ),
            dtype=np.float32,
        )

        # Sustained throughput test on 128 queries and 128 full turn-pair chunks
        q_tok_count = sum(len(encode_qwen3_token_ids(format_embed_input(q, True))) for q in bench_queries)
        c_tok_count = sum(len(encode_qwen3_token_ids(format_embed_input(c, False))) for c in bench_chunks)

        tq0 = time.perf_counter()
        embed_texts_gguf(bench_queries, is_query=True, batch_size=64, server=srv)
        tq_sec = time.perf_counter() - tq0

        tc0 = time.perf_counter()
        embed_texts_gguf(bench_chunks, is_query=False, batch_size=64, server=srv)
        tc_sec = time.perf_counter() - tc0
    finally:
        srv.stop()

    chunk_cos = _cos_stats(onnx_chunks, gguf_chunks)
    query_cos = _cos_stats(onnx_queries, gguf_queries)
    tok_vs_raw_chunks = _cos_stats(gguf_chunks, raw_chunks)
    tok_vs_raw_queries = _cos_stats(gguf_queries, raw_queries)
    tok_vs_trap_chunks = _cos_stats(gguf_chunks, trap_chunks)

    sim_onnx = onnx_queries @ onnx_chunks.T
    sim_gguf = gguf_queries @ gguf_chunks.T
    flat_pearson = _pearson(sim_onnx.ravel(), sim_gguf.ravel())
    flat_spearman = _spearman(sim_onnx.ravel(), sim_gguf.ravel())

    per_q_pearson: list[float] = []
    top1_agree = 0
    top3_jaccard: list[float] = []
    for i in range(n):
        per_q_pearson.append(_pearson(sim_onnx[i], sim_gguf[i]))
        r_onnx = np.argsort(-sim_onnx[i])
        r_gguf = np.argsort(-sim_gguf[i])
        if int(r_onnx[0]) == int(r_gguf[0]):
            top1_agree += 1
        s_o = set(int(x) for x in r_onnx[:3])
        s_g = set(int(x) for x in r_gguf[:3])
        top3_jaccard.append(len(s_o & s_g) / len(s_o | s_g))

    total_texts = 2 * n
    report = {
        "sample_count": n,
        "server_bin": srv.server_bin,
        "model": args.model,
        "onnx_tag": memory_engine.ONNX_EMBED_CACHE_TAG,
        "gguf_tag": GGUF_EMBED_CACHE_TAG,
        "server_boot_sec": round(boot_sec, 3),
        "timing_40_parity_texts": {
            "onnx_sec": round(onnx_sec, 3),
            "onnx_texts_per_sec": round(total_texts / max(onnx_sec, 1e-6), 2),
            "gguf_sec": round(gguf_sec, 3),
            "gguf_texts_per_sec": round(total_texts / max(gguf_sec, 1e-6), 2),
            "speedup": round(onnx_sec / max(gguf_sec, 1e-6), 2),
        },
        "sustained_gpu_throughput": {
            "queries_n": len(bench_queries),
            "queries_tokens": q_tok_count,
            "queries_sec": round(tq_sec, 3),
            "queries_texts_per_sec": round(len(bench_queries) / max(tq_sec, 1e-6), 2),
            "queries_tokens_per_sec": round(q_tok_count / max(tq_sec, 1e-6), 1),
            "chunks_n": len(bench_chunks),
            "chunks_tokens": c_tok_count,
            "chunks_sec": round(tc_sec, 3),
            "chunks_texts_per_sec": round(len(bench_chunks) / max(tc_sec, 1e-6), 2),
            "chunks_tokens_per_sec": round(c_tok_count / max(tc_sec, 1e-6), 1),
        },
        "direct_cosine_onnx_vs_gguf_tokid": {
            "chunks": chunk_cos,
            "queries": query_cos,
        },
        "gguf_tokid_vs_raw_string": {
            "chunks": tok_vs_raw_chunks,
            "queries": tok_vs_raw_queries,
        },
        "gguf_tokid_vs_literal_eot_trap": {
            "chunks": tok_vs_trap_chunks,
        },
        "retrieval_space_parity": {
            "matrix_pearson_r": round(flat_pearson, 6),
            "matrix_spearman_rho": round(flat_spearman, 6),
            "mean_per_query_pearson_r": round(float(statistics.mean(per_q_pearson)), 6),
            "top1_agreement": round(top1_agree / max(1, n), 4),
            "top3_mean_jaccard": round(float(statistics.mean(top3_jaccard)), 4),
        },
    }

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    st = report["sustained_gpu_throughput"]
    t40 = report["timing_40_parity_texts"]
    print("\n=== Embedding Parity & Speed Report (ONNX INT8 CPU vs GGUF Q8_0 Vulkan b12651) ===")
    print(f"Binary: {srv.server_bin}")
    print(f"ONNX CPU time ({total_texts} texts):        {onnx_sec:.2f}s ({t40['onnx_texts_per_sec']} texts/s)")
    print(f"Vulkan GGUF time ({total_texts} texts):     {gguf_sec:.2f}s ({t40['gguf_texts_per_sec']} texts/s) | Speedup: {t40['speedup']}x")
    print(
        f"Sustained GPU Queries ({st['queries_n']}):  {st['queries_sec']:.3f}s -> "
        f"{st['queries_texts_per_sec']} texts/s ({st['queries_tokens_per_sec']} tok/s, avg {q_tok_count/len(bench_queries):.1f} tok/text)"
    )
    print(
        f"Sustained GPU Chunks ({st['chunks_n']}):   {st['chunks_sec']:.3f}s -> "
        f"{st['chunks_texts_per_sec']} texts/s ({st['chunks_tokens_per_sec']} tok/s, avg {c_tok_count/len(bench_chunks):.1f} tok/text)"
    )
    print(f"Direct cos(ONNX, GGUF tok_id) chunks:  mean={chunk_cos['mean']:.4f} min={chunk_cos['min']:.4f} max={chunk_cos['max']:.4f}")
    print(f"Direct cos(ONNX, GGUF tok_id) queries: mean={query_cos['mean']:.4f} min={query_cos['min']:.4f} max={query_cos['max']:.4f}")
    print(f"GGUF tok_id vs raw string (chunks):    mean={tok_vs_raw_chunks['mean']:.6f} min={tok_vs_raw_chunks['min']:.6f}")
    print(f"GGUF tok_id vs +'<|endoftext|>' trap:  mean={tok_vs_trap_chunks['mean']:.6f} min={tok_vs_trap_chunks['min']:.6f}")
    print(
        f"Retrieval-space parity ({n}x{n}):       "
        f"Pearson r={flat_pearson:.4f} | Spearman rho={flat_spearman:.4f} | "
        f"Top-1 agree={top1_agree}/{n} ({top1_agree/n*100:.1f}%) | Top-3 Jaccard={report['retrieval_space_parity']['top3_mean_jaccard']:.4f}"
    )
    print(f"Saved report: {args.out}")


if __name__ == "__main__":
    main()
