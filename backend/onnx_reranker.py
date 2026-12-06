"""Pure ONNX Runtime cross-encoder reranker for OSIA Document RAG."""

from __future__ import annotations

import gc
import os
import threading
import time
from typing import Dict, List, Optional, Set

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer


ONNX_RERANK_REPO = "Alibaba-NLP/gte-reranker-modernbert-base"
ONNX_RERANK_MODEL_FILE = "onnx/model_int8.onnx"
ONNX_RERANK_TOKENIZER_FILE = "tokenizer.json"

RERANK_MAX_TOKENS = 512
RERANK_BATCH_SIZE = 4
RERANK_INTRA_OP_THREADS = 4
RERANK_IDLE_UNLOAD_SECONDS = float(
    os.environ.get("OSIA_RERANK_IDLE_SECONDS", "120.0" if os.name == "nt" else "600.0")
)


class OnnxCrossEncoderReranker:
    """Lazy-loading, CPU-bounded ONNX Runtime cross-encoder reranker."""

    def __init__(
        self,
        repo_id: str = ONNX_RERANK_REPO,
        model_file: str = ONNX_RERANK_MODEL_FILE,
        tokenizer_file: str = ONNX_RERANK_TOKENIZER_FILE,
        max_tokens: int = RERANK_MAX_TOKENS,
        batch_size: int = RERANK_BATCH_SIZE,
        intra_op_threads: int = RERANK_INTRA_OP_THREADS,
        idle_unload_seconds: float = RERANK_IDLE_UNLOAD_SECONDS,
    ) -> None:
        self.repo_id = repo_id
        self.model_file = model_file
        self.tokenizer_file = tokenizer_file
        self.max_tokens = max(1, int(max_tokens))
        self.batch_size = max(1, int(batch_size))
        self.intra_op_threads = max(1, int(intra_op_threads))
        self.idle_unload_seconds = float(idle_unload_seconds)

        self._lock = threading.Lock()
        self._session: Optional[ort.InferenceSession] = None
        self._tokenizer: Optional[Tokenizer] = None
        self._input_names: Set[str] = set()
        self._pad_id: int = 0
        self._last_used: float = 0.0
        self._idle_timer: Optional[threading.Timer] = None

    @property
    def is_loaded(self) -> bool:
        """Return True when the ONNX session is currently loaded in memory."""
        return self._session is not None

    def _download_file(self, filename: str) -> str:
        """Resolve a model/tokenizer file from local HF cache with online fallback."""
        try:
            return hf_hub_download(
                repo_id=self.repo_id,
                filename=filename,
                local_files_only=True,
            )
        except Exception:
            return hf_hub_download(
                repo_id=self.repo_id,
                filename=filename,
                local_files_only=False,
            )

    @staticmethod
    def _detect_pad_id(tokenizer: Tokenizer) -> int:
        """Detect padding token ID from tokenizer metadata or common pad tokens."""
        padding_cfg = tokenizer.padding
        if isinstance(padding_cfg, dict):
            pad_id = padding_cfg.get("pad_id")
            if pad_id is not None:
                return int(pad_id)

        for tok in ("[PAD]", "<pad>"):
            tok_id = tokenizer.token_to_id(tok)
            if tok_id is not None:
                return int(tok_id)
        return 0

    def _load_unlocked(self) -> None:
        """Load tokenizer and ONNX Runtime session; caller must hold self._lock."""
        tok_path = self._download_file(self.tokenizer_file)
        model_path = self._download_file(self.model_file)

        tokenizer = Tokenizer.from_file(tok_path)
        pad_id = self._detect_pad_id(tokenizer)
        # Disable fixed-length padding (e.g., 8000) so mini-batches pad dynamically.
        tokenizer.no_padding()
        try:
            tokenizer.enable_truncation(max_length=self.max_tokens, strategy="only_second")
        except Exception:
            tokenizer.enable_truncation(max_length=self.max_tokens, strategy="longest_first")

        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = min(self.intra_op_threads, os.cpu_count() or 4)
        sess_options.inter_op_num_threads = 1
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        session = ort.InferenceSession(
            model_path,
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )

        self._input_names = {inp.name for inp in session.get_inputs()}
        self._pad_id = pad_id
        self._tokenizer = tokenizer
        self._session = session

    def _ensure_loaded(self) -> None:
        """Lazily load tokenizer and ONNX session using double-checked locking."""
        if self._session is not None and self._tokenizer is not None:
            return
        with self._lock:
            if self._session is None or self._tokenizer is None:
                self._load_unlocked()

    def _schedule_idle_unload_unlocked(self) -> None:
        """Reset the idle auto-unload daemon timer; caller must hold self._lock."""
        if self._idle_timer is not None:
            self._idle_timer.cancel()
            self._idle_timer = None

        if self.idle_unload_seconds > 0:
            timer = threading.Timer(self.idle_unload_seconds, self._on_idle_timeout)
            timer.daemon = True
            timer.start()
            self._idle_timer = timer

    def _on_idle_timeout(self) -> None:
        """Unload session when idle duration has elapsed without new activity."""
        should_unload = False
        with self._lock:
            if self._session is not None and self.idle_unload_seconds > 0:
                elapsed = time.monotonic() - self._last_used
                if elapsed >= self.idle_unload_seconds - 0.05:
                    should_unload = True
        if should_unload:
            self.unload()

    def score(self, query: str, documents: list[str]) -> list[float]:
        """Score (query, document) pairs and return relevance probabilities in [0, 1]."""
        if not documents:
            return []

        self._ensure_loaded()

        pairs = [(query or "", doc or "") for doc in documents]
        scores = [0.0] * len(documents)

        with self._lock:
            if self._session is None or self._tokenizer is None:
                self._load_unlocked()

            if self._idle_timer is not None:
                self._idle_timer.cancel()
                self._idle_timer = None

            tokenizer = self._tokenizer
            session = self._session
            input_names = self._input_names
            pad_id = self._pad_id

            assert tokenizer is not None and session is not None

            encodings = tokenizer.encode_batch(pairs)
            sorted_indices = sorted(range(len(encodings)), key=lambda idx: len(encodings[idx].ids))

            needs_type_ids = "token_type_ids" in input_names
            needs_attention_mask = "attention_mask" in input_names

            for start in range(0, len(sorted_indices), self.batch_size):
                batch_idx = sorted_indices[start : start + self.batch_size]
                batch_max_len = max(1, max(len(encodings[i].ids) for i in batch_idx))
                bsz = len(batch_idx)

                input_ids = np.full((bsz, batch_max_len), pad_id, dtype=np.int64)
                attention_mask = np.zeros((bsz, batch_max_len), dtype=np.int64) if needs_attention_mask else None
                token_type_ids = np.zeros((bsz, batch_max_len), dtype=np.int64) if needs_type_ids else None

                for row_i, orig_i in enumerate(batch_idx):
                    enc = encodings[orig_i]
                    seq_len = len(enc.ids)
                    if seq_len == 0:
                        continue
                    input_ids[row_i, :seq_len] = enc.ids
                    if attention_mask is not None:
                        attention_mask[row_i, :seq_len] = enc.attention_mask
                    if token_type_ids is not None:
                        token_type_ids[row_i, :seq_len] = enc.type_ids

                feeds: Dict[str, np.ndarray] = {}
                if "input_ids" in input_names:
                    feeds["input_ids"] = input_ids
                if attention_mask is not None:
                    feeds["attention_mask"] = attention_mask
                if token_type_ids is not None:
                    feeds["token_type_ids"] = token_type_ids

                logits = np.asarray(session.run(None, feeds)[0], dtype=np.float64).reshape(-1)
                probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -50.0, 50.0)))

                for row_i, orig_i in enumerate(batch_idx):
                    scores[orig_i] = float(probs[row_i])

            self._last_used = time.monotonic()
            self._schedule_idle_unload_unlocked()

        return scores

    score_pairs = score

    def unload(self) -> None:
        """Release the ONNX session and tokenizer from memory."""
        with self._lock:
            if self._idle_timer is not None:
                self._idle_timer.cancel()
                self._idle_timer = None
            self._session = None
            self._tokenizer = None
            self._input_names = set()
        gc.collect()
        print("[OnnxReranker] Unloaded idle ONNX reranker session")


_doc_reranker_lock = threading.Lock()
_doc_reranker_instance: Optional[OnnxCrossEncoderReranker] = None


def get_doc_reranker() -> OnnxCrossEncoderReranker:
    """Return the process-wide lazy OnnxCrossEncoderReranker singleton."""
    global _doc_reranker_instance
    if _doc_reranker_instance is None:
        with _doc_reranker_lock:
            if _doc_reranker_instance is None:
                _doc_reranker_instance = OnnxCrossEncoderReranker()
    return _doc_reranker_instance


def rerank_texts(query: str, texts: list[str]) -> list[float]:
    """Score a list of candidate texts against a query using the singleton reranker."""
    return get_doc_reranker().score(query, texts)
