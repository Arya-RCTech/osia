# dispatch_manager.py — Native Dispatch, Rate Limit, and Token Usage Manager
# Replaces LiteLLM with native zero-dependency TPM tracking and fail-fast fallbacks.

import os
import time
import threading
from model_registry import registry


class DispatchManager:
    """
    Manages:
      - Accurate token counting using google/gemma-4-31B for Gemma/Gemini & tiktoken for GPT
      - Rolling 60-second window TPM tracking per model
      - 90% TPM exhaustion gating (skips exhausted models in routing)
      - 429 rate limit cooldown tracking (skips models in cooldown)
      - Viable candidate fallback resolution
    """

    def __init__(self):
        self._lock = threading.Lock()
        
        # Tokenizer caches
        self._gemma_tokenizer = None
        self._gemma_tokenizer_failed = False
        self._tiktoken_tokenizer = None
        self._tiktoken_tokenizer_failed = False
        
        # Rolling usage: model_id -> list of (timestamp, token_count)
        self._tpm_history: dict[str, list[tuple[float, int]]] = {}
        
        # Cooldown registry: model_id -> cooldown_expiry_timestamp
        self._cooldowns: dict[str, float] = {}
        
        print("🔌 DispatchManager: Initialized.")

    # -------------------------------------------------------------------------
    # TOKEN COUNTING
    # -------------------------------------------------------------------------
    def _get_gemma_tokenizer(self):
        if self._gemma_tokenizer is not None or self._gemma_tokenizer_failed:
            return self._gemma_tokenizer
        with self._lock:
            if self._gemma_tokenizer is None and not self._gemma_tokenizer_failed:
                os.environ["TOKENIZERS_PARALLELISM"] = "false"
                os.environ["TRANSFORMERS_VERBOSITY"] = "error"
                # Fast path: load Rust tokenizers.Tokenizer directly from tokenizer.json
                # without importing transformers/torch (~400 MB RAM saved).
                try:
                    from huggingface_hub import hf_hub_download
                    from tokenizers import Tokenizer

                    try:
                        tok_path = hf_hub_download(
                            repo_id="google/gemma-4-31B",
                            filename="tokenizer.json",
                            local_files_only=True,
                        )
                    except Exception:
                        tok_path = hf_hub_download(
                            repo_id="google/gemma-4-31B",
                            filename="tokenizer.json",
                            local_files_only=False,
                        )
                    rust_tok = Tokenizer.from_file(tok_path)

                    class _FastRustTokenizerAdapter:
                        def __init__(self, tok: Tokenizer):
                            self._tok = tok

                        def encode(self, text: str, **_) -> list[int]:
                            return self._tok.encode(text).ids

                    self._gemma_tokenizer = _FastRustTokenizerAdapter(rust_tok)
                    print("✅ DispatchManager: Loaded google/gemma-4-31B fast Rust tokenizer.")
                    return self._gemma_tokenizer
                except Exception:
                    pass

                try:
                    from transformers import AutoTokenizer
                    self._gemma_tokenizer = AutoTokenizer.from_pretrained("google/gemma-4-31B")
                    print("✅ DispatchManager: Loaded google/gemma-4-31B tokenizer.")
                except Exception as e:
                    print(f"⚠️ DispatchManager: Failed to load google/gemma-4-31B tokenizer ({e}).")
                    self._gemma_tokenizer_failed = True
        return self._gemma_tokenizer

    def _get_tiktoken_tokenizer(self):
        if self._tiktoken_tokenizer is not None or self._tiktoken_tokenizer_failed:
            return self._tiktoken_tokenizer
        with self._lock:
            if self._tiktoken_tokenizer is None and not self._tiktoken_tokenizer_failed:
                try:
                    import tiktoken
                    self._tiktoken_tokenizer = tiktoken.get_encoding("cl100k_base")
                except Exception as e:
                    print(f"⚠️ DispatchManager: Failed to load tiktoken ({e}).")
                    self._tiktoken_tokenizer_failed = True
        return self._tiktoken_tokenizer

    def count_tokens(self, text: str, model_id: str | None = None) -> int:
        """
        Count tokens using:
          - google/gemma-4-31B tokenizer for all Gemma & Gemini models
          - tiktoken for GPT models
          - Character estimation fallback (len // 4)
        """
        if not text:
            return 0
        
        mid = (model_id or "").lower()
        
        # GPT models use tiktoken
        if "gpt" in mid:
            tok = self._get_tiktoken_tokenizer()
            if tok:
                try:
                    return len(tok.encode(text))
                except Exception:
                    pass
        
        # Gemma, Gemini, and default use Gemma 4 tokenizer
        gemma_tok = self._get_gemma_tokenizer()
        if gemma_tok:
            try:
                return len(gemma_tok.encode(text, truncation=False, verbose=False))
            except Exception:
                pass
        
        return max(1, len(text) // 4)

    # -------------------------------------------------------------------------
    # SLIDING WINDOW USAGE & COOLDOWN TRACKING
    # -------------------------------------------------------------------------
    def _clean_history(self, model_id: str, now: float):
        """Remove usage records older than 60 seconds."""
        cutoff = now - 60.0
        if model_id in self._tpm_history:
            self._tpm_history[model_id] = [
                (t, count) for (t, count) in self._tpm_history[model_id] if t >= cutoff
            ]

    def record_usage(self, model_id: str, token_count: int):
        """Record token usage for a model."""
        now = time.time()
        with self._lock:
            self._clean_history(model_id, now)
            if model_id not in self._tpm_history:
                self._tpm_history[model_id] = []
            self._tpm_history[model_id].append((now, token_count))

    def mark_cooldown(self, model_id: str, seconds: float = 60.0, reason: str = "429 Rate Limit"):
        """Put a model on cooldown for a given duration."""
        expiry = time.time() + seconds
        with self._lock:
            self._cooldowns[model_id] = expiry
        print(f"🛑 [DispatchManager] Model {model_id} put on {seconds:.0f}s cooldown ({reason}). Expiry in {seconds:.0f}s.")

    def get_current_tpm(self, model_id: str) -> int:
        """Get the current rolling 60-second token count for a model."""
        now = time.time()
        with self._lock:
            self._clean_history(model_id, now)
            history = self._tpm_history.get(model_id, [])
            return sum(count for (_, count) in history)

    def is_model_viable(self, model_id: str, estimated_tokens: int = 0) -> tuple[bool, str | None]:
        """
        Check if a model can accept requests:
          1. Not on 429 cooldown
          2. Rolling 60s TPM + estimated_tokens < 90% of tpm_limit
        """
        now = time.time()
        
        with self._lock:
            # Check cooldown
            cooldown_expiry = self._cooldowns.get(model_id, 0.0)
            if now < cooldown_expiry:
                remaining = int(cooldown_expiry - now)
                return False, f"in cooldown ({remaining}s remaining)"
            elif model_id in self._cooldowns:
                del self._cooldowns[model_id]
        
        # Check TPM limit from models.json
        cfg = registry.get(model_id)
        tpm_limit = cfg.get("tpm_limit")
        if tpm_limit and tpm_limit > 0:
            current_tpm = self.get_current_tpm(model_id)
            projected_tpm = current_tpm + estimated_tokens
            tpm_threshold = int(0.90 * tpm_limit)
            
            if projected_tpm >= tpm_threshold:
                pct = int((projected_tpm / tpm_limit) * 100)
                return False, f"TPM {pct}% exhausted ({projected_tpm}/{tpm_limit})"
        
        return True, None

    def filter_viable_chain(
        self,
        primary_model: str,
        fallbacks: list[str] | None,
        estimated_tokens: int = 0,
    ) -> list[str]:
        """
        Evaluate [primary_model] + fallbacks.
        Filters out models that are on cooldown or have >=90% TPM exhausted.
        Promotes the next available candidate to the front of the list.
        If all models are exhausted, keeps the full list so errors can be handled gracefully.
        """
        candidates = [primary_model]
        if fallbacks:
            for fb in fallbacks:
                if fb not in candidates:
                    candidates.append(fb)
        
        viable = []
        skipped = []
        
        for m in candidates:
            ok, reason = self.is_model_viable(m, estimated_tokens)
            if ok:
                viable.append(m)
            else:
                skipped.append((m, reason))
        
        if skipped:
            for m, reason in skipped:
                print(f"⚠️ [DispatchManager] Skipping {m}: {reason}")
        
        if viable:
            return viable
        
        # If everything is exhausted, preserve candidates so an explicit error is returned
        print(f"⚠️ [DispatchManager] All models in fallback chain are exhausted or on cooldown!")
        return candidates

    def call_cheap_model(
        self,
        messages: list[dict],
        model_id: str,
        transport,
        max_tokens: int = 400,
    ) -> str:
        """
        Synchronous helper for background tasks (summariser).
        Checks summariser group fallbacks, filters for viable models, and dispatches via transport.
        Ensures background tasks never route to gemma-4-12b-qat (port 5001) to protect chat KV cache.
        """
        if model_id in ("gemma-4-12b-qat", "OnDuty") or registry.get_port(model_id) == 5001:
            print(f"⚠️ [DispatchManager] Target model {model_id} is local primary chat (port 5001). Redirecting to cheap summariser.")
            model_id = "gemini-3.5-flash-lite"

        group_name, group_members = registry.get_group_for_model(model_id)
        fallbacks = [m for m in group_members if m != model_id] if group_name else []
        chain = self.filter_viable_chain(model_id, fallbacks, estimated_tokens=max_tokens)
        
        # Strictly exclude gemma-4-12b-qat / OnDuty (port 5001) from background summarizer chain
        chain = [m for m in chain if m not in ("gemma-4-12b-qat", "OnDuty") and registry.get_port(m) != 5001]
        
        for try_model in chain:
            try:
                res = transport.call_cheap_model(messages, try_model, max_tokens=max_tokens)
                if res:
                    return res
            except Exception as e:
                print(f"⚠️ [DispatchManager] Cheap model {try_model} failed: {e}")
                continue

        return ""
        
    def summarize_document(
        self,
        document_text: str,
        filename: str,
        approx_tokens: int,
        transport,
    ) -> str:
        """
        Summarize an expired document into a compact 400-600 token representation.
        Routes to gpt-oss-120B if < 7k tokens, or gemini-3.5-flash-lite if >= 7k tokens.
        """
        target_model = "openai/gpt-oss-120b" if approx_tokens < 7000 else "gemini-3.5-flash-lite"
        print(f"📑 [DispatchManager] Summarizing document '{filename}' ({approx_tokens} tokens) using {target_model}...")

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a precise technical document summarizer. Summarize the key topics, "
                    "facts, data points, structural elements, and conclusions from the attached document. "
                    "Produce a dense, well-structured summary of approximately 400-600 tokens. "
                    "Do NOT include conversational filler or generic intros like 'This document describes'."
                ),
            },
            {
                "role": "user",
                "content": f"Document: {filename}\n\nContent:\n{document_text[:30000]}",
            },
        ]

        summary = self.call_cheap_model(messages, target_model, transport, max_tokens=650)
        return summary.strip()


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------
dispatch_manager = DispatchManager()

