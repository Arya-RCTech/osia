# model_router.py — 3-stage model routing pipeline for OSIA
# Part of Osia Build 2.0 (Part 3: Model Routing)
#
# Pipeline:
#   Stage 0: Always run Semantic Max for prompt-type classification
#            (used for system instruction adaptation even on user bypass)
#   Stage 1: Modality pre-filter (eliminate text-only models if images exist)
#   Stage 2: Context window pre-filter (eliminate small-window models if payload > 7k)
#   Stage 3a: Semantic Max → task-type category (conversational/creative/etc.)
#   Stage 3b: RouteLLM → binary easy/hard signal
#   Stage 4: Deterministic switchboard lookup → primary + fallback list
#
# Usage:
#   from model_router import model_router
#   result = model_router.route("fix this bug", images=[], total_tokens=500)
#   # result.model_id, result.fallbacks, result.prompt_type, result.difficulty

import json
import os
import time
import numpy as np
from dataclasses import dataclass, field
from pathlib import Path
from model_registry import registry


@dataclass
class RoutingResult:
    """Result of the routing pipeline."""
    model_id: str                           # Primary model to use
    fallbacks: list[str] = field(default_factory=list)  # Ordered fallback list
    prompt_type: str = "conversational"     # Classified prompt type
    difficulty: str = "easy"                # easy or hard
    is_bypass: bool = False                 # True if user manually selected
    thinking_enabled: bool = False          # Whether to enable thinking for this route
    routing_log: str = ""                   # Debug log of routing decisions


# ---------------------------------------------------------------------------
# Routing Switchboard — deterministic lookup table
# Maps (task_type, difficulty) → primary model + fallbacks
# ---------------------------------------------------------------------------

ROUTING_SWITCHBOARD = {
    "conversational": {
        "easy": {
            "primary": "gemma-4-12b-qat",
            "fallbacks": ["gemma-4-31b-it", "gemini-3.8-flash"],
            "thinking": False,
        },
        "hard": {
            "primary": "gemma-4-26b-a4b-it",
            "fallbacks": ["gemma-4-31b-it", "gemini-3.8-flash"],
            "thinking": False,
        },
    },
    "creative": {
        "easy": {
            "primary": "gemma-4-31b-it",
            "fallbacks": ["gemini-3.8-flash"],
            "thinking": False,
        },
        "hard": {
            "primary": "gemini-3.8-flash",
            "fallbacks": ["gemma-4-31b-it"],
            "thinking": True,  # 3.8-flash with thinking for hard creative
        },
    },
    "analytical": {
        "easy": {
            "primary": "gemma-4-12b-qat",
            "fallbacks": ["gemma-4-31b-it", "gemini-3.8-flash"],
            "thinking": False,
        },
        "hard": {
            "primary": "gemini-3.8-flash",
            "fallbacks": ["gemma-4-31b-it", "gemma-4-12b-qat"],
            "thinking": False,
        },
    },
    "problem_solving": {
        "easy": {
            "primary": "gemma-4-12b-qat",
            "fallbacks": ["qwen/qwen3.8-27b", "gemini-3.8-flash"],
            "thinking": False,
        },
        "hard": {
            "primary": "qwen/qwen3.8-27b",
            "large_context_primary": "gemini-3.8-flash",  # if context > 7000
            "fallbacks": ["gemini-3.8-flash", "gemma-4-12b-qat"],
            "thinking": True,
        },
    },
    "lookup": {
        "easy": {
            "primary": "gemma-4-31b-it",
            "fallbacks": ["gemma-4-12b-qat"],
            "thinking": False,
        },
        "hard": {
            "primary": "gemma-4-31b-it",
            "fallbacks": ["gemma-4-12b-qat"],
            "thinking": False,
        },
    },
    "tool_execution": {
        "easy": {
            "primary": "gemma-4-12b-qat",
            "fallbacks": ["gemini-3.8-flash"],
            "thinking": False,
        },
        "hard": {
            "primary": "gemini-3.8-flash",
            "fallbacks": ["gemma-4-12b-qat"],
            "thinking": False,  # 3.8-flash no-think for tool execution
        },
    },
}

# ---------------------------------------------------------------------------
# Prompt-type specific system instruction snippets
# These are appended to the system prompt based on classified prompt type.
# User will refine these later — these are functional starting points.
# ---------------------------------------------------------------------------

PROMPT_TYPE_INSTRUCTIONS = {
    "conversational": (
        "<prompt_adaptation type=\"conversational\">\n"
        "This is a casual, social interaction. Prioritize warmth, personality, and natural conversation flow. "
        "Match the user's energy and tone. Be concise unless depth is requested. "
        "Humor and empathy are more valuable than technical precision here.\n"
        "</prompt_adaptation>"
    ),
    "creative": (
        "<prompt_adaptation type=\"creative\">\n"
        "This is a creative/writing task. Prioritize language quality, aesthetic sense, and originality. "
        "Use vivid imagery, varied sentence structure, and strong word choices. "
        "When critiquing, be honest but constructive. When generating, aim for impact.\n"
        "</prompt_adaptation>"
    ),
    "analytical": (
        "<prompt_adaptation type=\"analytical\">\n"
        "This is an analytical/reasoning task. Prioritize structured, logical thinking. "
        "Break down concepts clearly, use comparisons where helpful, and distinguish between "
        "facts, inferences, and opinions. Be thorough but organized.\n"
        "</prompt_adaptation>"
    ),
    "problem_solving": (
        "<prompt_adaptation type=\"problem_solving\">\n"
        "This is a problem-solving/debugging/coding task. Prioritize precision, correctness, and actionable solutions. "
        "Show your reasoning step-by-step when solving. For code: be exact with syntax, "
        "explain non-obvious decisions, and consider edge cases. Test your logic mentally before presenting.\n"
        "</prompt_adaptation>"
    ),
    "lookup": (
        "<prompt_adaptation type=\"lookup\">\n"
        "This is a quick factual lookup. Be direct and concise — answer first, elaborate only if needed. "
        "No preamble, no over-explanation. If uncertain, say so clearly rather than guessing.\n"
        "</prompt_adaptation>"
    ),
    "tool_execution": (
        "<prompt_adaptation type=\"tool_execution\">\n"
        "The user wants you to perform an action using available tools. "
        "Focus on correctly identifying which tool to call and with what parameters. "
        "Confirm what you're about to do briefly, then execute. Be action-oriented.\n"
        "</prompt_adaptation>"
    ),
}


class ModelRouter:
    """
    3-stage model routing pipeline.
    
    Initialized once at startup. Uses:
    - Semantic Max (reuses RAG embedding) for task-type classification
    - RouteLLM (local MF classifier) for easy/hard binary
    - Deterministic switchboard for final model selection
    """

    def __init__(self):
        self._seed_embeddings = {}  # {category: [np.array, ...]}
        self._seeds_loaded = False
        
        print("🧠 ModelRouter: Initializing routing pipeline...")
        self._load_task_type_seeds()
        print("✅ ModelRouter: Ready.")

    def _load_task_type_seeds(self):
        """Load and embed prompt-type seed phrases for Semantic Max classification."""
        seeds_path = Path(__file__).parent / "prompt_type_seeds.json"
        try:
            with open(seeds_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            
            categories = [k for k in raw.keys() if not k.startswith("_")]
            print(f"   -> Loading {len(categories)} prompt-type categories...")
            
            # We'll lazily embed seeds on first use to avoid blocking startup
            # if the embedder isn't ready yet
            self._raw_seeds = {k: v for k, v in raw.items() if not k.startswith("_")}
            self._seeds_loaded = False
            print(f"   -> Seed phrases loaded (embedding deferred to first use)")
            
        except Exception as e:
            print(f"❌ ModelRouter: Failed to load prompt_type_seeds.json: {e}")
            self._raw_seeds = {}

    def _ensure_seeds_embedded(self):
        """Lazily embed seed phrases on first routing call, utilizing a cache if available."""
        if self._seeds_loaded:
            return
        
        try:
            import hashlib
            from pathlib import Path
            cache_path = Path(__file__).parent / "seed_embeddings_cache.json"
            
            seeds_json = json.dumps(self._raw_seeds, sort_keys=True)
            seeds_hash = hashlib.md5(seeds_json.encode('utf-8')).hexdigest()
            
            from memory_engine import ONNX_EMBED_CACHE_TAG, embed_texts_onnx

            if cache_path.exists():
                try:
                    with open(cache_path, "r", encoding="utf-8") as f:
                        cache_data = json.load(f)
                    if (
                        cache_data.get("hash") == seeds_hash
                        and cache_data.get("backend") == ONNX_EMBED_CACHE_TAG
                    ):
                        for cat, embs in cache_data.get("embeddings", {}).items():
                            self._seed_embeddings[cat] = [np.array(e) for e in embs]
                        self._seeds_loaded = True
                        print(f"✅ ModelRouter: Loaded {sum(len(v) for v in self._seed_embeddings.values())} seed embeddings from cache (0ms)")
                        return
                except Exception as e:
                    print(f"⚠️ Failed to load embeddings cache, recomputing: {e}")

            for category, phrases in self._raw_seeds.items():
                try:
                    self._seed_embeddings[category] = embed_texts_onnx(phrases, is_query=True)
                except Exception as e:
                    print(f"⚠️ Failed to embed seeds for '{category}': {e}")
                    self._seed_embeddings[category] = []
                
            self._seeds_loaded = True
            total = sum(len(v) for v in self._seed_embeddings.values())
            print(f"✅ ModelRouter: Embedded {total} seed phrases across {len(self._seed_embeddings)} categories")
            
            # Save to cache
            try:
                cache_data = {
                    "hash": seeds_hash,
                    "backend": ONNX_EMBED_CACHE_TAG,
                    "embeddings": {cat: [e.tolist() for e in embs] for cat, embs in self._seed_embeddings.items()}
                }
                with open(cache_path, "w", encoding="utf-8") as f:
                    json.dump(cache_data, f)
                print(f"💾 ModelRouter: Saved seed embeddings to cache")
            except Exception as e:
                print(f"⚠️ Failed to save embeddings cache: {e}")
            
            
        except Exception as e:
            print(f"❌ ModelRouter: Failed to embed seeds: {e}")
            self._seeds_loaded = False



    # -------------------------------------------------------------------------
    # Core routing method
    # -------------------------------------------------------------------------
    
    def route(
        self,
        user_message: str,
        images: list | None = None,
        total_tokens: int = 0,
        attachment_tokens: int = 0,
        query_embedding: np.ndarray | None = None,
        model_id: str | None = None,
    ) -> RoutingResult:
        """
        Run the full routing pipeline.
        
        Args:
            user_message: The user's text prompt.
            images: List of image attachments (if any).
            total_tokens: Total estimated token count of the payload.
            attachment_tokens: Estimated token count of attachments (files/images).
            query_embedding: Pre-computed query embedding (from RAG, to avoid re-embedding).
            model_id: If not None/"auto", this is a user bypass — skip model routing
                      but still classify prompt type for system instruction adaptation.
        
        Returns:
            RoutingResult with selected model, fallbacks, prompt type, and difficulty.
        """
        t_start = time.perf_counter()
        log_parts = []
        
        # --- Stage 0: Always classify prompt type (even on bypass) ---
        prompt_type = self._classify_prompt_type(user_message, query_embedding)
        log_parts.append(f"prompt_type={prompt_type}")
        
        # --- User bypass: keep their model, adapt system instructions ---
        if model_id and model_id != "auto":
            log_parts.append(f"BYPASS: user selected {model_id}")
            elapsed = time.perf_counter() - t_start
            log_parts.append(f"routed in {elapsed*1000:.1f}ms")
            
            return RoutingResult(
                model_id=model_id,
                fallbacks=[],
                prompt_type=prompt_type,
                difficulty="unknown",
                is_bypass=True,
                thinking_enabled=False,  # User controls thinking toggle directly
                routing_log=" | ".join(log_parts),
            )

        # --- Stage 1: Modality pre-filter ---
        has_images = bool(images)
        candidate_pool = set(registry.routable_models().keys())
        
        if has_images:
            non_multimodal = {mid for mid in candidate_pool if not registry.is_multimodal(mid)}
            candidate_pool -= non_multimodal
            log_parts.append(f"modality_filter: removed {non_multimodal}")

        # --- Stage 2: Context window & attachment capacity pre-filter ---
        if attachment_tokens > 0:
            cannot_handle_att = {
                mid for mid in candidate_pool 
                if registry.attachment_max_tokens(mid) < attachment_tokens
            }
            candidate_pool -= cannot_handle_att
            if cannot_handle_att:
                log_parts.append(f"attachment_filter: removed {cannot_handle_att} (att_tokens={attachment_tokens})")

        if total_tokens > 0:
            small_window = {
                mid for mid in candidate_pool 
                if registry.max_context_tokens(mid) < (total_tokens + 1000)
            }
            candidate_pool -= small_window
            if small_window:
                log_parts.append(f"context_filter: removed {small_window} (total_tokens={total_tokens})")

        # --- Stage 3a: Semantic Max → task-type (already done in Stage 0) ---
        # prompt_type already classified above
        
        # --- Stage 3b: RouteLLM → easy/hard ---
        difficulty = self._classify_difficulty(user_message)
        log_parts.append(f"difficulty={difficulty}")

        # --- Stage 4: Switchboard lookup ---
        entry = ROUTING_SWITCHBOARD.get(prompt_type, ROUTING_SWITCHBOARD["conversational"])
        
        # Handle prompt types that don't distinguish easy/hard
        if difficulty in entry:
            route_entry = entry[difficulty]
        elif "easy" in entry:
            route_entry = entry["easy"]
        else:
            route_entry = list(entry.values())[0]

        # Handle large_context_primary override for problem_solving hard
        primary = route_entry["primary"]
        if total_tokens > 7000 and "large_context_primary" in route_entry:
            primary = route_entry["large_context_primary"]
            log_parts.append(f"large_context_override: {primary}")

        fallbacks = list(route_entry.get("fallbacks", []))  # type: ignore
        thinking = route_entry.get("thinking", False)

        # --- Expand fallbacks with model group members ---
        primary, fallbacks = self._expand_with_groups(primary, fallbacks, candidate_pool)  # type: ignore
        
        # --- Filter: remove candidates not in the surviving pool ---
        if primary not in candidate_pool and candidate_pool:
            # Primary was filtered out — promote first available fallback
            for fb in fallbacks:
                if fb in candidate_pool:
                    log_parts.append(f"primary {primary} filtered, promoting {fb}")
                    primary = fb
                    fallbacks.remove(fb)
                    break
            else:
                # All filtered — pick any from pool
                primary = next(iter(candidate_pool))
                log_parts.append(f"all filtered, emergency pick: {primary}")
        
        fallbacks = [fb for fb in fallbacks if fb in candidate_pool or fb == primary]
        # Remove primary from fallbacks if it ended up there
        fallbacks = [fb for fb in fallbacks if fb != primary]

        elapsed = time.perf_counter() - t_start
        log_parts.append(f"RESULT: {primary} -> [{', '.join(fallbacks)}]")
        log_parts.append(f"routed in {elapsed*1000:.1f}ms")
        
        routing_log = " | ".join(log_parts)
        print(f"🧭 [model_router] {routing_log}")

        return RoutingResult(
            model_id=primary,
            fallbacks=fallbacks,
            prompt_type=prompt_type,
            difficulty=difficulty,
            is_bypass=False,
            thinking_enabled=bool(thinking),
            routing_log=routing_log,
        )

    # -------------------------------------------------------------------------
    # Classification helpers
    # -------------------------------------------------------------------------
    
    def _classify_prompt_type(
        self,
        user_message: str,
        query_embedding: np.ndarray | None = None,
    ) -> str:
        """
        Classify the prompt's task-type using Semantic Max against seed vectors.
        Returns one of: conversational, creative, analytical, problem_solving, lookup, tool_execution
        """
        self._ensure_seeds_embedded()
        
        if not self._seed_embeddings:
            return "conversational"  # Safe fallback
        
        # Get or compute query embedding
        if query_embedding is None:
            try:
                from memory_engine import embed_texts_onnx
                vecs = embed_texts_onnx([user_message], is_query=True)
                query_embedding = vecs[0] if vecs else None
                if query_embedding is None:
                    return "conversational"
            except Exception as e:
                print(f"⚠️ ModelRouter: Embedding failed ({e}), defaulting to conversational")
                return "conversational"
        
        # Multi-vector Semantic Max — find max cosine similarity per category
        scores = {}
        query_norm = np.linalg.norm(query_embedding)
        if query_norm == 0:
            return "conversational"
        
        for category, seed_embs in self._seed_embeddings.items():
            max_sim = -1.0
            for seed_emb in seed_embs:
                seed_norm = np.linalg.norm(seed_emb)
                if seed_norm == 0:
                    continue
                sim = float(np.dot(query_embedding, seed_emb) / (query_norm * seed_norm))
                if sim > max_sim:
                    max_sim = sim
            scores[category] = max(0.0, max_sim)
        
        if not scores:
            return "conversational"
        
        best_category = max(scores, key=lambda k: scores[k])
        best_score = scores[best_category]
        
        # Require minimum confidence threshold
        if best_score < 0.55:
            return "conversational"  # Low confidence → default to conversational
        
        return best_category

    def _classify_difficulty(self, user_message: str) -> str:
        """
        Classify prompt difficulty (binary easy/hard).
        Uses a heuristic based on message length and complexity indicators.
        """
        return self._heuristic_difficulty(user_message)

    def _heuristic_difficulty(self, user_message: str) -> str:
        """
        Simple heuristic for difficulty when RouteLLM is unavailable.
        Based on message length, question complexity indicators, and keywords.
        """
        msg_lower = user_message.lower()
        word_count = len(user_message.split())
        
        # Complexity indicators
        hard_signals = 0
        
        # Long messages tend to be harder
        if word_count > 100:
            hard_signals += 2
        elif word_count > 50:
            hard_signals += 1
        
        # Code-related complexity
        code_markers = ["```", "def ", "class ", "import ", "function ", "error:", "traceback", "exception"]
        if any(m in msg_lower for m in code_markers):
            hard_signals += 2
        
        # Multi-step indicators
        step_markers = ["step by step", "explain how", "walk me through", "in depth", "detailed", 
                        "compare", "analyze", "evaluate", "prove", "derive"]
        if any(m in msg_lower for m in step_markers):
            hard_signals += 1
        
        # Simple/casual indicators
        easy_markers = ["hi", "hello", "hey", "whats up", "joke", "lol", "haha", "define",
                       "what is", "who is", "when did", "where is", "quick"]
        if any(m in msg_lower for m in easy_markers) and word_count < 20:
            hard_signals -= 1
        
        return "hard" if hard_signals >= 2 else "easy"

    def _expand_with_groups(
        self,
        primary: str,
        fallbacks: list[str],
        candidate_pool: set[str],
    ) -> tuple[str, list[str]]:
        """
        Expand fallback lists with model group members.
        E.g., if primary is gemini-3.7-flash, add other gemini flash models.
        If primary is gemma-4-31b-it, add gemma-4-26b-a4b-it.
        """
        expanded_fallbacks = list(fallbacks)
        
        # Expand primary's group into fallbacks
        group_name, group_members = registry.get_group_for_model(primary)
        if group_name:
            for member in group_members:
                if member != primary and member not in expanded_fallbacks:
                    # Insert group members right after the primary's position logic
                    expanded_fallbacks.append(member)
        
        # Expand each fallback's group too
        extra = []
        for fb in fallbacks:
            fb_group, fb_members = registry.get_group_for_model(fb)
            if fb_group:
                for member in fb_members:
                    if member != fb and member not in expanded_fallbacks and member not in extra:
                        extra.append(member)
        expanded_fallbacks.extend(extra)
        
        return primary, expanded_fallbacks

    def get_prompt_type_instruction(self, prompt_type: str) -> str:
        """Get the system instruction snippet for a prompt type."""
        return PROMPT_TYPE_INSTRUCTIONS.get(prompt_type, PROMPT_TYPE_INSTRUCTIONS["conversational"])


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------
model_router = ModelRouter()
