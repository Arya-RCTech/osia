# context_trimmer.py — Dynamic attachment-aware context budget manager
# Part of Osia Build 2.0 (Part 3: Model Routing)
#
# Manages how RAG context (rolling summary, long-term memory, MMR matches)
# is dynamically trimmed when the user attaches large documents/images.
# Prevents context window overflow by gracefully degrading retrieval
# while preserving the most critical context (verbatim recent turns).
#
# Usage:
#   from context_trimmer import context_trimmer
#   budget = context_trimmer.trim_rag_for_attachments("OnDuty", 4000, 500)
#   ok, warn = context_trimmer.validate_request("qwen/qwen3.8-27b", 500, 5000)

from dataclasses import dataclass
from model_registry import registry


@dataclass
class ContextBudget:
    """Token budget allocations for the various RAG components."""
    rag_budget: int           # Total tokens available for all RAG context
    max_mmr_matches: int      # Max number of MMR matches to include (default 20)
    summary_max_tokens: int   # Max tokens for rolling summary
    ltm_max_tokens: int       # Max tokens for long-term memory
    attachment_tokens: int    # Tokens consumed by attachments
    total_available: int      # Total context tokens available after reserved slots


class ContextTrimmer:
    """
    Dynamically adjusts RAG context budgets based on attachment sizes
    and model context windows.
    
    Priority order (NEVER violate):
    1. Verbatim recent turns (3 turns = VERBATIM_WINDOW) — SACRED, never dropped
    2. User prompt + attachments — high priority, user intent
    3. MMR retrieval matches — reduce count progressively
    4. Long-term memory — truncate as needed
    5. Rolling summary — truncate or drop as last resort
    """

    # Baseline allocations (when no attachments are present)
    DEFAULT_MMR_MATCHES = 20
    REDUCED_MMR_MATCHES = 10
    MINIMAL_MMR_MATCHES = 5

    # Reserved tokens for system instructions, scratchpad, timestamps, etc.
    SYSTEM_OVERHEAD = 1200
    # Each verbatim turn is roughly this many tokens on average
    VERBATIM_TURN_EST = 250
    VERBATIM_WINDOW = 6  # Must match state_manager.VERBATIM_WINDOW

    def trim_rag_for_attachments(
        self,
        model_id: str,
        attachment_tokens: int = 0,
        user_prompt_tokens: int = 0,
    ) -> ContextBudget:
        """
        Calculate adjusted RAG budgets after accounting for attachments.
        
        Args:
            model_id: The model being used (determines context window).
            attachment_tokens: Token count of all user attachments.
            user_prompt_tokens: Token count of the user's text prompt.
            
        Returns:
            ContextBudget with adjusted allocations.
        """
        max_context = registry.max_context_tokens(model_id)
        max_output = registry.max_output_tokens(model_id)
        base_rag_budget = registry.rag_budget(model_id)

        # Fixed costs that can't be reduced
        verbatim_cost = self.VERBATIM_WINDOW * self.VERBATIM_TURN_EST
        fixed_cost = (
            self.SYSTEM_OVERHEAD
            + max_output
            + verbatim_cost
            + user_prompt_tokens
            + attachment_tokens
        )

        remaining = max_context - fixed_cost

        if remaining <= 0:
            # Absolute minimum — no RAG at all, just verbatim + prompt
            return ContextBudget(
                rag_budget=0,
                max_mmr_matches=0,
                summary_max_tokens=0,
                ltm_max_tokens=0,
                attachment_tokens=attachment_tokens,
                total_available=max(0, max_context - self.SYSTEM_OVERHEAD - max_output),
            )

        # Clamp RAG budget to what's actually available
        effective_rag = min(remaining, base_rag_budget)

        # Determine trimming level based on how much pressure attachments create
        pressure_ratio = attachment_tokens / max(1, max_context)

        if pressure_ratio < 0.05:
            # No attachment pressure — full RAG
            mmr_matches = self.DEFAULT_MMR_MATCHES
            summary_share = 0.25
            ltm_share = 0.75
        elif pressure_ratio < 0.15:
            # Moderate pressure — reduce MMR, keep summary
            mmr_matches = self.REDUCED_MMR_MATCHES
            summary_share = 0.20
            ltm_share = 0.80
        elif pressure_ratio < 0.30:
            # Heavy pressure — minimal MMR, truncate summary
            mmr_matches = self.MINIMAL_MMR_MATCHES
            summary_share = 0.15
            ltm_share = 0.85
        else:
            # Extreme pressure — drop most RAG
            mmr_matches = 0
            summary_share = 0.0
            ltm_share = 1.0  # What little remains goes to LTM
            effective_rag = min(effective_rag, remaining // 2)

        summary_tokens = int(effective_rag * summary_share)
        ltm_tokens = int(effective_rag * ltm_share)

        return ContextBudget(
            rag_budget=effective_rag,
            max_mmr_matches=mmr_matches,
            summary_max_tokens=summary_tokens,
            ltm_max_tokens=ltm_tokens,
            attachment_tokens=attachment_tokens,
            total_available=remaining,
        )

    def validate_request(
        self,
        model_id: str,
        user_prompt_tokens: int,
        attachment_tokens: int,
    ) -> tuple[bool, str | None]:
        """
        Check if a request with the given attachments is feasible for this model.
        Used when the user manually selects a model (bypass) to warn them before
        sending if their attachments would overflow the context window.
        
        Returns:
            (ok, warning_message) — ok=False means the request SHOULD NOT be sent.
        """
        if model_id == "auto":
            # Auto-routing will pick an appropriate model
            return True, None

        max_attachment = registry.attachment_max_tokens(model_id)

        if attachment_tokens > max_attachment:
            display_name = registry.get(model_id).get("display_name", model_id)
            return False, (
                f"Attachments exceed {display_name}'s capacity "
                f"({attachment_tokens} tokens vs {max_attachment} limit). "
                f"Please reduce attachments or switch to Auto."
            )

        # Also check if total would blow the context window
        max_context = registry.max_context_tokens(model_id)
        max_output = registry.max_output_tokens(model_id)
        estimated_total = (
            self.SYSTEM_OVERHEAD
            + user_prompt_tokens
            + attachment_tokens
            + max_output
            + (self.VERBATIM_WINDOW * self.VERBATIM_TURN_EST)
        )

        if estimated_total > max_context * 0.95:
            display_name = registry.get(model_id).get("display_name", model_id)
            return False, (
                f"Total estimated tokens ({estimated_total}) would exceed "
                f"{display_name}'s context window ({max_context}). "
                f"Please reduce attachments or switch to a larger model."
            )

        return True, None


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------
context_trimmer = ContextTrimmer()
