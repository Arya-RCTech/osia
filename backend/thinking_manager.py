from model_registry import registry

def apply_thinking_config_gemini(model_id: str, config_kwargs: dict, thinking: bool):
    """
    Applies thinking parameters for Google Gemini & Gemma 4 models.
    Mutates config_kwargs in place.
    """
    supports_thinking = registry.supports_thinking(model_id)
    is_gemma4 = "gemma-4" in model_id.lower()
    from google.genai import types

    if not supports_thinking or not thinking:
        # For Gemma 4, explicitly pass thinking_level="MINIMAL" to disable default thinking
        if is_gemma4:
            config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level="MINIMAL")
        else:
            config_kwargs.pop("thinking_config", None)
        return

    # Model supports thinking and user wants it ON.
    config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level="HIGH")

def apply_thinking_config_groq(model_id: str, kwargs: dict, thinking: bool):
    """
    Applies reasoning parameters for Groq models (Qwen, LLaMA, GPT wrappers, etc.).
    Mutates kwargs in place.
    """
    supports_thinking = registry.supports_thinking(model_id)
    
    if not supports_thinking:
        # Model does not support thinking (e.g. GPT).
        # Remove reasoning_effort completely.
        kwargs.pop("reasoning_effort", None)
        return
        
    if thinking:
        # User wants thinking ON.
        # Groq (and Qwen on Groq) requires 'default' instead of 'low'.
        kwargs["reasoning_effort"] = "default"
    else:
        # User wants thinking OFF.
        kwargs["reasoning_effort"] = "none"

def apply_thinking_config_koboldcpp(model_id: str, kwargs: dict, thinking: bool):
    """
    Applies thinking and sampling parameters for local llama-server / KoboldCpp models
    (e.g., Gemma 4, Ternary-Bonsai-2.5, Qwen 3.5).
    Mutates kwargs in place.
    """
    supports_thinking = registry.supports_thinking(model_id)
    cfg = registry.get(model_id) or {}

    import qwen4_profile
    if qwen4_profile.is_qwen4_model(model_id, cfg):
        qwen4_profile.apply_qwen4_sampling_config(kwargs, cfg, thinking=thinking and supports_thinking)
        return

    is_qwen = "qwen" in model_id.lower() or "bonsai" in model_id.lower()

    if "extra_body" not in kwargs:
        kwargs["extra_body"] = {}

    # Keep DRY disabled (0.0) for tool-calling / shell / file-path agents:
    # DRY penalizes any token that previously followed a repeated n-gram
    # (e.g. `/storage/emulated/` -> bans `0`, forcing `1..9, a..z`; `.flac` -> `.fluc`).
    kwargs["dry_multiplier"] = 0.0
    kwargs["repeat_penalty"] = 1.0
    kwargs["repetition_penalty"] = 1.0

    if is_qwen:
        # Check thinking level from models.json (defaults to low for minimal thinking)
        thinking_level = cfg.get("thinking_level") or cfg.get("reasoning_effort", "low")
        if thinking and supports_thinking:
            template_kwargs = {
                "enable_thinking": True,
                "preserve_thinking": True,
                "reasoning_effort": str(thinking_level)
            }
            # HuggingFace recommended sampling for Qwen Thinking mode
            kwargs["temperature"] = 1.0
            kwargs["top_p"] = 0.95
            kwargs["top_k"] = 20
            kwargs["min_p"] = 0.0
            kwargs["presence_penalty"] = 0.0
        else:
            template_kwargs = {
                "enable_thinking": False,
                "preserve_thinking": True,
                "reasoning_effort": "none"
            }
            # HuggingFace recommended sampling for Qwen Instruct (non-thinking) mode
            # Keep presence_penalty moderate (0.5 vs 1.5) so long structured tables/lists
            # in low-bit quants (e.g. Bonsai Q2_0) don't trigger premature EOS (<|im_end|>).
            kwargs["temperature"] = 0.7
            kwargs["top_p"] = 0.80
            kwargs["top_k"] = 20
            kwargs["min_p"] = 0.0
            kwargs["presence_penalty"] = 0.5

        kwargs["extra_body"]["chat_template_kwargs"] = template_kwargs
        kwargs["chat_template_kwargs"] = template_kwargs
        return

    if not supports_thinking:
        return

    # Standard OpenAI SDK demands custom fields be tucked under extra_body, 
    # but since our llm_transport uses raw httpx requests, we also set it at the top-level 
    # so KoboldCpp / llama-server receives it correctly!
    template_kwargs = {
        "enable_thinking": thinking,
        "preserve_thinking": thinking
    }
    
    kwargs["extra_body"]["chat_template_kwargs"] = template_kwargs
    kwargs["chat_template_kwargs"] = template_kwargs
