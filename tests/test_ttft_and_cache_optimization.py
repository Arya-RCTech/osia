import pytest
from context_engine import ContextEngine
from prompt_builder import PromptBuilder
from dispatch_manager import dispatch_manager
from llm_transport import LLMTransport
from model_registry import registry


def test_should_enable_tools_classification():
    from tools.tool_registry import tool_registry

    persona_tools = ["memory_query", "web_search", "fetch_url", "read_file", "list_directory", "run_shell"]

    # Empty persona tools should disable tool schemas
    assert not ContextEngine._should_enable_tools("hello", "conversational", [])

    # Casual / creative / analytical / lookup prompts load ONLY the 'core' pack (no fs_read/fs_write/shell/doc_rag)
    assert tool_registry.resolve_active_tool_packs("hello there how are you?", "conversational", persona_tools) == ["core"]
    assert tool_registry.resolve_active_tool_packs("write a haiku about rust", "creative", persona_tools) == ["core"]
    assert tool_registry.resolve_active_tool_packs("explain how backpropagation works in detail", "analytical", persona_tools) == ["core"]
    assert tool_registry.resolve_active_tool_packs("whats the speed of light in vacuum", "lookup", persona_tools) == ["core"]

    # Filesystem & shell prompts dynamically expand non-core domain packs
    assert "fs_read" in tool_registry.resolve_active_tool_packs("list all files in /tmp", "lookup", persona_tools)
    assert "fs_read" in tool_registry.resolve_active_tool_packs("read file main.py", "conversational", persona_tools)
    assert "fs_read" in tool_registry.resolve_active_tool_packs("find files ending in .json", "lookup", persona_tools)
    assert "fs_read" in tool_registry.resolve_active_tool_packs("check my script.py", "conversational", persona_tools)
    assert "shell" in tool_registry.resolve_active_tool_packs("run command git status", "problem_solving", persona_tools)


def test_call_cheap_model_guards_primary_local(monkeypatch):
    transport = LLMTransport(groq_key="gsk_mock_key_for_testing")
    messages = [{"role": "user", "content": "summarize this"}]

    # Real transport.call_cheap_model must directly block gemma-4-12b-qat and legacy OnDuty alias
    assert transport.call_cheap_model(messages, "gemma-4-12b-qat") == ""
    assert transport.call_cheap_model(messages, "OnDuty") == ""

    # Verify dispatch_manager redirects away from port 5001 to cheap cloud summariser without calling port 5001
    called_models = []

    def _spy_cheap(msgs, try_model, max_tokens=400):
        called_models.append(try_model)
        return ""

    monkeypatch.setattr(transport, "call_cheap_model", _spy_cheap)
    dispatch_manager.call_cheap_model(messages, "gemma-4-12b-qat", transport)
    dispatch_manager.call_cheap_model(messages, "OnDuty", transport)

    assert "gemma-4-12b-qat" not in called_models
    assert "OnDuty" not in called_models
    assert all(registry.get_port(m) != 5001 for m in called_models)
    assert "gemini-3.5-flash-lite" in called_models


def test_prompt_builder_static_prefix_invariance(tmp_state):
    state = tmp_state

    messages_conv, _ = PromptBuilder.prepare_context(
        state, "hello", "gemma-4-12b-qat", "gemini-3.5-flash-lite", lambda m, mod, **kw: "",
        prompt_type_instruction='<prompt_adaptation type="conversational">\nCONVERSATIONAL: Warm and brief.\n</prompt_adaptation>'
    )
    sys_conv = messages_conv[0]["content"]
    user_conv = messages_conv[-1]["content"]

    messages_ana, _ = PromptBuilder.prepare_context(
        state, "explain calculus", "gemma-4-12b-qat", "gemini-3.5-flash-lite", lambda m, mod, **kw: "",
        prompt_type_instruction="ANALYTICAL: Structured logic."
    )
    sys_ana = messages_ana[0]["content"]
    user_ana = messages_ana[-1]["content"]

    assert sys_conv == sys_ana, "System prefix must be 100% byte-for-byte identical across prompt types"
    assert "<prompt_adaptation" not in sys_conv
    assert "<prompt_adaptation type=\"conversational\">" in user_conv
    assert user_conv.count("<prompt_adaptation") == 1, "Pre-wrapped prompt adaptation must not be double-wrapped"
    assert "<prompt_adaptation>\nANALYTICAL: Structured logic.\n</prompt_adaptation>" in user_ana


def test_available_tools_placement_and_invariance(tmp_state):
    state = tmp_state
    state.current_persona["tools"] = ["get_time", "read_file", "find_files"]

    def mock_cheap(messages, model_id, max_tokens=400):
        return "Summary."

    # When enable_tools=False
    messages_off, _ = PromptBuilder.prepare_context(
        state, "hello", "gemma-4-12b-qat", "gemini-3.5-flash-lite", mock_cheap, enable_tools=False
    )
    sys_off = messages_off[0]["content"]
    user_off = messages_off[-1]["content"]

    assert "<available_tools>" not in sys_off, "<available_tools> must never be in system instruction"
    assert "<available_tools>" not in user_off, "<available_tools> must not be in user prompt when disabled"

    # When enable_tools=True
    messages_on, _ = PromptBuilder.prepare_context(
        state, "hello", "gemma-4-12b-qat", "gemini-3.5-flash-lite", mock_cheap, enable_tools=True
    )
    sys_on = messages_on[0]["content"]
    user_on = messages_on[-1]["content"]

    assert "<available_tools>" not in sys_on, "<available_tools> must never be in system instruction"
    assert "<available_tools>" in user_on, "<available_tools> must be in user prompt when enabled"

    # Must be at the very end (after timestamp)
    end_time_tag = "</current_time_ist>" if "</current_time_ist>" in user_on else "</current_time_utc>"
    assert user_on.find(end_time_tag) < user_on.find("<available_tools>")

    # System instruction must be byte-for-byte identical across tool-less and tool-bearing turns
    assert sys_off == sys_on, "System instruction must remain 100% invariant across enable_tools toggle for KV cache reuse"


def test_kobold_launch_cmd_gemma4_flags():
    from pathlib import Path
    import kobold_manager

    cfg = registry.get("gemma-4-12b-qat")
    cmd = kobold_manager.build_kobold_launch_cmd(
        "gemma-4-12b-qat",
        Path("/tmp/koboldcpp"),
        Path("/tmp/gemma-4-12B-QAT-Q4_K_XL.gguf"),
        Path("/tmp"),
        cfg,
    )
    joined = " ".join(cmd)
    assert "--jinja" in cmd
    assert "--jinja_tools" in cmd
    assert "--usevulkan" in cmd
    assert "--jinjathink false" in joined
    assert "--swapadding 4096" in joined
    assert "--quantkv q8_0" in joined
    assert "--gpulayers 50" in joined


def test_gemma4_sampling_defaults_preserved(monkeypatch):
    import asyncio
    import json
    import llm_transport as lt_mod

    captured_payloads = []

    class FakeResponse:
        def raise_for_status(self):
            return None

        async def aiter_lines(self):
            yield 'data: {"choices": [{"delta": {"content": "hi"}}]}'
            yield "data: [DONE]"

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

    class FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        def stream(self, method, endpoint, json=None):
            captured_payloads.append(json)
            return FakeResponse()

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setattr(lt_mod, "ensure_model_running", lambda m: True)
    monkeypatch.setattr(lt_mod, "wake_gpu_clocks", lambda lvl="high": None)
    monkeypatch.setattr(lt_mod.httpx, "AsyncClient", FakeAsyncClient)

    transport = LLMTransport(groq_key="gsk_mock_key_for_testing")
    base_msgs = [
        {"role": "system", "content": "Static system"},
        {"role": "user", "content": "Hello there"},
    ]

    async def _run(thinking: bool):
        chunks = []
        async for ch in transport._call_koboldcpp_stream("gemma-4-12b-qat", base_msgs, thinking=thinking, tools=None):
            chunks.append(ch)
        return chunks

    asyncio.run(_run(False))
    asyncio.run(_run(True))

    assert len(captured_payloads) == 2
    p_off, p_on = captured_payloads
    for p in (p_off, p_on):
        assert p["temperature"] == 1.0
        assert p["top_p"] == 0.95
        assert p["top_k"] == 64
        assert not p["messages"][0]["content"].startswith("<|think|>"), (
            "Must not manually prepend <|think|> because Gemma 4 Jinja handles enable_thinking"
        )

    assert p_off["chat_template_kwargs"] == {"enable_thinking": False, "preserve_thinking": False}
    assert p_on["chat_template_kwargs"] == {"enable_thinking": True, "preserve_thinking": True}


def test_prompt_builder_multi_turn_kv_prefix_preserved(tmp_state, monkeypatch):
    state = tmp_state
    tid = state.db.create_thread("Multi-turn KV Prefix")
    state.db.current_thread_id = tid

    # Turn 1: fresh thread (msg_count == 0), scratchpad A, LTM A, prompt_type A
    state.scratchpad = "Scratchpad Alpha"
    monkeypatch.setattr(
        state.memory,
        "retrieve_packed_context",
        lambda *a, **kw: ("Memory Alpha", 4),
    )
    t1_msgs, _ = PromptBuilder.prepare_context(
        state,
        "First message",
        "gemma-4-12b-qat",
        "gemini-3.5-flash-lite",
        lambda m, mod, **kw: "",
        prompt_type_instruction='<prompt_adaptation type="conversational">\nCasual.\n</prompt_adaptation>',
    )

    # Turn 2: thread now has saved Turn 1 row + changed active_session, scratchpad B, LTM B, prompt_type B
    state.save_interaction("First message", "First answer", internal_note="Note A")
    state.scratchpad = "Scratchpad Beta"
    monkeypatch.setattr(
        state.memory,
        "retrieve_packed_context",
        lambda *a, **kw: ("Memory Beta with [Past 10 minutes] timestamp", 8),
    )
    t2_msgs, _ = PromptBuilder.prepare_context(
        state,
        "Second message",
        "gemma-4-12b-qat",
        "gemini-3.5-flash-lite",
        lambda m, mod, **kw: "",
        prompt_type_instruction='<prompt_adaptation type="analytical">\nAnalytical.\n</prompt_adaptation>',
    )

    assert t1_msgs[0]["content"] == t2_msgs[0]["content"]
    assert "Scratchpad Beta" in t2_msgs[-1]["content"]
    assert "Memory Beta" in t2_msgs[-1]["content"]


def test_model_registry_onduty_alias():
    assert registry.default_chat_model() == "gemma-4-12b-qat"
    assert registry.get("OnDuty") == registry.get("gemma-4-12b-qat")
    assert registry.provider_for("OnDuty") in ("llama_server", "koboldcpp")
    assert registry.get_port("OnDuty") == 5001


def test_multi_turn_tool_loop_preserves_kobold_tools_and_prefix(monkeypatch):
    import asyncio
    from types import SimpleNamespace
    import context_engine as ce_mod
    from stream_processor import StreamProcessor
    from tools.tool_registry import tool_registry
    import kobold_manager

    engine = object.__new__(ContextEngine)
    fake_state = SimpleNamespace(
        current_persona={"tools": ["memory_query", "web_search", "fetch_url"]},
        current_thread_id=1,
        active_session=[],
        active_rag_doc_hash=None,
        get_sticky_tool_packs=lambda: [],
        record_turn_tool_activity=lambda *a, **kw: None,
        memory=SimpleNamespace(count_tokens=lambda s, model_id=None: max(1, len(str(s)) // 4)),
        db=SimpleNamespace(get_thread_pins=lambda tid: {}),
    )
    engine.state = fake_state
    engine.transport = object()
    engine.cheap_model = "gemini-3.5-flash-lite"
    engine._resolve_cheap_model_fn = lambda: (lambda *a, **kw: "")

    monkeypatch.setattr(
        ce_mod.model_router,
        "route",
        lambda **kw: ce_mod.RoutingResult(
            model_id="gemma-4-12b-qat",
            fallbacks=[],
            prompt_type="lookup",
            difficulty="easy",
            thinking_enabled=False,
        ),
    )
    monkeypatch.setattr(ce_mod.model_router, "get_prompt_type_instruction", lambda pt: "Lookup concisely.")
    monkeypatch.setattr(kobold_manager, "start_model_async", lambda m: None)
    import dispatch_manager as dm_mod
    monkeypatch.setattr(
        dm_mod.dispatch_manager,
        "filter_viable_chain",
        lambda primary, fallbacks, estimated_tokens=0: [primary],
    )
    monkeypatch.setattr(
        ce_mod.PromptBuilder,
        "prepare_context",
        lambda *a, **kw: (
            [{"role": "system", "content": "SYS_PREFIX"}, {"role": "user", "content": "search news"}],
            "search news",
        ),
    )
    monkeypatch.setattr(
        tool_registry,
        "execute_validated_tool",
        lambda name, args: {"ok": True, "content": f"mock result for {args.get('query', '')}"},
    )

    stream_calls = []

    async def fake_process_stream(state, transport, user_msg, messages, model_id, thinking, start_time, tools=None, attachments=None, allow_tool_parsing=True, schema_tokens=0):
        stream_calls.append({
            "tools": tools,
            "allow_tool_parsing": allow_tool_parsing,
            "sys": messages[0]["content"],
            "msg_count": len(messages),
            "roles": [m["role"] for m in messages],
        })
        idx = len(stream_calls)
        if idx == 1:
            yield {
                "type": "tool_call_request",
                "tool_calls": [{"id": "c1", "function": {"name": "web_search", "arguments": {"query": "news"}}}],
            }
            yield {"type": "done", "has_tool_calls": True, "output_tokens": 10}
        elif idx == 2:
            # Emit duplicate call to trigger force_text_only synthesis on pass 3
            yield {
                "type": "tool_call_request",
                "tool_calls": [{"id": "c2", "function": {"name": "web_search", "arguments": {"query": "news"}}}],
            }
            yield {"type": "done", "has_tool_calls": True, "output_tokens": 10}
        else:
            yield {"type": "chunk", "content": "Final news summary."}
            yield {"type": "done", "has_tool_calls": False, "output_tokens": 20}

    monkeypatch.setattr(StreamProcessor, "process_stream", fake_process_stream)

    async def _run_turn():
        events = []
        async for ev in engine.chat_stream("latest news", model_id="auto", thinking=False):
            events.append(ev)
        return events

    events = asyncio.run(_run_turn())
    assert len(stream_calls) == 3
    assert stream_calls[0]["tools"] is not None
    assert stream_calls[1]["tools"] == stream_calls[0]["tools"]
    # On force_text_only pass 3, KoboldCpp MUST keep identical tools schema so system KV prefix isn't blown away!
    assert stream_calls[2]["tools"] == stream_calls[0]["tools"]
    assert stream_calls[2]["allow_tool_parsing"] is False
    assert all(c["sys"] == "SYS_PREFIX" for c in stream_calls)
    assert stream_calls[1]["roles"] == ["system", "user", "assistant", "tool"]
    assert stream_calls[2]["roles"] == ["system", "user", "assistant", "tool", "assistant", "tool"]
    assert any(ev.get("type") == "done" for ev in events)

