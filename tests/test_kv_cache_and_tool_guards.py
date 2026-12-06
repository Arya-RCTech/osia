"""
test_kv_cache_and_tool_guards.py — Verification & unit tests for:
- Sticky tool-pack 4-turn TTL, arming on fresh activation, per-thread freeze/thaw, 2-arg compat
- Anchored history window, atomic summary/anchor commit, empty/pending guards, MAX_ANCHORED_HISTORY,
  <long_term_memory> placement, and _update_summary thread mismatch guard
- grep_files per-line & total-char hard caps (both rg and Python fallback branches) + tool_registry.project_tool_output
- StreamProcessor dict-tail handling after hidden tags (async koboldcpp & sync groq/google)
- LLMTransport OSIA_DEBUG_KV_DIFF=1 diagnostics & kobold_manager _metric_tokens filtering
"""

import asyncio
import copy
import io
import json
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

BACKEND_ROOT = os.path.join(PROJECT_ROOT, "backend")
if BACKEND_ROOT not in sys.path:
    sys.path.insert(0, BACKEND_ROOT)


@pytest.fixture
def kv_state(tmp_state):
    """Isolated StateManager fixture with all __init__ attributes initialized and deterministic count_tokens."""
    from state_manager import VERBATIM_WINDOW

    tmp_state.history_anchor = max(0, len(tmp_state.active_session) - VERBATIM_WINDOW)
    tmp_state.active_rag_doc_hash = None
    tmp_state.last_active_tool_packs = []
    tmp_state.sticky_tool_turns_remaining = 0
    tmp_state._thread_tool_state = {}
    tmp_state.memory.count_tokens = (
        lambda text, model_id=None: max(1, len(str(text)) // 4) if text else 0
    )
    return tmp_state


class _DummyStreamState:
    """Minimal isolated state mock compatible with StreamProcessor.process_stream."""

    def __init__(self):
        self.scratchpad = "No current internal notes."
        self.current_thread_id = 1
        self.saved_interactions = []
        self.renamed_threads = []
        self.updated_doc_descriptions = []

    def save_interaction(self, user_msg, ai_msg, internal_note=None, attachments=None):
        self.saved_interactions.append(
            {
                "user_msg": user_msg,
                "ai_msg": ai_msg,
                "internal_note": internal_note,
                "attachments": attachments,
            }
        )

    def rename_thread(self, thread_id, new_name):
        self.renamed_threads.append((thread_id, new_name))

    def update_document_descriptions(self, descriptions):
        self.updated_doc_descriptions.append(list(descriptions))


def _seed_turns(state, num_turns: int, prefix: str = "msg") -> None:
    """Appends num_turns user/assistant pairs to active_session and SQLite without spawning vector threads."""
    iso = "2026-06-15T12:00:00+00:00"
    for i in range(num_turns):
        u = f"{prefix}_user_{i}"
        a = f"{prefix}_ai_{i}"
        state.active_session.append({"role": "user", "content": u, "iso_timestamp": iso})
        state.active_session.append({"role": "assistant", "content": a, "iso_timestamp": iso})
        state.db.save_chat_rows(state.current_thread_id, u, a, None, iso)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Sticky Tool Packs (StateManager + resolve_active_tool_packs + ContextEngine)
# ─────────────────────────────────────────────────────────────────────────────


class TestStickyToolPacks:
    def test_4_turn_ttl_persists_turns_1_to_4_and_expires_on_turn_5(self, kv_state):
        from state_manager import STICKY_TOOL_PACK_TTL
        from tools.tool_registry import tool_registry

        assert STICKY_TOOL_PACK_TTL == 4
        persona_tools = [
            "memory_query",
            "web_search",
            "fetch_url",
            "list_directory",
            "read_file",
            "move_file",
            "write_file",
        ]

        # Turn 0 executes a tool in fs_read/fs_write
        kv_state.record_turn_tool_activity(
            ["core", "fs_read", "fs_write"],
            executed_any_tool=True,
            freshly_activated_packs=["core", "fs_read", "fs_write"],
        )
        assert kv_state.sticky_tool_turns_remaining == 4
        assert kv_state.get_sticky_tool_packs() == ["fs_read", "fs_write"]

        # Turns 1..4: casual follow-ups without tool calls must keep ['fs_read', 'fs_write']
        for turn_idx, expected_remaining_after in enumerate([3, 2, 1, 0], start=1):
            sticky = kv_state.get_sticky_tool_packs()
            assert sticky == ["fs_read", "fs_write"], f"Turn {turn_idx} lost sticky packs"

            fresh_packs = tool_registry.resolve_active_tool_packs(
                "sounds good thanks", "conversational", persona_tools, sticky_packs=[]
            )
            assert fresh_packs == ["core"]

            active_packs = tool_registry.resolve_active_tool_packs(
                "sounds good thanks", "conversational", persona_tools, sticky_packs=sticky
            )
            assert active_packs == ["core", "fs_read", "fs_write"]

            kv_state.record_turn_tool_activity(
                active_packs,
                executed_any_tool=False,
                freshly_activated_packs=fresh_packs,
            )
            assert kv_state.sticky_tool_turns_remaining == expected_remaining_after

        # Turn 5 (after 4 non-tool turns): sticky packs must be expired
        assert kv_state.get_sticky_tool_packs() == []
        turn5_packs = tool_registry.resolve_active_tool_packs(
            "cool thanks",
            "conversational",
            persona_tools,
            sticky_packs=kv_state.get_sticky_tool_packs(),
        )
        assert turn5_packs == ["core"]

    def test_ttl_resets_to_4_on_tool_execution(self, kv_state):
        kv_state.record_turn_tool_activity(["core", "fs_read", "fs_write"], True)
        for _ in range(3):
            kv_state.record_turn_tool_activity(
                ["core", "fs_read", "fs_write"], False, freshly_activated_packs=["core"]
            )
        assert kv_state.sticky_tool_turns_remaining == 1
        assert kv_state.get_sticky_tool_packs() == ["fs_read", "fs_write"]

        # Tool execution refreshes TTL back to 4
        kv_state.record_turn_tool_activity(
            ["core", "fs_read", "fs_write"], True, freshly_activated_packs=["core"]
        )
        assert kv_state.sticky_tool_turns_remaining == 4
        assert kv_state.get_sticky_tool_packs() == ["fs_read", "fs_write"]

    def test_arms_ttl_4_on_fresh_non_core_activation_even_without_tool_execution(self, kv_state):
        """Reproduces the 23:14:30 -> 23:15:04 -> 23:15:51 narrate-then-EOS misfire."""
        from tools.tool_registry import tool_registry

        persona_tools = [
            "memory_query",
            "web_search",
            "fetch_url",
            "list_directory",
            "read_file",
            "move_file",
        ]

        # 23:14:30 — User asks to organize files, model narrates and stops without executing tools
        prompt_1 = "move the text files in ~/downloads into an archive folder"
        fresh_1 = tool_registry.resolve_active_tool_packs(
            prompt_1, "problem_solving", persona_tools, sticky_packs=[]
        )
        assert "fs_read" in fresh_1 and "fs_write" in fresh_1
        active_1 = tool_registry.resolve_active_tool_packs(
            prompt_1, "problem_solving", persona_tools, sticky_packs=kv_state.get_sticky_tool_packs()
        )
        kv_state.record_turn_tool_activity(
            active_1, executed_any_tool=False, freshly_activated_packs=fresh_1
        )
        assert kv_state.sticky_tool_turns_remaining == 4
        assert kv_state.get_sticky_tool_packs() == ["fs_read", "fs_write"]

        # 23:15:04 — Ambiguous follow-up without filesystem keywords still gets fs_read/fs_write
        prompt_2 = "yes go ahead"
        fresh_2 = tool_registry.resolve_active_tool_packs(
            prompt_2, "conversational", persona_tools, sticky_packs=[]
        )
        assert fresh_2 == ["core"]
        active_2 = tool_registry.resolve_active_tool_packs(
            prompt_2, "conversational", persona_tools, sticky_packs=kv_state.get_sticky_tool_packs()
        )
        assert active_2 == ["core", "fs_read", "fs_write"]
        kv_state.record_turn_tool_activity(
            active_2, executed_any_tool=False, freshly_activated_packs=fresh_2
        )
        assert kv_state.sticky_tool_turns_remaining == 3
        assert kv_state.get_sticky_tool_packs() == ["fs_read", "fs_write"]

        # 23:15:51 — Second short follow-up still keeps fs_read/fs_write
        active_3 = tool_registry.resolve_active_tool_packs(
            "do it now", "conversational", persona_tools, sticky_packs=kv_state.get_sticky_tool_packs()
        )
        assert active_3 == ["core", "fs_read", "fs_write"]

    def test_context_engine_narrate_eos_preserves_sticky_packs_on_followup(self, kv_state, monkeypatch):
        """End-to-end ContextEngine.chat_stream check of narrate-then-EOS arming sticky packs."""
        import context_engine as ce_mod
        import dispatch_manager as dm_mod
        import kobold_manager
        from stream_processor import StreamProcessor

        kv_state.current_persona["tools"] = [
            "memory_query",
            "web_search",
            "fetch_url",
            "list_directory",
            "read_file",
            "move_file",
        ]

        engine = object.__new__(ce_mod.ContextEngine)
        engine.state = kv_state
        engine.transport = object()
        engine.cheap_model = "gemini-3.5-flash-lite"
        engine._resolve_cheap_model_fn = lambda: (lambda *a, **kw: "")

        def _fake_route(user_message="", **kw):
            pt = "problem_solving" if "downloads" in user_message.lower() else "conversational"
            return ce_mod.RoutingResult(
                model_id="gemma-4-12b-qat",
                fallbacks=[],
                prompt_type=pt,
                difficulty="easy",
                thinking_enabled=False,
            )

        monkeypatch.setattr(ce_mod.model_router, "route", _fake_route)
        monkeypatch.setattr(ce_mod.model_router, "get_prompt_type_instruction", lambda pt: f"Mode: {pt}")
        monkeypatch.setattr(kobold_manager, "start_model_async", lambda m: None)
        monkeypatch.setattr(
            dm_mod.dispatch_manager,
            "filter_viable_chain",
            lambda primary, fallbacks, estimated_tokens=0: [primary],
        )
        monkeypatch.setattr(
            ce_mod.PromptBuilder,
            "prepare_context",
            lambda st, msg, *a, **kw: (
                [{"role": "system", "content": "SYS"}, {"role": "user", "content": msg}],
                msg,
            ),
        )

        observed_tool_names = []

        async def _fake_stream(state, transport, user_msg, messages, model_id, thinking, start_time, tools=None, **kw):
            names = [t["function"]["name"] for t in (tools or [])]
            observed_tool_names.append(names)
            yield {"type": "chunk", "content": "Sure, I can move those files."}
            yield {"type": "done", "has_tool_calls": False, "output_tokens": 10}

        monkeypatch.setattr(StreamProcessor, "process_stream", _fake_stream)

        async def _run_both_turns():
            async for _ in engine.chat_stream("move the text files in ~/downloads to archive", model_id="auto"):
                pass
            async for _ in engine.chat_stream("yes go ahead", model_id="auto"):
                pass

        asyncio.run(_run_both_turns())
        assert len(observed_tool_names) == 2
        assert "move_file" in observed_tool_names[0]
        assert "read_file" in observed_tool_names[0]
        # Follow-up must retain fs_read/fs_write tools despite Turn 1 hitting EOS without tool execution
        assert "move_file" in observed_tool_names[1]
        assert "read_file" in observed_tool_names[1]

    def test_per_thread_freeze_thaw_across_switch_thread(self, kv_state):
        tid_1 = kv_state.current_thread_id
        tid_2 = kv_state.create_thread("Thread Two")

        # Thread 1: arm fs_read/fs_write and step once -> TTL 3
        kv_state.record_turn_tool_activity(["core", "fs_read", "fs_write"], True)
        kv_state.record_turn_tool_activity(["core", "fs_read", "fs_write"], False, ["core"])
        assert kv_state.get_sticky_tool_packs() == ["fs_read", "fs_write"]
        assert kv_state.sticky_tool_turns_remaining == 3

        # Switch to Thread 2 -> starts empty
        kv_state.switch_thread(tid_2)
        assert kv_state.current_thread_id == tid_2
        assert kv_state.get_sticky_tool_packs() == []
        assert kv_state.sticky_tool_turns_remaining == 0

        # Arm shell on Thread 2 -> TTL 4
        kv_state.record_turn_tool_activity(["core", "shell"], True)
        assert kv_state.get_sticky_tool_packs() == ["shell"]
        assert kv_state.sticky_tool_turns_remaining == 4

        # Switch back to Thread 1 -> restores ['fs_read', 'fs_write'] with TTL 3
        kv_state.switch_thread(tid_1)
        assert kv_state.get_sticky_tool_packs() == ["fs_read", "fs_write"]
        assert kv_state.sticky_tool_turns_remaining == 3

        # Switch back to Thread 2 -> restores ['shell'] with TTL 4
        kv_state.switch_thread(tid_2)
        assert kv_state.get_sticky_tool_packs() == ["shell"]
        assert kv_state.sticky_tool_turns_remaining == 4

    def test_record_turn_tool_activity_two_arg_backward_compat(self, kv_state):
        kv_state.record_turn_tool_activity(["core", "fs_read"], True)
        assert kv_state.sticky_tool_turns_remaining == 4
        assert kv_state.get_sticky_tool_packs() == ["fs_read"]

        kv_state.record_turn_tool_activity(["core", "fs_read"], False)
        assert kv_state.sticky_tool_turns_remaining == 3
        assert kv_state.get_sticky_tool_packs() == ["fs_read"]


# ─────────────────────────────────────────────────────────────────────────────
# 2. Anchored History Window (StateManager + PromptBuilder.prepare_context)
# ─────────────────────────────────────────────────────────────────────────────


class TestAnchoredHistoryWindow:
    def test_multi_turn_prefix_invariance_across_turns_4_5_6_until_atomic_commit(self, kv_state, monkeypatch):
        from prompt_builder import PromptBuilder
        from state_manager import MIN_SUMMARY_BATCH, VERBATIM_WINDOW

        assert VERBATIM_WINDOW == 6
        assert MIN_SUMMARY_BATCH == 4

        monkeypatch.setattr(time, "sleep", lambda _sec: None)

        summary_started = threading.Event()
        allow_summary_return = threading.Event()
        summary_committed = threading.Event()

        def _controlled_delta(new_msgs, prev_sum, completion_fn, cheap_model):
            summary_started.set()
            allow_summary_return.wait(timeout=5)
            return "Atomic summary covering turns 1-3."

        monkeypatch.setattr(kv_state.memory, "run_delta_summary", _controlled_delta)

        # Wrap PromptBuilder engine lock release isn't needed if we signal right after returning,
        # wait until rolling_summary updates using a brief poll or hook. Better: check via lock!
        _seed_turns(kv_state, 4, prefix="seed")  # 8 messages (> VERBATIM_WINDOW=6)
        kv_state.history_anchor = 0
        kv_state.summary_pointer = 0

        # Turn 4 (8 msgs in active_session): below summary batch threshold
        msgs_t4, _ = PromptBuilder.prepare_context(
            kv_state, "Turn 4 prompt", "gemma-4-12b-qat", "gemini-3.5-flash-lite", lambda *a, **kw: ""
        )
        assert kv_state.history_anchor == 0
        assert len(msgs_t4) == 1 + 8 + 1  # system + 8 history + current user
        _seed_turns(kv_state, 1, prefix="t4")  # now 10 msgs

        # Turn 5 (10 msgs): stable_index = 4, still not > 0 + 4 -> prefix identical to Turn 4
        msgs_t5, _ = PromptBuilder.prepare_context(
            kv_state, "Turn 5 prompt", "gemma-4-12b-qat", "gemini-3.5-flash-lite", lambda *a, **kw: ""
        )
        assert kv_state.history_anchor == 0
        assert msgs_t5[0] == msgs_t4[0]
        assert msgs_t5[1:9] == msgs_t4[1:9]
        assert len(msgs_t5) == 1 + 10 + 1
        _seed_turns(kv_state, 1, prefix="t5")  # now 12 msgs

        # Turn 6 (12 msgs): stable_index = 6 > 4 triggers background summarizer, held at gate
        msgs_t6, _ = PromptBuilder.prepare_context(
            kv_state, "Turn 6 prompt", "gemma-4-12b-qat", "gemini-3.5-flash-lite", lambda *a, **kw: ""
        )
        assert summary_started.wait(timeout=2)
        assert msgs_t6[0] == msgs_t5[0] == msgs_t4[0]
        assert msgs_t6[1:11] == msgs_t5[1:11]
        assert msgs_t6[1:9] == msgs_t4[1:9]
        assert kv_state.history_anchor == 0
        assert kv_state.rolling_summary == "Session just started."

        # Release summary completion and wait for atomic commit under _engine_lock
        allow_summary_return.set()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            with kv_state._engine_lock:
                if kv_state.rolling_summary == "Atomic summary covering turns 1-3.":
                    summary_committed.set()
                    break
            time.sleep(0.01)

        assert summary_committed.is_set()
        assert kv_state.rolling_summary == "Atomic summary covering turns 1-3."
        assert kv_state.history_anchor == 6

        # Turn 7 sees BOTH the committed summary in messages[0] and trimmed history from anchor=6
        msgs_t7, _ = PromptBuilder.prepare_context(
            kv_state, "Turn 7 prompt", "gemma-4-12b-qat", "gemini-3.5-flash-lite", lambda *a, **kw: ""
        )
        assert "Atomic summary covering turns 1-3." in msgs_t7[0]["content"]
        assert len(msgs_t7) == 1 + 6 + 1
        assert msgs_t7[1]["content"] == kv_state.active_session[6]["content"]

    def test_empty_or_pending_delta_summary_does_not_drift_history_anchor(self, kv_state, monkeypatch):
        from prompt_builder import PromptBuilder

        monkeypatch.setattr(time, "sleep", lambda _sec: None)

        # Case A: summarizer returns empty string -> history_anchor and rolling_summary must NOT change
        finished = threading.Event()

        def _empty_delta(new_msgs, prev_sum, completion_fn, cheap_model):
            try:
                return ""
            finally:
                finished.set()

        monkeypatch.setattr(kv_state.memory, "run_delta_summary", _empty_delta)
        _seed_turns(kv_state, 6, prefix="empty_test")  # 12 msgs
        kv_state.history_anchor = 0
        kv_state.summary_pointer = 0

        PromptBuilder.prepare_context(
            kv_state, "Trigger empty summary", "gemma-4-12b-qat", "gemini-3.5-flash-lite", lambda *a, **kw: ""
        )
        assert finished.wait(timeout=2)
        with kv_state._engine_lock:
            assert kv_state.rolling_summary == "Session just started."
            assert kv_state.history_anchor == 0

        # Case B: unfinished summarizer in flight -> history_anchor does not drift early
        gate_entered = threading.Event()
        gate_release = threading.Event()

        def _slow_delta(new_msgs, prev_sum, completion_fn, cheap_model):
            gate_entered.set()
            gate_release.wait(timeout=5)
            return "Finished later."

        monkeypatch.setattr(kv_state.memory, "run_delta_summary", _slow_delta)
        kv_state.summary_pointer = 0
        PromptBuilder.prepare_context(
            kv_state, "Trigger pending summary", "gemma-4-12b-qat", "gemini-3.5-flash-lite", lambda *a, **kw: ""
        )
        assert gate_entered.wait(timeout=2)
        assert kv_state.history_anchor == 0
        assert kv_state.rolling_summary == "Session just started."

        gate_release.set()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            with kv_state._engine_lock:
                if kv_state.history_anchor == 6:
                    break
            time.sleep(0.01)
        assert kv_state.history_anchor == 6

    def test_max_anchored_history_ceiling_resets_safely(self, kv_state):
        from prompt_builder import PromptBuilder
        from state_manager import MAX_ANCHORED_HISTORY, VERBATIM_WINDOW

        assert MAX_ANCHORED_HISTORY == VERBATIM_WINDOW + 10 == 16
        _seed_turns(kv_state, 8, prefix="cap")  # 16 msgs
        kv_state.history_anchor = 0
        kv_state.summary_pointer = 16  # Prevent summarizer thread spawn

        # At exact ceiling (16 - 0 == 16): keeps anchor=0
        msgs_at_cap, _ = PromptBuilder.prepare_context(
            kv_state, "At ceiling", "gemma-4-12b-qat", "gemini-3.5-flash-lite", lambda *a, **kw: ""
        )
        assert kv_state.history_anchor == 0
        assert len(msgs_at_cap) == 1 + 16 + 1

        # Exceed ceiling (17 - 0 == 17 > 16): resets anchor safely to session_len - VERBATIM_WINDOW
        kv_state.active_session.append(
            {"role": "user", "content": "extra_17", "iso_timestamp": "2026-06-15T12:00:00+00:00"}
        )
        kv_state.summary_pointer = 17
        msgs_over_cap, _ = PromptBuilder.prepare_context(
            kv_state, "Over ceiling", "gemma-4-12b-qat", "gemini-3.5-flash-lite", lambda *a, **kw: ""
        )
        assert kv_state.history_anchor == 17 - VERBATIM_WINDOW == 11
        assert len(msgs_over_cap) == 1 + VERBATIM_WINDOW + 1
        assert msgs_over_cap[1]["content"] == kv_state.active_session[11]["content"]

    def test_long_term_memory_resides_exclusively_in_final_user_message(self, kv_state, monkeypatch):
        from prompt_builder import PromptBuilder

        _seed_turns(kv_state, 1, prefix="ltm")
        monkeypatch.setattr(
            kv_state.memory,
            "retrieve_packed_context",
            lambda *a, **kw: ("Fact: User prefers local Vulkan inference.", 10),
        )

        msgs, _ = PromptBuilder.prepare_context(
            kv_state, "What GPU backend do I use?", "gemma-4-12b-qat", "gemini-3.5-flash-lite", lambda *a, **kw: ""
        )
        assert "<long_term_memory>" not in msgs[0]["content"]
        assert "User prefers local Vulkan inference." not in msgs[0]["content"]
        for mid_msg in msgs[1:-1]:
            assert "<long_term_memory>" not in str(mid_msg["content"])
        assert "<long_term_memory>" in msgs[-1]["content"]
        assert "Fact: User prefers local Vulkan inference." in msgs[-1]["content"]

    def test_update_summary_thread_mismatch_guard(self, kv_state, monkeypatch):
        from prompt_builder import PromptBuilder

        monkeypatch.setattr(time, "sleep", lambda _sec: None)

        tid_a = kv_state.current_thread_id
        kv_state.rolling_summary = "Summary A initial"
        _seed_turns(kv_state, 6, prefix="threadA")  # 12 msgs
        kv_state.history_anchor = 0
        kv_state.summary_pointer = 0

        tid_b = kv_state.create_thread("Thread B")
        kv_state.db.freeze_thread(tid_b, "Summary B pristine", "Scratchpad B")

        entered_summary = threading.Event()
        release_summary = threading.Event()
        exited_summary = threading.Event()

        def _guarded_delta(new_msgs, prev_sum, completion_fn, cheap_model):
            entered_summary.set()
            release_summary.wait(timeout=5)
            return "STALE SUMMARY FROM THREAD A"

        monkeypatch.setattr(kv_state.memory, "run_delta_summary", _guarded_delta)

        orig_thread_cls = threading.Thread
        spawned = []

        def _track_thread(*args, **kwargs):
            target = kwargs.get("target")
            if target is not None:
                def _wrapped(*t_args, **t_kwargs):
                    try:
                        return target(*t_args, **t_kwargs)
                    finally:
                        exited_summary.set()
                kwargs["target"] = _wrapped
            t = orig_thread_cls(*args, **kwargs)
            spawned.append(t)
            return t

        monkeypatch.setattr(threading, "Thread", _track_thread)

        PromptBuilder.prepare_context(
            kv_state, "Summarize Thread A", "gemma-4-12b-qat", "gemini-3.5-flash-lite", lambda *a, **kw: ""
        )
        assert entered_summary.wait(timeout=2)

        # Switch to Thread B before Thread A's summary finishes
        kv_state.switch_thread(tid_b)
        assert kv_state.current_thread_id == tid_b
        assert kv_state.rolling_summary == "Summary B pristine"
        assert kv_state.history_anchor == 0

        release_summary.set()
        assert exited_summary.wait(timeout=2)

        # Thread B state must remain untouched by Thread A's late summary
        assert kv_state.current_thread_id == tid_b
        assert kv_state.rolling_summary == "Summary B pristine"
        assert kv_state.history_anchor == 0


# ─────────────────────────────────────────────────────────────────────────────
# 3. grep_files Hard Char Caps & project_tool_output Guards
# ─────────────────────────────────────────────────────────────────────────────


class TestGrepFilesAndProjectToolOutputGuards:
    def test_grep_files_minified_50k_line_rg_branch_real_and_colon_single_file(self, tmp_path, monkeypatch):
        from tools import search_ops

        big_line = ("x" * 25000) + "NEEDLE_TOKEN" + ("y" * 24988)
        assert len(big_line) == 50000
        min_file = tmp_path / "bundle.min.js"
        min_file.write_text(big_line, encoding="utf-8")

        # Also verify single-file mode with colons (e.g. minified JSON) works under rg
        json_line = '{"alpha":"' + ("a" * 24900) + '","needle":"NEEDLE_TOKEN","omega":"' + ("z" * 25000) + '"}'
        json_file = tmp_path / "data.min.json"
        json_file.write_text(json_line, encoding="utf-8")

        orig_run = search_ops.run_cancellable_subprocess
        subproc_calls = []

        def _spy_subproc(cmd, timeout=8.0):
            subproc_calls.append(cmd)
            return orig_run(cmd, timeout=timeout)

        monkeypatch.setattr(search_ops, "run_cancellable_subprocess", _spy_subproc)

        res_dir = search_ops.grep_files("NEEDLE_TOKEN", path=str(min_file))
        assert len(subproc_calls) == 1, "Expected rg branch to invoke run_cancellable_subprocess"
        assert res_dir["count"] == 1
        assert res_dir["truncated"] is True
        txt = res_dir["matches"][0]["text"]
        assert len(txt) <= 310
        assert "NEEDLE_TOKEN" in txt

        res_json = search_ops.grep_files("NEEDLE_TOKEN", path=str(json_file))
        assert len(subproc_calls) == 2
        assert res_json["count"] == 1
        assert res_json["truncated"] is True
        assert len(res_json["matches"][0]["text"]) <= 310
        assert "NEEDLE_TOKEN" in res_json["matches"][0]["text"]

    def test_grep_files_minified_50k_line_rg_branch_mocked(self, tmp_path, monkeypatch):
        from tools import search_ops

        big_line = ("x" * 25000) + "NEEDLE_TOKEN" + ("y" * 24988)
        target = tmp_path / "minified.txt"
        target.write_text(big_line, encoding="utf-8")

        monkeypatch.setattr(search_ops.shutil, "which", lambda name: "/usr/bin/rg" if name == "rg" else None)
        monkeypatch.setattr(
            search_ops,
            "run_cancellable_subprocess",
            lambda cmd, timeout=8.0: (0, f"{target}:1:{big_line}\n", "", False, False),
        )

        res = search_ops.grep_files("NEEDLE_TOKEN", path=str(tmp_path))
        assert res["count"] == 1
        assert res["truncated"] is True
        assert len(res["matches"][0]["text"]) <= 310
        assert "NEEDLE_TOKEN" in res["matches"][0]["text"]

    def test_grep_files_minified_50k_line_python_fallback_branch(self, tmp_path, monkeypatch):
        from tools import search_ops

        big_line = ("x" * 25000) + "NEEDLE_TOKEN" + ("y" * 24988)
        target = tmp_path / "minified_py.txt"
        target.write_text(big_line, encoding="utf-8")

        monkeypatch.setattr(search_ops.shutil, "which", lambda *_a, **_kw: None)
        monkeypatch.setattr(search_ops.sys, "executable", str(tmp_path / "no_rg_bin" / "python"))

        subproc_called = False

        def _forbid_subproc(*_a, **_kw):
            nonlocal subproc_called
            subproc_called = True
            raise AssertionError("run_cancellable_subprocess must not be called in Python fallback")

        monkeypatch.setattr(search_ops, "run_cancellable_subprocess", _forbid_subproc)

        res = search_ops.grep_files("NEEDLE_TOKEN", path=str(tmp_path))
        assert not subproc_called
        assert res["count"] == 1
        assert res["truncated"] is True
        assert len(res["matches"][0]["text"]) <= 310
        assert "NEEDLE_TOKEN" in res["matches"][0]["text"]

    @pytest.mark.parametrize("use_rg", [True, False])
    def test_grep_files_30_long_lines_hard_capped_below_max_total_chars(self, tmp_path, monkeypatch, use_rg):
        from tools import search_ops

        lines = [f"MATCH_{i:02d}_" + ("Q" * 490) for i in range(30)]
        target = tmp_path / "many_long_lines.log"
        target.write_text("\n".join(lines) + "\n", encoding="utf-8")

        if use_rg:
            monkeypatch.setattr(search_ops.shutil, "which", lambda name: "/usr/bin/rg" if name == "rg" else None)
            stdout_payload = "".join(f"{target}:{idx + 1}:{line}\n" for idx, line in enumerate(lines))
            monkeypatch.setattr(
                search_ops,
                "run_cancellable_subprocess",
                lambda cmd, timeout=8.0: (0, stdout_payload, "", False, False),
            )
        else:
            monkeypatch.setattr(search_ops.shutil, "which", lambda *_a, **_kw: None)
            monkeypatch.setattr(search_ops.sys, "executable", str(tmp_path / "no_rg_bin" / "python"))

        res = search_ops.grep_files("MATCH_", path=str(tmp_path))
        assert res["truncated"] is True
        assert "note" in res
        assert str(search_ops.GREP_MAX_TOTAL_CHARS) in res["note"]
        assert 0 < res["count"] < 30

        accounted_chars = sum(len(m["file"]) + len(m["text"]) + 32 for m in res["matches"])
        assert accounted_chars <= search_ops.GREP_MAX_TOTAL_CHARS

    def test_project_tool_output_grep_files_stays_within_1000_token_budget(self):
        from tools.tool_registry import tool_registry

        tok_fn = lambda s: max(1, len(s) // 4) if s else 0
        raw = {
            "matches": [
                {"file": f"/tmp/project/file_{i}.py", "line": i + 1, "text": "M" * 10000}
                for i in range(5)
            ],
            "count": 5,
        }

        projected = tool_registry.project_tool_output("grep_files", raw, count_tokens_fn=tok_fn)
        assert projected["truncated"] is True
        serialized = json.dumps(projected, separators=(",", ":"))
        assert tok_fn(serialized) <= 1000

    def test_project_tool_output_read_file_dense_tokenizer_within_3500_token_budget(self):
        from tools.tool_registry import tool_registry

        dense_tok = lambda s: max(1, int(len(s) / 1.5)) if s else 0

        # Multi-line payload (~36k chars)
        multi_line = "\n".join(f"Line {i:04d}: " + ("D" * 110) for i in range(300))
        proj_multi = tool_registry.project_tool_output(
            "read_file", {"content": multi_line, "ok": True}, count_tokens_fn=dense_tok
        )
        assert proj_multi["truncated"] is True
        assert dense_tok(proj_multi["content"]) <= 3500
        assert dense_tok(json.dumps(proj_multi, separators=(",", ":"))) <= 3500

        # Single-line minified payload (~25k chars)
        single_line = "X" * 25000
        proj_single = tool_registry.project_tool_output(
            "read_file", {"content": single_line, "ok": True}, count_tokens_fn=dense_tok
        )
        assert proj_single["truncated"] is True
        assert dense_tok(proj_single["content"]) <= 3500
        assert dense_tok(json.dumps(proj_single, separators=(",", ":"))) <= 3500


# ─────────────────────────────────────────────────────────────────────────────
# 4. StreamProcessor Dict-Tail Handling (Async & Sync)
# ─────────────────────────────────────────────────────────────────────────────


class TestStreamProcessorDictTailFix:
    def test_async_stream_dict_tail_after_hidden_tag(self):
        from stream_processor import StreamProcessor

        tool_dict = {
            "tool_calls": [
                {
                    "id": "call_async_1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": {"path": "/tmp/a.txt"}},
                }
            ]
        }

        class _AsyncTransport:
            def call_stream(self, model_id, messages, thinking=False, tools=None):
                async def _gen():
                    yield "Checking that file now. "
                    yield "<scratchpad>internal async note</scratchpad>"
                    yield tool_dict
                return _gen()

        async def _collect():
            state = _DummyStreamState()
            events = []
            async for ev in StreamProcessor.process_stream(
                state,
                _AsyncTransport(),
                "read /tmp/a.txt",
                [{"role": "user", "content": "read /tmp/a.txt"}],
                "gemma-4-12b-qat",
                False,
                time.time(),
            ):
                events.append(ev)
            return state, events

        state, events = asyncio.run(_collect())
        assert not any(ev.get("type") == "error" for ev in events)

        visible = "".join(ev.get("content", "") for ev in events if ev.get("type") == "chunk")
        assert "Checking that file now." in visible
        assert "<scratchpad>" not in visible
        assert "internal async note" not in visible

        tc_events = [ev for ev in events if ev.get("type") == "tool_call_request"]
        assert len(tc_events) == 1
        assert tc_events[0]["tool_calls"][0]["id"] == "call_async_1"

        done_ev = next(ev for ev in events if ev.get("type") == "done")
        assert done_ev["has_tool_calls"] is True
        assert done_ev["scratchpad"] == "internal async note"
        assert state.saved_interactions == []

    @pytest.mark.parametrize("provider", ["groq", "google"])
    def test_sync_stream_dict_tail_after_hidden_tag(self, monkeypatch, provider):
        from model_registry import registry
        from stream_processor import StreamProcessor

        monkeypatch.setattr(
            registry,
            "provider_for",
            lambda mid: provider if mid == "test-sync-model" else registry.get(mid).get("provider", "groq"),
        )

        tool_dict = {
            "tool_calls": [
                {
                    "id": f"call_{provider}_1",
                    "type": "function",
                    "function": {"name": "find_files", "arguments": {"pattern": "*.py"}},
                }
            ]
        }

        class _SyncTransport:
            def call_stream(self, model_id, messages, thinking=False, tools=None):
                yield "Searching files. "
                yield f"<scratchpad>internal {provider} note</scratchpad>"
                yield tool_dict

        async def _collect():
            state = _DummyStreamState()
            events = []
            async for ev in StreamProcessor.process_stream(
                state,
                _SyncTransport(),
                "find py files",
                [{"role": "user", "content": "find py files"}],
                "test-sync-model",
                False,
                time.time(),
            ):
                events.append(ev)
            return state, events

        state, events = asyncio.run(_collect())
        assert not any(ev.get("type") == "error" for ev in events)

        visible = "".join(ev.get("content", "") for ev in events if ev.get("type") == "chunk")
        assert "Searching files." in visible
        assert "<scratchpad>" not in visible
        assert f"internal {provider} note" not in visible

        tc_events = [ev for ev in events if ev.get("type") == "tool_call_request"]
        assert len(tc_events) == 1
        assert tc_events[0]["tool_calls"][0]["id"] == f"call_{provider}_1"

        done_ev = next(ev for ev in events if ev.get("type") == "done")
        assert done_ev["has_tool_calls"] is True
        assert done_ev["scratchpad"] == f"internal {provider} note"
        assert state.saved_interactions == []


# ─────────────────────────────────────────────────────────────────────────────
# 5. LLMTransport KV Diff Diagnostic & kobold_manager _metric_tokens
# ─────────────────────────────────────────────────────────────────────────────


class TestDiagnosticsAndMetricFiltering:
    def test_llm_transport_kv_diff_logs_append_and_prefix_mutation_without_mutating_payload(
        self, monkeypatch, capsys
    ):
        import llm_transport as lt_mod

        captured_payloads = []

        class _FakeResponse:
            def raise_for_status(self):
                return None

            async def aiter_lines(self):
                yield 'data: {"choices": [{"delta": {"content": "ok"}}]}'
                yield "data: [DONE]"

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return False

        class _FakeAsyncClient:
            def __init__(self, *args, **kwargs):
                pass

            def stream(self, method, endpoint, json=None):
                captured_payloads.append(copy.deepcopy(json))
                return _FakeResponse()

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return False

        monkeypatch.setattr(lt_mod, "ensure_model_running", lambda m: True)
        monkeypatch.setattr(lt_mod, "wake_gpu_clocks", lambda lvl="high": None)
        monkeypatch.setattr(lt_mod.httpx, "AsyncClient", _FakeAsyncClient)

        msgs_2 = [
            {"role": "system", "content": "Static System Prompt"},
            {"role": "user", "content": "Turn 1"},
        ]
        msgs_4_append = msgs_2 + [
            {"role": "assistant", "content": "Reply 1"},
            {"role": "user", "content": "Turn 2"},
        ]
        msgs_4_prefix_mut = [
            {"role": "system", "content": "Static System Prompt"},
            {"role": "user", "content": "Turn 1 MUTATED"},
            {"role": "assistant", "content": "Reply 1"},
            {"role": "user", "content": "Turn 2"},
        ]

        async def _send(transport, msgs):
            async for _ in transport._call_koboldcpp_stream("gemma-4-12b-qat", msgs, thinking=False, tools=None):
                pass

        # 1. Disabled: no [KV_DIFF logs, baseline fingerprint stays None
        monkeypatch.delenv("OSIA_DEBUG_KV_DIFF", raising=False)
        t_off = lt_mod.LLMTransport(groq_key="gsk_mock_key_for_testing")
        asyncio.run(_send(t_off, msgs_2))
        asyncio.run(_send(t_off, msgs_4_append))
        out_off = capsys.readouterr().out
        assert "[KV_DIFF" not in out_off
        assert t_off._last_kobold_payload_fp is None
        payloads_off = list(captured_payloads)
        captured_payloads.clear()

        # 2. Enabled (OSIA_DEBUG_KV_DIFF=1): logs baseline, appended, identical, prefix_mutated
        monkeypatch.setenv("OSIA_DEBUG_KV_DIFF", "1")
        t_on = lt_mod.LLMTransport(groq_key="gsk_mock_key_for_testing")

        asyncio.run(_send(t_on, msgs_2))
        out_base = capsys.readouterr().out
        assert "[KV_DIFF gemma-4-12b-qat] baseline: msgs=2" in out_base

        asyncio.run(_send(t_on, msgs_4_append))
        out_app = capsys.readouterr().out
        assert "[KV_DIFF gemma-4-12b-qat] messages[2] first diff (appended, msgs 2 -> 4)" in out_app

        # Payloads sent to httpx with diagnostic enabled must match disabled payloads byte-for-byte
        assert captured_payloads == payloads_off

        asyncio.run(_send(t_on, msgs_4_append))
        out_same = capsys.readouterr().out
        assert "[KV_DIFF gemma-4-12b-qat] identical payload (msgs=4)" in out_same

        asyncio.run(_send(t_on, msgs_4_prefix_mut))
        out_mut = capsys.readouterr().out
        assert "[KV_DIFF gemma-4-12b-qat] messages[1] first diff (prefix_mutated, msgs 4 -> 4)" in out_mut

    def test_kobold_manager_metric_tokens_log_filtering(self, monkeypatch, capsys):
        import kobold_manager

        fake_model = "test-kv-kobold-model"
        port_ready = {"flag": False}
        eof_event = threading.Event()

        class _FakeStdout:
            def __init__(self, text: str):
                self._buf = io.StringIO(text)

            def readline(self):
                line = self._buf.readline()
                if line == "":
                    eof_event.set()
                return line

        sample_logs = "\n".join(
            [
                "KV buffer size = 1024.00 MiB",
                "SmartCache hit: reused 2048 tokens",
                "FastForward SWA state intact",
                "CtxLimit: 16384, Processed: 1512",
                "Input: raw user prompt that must be filtered out",
                "cache " + ("Z" * 420),
            ]
        ) + "\n"

        class _FakePopen:
            def __init__(self, *args, **kwargs):
                self.pid = 99999
                self.returncode = None
                self.stdout = _FakeStdout(sample_logs)
                port_ready["flag"] = True

            def poll(self):
                return None

        fake_cfg = {
            "provider": "koboldcpp",
            "port": 5999,
            "gguf_filename": "fake.gguf",
            "gpulayers": 50,
        }

        monkeypatch.setattr(kobold_manager, "wake_gpu_clocks", lambda *_a, **_kw: None)
        monkeypatch.setattr(kobold_manager, "is_port_in_use", lambda p: port_ready["flag"] if p == 5999 else False)
        monkeypatch.setattr(kobold_manager.Path, "exists", lambda self: True)
        monkeypatch.setattr(kobold_manager.subprocess, "Popen", _FakePopen)
        monkeypatch.setattr(kobold_manager.registry, "provider_for", lambda m: "koboldcpp" if m == fake_model else "groq")
        monkeypatch.setattr(kobold_manager.registry, "get_port", lambda m: 5999 if m == fake_model else None)
        monkeypatch.setattr(kobold_manager.registry, "get_gguf_filename", lambda m: "fake.gguf" if m == fake_model else None)
        monkeypatch.setattr(kobold_manager.registry, "get", lambda m: fake_cfg if m == fake_model else {})

        try:
            ok = kobold_manager.ensure_model_running(fake_model)
            assert ok is True
            assert eof_event.wait(timeout=2)
            # Small yield to allow final print after EOF check
            time.sleep(0.02)
        finally:
            with kobold_manager._mgmt_lock:
                kobold_manager._kobold_processes.pop(fake_model, None)
                kobold_manager._startup_events.pop(fake_model, None)
                kobold_manager._startup_results.pop(fake_model, None)

        out = capsys.readouterr().out
        assert f"[KoboldCpp {fake_model}] KV buffer size = 1024.00 MiB" in out
        assert f"[KoboldCpp {fake_model}] SmartCache hit: reused 2048 tokens" in out
        assert f"[KoboldCpp {fake_model}] FastForward SWA state intact" in out
        assert f"[KoboldCpp {fake_model}] CtxLimit: 16384, Processed: 1512" in out
        assert "raw user prompt that must be filtered out" not in out
        assert ("Z" * 420) not in out


# ─────────────────────────────────────────────────────────────────────────────
# 6. Prefix-Stable Gemma 4 Jinja Template & Launch Wiring
# ─────────────────────────────────────────────────────────────────────────────


class TestGemma4PrefixStableTemplate:
    TEMPLATE_PATH = Path(PROJECT_ROOT) / "llm_models" / "gemma4_prefix_stable.jinja"

    @classmethod
    def _load_template(cls):
        import jinja2

        env = jinja2.Environment(extensions=["jinja2.ext.loopcontrols"])

        def raise_exception(msg: str):
            raise jinja2.TemplateRuntimeError(msg)

        env.globals["raise_exception"] = raise_exception
        env.filters["tojson"] = lambda v, **kw: json.dumps(v, **kw)
        return env.from_string(cls.TEMPLATE_PATH.read_text(encoding="utf-8"))

    @staticmethod
    def _render_prompt(
        tmpl,
        messages: list[dict],
        tools: list[dict] | None = None,
        enable_thinking: bool = False,
        preserve_thinking: bool = False,
        add_generation_prompt: bool = True,
    ) -> str:
        return tmpl.render(
            messages=messages,
            tools=tools,
            enable_thinking=enable_thinking,
            preserve_thinking=preserve_thinking,
            add_generation_prompt=add_generation_prompt,
            bos_token="<bos>",
            eos_token="<eos>",
        )

    @staticmethod
    def _build_three_iter_inputs(
        assistant_text: str = "",
        assistant_thought: str = "",
    ) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
        from tools.tool_registry import tool_registry

        persona_tools = [
            "memory_query",
            "web_search",
            "fetch_url",
            "eval_math",
            "list_directory",
            "read_file",
            "find_files",
        ]
        active_tool_names = tool_registry.get_tools_for_packs(["core", "fs_read"], persona_tools)
        tools = tool_registry.get_schemas(active_tool_names)

        msgs_iter1 = [
            {"role": "system", "content": "You are Osia, a concise local desktop assistant."},
            {"role": "user", "content": "Hi Osia."},
            {"role": "assistant", "content": "Hello! How can I help you today?"},
            {"role": "user", "content": "List /home/arya/Documents/Project_OSIA and read README.md."},
        ]

        a1: dict = {
            "role": "assistant",
            "content": assistant_text,
            "tool_calls": [
                {
                    "id": "call_1_0",
                    "type": "function",
                    "function": {
                        "name": "list_directory",
                        "arguments": json.dumps({"path": "/home/arya/Documents/Project_OSIA"}),
                    },
                }
            ],
        }
        if assistant_thought:
            a1["reasoning_content"] = assistant_thought

        t1 = {
            "role": "tool",
            "tool_call_id": "call_1_0",
            "name": "list_directory",
            "content": json.dumps(
                {
                    "ok": True,
                    "path": "/home/arya/Documents/Project_OSIA",
                    "dirs": ["osia v0", "venv"],
                    "files": ["README.md"],
                }
            ),
        }
        msgs_iter2 = copy.deepcopy(msgs_iter1) + [a1, t1]

        a2: dict = {
            "role": "assistant",
            "content": assistant_text,
            "tool_calls": [
                {
                    "id": "call_2_0",
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "arguments": json.dumps({"path": "/home/arya/Documents/Project_OSIA/README.md"}),
                    },
                }
            ],
        }
        if assistant_thought:
            a2["reasoning_content"] = f"{assistant_thought} (step 2)"

        t2 = {
            "role": "tool",
            "tool_call_id": "call_2_0",
            "name": "read_file",
            "content": json.dumps(
                {
                    "ok": True,
                    "path": "/home/arya/Documents/Project_OSIA/README.md",
                    "content": "# Project OSIA\nLocal AI assistant.",
                }
            ),
        }
        msgs_iter3 = copy.deepcopy(msgs_iter2) + [a2, t2]
        return tools, msgs_iter1, msgs_iter2, msgs_iter3

    def test_scenario_a_non_thinking_empty_content_is_strict_prefix(self):
        tmpl = self._load_template()
        tools, m1, m2, m3 = self._build_three_iter_inputs(assistant_text="", assistant_thought="")

        r1 = self._render_prompt(tmpl, m1, tools=tools, enable_thinking=False, preserve_thinking=False)
        r2 = self._render_prompt(tmpl, m2, tools=tools, enable_thinking=False, preserve_thinking=False)
        r3 = self._render_prompt(tmpl, m3, tools=tools, enable_thinking=False, preserve_thinking=False)

        assert r2.startswith(r1) is True
        assert r3.startswith(r2) is True
        assert r1.endswith("<|turn>model\n<|channel>thought\n<channel|>")
        assert not r2.endswith("<turn|>\n")
        assert not r3.endswith("<turn|>\n")

    def test_scenario_b_non_thinking_pre_tool_narration_prefix_and_ordering(self):
        tmpl = self._load_template()
        tools, m1, m2, m3 = self._build_three_iter_inputs(
            assistant_text="Let me check.",
            assistant_thought="",
        )

        r1 = self._render_prompt(tmpl, m1, tools=tools, enable_thinking=False, preserve_thinking=False)
        r2 = self._render_prompt(tmpl, m2, tools=tools, enable_thinking=False, preserve_thinking=False)
        r3 = self._render_prompt(tmpl, m3, tools=tools, enable_thinking=False, preserve_thinking=False)

        assert r2.startswith(r1) is True
        assert r3.startswith(r2) is True

        iter2_suffix = r2[len(r1) :]
        assert "Let me check." in iter2_suffix
        assert iter2_suffix.index("Let me check.") < iter2_suffix.index("<|tool_call>")
        assert not r2.endswith("<turn|>\n")

        iter3_suffix = r3[len(r2) :]
        assert "Let me check." in iter3_suffix
        assert iter3_suffix.index("Let me check.") < iter3_suffix.index("<|tool_call>")
        assert not r3.endswith("<turn|>\n")

    @pytest.mark.parametrize("preserve_thinking", [True, False])
    def test_scenarios_c_and_d_thinking_enabled_prefix_stability(self, preserve_thinking: bool):
        tmpl = self._load_template()
        tools, m1, m2, m3 = self._build_three_iter_inputs(
            assistant_text="",
            assistant_thought="I should inspect the workspace directory first.",
        )

        r1 = self._render_prompt(
            tmpl, m1, tools=tools, enable_thinking=True, preserve_thinking=preserve_thinking
        )
        r2 = self._render_prompt(
            tmpl, m2, tools=tools, enable_thinking=True, preserve_thinking=preserve_thinking
        )
        r3 = self._render_prompt(
            tmpl, m3, tools=tools, enable_thinking=True, preserve_thinking=preserve_thinking
        )

        assert r2.startswith(r1) is True
        assert r3.startswith(r2) is True
        assert "<|channel>thought\nI should inspect the workspace directory first.\n<channel|>" in r2
        assert "<|channel>thought\nI should inspect the workspace directory first. (step 2)\n<channel|>" in r3

    def test_historical_completed_turns_omit_empty_thought_block(self):
        tmpl = self._load_template()
        msgs = [
            {"role": "system", "content": "You are Osia."},
            {"role": "user", "content": "Hi Osia."},
            {"role": "assistant", "content": "Hello! How can I help you today?"},
            {"role": "user", "content": "Check dir."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "list_directory", "arguments": json.dumps({"path": "/tmp"})},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "name": "list_directory", "content": json.dumps({"ok": True})},
            {"role": "assistant", "content": "All set."},
            {"role": "user", "content": "Next question."},
        ]

        rendered = self._render_prompt(tmpl, msgs, enable_thinking=False, preserve_thinking=False)
        expected_stock = (
            "<bos><|turn>system\nYou are Osia.<turn|>\n"
            "<|turn>user\nHi Osia.<turn|>\n"
            "<|turn>model\nHello! How can I help you today?<turn|>\n"
            "<|turn>user\nCheck dir.<turn|>\n"
            '<|turn>model\n<|tool_call>call:list_directory{"path": "/tmp"}<tool_call|>'
            '<|tool_response>response:list_directory{value:<|"|>{"ok": true}<|"|>}<tool_response|>'
            "All set.<turn|>\n"
            "<|turn>user\nNext question.<turn|>\n"
            "<|turn>model\n<|channel>thought\n<channel|>"
        )
        assert rendered == expected_stock
        assert rendered.count("<|channel>thought\n<channel|>") == 1

    def test_legacy_tool_responses_renders_content_after_response_and_closes_turn(self):
        tmpl = self._load_template()
        msgs = [
            {"role": "user", "content": "Check weather"},
            {
                "role": "assistant",
                "tool_calls": [{"function": {"name": "weather", "arguments": {"city": "NYC"}}}],
                "tool_responses": [{"name": "weather", "response": {"temp": 70}}],
                "content": "It is 70F.",
            },
        ]

        rendered = self._render_prompt(tmpl, msgs, enable_thinking=False, preserve_thinking=False)
        assert "<|tool_response>response:weather{temp:70}<tool_response|>It is 70F.<turn|>\n" in rendered
        assert rendered.endswith("<tool_response|>It is 70F.<turn|>\n")

    def test_kobold_launch_cmd_wires_gemma4_prefix_stable_template(self):
        import kobold_manager
        from model_registry import registry

        cfg = registry.get("gemma-4-12b-qat")
        assert cfg.get("chat_template_file") == "gemma4_prefix_stable.jinja"

        kobold_dir = Path(PROJECT_ROOT) / "llm_models"
        assert (kobold_dir / cfg["chat_template_file"]).is_file()

        cmd = kobold_manager.build_kobold_launch_cmd(
            "gemma-4-12b-qat",
            kobold_dir / "koboldcpp-linux-x64-nocuda",
            kobold_dir / cfg["gguf_filename"],
            kobold_dir,
            cfg,
        )
        assert "--chat-template-file" in cmd
        flag_idx = cmd.index("--chat-template-file")
        assert cmd[flag_idx + 1] == str(kobold_dir / "gemma4_prefix_stable.jinja")

