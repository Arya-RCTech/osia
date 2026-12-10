import re
import copy
import time
import asyncio
import concurrent.futures
from model_registry import registry
from state_manager import StateManager
from prompt_builder import PromptBuilder
from llm_transport import LLMTransport
from stream_processor import StreamProcessor, extract_message_text
from model_router import model_router, RoutingResult
from context_trimmer import context_trimmer, ContextBudget
from tools.tool_registry import tool_registry
import json

_TOOL_EXECUTOR = concurrent.futures.ThreadPoolExecutor(
    max_workers=3, thread_name_prefix="osia_tool"
)

class ContextEngine:
    def __init__(self, groq_key=None, gemini_client=None, gemini_key_ignored=None):
        print("🧠 Booting up Osia v2.0 (Modular Refactor)...")

        self.state = StateManager()
        self.transport = LLMTransport(groq_key=groq_key, gemini_client=gemini_client)
        
        self.chat_model = registry.default_chat_model()
        self.cheap_model = registry.default_cheap_model()
        if self.cheap_model in ("gemma-4-12b-qat", "OnDuty") or registry.get_port(self.cheap_model) == 5001:
            print("⚠️ Cheap model cannot be gemma-4-12b-qat (port 5001). Defaulting background summariser to gemini-3.5-flash-lite.")
            self.cheap_model = "gemini-3.5-flash-lite"
        print(f"   -> Default chat model  : {self.chat_model}")
        print(f"   -> Background model    : {self.cheap_model}")

        # Model router is a module-level singleton (already initialized)
        print(f"   -> Model Router        : {'ready' if model_router else 'unavailable'}")

        print("✅ Osia Context Engine Online.")

    @property
    def db(self): return self.state.db
    @property
    def memory(self): return self.state.memory
    @property
    def current_thread_id(self): return self.state.current_thread_id
    @current_thread_id.setter
    def current_thread_id(self, value): self.state.current_thread_id = value
    @property
    def current_persona(self): return self.state.current_persona
    @property
    def scratchpad(self): return self.state.scratchpad
    @scratchpad.setter
    def scratchpad(self, value): self.state.scratchpad = value
    @property
    def user_profile(self): return self.state.user_profile
    @property
    def conn(self): return self.state.conn
    @property
    def rolling_summary(self): return self.state.rolling_summary
    @property
    def active_session(self): return self.state.active_session

    def get_threads(self): return self.state.get_threads()
    def create_thread(self, name): return self.state.create_thread(name)
    def load_history(self, limit=50, thread_id=None): return self.state.load_history(limit=limit, thread_id=thread_id)
    def load_persona(self, persona_name): return self.state.load_persona(persona_name)
    def rename_thread(self, thread_id, new_name): return self.state.rename_thread(thread_id, new_name)
    def delete_thread(self, thread_id): return self.state.delete_thread(thread_id)
    def save_interaction(self, user_msg, ai_msg, internal_note=None, domains=None, attachments=None): return self.state.save_interaction(user_msg, ai_msg, internal_note, domains=domains, attachments=attachments)
    def switch_thread(self, new_thread_id): return self.state.switch_thread(new_thread_id)

    @staticmethod
    def _should_enable_tools(user_message: str, prompt_type: str, persona_tools: list[str] | None) -> bool:
        """
        Deprecated wrapper: determines whether any tool packs are active for this prompt.
        """
        if not persona_tools:
            return False
        active_packs = tool_registry.resolve_active_tool_packs(user_message, prompt_type, persona_tools)
        return bool(active_packs)

    def _resolve_turn_tools(
        self,
        resolved_model: str,
        user_message: str,
        prompt_type: str,
        tool_names: list[str],
        sticky_packs: list[str],
        has_active_doc: bool,
    ) -> tuple[list[str], list[str], list[str]]:
        """Resolve (fresh_packs, active_packs, active_tool_names) for a turn.

        - Local models with `dynamic_tool_packs: true` (e.g. Qwen 4 MoE) use dynamic
          domain-pack routing to keep llama-server's lazy GBNF grammar small (4-6 schemas
          instead of 22). Once a warm rcache reaches 6k+ tokens, already-cached packs are
          retained monotonically so TTL expiry never triggers a full re-prefill.
        - Other local models pin all canonical packs so Token 0 never mutates across turns.
        - Cloud models use dynamic domain-pack routing with sticky TTL.
        """
        is_local = registry.provider_for(resolved_model) in ("llama_server", "koboldcpp")
        model_cfg = registry.get(resolved_model) or {}
        is_dynamic_local = bool(is_local and model_cfg.get("dynamic_tool_packs", False))

        if is_local and tool_names and not is_dynamic_local:
            from tools.tool_registry import CANONICAL_PACK_ORDER
            fresh_packs: list[str] = []
            active_packs = list(CANONICAL_PACK_ORDER)
            active_tool_names = [
                t for t in tool_registry.get_tools_for_packs(active_packs, tool_names)
                if t != "search_tools"
            ]
            return fresh_packs, active_packs, active_tool_names

        fresh_packs = tool_registry.resolve_active_tool_packs(
            user_message, prompt_type, tool_names,
            sticky_packs=[], has_active_doc=has_active_doc,
        )
        active_packs = tool_registry.resolve_active_tool_packs(
            user_message, prompt_type, tool_names,
            sticky_packs=sticky_packs, has_active_doc=has_active_doc,
        )

        if is_dynamic_local and hasattr(self.state, "get_recurrent_prefix_cache"):
            rcache = self.state.get_recurrent_prefix_cache(self.state.current_thread_id)
            if (
                rcache
                and rcache.get("model_id") == resolved_model
                and int(rcache.get("last_n_tokens") or 0) >= 6000
            ):
                from tools.tool_registry import CANONICAL_PACK_ORDER, DEFAULT_TOOL_DOMAINS
                cached_packs = {
                    DEFAULT_TOOL_DOMAINS.get(str(t), "core")
                    for t in (rcache.get("tools_sig") or ())
                    if DEFAULT_TOOL_DOMAINS.get(str(t)) in CANONICAL_PACK_ORDER
                }
                if cached_packs:
                    merged = set(active_packs) | cached_packs
                    if "fs_write" in merged:
                        merged.add("fs_read")
                    active_packs = [p for p in CANONICAL_PACK_ORDER if p in merged]

        active_tool_names = tool_registry.get_tools_for_packs(active_packs, tool_names)
        return fresh_packs, active_packs, active_tool_names

    @staticmethod
    def _log_tool_batch_requested(iteration: int, batch_items: list[dict], turn_total_requested: int) -> None:
        """Logs requested tool names, per-turn counts, and pre-execution blocks without full schemas."""
        labels = []
        for item in batch_items:
            raw_n = item.get("raw_name") or item.get("name", "")
            eff_n = item.get("resolved_name") or item.get("name", "")
            labels.append(f"{raw_n}->{eff_n}" if raw_n != eff_n else eff_n)
        print(
            f"🔧 [Tools] Iter {iteration} | requested {len(batch_items)} tool(s) "
            f"(turn total: {turn_total_requested}): {', '.join(labels)}"
        )
        for item in batch_items:
            status = item.get("status")
            if status in ("duplicate", "validation_error"):
                err = (item.get("response") or {}).get("error", "")
                print(f"🔧 [Tool] '{item.get('name')}' {status} -> {err}")

    @staticmethod
    def _log_tool_turn_summary(turn_requested: int, turn_executed: int, tool_names: list[str]) -> None:
        """Logs end-of-turn tool call totals to console when tools were requested."""
        if turn_requested > 0:
            print(
                f"🔧 [Tools] Turn complete: {turn_executed} executed / "
                f"{turn_requested} requested [{', '.join(tool_names)}]"
            )

    @staticmethod
    def _estimate_messages_tokens(messages: list[dict], schema_tokens: int, count_tokens_fn) -> int:
        """Estimate full token footprint of a message list including reasoning, tool calls, images, and framing."""
        total = schema_tokens or 0
        for m in messages:
            total += 12  # Jinja / role / turn framing overhead per message
            txt = extract_message_text(m)
            if txt:
                total += count_tokens_fn(txt)
            c = m.get("content")
            if isinstance(c, list):
                for b in c:
                    if isinstance(b, dict) and b.get("type") == "image_url":
                        total += 560
            rc = m.get("reasoning_content")
            if isinstance(rc, str) and rc:
                total += count_tokens_fn(rc)
            tcs = m.get("tool_calls")
            if tcs:
                try:
                    total += count_tokens_fn(json.dumps(tcs, separators=(",", ":")))
                except Exception:
                    total += len(str(tcs)) // 3
        return total

    def _resolve_cheap_model_fn(self):
        """Returns the function for the cheap summariser model using dispatch_manager."""
        from dispatch_manager import dispatch_manager
        return lambda messages, model_id, max_tokens=400: dispatch_manager.call_cheap_model(
            messages, model_id, self.transport, max_tokens=max_tokens
        )

    def _count_attachment_tokens(self, images):
        """Estimate token count of all attachments including active 3-turn and pinned documents."""
        total = 0
        has_new_doc = False
        if images:
            for attachment_data in images:
                att_clean = attachment_data.split('?')[0]
                if att_clean.startswith("/attachments/documents/"):
                    has_new_doc = True
                    is_rag_query = ("mode=rag" in attachment_data)
                    is_verbatim_query = ("mode=verbatim" in attachment_data)

                    db_doc = self.state.db.get_document_by_location(att_clean)
                    is_rag = is_rag_query or (not is_verbatim_query and db_doc and (db_doc.get("approx_tokens", 0) > 16000 or db_doc.get("is_indexed")))

                    if is_rag:
                        total += 2000  # RAG budget
                    else:
                        from pathlib import Path
                        filepath = Path(__file__).parent.parent / "database" / att_clean.lstrip("/")
                        if filepath.exists():
                            try:
                                content = filepath.read_text(encoding="utf-8")
                                total += self.state.memory.count_tokens(content)
                            except Exception:
                                total += 500
                        elif db_doc:
                            total += db_doc.get("approx_tokens", 500)
                        else:
                            total += 500
                else:
                    total += 560

        # If no new document, check if a previous document is active within the 3-turn window
        if not has_new_doc:
            user_turn = 0
            for msg in reversed(self.state.active_session):
                if msg.get("role") == "user":
                    user_turn += 1
                    if user_turn <= 3:
                        msg_atts = msg.get("attachments") or []
                        doc_att = next((a for a in msg_atts if a.split('?')[0].startswith("/attachments/documents/")), None)
                        if doc_att:
                            att_clean = doc_att.split('?')[0]
                            is_rag_query = ("mode=rag" in doc_att)
                            is_verbatim_query = ("mode=verbatim" in doc_att)
                            db_doc = self.state.db.get_document_by_location(att_clean)
                            is_rag = is_rag_query or (not is_verbatim_query and db_doc and (db_doc.get("approx_tokens", 0) > 16000 or db_doc.get("is_indexed")))
                            if is_rag:
                                total += 2000
                            elif db_doc:
                                total += db_doc.get("approx_tokens", 500)
                            break

        # Check pinned document tokens
        pins = self.state.db.get_thread_pins(self.state.current_thread_id)
        if pins.get("pinned_doc_hash"):
            p_doc = self.state.db.get_document_by_hash(pins["pinned_doc_hash"])
            if p_doc:
                if p_doc.get("is_indexed") or (p_doc.get("approx_tokens", 0) > 16000):
                    total += 2000
                else:
                    total += p_doc.get("approx_tokens", 0)

        return total

    def chat(self, user_message, model_id=None, thinking=False, images=None):
        from tools.tool_cancel import reset_cancel as tool_reset_cancel
        tool_reset_cancel()

        if not model_id or model_id == "auto":
            model_id = None  # Will be routed

        # Count attachment tokens for routing decisions
        attachment_tokens = self._count_attachment_tokens(images)
        user_prompt_tokens = self.state.memory.count_tokens(user_message)
        total_tokens = user_prompt_tokens + attachment_tokens

        # --- Run model router ---
        routing_result = model_router.route(
            user_message=user_message,
            images=images,
            total_tokens=total_tokens,
            attachment_tokens=attachment_tokens,
            model_id=model_id,
        )
        resolved_model = routing_result.model_id
        if routing_result.thinking_enabled:
            thinking = True

        # Guard against sending actual image attachments to a model without vision (--mmproj)
        has_image_attachments = bool(
            images and any(
                isinstance(a, str) and not a.split("?")[0].startswith("/attachments/documents/")
                for a in images
            )
        )
        if has_image_attachments and not registry.is_multimodal(resolved_model):
            vision_fallback = next(
                (mid for mid in ("gemma-4-12b-qat", "gemini-3.8-flash", "gemma-4-31b-it") if registry.is_multimodal(mid)),
                None,
            )
            if vision_fallback:
                print(f"🖼️ [context_engine] '{resolved_model}' has no vision/mmproj — auto-routing image turn to '{vision_fallback}'.")
                resolved_model = vision_fallback
            else:
                msg = f"Model '{resolved_model}' does not support image attachments (no mmproj configured)."
                return msg, {"latency": 0, "thread_name": None, "warning": msg}

        # --- Early parallel pre-warm for local target ---
        if registry.provider_for(resolved_model) in ("llama_server", "koboldcpp"):
            import kobold_manager
            kobold_manager.start_model_async(resolved_model)

        # --- Validate if user bypass ---
        if routing_result.is_bypass:
            ok, warn = context_trimmer.validate_request(resolved_model, user_prompt_tokens, attachment_tokens)
            if not ok:
                return warn, {"latency": 0, "thread_name": None, "warning": warn}

        # --- Get context budget ---
        budget = context_trimmer.trim_rag_for_attachments(resolved_model, attachment_tokens, user_prompt_tokens)

        # --- Resolve active tools via Domain-Pack Routing ---
        has_active_doc = bool(images) or bool(self.state.active_rag_doc_hash)
        if not has_active_doc:
            user_turn = 0
            for msg in reversed(self.state.active_session):
                if msg.get("role") == "user":
                    user_turn += 1
                    if user_turn <= 3:
                        msg_atts = msg.get("attachments") or []
                        if any(a.split('?')[0].startswith("/attachments/documents/") for a in msg_atts):
                            has_active_doc = True
                            break
            if not has_active_doc:
                pins = self.state.db.get_thread_pins(self.state.current_thread_id)
                if pins.get("pinned_doc_hash"):
                    has_active_doc = True

        # Pre-hydrate disk rcache before tool pack resolution & PromptBuilder
        if (
            registry.provider_for(resolved_model) in ("llama_server", "koboldcpp")
            and hasattr(self.state, "hydrate_recurrent_prefix_cache_from_disk")
        ):
            self.state.hydrate_recurrent_prefix_cache_from_disk(
                self.state.current_thread_id, resolved_model
            )

        sticky_packs = self.state.get_sticky_tool_packs()
        tool_names = self.current_persona.get("tools", ["memory_query", "web_search", "eval_math", "music_control", "music_library"])
        fresh_packs, active_packs, active_tool_names = self._resolve_turn_tools(
            resolved_model,
            user_message,
            routing_result.prompt_type,
            tool_names,
            sticky_packs,
            has_active_doc,
        )
        tools = tool_registry.get_schemas(active_tool_names) if active_tool_names else None
        schema_tokens = tool_registry.estimate_schemas_tokens(tools, self.state.memory.count_tokens)

        # --- Build prompt ---
        messages, original_user_msg = PromptBuilder.prepare_context(
            self.state, user_message, resolved_model, self.cheap_model,
            self._resolve_cheap_model_fn(), images, budget,
            prompt_type_instruction=model_router.get_prompt_type_instruction(routing_result.prompt_type),
            transport=self.transport,
            enable_tools=bool(active_tool_names),
            active_tool_names=active_tool_names,
        )

        prompt_tokens_est = sum(
            self.state.memory.count_tokens(extract_message_text(m))
            for m in messages
        ) + schema_tokens + attachment_tokens

        # --- Filter viable fallback chain using real prompt token estimate ---
        from dispatch_manager import dispatch_manager
        models_to_try = dispatch_manager.filter_viable_chain(
            resolved_model,
            routing_result.fallbacks or [],
            estimated_tokens=prompt_tokens_est
        )
        if models_to_try:
            resolved_model = models_to_try[0]
            import kobold_manager
            kobold_manager.start_model_async(resolved_model)

        start_time = time.time()

        last_error = None
        executed_any_tool = False
        executed_ledger: dict[tuple[str, str], dict] = {}

        for try_idx, try_model in enumerate(models_to_try):
            resolved_model = try_model
            display_name = registry.get(resolved_model).get("display_name", resolved_model)
            is_kobold = registry.provider_for(resolved_model) in ("llama_server", "koboldcpp")
            sent_tools_in_turn = False
            added_limit_nudge = False
            current_messages = copy.deepcopy(messages)
            has_error = False
            iteration = 0
            MAX_TOOL_ITERATIONS = 26  # 25 tool-calling iterations + 1 synthesis-only pass
            seen_tool_calls = set()
            consecutive_duplicate_batches = 0
            force_text_only = False
            max_loops = MAX_TOOL_ITERATIONS + 1
            loop_count = 0
            turn_tools_requested = 0
            turn_tools_executed = 0
            turn_tool_names: list[str] = []
            sync_visible_parts: list[str] = []

            while (iteration < MAX_TOOL_ITERATIONS or force_text_only) and loop_count < max_loops:
                loop_count += 1
                if not force_text_only:
                    iteration += 1
                try:
                    synthesizing_only = force_text_only or iteration >= MAX_TOOL_ITERATIONS
                    if synthesizing_only:
                        active_tools = tools if (is_kobold and sent_tools_in_turn and tools) else None
                        if iteration >= MAX_TOOL_ITERATIONS and not force_text_only and not added_limit_nudge:
                            added_limit_nudge = True
                            current_messages.append({
                                "role": "user",
                                "content": "[System: Tool limit reached. Do not call any more tools. Synthesize your final answer in plain text now.]"
                            })
                    else:
                        active_tools = tools
                        if active_tools:
                            sent_tools_in_turn = True
                    raw_response = self.transport.call_sync(resolved_model, current_messages, thinking=thinking, tools=active_tools)

                    if isinstance(raw_response, dict) and "tool_calls" in raw_response and not force_text_only and iteration < MAX_TOOL_ITERATIONS:
                        iter_raw_text = str(raw_response.get("content") or "")
                        if iter_raw_text.strip():
                            iter_vis, _ = StreamProcessor._extract_scratchpad(self.state, iter_raw_text)
                            iter_vis = tool_registry.strip_gemma_tool_calls(iter_vis).strip()
                            if iter_vis:
                                sync_visible_parts.append(iter_vis)
                        tool_calls = raw_response["tool_calls"]
                        valid_tool_calls = []
                        for i, tc in enumerate(tool_calls):
                            if isinstance(tc, dict):
                                func = tc.get("function", {})
                                name = func.get("name", "")
                                if name and name != "unknown":
                                    call_id = tc.get("id") or f"call_{iteration}_{i}"
                                    args = func.get("arguments", {})
                                    if isinstance(args, str):
                                        try:
                                            args = json.loads(args)
                                        except Exception:
                                            args = tool_registry._parse_gemma_args(args)
                                    valid_tool_calls.append({
                                        "id": call_id,
                                        "name": name,
                                        "args": args
                                    })

                        if not valid_tool_calls:
                            force_text_only = True
                            current_messages.append({
                                "role": "user",
                                "content": "[System: Tool call request was invalid or empty. Please provide your answer in text.]"
                            })
                            continue

                        # First pass: pre-validation, alias coercion, duplicate & ledger replay check
                        batch_items = []
                        all_duplicates = True
                        for vtc in valid_tool_calls:
                            call_id = vtc["id"]
                            raw_name = vtc["name"]
                            raw_args = vtc["args"]

                            resolved_name, clean_args, val_error = tool_registry.validate_and_coerce_call(raw_name, raw_args)
                            eff_name = resolved_name or raw_name
                            eff_args = clean_args if clean_args is not None else raw_args
                            call_sig = (eff_name, json.dumps(eff_args, sort_keys=True))

                            if call_sig in seen_tool_calls:
                                dup_msg = (
                                    f"Duplicate tool call blocked: you already ran '{eff_name}' with these exact arguments. Use a different command or arguments to continue the task, or summarize your results if finished."
                                    if tool_registry.is_destructive(eff_name)
                                    else f"Duplicate tool call blocked: you already called '{eff_name}' with these exact arguments in this turn. Synthesize your final answer now using the results already gathered."
                                )
                                batch_items.append({
                                    "call_id": call_id,
                                    "raw_name": raw_name,
                                    "name": eff_name,
                                    "resolved_name": eff_name,
                                    "clean_args": eff_args,
                                    "call_sig": call_sig,
                                    "status": "duplicate",
                                    "response": {"error": dup_msg}
                                })
                            elif val_error is not None:
                                all_duplicates = False
                                seen_tool_calls.add(call_sig)
                                batch_items.append({
                                    "call_id": call_id,
                                    "raw_name": raw_name,
                                    "name": eff_name,
                                    "resolved_name": eff_name,
                                    "clean_args": eff_args,
                                    "call_sig": call_sig,
                                    "status": "validation_error",
                                    "response": {"error": val_error}
                                })
                            elif call_sig in executed_ledger:
                                all_duplicates = False
                                seen_tool_calls.add(call_sig)
                                batch_items.append({
                                    "call_id": call_id,
                                    "raw_name": raw_name,
                                    "name": eff_name,
                                    "resolved_name": eff_name,
                                    "clean_args": eff_args,
                                    "call_sig": call_sig,
                                    "status": "replayed",
                                    "executed": True,
                                    "result": copy.deepcopy(executed_ledger[call_sig]),
                                })
                            else:
                                all_duplicates = False
                                seen_tool_calls.add(call_sig)
                                if tool_registry.is_destructive(eff_name):
                                    batch_items.append({
                                        "call_id": call_id,
                                        "raw_name": raw_name,
                                        "name": eff_name,
                                        "resolved_name": eff_name,
                                        "clean_args": eff_args,
                                        "call_sig": call_sig,
                                        "status": "destructive"
                                    })
                                else:
                                    batch_items.append({
                                        "call_id": call_id,
                                        "raw_name": raw_name,
                                        "name": eff_name,
                                        "resolved_name": eff_name,
                                        "clean_args": eff_args,
                                        "call_sig": call_sig,
                                        "status": "safe"
                                    })

                        turn_tools_requested += len(batch_items)
                        turn_tool_names.extend(item["resolved_name"] for item in batch_items)
                        ContextEngine._log_tool_batch_requested(iteration, batch_items, turn_tools_requested)

                        assistant_tool_calls = [
                            {
                                "id": item["call_id"],
                                "type": "function",
                                "function": {
                                    "name": item["name"],
                                    "arguments": json.dumps(item["clean_args"])
                                }
                            }
                            for item in batch_items
                        ]
                        current_messages.append({
                            "role": "assistant",
                            "content": "",
                            "tool_calls": assistant_tool_calls
                        })

                        if all_duplicates:
                            consecutive_duplicate_batches += 1
                            for item in batch_items:
                                current_messages.append({
                                    "role": "tool",
                                    "tool_call_id": item["call_id"],
                                    "name": item["name"],
                                    "content": json.dumps(item["response"])
                                })
                            has_destructive_dup = any(
                                tool_registry.is_destructive(item["name"]) for item in batch_items
                            )
                            if consecutive_duplicate_batches >= 2 or not has_destructive_dup:
                                force_text_only = True
                            continue
                        consecutive_duplicate_batches = 0

                        # Execute safe batch sequentially
                        safe_batch = [item for item in batch_items if item["status"] == "safe"]
                        for item in safe_batch:
                            item["result"] = tool_registry.execute_validated_tool(item["resolved_name"], item["clean_args"])
                            executed_ledger[item["call_sig"]] = copy.deepcopy(item["result"])

                        # Execute destructive batch sequentially with safety_gate confirmation
                        destructive_batch = [item for item in batch_items if item["status"] == "destructive"]
                        executed_destructive_sigs: set[tuple[str, str]] = set()
                        any_destructive_ran = False
                        for item in destructive_batch:
                            from tools.safety_gate import create_pending_confirmation, wait_for_confirmation_sync
                            conf = create_pending_confirmation(item["resolved_name"], item["clean_args"])
                            decision = wait_for_confirmation_sync(conf["task_id"])
                            if decision != "approve":
                                print(f"🔧 [Tool] '{item['resolved_name']}' {decision} (not executed)")
                                item["executed"] = False
                                item["result"] = {"ok": False, "status": decision, "error": f"User {decision} execution of {item['resolved_name']}."}
                            else:
                                any_destructive_ran = True
                                item["result"] = tool_registry.execute_validated_tool(item["resolved_name"], item["clean_args"])
                                res_obj = item["result"]
                                res_failed = isinstance(res_obj, dict) and (
                                    res_obj.get("ok") is False
                                    or (res_obj.get("returncode") not in (None, 0))
                                )
                                if not res_failed:
                                    executed_destructive_sigs.add(item["call_sig"])
                                    executed_ledger[item["call_sig"]] = copy.deepcopy(res_obj)
                        if any_destructive_ran:
                            # State may have changed on disk/device: allow re-checking earlier read/shell commands,
                            # while keeping only this batch's successful destructive signatures to block back-to-back spam.
                            seen_tool_calls.clear()
                            seen_tool_calls.update(executed_destructive_sigs)
                            for stale_sig in list(executed_ledger.keys()):
                                if stale_sig not in executed_destructive_sigs:
                                    executed_ledger.pop(stale_sig, None)

                        # Process results and append tool responses in original order
                        new_images = []
                        for item in batch_items:
                            if item["status"] in ("duplicate", "validation_error"):
                                current_messages.append({
                                    "role": "tool",
                                    "tool_call_id": item["call_id"],
                                    "name": item["name"],
                                    "content": json.dumps(item["response"])
                                })
                            else:
                                if item.get("executed", True):
                                    turn_tools_executed += 1
                                executed_any_tool = True
                                result = item.get("result", {})
                                resolved_name = item["resolved_name"]

                                if resolved_name == "search_document" and isinstance(result, dict) and result.get("ok") and result.get("file_hash"):
                                    if hasattr(self, "state") and hasattr(self.state, "set_active_rag_doc"):
                                        self.state.set_active_rag_doc(result["file_hash"])

                                if isinstance(result, dict) and "image_base64" in result:
                                    new_images.append((result.get("path", ""), result["image_base64"]))
                                    result = {k: v for k, v in result.items() if k != "image_base64"}

                                projected = tool_registry.project_tool_output(
                                    resolved_name, result, count_tokens_fn=self.state.memory.count_tokens
                                )
                                current_messages.append({
                                    "role": "tool",
                                    "tool_call_id": item["call_id"],
                                    "name": item["name"],
                                    "content": json.dumps(projected)
                                })

                        for img_path, img_b64 in new_images:
                            current_messages.append({
                                "role": "user",
                                "content": [
                                    {"type": "text", "text": f"[Image loaded by read_file: {img_path}]"},
                                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}}
                                ]
                            })

                        continue

                    if isinstance(raw_response, dict) and "tool_calls" in raw_response and not force_text_only:
                        force_text_only = True
                        if not added_limit_nudge:
                            added_limit_nudge = True
                            current_messages.append({
                                "role": "user",
                                "content": "[System: Tool limit reached. Do not call any more tools. Synthesize your final answer in plain text now.]"
                            })
                        continue

                    if isinstance(raw_response, dict):
                        raw_response = raw_response.get("content", "") or ""
                    elif not isinstance(raw_response, str):
                        raw_response = str(raw_response or "")

                    user_visible_response, internal_note_content = StreamProcessor._extract_scratchpad(self.state, raw_response)
                    user_visible_response = tool_registry.strip_gemma_tool_calls(user_visible_response)
                    combined_sync_visible = StreamProcessor._combine_visible_response(
                        "\n\n".join(sync_visible_parts),
                        user_visible_response,
                    )
                    if not combined_sync_visible.strip() and str(raw_response).strip():
                        combined_sync_visible = "[Response ended before generating visible output (output token limit reached).]"
                    thread_name = StreamProcessor._extract_thread_title(raw_response)
                    if thread_name:
                        allow_rename = (
                            self.state.should_auto_rename_thread(self.current_thread_id)
                            if hasattr(self.state, "should_auto_rename_thread")
                            else True
                        )
                        if allow_rename:
                            self.rename_thread(self.current_thread_id, thread_name)
                        else:
                            thread_name = None
                    self.save_interaction(original_user_msg, combined_sync_visible, internal_note_content, attachments=images)

                    out_toks = dispatch_manager.count_tokens(str(raw_response), resolved_model)
                    dispatch_manager.record_usage(resolved_model, prompt_tokens_est + out_toks)

                    self.state.record_turn_tool_activity(
                        active_packs, executed_any_tool, freshly_activated_packs=fresh_packs
                    )
                    ContextEngine._log_tool_turn_summary(turn_tools_requested, turn_tools_executed, turn_tool_names)

                    return combined_sync_visible, {
                        "latency": round(time.time() - start_time, 2),
                        "thread_name": thread_name,
                        "model_id": resolved_model,
                        "display_name": display_name,
                        "prompt_type": routing_result.prompt_type,
                        "total_tokens": prompt_tokens_est + out_toks,
                    }
                except Exception as e:
                    last_error = e
                    print(f"⚠️ Model {resolved_model} sync failed: {e}")
                    has_error = True
                    break

            if not has_error:
                break

        self.state.record_turn_tool_activity(
            active_packs, executed_any_tool, freshly_activated_packs=fresh_packs
        )
        return f"Error: All fallback models failed. Last error: {last_error}", None

    async def chat_stream(self, user_message, model_id=None, thinking=False, images=None):
        import time
        t_ctx_start = time.perf_counter()
        from tools.tool_cancel import reset_cancel as tool_reset_cancel
        tool_reset_cancel()

        if not model_id or model_id == "auto":
            model_id = None  # Will be routed

        # Count attachment tokens for routing decisions
        attachment_tokens = self._count_attachment_tokens(images)
        user_prompt_tokens = self.state.memory.count_tokens(user_message)
        total_tokens = user_prompt_tokens + attachment_tokens

        # --- Run model router ---
        routing_result = model_router.route(
            user_message=user_message,
            images=images,
            total_tokens=total_tokens,
            attachment_tokens=attachment_tokens,
            model_id=model_id,
        )
        resolved_model = routing_result.model_id
        if routing_result.thinking_enabled:
            thinking = True

        print(f"⏱️ [context_engine.py] routing finished at: {time.perf_counter() - t_ctx_start:.3f}s")

        # Guard against sending actual image attachments to a model without vision (--mmproj)
        has_image_attachments = bool(
            images and any(
                isinstance(a, str) and not a.split("?")[0].startswith("/attachments/documents/")
                for a in images
            )
        )
        if has_image_attachments and not registry.is_multimodal(resolved_model):
            vision_fallback = next(
                (mid for mid in ("gemma-4-12b-qat", "gemini-3.8-flash", "gemma-4-31b-it") if registry.is_multimodal(mid)),
                None,
            )
            if vision_fallback:
                print(f"🖼️ [context_engine] '{resolved_model}' has no vision/mmproj — auto-routing image turn to '{vision_fallback}'.")
                resolved_model = vision_fallback
            else:
                yield {"type": "error", "error": f"Model '{resolved_model}' does not support image attachments (no mmproj configured)."}
                return

        # --- Early parallel pre-warm for local target ---
        if registry.provider_for(resolved_model) in ("llama_server", "koboldcpp"):
            import kobold_manager
            kobold_manager.start_model_async(resolved_model)

        # --- Validate if user bypass ---
        if routing_result.is_bypass:
            ok, warn = context_trimmer.validate_request(resolved_model, user_prompt_tokens, attachment_tokens)
            if not ok:
                yield {"type": "error", "error": warn}
                return

        # --- Get context budget ---
        budget = context_trimmer.trim_rag_for_attachments(resolved_model, attachment_tokens, user_prompt_tokens)

        # --- Resolve active tools via Domain-Pack Routing ---
        has_active_doc = bool(images) or bool(self.state.active_rag_doc_hash)
        if not has_active_doc:
            user_turn = 0
            for msg in reversed(self.state.active_session):
                if msg.get("role") == "user":
                    user_turn += 1
                    if user_turn <= 3:
                        msg_atts = msg.get("attachments") or []
                        if any(a.split('?')[0].startswith("/attachments/documents/") for a in msg_atts):
                            has_active_doc = True
                            break
            if not has_active_doc:
                pins = self.state.db.get_thread_pins(self.state.current_thread_id)
                if pins.get("pinned_doc_hash"):
                    has_active_doc = True

        # Pre-hydrate disk rcache BEFORE tool pack resolution & PromptBuilder so warm-rcache
        # pack preservation, LTM deduplication, and deferred summary watermarks work seamlessly.
        is_initial_local = registry.provider_for(resolved_model) in ("llama_server", "koboldcpp")
        if is_initial_local and hasattr(self.state, "hydrate_recurrent_prefix_cache_from_disk"):
            self.state.hydrate_recurrent_prefix_cache_from_disk(
                self.state.current_thread_id, resolved_model
            )

        sticky_packs = self.state.get_sticky_tool_packs()
        tool_names = self.current_persona.get("tools", ["memory_query", "web_search", "eval_math", "music_control", "music_library"])
        fresh_packs, active_packs, active_tool_names = self._resolve_turn_tools(
            resolved_model,
            user_message,
            routing_result.prompt_type,
            tool_names,
            sticky_packs,
            has_active_doc,
        )
        tools = tool_registry.get_schemas(active_tool_names) if active_tool_names else None
        schema_tokens = tool_registry.estimate_schemas_tokens(tools, self.state.memory.count_tokens)
        print(f"⏱️ [context_engine.py] tools fetched at: {time.perf_counter() - t_ctx_start:.3f}s (packs={active_packs}, tools={active_tool_names}, schema_tokens={schema_tokens})")

        # Mark local turn in flight so background summariser never mutates rolling_summary mid-turn
        setattr(self.state, "_local_turn_in_flight", (is_initial_local, self.state.current_thread_id))

        # --- Build prompt ---
        messages, original_user_msg = await asyncio.to_thread(
            PromptBuilder.prepare_context, self.state, user_message, resolved_model,
            self.cheap_model, self._resolve_cheap_model_fn(), images, budget,
            model_router.get_prompt_type_instruction(routing_result.prompt_type),
            self.transport,
            enable_tools=bool(active_tool_names),
            active_tool_names=active_tool_names,
        )
        print(f"⏱️ [context_engine.py] prepare_context finished at: {time.perf_counter() - t_ctx_start:.3f}s")

        # --- Emit initial prompt token estimate (refined below once rcache payload is finalized) ---
        prompt_tokens_est = self._estimate_messages_tokens(
            messages, schema_tokens, self.state.memory.count_tokens
        ) + attachment_tokens
        initial_max_ctx = registry.max_context_tokens(resolved_model)
        yield {
            "type": "token_usage",
            "model_id": resolved_model,
            "active_tokens": prompt_tokens_est,
            "max_context_tokens": initial_max_ctx,
            "prompt_tokens": prompt_tokens_est,
            "schema_tokens": schema_tokens,
            "attachment_tokens": attachment_tokens,
            "rag_budget": budget.rag_budget,
            "total_tokens": prompt_tokens_est,
        }

        start_time = time.time()
        
        from dispatch_manager import dispatch_manager
        models_to_try = dispatch_manager.filter_viable_chain(
            resolved_model,
            routing_result.fallbacks or [],
            estimated_tokens=prompt_tokens_est
        )
        if not models_to_try:
            display_name = registry.get(resolved_model).get("display_name", resolved_model)
            self.state.record_turn_tool_activity(
                active_packs, False, freshly_activated_packs=fresh_packs
            )
            yield {"type": "error", "error": "No viable model available."}
            yield {
                "type": "done",
                "latency": round(time.time() - start_time, 2),
                "thread_name": None,
                "scratchpad": None,
                "has_tool_calls": False,
                "model_id": resolved_model,
                "display_name": display_name,
                "prompt_type": routing_result.prompt_type,
                "prompt_tokens": prompt_tokens_est,
                "output_tokens": 0,
                "total_tokens": prompt_tokens_est,
            }
            return

        resolved_model = models_to_try[0]
        import kobold_manager
        kobold_manager.start_model_async(resolved_model)
        
        # If router primary was skipped due to TPM exhaustion or cooldown, notify UI
        display_name = registry.get(resolved_model).get("display_name", resolved_model)
        yield {
            "type": "model_selected",
            "model_id": resolved_model,
            "display_name": display_name,
            "prompt_type": routing_result.prompt_type,
            "difficulty": routing_result.difficulty,
            "is_auto": not routing_result.is_bypass,
        }

        last_error = None
        executed_any_tool = False
        executed_ledger: dict[tuple[str, str], dict] = {}
        yielded_any_chunk = False
        loop = asyncio.get_running_loop()
        turn_visible_parts: list[str] = []
        turn_saved = False

        def _joined_turn_visible(extra: str = "") -> str:
            parts = [p.strip() for p in turn_visible_parts if isinstance(p, str) and p.strip()]
            if extra and extra.strip():
                parts.append(extra.strip())
            return "\n\n".join(parts)

        def _persist_partial_turn(reason: str, extra: str = "") -> None:
            nonlocal turn_saved
            if turn_saved:
                return
            combined = _joined_turn_visible(extra)
            if combined.strip():
                try:
                    self.save_interaction(original_user_msg, combined, None, attachments=images)
                    turn_saved = True
                    print(f"💾 [context_engine] Persisted partial visible response ({len(combined)} chars) on {reason}.")
                except Exception as save_err:
                    print(f"⚠️ [context_engine] Failed to persist partial response on {reason}: {save_err}")

        for try_idx, try_model in enumerate(models_to_try):
            resolved_model = try_model
            display_name = registry.get(resolved_model).get("display_name", resolved_model)

            if try_idx > 0:
                print(f"🔄 Falling back to {resolved_model}...")
                if yielded_any_chunk:
                    yield {"type": "reset"}
                    yielded_any_chunk = False
                    turn_visible_parts.clear()
                yield {
                    "type": "model_selected",
                    "model_id": resolved_model,
                    "display_name": display_name,
                    "prompt_type": routing_result.prompt_type,
                    "difficulty": routing_result.difficulty,
                    "is_auto": not routing_result.is_bypass,
                }

            has_error = False
            is_kobold = registry.provider_for(resolved_model) in ("llama_server", "koboldcpp")
            model_cfg = registry.get(resolved_model)
            is_dynamic_local_tools = bool(is_kobold and model_cfg.get("dynamic_tool_packs", False))
            # Enable immutable prefix caching for ALL local KoboldCpp models (Gemma 4 + Bonsai)
            # so prior user turns never shrink when RAG/scratchpad changes, and toggling Think
            # or running multi-step tool calls never invalidates the prefix.
            is_recurrent_kobold = bool(is_kobold and model_cfg.get("recurrent_prefix_cache", True))
            current_messages = copy.deepcopy(messages)
            current_tools_sig = tuple(active_tool_names)
            active_payload_toks: int | None = None
            if (
                is_recurrent_kobold
                and len(current_messages) >= 2
                and current_messages[0].get("role") == "system"
                and hasattr(self.state, "get_recurrent_prefix_cache")
            ):
                rcache = self.state.get_recurrent_prefix_cache(self.state.current_thread_id)
                if not rcache or rcache.get("model_id") != resolved_model:
                    if hasattr(self.state, "hydrate_recurrent_prefix_cache_from_disk"):
                        rcache = self.state.hydrate_recurrent_prefix_cache_from_disk(
                            self.state.current_thread_id, resolved_model
                        )
                    else:
                        try:
                            import llama_server_manager
                            if llama_server_manager.is_llama_server_enabled():
                                disk_rcache = llama_server_manager.load_slot_rcache_sidecar(
                                    self.state.current_thread_id, resolved_model
                                )
                                if disk_rcache:
                                    rcache = disk_rcache
                        except Exception:
                            pass
                if (
                    rcache
                    and rcache.get("model_id") == resolved_model
                    and rcache.get("system") == current_messages[0].get("content")
                    and rcache.get("tools_sig") == current_tools_sig
                    and len(rcache.get("messages", [])) < 120
                ):
                    cached_msgs = list(rcache["messages"])
                    # Append any intervening cross-model turns persisted in SQLite after this
                    # model's slot was saved so switching models mid-thread never drops history!
                    delta_msgs: list[dict] = []
                    saved_msg_id = rcache.get("last_db_msg_id")
                    skip_stale_legacy = False
                    try:
                        conn = getattr(getattr(self.state, "db", None), "conn", None)
                        if conn is not None:
                            if isinstance(saved_msg_id, int):
                                rows = conn.execute(
                                    "SELECT role, content FROM chat_history WHERE thread_id = ? AND id > ? ORDER BY id ASC",
                                    (self.state.current_thread_id, saved_msg_id),
                                ).fetchall()
                                for r_role, r_content in rows:
                                    role_str = "assistant" if r_role in ("assistant", "model") else "user"
                                    text_val = str(r_content or "")
                                    if role_str == "assistant":
                                        text_val = re.sub(
                                            r"<think>.*?</think>|<\|channel>thought.*?<channel\|>|<(?:internal_)?scratchpad>.*?</(?:internal_)?scratchpad>",
                                            "",
                                            text_val,
                                            flags=re.DOTALL | re.IGNORECASE,
                                        ).strip()
                                    delta_msgs.append({"role": role_str, "content": text_val})
                                if delta_msgs:
                                    print(
                                        f"🔄 [slot_cache] Appended {len(delta_msgs)} intervening cross-model "
                                        f"message(s) after restored prefix for {resolved_model}"
                                    )
                            else:
                                # Legacy sidecar from before last_db_msg_id tracking: skip if DB moved ahead
                                cur_max = conn.execute(
                                    "SELECT COALESCE(MAX(id), 0) FROM chat_history WHERE thread_id = ?",
                                    (self.state.current_thread_id,),
                                ).fetchone()
                                if cur_max and cur_max[0] > 0 and len(cached_msgs) < len(self.state.active_session):
                                    skip_stale_legacy = True
                    except Exception:
                        pass

                    if not skip_stale_legacy:
                        combined_prefix = copy.deepcopy(cached_msgs) + delta_msgs
                        candidate_messages = [current_messages[0]] + combined_prefix + [current_messages[-1]]
                        est_full_toks = self._estimate_messages_tokens(
                            candidate_messages, schema_tokens, self.state.memory.count_tokens
                        )
                        server_base_toks = int(rcache.get("last_n_tokens") or 0)
                        if server_base_toks > 0:
                            delta_turn_toks = self._estimate_messages_tokens(
                                delta_msgs + [current_messages[-1]], 0, self.state.memory.count_tokens
                            )
                            prospective_toks = max(est_full_toks, server_base_toks + delta_turn_toks)
                        else:
                            prospective_toks = est_full_toks

                        max_ctx = registry.max_context_tokens(resolved_model)
                        rollover_limit = min(int(max_ctx * 0.72), max(8192, max_ctx - 8192))
                        if prospective_toks < rollover_limit:
                            current_messages = candidate_messages
                            active_payload_toks = prospective_toks
                            try:
                                import qwen4_profile
                                if (
                                    qwen4_profile.is_qwen4_model(resolved_model, model_cfg)
                                    and rcache.get("thinking") is not None
                                    and bool(rcache.get("thinking")) != bool(thinking)
                                ):
                                    print(
                                        f"⚠️ [qwen4] Think toggled ({bool(rcache.get('thinking'))}→{bool(thinking)}) "
                                        f"on warm prefix (~{prospective_toks} tok); Qwen 4's native template mutates "
                                        "'Reasoning effort' at Token 0, triggering a full re-prefill."
                                    )
                            except Exception:
                                pass
                        else:
                            print(
                                f"🔄 [rcache] Rolling over context for {resolved_model} "
                                f"(projected={prospective_toks} >= limit={rollover_limit}, max_ctx={max_ctx})"
                            )
                            if hasattr(self.state, "clear_recurrent_prefix_cache"):
                                self.state.clear_recurrent_prefix_cache(self.state.current_thread_id)
            setattr(self.transport, "_active_thread_id", self.state.current_thread_id)
            max_ctx_for_loop = registry.max_context_tokens(resolved_model)
            loop_ctx_soft_limit = max(4096, max_ctx_for_loop - 4096)
            final_payload_toks = active_payload_toks if (active_payload_toks is not None and active_payload_toks > 0) else self._estimate_messages_tokens(
                current_messages, schema_tokens, self.state.memory.count_tokens
            )
            yield {
                "type": "token_usage",
                "model_id": resolved_model,
                "active_tokens": final_payload_toks,
                "max_context_tokens": max_ctx_for_loop,
                "prompt_tokens": final_payload_toks,
                "total_tokens": final_payload_toks,
                "source": "payload",
            }
            iteration = 0
            MAX_TOOL_ITERATIONS = 26  # 25 tool-calling iterations + 1 synthesis-only pass
            seen_tool_calls = set()
            consecutive_duplicate_batches = 0
            web_sources: list[dict] = []
            seen_source_urls: set[str] = set()
            force_text_only = False
            max_loops = MAX_TOOL_ITERATIONS + 1
            loop_count = 0
            turn_tools_requested = 0
            turn_tools_executed = 0
            turn_tool_names: list[str] = []
            sync_visible_parts: list[str] = []
            sent_tools_in_turn = False
            added_limit_nudge = False

            while (iteration < MAX_TOOL_ITERATIONS or force_text_only) and loop_count < max_loops:
                loop_count += 1
                if not force_text_only:
                    iteration += 1
                tool_call_requests = []
                assistant_content = ""
                synthesizing_only = force_text_only or iteration >= MAX_TOOL_ITERATIONS
                allow_tool_parsing = not synthesizing_only
                if synthesizing_only:
                    active_tools = tools if (is_kobold and sent_tools_in_turn and tools) else None
                    if iteration >= MAX_TOOL_ITERATIONS and not force_text_only and not added_limit_nudge:
                        added_limit_nudge = True
                        current_messages.append({
                            "role": "user",
                            "content": "[System: Tool limit reached. Do not call any more tools. Synthesize your final answer in plain text now.]"
                        })
                else:
                    active_tools = tools
                    if active_tools:
                        sent_tools_in_turn = True

                async for chunk in StreamProcessor.process_stream(
                    self.state, self.transport, original_user_msg, current_messages, resolved_model,
                    thinking, start_time, tools=active_tools, attachments=images,
                    allow_tool_parsing=allow_tool_parsing, schema_tokens=(schema_tokens if active_tools else 0),
                    prior_visible_text=_joined_turn_visible(),
                ):
                    if isinstance(chunk, dict):
                        c_type = chunk.get("type")

                        if c_type == "error":
                            has_error = True
                            last_error = chunk.get("error", "Unknown error")
                            partial_vis = chunk.pop("_partial_visible", None)
                            if isinstance(partial_vis, str) and partial_vis.strip():
                                turn_visible_parts.append(partial_vis.strip())
                            print(f"⚠️ Model {resolved_model} stream failed: {last_error}")
                            break

                        if c_type == "tool_call_request":
                            calls = chunk.get("tool_calls", [])
                            if isinstance(calls, list):
                                tool_call_requests.extend(calls)
                            continue

                        if c_type == "chunk":
                            yielded_any_chunk = True
                            assistant_content += str(chunk.get("content", ""))

                        if c_type == "done":
                            raw_final_resp = chunk.pop("_raw_response", None)
                            iter_visible_resp = chunk.pop("_visible_response", None)
                            if chunk.pop("_saved", False):
                                turn_saved = True
                            if not chunk.get("has_tool_calls"):
                                if is_recurrent_kobold and isinstance(raw_final_resp, str) and current_messages:
                                    r_matches = re.findall(
                                        r"<\|?channel>thought\s*(.*?)\s*<channel\|>",
                                        raw_final_resp,
                                        flags=re.DOTALL | re.IGNORECASE,
                                    )
                                    clean_raw = re.sub(
                                        r"<\|?channel>thought.*?<channel\|>",
                                        "",
                                        raw_final_resp,
                                        flags=re.DOTALL | re.IGNORECASE,
                                    )
                                    clean_raw = re.sub(
                                        r"</?channel\|?>|<\|?channel>(?:t(?:h(?:o(?:u(?:g(?:h(?:t)?)?)?)?)?)?)?",
                                        "",
                                        clean_raw,
                                        flags=re.IGNORECASE,
                                    ).strip()
                                    final_reasoning = "\n".join(m.strip() for m in r_matches if m.strip())
                                    final_asst_msg: dict = {"role": "assistant", "content": clean_raw}
                                    # Always preserve emitted reasoning_content for prefix-stable recurrent models
                                    # (even when UI thinking toggle is off, e.g. Bonsai thinking_level='medium')
                                    if final_reasoning:
                                        final_asst_msg["reasoning_content"] = final_reasoning
                                    if hasattr(self.state, "set_recurrent_prefix_cache"):
                                        cached_turn_msgs = copy.deepcopy(current_messages[1:]) + [final_asst_msg]
                                        sys_text = str(current_messages[0].get("content", ""))
                                        last_db_msg_id: int | None = None
                                        try:
                                            conn = getattr(getattr(self.state, "db", None), "conn", None)
                                            if conn is not None:
                                                row = conn.execute(
                                                    "SELECT COALESCE(MAX(id), 0) FROM chat_history WHERE thread_id = ?",
                                                    (self.state.current_thread_id,),
                                                ).fetchone()
                                                if row is not None:
                                                    last_db_msg_id = int(row[0])
                                        except Exception:
                                            pass
                                        last_n_tokens = getattr(self.transport, "_last_local_n_tokens", None)
                                        if not isinstance(last_n_tokens, int) or last_n_tokens <= 0:
                                            last_n_tokens = self._estimate_messages_tokens(
                                                [current_messages[0]] + cached_turn_msgs,
                                                schema_tokens,
                                                self.state.memory.count_tokens,
                                            )
                                        self.state.set_recurrent_prefix_cache(
                                            self.state.current_thread_id,
                                            resolved_model,
                                            sys_text,
                                            cached_turn_msgs,
                                            thinking,
                                            tools_sig=current_tools_sig,
                                            last_db_msg_id=last_db_msg_id,
                                            last_n_tokens=last_n_tokens,
                                        )
                                        try:
                                            import llama_server_manager
                                            port = registry.get_port(resolved_model)
                                            if port and llama_server_manager.is_llama_server_enabled():
                                                llama_server_manager.save_slot_async(
                                                    resolved_model,
                                                    port,
                                                    self.state.current_thread_id,
                                                    rcache_payload={
                                                        "model_id": resolved_model,
                                                        "system": sys_text,
                                                        "messages": cached_turn_msgs,
                                                        "thinking": thinking,
                                                        "tools_sig": list(current_tools_sig),
                                                        "last_db_msg_id": last_db_msg_id,
                                                        "last_n_tokens": last_n_tokens,
                                                    },
                                                )
                                        except Exception:
                                            pass
                                elif hasattr(self.state, "clear_recurrent_prefix_cache"):
                                    self.state.clear_recurrent_prefix_cache(self.state.current_thread_id)
                                # Inject routing info and authoritative active context window into done event
                                raw_out_toks = chunk.get("output_tokens", 0)
                                out_toks_int = raw_out_toks if isinstance(raw_out_toks, int) else 0
                                server_final_n = getattr(self.transport, "_last_local_n_tokens", None) if is_kobold else None
                                if isinstance(server_final_n, int) and server_final_n > 0:
                                    final_active_ctx = server_final_n
                                else:
                                    final_active_ctx = self._estimate_messages_tokens(
                                        current_messages,
                                        schema_tokens if active_tools else 0,
                                        self.state.memory.count_tokens,
                                    ) + out_toks_int
                                chunk["model_id"] = resolved_model  # type: ignore
                                chunk["display_name"] = display_name  # type: ignore
                                chunk["prompt_type"] = routing_result.prompt_type  # type: ignore
                                chunk["active_tokens"] = final_active_ctx  # type: ignore
                                chunk["max_context_tokens"] = max_ctx_for_loop  # type: ignore
                                chunk["prompt_tokens"] = max(0, final_active_ctx - out_toks_int)  # type: ignore
                                chunk["total_tokens"] = final_active_ctx  # type: ignore
                                if web_sources:
                                    chunk["sources"] = list(web_sources)  # type: ignore
                                yield chunk
                                self.state.record_turn_tool_activity(
                                    active_packs, executed_any_tool, freshly_activated_packs=fresh_packs
                                )
                                ContextEngine._log_tool_turn_summary(turn_tools_requested, turn_tools_executed, turn_tool_names)
                                return
                            else:
                                vis_part = (
                                    iter_visible_resp.strip()
                                    if isinstance(iter_visible_resp, str) and iter_visible_resp.strip()
                                    else assistant_content.strip()
                                )
                                if vis_part:
                                    turn_visible_parts.append(vis_part)
                                if isinstance(raw_final_resp, str) and raw_final_resp:
                                    assistant_content = raw_final_resp
                                break

                    if not has_error:
                        yield chunk

                if has_error:
                    break # Break out of tool call loop, try next fallback model

                if not tool_call_requests:
                    force_text_only = True
                    continue

                # Filter out empty or unknown tool calls and parse string args
                valid_tool_calls = []
                for i, tc in enumerate(tool_call_requests):
                    if isinstance(tc, dict):
                        func = tc.get("function", {})
                        name = func.get("name", "")
                        if name and name != "unknown":
                            call_id = tc.get("id") or f"call_{iteration}_{i}"
                            raw_args_val = func.get("arguments", {})
                            raw_args_from_transport = func.get("raw_arguments")
                            if isinstance(raw_args_from_transport, str) and raw_args_from_transport.strip():
                                raw_args_str = raw_args_from_transport
                            elif isinstance(raw_args_val, str):
                                raw_args_str = raw_args_val
                            else:
                                raw_args_str = json.dumps(raw_args_val)
                            args = raw_args_val
                            if isinstance(args, str):
                                try:
                                    args = json.loads(args)
                                except Exception:
                                    args = tool_registry._parse_gemma_args(args)
                            valid_tool_calls.append({
                                "id": call_id,
                                "name": name,
                                "args": args,
                                "raw_args_str": raw_args_str,
                            })

                if not valid_tool_calls:
                    force_text_only = True
                    current_messages.append({
                        "role": "user",
                        "content": "[System: Tool call request was invalid or empty. Please provide your answer in text.]"
                    })
                    continue

                # First pass: pre-validation, alias coercion, duplicate & ledger replay check
                batch_items = []
                all_duplicates = True
                for vtc in valid_tool_calls:
                    call_id = vtc["id"]
                    raw_name = vtc["name"]
                    raw_args = vtc["args"]
                    raw_args_str = vtc.get("raw_args_str")

                    resolved_name, clean_args, val_error = tool_registry.validate_and_coerce_call(raw_name, raw_args)
                    eff_name = resolved_name or raw_name
                    eff_args = clean_args if clean_args is not None else raw_args
                    call_sig = (eff_name, json.dumps(eff_args, sort_keys=True))

                    if call_sig in seen_tool_calls:
                        dup_msg = (
                            f"Duplicate tool call blocked: you already ran '{eff_name}' with these exact arguments. Use a different command or arguments to continue the task, or summarize your results if finished."
                            if tool_registry.is_destructive(eff_name)
                            else f"Duplicate tool call blocked: you already called '{eff_name}' with these exact arguments in this turn. Synthesize your final answer now using the results already gathered."
                        )
                        batch_items.append({
                            "call_id": call_id,
                            "raw_name": raw_name,
                            "raw_args_str": raw_args_str,
                            "name": eff_name,
                            "resolved_name": eff_name,
                            "clean_args": eff_args,
                            "call_sig": call_sig,
                            "status": "duplicate",
                            "response": {"error": dup_msg}
                        })
                    elif val_error is not None:
                        all_duplicates = False
                        seen_tool_calls.add(call_sig)
                        batch_items.append({
                            "call_id": call_id,
                            "raw_name": raw_name,
                            "raw_args_str": raw_args_str,
                            "name": eff_name,
                            "resolved_name": eff_name,
                            "clean_args": eff_args,
                            "call_sig": call_sig,
                            "status": "validation_error",
                            "response": {"error": val_error}
                        })
                    elif call_sig in executed_ledger:
                        all_duplicates = False
                        seen_tool_calls.add(call_sig)
                        batch_items.append({
                            "call_id": call_id,
                            "raw_name": raw_name,
                            "raw_args_str": raw_args_str,
                            "name": eff_name,
                            "resolved_name": eff_name,
                            "clean_args": eff_args,
                            "call_sig": call_sig,
                            "status": "replayed",
                            "executed": True,
                            "result": copy.deepcopy(executed_ledger[call_sig]),
                        })
                    else:
                        all_duplicates = False
                        seen_tool_calls.add(call_sig)
                        if tool_registry.is_destructive(eff_name):
                            batch_items.append({
                                "call_id": call_id,
                                "raw_name": raw_name,
                                "raw_args_str": raw_args_str,
                                "name": eff_name,
                                "resolved_name": eff_name,
                                "clean_args": eff_args,
                                "call_sig": call_sig,
                                "status": "destructive"
                            })
                        else:
                            batch_items.append({
                                "call_id": call_id,
                                "raw_name": raw_name,
                                "raw_args_str": raw_args_str,
                                "name": eff_name,
                                "resolved_name": eff_name,
                                "clean_args": eff_args,
                                "call_sig": call_sig,
                                "status": "safe"
                            })

                turn_tools_requested += len(batch_items)
                turn_tool_names.extend(item["resolved_name"] for item in batch_items)
                ContextEngine._log_tool_batch_requested(iteration, batch_items, turn_tools_requested)

                # Standard OpenAI tool_calls structure for assistant message (preserving reasoning in thinking turns)
                thought_matches = re.findall(
                    r"<\|?channel>thought\s*(.*?)\s*<channel\|>",
                    assistant_content,
                    flags=re.DOTALL | re.IGNORECASE,
                )
                clean_assistant_content = re.sub(
                    r"<\|?channel>thought.*?<channel\|>",
                    "",
                    assistant_content,
                    flags=re.DOTALL | re.IGNORECASE,
                )
                unclosed_thought = re.search(
                    r"<\|?channel>thought\s*(.*)$",
                    clean_assistant_content,
                    flags=re.DOTALL | re.IGNORECASE,
                )
                if unclosed_thought:
                    if unclosed_thought.group(1).strip():
                        thought_matches.append(unclosed_thought.group(1))
                    clean_assistant_content = clean_assistant_content[: unclosed_thought.start()]
                assistant_reasoning = "\n".join(m.strip() for m in thought_matches if m.strip())
                clean_assistant_content = re.sub(
                    r"</?channel\|?>|<\|?channel>(?:t(?:h(?:o(?:u(?:g(?:h(?:t)?)?)?)?)?)?)?",
                    "",
                    clean_assistant_content,
                    flags=re.IGNORECASE,
                ).strip()
                assistant_tool_calls = [
                    {
                        "id": item["call_id"],
                        "type": "function",
                        "function": {
                            "name": item.get("raw_name") or item["name"],
                            "arguments": item.get("raw_args_str") if item.get("raw_args_str") is not None else json.dumps(item["clean_args"])
                        }
                    }
                    for item in batch_items
                ]
                assistant_msg: dict = {
                    "role": "assistant",
                    "content": clean_assistant_content,
                    "tool_calls": assistant_tool_calls,
                }
                if assistant_reasoning:
                    assistant_msg["reasoning_content"] = assistant_reasoning
                current_messages.append(assistant_msg)

                if all_duplicates:
                    consecutive_duplicate_batches += 1
                    for item in batch_items:
                        current_messages.append({
                            "role": "tool",
                            "tool_call_id": item["call_id"],
                            "name": item["name"],
                            "content": json.dumps(item["response"])
                        })
                    has_destructive_dup = any(
                        tool_registry.is_destructive(item["name"]) for item in batch_items
                    )
                    if consecutive_duplicate_batches >= 2 or not has_destructive_dup:
                        force_text_only = True
                    continue
                consecutive_duplicate_batches = 0

                # Safe batch execution: concurrently via bounded _TOOL_EXECUTOR (cancellable)
                from tools.tool_cancel import is_cancelled as tool_is_cancelled, request_cancel as tool_request_cancel

                safe_batch = [item for item in batch_items if item["status"] == "safe"]
                if safe_batch:
                    for item in safe_batch:
                        yield {"type": "tool_call", "name": item["name"], "status": "executing"}
                    try:
                        safe_results = await asyncio.gather(*(
                            loop.run_in_executor(
                                _TOOL_EXECUTOR,
                                tool_registry.execute_validated_tool,
                                item["resolved_name"],
                                item["clean_args"],
                            )
                            for item in safe_batch
                        ))
                    except asyncio.CancelledError:
                        tool_request_cancel()
                        _persist_partial_turn("cancel_safe_tool")
                        raise
                    if tool_is_cancelled():
                        _persist_partial_turn("cancel_safe_tool")
                        return
                    for item, res in zip(safe_batch, safe_results):
                        item["result"] = res
                        executed_ledger[item["call_sig"]] = copy.deepcopy(res)
                        yield {"type": "tool_call", "name": item["name"], "status": "completed"}

                # Destructive batch execution: sequentially with safety_gate confirmation (cancellable)
                destructive_batch = [item for item in batch_items if item["status"] == "destructive"]
                executed_destructive_sigs: set[tuple[str, str]] = set()
                any_destructive_ran = False
                for item in destructive_batch:
                    if tool_is_cancelled():
                        _persist_partial_turn("cancel_destructive_tool")
                        return
                    from tools.safety_gate import create_pending_confirmation, wait_for_confirmation
                    conf = create_pending_confirmation(item["resolved_name"], item["clean_args"])
                    yield {
                        "type": "confirm",
                        "task_id": conf["task_id"],
                        "action": item["resolved_name"],
                        "args": item["clean_args"],
                        "preview": conf["preview"],
                    }
                    try:
                        decision = await wait_for_confirmation(conf["task_id"])
                    except asyncio.CancelledError:
                        tool_request_cancel()
                        _persist_partial_turn("cancel_confirm_wait")
                        raise
                    if tool_is_cancelled():
                        _persist_partial_turn("cancel_confirm_wait")
                        return
                    if decision != "approve":
                        print(f"🔧 [Tool] '{item['resolved_name']}' {decision} (not executed)")
                        item["executed"] = False
                        yield {"type": "tool_call", "name": item["name"], "status": "denied"}
                        item["result"] = {"ok": False, "status": decision, "error": f"User {decision} execution of {item['resolved_name']}."}
                    else:
                        any_destructive_ran = True
                        yield {"type": "tool_call", "name": item["name"], "status": "executing"}
                        try:
                            item["result"] = await loop.run_in_executor(
                                _TOOL_EXECUTOR,
                                tool_registry.execute_validated_tool,
                                item["resolved_name"],
                                item["clean_args"],
                            )
                        except asyncio.CancelledError:
                            tool_request_cancel()
                            _persist_partial_turn("cancel_destructive_exec")
                            raise
                        if tool_is_cancelled():
                            _persist_partial_turn("cancel_destructive_exec")
                            return
                        res_obj = item["result"]
                        res_failed = isinstance(res_obj, dict) and (
                            res_obj.get("ok") is False
                            or (res_obj.get("returncode") not in (None, 0))
                        )
                        if not res_failed:
                            executed_destructive_sigs.add(item["call_sig"])
                            executed_ledger[item["call_sig"]] = copy.deepcopy(res_obj)
                        yield {"type": "tool_call", "name": item["name"], "status": "completed"}
                if any_destructive_ran:
                    # State may have changed on disk/device: allow re-checking earlier read/shell commands,
                    # while keeping only this batch's successful destructive signatures to block back-to-back spam.
                    seen_tool_calls.clear()
                    seen_tool_calls.update(executed_destructive_sigs)
                    for stale_sig in list(executed_ledger.keys()):
                        if stale_sig not in executed_destructive_sigs:
                            executed_ledger.pop(stale_sig, None)

                # Process results and append tool responses in original order
                new_images = []
                batch_added_toks = 0
                server_n_toks_pre = getattr(self.transport, "_last_local_n_tokens", 0) or 0
                est_ctx_pre = self._estimate_messages_tokens(
                    current_messages, schema_tokens, self.state.memory.count_tokens
                )
                running_ctx_toks = max(est_ctx_pre, server_n_toks_pre)

                for item in batch_items:
                    if item["status"] in ("duplicate", "validation_error"):
                        err_json = json.dumps(item["response"])
                        batch_added_toks += self.state.memory.count_tokens(err_json) + 12
                        running_ctx_toks += self.state.memory.count_tokens(err_json) + 12
                        current_messages.append({
                            "role": "tool",
                            "tool_call_id": item["call_id"],
                            "name": item["name"],
                            "content": err_json
                        })
                    else:
                        if item.get("executed", True):
                            turn_tools_executed += 1
                        executed_any_tool = True
                        result = item.get("result", {})
                        resolved_name = item["resolved_name"]

                        if resolved_name == "search_document" and isinstance(result, dict) and result.get("ok") and result.get("file_hash"):
                            if hasattr(self, "state") and hasattr(self.state, "set_active_rag_doc"):
                                self.state.set_active_rag_doc(result["file_hash"])

                        if resolved_name == "search_tools" and isinstance(result, dict) and result.get("matched_packs"):
                            from tools.tool_registry import CANONICAL_PACK_ORDER
                            discovered = [p for p in result["matched_packs"] if p in CANONICAL_PACK_ORDER]
                            if discovered:
                                merged = set(active_packs) | set(discovered)
                                if "fs_write" in merged:
                                    merged.add("fs_read")
                                active_packs = [p for p in CANONICAL_PACK_ORDER if p in merged]
                                fresh_packs = list(dict.fromkeys(list(fresh_packs) + discovered))
                                if (not is_kobold) or is_dynamic_local_tools:
                                    active_tool_names = tool_registry.get_tools_for_packs(active_packs, tool_names)
                                    tools = tool_registry.get_schemas(active_tool_names) if active_tool_names else tools
                                    current_tools_sig = tuple(active_tool_names)
                                    schema_tokens = tool_registry.estimate_schemas_tokens(tools, self.state.memory.count_tokens)

                        if isinstance(result, dict) and "image_base64" in result:
                            new_images.append((result.get("path", ""), result["image_base64"]))
                            result = {k: v for k, v in result.items() if k != "image_base64"}

                        if isinstance(result, dict) and isinstance(result.get("sources"), list):
                            added_source = False
                            for src in result["sources"]:
                                if isinstance(src, dict) and src.get("url"):
                                    src_url = str(src["url"]).strip()
                                    if src_url and src_url not in seen_source_urls:
                                        seen_source_urls.add(src_url)
                                        web_sources.append({
                                            "title": str(src.get("title") or src.get("domain") or src_url),
                                            "url": src_url,
                                            "domain": str(src.get("domain") or src_url),
                                        })
                                        added_source = True
                            if added_source:
                                yield {"type": "sources", "sources": list(web_sources)}

                        # Cap tool output dynamically if remaining context headroom is tight
                        headroom = max_ctx_for_loop - 3584 - running_ctx_toks
                        dynamic_cap: int | None = max(350, headroom) if headroom < 3500 else None
                        projected = tool_registry.project_tool_output(
                            resolved_name,
                            result,
                            count_tokens_fn=self.state.memory.count_tokens,
                            max_tokens_cap=dynamic_cap,
                        )
                        proj_json = json.dumps(projected)
                        proj_toks = self.state.memory.count_tokens(proj_json) + 12
                        batch_added_toks += proj_toks
                        running_ctx_toks += proj_toks
                        current_messages.append({
                            "role": "tool",
                            "tool_call_id": item["call_id"],
                            "name": item["name"],
                            "content": proj_json
                        })

                for img_path, img_b64 in new_images:
                    running_ctx_toks += 580
                    batch_added_toks += 580
                    current_messages.append({
                        "role": "user",
                        "content": [
                            {"type": "text", "text": f"[Image loaded by read_file: {img_path}]"},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}}
                        ]
                    })

                # Live mid-turn context window update (includes tool calls + tool results + images)
                yield {
                    "type": "token_usage",
                    "model_id": resolved_model,
                    "active_tokens": running_ctx_toks,
                    "max_context_tokens": max_ctx_for_loop,
                    "prompt_tokens": running_ctx_toks,
                    "total_tokens": running_ctx_toks,
                    "source": "tool_loop",
                }

                # Mid-loop context ceiling guard: force concise text-only synthesis before hitting max_ctx
                if not force_text_only and running_ctx_toks >= loop_ctx_soft_limit:
                    print(
                        f"⚠️ [context_engine] Mid-loop context guard triggered "
                        f"({running_ctx_toks}/{max_ctx_for_loop} tok) — forcing final synthesis."
                    )
                    force_text_only = True
                    if not added_limit_nudge:
                        added_limit_nudge = True
                        current_messages.append({
                            "role": "user",
                            "content": "[System: Context window is nearly full. Do not call any more tools. Synthesize your final answer concisely in plain text now.]"
                        })

                continue
            
            if not has_error:
                break
                            
        _persist_partial_turn("stream_error")
        self.state.record_turn_tool_activity(
            active_packs, executed_any_tool, freshly_activated_packs=fresh_packs
        )
        err_msg = f"All fallback models failed. Last error: {last_error}" if last_error else "No viable model available."
        yield {"type": "error", "error": err_msg}
        yield {
            "type": "done",
            "latency": round(time.time() - start_time, 2),
            "thread_name": None,
            "scratchpad": None,
            "has_tool_calls": False,
            "model_id": resolved_model,
            "display_name": display_name,
            "prompt_type": routing_result.prompt_type,
            "prompt_tokens": prompt_tokens_est,
            "output_tokens": 0,
            "total_tokens": prompt_tokens_est,
        }