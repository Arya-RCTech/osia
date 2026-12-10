import datetime
import os
import re
import sys
from pathlib import Path
from model_registry import registry

try:
    from doc_rag_engine import doc_rag_engine
except ImportError:
    from backend.doc_rag_engine import doc_rag_engine

SAFETY_INPUT_LIMIT = 2500


def _build_static_environment_line() -> str:
    """Build a static, turn-invariant 1-line OS descriptor for <system_context>."""
    home_dir = str(Path.home())
    if sys.platform == "win32":
        return f"Environment: Windows (win32) | Home: {home_dir} | Shell: cmd/PowerShell"
    if sys.platform == "darwin":
        return f"Environment: macOS (darwin) | Home: {home_dir} | Shell: zsh/bash"
    return f"Environment: Linux | Home: {home_dir} | Shell: bash"


_STATIC_ENVIRONMENT_LINE = _build_static_environment_line()

class PromptBuilder:
    @staticmethod
    def prepare_context(
        state,
        user_message,
        model_id,
        cheap_model,
        call_cheap_model_fn,
        images=None,
        context_budget=None,
        prompt_type_instruction=None,
        transport=None,
        enable_tools=False,
        active_tool_names: list[str] | None = None,
    ):
        import time
        from pathlib import Path
        t0 = time.time()
        with state._engine_lock:
            original_user_message = user_message
            if state.memory.count_tokens(user_message, model_id=model_id) > SAFETY_INPUT_LIMIT:
                user_message = user_message[:(SAFETY_INPUT_LIMIT * 3)] + "\n...[TRUNCATED]..."

            # Dynamic context budget
            if context_budget:
                rag_budget = context_budget.rag_budget
                max_mmr = context_budget.max_mmr_matches
                summary_max = context_budget.summary_max_tokens
                ltm_max = context_budget.ltm_max_tokens
            else:
                rag_budget = registry.rag_budget(model_id)
                max_mmr = 20
                summary_max = 4000
                ltm_max = 8000

            # ── 1. Check Pinned Context (Document & Message) ──────────────────────
            pinned_blocks = []
            thread_pins = state.db.get_thread_pins(state.current_thread_id)
            pinned_doc_hash = thread_pins.get("pinned_doc_hash")
            pinned_msg_id = thread_pins.get("pinned_message_id")

            if pinned_doc_hash:
                p_doc = state.db.get_document_by_hash(pinned_doc_hash)
                if p_doc and p_doc.get("location"):
                    p_path = Path(p_doc["location"])
                    if p_path.exists():
                        try:
                            p_text = p_path.read_text(encoding="utf-8")
                            p_toks = p_doc.get("approx_tokens") or state.memory.count_tokens(p_text, model_id=model_id)
                            if p_toks <= 5000:
                                pinned_blocks.append(
                                    f'<pinned_context type="document" filename="{p_path.name}">\n{p_text}\n</pinned_context>'
                                )
                            else:
                                print(f"⚠️ Pinned document {p_path.name} exceeds 5k tokens ({p_toks}). Auto-unpinning.")
                                state.db.set_pinned_document(state.current_thread_id, None)
                        except Exception as e:
                            print(f"⚠️ Failed to read pinned document: {e}")

            if pinned_msg_id:
                p_msg = state.db.get_message_by_id(pinned_msg_id)
                if p_msg and p_msg.get("content"):
                    p_toks = state.memory.count_tokens(p_msg["content"], model_id=model_id)
                    if p_toks <= 5000:
                        pinned_blocks.append(
                            f'<pinned_context type="message" role="{p_msg.get("role", "user")}">\n{p_msg["content"]}\n</pinned_context>'
                        )
                    else:
                        print(f"⚠️ Pinned message {pinned_msg_id} exceeds 5k tokens ({p_toks}). Auto-unpinning.")
                        state.db.set_pinned_message(state.current_thread_id, None)

            pinned_context_str = ("\n\n".join(pinned_blocks) + "\n\n") if pinned_blocks else ""

            # ── 2. Document Memory: 3-Turn Verbatim Window & Eviction Policy ───────
            # Identify any current turn document attachments
            current_doc_att = None
            current_doc_text = ""
            current_doc_name = ""
            current_doc_tokens = 0
            current_doc_hash = None
            current_doc_mode = "verbatim"
            current_doc_map = None

            if images:
                for att in images:
                    att_clean = att.split('?')[0]
                    if att_clean.startswith("/attachments/documents/"):
                        current_doc_att = att
                        filepath = Path(__file__).parent.parent / "database" / att_clean.lstrip("/")
                        is_rag_mode = ('mode=rag' in att)
                        is_verbatim_mode = ('mode=verbatim' in att)

                        current_doc_name = filepath.name
                        db_doc = state.db.get_document_by_location(att_clean)
                        if filepath.exists():
                            try:
                                current_doc_text = filepath.read_text(encoding="utf-8")
                                current_doc_name = filepath.name
                            except Exception as e:
                                print(f"Error reading attachment: {e}")

                        if db_doc:
                            current_doc_name = db_doc.get("original_filename") or current_doc_name
                            current_doc_tokens = db_doc.get("approx_tokens", 0) or (state.memory.count_tokens(current_doc_text, model_id=model_id) if current_doc_text else 0)
                            current_doc_hash = db_doc.get("file_hash")
                            current_doc_map = db_doc.get("doc_map")
                            is_indexed = bool(db_doc.get("is_indexed"))
                        elif current_doc_text:
                            current_doc_tokens = state.memory.count_tokens(current_doc_text, model_id=model_id)
                            is_indexed = False
                        else:
                            current_doc_tokens = 0
                            is_indexed = False

                        if is_rag_mode or (not is_verbatim_mode and db_doc and (current_doc_tokens > 16000 or is_indexed)):
                            current_doc_mode = "rag"
                        else:
                            current_doc_mode = "verbatim"
                        break

            # Auto-unpin if new document exceeds 16,000 tokens
            if current_doc_tokens > 16000:
                print(f"⚠️ Uploaded document {current_doc_name} > 16k tokens ({current_doc_tokens}). Auto-unpinning existing pins.")
                state.db.set_pinned_document(state.current_thread_id, None)

            # Check previous turns in active session for verbatim retention & summaries
            # A turn is a user-assistant pair.
            # Scan active_session backwards up to 10 messages (5 turns)
            prev_doc_summary_str = ""
            verbatim_doc_to_inject = None
            active_rag_doc = None  # (filename, file_hash, tokens, doc_map, turns_ago)

            if current_doc_att:
                if current_doc_mode == "rag":
                    active_rag_doc = (current_doc_name, current_doc_hash, current_doc_tokens, current_doc_map, 0)
                    if hasattr(state, "set_active_rag_doc"):
                        state.set_active_rag_doc(current_doc_hash)
                else:
                    # Current turn HAS a verbatim document.
                    verbatim_doc_to_inject = (current_doc_name, current_doc_text, 0)
            else:
                # No document attached this turn. Search recent turns for active documents within 3 turns.
                user_turn_counter = 0
                found_active = False

                for msg in reversed(state.active_session):
                    if msg.get("role") == "user":
                        user_turn_counter += 1
                        msg_atts = msg.get("attachments") or []
                        doc_att = next((a for a in msg_atts if a.split('?')[0].startswith("/attachments/documents/")), None)
                        if doc_att:
                            att_clean = doc_att.split('?')[0]
                            is_rag_mode = ('mode=rag' in doc_att)
                            is_verbatim_mode = ('mode=verbatim' in doc_att)
                            db_doc = state.db.get_document_by_location(att_clean)
                            d_path = Path(__file__).parent.parent / "database" / att_clean.lstrip("/")
                            d_toks = (db_doc.get("approx_tokens") or 0) if db_doc else 0
                            d_hash = db_doc.get("file_hash") if db_doc else None
                            d_map = db_doc.get("doc_map") if db_doc else None
                            is_indexed = bool(db_doc.get("is_indexed")) if db_doc else False

                            is_doc_rag = is_rag_mode or (not is_verbatim_mode and db_doc and (d_toks > 16000 or is_indexed))

                            if user_turn_counter <= 3 and not found_active:
                                if is_doc_rag:
                                    fname = ((db_doc.get("original_filename") or "") if db_doc else "") or (d_path.name if d_path.exists() else "Document")
                                    active_rag_doc = (fname, d_hash, d_toks, d_map, user_turn_counter)
                                    found_active = True
                                else:
                                    # Within 3-turn verbatim window!
                                    if d_path.exists():
                                        try:
                                            d_text = d_path.read_text(encoding="utf-8")
                                            verbatim_doc_to_inject = (d_path.name, d_text, user_turn_counter)
                                            found_active = True
                                        except Exception:
                                            pass
                            elif user_turn_counter > 3:
                                # Expired beyond turn 3! Summarize if not already summarized and not pinned
                                if not is_doc_rag:
                                    d_hash = db_doc.get("file_hash") if db_doc else None
                                    is_pinned = (d_hash and d_hash == pinned_doc_hash)

                                    if not is_pinned and db_doc:
                                        summary = db_doc.get("summary")
                                        if summary and len(summary) > 20:
                                            prev_doc_summary_str = f'<previous_document_summary filename="{d_path.name}">\n{summary}\n</previous_document_summary>\n\n'
                                        elif d_path.exists() and transport:
                                            # Trigger background summarizer
                                            def _bg_summarize(path_obj=d_path, doc_hash=d_hash, tokens=d_toks):
                                                try:
                                                    from dispatch_manager import dispatch_manager
                                                    text = path_obj.read_text(encoding="utf-8")
                                                    s = dispatch_manager.summarize_document(text, path_obj.name, tokens, transport)
                                                    if s and doc_hash:
                                                        state.db.update_document_summary(doc_hash, s)
                                                except Exception as e:
                                                    print(f"⚠️ Background document summarization failed: {e}")

                                            import threading
                                            threading.Thread(target=_bg_summarize, daemon=True).start()
                                break  # Checked the most recent expired doc

            if not active_rag_doc and not verbatim_doc_to_inject:
                mounted_hash = getattr(state, "active_rag_doc_hash", None)
                if not mounted_hash and hasattr(state, "db") and hasattr(state.db, "get_active_rag_doc"):
                    mounted_hash = state.db.get_active_rag_doc(state.current_thread_id)
                if mounted_hash and hasattr(state, "db"):
                    doc_info = state.db.get_document_by_hash(mounted_hash)
                    if doc_info:
                        fname = doc_info.get("original_filename") or Path(doc_info.get("location", "Document")).name
                        active_rag_doc = (fname, mounted_hash, doc_info.get("approx_tokens") or 0, doc_info.get("doc_map"), 99)

            # Prefix-Stable Document Map & Hybrid Search for Active RAG Document
            rag_injected_context = ""
            if active_rag_doc:
                rag_filename, rag_hash, rag_tokens, rag_doc_map, rag_turns_ago = active_rag_doc
                if not rag_doc_map and rag_hash:
                    rag_doc_map = doc_rag_engine.get_document_map(rag_hash)

                doc_summary_block = (
                    f'<previous_document_summary filename="{rag_filename}" mode="indexed_rag">\n'
                    f'[Active Indexed Doc: {rag_filename} | hash: {rag_hash[:12] if rag_hash else ""} | ~{rag_tokens} tokens | ToC: {rag_doc_map or "Available via search_document"}]\n'
                    f'Use `search_document(query, file_hash="{rag_hash}")` to query other sections or compare across parts.\n'
                    f'</previous_document_summary>\n\n'
                )
                # Keep messages[0] 100% frozen when a warm local prefix cache is active
                has_warm_local_prefix = (
                    registry.provider_for(model_id) in ("llama_server", "koboldcpp")
                    and hasattr(state, "get_recurrent_prefix_cache")
                    and bool(state.get_recurrent_prefix_cache(state.current_thread_id))
                )
                if has_warm_local_prefix:
                    rag_injected_context = f"\n\n{doc_summary_block.strip()}"
                else:
                    prev_doc_summary_str = doc_summary_block

                # Hybrid Search & Relevance Gate
                # Skip implicit reranking on stale mounted docs unless the user explicitly references the doc
                user_low = (user_message or "").lower()
                doc_stem = Path(rag_filename).stem.lower()
                stem_tokens = [tok for tok in re.split(r"[^a-z0-9]+", doc_stem) if len(tok) >= 4]
                mentions_doc = bool(
                    re.search(
                        r"\b(doc|document|file|pdf|md|markdown|section|chapter|architecture|reference|report|paper|upload(?:ed)?|attached|summarize|summary|benchmark|table)\b",
                        user_low,
                    )
                    or any(tok in user_low for tok in stem_tokens)
                )
                should_run_implicit_rag = (rag_turns_ago <= 2) or mentions_doc

                prev_user_msg = ""
                if rag_turns_ago <= 2:
                    for m in reversed(state.active_session):
                        if m.get("role") == "user":
                            c = m.get("content", "")
                            if isinstance(c, list):
                                prev_user_msg = " ".join([b.get("text", "") for b in c if isinstance(b, dict) and b.get("type") == "text"])
                            else:
                                prev_user_msg = str(c)
                            break

                search_q = user_message
                if prev_user_msg and len(user_message) < 250:
                    search_q = f"{prev_user_msg}\n{user_message}"

                chunks_to_inject = []
                if rag_hash and should_run_implicit_rag:
                    try:
                        req_k = 2 if rag_turns_ago == 0 else 1
                        retrieval = doc_rag_engine.search(rag_hash, search_q, top_k=req_k)
                        if rag_turns_ago == 0:
                            # Upload turn: ALWAYS inject top 1-2 parent chunks
                            chunks_to_inject = list(retrieval.parent_chunks)
                            has_intro = any(c.get("section_index") == 0 for c in chunks_to_inject)
                            is_generic_prompt = any(k in user_low for k in ["summar", "overview", "what is this", "explain", "describe", "about"])
                            if (not retrieval.is_relevant or is_generic_prompt or not chunks_to_inject) and not has_intro:
                                intro_chunk = doc_rag_engine.get_parent_chunk(f"parent_{rag_hash[:8]}_0")
                                if intro_chunk:
                                    chunks_to_inject.insert(0, intro_chunk)
                            chunks_to_inject = chunks_to_inject[:2]
                        else:
                            # Follow-up turns: require strong relevance to avoid polluting unrelated turns
                            strong_match = (
                                (retrieval.reranked and (retrieval.max_rerank_score or 0.0) >= 0.55)
                                or (not retrieval.reranked and retrieval.max_vector_sim >= 0.45)
                            )
                            if strong_match and retrieval.parent_chunks:
                                chunks_to_inject = retrieval.parent_chunks[:1]
                        print(
                            f"🔧 [Tool/Implicit] doc_rag_engine.search(doc={rag_filename!r}) -> "
                            f"{len(chunks_to_inject)} chunk(s) (relevant={retrieval.is_relevant}, "
                            f"sim={retrieval.max_vector_sim:.3f}, fts={retrieval.fts_hit_count})"
                        )
                    except Exception as e:
                        print(f"⚠️ DocRAGEngine search failed during prompt prep: {e}")

                if chunks_to_inject:
                    chunk_blocks = []
                    for c in chunks_to_inject:
                        bc = c.get("breadcrumb", "")
                        h = c.get("heading", "")
                        body = c.get("content", "")
                        header_line = f"### {bc}" if bc else (f"### {h}" if h else "")
                        if header_line:
                            chunk_blocks.append(f"{header_line}\n{body}")
                        else:
                            chunk_blocks.append(body)
                    formatted_chunks = "\n\n---\n\n".join(chunk_blocks)
                    rag_injected_context += (
                        f'\n\n<retrieved_document_context filename="{rag_filename}" file_hash="{rag_hash}">\n'
                        f'{formatted_chunks}\n'
                        f'</retrieved_document_context>'
                    )

            # If a warm local prefix cache already contains this verbatim attached file from an
            # earlier turn, do NOT re-inject the full 3k-8k token file again (prevents 200s+
            # double/triple prefill heat-soaks and preserves ModelRouter's query-embedding LRU).
            if verbatim_doc_to_inject and verbatim_doc_to_inject[2] > 0:
                if (
                    registry.provider_for(model_id) in ("llama_server", "koboldcpp")
                    and hasattr(state, "get_recurrent_prefix_cache")
                ):
                    _rc = state.get_recurrent_prefix_cache(state.current_thread_id)
                    if _rc and _rc.get("messages"):
                        _marker = f'<attached_file name="{verbatim_doc_to_inject[0]}"'
                        _already_in_prefix = any(
                            _marker in str(m.get("content", ""))
                            for m in _rc["messages"]
                            if m.get("role") == "user"
                        )
                        if _already_in_prefix:
                            verbatim_doc_to_inject = None

            # ── 3. Excerpt-Augmented RAG Retrieval ────────────────────────────────
            doc_excerpts = []
            if current_doc_att:
                att_clean = current_doc_att.split('?')[0]
                db_doc = state.db.get_document_by_location(att_clean)
                if db_doc and db_doc.get("excerpt"):
                    doc_excerpts.append(db_doc["excerpt"])
                elif current_doc_text:
                    from document_engine import document_engine
                    doc_excerpts.append(document_engine.extract_excerpt(current_doc_text, max_chars=800))
            elif verbatim_doc_to_inject:
                from document_engine import document_engine
                doc_excerpts.append(document_engine.extract_excerpt(verbatim_doc_to_inject[1], max_chars=800))
            elif active_rag_doc and active_rag_doc[4] <= 2:
                rag_hash = active_rag_doc[1]
                if rag_hash:
                    db_doc = state.db.get_document_by_hash(rag_hash)
                    if db_doc and db_doc.get("excerpt"):
                        doc_excerpts.append(db_doc["excerpt"])

            # Apply any deferred rolling summary only when no warm local recurrent prefix cache is active
            pending_sum = getattr(state, "_pending_summary", None)
            if isinstance(pending_sum, tuple) and len(pending_sum) == 3:
                p_tid, p_summary, p_anchor = pending_sum
                has_warm_rcache = (
                    hasattr(state, "get_recurrent_prefix_cache")
                    and bool(state.get_recurrent_prefix_cache(state.current_thread_id))
                )
                if p_tid == state.current_thread_id and not has_warm_rcache:
                    state.rolling_summary = p_summary
                    state.summary_pointer = max(state.summary_pointer, p_anchor)
                    if hasattr(state, "history_anchor"):
                        import state_manager as _sm_pending
                        max_valid = max(0, len(state.active_session) - _sm_pending.VERBATIM_WINDOW)
                        state.history_anchor = min(max_valid, max(getattr(state, "history_anchor", 0) or 0, p_anchor))
                    state._pending_summary = None
                    state._pending_summary_pointer = 0

            rag_query = user_message
            if doc_excerpts:
                joined_excerpts = "\n---\n".join(doc_excerpts)
                rag_query = f"{user_message}\n\n[Document Context Excerpt]:\n{joined_excerpts}"

            # Prevent per-turn RAG bloat on local KoboldCpp models during short casual follow-ups
            effective_rag_budget = rag_budget
            is_local_model = registry.provider_for(model_id) in ("llama_server", "koboldcpp")
            if is_local_model and not doc_excerpts and len(user_message.strip()) < 60:
                if not re.search(
                    r"\b(remember|earlier|last\s+time|yesterday|before|history|previous|told\s+you|we\s+talked|my\s+\w+)\b",
                    user_message,
                    flags=re.IGNORECASE,
                ):
                    effective_rag_budget = min(rag_budget, 250)

            print(f"⏱️ Starting RAG at: {time.time() - t0:.2f}s (budget={effective_rag_budget}, mmr={max_mmr}, doc_augmented={bool(doc_excerpts)})")
            retrieved_context, _ = state.memory.retrieve_packed_context(
                rag_query,
                state.db.conn,
                effective_rag_budget,
                current_thread_id=state.current_thread_id,
            )
            print(f"⏱️ Finished RAG at: {time.time() - t0:.2f}s")

            # Deduplicate LTM blocks already injected into the active local prefix so idle turns
            # don't re-append 800 tokens of identical memories turn after turn.
            if is_local_model and retrieved_context:
                import hashlib as _hl
                has_warm_rcache = (
                    hasattr(state, "get_recurrent_prefix_cache")
                    and bool(state.get_recurrent_prefix_cache(state.current_thread_id))
                )
                ltm_seen_map = getattr(state, "_injected_ltm_hashes", None)
                if not isinstance(ltm_seen_map, dict):
                    ltm_seen_map = {}
                    state._injected_ltm_hashes = ltm_seen_map
                if not has_warm_rcache:
                    ltm_seen_map[state.current_thread_id] = set()
                seen_hashes = ltm_seen_map.setdefault(state.current_thread_id, set())

                novel_blocks: list[str] = []
                for block in re.split(r"\n{2,}", retrieved_context.strip()):
                    b_clean = block.strip()
                    if not b_clean:
                        continue
                    bh = _hl.sha1(b_clean.encode("utf-8", errors="ignore")).hexdigest()[:16]
                    if bh not in seen_hashes:
                        seen_hashes.add(bh)
                        novel_blocks.append(b_clean)
                retrieved_context = "\n\n".join(novel_blocks)

            # ── 4. Rolling Summary Background Execution ───────────────────────────
            import state_manager as _sm_mod
            VERBATIM_WINDOW = _sm_mod.VERBATIM_WINDOW
            MIN_SUMMARY_BATCH = _sm_mod.MIN_SUMMARY_BATCH
            SCRATCHPAD_LIMIT = _sm_mod.SCRATCHPAD_LIMIT
            _raw_max_anchored = getattr(_sm_mod, "MAX_ANCHORED_HISTORY", VERBATIM_WINDOW + 10)
            MAX_ANCHORED_HISTORY = (
                _raw_max_anchored
                if isinstance(_raw_max_anchored, int) and not isinstance(_raw_max_anchored, bool)
                else VERBATIM_WINDOW + 10
            )
            stable_index = len(state.active_session) - VERBATIM_WINDOW
            summary_busy = getattr(state, "_summary_busy", False)
            pending_sum_cur = getattr(state, "_pending_summary", None)
            if isinstance(pending_sum_cur, tuple) and len(pending_sum_cur) == 3 and pending_sum_cur[0] == state.current_thread_id:
                effective_summary_ptr = max(state.summary_pointer, int(getattr(state, "_pending_summary_pointer", 0) or 0))
            else:
                effective_summary_ptr = state.summary_pointer
            if not summary_busy and stable_index > effective_summary_ptr + MIN_SUMMARY_BATCH:
                delta_slice = list(state.active_session[effective_summary_ptr:stable_index])
                target_thread_id = state.current_thread_id
                target_anchor = stable_index
                target_gen = getattr(state, "_summary_generation", 0)
                state._summary_busy = True
                state._summary_busy_gen = target_gen

                import threading
                def _update_summary():
                    import time
                    try:
                        time.sleep(2)  # Delay so main request hits KoboldCpp queue first!
                        with state._engine_lock:
                            if (
                                state.current_thread_id != target_thread_id
                                or getattr(state, "_summary_generation", 0) != target_gen
                            ):
                                return
                            pending_existing = getattr(state, "_pending_summary", None)
                            if (
                                isinstance(pending_existing, tuple)
                                and len(pending_existing) == 3
                                and pending_existing[0] == target_thread_id
                            ):
                                prev_summary = pending_existing[1]
                            else:
                                prev_summary = state.rolling_summary
                        new_summary = state.memory.run_delta_summary(
                            delta_slice,
                            prev_summary,
                            completion_fn=call_cheap_model_fn,
                            cheap_model=cheap_model,
                        )
                        with state._engine_lock:
                            if (
                                state.current_thread_id == target_thread_id
                                and getattr(state, "_summary_generation", 0) == target_gen
                                and new_summary
                                and new_summary != prev_summary
                            ):
                                has_warm_rcache = (
                                    hasattr(state, "get_recurrent_prefix_cache")
                                    and bool(state.get_recurrent_prefix_cache(target_thread_id))
                                )
                                in_flight = getattr(state, "_local_turn_in_flight", None)
                                local_turn_in_flight = (
                                    isinstance(in_flight, tuple)
                                    and len(in_flight) == 2
                                    and bool(in_flight[0])
                                    and in_flight[1] == target_thread_id
                                )
                                if has_warm_rcache or local_turn_in_flight:
                                    # Defer prefix mutation AND advance watermark so summariser doesn't re-fire every turn
                                    state._pending_summary = (target_thread_id, new_summary, target_anchor)
                                    state._pending_summary_pointer = max(
                                        int(getattr(state, "_pending_summary_pointer", 0) or 0),
                                        target_anchor,
                                    )
                                else:
                                    state.rolling_summary = new_summary
                                    state.summary_pointer = max(state.summary_pointer, target_anchor)
                                    state._pending_summary = None
                                    state._pending_summary_pointer = 0
                                    if hasattr(state, "history_anchor"):
                                        cur_anchor = (
                                            state.history_anchor
                                            if (isinstance(state.history_anchor, int) and not isinstance(state.history_anchor, bool))
                                            else 0
                                        )
                                        max_valid_anchor = max(0, len(state.active_session) - VERBATIM_WINDOW)
                                        state.history_anchor = min(max_valid_anchor, max(cur_anchor, target_anchor))
                    finally:
                        with state._engine_lock:
                            if getattr(state, "_summary_busy_gen", target_gen) == target_gen:
                                state._summary_busy = False

                threading.Thread(target=_update_summary, daemon=True).start()

            session_len = len(state.active_session)
            anchor = getattr(state, "history_anchor", None)
            if not isinstance(anchor, int) or isinstance(anchor, bool) or anchor < 0 or anchor > session_len:
                anchor = max(0, session_len - VERBATIM_WINDOW)
                if hasattr(state, "history_anchor"):
                    state.history_anchor = anchor
            elif session_len - anchor > MAX_ANCHORED_HISTORY:
                anchor = max(0, session_len - VERBATIM_WINDOW)
                if hasattr(state, "history_anchor"):
                    state.history_anchor = anchor
            recent_history = state.active_session[anchor:] if state.active_session else []
            current_iso_string = datetime.datetime.now(datetime.timezone.utc).isoformat()

            if state.memory.count_tokens(state.scratchpad, model_id=model_id) > SCRATCHPAD_LIMIT:
                if hasattr(state, "save_system_note"):
                    state.save_system_note(state.scratchpad, current_iso_string)
                elif hasattr(state, "db") and hasattr(state.db, "save_system_note"):
                    state.db.save_system_note(state.current_thread_id, state.scratchpad, current_iso_string)
                state.scratchpad = "Previous thoughts archived."

            style_bullets = "\n".join([f"- {rule}" for rule in state.current_persona.get("style_guidelines", [])])
            
            # Apply dynamic budget limits for RAG components
            if retrieved_context and len(retrieved_context) > ltm_max * 4:
                retrieved_context = retrieved_context[:ltm_max * 4] + "\n...[memory truncated]"

            if state.rolling_summary and len(state.rolling_summary) > summary_max * 4:
                state.rolling_summary = state.rolling_summary[:summary_max * 4] + "..."

            if state.scratchpad and len(state.scratchpad) > 1500:
                state.scratchpad = state.scratchpad[:1500] + "..."

            # Build prompt-type adaptation snippet (avoid double wrapping)
            prompt_adaptation = ""
            if prompt_type_instruction:
                stripped_pti = prompt_type_instruction.strip()
                if stripped_pti.startswith("<prompt_adaptation"):
                    prompt_adaptation = stripped_pti
                else:
                    prompt_adaptation = f"<prompt_adaptation>\n{stripped_pti}\n</prompt_adaptation>"

            # ── 5. KV Cache Optimized System Instruction Ordering ─────────────────
            # Static prefix + slowly-changing session context ONLY in messages[0] so
            # KoboldCPP reuses the KV cache across turns and multi-turn tool calls:
            #   System Anchor -> Persona Role & Style Rules -> User Profile ->
            #   Instructions -> Pinned Context -> Previous Doc Summary -> Rolling Summary
            #
            # Per-turn mutating blocks (<prompt_adaptation>, <internal_scratchpad>,
            # <long_term_memory>, <thread_naming>, <doc_instructions>) live in the
            # current user turn (messages[-1]) AFTER recent_history.

            system_instruction = f"""[System Anchor]: You are Osia. You have access to the current time (in IST, UTC+05:30). Do not write or include timestamp or [just now] in your response. 
{state.current_persona.get("role_definition", "You are Osia, a witty, sarcastic friend.")}
Style Rules:
{style_bullets}
</system_role>

<system_context>
{_STATIC_ENVIRONMENT_LINE}
Profile: {state.user_profile}
</system_context>

<instructions>
**Internal Monologue**: You MUST end every response with <scratchpad>[Your hidden internal monologue]</scratchpad> 
    The scratchpad is:
    - A brief, structured internal note for YOU (the model)
    - a VOLATILE memory block, not an appending log. It is returned to you in the next turn as `<internal_scratchpad>`.
    - CRITICAL CONSTRAINTS:
        *   **DO NOT** copy, repeat, or summarize the contents of the previous `<internal_scratchpad>`.
        *   **DO NOT** transcribe/summarise the current conversation turn.
        *   **ONLY** write the "delta" (new changes in user state, shifted intent, or new temporary facts).
        *   Keep the scratchpad CONCISE (3-6 LINES MAX).
        *   **DO NOT** write Chain-of-Thought in the scratchpad.
    - inferred mood, intent, or goal
    - stability/changes in behavior
    - key data the user provided subtly
    - decisions you made like tone adjustment/jokes.(optional)
    - important context for continuity(optional)
**Tool Discovery**: If a task requires a capability not present in your currently active tools, call `search_tools` with relevant keywords first to discover and load dedicated OSIA tools before assuming a tool is missing or falling back to shell commands.
**Music Batching**: To play or queue multiple songs (by artist, folder, or list), call `music_control` ONCE (e.g. `music_control(action="play", query="Anuv Jain")` or `music_control(action="enqueue", query=["song1", "song2"])`)—it auto-queues all matches in a single call. NEVER call `music_control` repeatedly per song.
</instructions>

{pinned_context_str}{prev_doc_summary_str}<session_summary>
{state.rolling_summary}
</session_summary>"""

            msg_count = state.db.get_thread_message_count(state.current_thread_id)
            turn_context_parts: list[str] = []
            if prompt_adaptation:
                turn_context_parts.append(prompt_adaptation)
            turn_context_parts.append(f"<internal_scratchpad>\n{state.scratchpad}\n</internal_scratchpad>")
            if retrieved_context and retrieved_context.strip():
                turn_context_parts.append(f"<long_term_memory>\n{retrieved_context}\n</long_term_memory>")
            if msg_count == 0:
                turn_context_parts.append("""<thread_naming>
This is the FIRST message in a new conversation thread. You MUST include a short title for this conversation on THIS FIRST REPLY ONLY.
Format: <thread_title>Your Short Title Here</thread_title>
Rules:
- 3 to 6 words maximum
- Capture the core topic/intent of the user's message
- No quotes, no punctuation at the end
- Place this tag at the very end of your response, AFTER the scratchpad
- NEVER emit <thread_title> or [thread_title] on any subsequent turn in this thread
</thread_naming>""")

            if verbatim_doc_to_inject:
                turn_context_parts.append("<doc_instructions>\nYou have been provided with attached text/document files. You MUST write a one-line description of what each file does, rich in keywords, inside <doc_description>...</doc_description> tags. This is mandatory for database indexing.\n</doc_instructions>")

            messages: list[dict] = [{"role": "system", "content": system_instruction.strip()}]
            ist_tz = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
            now_ist = datetime.datetime.now(ist_tz)
            current_ts = f"{now_ist.isoformat()} (IST)"

            # ── 6. Stable Conversation History (Preserves KV Cache) ────────────────
            # We preserve historical turns without shifting relative timestamps ("[2 mins ago]")
            # which would invalidate the KoboldCPP KV cache prefix on every single turn.
            for msg in recent_history:
                content = msg.get("content", "")
                if msg.get("role") in ("assistant", "model") and isinstance(content, str):
                    content = re.sub(
                        r"<think>.*?</think>|<\|channel>thought.*?<channel\|>|<(?:internal_)?scratchpad>.*?</(?:internal_)?scratchpad>",
                        "",
                        content,
                        flags=re.DOTALL | re.IGNORECASE,
                    ).strip()
                messages.append({"role": msg["role"], "content": content})

            # ── 7. Current Turn User Message, Dynamic Context & Active Document Injection ──
            turn_context_block = "\n\n".join(turn_context_parts)
            user_text_content = f"{turn_context_block}\n\n{user_message}\n\n<current_time_ist>{current_ts}</current_time_ist>"

            if verbatim_doc_to_inject:
                d_name, d_content, turns_ago = verbatim_doc_to_inject
                turn_info = f" (uploaded this turn)" if turns_ago == 0 else f" (uploaded {turns_ago} turn{'s' if turns_ago > 1 else ''} ago, active in memory)"
                user_text_content += f'\n\n<attached_file name="{d_name}"{turn_info}>\n{d_content}\n</attached_file>'
            elif rag_injected_context:
                user_text_content += rag_injected_context

            tools_for_prompt = active_tool_names if active_tool_names is not None else (state.current_persona.get("tools", ["memory_query", "web_search", "eval_math", "music_control", "music_library"]) if enable_tools else [])
            inject_available_tools = (
                any(t not in ("get_time", "search_tools", "memory_query", "web_search", "eval_math", "music_control", "music_library") for t in tools_for_prompt)
                or (enable_tools and active_tool_names is None and bool(tools_for_prompt))
            )
            if inject_available_tools and tools_for_prompt:
                tools_list_str = ", ".join(tools_for_prompt)
                user_text_content += (
                    f"\n\n<available_tools>\n"
                    f"Active tools: {tools_list_str}\n"
                    f"Rules:\n"
                    f"- Read the entire user request above carefully before deciding whether a tool is needed.\n"
                    f"- Only call tools if the current user prompt asks for it or infers it.\n"
                    f"- If you need a capability not listed above (e.g. fetching a URL, grepping file contents, writing/moving/deleting files, or running a command), call search_tools first to discover and activate it.\n"
                    f"- For searching files or directories where the user mentions multiple possible names or abbreviations (e.g. 'unarrived departures / ud'), call find_files with 'ud' or 'unarrived departures | ud'.\n"
                    f"</available_tools>"
                )

            # Multimodal image attachments (JPEG/PNG)
            image_attachments = []
            if images:
                for attachment_data in images:
                    if not attachment_data.split('?')[0].startswith("/attachments/documents/"):
                        image_attachments.append(attachment_data)

            if image_attachments:
                user_msg_content: list[dict] = [{"type": "text", "text": user_text_content}]
                for img_data in image_attachments:
                    if img_data.startswith("/attachments/"):
                        import base64
                        filepath = Path(__file__).parent.parent / "database" / img_data.lstrip("/")
                        if filepath.exists():
                            with open(filepath, "rb") as f:
                                b64_str = base64.b64encode(f.read()).decode("utf-8")
                            user_msg_content.append({
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{b64_str}"}
                            })
                    else:
                        user_msg_content.append({
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{img_data}"}
                        })
                messages.append({"role": "user", "content": user_msg_content})
            else:
                messages.append({"role": "user", "content": user_text_content})

            print(f"⏱️ Total Context Prep: {time.time() - t0:.2f}s")
            return messages, original_user_message