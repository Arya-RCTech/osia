import re
import time
import asyncio
import functools
from model_registry import registry


def extract_message_text(msg: dict) -> str:
    """Extract only text content from a chat message, ignoring multimodal image blocks."""
    c = msg.get("content", "")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "\n".join(
            b.get("text", "")
            for b in c
            if isinstance(b, dict) and b.get("type") == "text"
        )
    return ""


_THINK_MASK_RE = re.compile(
    r"<think>.*?</think>|<\|?channel>thought.*?<\s*/?channel\|?>",
    re.DOTALL | re.IGNORECASE,
)
_UNCLOSED_THINK_RE = re.compile(
    r"<think>|<\|?channel>thought",
    re.IGNORECASE,
)
_STATIC_TAGS = (
    "<internal_scratchpad>",
    "<scratchpad>",
    "<thread_title>",
    "<thread_naming>",
    "<doc_description>",
    "<|tool_call>",
    "<|tool_call|>",
    "<tool_call>",
    "<tool_call|>",
    "<|tool_response>",
    "<tool_response|>",
)
_STATIC_TAG_RE = re.compile(
    "|".join(re.escape(t) for t in _STATIC_TAGS),
    re.IGNORECASE,
)
_FALLBACK_TOOL_NAMES = (
    "get_time", "list_directory", "find_files", "read_file",
    "move_file", "copy_file", "rename_file", "delete_file",
    "create_directory", "run_shell",
    "grep_files", "write_file", "patch_file", "memory_query",
    "web_search", "fetch_url", "eval_math", "inspect_file_metadata",
    "batch_move_or_copy", "batch_delete_files",
    "list_library_documents", "search_document",
)


@functools.lru_cache(maxsize=4)
def _compile_tool_call_pattern(tool_names: tuple[str, ...]) -> re.Pattern:
    """Compile and cache Gemma tool-call detection regex for a tuple of tool names."""
    names_pattern = "|".join(re.escape(n) for n in tool_names)
    pattern = r"(?:<\|?tool_call\|?>\s*)?(?:call\s*)?:\s*(?:" + names_pattern + r")\s*\{"
    return re.compile(pattern, re.IGNORECASE)


class StreamProcessor:
    extract_message_text = staticmethod(extract_message_text)

    @staticmethod
    def _strip_hidden_thinking(text):
        cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r"<\|?channel>thought.*?<channel\|>(?:assistant)?", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r"<\|?channel>thought.*", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r"<think>.*", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r"</?channel\|?>|<\|?channel>(?:t(?:h(?:o(?:u(?:g(?:h(?:t)?)?)?)?)?)?)?", "", cleaned, flags=re.IGNORECASE)
        return cleaned.strip()

    @staticmethod
    def _find_hidden_tag_index(raw_response: str) -> int:
        if not raw_response:
            return -1

        if "<" in raw_response:
            # Ignore anything inside unclosed or closed <think> / <|channel>thought blocks
            masked = _THINK_MASK_RE.sub(
                lambda m: " " * len(m.group(0)),
                raw_response,
            )
            # If there is still an unclosed <think> or <|channel>thought block, do not cut off mid-thought!
            if _UNCLOSED_THINK_RE.search(masked):
                return -1
        else:
            masked = raw_response

        indices = []
        if "<" in masked:
            for m in _STATIC_TAG_RE.finditer(masked):
                idx = m.start()
                prev_ch = masked[idx - 1] if idx > 0 else ""
                if prev_ch not in ("`", '"', "'"):
                    indices.append(idx)
                    break

        if ":" in masked and "{" in masked:
            try:
                from tools.tool_registry import tool_registry
                all_names = list(tool_registry.get_all_tool_names())
                aliases = list(getattr(tool_registry, "_tool_aliases", {}).keys())
                tool_names = tuple(dict.fromkeys(all_names + aliases))
            except Exception:
                tool_names = _FALLBACK_TOOL_NAMES

            if tool_names:
                tool_re = _compile_tool_call_pattern(tool_names)
                for m in tool_re.finditer(masked):
                    idx = m.start()
                    prev_ch = masked[idx - 1] if idx > 0 else ""
                    if prev_ch not in ("`", '"', "'"):
                        indices.append(idx)
                        break

        return min(indices) if indices else -1

    @staticmethod
    def _extract_scratchpad(state, raw_response):
        internal_note_content = None

        cleaned = StreamProcessor._strip_hidden_thinking(raw_response)
        note_match = re.search(r"<(?:internal_)?scratchpad>(.*?)</(?:internal_)?scratchpad>", cleaned, re.DOTALL | re.IGNORECASE)
        
        if note_match:
            internal_note_content = note_match.group(1).strip()
            if internal_note_content:
                state.scratchpad = internal_note_content
        else:
            channel_match = re.search(r"<\|channel>thought\s*(.*?)\s*<channel\|>", raw_response, re.DOTALL | re.IGNORECASE)
            if channel_match:
                internal_note_content = channel_match.group(1).strip()
            
        user_visible_response = re.sub(r"<(?:internal_)?scratchpad>.*?</(?:internal_)?scratchpad>", "", cleaned, flags=re.DOTALL | re.IGNORECASE).strip()

        user_visible_response = re.sub(r"<thread_title>.*?</thread_title>", "", user_visible_response, flags=re.DOTALL | re.IGNORECASE).strip()
        user_visible_response = re.sub(r"<thread_naming>.*?</thread_naming>", "", user_visible_response, flags=re.DOTALL | re.IGNORECASE).strip()
        user_visible_response = re.sub(r"<doc_description>.*?</doc_description>", "", user_visible_response, flags=re.DOTALL | re.IGNORECASE).strip()
        user_visible_response = re.sub(r"^\[\d{4}-\d{2}-\d{2}T[^\]]+\]\s*(?:(?:ASSISTANT|AI|MODEL|OSIA|USER):)?\s*", "", user_visible_response, flags=re.IGNORECASE).strip()
        user_visible_response = re.sub(r"^(?:ASSISTANT|OSIA|MODEL):\s*", "", user_visible_response, flags=re.IGNORECASE).strip()
        user_visible_response = re.sub(r"\[Just now\]", "", user_visible_response, flags=re.IGNORECASE).strip()

        try:
            from tools.tool_registry import tool_registry
            user_visible_response = tool_registry.strip_gemma_tool_calls(user_visible_response)
        except Exception:
            pass

        return user_visible_response, internal_note_content

    @staticmethod
    def _extract_thread_title(raw_response):
        match = re.search(r"<thread_title>(.*?)</thread_title>", raw_response, re.DOTALL | re.IGNORECASE)
        if match:
            title = match.group(1).strip().strip('"\'“”‘’')
            if len(title) > 60: title = title[:57] + "..."
            if title: return title
        return None

    @staticmethod
    def _extract_doc_descriptions(raw_response):
        descriptions = []
        for match in re.finditer(r"<doc_description>(.*?)</doc_description>", raw_response, re.DOTALL | re.IGNORECASE):
            desc = match.group(1).strip()
            if desc: descriptions.append(desc)
        return descriptions

    @staticmethod
    async def process_stream(state, transport, user_message, messages, model_id, thinking, start_time, tools=None, attachments=None, allow_tool_parsing: bool = True, schema_tokens: int = 0):
        import time
        t_sp_start = time.perf_counter()
        target_thread_id = state.current_thread_id
        provider = registry.provider_for(model_id)
        raw_response = ""
        interaction_saved = False
        stream_completed = False
        has_tool_calls = False
        try:
            yielded_length = 0
            indices = []
            
            print(f"⏱️ [stream_processor.py] Before transport call at: {time.perf_counter() - t_sp_start:.3f}s")

            if provider in ("ollama", "koboldcpp", "llama_server"):
                ollama_gen = transport.call_stream(model_id, messages, thinking, tools)
                async for chunk in ollama_gen:
                    if yielded_length == 0 and len(raw_response) == 0:
                        print(f"⏱️ [stream_processor.py] First kobold chunk yielded at: {time.perf_counter() - t_sp_start:.3f}s")
                    if isinstance(chunk, dict) and "tool_calls" in chunk:
                        if allow_tool_parsing:
                            has_tool_calls = True
                            yield {"type": "tool_call_request", "tool_calls": chunk["tool_calls"]}
                        continue

                    raw_response += chunk
                    hidden_idx = StreamProcessor._find_hidden_tag_index(raw_response)
                    if hidden_idx != -1:
                        if hidden_idx > yielded_length:
                            yield {"type": "chunk", "content": raw_response[yielded_length:hidden_idx]}
                            yielded_length = hidden_idx
                        try:
                            async for tail in ollama_gen:
                                if isinstance(tail, dict) and "tool_calls" in tail:
                                    if allow_tool_parsing:
                                        has_tool_calls = True
                                        yield {"type": "tool_call_request", "tool_calls": tail["tool_calls"]}
                                elif isinstance(tail, str):
                                    raw_response += tail
                        except Exception:
                            pass
                        break
                    else:
                        safe_length = max(0, len(raw_response) - 36)
                        if safe_length > yielded_length:
                            yield {"type": "chunk", "content": raw_response[yielded_length:safe_length]}
                            yielded_length = safe_length
            else:
                sync_gen = transport.call_stream(model_id, messages, thinking, tools)
                def _next_or_stop(gen):
                    try: return next(gen), False
                    except StopIteration: return None, True
                while True:
                    t_chunk_start = time.perf_counter()
                    chunk, done = await asyncio.to_thread(_next_or_stop, sync_gen)
                    if yielded_length == 0 and len(raw_response) == 0:
                        print(f"⏱️ [stream_processor.py] First gemini/groq chunk yielded at: {time.perf_counter() - t_sp_start:.3f}s")
                    if done or chunk is None: break
                    if isinstance(chunk, dict) and "tool_calls" in chunk:
                        if allow_tool_parsing:
                            has_tool_calls = True
                            yield {"type": "tool_call_request", "tool_calls": chunk["tool_calls"]}
                        continue

                    raw_response += chunk
                    hidden_idx = StreamProcessor._find_hidden_tag_index(raw_response)
                    if hidden_idx != -1:
                        if hidden_idx > yielded_length:
                            yield {"type": "chunk", "content": raw_response[yielded_length:hidden_idx]}
                            yielded_length = hidden_idx
                        def _drain(gen):
                            out_parts = []
                            extra_calls = []
                            for c in gen:
                                if isinstance(c, dict) and "tool_calls" in c:
                                    extra_calls.extend(c["tool_calls"])
                                elif isinstance(c, str):
                                    out_parts.append(c)
                            return "".join(out_parts), extra_calls
                        try:
                            tail_text, extra_calls = await asyncio.to_thread(_drain, sync_gen)
                            raw_response += tail_text
                            if allow_tool_parsing and extra_calls:
                                has_tool_calls = True
                                yield {"type": "tool_call_request", "tool_calls": extra_calls}
                        except Exception:
                            pass
                        break
                    else:
                        safe_length = max(0, len(raw_response) - 36)
                        if safe_length > yielded_length:
                            yield {"type": "chunk", "content": raw_response[yielded_length:safe_length]}
                            yielded_length = safe_length

            final_hidden_idx = StreamProcessor._find_hidden_tag_index(raw_response)
            if final_hidden_idx == -1 and yielded_length < len(raw_response):
                yield {"type": "chunk", "content": raw_response[yielded_length:]}
                yielded_length = len(raw_response)
            elif final_hidden_idx != -1 and yielded_length < final_hidden_idx:
                yield {"type": "chunk", "content": raw_response[yielded_length:final_hidden_idx]}
                yielded_length = final_hidden_idx

            from tools.tool_registry import tool_registry

            parsed_calls = []
            if allow_tool_parsing:
                parsed_calls = tool_registry.parse_gemma_tool_call(raw_response)

            # Unclosed/malformed <|tool_call> tag recovery
            if final_hidden_idx != -1 and not parsed_calls and not has_tool_calls:
                # Check if hidden tag was a broken/unclosed tool tag rather than scratchpad / thread_title / doc_description
                meta_patterns = [
                    r"<internal_scratchpad>", r"<scratchpad>",
                    r"<thread_title>", r"<thread_naming>",
                    r"<doc_description>"
                ]
                meta_match = re.search("|".join(meta_patterns), raw_response[yielded_length:], re.IGNORECASE)
                recovery_end = yielded_length + meta_match.start() if meta_match else len(raw_response)

                candidate_text = raw_response[yielded_length:recovery_end]
                cleaned_text = re.sub(r"<\|?/?tool_call\|?>|<\|?/?tool_response\|?>", "", candidate_text, flags=re.IGNORECASE)
                if not allow_tool_parsing:
                    cleaned_text = tool_registry.strip_gemma_tool_calls(cleaned_text)
                if cleaned_text.strip():
                    yield {"type": "chunk", "content": cleaned_text}
                yielded_length = recovery_end

            user_visible_response, internal_note_content = StreamProcessor._extract_scratchpad(state, raw_response)
            thread_name = StreamProcessor._extract_thread_title(raw_response)
            if thread_name:
                state.rename_thread(target_thread_id, thread_name)

            doc_descriptions = StreamProcessor._extract_doc_descriptions(raw_response)
            if doc_descriptions:
                state.update_document_descriptions(doc_descriptions)

            if allow_tool_parsing and parsed_calls:
                has_tool_calls = True
                user_visible_response = tool_registry.strip_gemma_tool_calls(user_visible_response)
                yield {"type": "tool_call_request", "tool_calls": parsed_calls}
            else:
                user_visible_response = tool_registry.strip_gemma_tool_calls(user_visible_response)

            if not has_tool_calls:
                state.save_interaction(user_message, user_visible_response, internal_note_content, attachments=attachments)
                interaction_saved = True

            out_tokens = 0
            prompt_toks = 0
            # Record token usage for TPM tracking
            try:
                from dispatch_manager import dispatch_manager
                out_tokens = dispatch_manager.count_tokens(raw_response, model_id)
                att_image_tokens = sum(
                    560
                    for a in (attachments or [])
                    if isinstance(a, str) and not a.split("?")[0].startswith("/attachments/documents/")
                )
                msg_image_tokens = sum(
                    560
                    for m in messages
                    if isinstance(m.get("content"), list)
                    for b in m["content"]
                    if isinstance(b, dict) and b.get("type") == "image_url"
                )
                image_tokens = max(att_image_tokens, msg_image_tokens)
                prompt_toks = sum(
                    dispatch_manager.count_tokens(
                        extract_message_text(m),
                        model_id,
                    )
                    for m in messages
                ) + schema_tokens + image_tokens
                dispatch_manager.record_usage(model_id, prompt_toks + out_tokens)
            except Exception as e:
                print(f"⚠️ [stream_processor.py] Failed to record token usage: {e}")

            stream_completed = True
            yield {
                "type": "done",
                "latency": round(time.time() - start_time, 2),
                "thread_name": thread_name,
                "scratchpad": internal_note_content,
                "has_tool_calls": has_tool_calls,
                "prompt_tokens": prompt_toks,
                "output_tokens": out_tokens,
                "total_tokens": prompt_toks + out_tokens,
                "_raw_response": raw_response,
            }

        except asyncio.CancelledError:
            if raw_response.strip() and not interaction_saved and not stream_completed and not has_tool_calls:
                print("⚠️ Stream interrupted! Saving partial response...")
                user_visible_response, internal_note_content = StreamProcessor._extract_scratchpad(state, raw_response)
                thread_name = StreamProcessor._extract_thread_title(raw_response)
                if thread_name: state.rename_thread(target_thread_id, thread_name)
                state.save_interaction(user_message, user_visible_response, internal_note_content, attachments=attachments)
                interaction_saved = True
            raise
        except Exception as e:
            yield {"type": "error", "error": str(e)}