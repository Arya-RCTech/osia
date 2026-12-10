import os
import re
import hashlib
import urllib.request
import json
import httpx
from groq import Groq
from model_registry import registry
from kobold_manager import ensure_model_running, wake_gpu_clocks

def _parse_tool_args_safely(raw_args):
    if not isinstance(raw_args, str):
        return raw_args if isinstance(raw_args, dict) else {}
    if not raw_args.strip():
        return {}
    try:
        val = json.loads(raw_args)
        if isinstance(val, dict):
            return val
    except Exception:
        pass
    try:
        from tools.tool_registry import tool_registry
        val = tool_registry._parse_gemma_args(raw_args)
        if isinstance(val, dict) and val:
            return val
    except Exception:
        pass
    try:
        import ast
        val = ast.literal_eval(raw_args)
        if isinstance(val, dict):
            return val
    except Exception:
        pass
    return {}

_GEMMA_CTRL_OPEN_RE = re.compile(
    r"<\|(channel|turn|tool_call|tool_response|thought)>",
    re.IGNORECASE,
)
_GEMMA_CTRL_CLOSE_RE = re.compile(
    r"<(channel|turn|tool_call|tool_response|thought)\|>",
    re.IGNORECASE,
)


def _neutralize_gemma_control_tokens(text: str) -> str:
    """Break literal Gemma 4 special control tokens inside user/tool/doc text so
    KoboldCpp tokenizes them as ordinary prose instead of control token IDs."""
    if not text or "<" not in text:
        return text
    text = _GEMMA_CTRL_OPEN_RE.sub(r"< |\1>", text)
    text = _GEMMA_CTRL_CLOSE_RE.sub(r"<\1 | >", text)
    return text


def _sanitize_kobold_messages(model_id: str, messages: list, thinking: bool) -> list:
    import copy
    is_gemma = "gemma" in (model_id or "").lower()
    payload_messages = []
    for msg in messages:
        new_msg = copy.deepcopy(msg)
        role = new_msg.get("role", "")
        content = new_msg.get("content")
        if role == "assistant" and isinstance(content, str):
            # Remove past thoughts (closed, unclosed, or stray channel tags) from history
            cleaned_hist = re.sub(r"<\|?channel>thought.*?<channel\|>", "", content, flags=re.DOTALL | re.IGNORECASE)
            cleaned_hist = re.sub(r"<\|?channel>thought.*", "", cleaned_hist, flags=re.DOTALL | re.IGNORECASE)
            cleaned_hist = re.sub(r"</?channel\|?>|<\|?channel>", "", cleaned_hist, flags=re.IGNORECASE)
            new_msg["content"] = cleaned_hist.strip()
        elif is_gemma:
            if isinstance(content, str):
                new_msg["content"] = _neutralize_gemma_control_tokens(content)
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                        part["text"] = _neutralize_gemma_control_tokens(part["text"])
        mid_low = (model_id or "").lower()
        if not thinking and "bonsai" not in mid_low and "gemma" not in mid_low and "qwen4" not in mid_low:
            new_msg.pop("reasoning_content", None)
        payload_messages.append(new_msg)
    return payload_messages


class LLMTransport:
    def __init__(self, groq_key=None, gemini_client=None, google_client=None):
        self.groq_client = None
        self.google_client = None
        self.gemini_client = None
        self._last_kobold_payload_fp = None
        self._kobold_async_client: httpx.AsyncClient | None = None
        self._active_thread_id: int | None = None
        self._last_local_n_tokens: int | None = None
        self.reload_clients(
            groq_key=groq_key,
            gemini_client=gemini_client,
            google_client=google_client,
        )

    def reload_clients(self, groq_key=None, gemini_client=None, google_client=None):
        """Hot-reload cloud API clients from the encrypted secrets vault without restart."""
        if not groq_key:
            groq_key = registry.get_api_key("groq")
        self.groq_client = Groq(api_key=groq_key) if groq_key else None

        client = google_client or gemini_client
        if client is None:
            google_key = registry.get_api_key("google")
            if google_key:
                try:
                    from google import genai
                    client = genai.Client(api_key=google_key)
                except ImportError:
                    pass
        self.google_client = client
        self.gemini_client = client

    def call_sync(self, model_id, messages, thinking=False, tools=None):
        provider = registry.provider_for(model_id)
        if provider == "google":
            return self._call_google(model_id, messages, thinking, tools)
        elif provider in ("llama_server", "koboldcpp", "ollama"):
            return self._call_koboldcpp(model_id, messages, thinking, tools)
        else:
            return self._call_groq(model_id, messages, thinking, tools)

    def call_stream(self, model_id, messages, thinking=False, tools=None):
        provider = registry.provider_for(model_id)
        if provider in ("llama_server", "koboldcpp", "ollama"):
            return self._call_koboldcpp_stream(model_id, messages, thinking, tools)
        elif provider == "google":
            return self._call_google_stream(model_id, messages, thinking, tools)
        else:
            return self._call_groq_stream(model_id, messages, thinking, tools)

    def _call_koboldcpp(self, model_id, messages, thinking=False, tools=None):
        backend_label = "local LLM server"
        try:
            import llama_server_manager
            backend_label = "llama-server" if llama_server_manager.is_llama_server_enabled() else "KoboldCpp"
        except Exception:
            pass
        if not ensure_model_running(model_id):
            return f"Error: Failed to start {backend_label} for {model_id}."

        wake_gpu_clocks("high")
            
        port = registry.get_port(model_id)
        max_out = registry.max_output_tokens(model_id)
        
        # Deep copy messages so we don't mutate the original list for future retries
        payload_messages = _sanitize_kobold_messages(model_id, messages, thinking)

        payload = {
            "messages": payload_messages, 
            "stream": False, 
            "temperature": 1.0, 
            "top_p": 0.95,
            "top_k": 64,
            "max_tokens": max_out
        }
        
        from thinking_manager import apply_thinking_config_koboldcpp
        apply_thinking_config_koboldcpp(model_id, payload, thinking)
        
        if tools:
            payload["tools"] = tools
            
        endpoint = f"http://127.0.0.1:{port}/v1/chat/completions"
        req = urllib.request.Request(endpoint, headers={"Content-Type": "application/json"}, data=json.dumps(payload).encode("utf-8"))
        
        try:
            with urllib.request.urlopen(req, timeout=120) as response:
                data = json.loads(response.read().decode("utf-8"))
                choice = data.get("choices", [{}])[0]
                msg = choice.get("message", {})
                if "tool_calls" in msg and msg["tool_calls"]:
                    normalized_calls = []
                    for i, tc in enumerate(msg["tool_calls"]):
                        fn = tc.get("function", {})
                        raw_args = fn.get("arguments", {})
                        parsed_args = _parse_tool_args_safely(raw_args)
                        normalized_calls.append({
                            "id": tc.get("id") or f"call_{i}",
                            "type": "function",
                            "function": {
                                "name": fn.get("name", ""),
                                "arguments": parsed_args
                            }
                        })
                    return {"tool_calls": normalized_calls}
                content = msg.get("content", "")
                if content and tools:
                    from tools.tool_registry import tool_registry
                    parsed_calls = tool_registry.parse_gemma_tool_call(content)
                    if parsed_calls:
                        return {"tool_calls": parsed_calls}
                
                return content
        except Exception as e:
            return f"Error connecting to {backend_label} ({e})."

    def _call_google(self, model_id, messages, thinking=False, tools=None):
        client = getattr(self, "google_client", None) or getattr(self, "gemini_client", None)
        if not client: return "Error: Google client not initialized."
        system_text = ""
        contents = []
        from google.genai import types
        import json
        for msg in messages:
            if msg["role"] == "system":
                system_text += msg["content"] + "\n"
            elif msg["role"] == "tool":
                try:
                    result_dict = json.loads(msg["content"]) if isinstance(msg["content"], str) else msg["content"]
                    part = types.Part.from_function_response(name=msg.get("name", "tool"), response=result_dict)
                    contents.append(types.Content(role="user", parts=[part]))
                except Exception as e:
                    contents.append(types.Content(role="user", parts=[types.Part.from_text(text=str(msg["content"]))]))
            else:
                role = "user" if msg["role"] == "user" else "model"
                parts = []
                if msg.get("content"):
                    if isinstance(msg["content"], list):
                        for item in msg["content"]:
                            if item.get("type") == "text":
                                parts.append(types.Part.from_text(text=item.get("text", "")))
                            elif item.get("type") == "image_url":
                                import base64
                                b64 = item["image_url"]["url"].split(",", 1)[-1]
                                try:
                                    img_bytes = base64.b64decode(b64)
                                    parts.append(types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"))
                                except Exception:
                                    pass
                    else:
                        import re
                        clean_content = re.sub(r"<\|channel>thought.*?<channel\|>", "", msg["content"], flags=re.DOTALL | re.IGNORECASE).strip()
                        if clean_content:
                            parts.append(types.Part.from_text(text=clean_content))
                if msg.get("tool_calls"):
                    for tc in msg["tool_calls"]:
                        fn = tc.get("function", {})
                        if isinstance(fn, dict):
                            args = fn.get("arguments", {})
                            args = _parse_tool_args_safely(args)
                            parts.append(types.Part.from_function_call(name=fn.get("name", ""), args=args))
                if not parts:
                    parts.append(types.Part.from_text(text=""))
                contents.append(types.Content(role=role, parts=parts))

        max_out = registry.max_output_tokens(model_id)
        config_kwargs = {"system_instruction": system_text.strip() if system_text else None, "max_output_tokens": max_out}
        from thinking_manager import apply_thinking_config_gemini
        apply_thinking_config_gemini(model_id, config_kwargs, thinking)
        if tools:
            google_tools = [{"function_declarations": [t["function"] for t in tools]}]
            config_kwargs["tools"] = google_tools

        history = contents[:-1]
        last_message = contents[-1].parts if contents else [types.Part.from_text(text="")]
        
        import time as _t
        max_attempts = 3
        response = None
        for attempt in range(1, max_attempts + 1):
            try:
                chat = client.chats.create(model=model_id, config=types.GenerateContentConfig(**config_kwargs), history=history)
                response = chat.send_message(last_message)  # type: ignore
                break
            except Exception as e:
                err_s = str(e).lower()
                is_503 = ("503" in err_s or "unavailable" in err_s or "overloaded" in err_s)
                if is_503 and attempt < max_attempts:
                    backoff = 1.5 * attempt
                    print(f"⏳ [llm_transport.py] Google sync 503 UNAVAILABLE on {model_id} (attempt {attempt}/{max_attempts}); retrying in {backoff:.1f}s...")
                    _t.sleep(backoff)
                    continue
                raise
        assert response is not None
        
        if response.function_calls:
            calls = []
            for i, fc in enumerate(response.function_calls):
                calls.append({
                    "id": f"call_google_{i}",
                    "type": "function",
                    "function": {
                        "name": fc.name,
                        "arguments": fc.args or {}
                    }
                })
            return {"tool_calls": calls}
            
        text_parts = []
        if response.candidates and response.candidates[0].content and response.candidates[0].content.parts:
            for p in response.candidates[0].content.parts:
                is_thought = getattr(p, 'thought', False)
                p_text = getattr(p, 'text', '')
                if is_thought:
                    thought_content = is_thought if isinstance(is_thought, str) else p_text
                    if thought_content:
                        text_parts.append(f"<|channel>thought\n{thought_content}\n<channel|>\n")
                elif p_text:
                    text_parts.append(p_text)
                    
        return "".join(text_parts) if text_parts else response.text

    _call_gemini = _call_google

    def _call_groq(self, model_id, messages, thinking=False, tools=None):
        if self.groq_client is None:
            raise RuntimeError("GROQ_API_KEY is not configured. Add it in Settings or use a local model.")
        max_out = registry.max_output_tokens(model_id)
        kwargs = {"messages": messages, "model": model_id, "max_tokens": max_out}
        from thinking_manager import apply_thinking_config_groq
        apply_thinking_config_groq(model_id, kwargs, thinking)
        if tools: kwargs["tools"] = tools
        completion = self.groq_client.chat.completions.create(**kwargs)
        msg = completion.choices[0].message
        if msg.tool_calls:
            calls = []
            for i, call in enumerate(msg.tool_calls):
                raw_args = call.function.arguments
                parsed_args = _parse_tool_args_safely(raw_args)
                calls.append({
                    "id": getattr(call, "id", f"call_{i}"),
                    "type": "function",
                    "function": {
                        "name": call.function.name,
                        "arguments": parsed_args
                    }
                })
            return {"tool_calls": calls}
        return msg.content

    def _debug_log_kobold_payload_diff(self, model_id, payload):
        """Log KoboldCpp payload hash diffs across consecutive requests when OSIA_DEBUG_KV_DIFF=1."""
        def _sha(obj):
            return hashlib.sha256(
                json.dumps(obj, sort_keys=True, default=str).encode("utf-8")
            ).hexdigest()

        tools_hash = _sha(payload.get("tools"))
        params = {k: v for k, v in payload.items() if k not in ("messages", "tools")}
        params_hash = _sha(params)
        param_key_hashes = {k: _sha(v) for k, v in params.items()}
        msgs = payload.get("messages") or []
        msg_hashes = [_sha(m) for m in msgs]

        curr_fp = {
            "tools_hash": tools_hash,
            "tools_count": len(payload.get("tools") or []),
            "params_hash": params_hash,
            "param_key_hashes": param_key_hashes,
            "msg_hashes": msg_hashes,
        }

        prev_fp = getattr(self, "_last_kobold_payload_fp", None)
        if prev_fp is not None:
            diffs = []
            if prev_fp["tools_hash"] != curr_fp["tools_hash"]:
                diffs.append(
                    f"tools_hash changed ({prev_fp['tools_hash'][:12]}[{prev_fp['tools_count']}] -> "
                    f"{curr_fp['tools_hash'][:12]}[{curr_fp['tools_count']}])"
                )
            if prev_fp["params_hash"] != curr_fp["params_hash"]:
                all_keys = sorted(set(prev_fp["param_key_hashes"]) | set(curr_fp["param_key_hashes"]))
                changed_keys = [
                    k for k in all_keys
                    if prev_fp["param_key_hashes"].get(k) != curr_fp["param_key_hashes"].get(k)
                ]
                diffs.append(f"params_hash changed (keys={changed_keys})")

            prev_msgs = prev_fp["msg_hashes"]
            curr_msgs = curr_fp["msg_hashes"]
            shared_len = min(len(prev_msgs), len(curr_msgs))
            first_diff = next((i for i in range(shared_len) if prev_msgs[i] != curr_msgs[i]), None)
            if first_diff is None and len(prev_msgs) != len(curr_msgs):
                first_diff = shared_len

            if first_diff is not None:
                kind = "prefix_mutated" if first_diff < shared_len else "appended"
                diffs.append(
                    f"messages[{first_diff}] first diff ({kind}, msgs {len(prev_msgs)} -> {len(curr_msgs)})"
                )

            summary = "; ".join(diffs) if diffs else f"identical payload (msgs={len(curr_msgs)})"
            print(f"🔍 [KV_DIFF {model_id}] {summary}")
        else:
            print(
                f"🔍 [KV_DIFF {model_id}] baseline: msgs={len(msg_hashes)}, "
                f"tools={curr_fp['tools_hash'][:12]}[{curr_fp['tools_count']}], "
                f"params={params_hash[:12]}"
            )

        self._last_kobold_payload_fp = curr_fp

    async def _call_koboldcpp_stream(self, model_id, messages, thinking=False, tools=None):
        import asyncio
        self._last_local_n_tokens = None
        using_llama_server = False
        try:
            import llama_server_manager
            using_llama_server = llama_server_manager.is_llama_server_enabled()
        except Exception:
            pass
        backend_label = "llama-server" if using_llama_server else "KoboldCpp"
        model_ready = await asyncio.to_thread(ensure_model_running, model_id)
        if not model_ready:
            raise RuntimeError(f"Failed to start {backend_label} for {model_id}.")

        # Poke amdgpu performance level before starting inference stream
        await asyncio.to_thread(wake_gpu_clocks, "high")

        port = registry.get_port(model_id)
        max_out = registry.max_output_tokens(model_id)

        # Auto-restore Gen 4 SSD KV/DeltaNet slot on boot, model switch, or thread switch
        if using_llama_server and port:
            try:
                import llama_server_manager
                await asyncio.to_thread(
                    llama_server_manager.restore_slot_if_needed,
                    model_id,
                    port,
                    getattr(self, "_active_thread_id", None),
                )
            except Exception:
                pass

        payload_messages = _sanitize_kobold_messages(model_id, messages, thinking)

        payload: dict[str, object] = {
            "messages": payload_messages, 
            "stream": True, 
            "temperature": 1.0, 
            "top_p": 0.95,
            "top_k": 64,
            "max_tokens": max_out
        }
        if using_llama_server:
            payload["cache_prompt"] = True
            payload["id_slot"] = 0
            payload["stream_options"] = {"include_usage": True}
        
        from thinking_manager import apply_thinking_config_koboldcpp
        apply_thinking_config_koboldcpp(model_id, payload, thinking)
        
        if tools:
            payload["tools"] = tools
            
        import time
        t_kobold_start = time.perf_counter()
        endpoint = f"http://127.0.0.1:{port}/v1/chat/completions"
        # 300s read timeout prevents premature abort on large cold prefills;
        # reusing a persistent verify=False client on loopback skips ~195ms Windows
        # SSL certificate-store initialization per request.
        timeout = httpx.Timeout(connect=120.0, read=300.0, write=15.0, pool=15.0)

        if os.environ.get("OSIA_DEBUG_KV_DIFF") == "1":
            self._debug_log_kobold_payload_diff(model_id, payload)

        try:
            client = self._kobold_async_client
            if client is None or client.is_closed:
                # 15s keepalive_expiry closes idle loopback sockets before llama-server drops them,
                # eliminating Windows asyncio WinError 10054 ProactorBasePipeTransport tracebacks.
                client = httpx.AsyncClient(
                    verify=False,
                    timeout=timeout,
                    limits=httpx.Limits(max_keepalive_connections=4, keepalive_expiry=15.0),
                )
                self._kobold_async_client = client
            print(f"⏱️ [llm_transport.py] Local LLM request started at: {time.perf_counter() - t_kobold_start:.3f}s")
            async with client.stream("POST", endpoint, json=payload, timeout=timeout) as response:
                response.raise_for_status()
                first_chunk = True
                # When Bonsai/Qwen templates open '<think>\n' inside add_generation_prompt,
                # llama-server may stream reasoning tokens inside delta.content up to '</think>'.
                in_reasoning = False
                # Qwen 4 uses `--reasoning-format deepseek` natively (streams delta.reasoning_content),
                # so it must NOT trigger the legacy inline `<think>` content-buffering heuristic.
                mid_low_stream = model_id.lower()
                is_qwen_think_prompt = bool(
                    thinking
                    and "qwen4" not in mid_low_stream
                    and ("bonsai" in mid_low_stream or "qwen" in mid_low_stream)
                )
                in_inline_think = False
                inline_think_checked = False
                inline_buf = ""
                tool_calls_buffer = {}
                consecutive_channel_tags = 0
                _channel_tag_re = re.compile(r"<\|?channel>(?:thought)?|</?channel\|?>", re.IGNORECASE)

                async for line in response.aiter_lines():
                    if not line or line.startswith(":") or line == "data: [DONE]":
                        continue
                    if line.startswith("data: "):
                        line = line[6:]
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    # Capture exact llama-server slot token count from timings / usage chunks
                    timings = data.get("timings")
                    if isinstance(timings, dict):
                        t_total = (
                            int(timings.get("cache_n", 0) or 0)
                            + int(timings.get("prompt_n", 0) or 0)
                            + int(timings.get("predicted_n", 0) or 0)
                        )
                        if t_total > 0:
                            self._last_local_n_tokens = t_total
                    usage = data.get("usage")
                    if isinstance(usage, dict):
                        u_total = int(usage.get("total_tokens", 0) or 0)
                        if u_total <= 0:
                            u_total = int(usage.get("prompt_tokens", 0) or 0) + int(usage.get("completion_tokens", 0) or 0)
                        if u_total > 0 and (self._last_local_n_tokens is None or u_total > self._last_local_n_tokens):
                            self._last_local_n_tokens = u_total

                    choices = data.get("choices", [])
                    if not choices:
                        continue

                    delta = choices[0].get("delta", {})
                    if first_chunk and (
                        delta.get("content")
                        or delta.get("reasoning_content")
                        or delta.get("tool_calls")
                    ):
                        print(f"⏱️ [llm_transport.py] First local chunk received at: {time.perf_counter() - t_kobold_start:.3f}s")
                        first_chunk = False

                    if "tool_calls" in delta and delta["tool_calls"]:
                        if in_inline_think and inline_buf:
                            yield inline_buf.replace("</think>", "")
                            inline_buf = ""
                        if in_reasoning or in_inline_think:
                            yield "\n<channel|>\n"
                            in_reasoning = False
                            in_inline_think = False
                        for tc in delta["tool_calls"]:
                            idx = tc.get("index", 0)
                            if idx not in tool_calls_buffer:
                                call_id = tc.get("id") or f"call_{idx}_{int(time.time()*1000)}"
                                fn = tc.get("function", {})
                                name = fn.get("name", "") if isinstance(fn, dict) else ""
                                args = fn.get("arguments", "") if isinstance(fn, dict) else ""
                                tool_calls_buffer[idx] = {
                                    "id": call_id,
                                    "type": "function",
                                    "name": name,
                                    "arguments": args
                                }
                            else:
                                if tc.get("id") and not tool_calls_buffer[idx]["id"]:
                                    tool_calls_buffer[idx]["id"] = tc["id"]
                                fn = tc.get("function", {})
                                if isinstance(fn, dict):
                                    if fn.get("name"):
                                        tool_calls_buffer[idx]["name"] += fn["name"]
                                    if fn.get("arguments"):
                                        tool_calls_buffer[idx]["arguments"] += fn["arguments"]
                        continue

                    content = delta.get("content", "")
                    reasoning = delta.get("reasoning_content", "")

                    # Degenerate Gemma 4 channel-tag repetition loop guard
                    chunk_for_guard = reasoning or content
                    if chunk_for_guard:
                        if _channel_tag_re.search(chunk_for_guard):
                            remainder = _channel_tag_re.sub("", chunk_for_guard).strip()
                            if not remainder:
                                consecutive_channel_tags += 1
                                if consecutive_channel_tags >= 4:
                                    print("⚠️ [llm_transport.py] Aborting degenerate Gemma 4 <|channel> repetition loop.")
                                    break
                                continue
                            else:
                                consecutive_channel_tags = 0
                        elif chunk_for_guard.strip():
                            consecutive_channel_tags = 0

                    if reasoning:
                        inline_think_checked = True
                        if not in_reasoning:
                            if reasoning.strip():
                                yield f"<|channel>thought\n{reasoning}"
                                in_reasoning = True
                        else:
                            yield reasoning
                    elif content:
                        if in_reasoning:
                            yield f"\n<channel|>\n{content}"
                            in_reasoning = False
                            continue

                        if is_qwen_think_prompt and not inline_think_checked:
                            inline_buf += content
                            if len(inline_buf.strip()) < 8 and "</think>" not in inline_buf:
                                continue
                            inline_think_checked = True
                            stripped_start = re.sub(r"^\s*<think>\s*", "", inline_buf)
                            if stripped_start.lstrip().startswith("</think>"):
                                after = re.sub(r"^\s*</think>\s*", "", stripped_start)
                                inline_buf = ""
                                if after:
                                    yield after
                                continue
                            if "</think>" in stripped_start:
                                t_part, c_part = stripped_start.split("</think>", 1)
                                inline_buf = ""
                                if t_part.strip():
                                    yield f"<|channel>thought\n{t_part.strip()}\n<channel|>\n"
                                if c_part.lstrip("\n"):
                                    yield c_part.lstrip("\n")
                                continue
                            in_inline_think = True
                            inline_buf = ""
                            yield f"<|channel>thought\n{stripped_start}"
                            continue

                        if in_inline_think:
                            inline_buf += content
                            if "</think>" in inline_buf:
                                t_part, c_part = inline_buf.split("</think>", 1)
                                inline_buf = ""
                                in_inline_think = False
                                if t_part:
                                    yield t_part
                                yield "\n<channel|>\n"
                                if c_part.lstrip("\n"):
                                    yield c_part.lstrip("\n")
                            elif len(inline_buf) > 12:
                                safe, inline_buf = inline_buf[:-8], inline_buf[-8:]
                                yield safe
                            continue

                        yield content

                if in_inline_think:
                    if inline_buf:
                        yield inline_buf.replace("</think>", "")
                    yield "\n<channel|>\n"
                    in_inline_think = False
                elif inline_buf:
                    yield inline_buf

                if in_reasoning:
                    yield "\n<channel|>\n"
                    in_reasoning = False

                # Consolidate and yield all buffered tool calls
                if tool_calls_buffer:
                    calls = []
                    for idx in sorted(tool_calls_buffer.keys()):
                        entry = tool_calls_buffer[idx]
                        raw_args = entry["arguments"]
                        parsed_args = _parse_tool_args_safely(raw_args)

                        calls.append({
                            "id": entry["id"] or f"call_{idx}",
                            "type": "function",
                            "function": {
                                "name": entry["name"],
                                "arguments": parsed_args,
                                "raw_arguments": raw_args,
                            }
                        })
                    yield {"tool_calls": calls}
        except Exception as e:
            err_detail = f"{type(e).__name__}: {e}" if str(e) else type(e).__name__
            print(f"⚠️ [llm_transport.py] {backend_label} stream error on {model_id}: {err_detail}")
            if not str(e):
                raise RuntimeError(err_detail) from e
            raise
 
 
    def _call_google_stream(self, model_id, messages, thinking=False, tools=None):
        client = getattr(self, "google_client", None) or getattr(self, "gemini_client", None)
        if not client:
            raise RuntimeError("Google client not initialized.")
        system_text = ""
        contents = []
        from google.genai import types
        import json
        for msg in messages:
            if msg["role"] == "system":
                system_text += msg["content"] + "\n"
            elif msg["role"] == "tool":
                try:
                    result_dict = json.loads(msg["content"]) if isinstance(msg["content"], str) else msg["content"]
                    part = types.Part.from_function_response(name=msg.get("name", "tool"), response=result_dict)
                    contents.append(types.Content(role="user", parts=[part]))
                except Exception as e:
                    contents.append(types.Content(role="user", parts=[types.Part.from_text(text=str(msg["content"]))]))
            else:
                role = "user" if msg["role"] == "user" else "model"
                parts = []
                if msg.get("content"):
                    if isinstance(msg["content"], list):
                        for item in msg["content"]:
                            if item.get("type") == "text":
                                parts.append(types.Part.from_text(text=item.get("text", "")))
                            elif item.get("type") == "image_url":
                                import base64
                                b64 = item["image_url"]["url"].split(",", 1)[-1]
                                try:
                                    img_bytes = base64.b64decode(b64)
                                    parts.append(types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"))
                                except Exception:
                                    pass
                    else:
                        import re
                        clean_content = re.sub(r"<\|channel>thought.*?<channel\|>", "", msg["content"], flags=re.DOTALL | re.IGNORECASE).strip()
                        if clean_content:
                            parts.append(types.Part.from_text(text=clean_content))
                if msg.get("tool_calls"):
                    for tc in msg["tool_calls"]:
                        fn = tc.get("function", {})
                        if isinstance(fn, dict):
                            args = fn.get("arguments", {})
                            args = _parse_tool_args_safely(args)
                            parts.append(types.Part.from_function_call(name=fn.get("name", ""), args=args))
                if not parts:
                    parts.append(types.Part.from_text(text=""))
                contents.append(types.Content(role=role, parts=parts))

        max_out = registry.max_output_tokens(model_id)
        config_kwargs = {"system_instruction": system_text.strip() if system_text else None, "max_output_tokens": max_out}
        from thinking_manager import apply_thinking_config_gemini
        apply_thinking_config_gemini(model_id, config_kwargs, thinking)
        if tools:
            google_tools = [{"function_declarations": [t["function"] for t in tools]}]
            config_kwargs["tools"] = google_tools

        history = contents[:-1]
        last_message = contents[-1].parts if contents else [types.Part.from_text(text="")]
        
        import time
        t_google_start = time.perf_counter()
        max_attempts = 3

        for attempt in range(1, max_attempts + 1):
            yielded_any = False
            try:
                chat = client.chats.create(model=model_id, config=types.GenerateContentConfig(**config_kwargs), history=history)
                if attempt == 1:
                    print(f"⏱️ [llm_transport.py] Google chat created at: {time.perf_counter() - t_google_start:.3f}s")
                response = chat.send_message_stream(last_message)  # type: ignore
                if attempt == 1:
                    print(f"⏱️ [llm_transport.py] Google stream requested at: {time.perf_counter() - t_google_start:.3f}s")

                first_chunk = True
                for chunk in response:
                    if first_chunk:
                        print(f"⏱️ [llm_transport.py] First Google chunk received at: {time.perf_counter() - t_google_start:.3f}s")
                        first_chunk = False

                    if chunk.function_calls:
                        calls = []
                        for i, fc in enumerate(chunk.function_calls):
                            calls.append({
                                "id": f"call_google_{i}_{int(time.time()*1000)}",
                                "type": "function",
                                "function": {
                                    "name": fc.name,
                                    "arguments": fc.args or {}
                                }
                            })
                        yielded_any = True
                        yield {"tool_calls": calls}

                    if chunk.candidates and chunk.candidates[0].content and chunk.candidates[0].content.parts:
                        text_parts = []
                        allow_thoughts = bool(thinking and registry.supports_thinking(model_id))
                        for p in chunk.candidates[0].content.parts:
                            is_thought = getattr(p, 'thought', False)
                            p_text = getattr(p, 'text', '')
                            if is_thought:
                                if allow_thoughts:
                                    thought_content = is_thought if isinstance(is_thought, str) else p_text
                                    if thought_content:
                                        text_parts.append(f"<|channel>thought\n{thought_content}\n<channel|>\n")
                            elif p_text:
                                text_parts.append(p_text)
                        if text_parts:
                            yielded_any = True
                            yield "".join(text_parts)
                return
            except Exception as e:
                err_str = str(e).lower()
                is_transient_503 = ("503" in err_str or "unavailable" in err_str or "overloaded" in err_str)
                if is_transient_503 and not yielded_any and attempt < max_attempts:
                    backoff = 1.5 * attempt
                    print(f"⏳ [llm_transport.py] Google 503 UNAVAILABLE on {model_id} (attempt {attempt}/{max_attempts}); retrying in {backoff:.1f}s...")
                    time.sleep(backoff)
                    continue
                if "429" in err_str or "resource_exhausted" in err_str or "rate limit" in err_str:
                    from dispatch_manager import dispatch_manager
                    dispatch_manager.mark_cooldown(model_id, 60.0, "Google 429 Resource Exhausted")
                elif is_transient_503:
                    from dispatch_manager import dispatch_manager
                    dispatch_manager.mark_cooldown(model_id, 30.0, "Google 503 Unavailable")
                print(f"⚠️ [llm_transport.py] Google stream error on {model_id}: {e}")
                raise

    _call_gemini_stream = _call_google_stream

    def _call_groq_stream(self, model_id, messages, thinking=False, tools=None):
        if self.groq_client is None:
            raise RuntimeError("GROQ_API_KEY is not configured. Add it in Settings or use a local model.")
        max_out = registry.max_output_tokens(model_id)
        kwargs = {"messages": messages, "model": model_id, "max_tokens": max_out, "stream": True}
        from thinking_manager import apply_thinking_config_groq
        apply_thinking_config_groq(model_id, kwargs, thinking)
        if tools:
            groq_tools = [{"type": "function", "function": t["function"]} for t in tools]
            kwargs["tools"] = groq_tools
            
        import time
        t_groq_start = time.perf_counter()
        print(f"⏱️ [llm_transport.py] Groq stream requested at: {time.perf_counter() - t_groq_start:.3f}s")
        
        try:
            response = self.groq_client.chat.completions.create(**kwargs)
            
            # If API ignores stream=True and returns a ChatCompletion directly
            if hasattr(response, 'choices'):
                msg = response.choices[0].message
                if getattr(msg, "tool_calls", None):
                    calls = []
                    for i, call in enumerate(msg.tool_calls):
                        raw_args = call.function.arguments
                        parsed_args = _parse_tool_args_safely(raw_args)
                        calls.append({
                            "id": getattr(call, "id", f"call_{i}"),
                            "type": "function",
                            "function": {
                                "name": call.function.name,
                                "arguments": parsed_args
                            }
                        })
                    yield {"tool_calls": calls}
                elif msg.content:
                    yield msg.content
                return

            tool_calls_buffer = {}
            first_chunk = True
            in_reasoning = False
            for chunk in response:
                if first_chunk:
                    print(f"⏱️ [llm_transport.py] First Groq chunk received at: {time.perf_counter() - t_groq_start:.3f}s")
                    first_chunk = False
                    
                if hasattr(chunk, 'choices') and chunk.choices:
                    delta = chunk.choices[0].delta
                    if getattr(delta, "tool_calls", None):
                        for tc in delta.tool_calls:
                            idx = getattr(tc, "index", 0)
                            if idx not in tool_calls_buffer:
                                call_id = getattr(tc, "id", None) or f"call_{idx}_{int(time.time()*1000)}"
                                name = tc.function.name if tc.function and tc.function.name else ""
                                args = tc.function.arguments if tc.function and tc.function.arguments else ""
                                tool_calls_buffer[idx] = {"id": call_id, "name": name, "arguments": args}
                            else:
                                if getattr(tc, "id", None) and not tool_calls_buffer[idx]["id"]:
                                    tool_calls_buffer[idx]["id"] = tc.id
                                if tc.function and getattr(tc.function, "name", None):
                                    tool_calls_buffer[idx]["name"] += tc.function.name
                                if tc.function and getattr(tc.function, "arguments", None):
                                    tool_calls_buffer[idx]["arguments"] += tc.function.arguments
                        continue
                    
                    content = getattr(delta, "content", "") or ""
                    reasoning = (getattr(delta, "reasoning_content", "") or getattr(delta, "reasoning", "") or "")
                    allow_thoughts = bool(thinking and registry.supports_thinking(model_id))
                    
                    if reasoning and allow_thoughts:
                        if not in_reasoning:
                            if reasoning.strip():
                                yield f"<|channel>thought\n{reasoning}"
                                in_reasoning = True
                        else:
                            yield reasoning
                    elif content:
                        if in_reasoning:
                            yield f"\n<channel|>\n{content}"
                            in_reasoning = False
                        else:
                            yield content
            
            if tool_calls_buffer:
                calls = []
                for idx in sorted(tool_calls_buffer.keys()):
                    v = tool_calls_buffer[idx]
                    raw_args = v["arguments"]
                    args = _parse_tool_args_safely(raw_args)
                    calls.append({
                        "id": v["id"],
                        "type": "function",
                        "function": {
                            "name": v["name"],
                            "arguments": args
                        }
                    })
                yield {"tool_calls": calls}
        except Exception as e:
            err_str = str(e).lower()
            if "429" in err_str or "rate_limit" in err_str or "ratelimit" in err_str:
                from dispatch_manager import dispatch_manager
                dispatch_manager.mark_cooldown(model_id, 60.0, "Groq 429 Rate Limit")
            print(f"⚠️ [llm_transport.py] Groq stream error on {model_id}: {e}")
            raise

    def call_cheap_model(self, messages, model_id, max_tokens=400):
        # Guard: NEVER allow gemma-4-12b-qat / OnDuty (port 5001) to run cheap background summarization.
        # Background tasks running on port 5001 completely invalidate the user's active chat KV cache!
        if model_id in ("gemma-4-12b-qat", "OnDuty") or registry.get_port(model_id) == 5001:
            print(f"⚠️ [llm_transport.py] Blocked call_cheap_model on {model_id} (port 5001) to protect chat KV cache!")
            return ""

        provider = registry.provider_for(model_id)
        if provider in ("llama_server", "koboldcpp", "ollama"):
            if not ensure_model_running(model_id):
                return ""
            port = registry.get_port(model_id)
            payload = {
                "messages": messages, 
                "stream": False, 
                "temperature": 0.3, 
                "max_tokens": max_tokens
            }
            endpoint = f"http://127.0.0.1:{port}/v1/chat/completions"
            req = urllib.request.Request(endpoint, headers={"Content-Type": "application/json"}, data=json.dumps(payload).encode("utf-8"))
            try:
                with urllib.request.urlopen(req, timeout=120) as response:
                    data = json.loads(response.read().decode("utf-8"))
                    return data.get("choices", [{}])[0].get("message", {}).get("content", "")
            except Exception:
                return ""
        elif provider == "google":
            client = getattr(self, "google_client", None) or getattr(self, "gemini_client", None)
            if not client:
                fallback = next((m for m, cfg in registry.all_models().items() if cfg.get("provider") == "groq"), None)
                if fallback: return self._call_groq(fallback, messages)
                return ""
            system_text = ""
            contents = []
            for msg in messages:
                if msg["role"] == "system":
                    system_text += msg["content"] + "\n"
                else:
                    contents.append({"role": "user" if msg["role"] == "user" else "model", "parts": [{"text": msg["content"]}]})
            from google.genai import types
            history = contents[:-1] if len(contents) > 1 else []
            last_message = contents[-1]["parts"][0]["text"] if contents else ""
            chat = client.chats.create(model=model_id, config=types.GenerateContentConfig(system_instruction=system_text.strip() or None, max_output_tokens=max_tokens), history=history)
            resp = chat.send_message(last_message)
            return resp.text
        else:
            if self.groq_client is None:
                return ""
            eff_max_tokens = max_tokens
            groq_kwargs: dict = {
                "messages": messages,
                "model": model_id,
                "max_tokens": eff_max_tokens,
            }
            mid_low = (model_id or "").lower()
            if "gpt-oss" in mid_low:
                # Reasoning models on Groq spend max_tokens on hidden reasoning unless
                # reasoning_effort is lowered and token headroom is provided.
                groq_kwargs["reasoning_effort"] = "low"
                groq_kwargs["max_tokens"] = max(eff_max_tokens, 1200)
            elif "qwen" in mid_low:
                groq_kwargs["reasoning_effort"] = "none"
            try:
                completion = self.groq_client.chat.completions.create(**groq_kwargs)
            except Exception as exc:
                if "reasoning_effort" in groq_kwargs and "reasoning_effort" in str(exc).lower():
                    groq_kwargs.pop("reasoning_effort", None)
                    completion = self.groq_client.chat.completions.create(**groq_kwargs)
                else:
                    raise
            choice = completion.choices[0]
            content = choice.message.content or ""
            finish_reason = getattr(choice, "finish_reason", None)
            if finish_reason == "length" and len(content.strip()) < 80:
                print(
                    f"⚠️ [llm_transport.py] Cheap model {model_id} hit length limit with truncated output "
                    f"({len(content.strip())} chars); discarding."
                )
                return ""
            return content