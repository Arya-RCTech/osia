import os
import re
import json
import time
from typing import Callable, Dict, Any, List, Optional, Tuple
from pydantic import BaseModel, Field

CANONICAL_PACK_ORDER = ["core", "web", "doc_rag", "fs_read", "grep", "fs_write", "shell"]

DEFAULT_TOOL_DOMAINS = {
    "get_time": "time",
    "search_tools": "core",
    "memory_query": "core",
    "web_search": "core",
    "eval_math": "core",
    "music_control": "core",
    "music_library": "core",
    "fetch_url": "web",
    "list_library_documents": "doc_rag",
    "search_document": "doc_rag",
    "list_directory": "fs_read",
    "find_files": "fs_read",
    "read_file": "fs_read",
    "inspect_file_metadata": "fs_read",
    "grep_files": "grep",
    "write_file": "fs_write",
    "patch_file": "fs_write",
    "move_file": "fs_write",
    "copy_file": "fs_write",
    "delete_file": "fs_write",
    "create_directory": "fs_write",
    "batch_move_or_copy": "fs_write",
    "batch_delete_files": "fs_write",
    "run_shell": "shell",
}

DEFAULT_PARAM_ALIASES = {
    "get_time": {"tz": "timezone"},
    "search_tools": {
        "q": "query",
        "keyword": "query",
        "keywords": "query",
        "name": "query",
        "tool": "query",
        "capability": "query",
    },
    "web_search": {
        "q": "query",
        "search_query": "query",
        "keyword": "query",
        "keywords": "query",
        "num_results": "max_results",
        "limit": "max_results",
        "k": "max_results",
    },
    "fetch_url": {
        "link": "url",
        "webpage": "url",
        "uri": "url",
        "href": "url",
        "target_url": "url",
        "query": "focus_query",
        "focus": "focus_query",
        "topic": "focus_query",
    },
    "read_file": {"path": "path", "file": "path", "file_path": "path"},
    "move_file": {"source": "src", "destination": "dst", "from": "src", "to": "dst"},
    "copy_file": {"source": "src", "destination": "dst", "from": "src", "to": "dst"},
    "delete_file": {"file": "path", "file_path": "path"},
    "list_directory": {"dir": "path", "folder": "path", "directory": "path"},
    "find_files": {"query": "pattern", "name": "pattern"},
    "run_shell": {"cmd": "command"},
    "memory_query": {
        "q": "query",
        "search": "query",
        "topic": "query",
        "hours": "hours_ago",
        "last_hours": "hours_ago",
        "time_window": "hours_ago",
        "from_date": "start_date",
        "after": "start_date",
        "since": "start_date",
        "to_date": "end_date",
        "before": "end_date",
        "until": "end_date",
    },
    "eval_math": {
        "expr": "expression",
        "query": "expression",
        "q": "expression",
        "input": "expression",
        "math": "expression",
        "formula": "expression",
    },
    "music_control": {
        "cmd": "action",
        "command": "action",
        "q": "query",
        "queries": "query",
        "song": "query",
        "songs": "query",
        "track": "query",
        "tracks": "query",
        "path": "query",
        "paths": "query",
        "artist": "query",
        "folder": "query",
        "val": "value",
        "level": "value",
    },
    "music_library": {
        "cmd": "action",
        "q": "query",
        "path": "query",
        "dir": "query",
        "folder": "query",
        "directory": "query",
        "k": "limit",
    },
}


def _clean_description(desc: str, max_words: int = 12, strip_examples: bool = False) -> str:
    """Truncates description strings cleanly to <= max_words."""
    if not desc:
        return ""
    cleaned = desc.strip()
    if strip_examples:
        # Remove parenthetical examples and leading filler words to keep pinned schemas lean
        cleaned = re.sub(r"\s*\([^)]*\)", "", cleaned)
        cleaned = re.sub(r"^(?:Optional\s+|The\s+|A\s+|An\s+)", "", cleaned, flags=re.IGNORECASE)
    words = cleaned.split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words]).rstrip(".,;:-")


def _clean_schema_node(node: Any) -> Any:
    """
    Recursively strips 'title' from all levels, strips 'default': None,
    collapses Pydantic v2 anyOf with null, and compresses parameter descriptions.
    """
    if isinstance(node, dict):
        node = dict(node)
        # 1. Strip title
        node.pop("title", None)

        # 2. Strip default: None
        if "default" in node and node["default"] is None:
            del node["default"]

        # 3. Collapse Pydantic v2 anyOf: [{"type": X, ...}, {"type": "null"}] (in either order)
        if "anyOf" in node and isinstance(node["anyOf"], list):
            any_of = node["anyOf"]
            null_branches = [b for b in any_of if isinstance(b, dict) and b.get("type") == "null"]
            non_null_branches = [b for b in any_of if isinstance(b, dict) and b.get("type") != "null"]
            if len(null_branches) == 1 and len(non_null_branches) == 1:
                target = non_null_branches[0]
                del node["anyOf"]
                for k, v in target.items():
                    if k not in node:
                        node[k] = v

        # 4. Compress parameter descriptions (drop redundant ones when enum is already explicit)
        if "description" in node and isinstance(node["description"], str):
            if "enum" in node:
                del node["description"]
            else:
                node["description"] = _clean_description(
                    node["description"], max_words=6, strip_examples=True
                )

        # 5. Recurse into all children
        for k, v in list(node.items()):
            node[k] = _clean_schema_node(v)
        return node
    elif isinstance(node, list):
        return [_clean_schema_node(item) for item in node]
    else:
        return node


def compile_slim_schema(name: str, description: str, schema: type[BaseModel]) -> dict:
    """
    Compiles a slim schema for function calling:
    - Calls schema.model_json_schema().
    - Recursively strips 'title' from all levels.
    - Strips 'default': None.
    - Collapses anyOf null variants.
    - Compresses descriptions to minimize pinned schema token footprint.
    - Returns standard function calling schema format.
    """
    if hasattr(schema, "model_json_schema"):
        raw_schema = schema.model_json_schema()
    elif isinstance(schema, dict):
        raw_schema = dict(schema)
    else:
        raw_schema = {}

    cleaned_schema = _clean_schema_node(raw_schema)
    clean_desc = _clean_description(description, max_words=12, strip_examples=True)
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": clean_desc,
            "parameters": cleaned_schema,
        },
    }


def format_tool_result_brief(result: Any, max_chars: int = 240) -> str:
    """Formats a concise one-line summary of a tool's return value for console logging."""
    if not isinstance(result, dict):
        text = str(result)
        return text if len(text) <= max_chars else text[:max_chars] + "..."

    if result.get("error"):
        err_s = str(result["error"]).replace("\n", " ")
        out = f"error={err_s!r}"
        return out if len(out) <= max_chars else out[:max_chars] + "..."

    parts: List[str] = []
    if "ok" in result:
        parts.append(f"ok={result['ok']}")
    if "path" in result:
        parts.append(f"path={os.path.basename(str(result['path'])) or result['path']}")
    if "new_path" in result:
        parts.append(f"new_path={os.path.basename(str(result['new_path'])) or result['new_path']}")
    if "deleted_path" in result:
        parts.append(f"deleted={os.path.basename(str(result['deleted_path'])) or result['deleted_path']}")
    if "content" in result and isinstance(result["content"], str):
        parts.append(f"content={len(result['content'])} chars")
    if "total_lines" in result:
        parts.append(f"lines={result['total_lines']}")
    if "matches" in result and isinstance(result["matches"], list):
        parts.append(f"matches={len(result['matches'])}")
    if "files" in result and isinstance(result["files"], list):
        parts.append(f"files={len(result['files'])}")
    if "dirs" in result and isinstance(result["dirs"], list):
        parts.append(f"dirs={len(result['dirs'])}")
    if "documents" in result and isinstance(result["documents"], list):
        parts.append(f"docs={len(result['documents'])}")
    if "results" in result:
        r_val = result["results"]
        if isinstance(r_val, list):
            parts.append(f"results={len(r_val)} item(s)")
        elif isinstance(r_val, str):
            parts.append(f"results={len(r_val)} chars")
    if "code" in result:
        parts.append(f"code={result['code']}")
    if "stdout" in result and isinstance(result["stdout"], str):
        parts.append(f"stdout={len(result['stdout'])} chars")
    if "stderr" in result and isinstance(result["stderr"], str) and result["stderr"]:
        parts.append(f"stderr={len(result['stderr'])} chars")
    if "bytes_written" in result:
        parts.append(f"bytes={result['bytes_written']}")
    if "replacements" in result:
        parts.append(f"replacements={result['replacements']}")
    if "time" in result:
        parts.append(f"time={result['time']}")
    if "inspected_count" in result:
        parts.append(f"inspected={result['inspected_count']}")
    if "table" in result and isinstance(result["table"], str):
        parts.append(f"table={len(result['table'])} chars")
    if "moved_count" in result:
        parts.append(f"moved={result['moved_count']}")
    if "copied_count" in result:
        parts.append(f"copied={result['copied_count']}")
    if "deleted_count" in result:
        parts.append(f"deleted_count={result['deleted_count']}")
    if "action" in result:
        parts.append(f"action={result['action']}")
    if "player" in result:
        parts.append(f"player={result['player']}")
    if "state" in result:
        parts.append(f"state={result['state']}")
    if "track" in result and result["track"]:
        parts.append(f"track={result['track']}")
    if "tracks" in result and isinstance(result["tracks"], list):
        parts.append(f"tracks={len(result['tracks'])}")
    if "indexed_tracks" in result:
        parts.append(f"indexed_tracks={result['indexed_tracks']}")
    if "errors" in result and isinstance(result["errors"], list) and result["errors"]:
        parts.append(f"errors={len(result['errors'])}")
    if result.get("truncated"):
        parts.append("truncated=True")

    if not parts:
        out = json.dumps(result, ensure_ascii=False, default=str)
    else:
        out = ", ".join(parts)

    return out if len(out) <= max_chars else out[:max_chars] + "..."


class ToolRegistry:
    def __init__(self):
        self._tools: Dict[str, Dict[str, Any]] = {}
        self._tool_aliases: Dict[str, str] = {"rename_file": "move_file"}

    def register(
        self,
        name: str,
        description: str,
        schema: type[BaseModel],
        func: Callable,
        is_destructive: bool = False,
        domain: str = "core",
        parameter_aliases: Optional[Dict[str, str]] = None,
    ):
        """Registers a tool with its Pydantic schema, execution function, domain pack, and slim schema."""
        if domain == "core" and name in DEFAULT_TOOL_DOMAINS:
            domain = DEFAULT_TOOL_DOMAINS[name]

        actual_param_aliases = (
            dict(parameter_aliases)
            if parameter_aliases is not None
            else DEFAULT_PARAM_ALIASES.get(name, {})
        )

        self._tools[name] = {
            "name": name,
            "description": description,
            "schema": schema,
            "func": func,
            "is_destructive": is_destructive,
            "domain": domain,
            "parameter_aliases": actual_param_aliases,
            "slim_schema": compile_slim_schema(name, description, schema),
        }

    def resolve_active_tool_packs(
        self,
        user_message: str,
        prompt_type: str,
        persona_tools: Optional[List[str]] = None,
        sticky_packs: Optional[List[str]] = None,
        has_active_doc: bool = False,
    ) -> List[str]:
        """Resolves active tool domain packs based on persona, user prompt, and sticky packs."""
        if not persona_tools:
            return []

        active = {"core"}
        msg = (user_message or "").lower()

        # web (fetch_url)
        web_patterns = [
            r"\bfetch_url\b",
            r"https?://\S+",
            r"\bwww\.[a-z0-9\-]+\.[a-z]{2,}\b",
            r"\b(fetch|open|read|scrape|extract|summarize)\b.*?\b(url|link|webpage|website|web\s+page)\b",
        ]
        if any(re.search(p, msg, re.DOTALL) for p in web_patterns):
            active.add("web")

        # doc_rag
        doc_rag_patterns = [
            r"\b(search_document|list_library_documents|library)\b",
            r"\b(uploaded|ingested)\s+(?:documents?|files?|pdfs?)\b",
            r"\b(search|find|query|look\s*up|list|show|summarize|check)\b.*?\b(documents?|pdfs?|library)\b",
        ]
        if any(re.search(p, msg, re.DOTALL) for p in doc_rag_patterns) or (
            prompt_type == "tool_execution" and has_active_doc
        ):
            active.add("doc_rag")

        # fs_read
        fs_read_patterns = [
            r"\b(list_directory|find_files|read_file|inspect_file_metadata|plocate)\b",
            r"\b(files?|folders?|director(?:y|ies)|partitions?|disks?|mounts?|subfolders?|music|songs?|tracks?|audios?|videos?|photos?|images?|albums?|artists?|genres?|metadata|tags?|exif|headers?|durations?)\b",
            r"(?:^|\s)(?:/home/|~/|\./|[a-zA-Z]:[\\/]|~[\\/]|\.[\\/]|%[a-zA-Z_]+%)",
            r"\.(?:pdf|md|txt|docx?|xlsx?|pptx?|csv|json|py|sh|ps1|bat|cmd|dart|yaml|yml|log|png|jpe?g|webp|gif|bmp|tiff?|flac|mp3|m4a|aac|ogg|opus|wav|wma|mp4|mkv|webm|avi|mov|zip|tar|gz|tgz|bz2|xz|7z|ts|js|tsx|jsx|css|html|toml|ini|cfg|conf)\b",
            r"\b(list|show|view|find|locate|search|read|open|cat|inspect|examine)\b.*?\b(files?|dir|directory|folder|paths?|code|script|lines?|pattern|contents?|metadata|tags?|headers?|exif|music|songs?|tracks?|audios?|videos?|photos?|images?|albums?|artists?|genres?|durations?)\b",
        ]
        if any(re.search(p, msg, re.DOTALL) for p in fs_read_patterns):
            active.add("fs_read")

        # grep (explicit content/code grep only)
        grep_patterns = [
            r"\b(grep_files|grep|ripgrep)\b",
            r"\b(search|find)\b.*?\b(inside|within|across)\b.*?\b(files?|code|codebase|scripts?|repo)\b",
        ]
        if any(re.search(p, msg, re.DOTALL) for p in grep_patterns):
            active.add("grep")

        # fs_write
        mut_verbs = r"(?:create|make|mkdir|write|save|touch|edit|patch|modify|update|replace|delete|remove|rm|rename|mv|move|copy|cp|organize|sort|group|categorize|classify|arrange|separate)"
        fs_targets = (
            r"(?:"
            r"\b(?:files?|folders?|dir|directory|paths?|code|script|lines?|text|notes?|docs?|documents?|markdown|readme|report|summary|config|log|output|music|songs?|tracks?|audios?|videos?|photos?|images?|albums?|subfolders?)\b"
            r"|"
            r"\.(?:pdf|md|txt|docx?|xlsx?|pptx?|csv|json|py|sh|ps1|bat|cmd|dart|yaml|yml|log|png|jpe?g|webp|gif|flac|mp3|m4a|aac|ogg|opus|wav|wma|mp4|mkv|webm|avi|mov|zip|tar|gz|tgz|bz2|xz|7z|ts|js|tsx|jsx|css|html|toml|ini|cfg|conf)\b"
            r"|"
            r"(?:/home/|~/|\./|[a-zA-Z]:[\\/]|~[\\/]|\.[\\/]|%[a-zA-Z_]+%)"
            r")"
        )
        fs_write_patterns = [
            r"\b(write_file|patch_file|move_file|rename_file|copy_file|delete_file|create_directory|batch_move_or_copy|batch_delete_files|mkdir|touch)\b",
            rf"\b{mut_verbs}\b.*?{fs_targets}",
            rf"{fs_targets}.*?\b{mut_verbs}\b",
        ]
        if any(re.search(p, msg, re.DOTALL) for p in fs_write_patterns):
            active.add("fs_write")
            active.add("fs_read")

        # shell (strictly gated by explicit command/script/execute keywords)
        shell_patterns = [
            r"\b(run_shell|shell\s+script|bash\s+script|batch\s+script|powershell|pwsh)\b",
            r"\b(run|exec|execute)\s+(?:a\s+|the\s+|this\s+)?(?:shell\s+|bash\s+|powershell\s+|pwsh\s+|cmd\s+|batch\s+|terminal\s+)?(?:command|cmd|script)\b",
            r"\b(execute|run\s+command)\b",
            r"\.(?:ps1|bat)\b",
        ]
        if any(re.search(p, msg, re.DOTALL) for p in shell_patterns):
            active.add("shell")

        # Fallback for tool_execution
        if prompt_type == "tool_execution" and active == {"core"}:
            active.add("fs_read")
            if has_active_doc:
                active.add("doc_rag")

        # Sticky packs
        if sticky_packs:
            for pack in sticky_packs:
                if pack in CANONICAL_PACK_ORDER:
                    active.add(pack)
            if "fs_write" in active:
                active.add("fs_read")

        return [p for p in CANONICAL_PACK_ORDER if p in active]

    def get_tools_for_packs(
        self, packs: List[str], persona_tools: Optional[List[str]] = None
    ) -> List[str]:
        """Returns registered tool names in self._tools order whose domain is in active packs and persona."""
        if not packs or (persona_tools is not None and not persona_tools):
            return []

        if persona_tools is None:
            return [
                name
                for name, tool in self._tools.items()
                if tool.get("domain") in packs and (name != "get_time" if "core" in packs else True)
            ]

        allowed_set = {self._tool_aliases.get(t, t) for t in persona_tools}
        if "core" in packs:
            allowed_set.add("search_tools")
            allowed_set.add("memory_query")
            allowed_set.add("web_search")
            allowed_set.add("eval_math")
            allowed_set.add("music_control")
            allowed_set.add("music_library")
            allowed_set.discard("get_time")

        result = []
        for name, tool in self._tools.items():
            if tool.get("domain") in packs and name in allowed_set:
                result.append(name)
        return result

    def get_schemas(self, tool_names: List[str]) -> List[dict]:
        """Returns cached slim JSON schemas for the specified tools, deduplicated and alias-resolved."""
        resolved = []
        seen = set()
        for name in tool_names:
            canonical = self._tool_aliases.get(name, name)
            if canonical not in seen:
                seen.add(canonical)
                resolved.append(canonical)
        return [self._tools[n]["slim_schema"] for n in resolved if n in self._tools]

    def estimate_schemas_tokens(
        self,
        schemas: Optional[List[dict]],
        count_tokens_fn: Optional[Callable[[str], int]] = None,
    ) -> int:
        """Estimates token footprint of schemas using count_tokens_fn or character heuristic."""
        if not schemas:
            return 0
        raw = json.dumps(schemas, separators=(",", ":"))
        if count_tokens_fn is not None:
            try:
                return count_tokens_fn(raw)
            except Exception:
                pass
        return max(1, len(raw) // 4)

    def _find_gemma_tool_spans(self, text: str) -> List[Dict[str, Any]]:
        """
        Scans text for Gemma tool call blocks using balanced-brace tracking,
        ignoring braces inside quotes and Gemma pipe-quotes.
        """
        header_pattern = re.compile(
            r"(?:<\|?tool_call\|?>\s*)?(?:call\s*)?:\s*([a-zA-Z0-9_]+)\s*\{",
            re.IGNORECASE,
        )
        spans = []
        pos = 0
        while pos < len(text):
            m = header_pattern.search(text, pos)
            if not m:
                break

            tool_name = m.group(1)
            brace_start = m.end() - 1  # index of '{'
            scan_idx = m.end()
            depth = 1
            close_idx = -1

            while scan_idx < len(text) and depth > 0:
                # Pipe quotes: <|"|> or |"|
                if text[scan_idx : scan_idx + 5] == '<|"|>':
                    scan_idx += 5
                    while scan_idx < len(text):
                        if text[scan_idx : scan_idx + 5] == '<|"|>':
                            scan_idx += 5
                            break
                        elif text[scan_idx : scan_idx + 3] == '|"|':
                            scan_idx += 3
                            break
                        scan_idx += 1
                    continue

                if text[scan_idx : scan_idx + 3] == '|"|':
                    scan_idx += 3
                    while scan_idx < len(text):
                        if text[scan_idx : scan_idx + 5] == '<|"|>':
                            scan_idx += 5
                            break
                        elif text[scan_idx : scan_idx + 3] == '|"|':
                            scan_idx += 3
                            break
                        scan_idx += 1
                    continue

                # Pipe quotes: <|'|> or <|'| > or |'|
                if (
                    text[scan_idx : scan_idx + 5] == "<|'|>"
                    or text[scan_idx : scan_idx + 6] == "<|'| >"
                ):
                    skip = 6 if text[scan_idx : scan_idx + 6] == "<|'| >" else 5
                    scan_idx += skip
                    while scan_idx < len(text):
                        if (
                            text[scan_idx : scan_idx + 5] == "<|'|>"
                            or text[scan_idx : scan_idx + 6] == "<|'| >"
                        ):
                            scan_idx += 6 if text[scan_idx : scan_idx + 6] == "<|'| >" else 5
                            break
                        elif text[scan_idx : scan_idx + 3] == "|'|":
                            scan_idx += 3
                            break
                        scan_idx += 1
                    continue

                if text[scan_idx : scan_idx + 3] == "|'|":
                    scan_idx += 3
                    while scan_idx < len(text):
                        if (
                            text[scan_idx : scan_idx + 5] == "<|'|>"
                            or text[scan_idx : scan_idx + 6] == "<|'| >"
                        ):
                            scan_idx += 6 if text[scan_idx : scan_idx + 6] == "<|'| >" else 5
                            break
                        elif text[scan_idx : scan_idx + 3] == "|'|":
                            scan_idx += 3
                            break
                        scan_idx += 1
                    continue

                ch = text[scan_idx]

                # Double quotes with backslash escapes
                if ch == '"':
                    scan_idx += 1
                    while scan_idx < len(text):
                        if text[scan_idx] == "\\":
                            scan_idx += 2
                        elif text[scan_idx] == '"':
                            scan_idx += 1
                            break
                        else:
                            scan_idx += 1
                    continue

                # Single quotes with backslash escapes
                if ch == "'":
                    scan_idx += 1
                    while scan_idx < len(text):
                        if text[scan_idx] == "\\":
                            scan_idx += 2
                        elif text[scan_idx] == "'":
                            scan_idx += 1
                            break
                        else:
                            scan_idx += 1
                    continue

                # Braces
                if ch == "{":
                    depth += 1
                    scan_idx += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        close_idx = scan_idx
                        scan_idx += 1
                        break
                    scan_idx += 1
                else:
                    scan_idx += 1

            if depth != 0 or close_idx == -1:
                # Truncated or unclosed brace; skip this candidate and continue scanning
                pos = m.start() + 1
                continue

            args_str = text[brace_start : close_idx + 1]
            trailing_m = re.match(r"\s*(?:<\|?/?tool_call\|?>)?", text[close_idx + 1 :])
            end_idx = (close_idx + 1) + (trailing_m.end() if trailing_m else 0)
            full_match_text = text[m.start() : end_idx]

            is_valid_envelope = (
                "<tool_call" in full_match_text.lower()
                or "tool_call|>" in full_match_text.lower()
                or full_match_text.strip().lower().startswith("call:")
                or tool_name in self._tools
                or tool_name in self._tool_aliases
            )

            spans.append({
                "start": m.start(),
                "end": end_idx,
                "tool_name": tool_name,
                "args_str": args_str,
                "full_match": full_match_text,
                "is_valid_envelope": is_valid_envelope,
            })

            pos = max(end_idx, m.start() + 1)

        return spans

    def _parse_gemma_args(self, args_str: str) -> dict:
        """Sanitizes and parses arguments formatted in Gemma 4 pipe syntax or standard JSON."""
        # 0. Try standard JSON parsing first to preserve valid JSON payloads untouched
        try:
            val = json.loads(args_str.strip())
            if isinstance(val, dict):
                return val
        except Exception:
            pass

        # 1. Convert pipe-wrapped quotes <|"|>(.*?)<|"|> or |"|(.*?)|"| to JSON strings
        cleaned = re.sub(
            r'(?:<\|"\|>|\|"\|)(.*?)(?:<\|"\|>|\|"\|)',
            lambda m: json.dumps(m.group(1)),
            args_str,
            flags=re.DOTALL,
        )
        cleaned = re.sub(
            r"(?:<\|'\|>|\|'\|)(.*?)(?:<\|'\|>|\|'\|)",
            lambda m: json.dumps(m.group(1)),
            cleaned,
            flags=re.DOTALL,
        )
        # Strip any unclosed or stray pipe-quote tokens
        cleaned = re.sub(r'<\|["\']\|>', "", cleaned)

        # 2. Quote unquoted keys (e.g. {path: ...} -> {"path": ...})
        fixed_keys = re.sub(r"([{,]\s*)([a-zA-Z_][a-zA-Z0-9_]*)\s*:", r'\1"\2":', cleaned)

        # 3. Try standard JSON parsing (with unescaped Windows backslash fallback)
        try:
            val = json.loads(fixed_keys)
            if isinstance(val, dict):
                return val
        except json.JSONDecodeError:
            try:
                # Escape raw Windows backslashes (including \b, \t, \n, \r, \f, \u in paths like \backend, \tools)
                escaped_win = re.sub(r'\\(?!["\\])', r"\\\\", fixed_keys)
                val = json.loads(escaped_win)
                if isinstance(val, dict):
                    return val
            except Exception:
                pass
        except Exception:
            pass

        # 4. Try Python literal eval
        try:
            import ast

            val = ast.literal_eval(fixed_keys)
            if isinstance(val, dict):
                return val
        except Exception:
            pass

        # 5. Fallback regex key-value extractor
        kv_pattern = (
            r'([a-zA-Z_][a-zA-Z0-9_]*)\s*:\s*(?:<\|["\']\|>(.*?)<\|["\']\|>|'
            r'"([^"]*)"|\'([^\']*)\'|(\[[^\]]*\])|([a-zA-Z0-9_./\-]+))'
        )
        extracted = {}
        for m in re.finditer(kv_pattern, args_str):
            k = m.group(1)
            val = (
                m.group(2)
                if m.group(2) is not None
                else (
                    m.group(3)
                    if m.group(3) is not None
                    else (
                        m.group(4)
                        if m.group(4) is not None
                        else (m.group(5) if m.group(5) is not None else m.group(6))
                    )
                )
            )
            if val is not None:
                val_clean = val.strip()
                if val_clean.lower() == "true":
                    extracted[k] = True
                elif val_clean.lower() == "false":
                    extracted[k] = False
                elif val_clean.startswith("[") and val_clean.endswith("]"):
                    try:
                        extracted[k] = json.loads(val_clean)
                    except Exception:
                        inner = val_clean[1:-1].strip()
                        items = [i.strip().strip("\"'") for i in inner.split(",") if i.strip()]
                        extracted[k] = [int(i) if i.isdigit() else i for i in items]
                elif val_clean.isdigit():
                    extracted[k] = int(val_clean)
                else:
                    extracted[k] = val_clean
        return extracted

    def parse_gemma_tool_call(self, text: str) -> List[dict]:
        """Parses Gemma-style native tool calls and converts them to standard format."""
        results = []
        spans = self._find_gemma_tool_spans(text)
        for idx, span in enumerate(spans):
            if not span["is_valid_envelope"]:
                continue

            tool_name = span["tool_name"]
            args_str = span["args_str"]
            args = self._parse_gemma_args(args_str)
            if isinstance(args, dict):
                results.append({
                    "id": f"gemma_call_{idx}_{int(time.time() * 1000)}",
                    "type": "function",
                    "function": {
                        "name": tool_name,
                        "arguments": args,
                    },
                })
        return results

    def strip_gemma_tool_calls(self, text: str) -> str:
        """Cleanly removes all Gemma tool call syntax blocks and envelope tags from text."""
        spans = self._find_gemma_tool_spans(text)
        valid_spans = [s for s in spans if s["is_valid_envelope"]]
        cleaned = text
        for span in reversed(valid_spans):
            cleaned = cleaned[: span["start"]] + cleaned[span["end"] :]
        cleaned = re.sub(r"<\|?/?tool_call\|?>", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"<\|?/?tool_response\|?>", "", cleaned, flags=re.IGNORECASE)
        return cleaned.strip()

    def validate_and_coerce_call(
        self, name: str, raw_args: Any
    ) -> Tuple[Optional[str], Optional[dict], Optional[str]]:
        """
        Resolves aliases, validates raw args, applies parameter coercions and Pydantic validation.
        Returns: (resolved_name, clean_args_dict, error_string)
        """
        is_rename = name == "rename_file"
        resolved_name = "move_file" if is_rename else self._tool_aliases.get(name, name)
        if resolved_name not in self._tools:
            return (None, None, f"Tool '{name}' not found.")

        # Parse raw_args
        if isinstance(raw_args, str):
            args = self._parse_gemma_args(raw_args)
        elif isinstance(raw_args, dict):
            args = dict(raw_args)
            if set(args.keys()) == {"raw_arguments"} and isinstance(args.get("raw_arguments"), str):
                args = self._parse_gemma_args(args["raw_arguments"])
        else:
            return (resolved_name, None, f"Invalid argument type for '{resolved_name}'.")

        # Specific rename_file alias mapping (path -> src, new_name -> dst)
        if is_rename:
            if "path" in args and ("src" not in args or args["src"] in (None, "")):
                args["src"] = args.pop("path")
            if "new_name" in args and ("dst" not in args or args["dst"] in (None, "")):
                args["dst"] = args.pop("new_name")

        # Apply parameter aliases defined for the tool
        tool = self._tools[resolved_name]
        param_aliases = tool.get("parameter_aliases", {})
        for alias, canonical in param_aliases.items():
            if alias in args:
                if canonical not in args or args[canonical] in (None, ""):
                    args[canonical] = args.pop(alias)
                else:
                    args.pop(alias, None)

        # Special coercions: read_file
        if resolved_name == "read_file":
            if ("start_line" in args or "end_line" in args) and "lines" not in args:
                start_val = args.pop("start_line", None)
                end_val = args.pop("end_line", None)
                try:
                    start_int = int(start_val) if start_val is not None else 1
                except Exception:
                    start_int = 1
                try:
                    end_int = int(end_val) if end_val is not None else 100
                except Exception:
                    end_int = 100
                args["lines"] = [start_int, end_int]

            if isinstance(args.get("lines"), str):
                nums = re.findall(r"\d+", args["lines"])
                if len(nums) >= 2:
                    args["lines"] = [int(nums[0]), int(nums[1])]
                elif len(nums) == 1:
                    args["lines"] = [int(nums[0]), int(nums[0])]

        # Special coercions: inspect_file_metadata
        if resolved_name == "inspect_file_metadata":
            if isinstance(args.get("fields"), str):
                f_str = args["fields"].strip()
                if f_str.startswith("["):
                    try:
                        parsed_f = json.loads(f_str)
                        if isinstance(parsed_f, list):
                            args["fields"] = [str(x).strip() for x in parsed_f if str(x).strip()]
                    except Exception:
                        args["fields"] = [s.strip().strip("\"'") for s in f_str.strip("[]").split(",") if s.strip()]
                elif f_str:
                    args["fields"] = [s.strip() for s in f_str.split(",") if s.strip()]
                else:
                    args["fields"] = None

        # Special coercions: batch_delete_files
        if resolved_name == "batch_delete_files":
            if isinstance(args.get("paths"), str):
                p_str = args["paths"].strip()
                if p_str.startswith("["):
                    try:
                        parsed_p = json.loads(p_str)
                        if isinstance(parsed_p, list):
                            args["paths"] = parsed_p
                        else:
                            args["paths"] = [p_str]
                    except Exception:
                        args["paths"] = [s.strip().strip("\"'") for s in p_str.strip("[]").split(",") if s.strip()]
                elif p_str:
                    args["paths"] = [p_str]

        # Special coercions: batch_move_or_copy
        if resolved_name == "batch_move_or_copy":
            if isinstance(args.get("groups"), str):
                g_str = args["groups"].strip()
                if g_str:
                    try:
                        parsed_g = json.loads(g_str)
                        if isinstance(parsed_g, dict):
                            args["groups"] = parsed_g
                    except Exception:
                        parsed_g = self._parse_gemma_args(g_str)
                        if isinstance(parsed_g, dict) and parsed_g:
                            args["groups"] = parsed_g
            if isinstance(args.get("items"), str):
                i_str = args["items"].strip()
                if i_str:
                    try:
                        parsed_i = json.loads(i_str)
                        if isinstance(parsed_i, list):
                            args["items"] = parsed_i
                    except Exception:
                        try:
                            import ast
                            parsed_i = ast.literal_eval(i_str)
                            if isinstance(parsed_i, list):
                                args["items"] = parsed_i
                        except Exception:
                            pass
            if not args.get("groups") and not args.get("items"):
                return (
                    resolved_name,
                    None,
                    "Argument validation failed for 'batch_move_or_copy': Either 'groups' (dict of folder -> filenames) or 'items' (list of {'src', 'dst'}) must be provided.",
                )

        # Path expansion: ("path", "src", "dst", "root", "base_dir")
        for key in ("path", "src", "dst", "root", "base_dir"):
            if key in args and isinstance(args[key], str):
                val_stripped = args[key].strip()
                if not (key == "root" and val_stripped in ("global", "*", "all", "", "/")):
                    args[key] = os.path.expandvars(os.path.expanduser(val_stripped))

        if "path_or_paths" in args:
            val_pp = args["path_or_paths"]
            if isinstance(val_pp, str):
                args["path_or_paths"] = os.path.expandvars(os.path.expanduser(val_pp.strip()))
            elif isinstance(val_pp, list):
                args["path_or_paths"] = [
                    os.path.expandvars(os.path.expanduser(p.strip())) if isinstance(p, str) else p
                    for p in val_pp
                ]

        if "paths" in args and isinstance(args["paths"], list):
            expanded_paths = []
            for p in args["paths"]:
                if isinstance(p, str):
                    p_s = p.strip()
                    if p_s.startswith("~") or "$" in p_s:
                        expanded_paths.append(os.path.expandvars(os.path.expanduser(p_s)))
                    else:
                        expanded_paths.append(p)
                else:
                    expanded_paths.append(p)
            args["paths"] = expanded_paths

        # Special coercions: fetch_url (auto-prepend https:// when scheme is omitted)
        if resolved_name == "fetch_url" and isinstance(args.get("url"), str):
            raw_u = args["url"].strip().strip("\"'")
            if raw_u and not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", raw_u):
                raw_u = f"https://{raw_u.lstrip('/')}"
            args["url"] = raw_u

        # Pydantic schema validation
        try:
            validated = tool["schema"](**args)
            return (resolved_name, validated.model_dump(), None)
        except Exception as e:
            return (resolved_name, None, f"Argument validation failed for '{resolved_name}': {str(e)}")

    def execute_validated_tool(self, name: str, clean_args: dict) -> dict:
        """Executes a validated tool function and catches exceptions cleanly."""
        resolved_name = self._tool_aliases.get(name, name)
        if resolved_name not in self._tools:
            err_res = {"error": f"Tool '{name}' not found."}
            print(f"🔧 [Tool] '{name}' returned -> {format_tool_result_brief(err_res)}")
            return err_res

        tool = self._tools[resolved_name]
        try:
            result = tool["func"](**clean_args)
            print(f"🔧 [Tool] '{resolved_name}' returned -> {format_tool_result_brief(result)}")
            return result
        except Exception as e:
            err_res = {"error": f"Tool execution failed: {str(e)}"}
            print(f"🔧 [Tool] '{resolved_name}' returned -> {format_tool_result_brief(err_res)}")
            return err_res

    def execute_tool(self, name: str, args: Any) -> dict:
        """Validates arguments via validate_and_coerce_call and executes the tool function."""
        resolved_name, clean_args, err = self.validate_and_coerce_call(name, args)
        if err or resolved_name is None or clean_args is None:
            return {"error": err or f"Tool '{name}' validation failed."}
        return self.execute_validated_tool(resolved_name, clean_args)

    def is_destructive(self, name: str) -> bool:
        """Checks if a tool requires user confirmation before execution."""
        resolved_name = self._tool_aliases.get(name, name)
        return self._tools.get(resolved_name, {}).get("is_destructive", False)

    def project_tool_output(
        self,
        name: str,
        result: Any,
        max_tokens: Optional[int] = None,
        count_tokens_fn: Optional[Callable[[str], int]] = None,
        max_tokens_cap: Optional[int] = None,
    ) -> dict:
        """
        Projects and truncates tool output to protect LLM context windows.
        Pops internal metadata, slices long text/list fields, and balances document chunks.
        """
        canonical_name = self._tool_aliases.get(name, name)
        if not isinstance(result, dict):
            projected: Dict[str, Any] = {"result": result}
        else:
            projected = dict(result)

        projected.pop("converted_markdown_path", None)
        projected.pop("parser_tier", None)
        projected.pop("sources", None)
        projected.pop("items", None)

        if max_tokens is not None:
            budget = max_tokens
        elif canonical_name == "search_document":
            budget = 3500
        elif canonical_name == "list_directory":
            budget = 3000
        elif canonical_name == "read_file":
            budget = 2500
        elif canonical_name == "run_shell":
            budget = 2000
        elif canonical_name == "inspect_file_metadata":
            budget = 1500
        elif canonical_name in ("fetch_url", "memory_query", "search_tools"):
            budget = 2500
        elif canonical_name == "web_search":
            budget = 1800
        else:
            budget = 1000
        if max_tokens_cap is not None:
            budget = min(budget, max(120, max_tokens_cap))

        def _tok_count(s: str) -> int:
            if not s:
                return 0
            if count_tokens_fn is not None:
                try:
                    return count_tokens_fn(s)
                except Exception:
                    pass
            return max(1, len(s) // 4)

        def _serialized_toks(obj: Any) -> int:
            return _tok_count(json.dumps(obj, separators=(",", ":")))

        def _shrink_text_to_fit(field_name: str, marker_text: str) -> None:
            """Shrink projected[field_name] proportionally until the full JSON payload fits budget."""
            val = projected.get(field_name)
            if not isinstance(val, str) or not val:
                return
            for _ in range(6):
                total_toks = _serialized_toks(projected)
                if total_toks <= budget:
                    break
                val_json_toks = _tok_count(json.dumps(val))
                overhead = max(0, total_toks - val_json_toks)
                target_field_toks = max(60, budget - overhead - 16)
                if val_json_toks <= target_field_toks:
                    # Shrink slightly even if overhead is close so we make progress
                    max_chars = max(120, int(len(val) * 0.80))
                else:
                    ratio = target_field_toks / max(1, val_json_toks)
                    max_chars = max(120, int(len(val) * ratio * 0.90))
                    if max_chars >= len(val):
                        max_chars = max(120, int(len(val) * 0.80))
                head_chars = int(max_chars * 0.75)
                tail_chars = int(max_chars * 0.25)
                if len(val) > (head_chars + tail_chars + len(marker_text)):
                    val = val[:head_chars] + marker_text + val[-tail_chars:]
                elif max_chars < len(val):
                    val = val[:max(80, max_chars)] + "\n[... Output truncated ...]"
                else:
                    break
                projected["truncated"] = True
                projected[field_name] = val

        # 1. Text fields: content, stdout, stderr, results (if string), table
        text_fields = ["content", "stdout", "stderr", "table"]
        if isinstance(projected.get("results"), str):
            text_fields.append("results")

        if canonical_name == "read_file":
            line_trunc_threshold = 150
            head_lines_keep = 110
            tail_lines_keep = 25
        elif canonical_name == "inspect_file_metadata":
            line_trunc_threshold = 70
            head_lines_keep = 55
            tail_lines_keep = 10
        else:
            line_trunc_threshold = 120
            head_lines_keep = 85
            tail_lines_keep = 25

        for field in text_fields:
            if field in projected and isinstance(projected[field], str):
                val = projected[field]
                if _serialized_toks(projected) > budget and _tok_count(json.dumps(val)) > max(60, budget // 2):
                    lines = val.splitlines()
                    if len(lines) > line_trunc_threshold:
                        omitted = len(lines) - (head_lines_keep + tail_lines_keep)
                        marker = f"\n[... Output truncated ({omitted} lines omitted). Use read_file with lines=[start, end] or narrow your query ...]\n"
                        val = "\n".join(lines[:head_lines_keep]) + marker + "\n".join(lines[-tail_lines_keep:])
                        projected["truncated"] = True
                        projected[field] = val

                    _shrink_text_to_fit(field, "\n[... Output truncated. Narrow your query ...]\n")

        # 2. List fields: files, dirs, matches
        for list_field in ("files", "dirs", "matches"):
            if list_field in projected and isinstance(projected[list_field], list):
                lst = projected[list_field]
                # Iteratively shrink proportionally using observed token ratio so as many
                # items as fit within budget are preserved (no blind chop at 80 items).
                min_floor = min(5, len(lst))
                while len(lst) > min_floor:
                    curr_toks = _serialized_toks(projected)
                    if curr_toks <= budget:
                        break
                    ratio = budget / max(1, curr_toks)
                    target_len = max(min_floor, min(len(lst) - 1, int(len(lst) * ratio * 0.90)))
                    head_count = max(1, int(target_len * 0.75))
                    tail_count = max(0, target_len - head_count)
                    new_lst = lst[:head_count] + (lst[-tail_count:] if tail_count > 0 else [])
                    shrink_omitted = len(lst) - len(new_lst)
                    if shrink_omitted <= 0:
                        break
                    lst = new_lst
                    projected[list_field] = lst
                    projected["truncated"] = True
                    projected["omitted_items"] = projected.get("omitted_items", 0) + shrink_omitted

                # If still over budget even at min_floor (e.g. huge match texts), clamp per-item strings and drop trailing items
                if _serialized_toks(projected) > budget and lst:
                    per_item_chars = max(120, int((budget * 3) / max(1, len(lst))))
                    clamped_lst = []
                    for item in lst:
                        if isinstance(item, dict):
                            new_item = dict(item)
                            for txt_key in ("text", "content"):
                                if isinstance(new_item.get(txt_key), str) and len(new_item[txt_key]) > per_item_chars:
                                    new_item[txt_key] = new_item[txt_key][:per_item_chars] + "..."
                                    projected["truncated"] = True
                            clamped_lst.append(new_item)
                        elif isinstance(item, str) and len(item) > per_item_chars:
                            clamped_lst.append(item[:per_item_chars] + "...")
                            projected["truncated"] = True
                        else:
                            clamped_lst.append(item)
                    lst = clamped_lst
                    projected[list_field] = lst

                    while _serialized_toks(projected) > budget and len(lst) > 1:
                        lst = lst[:-1]
                        projected[list_field] = lst
                        projected["truncated"] = True
                        projected["omitted_items"] = projected.get("omitted_items", 0) + 1

        # 3. search_document results (list of parent chunk dicts) — match-centered windowing & guaranteed non-empty
        if canonical_name == "search_document" and isinstance(projected.get("results"), list):
            chunks = [dict(c) if isinstance(c, dict) else c for c in projected["results"]]
            # Extract internal match anchors before token counting so we don't count duplicate text
            anchors: List[str] = []
            for c in chunks:
                if isinstance(c, dict):
                    anchors.append(str(c.pop("_matched_passage", "") or ""))
                else:
                    anchors.append("")
            projected["results"] = chunks

            def _center_slice(text: str, anchor: str, allowed: int) -> str:
                if len(text) <= allowed:
                    return text
                if anchor:
                    probe = anchor.strip()
                    idx = text.find(probe)
                    if idx == -1 and len(probe) > 60:
                        idx = text.find(probe[:60])
                    if idx != -1:
                        match_end = min(len(text), idx + len(probe))
                        match_len = match_end - idx
                        extra = max(0, allowed - match_len)
                        before = extra // 2
                        after = extra - before
                        win_start = max(0, idx - before)
                        win_end = min(len(text), match_end + after)
                        if win_end - win_start < allowed:
                            if win_start == 0:
                                win_end = min(len(text), allowed)
                            elif win_end == len(text):
                                win_start = max(0, len(text) - allowed)
                        # Snap to newline boundaries when close
                        if win_start > 0:
                            nl = text.find("\n", win_start, min(len(text), win_start + 80))
                            if nl != -1 and nl < idx:
                                win_start = nl + 1
                        if win_end < len(text):
                            nl = text.rfind("\n", max(match_end, win_end - 80), win_end)
                            if nl != -1:
                                win_end = nl
                        prefix = "[... earlier passage omitted ...]\n" if win_start > 0 else ""
                        suffix = "\n[... later passage omitted ...]" if win_end < len(text) else ""
                        return prefix + text[win_start:win_end].strip() + suffix
                head = int(allowed * 0.75)
                tail = int(allowed * 0.25)
                marker = "\n[... Content truncated ...]\n"
                if len(text) > (head + tail + len(marker)):
                    return text[:head] + marker + text[-tail:]
                return text[:allowed]

            for _ in range(4):
                curr_tokens = _tok_count(json.dumps(projected, separators=(",", ":")))
                if curr_tokens <= budget or not chunks:
                    break
                total_content_len = sum(len(c.get("content", "")) for c in chunks if isinstance(c, dict))
                if total_content_len <= 0:
                    break
                # Shrink proportionally using actual observed token ratio (with 0.88 safety margin)
                ratio = (budget / max(1, curr_tokens)) * 0.88
                for c, anchor in zip(chunks, anchors):
                    if isinstance(c, dict) and isinstance(c.get("content"), str):
                        c_len = len(c["content"])
                        allowed = max(180, int(c_len * ratio))
                        if allowed < c_len:
                            c["content"] = _center_slice(c["content"], anchor, allowed)
                            projected["truncated"] = True
                projected["results"] = chunks

            # If still over budget with many chunks, drop trailing lower-ranked chunks (never empty!)
            while (
                _tok_count(json.dumps(projected, separators=(",", ":"))) > budget
                and len(chunks) > 1
            ):
                chunks = chunks[:-1]
                projected["results"] = chunks
                projected["truncated"] = True
                projected["omitted_items"] = projected.get("omitted_items", 0) + 1

        # 4. Final hard total-token assertion across directory_details, documents, errors, by_group
        def _trim_nested_dict(d: dict) -> bool:
            """Trim inner lists or pop trailing keys from directory_details / by_group. Returns True if modified."""
            # First trim inner lists inside dict entries
            for k in list(d.keys()):
                v = d[k]
                if isinstance(v, list) and len(v) > 1:
                    new_len = max(1, len(v) // 2)
                    d[k] = v[:new_len]
                    return True
                if isinstance(v, dict):
                    for sub_k in ("files", "dirs", "items", "matches"):
                        sub_v = v.get(sub_k)
                        if isinstance(sub_v, list) and len(sub_v) > 1:
                            v[sub_k] = sub_v[: max(1, len(sub_v) // 2)]
                            return True
            # Otherwise pop the last key
            if d:
                last_k = next(reversed(d))
                d.pop(last_k, None)
                return True
            return False

        if _tok_count(json.dumps(projected, separators=(",", ":"))) > budget:
            for list_field in ("documents", "errors"):
                if isinstance(projected.get(list_field), list):
                    lst = projected[list_field]
                    while (
                        _tok_count(json.dumps(projected, separators=(",", ":"))) > budget
                        and len(lst) > 1
                    ):
                        new_len = max(1, int(len(lst) * 0.6))
                        if new_len >= len(lst):
                            new_len = len(lst) - 1
                        omitted_n = len(lst) - new_len
                        lst = lst[:new_len]
                        projected[list_field] = lst
                        projected["truncated"] = True
                        projected["omitted_items"] = projected.get("omitted_items", 0) + omitted_n
                    if _tok_count(json.dumps(projected, separators=(",", ":"))) > budget and lst:
                        projected[list_field] = []
                        projected["truncated"] = True
                        projected["omitted_items"] = projected.get("omitted_items", 0) + len(lst)

            for dict_field in ("directory_details", "by_group"):
                if isinstance(projected.get(dict_field), dict):
                    d_copy = {
                        k: (dict(v) if isinstance(v, dict) else (list(v) if isinstance(v, list) else v))
                        for k, v in projected[dict_field].items()
                    }
                    projected[dict_field] = d_copy
                    while (
                        _tok_count(json.dumps(projected, separators=(",", ":"))) > budget
                        and d_copy
                    ):
                        if not _trim_nested_dict(d_copy):
                            break
                        projected["truncated"] = True

            # Safety net if any other unprojected field still pushes serialized output over budget:
            # First proportionally shrink any large string fields (never collapse to 100-char stubs!)
            if _serialized_toks(projected) > budget:
                str_keys = sorted(
                    [
                        k for k, v in projected.items()
                        if k not in ("ok", "truncated", "omitted_items", "error", "status")
                        and isinstance(v, str) and len(v) > 120
                    ],
                    key=lambda k: len(projected[k]),
                    reverse=True,
                )
                for k in str_keys:
                    if _serialized_toks(projected) <= budget:
                        break
                    _shrink_text_to_fit(k, "\n[... Output truncated ...]\n")

            if _serialized_toks(projected) > budget:
                for k in list(projected.keys()):
                    if k in ("ok", "truncated", "omitted_items", "error", "status"):
                        continue
                    if _serialized_toks(projected) <= budget:
                        break
                    val = projected[k]
                    if isinstance(val, list) and len(val) > 0:
                        while _serialized_toks(projected) > budget and len(val) > 1:
                            new_len = max(1, int(len(val) * 0.6))
                            if new_len >= len(val):
                                new_len = len(val) - 1
                            projected["omitted_items"] = projected.get("omitted_items", 0) + (len(val) - new_len)
                            val = val[:new_len]
                            projected[k] = val
                            projected["truncated"] = True
                        if _serialized_toks(projected) > budget and val:
                            projected["omitted_items"] = projected.get("omitted_items", 0) + len(val)
                            projected[k] = []
                            projected["truncated"] = True
                    elif isinstance(val, dict) and len(val) > 0:
                        projected[k] = {}
                        projected["truncated"] = True
                    elif isinstance(val, str) and len(val) > 120:
                        _shrink_text_to_fit(k, "\n[... Output truncated ...]\n")
                        if _serialized_toks(projected) > budget and len(str(projected[k])) > 120:
                            projected[k] = str(projected[k])[:100] + "..."
                            projected["truncated"] = True

        return projected

    def get_all_tool_names(self) -> List[str]:
        """Returns a list of all registered tool names."""
        return list(self._tools.keys())


# Singleton registry
tool_registry = ToolRegistry()

# Core tool: get_time
class GetTimeSchema(BaseModel):
    timezone: str = Field(
        default="UTC",
        description="The IANA timezone string (e.g. 'America/New_York', 'Asia/Kolkata', 'Asia/Tehran').",
    )


def get_time(timezone: str = "UTC"):
    from datetime import datetime

    try:
        from zoneinfo import ZoneInfo

        tz = ZoneInfo(timezone)
    except Exception:
        from datetime import timezone as dt_timezone

        tz = dt_timezone.utc
    return {"time": datetime.now(tz).isoformat(), "timezone": timezone}


tool_registry.register(
    name="get_time",
    description="Get the current time in a specific timezone.",
    schema=GetTimeSchema,
    func=get_time,
    is_destructive=False,
    domain="time",
    parameter_aliases={"tz": "timezone"},
)


class SearchToolsSchema(BaseModel):
    query: str = Field(
        default="",
        description="Keywords for the tool or capability you need (e.g. 'write file', 'patch', 'delete', 'move', 'shell', 'document'), or empty/'all' to list all tools.",
    )


_SEARCH_TOOL_SYNONYMS: Dict[str, List[str]] = {
    "write": ["write_file", "patch_file", "create_directory"],
    "save": ["write_file"],
    "create": ["write_file", "create_directory"],
    "edit": ["patch_file", "write_file"],
    "modify": ["patch_file", "write_file"],
    "update": ["patch_file", "write_file"],
    "replace": ["patch_file"],
    "delete": ["delete_file", "batch_delete_files"],
    "remove": ["delete_file", "batch_delete_files"],
    "move": ["move_file", "batch_move_or_copy"],
    "rename": ["move_file"],
    "copy": ["copy_file", "batch_move_or_copy"],
    "organize": ["batch_move_or_copy", "create_directory"],
    "read": ["read_file", "list_directory"],
    "open": ["read_file"],
    "list": ["list_directory", "list_library_documents"],
    "find": ["find_files", "grep_files"],
    "grep": ["grep_files"],
    "metadata": ["inspect_file_metadata"],
    "shell": ["run_shell"],
    "terminal": ["run_shell"],
    "command": ["run_shell"],
    "bash": ["run_shell"],
    "powershell": ["run_shell"],
    "pwsh": ["run_shell"],
    "cmd": ["run_shell"],
    "batch": ["run_shell"],
    "doc": ["search_document", "list_library_documents"],
    "document": ["search_document", "list_library_documents"],
    "pdf": ["read_file", "search_document", "list_library_documents"],
    "music": ["music_control", "music_library"],
    "song": ["music_control", "music_library"],
    "songs": ["music_control", "music_library"],
    "track": ["music_control", "music_library"],
    "tracks": ["music_control", "music_library"],
    "play": ["music_control"],
    "pause": ["music_control"],
    "resume": ["music_control"],
    "stop": ["music_control"],
    "skip": ["music_control"],
    "next": ["music_control"],
    "previous": ["music_control"],
    "volume": ["music_control"],
    "shuffle": ["music_control"],
    "loop": ["music_control"],
    "queue": ["music_control", "music_library"],
    "enqueue": ["music_control"],
    "playlist": ["music_library", "music_control"],
    "playlists": ["music_library"],
    "vlc": ["music_control", "music_library"],
    "audio": ["music_control", "music_library"],
}


def search_tools(query: str = "") -> Dict[str, Any]:
    """Searches registered OSIA tools and returns matching slim JSON schemas so the model can invoke them."""
    q = (query or "").strip().lower()
    available = [
        (name, info)
        for name, info in tool_registry._tools.items()
        if name not in ("get_time", "search_tools")
    ]

    if not q or q in ("all", "*", "list"):
        catalog = [
            {
                "name": name,
                "domain": info.get("domain", "core"),
                "is_destructive": bool(info.get("is_destructive", False)),
                "description": _clean_description(info.get("description", ""), max_words=20),
            }
            for name, info in available
        ]
        return {
            "ok": True,
            "query": query,
            "count": len(catalog),
            "tools": catalog,
            "hint": "Call search_tools(query='<tool name or action>') to get the full parameter schema for specific tools.",
        }

    tokens = [t for t in re.split(r"[^a-z0-9_]+", q) if t]
    synonym_targets = set()
    for tok in tokens:
        for target in _SEARCH_TOOL_SYNONYMS.get(tok, []):
            synonym_targets.add(target)

    scored: List[Tuple[int, str, Dict[str, Any]]] = []
    for name, info in available:
        name_l = name.lower()
        domain_l = str(info.get("domain", "")).lower()
        desc_l = str(info.get("description", "")).lower()
        params_l = json.dumps(info.get("slim_schema", {}).get("function", {}).get("parameters", {})).lower()

        score = 0
        if q == name_l or q in name_l:
            score += 20
        if name in synonym_targets:
            score += 12
        for tok in tokens:
            if tok in name_l:
                score += 8
            if tok in domain_l:
                score += 5
            if tok in desc_l:
                score += 3
            if tok in params_l:
                score += 1

        if score > 0:
            scored.append((score, name, info))

    scored.sort(key=lambda x: (-x[0], x[1]))
    top = scored[:6]
    matched_packs = sorted({info.get("domain", "core") for _, _, info in top})
    matched_tools = [
        {
            "name": name,
            "domain": info.get("domain", "core"),
            "is_destructive": bool(info.get("is_destructive", False)),
            "schema": info["slim_schema"]["function"],
        }
        for _, name, info in top
    ]
    return {
        "ok": True,
        "query": query,
        "count": len(matched_tools),
        "matched_packs": matched_packs,
        "tools": matched_tools,
    }


tool_registry.register(
    name="search_tools",
    description="Search all available OSIA tools (fetch_url, grep_files, file write/patch/delete/move, doc search, shell, etc.) and return their exact parameter schemas so you can call them.",
    schema=SearchToolsSchema,
    func=search_tools,
    is_destructive=False,
    domain="core",
)

# Register File Operations & Document RAG tools
try:
    from tools.file_ops import (
        register_file_ops_tools,
        ListLibraryDocumentsSchema,
        SearchDocumentSchema,
        list_library_documents,
        search_document,
    )

    register_file_ops_tools(tool_registry)
except ImportError:
    try:
        from file_ops import register_file_ops_tools  # type: ignore[import-not-found]

        register_file_ops_tools(tool_registry)
    except Exception as exc:
        import logging

        logging.getLogger(__name__).warning(
            "Failed to register file_ops tools: %s", exc, exc_info=True
        )
except Exception as exc:
    import logging

    logging.getLogger(__name__).warning(
        "Failed to register file_ops tools: %s", exc, exc_info=True
    )

# Register Web Pack tools (web_search, fetch_url)
try:
    from tools.web_ops import register_web_ops_tools

    register_web_ops_tools(tool_registry)
except ImportError:
    try:
        from web_ops import register_web_ops_tools  # type: ignore[import-not-found]

        register_web_ops_tools(tool_registry)
    except Exception as exc:
        import logging

        logging.getLogger(__name__).warning(
            "Failed to register web_ops tools: %s", exc, exc_info=True
        )
except Exception as exc:
    import logging

    logging.getLogger(__name__).warning(
        "Failed to register web_ops tools: %s", exc, exc_info=True
    )

# Register Math / Unit Conversion / Date Evaluator tool (eval_math)
try:
    from tools.math_ops import register_math_ops_tools

    register_math_ops_tools(tool_registry)
except ImportError:
    try:
        from math_ops import register_math_ops_tools  # type: ignore[import-not-found]

        register_math_ops_tools(tool_registry)
    except Exception as exc:
        import logging

        logging.getLogger(__name__).warning(
            "Failed to register math_ops tools: %s", exc, exc_info=True
        )
except Exception as exc:
    import logging

    logging.getLogger(__name__).warning(
        "Failed to register math_ops tools: %s", exc, exc_info=True
    )

# Register Music Playback & Library tools (music_control, music_library)
try:
    from tools.music_ops import register_music_ops_tools

    register_music_ops_tools(tool_registry)
except ImportError:
    try:
        from music_ops import register_music_ops_tools  # type: ignore[import-not-found]

        register_music_ops_tools(tool_registry)
    except Exception as exc:
        import logging

        logging.getLogger(__name__).warning(
            "Failed to register music_ops tools: %s", exc, exc_info=True
        )
except Exception as exc:
    import logging

    logging.getLogger(__name__).warning(
        "Failed to register music_ops tools: %s", exc, exc_info=True
    )
