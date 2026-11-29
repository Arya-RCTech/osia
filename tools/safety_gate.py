"""
safety_gate.py — Human-in-the-loop confirmation gate for destructive tool actions.
"""

import uuid
import json
import asyncio
import threading
from typing import Dict, Any
from tools.api import pending_tools


def format_tool_preview(name: str, args: dict) -> str:
    """Generates a human-readable preview of the destructive action."""
    if name == "run_shell":
        return f"Execute shell command:\n$ {args.get('command', '')}"
    elif name == "delete_file":
        return f"Permanently delete file or directory:\n{args.get('path', '')}"
    elif name == "move_file":
        return f"Move or rename file/directory:\nFrom: {args.get('src', '')}\nTo:   {args.get('dst', '')}"
    elif name == "rename_file":
        return f"Rename '{args.get('path', '')}' to '{args.get('new_name', '')}'"
    elif name == "write_file":
        path = args.get("path", "")
        mode = args.get("mode", "overwrite")
        content = args.get("content", "")
        lines = content.splitlines()[:8]
        preview_snippet = "\n".join(lines)
        if len(preview_snippet) > 400:
            preview_snippet = preview_snippet[:400] + "..."
        elif len(content.splitlines()) > 8:
            preview_snippet += "\n..."
        return f"Write file ({mode}):\nPath: {path}\nContent preview:\n{preview_snippet}"
    elif name == "patch_file":
        path = args.get("path", "")
        old_text = args.get("old_text", "")
        new_text = args.get("new_text", "")
        old_snippet = old_text if len(old_text) <= 200 else old_text[:200] + "..."
        new_snippet = new_text if len(new_text) <= 200 else new_text[:200] + "..."
        return f"Patch file:\nPath: {path}\n- {old_snippet}\n+ {new_snippet}"
    elif name == "batch_move_or_copy":
        op = str(args.get("operation", "move")).lower()
        verb = "Copy" if op == "copy" else "Move"
        base_dir = args.get("base_dir")
        in_clause = f" in {base_dir}" if base_dir else ""
        groups = args.get("groups")
        items = args.get("items")
        if isinstance(groups, dict) and groups:
            seen_files = set()
            group_parts = []
            for g_name, f_list in groups.items():
                if not isinstance(f_list, list):
                    continue
                unique_in_group = 0
                for fname in f_list:
                    key = str(fname).strip()
                    if key not in seen_files:
                        seen_files.add(key)
                        unique_in_group += 1
                group_parts.append(f"{g_name} ({unique_in_group})")
            total_files = len(seen_files)
            folder_count = len(groups)
            summary = ", ".join(group_parts[:8])
            if len(group_parts) > 8:
                summary += ", ..."
            return f"{verb} {total_files} files{in_clause} across {folder_count} folders: {summary}"
        elif isinstance(items, list) and items:
            sample_lines = []
            for entry in items[:5]:
                if isinstance(entry, dict):
                    s = entry.get("src") or entry.get("source") or ""
                    d = entry.get("dst") or entry.get("destination") or entry.get("new_name") or ""
                    sample_lines.append(f"- {s} -> {d}")
                else:
                    sample_lines.append(f"- {entry}")
            if len(items) > 5:
                sample_lines.append(f"... (+{len(items) - 5} more)")
            return f"{verb} {len(items)} files{in_clause}:\n" + "\n".join(sample_lines)
        return f"{verb} batch files{in_clause}"
    elif name == "batch_delete_files":
        paths = args.get("paths") or []
        base_dir = args.get("base_dir")
        in_clause = f" in {base_dir}" if base_dir else ""
        sample_lines = [f"- {p}" for p in paths[:8]]
        if len(paths) > 8:
            sample_lines.append(f"... (+{len(paths) - 8} more)")
        return f"Permanently delete {len(paths)} files/directories{in_clause}:\n" + "\n".join(sample_lines)
    else:
        return f"Execute {name} with arguments: {json.dumps(args)}"


def create_pending_confirmation(name: str, args: dict) -> Dict[str, Any]:
    """
    Registers a pending tool confirmation request in memory with a threading.Event.
    Returns the serialized dict without internal synchronization objects.
    """
    task_id = uuid.uuid4().hex[:10]
    preview = format_tool_preview(name, args)
    event = threading.Event()

    pending_tools[task_id] = {
        "task_id": task_id,
        "name": name,
        "args": args,
        "preview": preview,
        "status": "pending",
        "_event": event,
    }

    return {
        "task_id": task_id,
        "name": name,
        "args": args,
        "preview": preview,
        "status": "pending",
    }


async def wait_for_confirmation(task_id: str, timeout: float = 300.0) -> str:
    """
    Asynchronously awaits confirmation for a pending destructive tool call.
    Returns 'approve', 'deny', or 'timeout'.
    """
    try:
        if task_id not in pending_tools:
            return "timeout"

        entry = pending_tools[task_id]
        event = entry.get("_event")

        if not isinstance(event, threading.Event):
            return entry.get("status", "timeout")

        signaled = await asyncio.to_thread(event.wait, timeout)
        if not signaled:
            entry["status"] = "timeout"
            return "timeout"

        return entry.get("status", "timeout")
    finally:
        pending_tools.pop(task_id, None)


def wait_for_confirmation_sync(task_id: str, timeout: float = 300.0) -> str:
    """
    Synchronously awaits confirmation for a pending destructive tool call.
    Returns 'approve', 'deny', or 'timeout'.
    """
    try:
        if task_id not in pending_tools:
            return "timeout"

        entry = pending_tools[task_id]
        event = entry.get("_event")

        if not isinstance(event, threading.Event):
            return entry.get("status", "timeout")

        signaled = event.wait(timeout=timeout)
        if not signaled:
            entry["status"] = "timeout"
            return "timeout"

        return entry.get("status", "timeout")
    finally:
        pending_tools.pop(task_id, None)


def cancel_all_pending() -> int:
    """Immediately deny and wake all pending confirmation requests (e.g. on Stop or Shutdown)."""
    cancelled_count = 0
    for entry in list(pending_tools.values()):
        if isinstance(entry, dict) and entry.get("status") == "pending":
            entry["status"] = "denied"
            ev = entry.get("_event")
            if isinstance(ev, threading.Event):
                ev.set()
            cancelled_count += 1
    return cancelled_count


