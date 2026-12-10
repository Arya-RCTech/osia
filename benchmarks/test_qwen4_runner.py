#!/usr/bin/env python3
"""
Standalone launcher & iterative test harness for Qwen 4 35B-A3B (MoE + Engram + MTP)
using OSIA's local ROCm llama-server binary.

Resolves the model directory dynamically from OSIA_MODELS_DIR / database/settings.json
(never hardcodes paths). Supports pre-flight checks (llama-server build version,
SSD mount driver ntfs3 vs fuseblk/ntfs-3g, RAM/VRAM telemetry), flag iteration,
interactive serving, and 2-turn tool + prefix-cache smoke testing.

Examples:
    ./venv/bin/python "osia v0/benchmarks/test_qwen4_runner.py" --mode dry-run
    ./venv/bin/python "osia v0/benchmarks/test_qwen4_runner.py" --mode smoke --ctx 65536
    ./venv/bin/python "osia v0/benchmarks/test_qwen4_runner.py" --mode smoke --ctx 262144 --moe-cache-mib 3500
    ./venv/bin/python "osia v0/benchmarks/test_qwen4_runner.py" --mode serve --ctx 262144
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

# Wire OSIA backend imports without hardcoding workspace root
_SCRIPT_DIR = Path(__file__).resolve().parent
_OSIA_ROOT = _SCRIPT_DIR.parent
_BACKEND_DIR = _OSIA_ROOT / "backend"
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

import llama_server_manager as lsm  # noqa: E402
import qwen4_profile  # noqa: E402

MIN_QWEN4_BUILD = 12973
VALID_REASONING_EFFORTS = qwen4_profile.VALID_QWEN4_REASONING_EFFORTS
ROCM_AVOID_CACHE_SIZES = qwen4_profile.ROCM_AVOID_CACHE_MIB


def read_meminfo() -> dict[str, float]:
    """Read system RAM & swap stats in GiB (Linux /proc/meminfo or Windows psutil)."""
    if sys.platform == "win32":
        try:
            import psutil
            vm = psutil.virtual_memory()
            sw = psutil.swap_memory()
            gib = 1024.0 ** 3
            return {
                "ram_total_gib": vm.total / gib,
                "ram_used_gib": (vm.total - vm.available) / gib,
                "ram_avail_gib": vm.available / gib,
                "swap_used_gib": sw.used / gib,
                "swap_total_gib": sw.total / gib,
            }
        except Exception:
            return {}
    info: dict[str, int] = {}
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2:
                    info[parts[0].rstrip(":")] = int(parts[1])
    except OSError:
        return {}
    gib = 1024.0 * 1024.0
    total = info.get("MemTotal", 0) / gib
    avail = info.get("MemAvailable", 0) / gib
    swap_total = info.get("SwapTotal", 0) / gib
    swap_free = info.get("SwapFree", 0) / gib
    return {
        "ram_total_gib": total,
        "ram_used_gib": max(0.0, total - avail),
        "ram_avail_gib": avail,
        "swap_used_gib": max(0.0, swap_total - swap_free),
        "swap_total_gib": swap_total,
    }


def read_amd_vram() -> dict[str, float]:
    """Read AMD GPU VRAM & GTT usage in GiB from Linux sysfs (empty dict on Windows)."""
    if not sys.platform.startswith("linux"):
        return {}
    drm_root = Path("/sys/class/drm")
    if not drm_root.is_dir():
        return {}
    for card in sorted(drm_root.glob("card[0-9]*")):
        dev = card / "device"
        used_p = dev / "mem_info_vram_used"
        total_p = dev / "mem_info_vram_total"
        if used_p.is_file() and total_p.is_file():
            try:
                vram_used = int(used_p.read_text().strip()) / (1024.0 ** 3)
                vram_total = int(total_p.read_text().strip()) / (1024.0 ** 3)
                out = {"vram_used_gib": vram_used, "vram_total_gib": vram_total}
                gtt_used_p = dev / "mem_info_gtt_used"
                gtt_total_p = dev / "mem_info_gtt_total"
                if gtt_used_p.is_file() and gtt_total_p.is_file():
                    out["gtt_used_gib"] = int(gtt_used_p.read_text().strip()) / (1024.0 ** 3)
                    out["gtt_total_gib"] = int(gtt_total_p.read_text().strip()) / (1024.0 ** 3)
                return out
            except (OSError, ValueError):
                continue
    return {}


def format_telemetry(label: str) -> str:
    mem = read_meminfo()
    gpu = read_amd_vram()
    parts = [f"[{label}]"]
    if gpu:
        s = f"VRAM {gpu['vram_used_gib']:.2f}/{gpu['vram_total_gib']:.2f} GiB"
        if "gtt_used_gib" in gpu:
            s += f" | GTT {gpu['gtt_used_gib']:.2f}/{gpu['gtt_total_gib']:.2f} GiB"
        parts.append(s)
    if mem:
        parts.append(
            f"RAM {mem['ram_used_gib']:.2f}/{mem['ram_total_gib']:.2f} GiB "
            f"(avail {mem['ram_avail_gib']:.2f} GiB, swap {mem['swap_used_gib']:.2f} GiB)"
        )
    return " | ".join(parts)


def detect_mount_fstype(target_path: Path) -> tuple[str, str]:
    """Return (mount_point, fstype) for the mount containing target_path."""
    if sys.platform == "win32":
        drive = target_path.drive or str(target_path.anchor) or "C:"
        return drive, "windows-native"
    resolved = str(target_path.resolve())
    best_mp = ""
    best_fs = "unknown"
    try:
        with open("/proc/mounts", "r", encoding="utf-8") as f:
            for line in f:
                cols = line.split()
                if len(cols) < 3:
                    continue
                mp = cols[1].replace("\\040", " ")
                fs = cols[2]
                if (resolved == mp or resolved.startswith(mp.rstrip("/") + "/")) and len(mp) > len(best_mp):
                    best_mp = mp
                    best_fs = fs
    except OSError:
        pass
    return best_mp or "/", best_fs


def check_llama_server_version(executable: Path) -> tuple[int | None, str]:
    """Query llama-server --version and parse build number."""
    try:
        res = subprocess.run(
            [str(executable), "--version"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        raw = (res.stdout + "\n" + res.stderr).strip()
        m = re.search(r"build\s+(\d+)", raw, re.IGNORECASE)
        if not m:
            m = re.search(r"\bb(\d{4,6})\b", raw)
        build_num = int(m.group(1)) if m else None
        first_line = raw.splitlines()[0] if raw else ""
        return build_num, first_line
    except Exception as exc:
        return None, f"error: {exc}"


def discover_qwen4_files(models_dir: Path) -> tuple[Path | None, Path | None, Path | None]:
    """
    Locate Qwen 4 shard 1, shard 2 (Engram/n-gram table), and mmproj inside models_dir.
    Returns (shard1_path, shard2_path, mmproj_path).
    """
    if not models_dir.is_dir():
        return None, None, None

    ggufs = sorted(models_dir.glob("*.gguf"))
    mmproj: Path | None = None
    shard1: Path | None = None
    shard2: Path | None = None

    for p in ggufs:
        low = p.name.lower()
        if "qwen4" not in low:
            continue
        if "mmproj" in low:
            mmproj = p
        elif "00001-of-00002" in low:
            shard1 = p
        elif "00002-of-00002" in low:
            shard2 = p

    if shard1 is None:
        for p in ggufs:
            low = p.name.lower()
            if "qwen4" in low and "mmproj" not in low and "00002-of-" not in low:
                shard1 = p
                break

    return shard1, shard2, mmproj


def build_qwen4_cmd(
    executable: Path,
    shard1: Path,
    mmproj: Path | None,
    slot_cache_dir: Path | None,
    args: argparse.Namespace,
) -> list[str]:
    cmd: list[str] = [
        str(executable),
        "-m", str(shard1),
        "-ngl", str(args.ngl),
        "-fa", "on",
        "-ctk", str(args.ctk),
        "-ctv", str(args.ctv),
        "-c", str(args.ctx),
        "-b", str(args.batch),
        "-ub", str(args.ubatch),
        "-np", "1",
        "--cache-ram", str(args.cache_ram),
        "--ctx-checkpoints", str(args.ctx_checkpoints),
        "--fit", str(args.fit),
        "--load-mode", str(args.load_mode),
        "--lazy-mode", str(args.lazy_mode),
        "--jinja",
        "--reasoning-format", str(args.reasoning_format),
        "--reasoning-preserve",
        "--host", str(args.host),
        "--port", str(args.port),
    ]

    if args.ncmoe is not None and args.ncmoe >= 0:
        cmd.extend(["-ncmoe", str(args.ncmoe)])
    else:
        cmd.append("-cmoe")

    if args.moe_cache_mib > 0:
        cmd.extend([
            "--moe-cache-mib", str(args.moe_cache_mib),
            "--moe-cache-cpu-share", str(args.moe_cache_cpu_share),
        ])

    if args.ot:
        cmd.extend(["-ot", str(args.ot)])

    if args.mtp_draft_max > 0:
        cmd.extend([
            "--spec-type", "draft-mtp",
            "--spec-draft-n-max", str(args.mtp_draft_max),
            "-ctkd", str(args.ctk),
            "-ctvd", str(args.ctv),
        ])
        if args.spec_draft_ubatch and args.spec_draft_ubatch > 0:
            cmd.extend(["--spec-draft-n-ubatch", str(args.spec_draft_ubatch)])

    if not args.no_mmproj and mmproj is not None and mmproj.is_file():
        cmd.extend(["--mmproj", str(mmproj)])
        if not args.mmproj_gpu:
            cmd.append("--no-mmproj-offload")

    if slot_cache_dir is not None and args.slot_cache:
        slot_cache_dir.mkdir(parents=True, exist_ok=True)
        cmd.extend(["--slot-save-path", str(slot_cache_dir)])

    if args.verbosity is not None:
        cmd.extend(["-lv", str(args.verbosity)])

    if args.threads and args.threads > 0:
        cmd.extend(["-t", str(args.threads)])

    if args.threads_batch and args.threads_batch > 0:
        cmd.extend(["-tb", str(args.threads_batch)])

    for extra in args.extra_flag or []:
        cmd.extend(extra.split())

    return cmd


def wait_for_health(host: str, port: int, proc: subprocess.Popen[str], timeout_s: float = 180.0) -> bool:
    url = f"http://{host}:{port}/health"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    body = json.loads(resp.read().decode("utf-8"))
                    if body.get("status") == "ok":
                        return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def post_chat_completion(
    host: str,
    port: int,
    messages: list[dict[str, Any]],
    reasoning_effort: str,
    tools: list[dict[str, Any]] | None = None,
    max_tokens: int = 96,
    dry_multiplier: float = 0.0,
) -> dict[str, Any]:
    if reasoning_effort not in VALID_REASONING_EFFORTS:
        raise ValueError(f"Invalid reasoning_effort={reasoning_effort!r}; must be one of {VALID_REASONING_EFFORTS}")

    thinking_on = reasoning_effort != "off"
    payload: dict[str, Any] = {
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
        "cache_prompt": True,
        "id_slot": 0,
        "max_tokens": max_tokens,
        "repeat_penalty": 1.0,
        "chat_template_kwargs": {
            "reasoning_effort": reasoning_effort,
            "enable_thinking": thinking_on,
        },
    }
    if thinking_on:
        payload.update({
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "presence_penalty": 0.0,
        })
    else:
        payload.update({
            "temperature": 0.7,
            "top_p": 0.80,
            "top_k": 20,
            "presence_penalty": 1.5,
        })

    if dry_multiplier > 0.0:
        payload["dry_multiplier"] = dry_multiplier

    if tools:
        payload["tools"] = tools

    req = urllib.request.Request(
        f"http://{host}:{port}/v1/chat/completions",
        headers={"Content-Type": "application/json"},
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
    )

    t0 = time.perf_counter()
    first_tok_s: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls_by_idx: dict[int, dict[str, Any]] = {}
    timings: dict[str, Any] = {}
    usage: dict[str, Any] = {}
    chunks_seen = 0

    with urllib.request.urlopen(req, timeout=300.0) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                evt = json.loads(body)
            except json.JSONDecodeError:
                continue
            if evt.get("timings"):
                timings = evt["timings"]
            if evt.get("usage"):
                usage = evt["usage"]
            choices = evt.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            rc = delta.get("reasoning_content")
            ct = delta.get("content")
            tcs = delta.get("tool_calls")
            if (rc or ct or tcs) and first_tok_s is None:
                first_tok_s = time.perf_counter() - t0
                print(f"  ⚡ First token at {first_tok_s:.2f}s", flush=True)
            if rc:
                reasoning_parts.append(str(rc))
                chunks_seen += 1
            if ct:
                content_parts.append(str(ct))
                chunks_seen += 1
            if tcs:
                chunks_seen += 1
                for tc in tcs:
                    idx = int(tc.get("index", 0))
                    entry = tool_calls_by_idx.setdefault(
                        idx,
                        {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                    )
                    if tc.get("id"):
                        entry["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        entry["function"]["name"] += fn["name"]
                    if fn.get("arguments"):
                        entry["function"]["arguments"] += fn["arguments"]
            if chunks_seen > 0 and chunks_seen % 25 == 0:
                elapsed = max(0.001, time.perf_counter() - (t0 + (first_tok_s or 0.0)))
                print(f"  ... {chunks_seen} chunks ({chunks_seen / elapsed:.1f} chunks/s)", flush=True)

    msg: dict[str, Any] = {"role": "assistant", "content": "".join(content_parts)}
    if reasoning_parts:
        msg["reasoning_content"] = "".join(reasoning_parts)
    if tool_calls_by_idx:
        msg["tool_calls"] = [tool_calls_by_idx[i] for i in sorted(tool_calls_by_idx)]
    return {
        "choices": [{"message": msg}],
        "timings": timings,
        "usage": usage,
        "ttft_s": first_tok_s,
    }


def print_turn_metrics(label: str, data: dict[str, Any], elapsed_s: float) -> None:
    timings = data.get("timings") or {}
    usage = data.get("usage") or {}
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    print(f"\n--- {label} ({elapsed_s:.2f}s wall) ---")
    print(
        f"  cache_n={timings.get('cache_n')} | prompt_n={timings.get('prompt_n')} "
        f"({timings.get('prompt_per_second', 0.0):.1f} t/s) | "
        f"predicted_n={timings.get('predicted_n')} "
        f"({timings.get('predicted_per_second', 0.0):.1f} t/s) | "
        f"usage={usage}"
    )
    if msg.get("reasoning_content"):
        rc = str(msg["reasoning_content"]).strip().replace("\n", " ")
        print(f"  reasoning ({len(rc)} chars): {rc[:160]}{'...' if len(rc) > 160 else ''}")
    if msg.get("content"):
        ct = str(msg["content"]).strip().replace("\n", " ")
        print(f"  content ({len(ct)} chars): {ct[:200]}{'...' if len(ct) > 200 else ''}")
    if msg.get("tool_calls"):
        print(f"  tool_calls: {json.dumps(msg['tool_calls'])}")
    print("  " + format_telemetry("After " + label))


def run_smoke_tests(
    host: str,
    port: int,
    reasoning_effort: str,
    dry_multiplier: float,
    max_tokens: int = 96,
) -> bool:
    """
    Runs:
      1) Turn 1 with a tool schema asking to call a mock weather/system tool.
      2) Turn 2 preserving assistant reasoning_content + tool_calls + role='tool' result,
         verifying prefix cache hit (cache_n > 0, small prompt_n) and clean synthesis.
    """
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_disk_usage",
                "description": "Returns free disk space in GiB for a given mount path.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Mount path to inspect."}
                    },
                    "required": ["path"],
                },
            },
        }
    ]

    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": "You are OSIA, a concise local assistant. Use available tools when asked for system measurements.",
        },
        {
            "role": "user",
            "content": "Check free disk space on /media/data using get_disk_usage, then report the result in one sentence.",
        },
    ]

    t0 = time.perf_counter()
    resp1 = post_chat_completion(
        host, port, messages, reasoning_effort=reasoning_effort, tools=tools,
        max_tokens=max_tokens, dry_multiplier=dry_multiplier,
    )
    print_turn_metrics("Turn 1 (tool request)", resp1, time.perf_counter() - t0)

    msg1 = (resp1.get("choices") or [{}])[0].get("message") or {}
    assistant_turn: dict[str, Any] = {
        "role": "assistant",
        "content": msg1.get("content") or "",
    }
    if msg1.get("reasoning_content"):
        assistant_turn["reasoning_content"] = msg1["reasoning_content"]
    tool_calls = msg1.get("tool_calls") or []
    if tool_calls:
        assistant_turn["tool_calls"] = tool_calls
        messages.append(assistant_turn)
        for tc in tool_calls:
            tc_id = tc.get("id") or "call_0"
            fn_name = (tc.get("function") or {}).get("name") or "get_disk_usage"
            messages.append({
                "role": "tool",
                "tool_call_id": tc_id,
                "name": fn_name,
                "content": json.dumps({"path": "/media/data", "free_gib": 312.4, "total_gib": 931.5}),
            })
    else:
        print("⚠️ Turn 1 did not emit a tool_call; running a plain Turn 2 follow-up to test prefix cache.")
        messages.append(assistant_turn)
        messages.append({"role": "user", "content": "Summarize that in 5 words."})

    t1 = time.perf_counter()
    resp2 = post_chat_completion(
        host, port, messages, reasoning_effort=reasoning_effort, tools=tools,
        max_tokens=max_tokens, dry_multiplier=dry_multiplier,
    )
    print_turn_metrics("Turn 2 (prefix-cache synthesis)", resp2, time.perf_counter() - t1)

    t2_timings = resp2.get("timings") or {}
    cache_n = t2_timings.get("cache_n") or 0
    prompt_n = t2_timings.get("prompt_n") or 0
    if cache_n > 0:
        print(f"\n✅ Prefix cache HIT on Turn 2: reused {cache_n} cached tokens, evaluated only {prompt_n} new tokens.")
    else:
        print(f"\n⚠️ Prefix cache MISS on Turn 2: cache_n={cache_n}, prompt_n={prompt_n} (inspect -lv 4 log above).")
    return True


def run_sustained_benchmark(
    host: str,
    port: int,
    reasoning_effort: str,
    dry_multiplier: float,
    max_tokens: int = 400,
) -> bool:
    """
    Sustained prefill (~2,500 tokens) + sustained decode (~350-400 tokens) benchmark,
    followed by a warm-cache Turn 2 to measure steady-state MoE cache decode speed.
    """
    log_sections = []
    for i in range(1, 26):
        log_sections.append(
            f"[Service-{i:02d}] timestamp=2026-12-10T00:{i:02d}:14Z node=worker-{(i % 4) + 1} "
            f"queue_depth={18 + i * 3} p95_latency_ms={110 + (i * 19) % 420} "
            f"vram_used_mib={6200 + (i * 173) % 4800} cache_hit_rate={0.58 + (i % 7) * 0.05:.2f} "
            f"io_wait_pct={3.2 + (i % 9) * 2.1:.1f} retries={i % 5} "
            f"event='batch_flush shard={i % 3} tokens={512 * ((i % 4) + 1)} "
            f"status={'DEGRADED' if i in (7, 14, 19, 23) else 'OK'} "
            f"detail=page_faults={42 * i} swap_delta_mb={(i * 17) % 120}'"
        )
    corpus = "\n".join(log_sections)

    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are a senior systems performance engineer. Analyze telemetry logs rigorously, "
                "identify root causes, compute exact summary metrics, and propose concrete fixes."
            ),
        },
        {
            "role": "user",
            "content": (
                "Below is a 25-entry cluster telemetry dump from a local inference node:\n\n"
                f"{corpus}\n\n"
                "Tasks:\n"
                "1. List every DEGRADED service with its node, p95_latency_ms, vram_used_mib, and io_wait_pct.\n"
                "2. Explain the correlation between io_wait_pct, swap_delta_mb, and latency spikes.\n"
                "3. Propose a prioritized 4-step mitigation plan with concrete kernel/runtime flags.\n"
                "Be thorough and structured."
            ),
        },
    ]

    t0 = time.perf_counter()
    resp1 = post_chat_completion(
        host, port, messages, reasoning_effort=reasoning_effort,
        max_tokens=max_tokens, dry_multiplier=dry_multiplier,
    )
    print_turn_metrics("Bench Turn 1 (cold ~2.3k prefill + sustained decode)", resp1, time.perf_counter() - t0)

    msg1 = (resp1.get("choices") or [{}])[0].get("message") or {}
    asst1: dict[str, Any] = {"role": "assistant", "content": msg1.get("content") or ""}
    if msg1.get("reasoning_content"):
        asst1["reasoning_content"] = msg1["reasoning_content"]
    messages.append(asst1)
    messages.append({
        "role": "user",
        "content": (
            "Now write a concise Python monitoring script (about 35 lines) that parses lines in that exact "
            "format, flags any DEGRADED entry or p95_latency_ms > 350, and prints a per-node summary table."
        ),
    })

    t1 = time.perf_counter()
    resp2 = post_chat_completion(
        host, port, messages, reasoning_effort=reasoning_effort,
        max_tokens=max_tokens, dry_multiplier=dry_multiplier,
    )
    print_turn_metrics("Bench Turn 2 (warm MoE + prefix cache sustained decode)", resp2, time.perf_counter() - t1)
    return True


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Standalone Qwen 4 35B-A3B llama-server runner & test harness")
    p.add_argument("--mode", choices=("dry-run", "smoke", "bench", "serve"), default="smoke")
    p.add_argument("--models-dir", type=str, default=None, help="Override OSIA models_dir discovery")
    p.add_argument("--ctx", type=int, default=131072, help="Context window (-c), e.g. 65536, 131072, 262144")
    p.add_argument("--ngl", type=int, default=99)
    p.add_argument("--ncmoe", type=int, default=None, help="Use -ncmoe N instead of -cmoe (keep first N layers MoE on CPU, rest pinned on GPU)")
    p.add_argument("--moe-cache-mib", type=int, default=None, help="GPU MoE expert cache size in MiB (auto: 4800 ROCm / 3500 Vulkan)")
    p.add_argument("--moe-cache-cpu-share", type=float, default=0.5)
    p.add_argument("--ctk", type=str, default="q8_0")
    p.add_argument("--ctv", type=str, default="q8_0")
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--ubatch", type=int, default=1024)
    p.add_argument("--spec-draft-ubatch", type=int, default=128, help="--spec-draft-n-ubatch to keep draft compute buffer small")
    p.add_argument("--cache-ram", type=int, default=0)
    p.add_argument("--ctx-checkpoints", type=int, default=1)
    p.add_argument("--fit", choices=("off", "on"), default="off", help="Keep 'off' when -ot is set")
    p.add_argument("--load-mode", type=str, default="mmap")
    p.add_argument("--lazy-mode", type=str, default="on")
    p.add_argument("--ot", type=str, default="per_layer_token_embd=CPU")
    p.add_argument("--mtp-draft-max", type=int, default=1, help="0 disables --spec-type draft-mtp")
    p.add_argument("--reasoning-format", type=str, default="deepseek")
    p.add_argument("--reasoning-effort", choices=VALID_REASONING_EFFORTS, default="low")
    p.add_argument("--max-tokens", type=int, default=96, help="Max tokens per smoke-test turn")
    p.add_argument("--dry-multiplier", type=float, default=0.0)
    p.add_argument("--direct-io", choices=("auto", "1", "0"), default="auto", help="LLAMA_MOE_CACHE_DIRECT_IO")
    p.add_argument("--no-mmproj", action="store_true", help="Run text-only without mmproj")
    p.add_argument("--mmproj-gpu", action="store_true", help="Offload mmproj to GPU instead of --no-mmproj-offload")
    p.add_argument("--slot-cache", action="store_true", help="Enable --slot-save-path in OSIA database/slot_cache")
    p.add_argument("--threads", type=int, default=0, help="Optional CPU thread count (-t); 0 = llama-server default")
    p.add_argument("--threads-batch", type=int, default=0, help="Optional batch CPU thread count (-tb); 0 = llama-server default")
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=5007)
    p.add_argument("--verbosity", type=int, default=4, help="llama-server -lv verbosity")
    p.add_argument("--boot-timeout", type=float, default=180.0)
    p.add_argument("--extra-flag", action="append", default=[], help="Extra llama-server flag(s), repeatable")
    return p.parse_args()


def main() -> int:
    args = parse_args()

    exe = lsm.resolve_llama_server_executable()
    if exe is None or not exe.is_file():
        print("❌ Could not locate llama-server executable via llama_server_manager.resolve_llama_server_executable().")
        return 1

    models_dir = Path(args.models_dir) if args.models_dir else lsm.resolve_models_dir()
    shard1, shard2, mmproj = discover_qwen4_files(models_dir)

    build_num, ver_line = check_llama_server_version(exe)
    mount_pt, fstype = detect_mount_fstype(models_dir)

    print("=== Qwen 4 35B-A3B Pre-Flight ===")
    print(f"  Executable : {exe}")
    print(f"  Version    : {ver_line} (build={build_num})")
    if build_num is not None and build_num < MIN_QWEN4_BUILD:
        print(f"  ❌ Build {build_num} is older than required b{MIN_QWEN4_BUILD} for Qwen 4 + Engram!")
        return 1
    elif build_num is not None:
        print(f"  ✅ Build b{build_num} >= b{MIN_QWEN4_BUILD} (Qwen 4 + Engram supported)")

    print(f"  Models Dir : {models_dir}")
    print(f"  Mount / FS : {mount_pt} ({fstype})")
    if fstype in ("fuseblk", "fuse.ntfs", "ntfs-3g"):
        print(
            "  ⚠️ WARNING: Models drive is mounted via FUSE ntfs-3g ('fuseblk')! "
            "Random mmap reads on the 21 GB Engram table will be slow and O_DIRECT may fail with EINVAL.\n"
            "     Recommended: remount with kernel 'ntfs3' driver (or move Qwen 4 shards to ext4)."
        )

    print(f"  Shard 1    : {shard1 if shard1 else '❌ NOT FOUND'}")
    print(f"  Shard 2    : {shard2 if shard2 else '⚠️ NOT FOUND (Engram n-gram shard missing or not named 00002-of-00002)'}")
    print(f"  mmproj     : {mmproj if mmproj else '(none found)'}")
    print("  " + format_telemetry("Pre-boot"))

    if args.moe_cache_mib is None:
        args.moe_cache_mib = qwen4_profile.resolve_moe_cache_mib({}, executable=exe)

    gpu_backend = qwen4_profile.detect_gpu_backend(exe)
    print(f"  OS/Backend : {sys.platform} / {gpu_backend} (moe_cache_mib={args.moe_cache_mib})")
    if gpu_backend == "rocm" and args.moe_cache_mib in ROCM_AVOID_CACHE_SIZES:
        print(f"  ⚠️ WARNING: --moe-cache-mib {args.moe_cache_mib} is an exact power-of-2 multiple that can abort ROCm load; prefer 3500 or 4800.")

    if shard1 is None:
        print("❌ Cannot launch without Qwen 4 shard 1 GGUF.")
        return 1

    if args.direct_io == "auto":
        direct_io_val = "1"
        print(f"  LLAMA_MOE_CACHE_DIRECT_IO={direct_io_val} (auto; prevents 16 GB RAM page-cache swap)")
    else:
        direct_io_val = args.direct_io
        print(f"  LLAMA_MOE_CACHE_DIRECT_IO={direct_io_val} (explicit)")

    slot_cache_dir = _OSIA_ROOT / "database" / "slot_cache"
    cmd = build_qwen4_cmd(exe, shard1, mmproj, slot_cache_dir, args)

    print("\n=== Launch Command ===")
    print(f"LLAMA_MOE_CACHE_DIRECT_IO={direct_io_val} " + " ".join(f'"{c}"' if " " in c else c for c in cmd))

    if args.mode == "dry-run":
        return 0

    env = qwen4_profile.build_qwen4_subprocess_env(
        executable=exe,
        cfg={"direct_io": direct_io_val == "1"},
    )

    print("\n🚀 Starting llama-server for Qwen 4...")
    t_boot = time.perf_counter()
    popen_kwargs: dict[str, Any] = {
        "cwd": str(exe.parent),
        "env": env,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "bufsize": 1,
    }
    if sys.platform == "win32":
        popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
    proc = subprocess.Popen(cmd, **popen_kwargs)

    log_lines: list[str] = []

    def _pump_logs() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            text = line.rstrip("\n")
            log_lines.append(text)
            print(f"[qwen4] {text}", flush=True)

    pump_thread = threading.Thread(target=_pump_logs, daemon=True)
    pump_thread.start()

    def _shutdown(*_sig_args: Any) -> None:
        if proc.poll() is None:
            print("\n🛑 Stopping Qwen 4 llama-server...", flush=True)
            if sys.platform == "win32":
                try:
                    subprocess.run(
                        ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                        capture_output=True,
                        timeout=6,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
                    )
                    proc.wait(timeout=4)
                    return
                except Exception:
                    pass
            proc.terminate()
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=3)

    signal.signal(signal.SIGINT, lambda *a: (_shutdown(), sys.exit(0)))
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, lambda *a: (_shutdown(), sys.exit(0)))

    try:
        ready = wait_for_health(args.host, args.port, proc, timeout_s=args.boot_timeout)
        if not ready:
            rc = proc.poll()
            print(f"\n❌ Qwen 4 failed to become healthy within {args.boot_timeout:.0f}s (exit_code={rc}).")
            print("  " + format_telemetry("On failure"))
            return 1

        boot_s = time.perf_counter() - t_boot
        print(f"\n✅ Qwen 4 healthy on http://{args.host}:{args.port} in {boot_s:.2f}s!")
        print("  " + format_telemetry("Post-boot idle"))

        if args.mode == "serve":
            print("\nServer running. Press Ctrl+C to stop.")
            proc.wait()
            return proc.returncode or 0

        if args.mode == "bench":
            run_sustained_benchmark(
                args.host, args.port, args.reasoning_effort, args.dry_multiplier, max_tokens=args.max_tokens
            )
            return 0

        # Smoke test mode
        run_smoke_tests(args.host, args.port, args.reasoning_effort, args.dry_multiplier, max_tokens=args.max_tokens)
        return 0
    finally:
        _shutdown()
        pump_thread.join(timeout=2.0)


if __name__ == "__main__":
    raise SystemExit(main())
