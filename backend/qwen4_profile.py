"""
Cross-platform (Linux ROCm + Windows Vulkan/ROCm/CUDA) launcher profile and
sampling/template configuration for Qwen 4 35B-A3B (MoE + Engram + MTP).

Design goals:
- Keep all Qwen 4 MoE-cache / Engram / MTP flags isolated from generic
  llama_server_manager.py logic so they are easy to iterate on.
- Zero hardcoded paths: resolves models_dir and llama-server binary dynamically
  via OSIA settings/env on both Linux and Windows.
- Automatically adapts GPU MoE cache budget to the active backend:
    * Linux ROCm (RX 6700 XT 12 GB): default 4800 MiB (verified 279.7 t/s prefill,
      24.4-32.1 t/s decode at 128k context, 10.56 GiB VRAM). Avoids exact
      ROCm power-of-2 multiples (2048, 4096, 6144).
    * Windows Vulkan (RDNA2 single-buffer cap): default 3500 MiB (overridable
      via models.json `moe_cache_mib_vulkan` or env `OSIA_QWEN4_MOE_CACHE_MIB`).
- Strictly enforces Qwen 4's valid `reasoning_effort` values (`off`, `low`,
  `high`, `xhigh`) and split Thinking ON/OFF sampling presets.

Can also be invoked directly from Linux or Windows to inspect or serve Qwen 4:
    python "osia v0/backend/qwen4_profile.py" --dry-run
    python "osia v0/backend/qwen4_profile.py" --serve
"""

from __future__ import annotations

import argparse
import os
import re
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any

VALID_QWEN4_REASONING_EFFORTS: tuple[str, ...] = ("off", "low", "high", "xhigh")
ROCM_AVOID_CACHE_MIB: frozenset[int] = frozenset({2048, 4096, 6144})
_SHARD_PATTERN = re.compile(r"^(?P<stem>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.gguf$", re.IGNORECASE)


def is_qwen4_model(model_id: str, cfg: dict[str, Any] | None = None) -> bool:
    """Return True if model_id/cfg refers to a Qwen 4 (qwen4exp) model."""
    mid = (model_id or "").lower()
    if "qwen4" in mid or "qwen-4" in mid:
        return True
    if cfg:
        arch = str(cfg.get("architecture") or "").lower()
        gguf = str(cfg.get("gguf_filename") or "").lower()
        if "qwen4" in arch or "qwen4" in gguf:
            return True
    return False


def detect_gpu_backend(executable: Path | None, platform_str: str | None = None) -> str:
    """
    Detect whether llama-server is a ROCm, Vulkan, or CUDA build.
    Safe on both Windows and Linux.
    """
    plat = platform_str or sys.platform
    if executable is not None:
        parent = executable.parent
        parent_low = str(parent).lower()
        if "vulkan" in parent_low:
            return "vulkan"
        if "rocm" in parent_low or "hip" in parent_low:
            return "rocm"
        if "cuda" in parent_low:
            return "cuda"
        try:
            names = {p.name.lower() for p in parent.iterdir()}
            if any("ggml-vulkan" in n for n in names):
                return "vulkan"
            if any("ggml-hip" in n or "amdhip" in n for n in names):
                return "rocm"
            if any("ggml-cuda" in n or "cudart" in n for n in names):
                return "cuda"
        except OSError:
            pass
    return "vulkan" if plat == "win32" else "rocm"


def resolve_moe_cache_mib(
    cfg: dict[str, Any],
    executable: Path | None = None,
    platform_str: str | None = None,
) -> int:
    """
    Choose a safe `--moe-cache-mib` for the active OS + GPU backend.
    - Env override `OSIA_QWEN4_MOE_CACHE_MIB` takes highest priority.
    - On Vulkan (typical Windows RDNA2 setup), defaults to `moe_cache_mib_vulkan` (3500 MiB)
      to stay beneath Vulkan's single-buffer allocation cap.
    - On ROCm (typical Linux setup), defaults to `moe_cache_mib` (5100 MiB) and avoids
      exact {2048, 4096, 6144} MiB values that can abort ROCm allocation.
    """
    backend = detect_gpu_backend(executable, platform_str=platform_str)
    env_override = os.environ.get("OSIA_QWEN4_MOE_CACHE_MIB", "").strip()
    if env_override:
        try:
            cache_mib = int(env_override)
        except ValueError:
            cache_mib = 3500
    elif backend == "vulkan":
        cache_mib = int(cfg.get("moe_cache_mib_vulkan", 3500))
    else:
        cache_mib = int(cfg.get("moe_cache_mib", 5100))

    if backend == "rocm" and cache_mib in ROCM_AVOID_CACHE_MIB:
        cache_mib += 128
    return max(0, cache_mib)


def list_shard_paths(model_path: Path) -> list[Path]:
    """
    If model_path is a split GGUF (e.g. `...-00001-of-00002.gguf`), return all
    expected shard paths in order. Otherwise return `[model_path]`.
    """
    m = _SHARD_PATTERN.match(model_path.name)
    if not m:
        return [model_path]
    stem = m.group("stem")
    total = int(m.group("total"))
    parent = model_path.parent
    return [parent / f"{stem}-{i:05d}-of-{total:05d}.gguf" for i in range(1, total + 1)]


def total_model_size_bytes(model_path: Path) -> int:
    """Return total byte size across all present shards of model_path."""
    total = 0
    for shard in list_shard_paths(model_path):
        try:
            if shard.is_file():
                total += shard.stat().st_size
        except OSError:
            pass
    return total


def _warn_if_linux_fuse_ntfs(models_dir: Path, platform_str: str | None = None) -> None:
    """On Linux only, emit a helpful hint if models_dir sits on slow FUSE ntfs-3g."""
    plat = platform_str or sys.platform
    if not plat.startswith("linux"):
        return
    try:
        resolved = str(models_dir.resolve())
        best_mp = ""
        best_fs = ""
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
        if best_fs in ("fuseblk", "fuse.ntfs", "ntfs-3g"):
            print(
                f"⚠️ [qwen4] '{best_mp}' is mounted via FUSE ({best_fs}). "
                "Mount with kernel 'ntfs3' or ext4 for 3-4× faster Engram/MoE reads."
            )
    except OSError:
        pass


def build_qwen4_llama_server_cmd(
    model_id: str,
    executable: Path,
    model_path: Path,
    models_dir: Path,
    cfg: dict[str, Any],
    slot_cache_dir: Path | None = None,
    platform_str: str | None = None,
) -> list[str]:
    """
    Build the cross-platform llama-server CLI command for Qwen 4 35B-A3B.
    Works on both Linux (ROCm) and Windows (Vulkan / ROCm / CUDA).
    """
    plat = platform_str or sys.platform
    _warn_if_linux_fuse_ntfs(models_dir, platform_str=plat)

    # Warn early if a companion shard (e.g. 00002-of-00002 Engram table) is missing
    for shard in list_shard_paths(model_path):
        if not shard.is_file():
            print(f"⚠️ [qwen4] Expected companion shard missing: {shard}")

    gpulayers = cfg.get("gpulayers", 99)
    context_size = int(cfg.get("max_context_tokens", 131072))
    port = int(cfg.get("port", 5007))
    host = str(cfg.get("host", "127.0.0.1"))
    batchsize = int(cfg.get("batchsize", 2048))
    ubatchsize = int(cfg.get("ubatchsize", 1024))
    quantkv = str(cfg.get("quantkv", "q8_0"))
    moe_cache_mib = resolve_moe_cache_mib(cfg, executable=executable, platform_str=plat)
    moe_cpu_share = float(cfg.get("moe_cache_cpu_share", 0.95))
    threads = int(cfg.get("threads", 6) or 0)
    load_mode = str(cfg.get("load_mode", "mmap"))
    lazy_mode = str(cfg.get("lazy_mode", "on"))
    tensor_override = str(cfg.get("tensor_override", "per_layer_token_embd=CPU"))
    reasoning_format = str(cfg.get("reasoning_format", "deepseek"))

    cmd: list[str] = [
        str(executable),
        "-m", str(model_path),
        "-np", "1",
        "-ngl", str(gpulayers),
        "-c", str(context_size),
        "-b", str(batchsize),
        "-ub", str(ubatchsize),
        "--cache-ram", "0",
        "--ctx-checkpoints", "1",
        "-fa", "on",
        "-ctk", quantkv,
        "-ctv", quantkv,
        "--fit", "off",
        "--load-mode", load_mode,
        "--lazy-mode", lazy_mode,
        "-cmoe",
        "--host", host,
        "--port", str(port),
    ]

    if threads > 0:
        cmd.extend(["-t", str(threads)])

    if moe_cache_mib > 0:
        cmd.extend([
            "--moe-cache-mib", str(moe_cache_mib),
            "--moe-cache-cpu-share", str(moe_cpu_share),
        ])

    if tensor_override:
        cmd.extend(["-ot", tensor_override])

    # Always use the official GGUF-embedded Jinja template for Qwen 4 (never Qwen 3.x / Bonsai templates)
    cmd.extend([
        "--jinja",
        "--reasoning-format", reasoning_format,
        "--reasoning-preserve",
    ])

    # Built-in MTP speculative decoding with small draft ubatch to spare VRAM
    if cfg.get("usemtp", True):
        draft_max = int(cfg.get("draft_max", 2))
        draft_ubatch = int(cfg.get("spec_draft_ubatch", 128))
        cmd.extend([
            "--spec-type", "draft-mtp",
            "--spec-draft-n-max", str(draft_max),
            "-ctkd", quantkv,
            "-ctvd", quantkv,
        ])
        if draft_ubatch > 0:
            cmd.extend(["--spec-draft-n-ubatch", str(draft_ubatch)])

    # Vision projector is disabled by default for Qwen 4 text launches to save ~0.9 GB RAM
    # and prevent ~150s CPU BF16 vision stalls (OSIA auto-routes image turns to Gemma 4 12B).
    # Opt back in via `mmproj_enabled: true` in models.json or `OSIA_QWEN4_MMPROJ=1`.
    mmproj_env = os.environ.get("OSIA_QWEN4_MMPROJ", "").strip().lower()
    mmproj_enabled = (
        mmproj_env in ("1", "true", "yes", "on")
        if mmproj_env
        else bool(cfg.get("mmproj_enabled", False))
    )
    mmproj_name = cfg.get("mmproj_filename")
    if mmproj_enabled and mmproj_name:
        mmproj_path = models_dir / str(mmproj_name)
        if mmproj_path.is_file():
            cmd.extend(["--mmproj", str(mmproj_path)])
            if cfg.get("mmproj_offload", False) is False:
                cmd.append("--no-mmproj-offload")
        else:
            print(f"⚠️ [qwen4] mmproj file missing for {model_id}: {mmproj_path} — running text-only.")

    if slot_cache_dir is not None and cfg.get("slot_cache") is not False:
        cmd.extend(["--slot-save-path", str(slot_cache_dir)])

    for flag in cfg.get("llama_extra_flags") or []:
        cmd.extend(str(flag).split())

    return cmd


def build_qwen4_subprocess_env(
    base_env: dict[str, str] | None = None,
    executable: Path | None = None,
    cfg: dict[str, Any] | None = None,
    platform_str: str | None = None,
) -> dict[str, str]:
    """
    Build the subprocess environment for Qwen 4 llama-server on Linux & Windows.
    Defaults to LLAMA_MOE_CACHE_DIRECT_IO=1 so 35 GB of mmap'd MoE/Engram files
    don't bloat Linux's page cache and push running apps into swap on 16 GB RAM.
    Override via `OSIA_QWEN4_DIRECT_IO=0|1` or `direct_io: false` in models.json.
    """
    plat = platform_str or sys.platform
    env = dict(base_env) if base_env is not None else os.environ.copy()

    env_override = os.environ.get("OSIA_QWEN4_DIRECT_IO", "").strip()
    if env_override in ("0", "1"):
        env["LLAMA_MOE_CACHE_DIRECT_IO"] = env_override
    elif cfg is not None and isinstance(cfg.get("direct_io"), bool):
        env["LLAMA_MOE_CACHE_DIRECT_IO"] = "1" if cfg["direct_io"] else "0"
    else:
        env["LLAMA_MOE_CACHE_DIRECT_IO"] = "1"

    # On Linux, ensure bundled ROCm/llama shared libraries next to the binary are resolved
    if plat != "win32" and executable is not None:
        exe_dir = str(executable.parent)
        existing = env.get("LD_LIBRARY_PATH", "")
        if exe_dir not in existing.split(":"):
            env["LD_LIBRARY_PATH"] = f"{exe_dir}:{existing}" if existing else exe_dir

    return env


def sanitize_qwen4_reasoning_effort(raw_effort: str | None, thinking: bool) -> str:
    """
    Map any OSIA thinking toggle / level to Qwen 4's strictly valid efforts:
    `off`, `low`, `high`, `xhigh`. Never returns `medium` or `none`.
    """
    if not thinking:
        return "off"
    norm = (raw_effort or "low").strip().lower()
    if norm in ("low", "high", "xhigh"):
        return norm
    # Map legacy/other values (`medium`, `default`, etc.) cleanly to `low`
    return "low"


def apply_qwen4_sampling_config(
    kwargs: dict[str, Any],
    cfg: dict[str, Any] | None,
    thinking: bool,
) -> None:
    """
    Mutate a `/v1/chat/completions` payload dict in-place with Qwen 4's
    official reasoning_effort + split sampling presets.
    """
    cfg = cfg or {}
    if "extra_body" not in kwargs or not isinstance(kwargs["extra_body"], dict):
        kwargs["extra_body"] = {}

    effort = sanitize_qwen4_reasoning_effort(
        cfg.get("thinking_level") or cfg.get("reasoning_effort"),
        thinking=thinking,
    )
    thinking_on = effort != "off"

    kwargs["repeat_penalty"] = 1.0
    kwargs["repetition_penalty"] = 1.0
    kwargs["dry_multiplier"] = float(cfg.get("dry_multiplier", 0.0))

    if thinking_on:
        kwargs["temperature"] = 1.0
        kwargs["top_p"] = 0.95
        kwargs["top_k"] = 20
        kwargs["min_p"] = 0.0
        kwargs["presence_penalty"] = 0.0
    else:
        kwargs["temperature"] = 0.7
        kwargs["top_p"] = 0.80
        kwargs["top_k"] = 20
        kwargs["min_p"] = 0.0
        kwargs["presence_penalty"] = 1.5

    template_kwargs = {
        "reasoning_effort": effort,
        "enable_thinking": thinking_on,
    }
    kwargs["extra_body"]["chat_template_kwargs"] = template_kwargs
    kwargs["chat_template_kwargs"] = template_kwargs


def _cli_main() -> int:
    """Standalone cross-platform CLI to inspect or serve Qwen 4 directly."""
    parser = argparse.ArgumentParser(description="Cross-platform Qwen 4 35B-A3B launcher (Linux & Windows)")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved paths, env, and command without launching")
    parser.add_argument("--serve", action="store_true", help="Start Qwen 4 llama-server interactively until Ctrl+C")
    parser.add_argument("--model-id", default="Qwen4-35B-A3B")
    parser.add_argument("--ctx", type=int, default=None, help="Override context window (-c)")
    parser.add_argument("--moe-cache-mib", type=int, default=None, help="Override --moe-cache-mib")
    parser.add_argument("--cpu-share", type=float, default=None, help="Override --moe-cache-cpu-share")
    parser.add_argument("--draft-max", type=int, default=None, help="Override --spec-draft-n-max")
    parser.add_argument("--threads", type=int, default=None, help="Override CPU threads (-t)")
    parser.add_argument("--direct-io", choices=("0", "1"), default=None, help="Explicitly force LLAMA_MOE_CACHE_DIRECT_IO=0|1")
    parser.add_argument("--port", type=int, default=None, help="Override port")
    args = parser.parse_args()

    backend_dir = Path(__file__).resolve().parent
    if str(backend_dir) not in sys.path:
        sys.path.insert(0, str(backend_dir))

    import llama_server_manager as lsm
    from model_registry import registry

    cfg = dict(registry.get(args.model_id) or {})
    if not cfg:
        print(f"❌ Model '{args.model_id}' not found in models.json.")
        return 1

    if args.ctx is not None:
        cfg["max_context_tokens"] = args.ctx
    if args.moe_cache_mib is not None:
        cfg["moe_cache_mib"] = args.moe_cache_mib
        cfg["moe_cache_mib_vulkan"] = args.moe_cache_mib
    if args.cpu_share is not None:
        cfg["moe_cache_cpu_share"] = args.cpu_share
    if args.draft_max is not None:
        cfg["draft_max"] = args.draft_max
    if args.threads is not None:
        cfg["threads"] = args.threads
    if args.direct_io is not None:
        cfg["direct_io"] = args.direct_io == "1"
    if args.port is not None:
        cfg["port"] = args.port

    models_dir = lsm.resolve_models_dir()
    exe = lsm.resolve_llama_server_executable()
    slot_dir = lsm.resolve_slot_cache_dir()
    gguf = str(cfg.get("gguf_filename") or "")
    model_path = models_dir / gguf
    backend = detect_gpu_backend(exe)

    print("=== Qwen 4 Cross-Platform Profile ===")
    print(f"  OS / Backend : {sys.platform} / {backend}")
    print(f"  Executable   : {exe if exe else '❌ NOT FOUND'}")
    print(f"  Models Dir   : {models_dir}")
    print(f"  Model Path   : {model_path} ({'OK' if model_path.is_file() else 'MISSING'})")
    shards = list_shard_paths(model_path)
    for idx, s in enumerate(shards, 1):
        status = f"{s.stat().st_size / (1024**3):.2f} GiB" if s.is_file() else "MISSING"
        print(f"  Shard {idx}/{len(shards)}    : {s.name} ({status})")

    if exe is None:
        return 1

    cmd = build_qwen4_llama_server_cmd(args.model_id, exe, model_path, models_dir, cfg, slot_cache_dir=slot_dir)
    env = build_qwen4_subprocess_env(executable=exe, cfg=cfg)
    dio_val = env.get("LLAMA_MOE_CACHE_DIRECT_IO", "unset (auto/mmap)")
    print(f"  Direct I/O   : LLAMA_MOE_CACHE_DIRECT_IO={dio_val}")
    print("\n=== Command ===")
    print(" ".join(f'"{c}"' if " " in c else c for c in cmd))

    if args.dry_run or not args.serve:
        return 0

    if not model_path.is_file():
        print(f"❌ Model file not found: {model_path}")
        return 1

    popen_kwargs: dict[str, Any] = {"cwd": str(exe.parent), "env": env}
    if sys.platform == "win32":
        popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)

    proc = subprocess.Popen(cmd, **popen_kwargs)

    def _stop(*_a: Any) -> None:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()

    signal.signal(signal.SIGINT, lambda *a: (_stop(), sys.exit(0)))
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, lambda *a: (_stop(), sys.exit(0)))

    try:
        return proc.wait()
    finally:
        _stop()


if __name__ == "__main__":
    raise SystemExit(_cli_main())
