"""
llama-server process lifecycle & SSD slot-cache manager for Project OSIA.

Runs mainline / lemonade-sdk/llamacpp-rocm `llama-server` across Windows (ROCm
HIP gfx103X / Vulkan / CUDA) and Linux (ROCm / Vulkan), with:
  - Single-slot (`-np 1`) deterministic prefix caching + Flash Attention + q8_0 KV
  - DirectIO (`--load-mode dio`) on Windows for ~4s cold boots & flat 16 GB RAM
  - Native speculative MTP (`--spec-type draft-mtp`) for Gemma 4 & Ternary-Bonsai
  - Automatic Gen 4 SSD `--slot-save-path` save/restore with companion rcache
    sidecars and LRU disk-budget eviction
"""

from __future__ import annotations

from collections import deque
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from typing import Any

import requests

from model_registry import registry

_PROJECT_ROOT = Path(__file__).resolve().parent.parent

_ACTIVE_PROCESSES: dict[str, subprocess.Popen] = {}
_PROCESS_LOCKS: dict[str, threading.Lock] = {}
_STARTING_MODELS: set[str] = set()
_STOPPING_MODELS: set[str] = set()
_GLOBAL_LOCK = threading.Lock()
_SLOT_IO_LOCK = threading.Lock()
_DIRTY_SLOT_LOCK = threading.Lock()

# Track which (thread_id, model_id) currently resides in slot 0 per port
_ACTIVE_SLOT_BY_PORT: dict[int, tuple[int, str]] = {}

# Track throttled unsaved turns per port so they flush on thread switch, shutdown, or idle
_DIRTY_SLOTS: dict[int, dict[str, Any]] = {}
_SLOT_IDLE_TIMERS: dict[int, threading.Timer] = {}
_GENERATION_ACTIVE_COUNT = 0
_GENERATION_EPOCH = 0

# Cache whether a given llama-server binary supports optional CLI flags
_LOAD_MODE_SUPPORT_CACHE: dict[str, bool] = {}
_IMAGE_MAX_TOKENS_SUPPORT_CACHE: dict[str, bool] = {}

_DEFAULT_SLOT_CACHE_MAX_GB = 5.0


def _supports_cli_flag(executable: Path, flag: str, cache: dict[str, bool]) -> bool:
    """Return True if the llama-server binary supports `flag` (cached per path)."""
    key = str(executable)
    if key in cache:
        return cache[key]
    if not executable.is_file():
        return True
    try:
        kwargs: dict[str, Any] = {
            "capture_output": True,
            "text": True,
            "timeout": 5,
            "errors": "replace",
        }
        if sys.platform == "win32":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        res = subprocess.run([str(executable), "--help"], **kwargs)
        combined = (res.stdout or "") + "\n" + (res.stderr or "")
        supported = flag in combined
    except Exception:
        supported = False
    cache[key] = supported
    return supported


def _supports_load_mode(executable: Path) -> bool:
    """Return True if the llama-server binary supports `--load-mode` (cached per path).

    Older upstream CUDA/Vulkan llama.cpp builds may lack `--load-mode dio`.
    Probing `--help` once prevents startup crashes on those builds while keeping
    DirectIO enabled on ROCm and recent mainline llama.cpp builds.
    """
    return _supports_cli_flag(executable, "--load-mode", _LOAD_MODE_SUPPORT_CACHE)


def _supports_image_max_tokens(executable: Path) -> bool:
    """Return True if llama-server supports `--image-max-tokens` (cached per path)."""
    return _supports_cli_flag(executable, "--image-max-tokens", _IMAGE_MAX_TOKENS_SUPPORT_CACHE)


def resolve_models_dir() -> Path:
    """Resolve the GGUF models directory (OSIA_MODELS_DIR > settings.json > llm_models/)."""
    env_dir = os.environ.get("OSIA_MODELS_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()

    try:
        from app_settings import app_settings
        cfg_dir = str(app_settings.get("models_dir", "") or "").strip()
        if cfg_dir:
            return Path(cfg_dir).expanduser().resolve()
    except Exception:
        pass

    for cand in (
        _PROJECT_ROOT / "llm_models",
        _PROJECT_ROOT.parent / "llm_models",
        _PROJECT_ROOT / "koboldcpp",
        _PROJECT_ROOT.parent / "koboldcpp",
    ):
        if cand.exists():
            return cand
    return _PROJECT_ROOT / "llm_models"


def resolve_slot_cache_dir() -> Path:
    """Resolve the Gen 4 SSD slot-save directory for llama-server KV/DeltaNet slots."""
    env_dir = os.environ.get("OSIA_SLOT_CACHE_DIR", "").strip()
    slot_dir = Path(env_dir).expanduser().resolve() if env_dir else (_PROJECT_ROOT / "database" / "slot_cache")
    slot_dir.mkdir(parents=True, exist_ok=True)
    return slot_dir


def resolve_llama_server_executable(platform_str: str | None = None) -> Path | None:
    """Locate the platform-appropriate llama-server binary."""
    plat = platform_str or sys.platform
    env_bin = os.environ.get("OSIA_LLAMA_SERVER_BIN", "").strip()
    if env_bin:
        p = Path(env_bin).expanduser()
        if p.is_file():
            return p

    models_dir = resolve_models_dir()
    exe_name = "llama-server.exe" if plat == "win32" else "llama-server"
    candidates = [
        _PROJECT_ROOT / "llama_rocm" / exe_name,
        _PROJECT_ROOT / "llama_server" / exe_name,
        _PROJECT_ROOT / "llama_vulkan" / exe_name,
        models_dir / exe_name,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand

    which_hit = shutil.which(exe_name)
    if which_hit:
        return Path(which_hit)
    return None


def is_llama_server_enabled() -> bool:
    """Return True when llama-server should be used as the active inference backend."""
    forced = os.environ.get("OSIA_BACKEND", "").strip().lower()
    if forced == "koboldcpp":
        return False
    return resolve_llama_server_executable() is not None


def is_port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.08)
        return s.connect_ex(("127.0.0.1", port)) == 0


def _is_llama_server_healthy(port: int) -> bool:
    try:
        r = requests.get(f"http://127.0.0.1:{port}/health", timeout=0.6)
        return r.status_code == 200
    except Exception:
        return False


def build_llama_server_cmd(
    model_id: str,
    executable: Path,
    model_path: Path,
    models_dir: Path,
    cfg: dict[str, Any],
    slot_cache_dir: Path | None = None,
    platform_str: str | None = None,
) -> list[str]:
    """Build the llama-server CLI command for chat, vision, OCR, or CPU embedding models."""
    plat = platform_str or sys.platform
    gpulayers = cfg.get("gpulayers")
    context_size = cfg.get("max_context_tokens")
    port = cfg.get("port")
    gguf = str(cfg.get("gguf_filename") or "")

    import qwen4_profile
    if qwen4_profile.is_qwen4_model(model_id, cfg):
        return qwen4_profile.build_qwen4_llama_server_cmd(
            model_id=model_id,
            executable=executable,
            model_path=model_path,
            models_dir=models_dir,
            cfg=cfg,
            slot_cache_dir=slot_cache_dir,
            platform_str=plat,
        )

    is_embed = ("embed" in model_id.lower() or "embed" in gguf.lower())
    if is_embed:
        target_layers = gpulayers if gpulayers is not None else 0
        embed_ctx = str(cfg.get("embeddingsmaxctx", 512))
        threads = str(cfg.get("threads", 6))
        pooling = str(cfg.get("pooling", "last"))
        cmd = [
            str(executable),
            "-m", str(model_path),
            "-ngl", str(target_layers),
            "--embedding",
            "--pooling", pooling,
            "-c", embed_ctx,
            "-b", embed_ctx,
            "-ub", embed_ctx,
            "-t", threads,
            "-tb", threads,
            "--host", str(cfg.get("host", "127.0.0.1")),
            "--port", str(port),
        ]
        load_mode_cfg = cfg.get("load_mode")
        if load_mode_cfg not in (False, "none", "off"):
            desired_mode = str(load_mode_cfg) if load_mode_cfg else "dio"
            if desired_mode and _supports_load_mode(executable):
                cmd.extend(["--load-mode", desired_mode])
        return cmd

    target_layers = 99 if (gpulayers is None or int(gpulayers) >= 50) else int(gpulayers)
    cmd = [
        str(executable),
        "-m", str(model_path),
        "-np", "1",
        "-ngl", str(target_layers),
        "-c", str(context_size) if context_size else "8192",
        "--cache-ram", "0",
        "--ctx-checkpoints", "1",
        "--host", str(cfg.get("host", "127.0.0.1")),
        "--port", str(port),
    ]

    batchsize = cfg.get("batchsize")
    if batchsize:
        cmd.extend(["-b", str(batchsize)])
    ubatchsize = cfg.get("ubatchsize")
    if ubatchsize:
        cmd.extend(["-ub", str(ubatchsize)])

    extra_raw = [str(f).strip() for f in (cfg.get("extra_flags") or [])]
    has_no_fa = "--noflashattention" in extra_raw or cfg.get("flashattention") is False
    cmd.extend(["-fa", "off" if has_no_fa else "on"])

    quantkv = cfg.get("quantkv")
    if quantkv:
        cmd.extend(["-ctk", str(quantkv), "-ctv", str(quantkv)])

    # DirectIO streams GGUF weights from NVMe straight into VRAM on both Windows & Linux,
    # guarded via --help probe so older upstream CUDA/Vulkan builds without --load-mode don't fail.
    load_mode_cfg = cfg.get("load_mode")
    if load_mode_cfg not in (False, "none", "off"):
        desired_mode = str(load_mode_cfg) if load_mode_cfg else "dio"
        if desired_mode and _supports_load_mode(executable):
            cmd.extend(["--load-mode", desired_mode])

    if "--noshift" in extra_raw or "--no-context-shift" in extra_raw:
        cmd.append("--no-context-shift")

    if (
        "qwen" in model_id.lower()
        or "gemma" in model_id.lower()
        or "bonsai" in model_id.lower()
        or cfg.get("jinja")
        or cfg.get("jinja_tools")
    ):
        cmd.append("--jinja")

    if cfg.get("chat_template_file"):
        tpl_path = models_dir / cfg["chat_template_file"]
        if tpl_path.is_file():
            cmd.extend(["--chat-template-file", str(tpl_path)])
        else:
            fallback_tpl = _PROJECT_ROOT / "llm_models" / cfg["chat_template_file"]
            if fallback_tpl.is_file():
                cmd.extend(["--chat-template-file", str(fallback_tpl)])
            else:
                print(f"⚠️ [llama_server] chat_template_file missing for {model_id}: {tpl_path} — using GGUF embedded template.")

    if cfg.get("mmproj_filename"):
        mmproj_path = models_dir / cfg["mmproj_filename"]
        if mmproj_path.is_file():
            cmd.extend(["--mmproj", str(mmproj_path)])
            if cfg.get("mmproj_offload") is False:
                cmd.append("--no-mmproj-offload")
            img_max_tok = cfg.get("image_max_tokens") or cfg.get("visionmaxtokens")
            if img_max_tok and _supports_image_max_tokens(executable):
                cmd.extend(["--image-max-tokens", str(int(img_max_tok))])
        else:
            print(f"⚠️ [llama_server] mmproj file missing for {model_id}: {mmproj_path} — falling back to text-only mode.")

    # Native speculative MTP decoding (external draft model or built-in MTP head)
    if cfg.get("mtp_filename"):
        mtp_path = models_dir / cfg["mtp_filename"]
        if mtp_path.is_file():
            cmd.extend([
                "--spec-type", "draft-mtp",
                "-md", str(mtp_path),
                "-ngld", "99",
                "--spec-draft-n-max", str(cfg.get("draft_max", 4)),
            ])
            if quantkv:
                cmd.extend(["-ctkd", str(quantkv), "-ctvd", str(quantkv)])
        else:
            print(f"⚠️ [llama_server] MTP draft file missing for {model_id}: {mtp_path} — starting without speculative draft model.")
    elif cfg.get("usemtp"):
        cmd.extend([
            "--spec-type", "draft-mtp",
            "--spec-draft-n-max", str(cfg.get("draft_max", 2)),
        ])

    if slot_cache_dir is not None and cfg.get("slot_cache") is not False:
        cmd.extend(["--slot-save-path", str(slot_cache_dir)])

    for flag in cfg.get("llama_extra_flags") or []:
        cmd.extend(str(flag).split())

    return cmd


def _get_model_lock(model_id: str) -> threading.Lock:
    with _GLOBAL_LOCK:
        if model_id not in _PROCESS_LOCKS:
            _PROCESS_LOCKS[model_id] = threading.Lock()
        return _PROCESS_LOCKS[model_id]


def _terminate_proc(proc: subprocess.Popen, model_id: str) -> None:
    if proc.poll() is not None:
        return
    print(f"🛑 Shutting down llama-server instance for {model_id} (PID: {proc.pid})...")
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
            try:
                proc.kill()
                proc.wait(timeout=3)
            except Exception:
                pass
    else:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=3)


def _force_free_port(port: int, model_id: str) -> None:
    if sys.platform == "win32":
        pids: set[int] = set()
        try:
            import psutil
            for conn in psutil.net_connections(kind="tcp"):
                if conn.laddr and conn.laddr.port == port and conn.pid:
                    pids.add(conn.pid)
        except Exception:
            pass
        for pid in pids:
            try:
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(pid)],
                    capture_output=True,
                    timeout=5,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
                )
            except Exception:
                pass
        if pids:
            print(f"🧹 Force-cleared port {port} for model {model_id}")
    else:
        try:
            pids_raw = subprocess.check_output(["lsof", "-t", f"-i:{port}"]).decode().strip().split()
            for pid in pids_raw:
                subprocess.run(["kill", "-9", pid], check=False)
            if pids_raw:
                print(f"🧹 Force-cleared port {port} for model {model_id}")
        except (subprocess.CalledProcessError, OSError):
            pass
    _ACTIVE_SLOT_BY_PORT.pop(port, None)


def start_model_async(model_id: str) -> None:
    """Non-blocking parallel pre-warming of a local llama-server model (deduplicated)."""
    cfg = registry.get(model_id)
    if not cfg or cfg.get("provider") not in ("koboldcpp", "llama_server"):
        return
    port = cfg.get("port")
    if not port or is_port_in_use(port):
        return
    with _GLOBAL_LOCK:
        if model_id in _STARTING_MODELS or _PROCESS_LOCKS.get(model_id, threading.Lock()).locked():
            return
        _STARTING_MODELS.add(model_id)

    def _bg() -> None:
        try:
            print(f"⚡ [llama_server] Parallel pre-warming initiated for {model_id} (port {port})...")
            ensure_model_running(model_id)
        finally:
            with _GLOBAL_LOCK:
                _STARTING_MODELS.discard(model_id)

    threading.Thread(target=_bg, daemon=True).start()


def ensure_model_running(model_id: str) -> bool:
    """Ensure llama-server is running and healthy for model_id (single GPU model at a time)."""
    cfg = registry.get(model_id)
    if not cfg or cfg.get("provider") not in ("koboldcpp", "llama_server"):
        return True

    port = cfg.get("port")
    gguf = cfg.get("gguf_filename")
    if not port or not gguf:
        print(f"⚠️ [llama_server] Model {model_id} missing port or gguf_filename in models.json")
        return False

    model_lock = _get_model_lock(model_id)
    if model_lock.locked():
        print(f"⏳ [llama_server] Waiting for in-progress startup of {model_id}...")

    with model_lock:
        if _is_llama_server_healthy(port):
            return True
        if is_port_in_use(port):
            # Port held by stale/unhealthy process
            _force_free_port(port, model_id)
            time.sleep(0.4)

        # Single-GPU-model policy: free VRAM held by other GPU models
        is_embed = ("embed" in model_id.lower() or "embed" in str(gguf).lower())
        if not is_embed:
            other_models = [
                mid for mid, mcfg in registry.all_models().items()
                if mid != model_id
                and mcfg.get("provider") in ("koboldcpp", "llama_server")
                and "embed" not in mid.lower()
                and "embed" not in str(mcfg.get("gguf_filename", "")).lower()
            ]
            killed_any = False
            for other_id in other_models:
                other_port = registry.get_port(other_id)
                if other_id in _ACTIVE_PROCESSES or (other_port and is_port_in_use(other_port)):
                    print(f"🔄 Freeing VRAM: shutting down active model '{other_id}' before loading '{model_id}'...")
                    shutdown_model(other_id)
                    killed_any = True
            if killed_any:
                time.sleep(0.8)

        models_dir = resolve_models_dir()
        executable = resolve_llama_server_executable()
        model_path = models_dir / gguf
        if executable is None or not executable.exists():
            print(f"⚠️ [llama_server] llama-server executable not found (checked llama_rocm/, llama_server/, {models_dir}, and PATH)")
            return False
        if not model_path.exists():
            print(f"⚠️ [llama_server] Model file not found: {model_path}")
            return False

        slot_dir = resolve_slot_cache_dir()
        cmd = build_llama_server_cmd(
            model_id=model_id,
            executable=executable,
            model_path=model_path,
            models_dir=models_dir,
            cfg=cfg,
            slot_cache_dir=slot_dir,
        )
        popen_kwargs: dict[str, Any] = {
            "cwd": str(executable.parent),
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "text": True,
            "bufsize": 1,
            "errors": "replace",
        }
        import qwen4_profile
        direct_io_note = ""
        if qwen4_profile.is_qwen4_model(model_id, cfg):
            q4_env = qwen4_profile.build_qwen4_subprocess_env(
                executable=executable,
                cfg=cfg,
            )
            popen_kwargs["env"] = q4_env
            dio_label = q4_env.get("LLAMA_MOE_CACHE_DIRECT_IO", "auto")
            direct_io_note = f" | LLAMA_MOE_CACHE_DIRECT_IO={dio_label}"
        print(f"🚀 Starting llama-server for {model_id} on port {port}{direct_io_note} | flags: {' '.join(cmd[1:])}")
        if sys.platform == "win32":
            popen_kwargs["creationflags"] = (
                getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
                | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
            )

        proc = subprocess.Popen(cmd, **popen_kwargs)
        _ACTIVE_PROCESSES[model_id] = proc
        _ACTIVE_SLOT_BY_PORT.pop(port, None)
        recent_lines: deque[str] = deque(maxlen=40)

        def _log_reader(p: subprocess.Popen, m_id: str, buf: deque[str]) -> None:
            important_keywords = (
                "rocm0:", "vulkan0:", "cuda0:", "using device",
                "prompt eval time", "eval time =", "slot ", "kv buffer size",
                "creating mtp", "moe cache", "direct i/o", "error:", "failed", "out of memory",
            )
            try:
                if p.stdout:
                    for line in p.stdout:
                        stripped = line.strip()
                        if not stripped:
                            continue
                        buf.append(stripped)
                        low = stripped.lower()
                        if any(k in low for k in important_keywords):
                            # Skip noisy per-tick progress and routine checkpoint rotation lines
                            if (
                                "prompt processing, n_tokens" in low
                                or "tg_3s" in low
                                or "erasing old context checkpoint" in low
                            ):
                                continue
                            print(f"📊 [llama-server {m_id}] {stripped}")
            except Exception:
                pass

        threading.Thread(target=_log_reader, args=(proc, model_id, recent_lines), daemon=True).start()

        start_t = time.perf_counter()
        while time.perf_counter() - start_t < 90.0:
            if _is_llama_server_healthy(port):
                elapsed = time.perf_counter() - start_t
                print(f"✅ llama-server for {model_id} is now ready on port {port} (took {elapsed:.2f}s).")
                return True
            if proc.poll() is not None:
                print(f"❌ llama-server for {model_id} exited early with code {proc.returncode}.")
                if recent_lines:
                    print("   Last llama-server output:\n   " + "\n   ".join(list(recent_lines)[-10:]))
                _ACTIVE_PROCESSES.pop(model_id, None)
                return False
            time.sleep(0.15)

        print(f"❌ Timeout waiting for llama-server {model_id} on port {port}.")
        shutdown_model(model_id)
        return False


def is_model_stopping(model_id: str) -> bool:
    """Return True while shutdown_model() is flushing slots / terminating model_id."""
    with _GLOBAL_LOCK:
        return model_id in _STOPPING_MODELS


def shutdown_model(model_id: str) -> bool:
    with _GLOBAL_LOCK:
        _STOPPING_MODELS.add(model_id)
    try:
        # Flush any throttled dirty slot for this model before tearing down the server
        try:
            flush_dirty_slot(model_id=model_id, sync=True)
        except Exception:
            pass
        port = registry.get_port(model_id)
        proc = _ACTIVE_PROCESSES.pop(model_id, None)
        if proc is not None:
            _terminate_proc(proc, model_id)
        if port:
            _discard_dirty_slot(port=port)
            _ACTIVE_SLOT_BY_PORT.pop(port, None)
            if is_port_in_use(port):
                _force_free_port(port, model_id)
        return True
    finally:
        with _GLOBAL_LOCK:
            _STOPPING_MODELS.discard(model_id)


def shutdown_all() -> None:
    for m_id in list(_ACTIVE_PROCESSES.keys()):
        shutdown_model(m_id)
    for m_id, cfg in registry.all_models().items():
        if cfg.get("provider") in ("koboldcpp", "llama_server"):
            port = cfg.get("port")
            if port and is_port_in_use(port):
                _force_free_port(port, m_id)


def suspend_gpu_models_for_task(reason: str = "exclusive GPU task") -> list[str]:
    stopped: list[str] = []
    for m_id, cfg in registry.all_models().items():
        if cfg.get("provider") not in ("koboldcpp", "llama_server"):
            continue
        gguf = str(cfg.get("gguf_filename", "")).lower()
        if "embed" in m_id.lower() or "embed" in gguf:
            continue
        if cfg.get("gpulayers") == 0:
            continue
        port = cfg.get("port")
        if m_id in _ACTIVE_PROCESSES or (port and is_port_in_use(port)):
            print(f"🔄 Suspending GPU model '{m_id}' for {reason}...")
            shutdown_model(m_id)
            stopped.append(m_id)
    if stopped:
        time.sleep(0.8)
    return stopped


def resume_suspended_gpu_models(model_ids: list[str], reason: str = "exclusive GPU task") -> None:
    if not model_ids:
        return
    primary = model_ids[0]
    print(f"♻️ Auto-reloading suspended GPU model '{primary}' after {reason}...")
    start_model_async(primary)


# ---------------------------------------------------------------------------
# Slim Vision Profile (Image Organizer) — stateless single-shot vision calls
# ---------------------------------------------------------------------------

def start_slim_vision_server(
    model_id: str = "gemma-4-12b-qat",
    ctx_size: int = 4096,
    image_max_tokens: int | None = None,
) -> tuple[bool, list[str], int | None]:
    """Boot a slim, stateless vision instance of a local multimodal model.

    Suspends whatever GPU chat model is currently resident (flushing its dirty
    slot and freeing VRAM), then launches llama-server with a minimal config:
    compact context (4096+ to fit up to 1120 vision tokens + prompt + JSON),
    q8_0 KV, Flash Attention, no SSD slot cache, no MTP draft — maximizing
    VRAM headroom for mmproj alongside the base weights. The CPU Embedder
    (-ngl 0) is never touched.

    Returns (ok, suspended_model_ids, port).
    """
    cfg = registry.get(model_id)
    if not cfg or cfg.get("provider") not in ("koboldcpp", "llama_server"):
        return False, [], None
    port = cfg.get("port")
    gguf = cfg.get("gguf_filename")
    if not port or not gguf:
        print(f"⚠️ [slim_vision] Model {model_id} missing port or gguf_filename")
        return False, [], None

    # Single-resident GPU policy: flush + free VRAM from the active chat model.
    suspended = suspend_gpu_models_for_task(reason="image organizer")

    model_lock = _get_model_lock(model_id)
    with model_lock:
        if is_port_in_use(port):
            _force_free_port(port, model_id)
            time.sleep(0.4)

        # Slim override config — stateless job, no slot cache, no MTP draft,
        # full Gemma mmproj resolution budget (default 1120 vision tokens).
        effective_img_tokens = int(
            image_max_tokens
            or cfg.get("image_max_tokens")
            or cfg.get("visionmaxtokens")
            or 1120
        )
        effective_ctx = max(ctx_size, 4096 if effective_img_tokens >= 1120 else 2048)
        slim_cfg = dict(cfg)
        slim_cfg.update({
            "max_context_tokens": effective_ctx,
            "image_max_tokens": effective_img_tokens,
            "quantkv": "q8_0",
            "flashattention": True,
            "slot_cache": False,
            "mtp_filename": None,
            "usemtp": False,
            "load_mode": "dio",
        })
        slim_cfg.pop("draft_max", None)

        models_dir = resolve_models_dir()
        executable = resolve_llama_server_executable()
        model_path = models_dir / gguf
        if executable is None or not executable.exists():
            print("⚠️ [slim_vision] llama-server executable not found")
            return False, suspended, None
        if not model_path.exists():
            print(f"⚠️ [slim_vision] Model file not found: {model_path}")
            return False, suspended, None

        cmd = build_llama_server_cmd(
            model_id=model_id,
            executable=executable,
            model_path=model_path,
            models_dir=models_dir,
            cfg=slim_cfg,
            slot_cache_dir=None,
        )
        popen_kwargs: dict[str, Any] = {
            "cwd": str(executable.parent),
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "text": True,
            "bufsize": 1,
            "errors": "replace",
        }
        if sys.platform == "win32":
            popen_kwargs["creationflags"] = (
                getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
                | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
            )
        print(f"🚀 [slim_vision] Starting slim vision server for {model_id} on port {port} (ctx {ctx_size}) | flags: {' '.join(cmd[1:])}")
        proc = subprocess.Popen(cmd, **popen_kwargs)
        _ACTIVE_PROCESSES[model_id] = proc
        _ACTIVE_SLOT_BY_PORT.pop(port, None)

        recent_lines: deque[str] = deque(maxlen=40)

        def _log_reader(p: subprocess.Popen) -> None:
            important_keywords = (
                "rocm0:", "vulkan0:", "cuda0:", "using device",
                "prompt eval time", "eval time =", "slot ", "kv buffer size",
                "direct i/o", "error:", "failed", "out of memory",
            )
            try:
                if p.stdout:
                    for line in p.stdout:
                        stripped = line.strip()
                        if not stripped:
                            continue
                        recent_lines.append(stripped)
                        low = stripped.lower()
                        if any(k in low for k in important_keywords):
                            if (
                                "prompt processing, n_tokens" in low
                                or "tg_3s" in low
                                or "erasing old context checkpoint" in low
                            ):
                                continue
                            print(f"📊 [slim_vision {model_id}] {stripped}")
            except Exception:
                pass

        threading.Thread(target=_log_reader, args=(proc,), daemon=True).start()

        start_t = time.perf_counter()
        while time.perf_counter() - start_t < 90.0:
            if _is_llama_server_healthy(port):
                elapsed = time.perf_counter() - start_t
                print(f"✅ [slim_vision] Slim vision server ready on port {port} (took {elapsed:.2f}s).")
                return True, suspended, port
            if proc.poll() is not None:
                print(f"❌ [slim_vision] Slim vision server exited early with code {proc.returncode}.")
                if recent_lines:
                    print("   Last output:\n   " + "\n   ".join(list(recent_lines)[-10:]))
                _ACTIVE_PROCESSES.pop(model_id, None)
                return False, suspended, None
            time.sleep(0.15)

        print(f"❌ [slim_vision] Timeout waiting for slim vision server on port {port}.")
        shutdown_model(model_id)
        return False, suspended, None


def restore_after_slim_vision(model_id: str, suspended_models: list[str]) -> None:
    """Tear down the slim vision instance and bring the user's prior GPU model(s) back.

    Slot flush is a no-op here because the slim profile disables the slot cache.
    """
    shutdown_model(model_id)
    if suspended_models:
        resume_suspended_gpu_models(suspended_models, reason="image organizer")


# ---------------------------------------------------------------------------
# Automatic SSD Slot Save & Restore (+ Companion rcache Sidecar + LRU Cap)
# ---------------------------------------------------------------------------
def _safe_slot_key(thread_id: int, model_id: str) -> str:
    safe_mid = re.sub(r"[^a-zA-Z0-9._-]+", "_", model_id).strip("_")
    return f"t{thread_id}_{safe_mid}"


def slot_paths(thread_id: int, model_id: str) -> tuple[Path, Path, str]:
    slot_dir = resolve_slot_cache_dir()
    stem = _safe_slot_key(thread_id, model_id)
    bin_name = f"{stem}.bin"
    return slot_dir / bin_name, slot_dir / f"{stem}.rcache.json", bin_name


def get_slot_cache_limit_gb() -> float:
    """Return configured SSD slot cache limit in GB (env override > settings.json > 2.0 GB)."""
    env_val = os.environ.get("OSIA_SLOT_CACHE_MAX_GB", "").strip()
    if env_val:
        try:
            return max(0.5, min(12.0, float(env_val)))
        except ValueError:
            pass
    try:
        from app_settings import app_settings
        return max(0.5, min(12.0, float(app_settings.get("slot_cache_max_gb", _DEFAULT_SLOT_CACHE_MAX_GB))))
    except Exception:
        return _DEFAULT_SLOT_CACHE_MAX_GB


def get_slot_cache_stats() -> dict[str, Any]:
    """Return current SSD slot cache disk usage, file count, and configured max limit."""
    slot_dir = resolve_slot_cache_dir()
    bins = [p for p in slot_dir.glob("*.bin") if p.is_file()]
    sidecars = [p for p in slot_dir.glob("*.rcache.json") if p.is_file()]
    total_bytes = sum(p.stat().st_size for p in bins) + sum(p.stat().st_size for p in sidecars)
    return {
        "used_mb": round(total_bytes / (1024 ** 2), 1),
        "file_count": len(bins),
        "max_gb": get_slot_cache_limit_gb(),
    }


def clear_all_slots() -> dict[str, Any]:
    """Delete all saved SSD slot .bin and .rcache.json files and clear active slot tracking."""
    slot_dir = resolve_slot_cache_dir()
    removed = 0
    _discard_dirty_slot()
    with _SLOT_IO_LOCK:
        for p in list(slot_dir.glob("*.bin")) + list(slot_dir.glob("*.rcache.json")):
            try:
                p.unlink(missing_ok=True)
                removed += 1
            except OSError:
                pass
        _ACTIVE_SLOT_BY_PORT.clear()
    stats = get_slot_cache_stats()
    stats["removed_files"] = removed
    return stats


def _enforce_slot_cache_lru(keep_bin: Path | None = None) -> None:
    """Keep total size of database/slot_cache/ under configured limit (default 2.0 GB)."""
    max_gb = get_slot_cache_limit_gb()
    max_bytes = int(max_gb * (1024 ** 3))
    slot_dir = resolve_slot_cache_dir()
    bins = [p for p in slot_dir.glob("*.bin") if p.is_file()]
    total = sum(p.stat().st_size for p in bins)
    if total <= max_bytes:
        return
    # Evict oldest-mtime .bin files first (never evict the file we just saved)
    bins.sort(key=lambda p: p.stat().st_mtime)
    for p in bins:
        if total <= max_bytes:
            break
        if keep_bin is not None and p.resolve() == keep_bin.resolve():
            continue
        sz = p.stat().st_size
        sidecar = p.with_name(p.stem + ".rcache.json")
        try:
            p.unlink(missing_ok=True)
            sidecar.unlink(missing_ok=True)
            total -= sz
            print(f"🧹 [slot_cache] LRU evicted {p.name} ({sz / (1024 ** 2):.0f} MB)")
        except OSError:
            pass


def load_slot_rcache_sidecar(thread_id: int, model_id: str) -> dict[str, Any] | None:
    """Load persisted rcache metadata alongside an SSD slot file (if both exist)."""
    bin_path, sidecar_path, _ = slot_paths(thread_id, model_id)
    if not bin_path.exists() or not sidecar_path.exists():
        return None
    try:
        data = json.loads(sidecar_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("model_id") == model_id:
            if isinstance(data.get("tools_sig"), list):
                data["tools_sig"] = tuple(data["tools_sig"])
            return data
    except Exception:
        pass
    return None


def restore_slot_if_needed(model_id: str, port: int, thread_id: int | None) -> bool:
    """Restore matching SSD KV/DeltaNet slot into slot 0 on boot, model switch, or thread switch."""
    if thread_id is None or not is_llama_server_enabled():
        return False

    desired = (thread_id, model_id)
    if _ACTIVE_SLOT_BY_PORT.get(port) == desired:
        return False

    # If a different thread's dirty slot is still in Slot 0 on this port, flush it first
    flush_dirty_slot(port=port, sync=True)

    bin_path, _, bin_name = slot_paths(thread_id, model_id)
    with _SLOT_IO_LOCK:
        if _ACTIVE_SLOT_BY_PORT.get(port) == desired:
            return False
        if bin_path.exists() and bin_path.stat().st_size > 1024:
            t0 = time.perf_counter()
            try:
                r = requests.post(
                    f"http://127.0.0.1:{port}/slots/0?action=restore",
                    json={"filename": bin_name},
                    timeout=30.0,
                )
                if r.status_code == 200:
                    info = r.json()
                    n_rest = info.get("n_restored", 0)
                    ms = (info.get("timings") or {}).get("restore_ms") or ((time.perf_counter() - t0) * 1000.0)
                    _ACTIVE_SLOT_BY_PORT[port] = desired
                    try:
                        os.utime(bin_path, None)
                    except OSError:
                        pass
                    print(f"⚡ [slot_cache] Restored {bin_name} ({n_rest} tokens in {ms:.0f} ms)")
                    return True
            except Exception as e:
                print(f"⚠️ [slot_cache] Restore failed for {bin_name}: {e}")

        # Switching threads on an already-warm model with no saved slot: erase stale slot 0
        if port in _ACTIVE_SLOT_BY_PORT:
            try:
                requests.post(f"http://127.0.0.1:{port}/slots/0?action=erase", timeout=5.0)
            except Exception:
                pass
        _ACTIVE_SLOT_BY_PORT[port] = desired
        return False


def _drop_file_page_cache(path: Path) -> None:
    """On Linux, advise kernel to evict a saved slot .bin from RAM page cache so it
    does not push mmap'd MoE experts or Engram tables out of 16 GB system RAM."""
    if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
        return
    if not path.is_file():
        return
    fd: int | None = None
    try:
        fd = os.open(str(path), os.O_RDONLY)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    except OSError:
        pass
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass


def _cancel_idle_timer_locked(port: int) -> None:
    timer = _SLOT_IDLE_TIMERS.pop(port, None)
    if timer is not None:
        try:
            timer.cancel()
        except Exception:
            pass


def begin_generation_turn() -> None:
    """Mark a chat turn active and cancel all pending idle slot-cache timers so
    a background `/slots/0?action=save` can never fire mid-generation or mid-tool."""
    global _GENERATION_ACTIVE_COUNT, _GENERATION_EPOCH
    with _DIRTY_SLOT_LOCK:
        _GENERATION_ACTIVE_COUNT += 1
        _GENERATION_EPOCH += 1
        for p in list(_SLOT_IDLE_TIMERS.keys()):
            _cancel_idle_timer_locked(p)


def end_generation_turn() -> None:
    """Mark a chat turn finished (pairs with begin_generation_turn)."""
    global _GENERATION_ACTIVE_COUNT
    with _DIRTY_SLOT_LOCK:
        _GENERATION_ACTIVE_COUNT = max(0, _GENERATION_ACTIVE_COUNT - 1)


def _is_idle_save_blocked(expected_epoch: int | None = None) -> bool:
    """Return True if a turn is active, epoch advanced, or a tool confirmation is pending."""
    with _DIRTY_SLOT_LOCK:
        if _GENERATION_ACTIVE_COUNT > 0:
            return True
        if expected_epoch is not None and _GENERATION_EPOCH != expected_epoch:
            return True
    try:
        from tools.api import pending_tools
        if pending_tools:
            return True
    except Exception:
        pass
    return False


def _discard_dirty_slot(
    port: int | None = None,
    thread_id: int | None = None,
    model_id: str | None = None,
) -> None:
    with _DIRTY_SLOT_LOCK:
        for p in list(_DIRTY_SLOTS.keys()):
            entry = _DIRTY_SLOTS[p]
            if port is not None and p != port:
                continue
            if thread_id is not None and entry.get("thread_id") != thread_id:
                continue
            if model_id is not None and entry.get("model_id") != model_id:
                continue
            _DIRTY_SLOTS.pop(p, None)
            _cancel_idle_timer_locked(p)
        if port is not None and port not in _DIRTY_SLOTS:
            _cancel_idle_timer_locked(port)
        elif port is None and thread_id is None and model_id is None:
            for p in list(_SLOT_IDLE_TIMERS.keys()):
                _cancel_idle_timer_locked(p)


def _save_slot_now(
    model_id: str,
    port: int,
    thread_id: int,
    rcache_payload: dict[str, Any] | None = None,
) -> bool:
    """Synchronously persist Slot 0 KV/DeltaNet state to SSD and drop cold page-cache pages."""
    bin_path, sidecar_path, bin_name = slot_paths(thread_id, model_id)
    with _SLOT_IO_LOCK:
        if not _is_llama_server_healthy(port):
            return False
        owner = _ACTIVE_SLOT_BY_PORT.get(port)
        if owner is not None and owner != (thread_id, model_id):
            # Slot 0 has already switched to a different thread/model; skip stale save
            return False
        t0 = time.perf_counter()
        try:
            r = requests.post(
                f"http://127.0.0.1:{port}/slots/0?action=save",
                json={"filename": bin_name},
                timeout=30.0,
            )
            if r.status_code == 200:
                _ACTIVE_SLOT_BY_PORT[port] = (thread_id, model_id)
                if rcache_payload is not None:
                    serializable = dict(rcache_payload)
                    if isinstance(serializable.get("tools_sig"), tuple):
                        serializable["tools_sig"] = list(serializable["tools_sig"])
                    tmp = sidecar_path.with_suffix(".json.tmp")
                    tmp.write_text(json.dumps(serializable), encoding="utf-8")
                    os.replace(tmp, sidecar_path)
                sz_mb = bin_path.stat().st_size / (1024 ** 2) if bin_path.exists() else 0.0
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                _drop_file_page_cache(bin_path)
                print(f"💾 [slot_cache] Saved {bin_name} ({sz_mb:.0f} MB in {elapsed_ms:.0f} ms)")
                _enforce_slot_cache_lru(keep_bin=bin_path)
                return True
        except Exception as e:
            print(f"⚠️ [slot_cache] Save failed for {bin_name}: {e}")
    return False


def flush_dirty_slot(
    port: int | None = None,
    thread_id: int | None = None,
    model_id: str | None = None,
    sync: bool = True,
) -> bool:
    """Flush any throttled/deferred slot saves matching the given filter."""
    if not is_llama_server_enabled():
        return False
    to_flush: list[tuple[int, dict[str, Any]]] = []
    with _DIRTY_SLOT_LOCK:
        for p in list(_DIRTY_SLOTS.keys()):
            entry = _DIRTY_SLOTS[p]
            if port is not None and p != port:
                continue
            if thread_id is not None and entry.get("thread_id") != thread_id:
                continue
            if model_id is not None and entry.get("model_id") != model_id:
                continue
            to_flush.append((p, _DIRTY_SLOTS.pop(p)))
            _cancel_idle_timer_locked(p)
    if not to_flush:
        return False

    flushed_any = False
    for p, entry in to_flush:
        m_id = str(entry["model_id"])
        tid = int(entry["thread_id"])
        payload = entry.get("rcache_payload")
        if sync:
            if _save_slot_now(m_id, p, tid, payload):
                flushed_any = True
        else:
            threading.Thread(
                target=_save_slot_now,
                args=(m_id, p, tid, payload),
                daemon=True,
            ).start()
            flushed_any = True
    return flushed_any


def save_slot_async(
    model_id: str,
    port: int,
    thread_id: int | None,
    rcache_payload: dict[str, Any] | None = None,
    force: bool = False,
) -> None:
    """Persist slot 0 KV/DeltaNet state to SSD asynchronously (throttled when configured).

    Models with `slot_save_interval > 1` (e.g., Qwen 4's 500-700 MB slots) save on Turn 1,
    every N turns, after `slot_save_idle_s` seconds of inactivity, and synchronously on
    thread switch or server shutdown—preventing per-turn RAM page-cache thrashing.
    """
    if thread_id is None or not is_llama_server_enabled():
        return
    bin_path, _, bin_name = slot_paths(thread_id, model_id)
    cfg = registry.get(model_id) or {}
    interval = max(1, int(cfg.get("slot_save_interval", 1) or 1))
    idle_s = float(cfg.get("slot_save_idle_s", 180.0) or 0.0)
    large_ctx_tokens = int(cfg.get("slot_save_large_ctx_tokens", 0) or 0)
    last_n_tokens = int((rcache_payload or {}).get("last_n_tokens") or 0)
    is_large_ctx = large_ctx_tokens > 0 and last_n_tokens >= large_ctx_tokens

    # Mark Slot 0 ownership immediately even if disk flush is deferred
    _ACTIVE_SLOT_BY_PORT[port] = (thread_id, model_id)

    has_existing_bin = bin_path.exists() and bin_path.stat().st_size > 1024
    should_save_now = force or interval <= 1 or not has_existing_bin

    with _DIRTY_SLOT_LOCK:
        prev = _DIRTY_SLOTS.get(port)
        if prev and prev.get("thread_id") == thread_id and prev.get("model_id") == model_id:
            turns = int(prev.get("turns_since_save", 0)) + 1
        else:
            turns = 1

        # Above large_ctx_tokens (e.g. 32K+ where .bin is 850MB-1.4GB), skip periodic
        # mid-chat writes and only save on thread switch, shutdown, or long idle.
        hit_periodic_interval = (not is_large_ctx) and (turns >= interval)

        if should_save_now or hit_periodic_interval:
            _DIRTY_SLOTS.pop(port, None)
            _cancel_idle_timer_locked(port)
            do_save = True
        else:
            _DIRTY_SLOTS[port] = {
                "model_id": model_id,
                "thread_id": thread_id,
                "rcache_payload": rcache_payload,
                "turns_since_save": turns,
            }
            _cancel_idle_timer_locked(port)
            scheduled_epoch = _GENERATION_EPOCH
            if idle_s > 0:
                def _on_idle(
                    target_port: int = port,
                    target_tid: int = thread_id,
                    target_mid: str = model_id,
                    target_epoch: int = scheduled_epoch,
                ) -> None:
                    if _is_idle_save_blocked(expected_epoch=target_epoch):
                        return
                    flush_dirty_slot(port=target_port, thread_id=target_tid, model_id=target_mid, sync=False)

                timer = threading.Timer(idle_s, _on_idle)
                timer.daemon = True
                timer.start()
                _SLOT_IDLE_TIMERS[port] = timer
            do_save = False
            if is_large_ctx:
                print(
                    f"⏳ [slot_cache] Deferred {bin_name} save "
                    f"(large ctx {last_n_tokens} tok; flush on thread switch, shutdown, or {idle_s:.0f}s idle)"
                )
            else:
                print(
                    f"⏳ [slot_cache] Deferred {bin_name} save "
                    f"({turns}/{interval} turns; idle flush in {idle_s:.0f}s)"
                )

    if do_save:
        threading.Thread(
            target=_save_slot_now,
            args=(model_id, port, thread_id, rcache_payload),
            daemon=True,
        ).start()


def get_active_gpu_model_and_port() -> tuple[str, int] | None:
    """Return (model_id, port) for the currently running local GPU llama-server, if any."""
    for m_id, proc in list(_ACTIVE_PROCESSES.items()):
        if proc.poll() is not None:
            continue
        cfg = registry.get(m_id)
        if not cfg:
            continue
        gguf = str(cfg.get("gguf_filename", "")).lower()
        if "embed" in m_id.lower() or "embed" in gguf or cfg.get("gpulayers") == 0:
            continue
        port = cfg.get("port")
        if port:
            return (m_id, port)
    # Fallback: check _ACTIVE_SLOT_BY_PORT
    for port, (_tid, m_id) in list(_ACTIVE_SLOT_BY_PORT.items()):
        if _is_llama_server_healthy(port):
            return (m_id, port)
    return None


def restore_slot_after_cancel(thread_id: int | None = None) -> None:
    """Invalidate dirty Slot 0 after turn cancellation and restore the last clean SSD slot.

    Under `--ctx-checkpoints 1`, cancelling mid-turn leaves llama-server's single
    DeltaNet/KV checkpoint inside the aborted turn. Without restoring the last clean
    `.bin` snapshot, the next turn rolls back to token 0 and re-prefills the entire
    conversation from scratch.
    """
    if not is_llama_server_enabled():
        return

    active = get_active_gpu_model_and_port()
    if active is None:
        return
    model_id, port = active

    # Resolve target thread_id from argument or currently tracked slot owner
    slot_owner = _ACTIVE_SLOT_BY_PORT.get(port)
    target_tid = thread_id if thread_id is not None else (slot_owner[0] if slot_owner else None)

    # Immediately mark Slot 0 dirty so any immediate next turn waits for clean restore
    _discard_dirty_slot(port=port)
    _ACTIVE_SLOT_BY_PORT.pop(port, None)

    if target_tid is None:
        return

    bin_path, _, bin_name = slot_paths(target_tid, model_id)
    if not bin_path.exists() or bin_path.stat().st_size <= 1024:
        return

    def _worker() -> None:
        # Give llama-server a brief moment to unwind the aborted HTTP stream & release Slot 0
        time.sleep(0.20)
        with _SLOT_IO_LOCK:
            if not _is_llama_server_healthy(port):
                return
            desired = (target_tid, model_id)
            if _ACTIVE_SLOT_BY_PORT.get(port) == desired:
                return
            for attempt in range(1, 4):
                t0 = time.perf_counter()
                try:
                    r = requests.post(
                        f"http://127.0.0.1:{port}/slots/0?action=restore",
                        json={"filename": bin_name},
                        timeout=30.0,
                    )
                    if r.status_code == 200:
                        info = r.json()
                        n_rest = info.get("n_restored", 0)
                        ms = (info.get("timings") or {}).get("restore_ms") or ((time.perf_counter() - t0) * 1000.0)
                        _ACTIVE_SLOT_BY_PORT[port] = desired
                        try:
                            os.utime(bin_path, None)
                        except OSError:
                            pass
                        print(f"⚡ [slot_cache] Restored clean slot after cancel: {bin_name} ({n_rest} tokens in {ms:.0f} ms)")
                        return
                except Exception as e:
                    if attempt == 3:
                        print(f"⚠️ [slot_cache] Post-cancel restore failed for {bin_name}: {e}")
                time.sleep(0.30 * attempt)

    threading.Thread(target=_worker, daemon=True).start()


def delete_thread_slots(thread_id: int) -> None:
    """Remove all saved SSD slot files belonging to a deleted thread."""
    _discard_dirty_slot(thread_id=thread_id)
    slot_dir = resolve_slot_cache_dir()
    prefix = f"t{thread_id}_"
    for p in slot_dir.glob(f"{prefix}*"):
        try:
            p.unlink(missing_ok=True)
        except OSError:
            pass
    for port, active in list(_ACTIVE_SLOT_BY_PORT.items()):
        if active[0] == thread_id:
            _ACTIVE_SLOT_BY_PORT.pop(port, None)
