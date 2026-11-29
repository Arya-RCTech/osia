import os
import sys
import subprocess
import socket
import time
import glob
import json
from pathlib import Path
from model_registry import registry

import threading

_kobold_processes = {}
_mgmt_lock = threading.Lock()
_startup_events: dict[str, threading.Event] = {}
_startup_results: dict[str, bool] = {}

def wake_gpu_clocks(level: str = "high"):
    """
    Pokes the amdgpu power level before starting KoboldCpp inference or streaming.
    Prevents AMD GPU memory clocks (e.g. RX 6700 XT) from staying locked at idle (96 MHz).
    Dynamically discovers amdgpu sysfs paths (card0, card1, etc.) on Linux.
    """
    try:
        candidates = glob.glob("/sys/class/drm/card*/device/power_dpm_force_performance_level")
        if not candidates:
            candidates = ["/sys/class/drm/card0/device/power_dpm_force_performance_level"]
            
        target_bytes = f"{level}\n".encode()
        for path in candidates:
            subprocess.run(
                ["sudo", "tee", path],
                input=target_bytes,
                check=True,
                capture_output=True,
                timeout=1
            )
    except Exception:
        pass

def is_port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(('127.0.0.1', port)) == 0

def start_model_async(model_id: str):
    """
    Non-blocking parallel pre-warming.
    Starts booting up KoboldCpp on a background thread as soon as the router picks it.
    If it's already running or currently starting up, this is a no-op.
    """
    provider = registry.provider_for(model_id)
    if provider != "koboldcpp":
        return

    port = registry.get_port(model_id)
    if not port or is_port_in_use(port):
        return

    with _mgmt_lock:
        if is_port_in_use(port) or model_id in _startup_events:
            return

    def _boot():
        try:
            ensure_model_running(model_id)
        except Exception as e:
            print(f"⚠️ [kobold_manager] Background pre-warm failed for {model_id}: {e}")

    print(f"⚡ [kobold_manager] Parallel pre-warming initiated for {model_id} (port {port})...")
    threading.Thread(target=_boot, daemon=True, name=f"prewarm_{model_id}").start()

def build_kobold_launch_cmd(
    model_id: str,
    executable: Path,
    model_path: Path,
    kobold_dir: Path,
    cfg: dict,
) -> list[str]:
    """Construct the CLI argument list to launch a KoboldCpp process for model_id."""
    gpulayers = cfg.get("gpulayers")
    context_size = cfg.get("max_context_tokens")
    port = cfg.get("port")
    gguf = cfg.get("gguf_filename", "")

    if "embed" in model_id.lower() or "embed" in str(gguf).lower():
        cmd = [
            str(executable),
            "--nomodel",
            "--embeddingsmodel", str(model_path),
        ]

        target_layers = gpulayers if gpulayers is not None else 0
        if target_layers > 0:
            cmd.append("--usevulkan")

        threads = str(cfg.get("threads", 6))
        blasthreads = str(cfg.get("blasthreads", 6))
        blasbatchsize = str(cfg.get("blasbatchsize", 512))
        embed_ctx = str(cfg.get("embeddingsmaxctx", 512))

        cmd.extend([
            "--gpulayers", str(target_layers),
            "--threads", threads,
            "--blasthreads", blasthreads,
            "--blasbatchsize", blasbatchsize,
            "--contextsize", embed_ctx,
            "--embeddingsmaxctx", embed_ctx,
            "--port", str(port),
        ])
        return cmd

    cmd = [
        str(executable),
        str(model_path),
    ]

    target_layers = gpulayers if gpulayers is not None else 30
    if target_layers > 0:
        cmd.append("--usevulkan")

    cmd.extend([
        "--gpulayers", str(target_layers),
        "--contextsize", str(context_size) if context_size else "8192",
        "--port", str(port),
    ])
    jinjathink = cfg.get("jinjathink")
    if jinjathink is not None and str(jinjathink).lower() != "default":
        cmd.extend(["--jinjathink", str(jinjathink).lower()])

    # Enable Jinja template parsing for chat completions
    if (
        "qwen" in model_id.lower()
        or "gemma" in model_id.lower()
        or "bonsai" in model_id.lower()
        or cfg.get("jinja")
        or cfg.get("jinja_tools")
        or cfg.get("chat_template_kwargs")
        or cfg.get("thinking_level")
    ):
        cmd.append("--jinja")

    # Enable native Jinja tool templates (prevents fallback to Kobold's 2-pass universal caller)
    if cfg.get("jinja_tools") is True or (
        "--jinja" in cmd
        and cfg.get("jinja_tools") is not False
        and ("gemma" in model_id.lower() or "qwen" in model_id.lower() or "bonsai" in model_id.lower())
    ):
        cmd.append("--jinja_tools")

    # SWA rewind padding & KV cache options
    if cfg.get("noswa"):
        cmd.append("--noswa")
    elif cfg.get("swapadding") and int(cfg["swapadding"]) > 0:
        cmd.extend(["--swapadding", str(cfg["swapadding"])])

    if cfg.get("quantkv"):
        cmd.extend(["--quantkv", str(cfg["quantkv"])])

    if cfg.get("smartcache"):
        cmd.extend(["--smartcache", str(cfg["smartcache"])])

    if cfg.get("batchsize"):
        cmd.extend(["--batchsize", str(cfg["batchsize"])])

    # Chat template kwargs / reasoning effort flags from models.json
    chat_template_kwargs = cfg.get("chat_template_kwargs")
    thinking_level = cfg.get("thinking_level") or cfg.get("reasoning_effort")

    if chat_template_kwargs:
        kwargs_str = json.dumps(chat_template_kwargs) if isinstance(chat_template_kwargs, dict) else str(chat_template_kwargs)
        cmd.extend(["--chat-template-kwargs", kwargs_str])
    elif thinking_level:
        cmd.extend(["--chat-template-kwargs", json.dumps({"reasoning_effort": str(thinking_level)})])

    if cfg.get("reasoningeffort"):
        cmd.extend(["--reasoningeffort", str(cfg["reasoningeffort"])])

    if cfg.get("chat_template_file"):
        cmd.extend(["--chat-template-file", str(kobold_dir / cfg["chat_template_file"])])

    if cfg.get("mmproj_filename"):
        cmd.extend(["--mmproj", str(kobold_dir / cfg["mmproj_filename"])])
    if cfg.get("mtp_filename"):
        cmd.extend(["--draftmodel", str(kobold_dir / cfg["mtp_filename"]), "--usemtp"])
        cmd.extend(["--draft-max", str(cfg.get("draft_max", 4))])
    elif cfg.get("usemtp"):
        cmd.append("--usemtp")
        cmd.extend(["--draft-max", str(cfg.get("draft_max", 2))])
    if cfg.get("draftgpulayers") is not None:
        cmd.extend(["--draftgpulayers", str(cfg["draftgpulayers"])])
    if cfg.get("visionmaxres"):
        cmd.extend(["--visionmaxres", str(cfg["visionmaxres"])])
    if cfg.get("visionmaxtokens"):
        cmd.extend(["--visionmaxtokens", str(cfg["visionmaxtokens"])])

    # Pass any arbitrary extra flags specified in models.json
    if cfg.get("extra_flags"):
        extra = cfg["extra_flags"]
        if isinstance(extra, list):
            cmd.extend([str(x) for x in extra])
        elif isinstance(extra, str):
            cmd.extend(extra.split())

    return cmd


def _effective_gpu_layers(model_id: str, cfg: dict, gguf: str | None = None) -> int:
    gpulayers = cfg.get("gpulayers")
    if gpulayers is not None:
        return gpulayers
    gguf_val = gguf if gguf is not None else cfg.get("gguf_filename", "")
    is_embed = ("embed" in model_id.lower() or "embed" in str(gguf_val).lower())
    return 0 if is_embed else 30


def ensure_model_running(model_id: str) -> bool:
    """Ensures the KoboldCpp instance for the given model_id is running (thread-safe)."""
    provider = registry.provider_for(model_id)
    if provider != "koboldcpp":
        return True

    # Poke GPU clocks to full performance before inference/check
    wake_gpu_clocks("high")

    port = registry.get_port(model_id)
    if not port:
        print(f"⚠️  No port configured for {model_id} in models.json")
        return False

    if is_port_in_use(port):
        return True

    # Coordinate with any in-progress parallel startup
    with _mgmt_lock:
        if is_port_in_use(port):
            return True
        if model_id in _startup_events:
            event = _startup_events[model_id]
            is_initiator = False
        else:
            event = threading.Event()
            _startup_events[model_id] = event
            is_initiator = True

    if not is_initiator:
        print(f"⏳ [kobold_manager] Waiting for in-progress startup of {model_id}...")
        event.wait(timeout=120)
        return _startup_results.get(model_id, False) and is_port_in_use(port)

    # We are the initiator thread — launch the process
    success = False
    try:
        gguf = registry.get_gguf_filename(model_id)

        if not gguf:
            print(f"⚠️  No gguf_filename configured for {model_id} in models.json")
            return False

        # Assuming koboldcpp is in a subdirectory called 'koboldcpp' inside osia v0
        project_root = Path(__file__).resolve().parent.parent
        kobold_dir = project_root / "koboldcpp"
        
        if not kobold_dir.exists():
            # Fallback to checking next to osia v0
            kobold_dir = project_root.parent / "koboldcpp"

        executable = kobold_dir / "koboldcpp-linux-x64-nocuda"
        
        if not executable.exists():
            print(f"⚠️  KoboldCpp executable not found at {executable}")
            return False

        model_path = kobold_dir / gguf
        if not model_path.exists():
            print(f"⚠️  GGUF file not found at {model_path}")
            return False

        cfg = registry.get(model_id)
        gpulayers = cfg.get("gpulayers")
        is_embed = ("embed" in model_id.lower() or "embed" in str(gguf).lower())
        target_layers = gpulayers if gpulayers is not None else (0 if is_embed else 30)
        if target_layers > 0:
            with _mgmt_lock:
                running_procs = list(_kobold_processes.items())
            for other_id, other_proc in running_procs:
                if other_id != model_id and other_proc.poll() is None:
                    other_cfg = registry.get(other_id)
                    if _effective_gpu_layers(other_id, other_cfg) > 0:
                        shutdown_model(other_id)

        cmd = build_kobold_launch_cmd(model_id, executable, model_path, kobold_dir, cfg)

        t_k_boot_start = time.perf_counter()
        print(f"🚀 Starting KoboldCpp for {model_id} on port {port} | flags: {' '.join(cmd[2:])}")

        env = os.environ.copy()
        if sys.platform.startswith("linux") and "--usevulkan" in cmd:
            existing_radv = [v.strip() for v in env.get("RADV_PERFTEST", "").split(",") if v.strip()]
            if "nogttspill" not in existing_radv:
                existing_radv.append("nogttspill")
            env["RADV_PERFTEST"] = ",".join(existing_radv)
            print(f"🛡️  Applied RADV_PERFTEST={env['RADV_PERFTEST']} for {model_id}")

        proc = subprocess.Popen(
            cmd,
            cwd=str(kobold_dir),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1
        )
        with _mgmt_lock:
            _kobold_processes[model_id] = proc
        
        def _log_reader(p, m_id):
            _metric_tokens = (
                "KV buffer size", "SWA", "SmartCache", "FastForward",
                "Clearing", "rewind", "mismatch", "ContextShift", "n_past", "Jinja", "cache",
            )
            try:
                for line in iter(p.stdout.readline, ''):
                    if not line:
                        break
                    if "Input:" not in line and len(line) < 400 and (
                        ("CtxLimit:" in line and "Processed:" in line)
                        or any(tok in line for tok in _metric_tokens)
                    ):
                        print(f"📊 [KoboldCpp {m_id}] {line.strip()}")
            except Exception:
                pass
                
        threading.Thread(target=_log_reader, args=(proc, model_id), daemon=True).start()

        # Wait for the port to become active
        retries = 120
        while retries > 0:
            if is_port_in_use(port):
                elapsed = time.perf_counter() - t_k_boot_start
                print(f"✅ KoboldCpp for {model_id} is now ready on port {port} (took {elapsed:.2f}s).")
                success = True
                return True
            time.sleep(0.5)
            retries -= 1
            
            # Check if process crashed
            if proc.poll() is not None:
                print(f"❌ KoboldCpp for {model_id} crashed immediately with code {proc.returncode}.")
                return False

        print(f"❌ Timeout waiting for KoboldCpp {model_id} to start on port {port}.")
        return False
    finally:
        with _mgmt_lock:
            _startup_results[model_id] = success
            event.set()
            _startup_events.pop(model_id, None)

def shutdown_model(model_id: str):
    """Kills the KoboldCpp instance for a specific model, forcefully freeing the port."""
    with _mgmt_lock:
        if model_id in _startup_events:
            _startup_events[model_id].set()
            _startup_events.pop(model_id, None)
        _startup_results.pop(model_id, None)

    port = registry.get_port(model_id)
    
    # 1. Try killing via subprocess handle if we own it
    if model_id in _kobold_processes:
        proc = _kobold_processes[model_id]
        if proc.poll() is None:
            print(f"🛑 Shutting down KoboldCpp instance for {model_id} (PID: {proc.pid})...")
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        del _kobold_processes[model_id]
        
    # If no local kobold processes remain running, restore auto clocks
    if not _kobold_processes:
        wake_gpu_clocks("auto")

    # 2. Force kill any rogue process still holding the port (e.g. from a previous crashed session)
    if port:
        try:
            pids = subprocess.check_output(["lsof", "-t", f"-i:{port}"], text=True).strip().split()
            for pid in pids:
                subprocess.run(["kill", "-9", pid], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print(f"🧹 Force-cleared port {port} for model {model_id}")
            return True
        except subprocess.CalledProcessError:
            pass
        
    return False

def shutdown_all():
    """Kills all KoboldCpp subprocesses and clears all local model ports."""
    with _mgmt_lock:
        for ev in _startup_events.values():
            ev.set()
        _startup_events.clear()
        _startup_results.clear()

    # Kill tracked processes
    for model_id, proc in _kobold_processes.items():
        if proc.poll() is None:
            print(f"🛑 Shutting down KoboldCpp instance for {model_id} (PID: {proc.pid})...")
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
    _kobold_processes.clear()
    
    # Restore normal power management when all local instances are terminated
    wake_gpu_clocks("auto")
    
    # Force kill any process holding local model ports
    for model_id in registry.all_models():
        if registry.provider_for(model_id) == "koboldcpp":
            port = registry.get_port(model_id)
            if port:
                try:
                    pids = subprocess.check_output(["lsof", "-t", f"-i:{port}"], text=True).strip().split()
                    for pid in pids:
                        subprocess.run(["kill", "-9", pid], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                except subprocess.CalledProcessError:
                    pass
