import os
import sys
import subprocess
import socket
import time
import glob
import json
from collections import deque
from pathlib import Path
from model_registry import registry

import threading

_kobold_processes = {}
_mgmt_lock = threading.Lock()
_startup_events: dict[str, threading.Event] = {}
_startup_results: dict[str, bool] = {}


def resolve_kobold_dir() -> Path:
    """Resolve the GGUF models directory (honors OSIA_MODELS_DIR; prefers llm_models/)."""
    env_dir = os.environ.get("OSIA_MODELS_DIR", "").strip()
    if env_dir:
        p = Path(env_dir).expanduser().resolve()
        if p.exists():
            return p

    project_root = Path(__file__).resolve().parent.parent
    for cand in (
        project_root / "llm_models",
        project_root.parent / "llm_models",
        project_root / "koboldcpp",
        project_root.parent / "koboldcpp",
    ):
        if cand.exists():
            return cand
    return project_root / "llm_models"


def resolve_kobold_executable(
    kobold_dir: Path,
    cfg: dict | None = None,
    platform_str: str | None = None,
) -> Path | None:
    """Resolve the platform-appropriate KoboldCpp binary without breaking Linux defaults."""
    env_bin = os.environ.get("OSIA_KOBOLD_BIN", "").strip()
    if env_bin:
        env_path = Path(env_bin).expanduser()
        if env_path.is_file():
            return env_path

    if cfg and cfg.get("executable"):
        cfg_path = Path(str(cfg["executable"]))
        if not cfg_path.is_absolute():
            cfg_path = kobold_dir / cfg_path
        if cfg_path.is_file():
            return cfg_path

    plat = platform_str or sys.platform
    if plat == "win32":
        candidates = [
            kobold_dir / "unpacked" / "koboldcpp.exe",
            kobold_dir / "koboldcpp-nocuda.exe",
            kobold_dir / "koboldcpp.exe",
            kobold_dir / "koboldcpp_cu12.exe",
            kobold_dir / "koboldcpp-rocm.exe",
        ]
        for cand in candidates:
            if cand.is_file():
                return cand
        for cand in sorted(kobold_dir.glob("koboldcpp*.exe")):
            if cand.is_file():
                return cand
        return None

    if plat == "darwin":
        candidates = [
            kobold_dir / "koboldcpp-mac-arm64",
            kobold_dir / "koboldcpp",
        ]
    else:
        candidates = [
            kobold_dir / "koboldcpp-linux-x64-nocuda",
            kobold_dir / "koboldcpp-linux-x64",
            kobold_dir / "koboldcpp-linux-x64-cuda1210",
            kobold_dir / "koboldcpp-linux-x64-cuda1150",
        ]

    for cand in candidates:
        if cand.is_file():
            return cand

    skip_suffixes = {".jinja", ".md", ".gguf", ".exe", ".kcpps", ".txt", ".json", ".bin"}
    for cand in sorted(kobold_dir.glob("koboldcpp*")):
        if cand.is_file() and cand.suffix.lower() not in skip_suffixes:
            return cand
    return None


def detect_system_capabilities() -> dict:
    """Inspect OS, CPU, RAM, GPU, and KoboldCpp paths for installer & onboarding."""
    from hardware_monitor import hardware_monitor

    snap = hardware_monitor.snapshot()
    kobold_dir = resolve_kobold_dir()
    exe_path = resolve_kobold_executable(kobold_dir)
    gpu_vendor = snap.get("gpu_vendor")
    gpu_vram_gb = snap.get("gpu_vram_total_gb")

    if sys.platform == "win32":
        if gpu_vendor == "nvidia":
            rec_backend = "cuda"
            rec_asset = "koboldcpp_cu12.exe"
        elif gpu_vendor in ("amd", "intel") or (gpu_vram_gb and gpu_vram_gb >= 4.0):
            rec_backend = "vulkan"
            rec_asset = "koboldcpp-nocuda.exe"
        else:
            rec_backend = "cpu"
            rec_asset = "koboldcpp-nocuda.exe"
    elif sys.platform == "darwin":
        rec_backend = "metal"
        rec_asset = "koboldcpp-mac-arm64"
    else:
        if gpu_vendor == "nvidia":
            rec_backend = "cuda"
            rec_asset = "koboldcpp-linux-x64-cuda1210"
        elif gpu_vendor in ("amdgpu", "i915", "xe", "amd", "intel") or (gpu_vram_gb and gpu_vram_gb >= 4.0):
            rec_backend = "vulkan"
            rec_asset = "koboldcpp-linux-x64-nocuda"
        else:
            rec_backend = "cpu"
            rec_asset = "koboldcpp-linux-x64-nocuda"

    from llama_server_manager import is_llama_server_enabled, resolve_llama_server_executable
    llama_exe = resolve_llama_server_executable()

    return {
        "os": sys.platform,
        "cpu_threads": os.cpu_count() or 1,
        "ram_total_gb": snap.get("ram_total_gb"),
        "ram_used_gb": snap.get("ram_used_gb"),
        "gpu_vendor": gpu_vendor,
        "gpu_vram_total_gb": gpu_vram_gb,
        "recommended_backend": rec_backend,
        "recommended_kobold_asset": rec_asset,
        "active_backend": "llama_server" if is_llama_server_enabled() else "koboldcpp",
        "kobold_dir": str(kobold_dir),
        "models_dir": str(kobold_dir),
        "kobold_executable": str(llama_exe) if llama_exe else (str(exe_path) if exe_path else None),
        "llama_server_executable": str(llama_exe) if llama_exe else None,
    }


def wake_gpu_clocks(level: str = "high"):
    """
    Pokes the amdgpu power level before starting KoboldCpp inference or streaming.
    Prevents AMD GPU memory clocks (e.g. RX 6700 XT) from staying locked at idle (96 MHz).
    Dynamically discovers amdgpu sysfs paths (card0, card1, etc.) on Linux.
    """
    if not sys.platform.startswith("linux"):
        return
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
        # Windows loopback TCP SYN retries take ~2s per closed port without a short timeout;
        # an open localhost socket accepts in <1ms.
        s.settimeout(0.08)
        return s.connect_ex(('127.0.0.1', port)) == 0

def start_model_async(model_id: str):
    """
    Non-blocking parallel pre-warming.
    Delegates to llama_server_manager when llama-server is active; falls back to legacy KoboldCpp.
    """
    from llama_server_manager import is_llama_server_enabled, start_model_async as _llama_start_async
    if is_llama_server_enabled():
        _llama_start_async(model_id)
        return
    provider = registry.provider_for(model_id)
    if provider not in ("llama_server", "koboldcpp"):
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
    platform_str: str | None = None,
) -> list[str]:
    """Construct the CLI argument list to launch a KoboldCpp process for model_id."""
    plat = platform_str or sys.platform
    gpulayers = cfg.get("gpulayers")
    context_size = cfg.get("max_context_tokens")
    port = cfg.get("port")
    gguf = cfg.get("gguf_filename", "")

    def _append_windows_headless_flags(target_cmd: list[str]) -> None:
        if plat != "win32":
            return
        # On Windows + AMD Vulkan, --usemmap pins a duplicate 6-8 GB copy of the GGUF
        # in system RAM and causes pagefile thrashing on 16 GB machines. Use --usedirectio
        # (unless explicitly disabled) so tensors stream straight into VRAM (~2 GB RAM delta
        # and ~2x faster cold boot).
        if cfg.get("usedirectio") is not False and "--usedirectio" not in target_cmd and "--usemmap" not in target_cmd:
            target_cmd.append("--usedirectio")
        if cfg.get("skiplauncher") is not False and "--skiplauncher" not in target_cmd:
            target_cmd.append("--skiplauncher")
        if cfg.get("singleinstance") is not False and "--singleinstance" not in target_cmd:
            target_cmd.append("--singleinstance")
        if "--host" not in target_cmd:
            target_cmd.extend(["--host", str(cfg.get("host", "127.0.0.1"))])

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
        _append_windows_headless_flags(cmd)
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

    quantkv_val = cfg.get("quantkv")
    if plat == "win32" and "windows_quantkv" in cfg:
        quantkv_val = cfg.get("windows_quantkv")
    if quantkv_val:
        cmd.extend(["--quantkv", str(quantkv_val)])

    extra_raw = cfg.get("extra_flags") or []
    has_no_fa = any(str(f).strip() == "--noflashattention" for f in extra_raw)
    # On Windows AMD RDNA2 Vulkan, --flashattention degrades prefill (~179->149 T/s) and
    # pins Gemma MTP decode at 20.8 T/s. Only enable automatically on non-Windows (or if
    # explicitly opted in via windows_flashattention=true).
    want_fa = (
        cfg.get("windows_flashattention") is True
        if plat == "win32"
        else (cfg.get("flashattention") is True or (bool(quantkv_val) and cfg.get("flashattention") is not False))
    )
    if want_fa and not has_no_fa and "--flashattention" not in cmd:
        cmd.append("--flashattention")

    if cfg.get("smartcache"):
        cmd.extend(["--smartcache", str(cfg["smartcache"])])

    if cfg.get("batchsize"):
        cmd.extend(["--batchsize", str(cfg["batchsize"])])

    if cfg.get("ubatchsize"):
        cmd.extend(["--ubatchsize", str(cfg["ubatchsize"])])

    # Only pass static CLI --chat-template-kwargs when explicitly configured as a dict;
    # let thinking_manager.py pass enable_thinking / reasoning_effort dynamically per request
    # so CLI kwargs don't override UI Think toggles!
    chat_template_kwargs = cfg.get("chat_template_kwargs")
    if chat_template_kwargs:
        kwargs_str = json.dumps(chat_template_kwargs) if isinstance(chat_template_kwargs, dict) else str(chat_template_kwargs)
        cmd.extend(["--chat-template-kwargs", kwargs_str])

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

    if cfg.get("usemmap") and "--usemmap" not in cmd:
        cmd.append("--usemmap")
    _append_windows_headless_flags(cmd)

    # Pass any arbitrary extra flags specified in models.json
    for flag_key in ("extra_flags", "windows_extra_flags" if plat == "win32" else "linux_extra_flags"):
        if cfg.get(flag_key):
            extra = cfg[flag_key]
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
    """Ensures the local server for model_id is running (llama-server primary, KoboldCpp legacy)."""
    from llama_server_manager import is_llama_server_enabled, ensure_model_running as _llama_ensure
    if is_llama_server_enabled():
        return _llama_ensure(model_id)

    provider = registry.provider_for(model_id)
    if provider not in ("llama_server", "koboldcpp"):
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

        cfg = registry.get(model_id)
        kobold_dir = resolve_kobold_dir()
        executable = resolve_kobold_executable(kobold_dir, cfg)

        if executable is None or not executable.exists():
            print(f"⚠️  KoboldCpp executable not found in {kobold_dir}")
            return False

        model_path = kobold_dir / gguf
        if not model_path.exists():
            print(f"⚠️  GGUF file not found at {model_path}")
            return False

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

        popen_kwargs = {
            "cwd": str(kobold_dir),
            "env": env,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "text": True,
            "errors": "replace",
            "bufsize": 1,
        }
        if sys.platform == "win32":
            popen_kwargs["creationflags"] = (
                getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
                | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
            )

        proc = subprocess.Popen(cmd, **popen_kwargs)
        with _mgmt_lock:
            _kobold_processes[model_id] = proc
        
        recent_lines: deque[str] = deque(maxlen=30)

        def _log_reader(p, m_id):
            _metric_tokens = (
                "KV buffer size", "SWA", "SmartCache", "FastForward",
                "Clearing", "rewind", "mismatch", "ContextShift", "n_past", "Jinja", "cache",
            )
            try:
                for line in iter(p.stdout.readline, ''):
                    if not line:
                        break
                    stripped = line.strip()
                    if stripped:
                        recent_lines.append(stripped)
                    if "Input:" not in line and len(line) < 400 and (
                        ("CtxLimit:" in line and "Processed:" in line)
                        or any(tok in line for tok in _metric_tokens)
                    ):
                        print(f"📊 [KoboldCpp {m_id}] {stripped}")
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
                if recent_lines:
                    print("   Last KoboldCpp output:\n   " + "\n   ".join(list(recent_lines)[-10:]))
                return False

        print(f"❌ Timeout waiting for KoboldCpp {model_id} to start on port {port}.")
        return False
    finally:
        with _mgmt_lock:
            _startup_results[model_id] = success
            event.set()
            _startup_events.pop(model_id, None)

def _terminate_kobold_proc(proc: subprocess.Popen, model_id: str) -> None:
    """Terminate a KoboldCpp process tree cleanly across Windows (PyInstaller) and POSIX."""
    if proc.poll() is not None:
        return
    print(f"🛑 Shutting down KoboldCpp instance for {model_id} (PID: {proc.pid})...")
    if sys.platform == "win32":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
                timeout=8,
            )
        except Exception:
            pass
        if proc.poll() is None:
            try:
                proc.kill()
            except Exception:
                pass
        return

    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()


def _force_free_port(port: int, label: str = "") -> bool:
    """Force-kill any rogue process still holding the given local TCP port."""
    if not port:
        return False
    if sys.platform == "win32":
        pids: set[int] = set()
        my_pid = os.getpid()
        try:
            import psutil  # type: ignore[import-untyped]
            for conn in psutil.net_connections(kind="tcp"):
                if conn.laddr and conn.laddr.port == port and conn.pid and conn.pid != my_pid:
                    pids.add(int(conn.pid))
        except Exception:
            try:
                out = subprocess.check_output(
                    ["netstat", "-ano", "-p", "tcp"],
                    text=True,
                    stderr=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
                    timeout=3,
                )
                for line in out.splitlines():
                    parts = line.split()
                    if len(parts) >= 5 and parts[1].endswith(f":{port}") and parts[4].isdigit():
                        pid = int(parts[4])
                        if pid > 0 and pid != my_pid:
                            pids.add(pid)
            except Exception:
                pass

        killed_any = False
        for pid in pids:
            try:
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(pid)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
                    timeout=5,
                )
                killed_any = True
            except Exception:
                pass
        if killed_any and label:
            print(f"🧹 Force-cleared port {port} for {label}")
        return killed_any

    try:
        lsof_pids = subprocess.check_output(["lsof", "-t", f"-i:{port}"], text=True).strip().split()
        for pid_str in lsof_pids:
            subprocess.run(["kill", "-9", pid_str], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if lsof_pids and label:
            print(f"🧹 Force-cleared port {port} for {label}")
        return bool(lsof_pids)
    except (subprocess.SubprocessError, OSError):
        return False


def suspend_gpu_models_for_task(reason: str = "gpu_task") -> list[str]:
    """Pause/stop active GPU KoboldCpp servers before running an exclusive VRAM task (e.g. OCR)."""
    suspended: list[str] = []
    with _mgmt_lock:
        tracked_ids = list(_kobold_processes.keys())

    candidates = set(tracked_ids)
    for model_id in registry.all_models():
        if registry.provider_for(model_id) in ("llama_server", "koboldcpp"):
            cfg = registry.get(model_id)
            if _effective_gpu_layers(model_id, cfg) > 0:
                port = registry.get_port(model_id)
                if model_id in candidates or (port and is_port_in_use(port)):
                    candidates.add(model_id)

    for model_id in sorted(candidates):
        if model_id == "Unlimited-OCR":
            continue
        cfg = registry.get(model_id)
        if _effective_gpu_layers(model_id, cfg) <= 0:
            continue
        port = registry.get_port(model_id)
        if model_id in _kobold_processes or (port and is_port_in_use(port)):
            print(f"🔄 [kobold_manager] Suspending {model_id} for {reason} (VRAM handoff)...")
            shutdown_model(model_id)
            if port:
                deadline = time.monotonic() + 2.0
                while is_port_in_use(port) and time.monotonic() < deadline:
                    time.sleep(0.1)
            suspended.append(model_id)
    return suspended


def resume_suspended_gpu_models(
    suspended_models: list[str],
    reason: str = "gpu_task_complete",
) -> list[str]:
    """
    Reload previously suspended GPU chat model(s) in the background after an
    exclusive VRAM task (like Unlimited-OCR) has finished and released VRAM.
    Only reloads the primary chat model (at most one large GPU model at a time).
    """
    resumed: list[str] = []
    for model_id in suspended_models:
        if not model_id or model_id in ("Unlimited-OCR", "Embedder"):
            continue
        if registry.provider_for(model_id) not in ("llama_server", "koboldcpp"):
            continue
        print(f"🔄 [kobold_manager] Reloading {model_id} after {reason} (VRAM handoff restore)...")
        start_model_async(model_id)
        resumed.append(model_id)
        break  # Never load two large GPU chat models simultaneously on 12 GB VRAM
    return resumed


def shutdown_model(model_id: str):
    """Kills the local server instance for a specific model, forcefully freeing the port."""
    from llama_server_manager import is_llama_server_enabled, shutdown_model as _llama_shutdown
    if is_llama_server_enabled():
        return _llama_shutdown(model_id)

    with _mgmt_lock:
        if model_id in _startup_events:
            _startup_events[model_id].set()
            _startup_events.pop(model_id, None)
        _startup_results.pop(model_id, None)

    port = registry.get_port(model_id)
    
    # 1. Try killing via subprocess handle if we own it
    if model_id in _kobold_processes:
        proc = _kobold_processes[model_id]
        _terminate_kobold_proc(proc, model_id)
        del _kobold_processes[model_id]
        
    # If no local kobold processes remain running, restore auto clocks
    if not _kobold_processes:
        wake_gpu_clocks("auto")

    # 2. Force kill any rogue process still holding the port (e.g. from a previous crashed session)
    if port:
        return _force_free_port(port, label=f"model {model_id}")
        
    return False

def shutdown_all():
    """Kills all local server subprocesses and clears all local model ports."""
    from llama_server_manager import is_llama_server_enabled, shutdown_all as _llama_shutdown_all
    if is_llama_server_enabled():
        _llama_shutdown_all()

    with _mgmt_lock:
        for ev in _startup_events.values():
            ev.set()
        _startup_events.clear()
        _startup_results.clear()

    # Kill tracked processes
    for model_id, proc in _kobold_processes.items():
        _terminate_kobold_proc(proc, model_id)
    _kobold_processes.clear()
    
    # Restore normal power management when all local instances are terminated
    wake_gpu_clocks("auto")
    
    # Force kill any process holding local model ports
    for model_id in registry.all_models():
        if registry.provider_for(model_id) in ("llama_server", "koboldcpp"):
            port = registry.get_port(model_id)
            if port:
                _force_free_port(port)
