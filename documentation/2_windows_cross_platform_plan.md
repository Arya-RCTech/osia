# Project OSIA — Windows Cross-Platform Engineering Plan

**Status:** `[DONE]` All 6 phases implemented and verified on Windows (`Z:\Osia`), with zero Linux regressions.
**Document Purpose:** Actionable, non-destructive engineering plan to make Project OSIA run natively across **Linux** and **Windows** while keeping every existing Linux codepath, flag, and behavior intact.

---

## 1. Overview & Core Design Principle (Zero Linux Regression)

### Target Hardware Baseline (`Z:\Osia`)
- **CPU:** AMD Ryzen 5 5600 (6 cores / 12 threads)
- **GPU:** AMD Radeon RX 6700 XT (**12 GB GDDR6 VRAM**, Vulkan via AMD Adrenalin on Windows / Mesa RADV on Linux)
- **System RAM:** **16 GB DDR4** (~15.9 GiB usable; **~7.5 GB already consumed at Windows idle + Antigravity IDE**, leaving **~8.4 GB free physical RAM**)
- **Workspace & Local Assets Verified on Disk (`Z:\Osia`):**
  - `koboldcpp/koboldcpp-nocuda.exe` (KoboldCpp v1.125.1, 88.9 MB)
  - `koboldcpp/gemma-4-12B-QAT-Q4_K_XL.gguf` (6,405.2 MB)
  - `koboldcpp/mmproj-F16.gguf` (167.0 MB)
  - `koboldcpp/mtp-gemma-4-Q8_0.gguf` (443.6 MB)
  - `koboldcpp/harrier-oss-v1-0.6b.Q8_0.gguf` (609.8 MB)
  - `koboldcpp/Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf` (7,545.6 MB)
  - `koboldcpp/gemma4_prefix_stable.jinja` & `koboldcpp/bonsai_prefix_stable.jinja`

### Non-Destructive Cross-Platform Rule
- **Every Linux mechanism stays 100% preserved** behind `sys.platform.startswith("linux")` / `os.name == "posix"` / `Platform.isLinux`:
  - `koboldcpp-linux-x64-nocuda`, `RADV_PERFTEST=nogttspill`, `/sys/class/drm/card*/device/power_dpm_force_performance_level`, `lsof` + `kill -9`, `os.killpg` process groups, `/proc/mounts` + `plocate` + `lsblk`, `playerctl` MPRIS, GTK3 `my_application.cc` clipboard channel, and `launch_osia.sh`.
- **Windows support is purely additive**, gated behind `sys.platform == "win32"` / `os.name == "nt"` / `Platform.isWindows`, cross-platform helper functions, optional `windows_extra_flags` in `backend/models.json`, and dedicated Windows launchers (`launch_osia.ps1`, `launch_osia.bat`).

---

## 1.5 Production Installer, Onboarding & Python Runtime Architecture

- **Why System-Python `venv` Is Fragile in Prod:** Relying on an end user's global Python (`python -m venv`) fails when Python is missing, is an older/newer ABI (e.g. Python 3.13 lacking prebuilt wheels for C++ extensions), or has conflicting global packages.
- **Prod Runtime Decision (`uv`-Managed App-Private Python 3.12):**
  - The OSIA pre-installer bundles **`uv`** (`uv.exe` on Windows / `uv` on Linux, single ~15 MB static binary) and provisions a self-contained **Python 3.12** runtime + dependencies into `<OSIA_DATA_DIR>/venv` (or `<OSIA_ROOT>/venv` in portable/dev mode).
  - Python 3.12 guarantees 100% prebuilt binary wheel coverage (zero CMake/MSVC compiler required on user machines) and drops the Python sidecar size to **~320 MB** now that `docling` / PyTorch (~2.5 GB) and `fastembed` are removed.
  - `OSIA_PYTHON_BIN` and `OSIA_MODELS_DIR` environment overrides allow seamless switching between dev portable mode (`Z:\Osia\venv` + `Z:\Osia\koboldcpp`) and packaged installer mode (`%LOCALAPPDATA%\OSIA\...`).
- **Hardware Capability Detection & Onboarding:**
  - `kobold_manager.detect_system_capabilities()` + `GET /api/v1/system/capabilities` detects OS, CPU threads, total RAM, GPU vendor (`amd` / `nvidia` / `intel` via DXGI on Windows or DRM/NVML on Linux), and VRAM capacity, then recommends the matching KoboldCpp asset (`koboldcpp-nocuda.exe` for Vulkan AMD/Intel, `koboldcpp_cu12.exe` for NVIDIA CUDA, or CPU-only fallback) and GGUF model tiers for user selection during onboarding.

---

## 2. Forensic Root-Cause Diagnosis ("Why Things Currently Don't Work")

1. **Immediate Startup Crash in `backend/api.py` & Missing Windows `venv`**
   - Launching with global `C:\Python313\python.exe` fails at module import on `@app.post("/api/v1/attachments/upload")` (`Form(...)` / `File(...)`) because `python-multipart` is not installed in global Python, alongside missing `llama-cpp-python`, `pymupdf`, `pymupdf4llm`, `pdfplumber`, `Pint`, `psutil`, `ddgs`, `trafilatura`, `beautifulsoup4`, `lxml`, and `pytest`.

2. **Hardcoded Linux KoboldCpp Executable (`backend/kobold_manager.py` & `backend/memory_engine.py`)**
   - `kobold_manager.py` (`ensure_model_running()`) hardcodes `kobold_dir / "koboldcpp-linux-x64-nocuda"`, immediately returning `False` (`KoboldCpp executable not found`) and ignoring `koboldcpp-nocuda.exe`.
   - `memory_engine.py` (`_KoboldGgufEmbedder.__init__`) checks only `"koboldcpp.exe"` on `os.name == "nt"`, missing `"koboldcpp-nocuda.exe"`.

3. **Linux-Only GPU Clock Wake & Unhandled `lsof` Crash (`backend/kobold_manager.py`)**
   - `wake_gpu_clocks()` runs `["sudo", "tee", "/sys/class/drm/card0/..."]` on every model check and shutdown (triggering UAC/errors or `FileNotFoundError` on Windows).
   - `shutdown_model()` and `shutdown_all()` run `subprocess.check_output(["lsof", "-t", f"-i:{port}"])` inside `except subprocess.CalledProcessError:`. On Windows, missing `lsof` raises `FileNotFoundError` (`OSError`, not `CalledProcessError`), crashing model stop and server shutdown.

4. **PyInstaller Process-Tree Orphan Leak Holding 9–10 GB VRAM (`backend/kobold_manager.py`)**
   - Windows `koboldcpp-nocuda.exe` is a PyInstaller one-file executable that unpacks `_MEIxxxxxx` into `%TEMP%` and spawns a child worker process that owns the Vulkan VRAM and TCP port `5001`.
   - Calling `proc.terminate()` on Windows (`TerminateProcess`) kills only the outer bootloader stub, leaving the child worker orphaned in VRAM and locking port `5001`. Windows requires `taskkill /F /T /PID <pid>` plus `psutil`/`netstat` port-owner cleanup.

5. **Flutter Windows Supervisor Signal Crash & Venv Path Bug (`flutter_ui/lib/main.dart` & `backend/api.py`)**
   - `main.dart` checks only `$repoRoot\venv\Scripts\python.exe` (one folder *above* `Z:\Osia`, i.e. `Z:\venv`), missing `Z:\Osia\venv\Scripts\python.exe` and `Z:\Osia\.venv\Scripts\python.exe`. `_findApiPy()` also relies only on `Directory.current`, failing when a compiled `.exe` is launched from Explorer/shortcut instead of `Platform.resolvedExecutable`.
   - `main.dart` calls `_backendProcess!.kill(ProcessSignal.sigkill)`, which throws `UnsupportedError` on Windows Dart (`ProcessSignal.sigkill` is unsupported on Win32).
   - `backend/api.py` (`shutdown_server()`) calls `os.kill(os.getpid(), signal.SIGTERM)`, which on Windows invokes Win32 `TerminateProcess` immediately, bypassing FastAPI's `lifespan` `finally` block (`engine.db.close()` SQLite WAL checkpoint).

6. **16 GB RAM & 12 GB WDDM VRAM Pressure on Windows**
   - Without `--usemmap`, KoboldCpp reads `6.41 GB` (`gemma-4-12B-QAT-Q4_K_XL.gguf`) + `0.44 GB` (`mtp-gemma-4-Q8_0.gguf`) into anonymous CPU heap (~7 GB commit), colliding with the ~8.4 GB free RAM ceiling and thrashing `pagefile.sys`.
   - Without `--skiplauncher` and `--host 127.0.0.1`, KoboldCpp on Windows can open a blocking Tk GUI launcher or trigger a Windows Firewall prompt.
   - Under Windows WDDM (which has no `RADV_PERFTEST=nogttspill`), Windows DWM + Antigravity IDE already uses ~1.0–1.35 GB dedicated VRAM on the 12 GB RX 6700 XT. If KoboldCpp (`6.41 GB` weights + `0.44 GB` MTP + `0.17 GB` mmproj + `32768` KV cache + `batchsize 1024` compute graph) exceeds remaining dedicated VRAM, WDDM silently spills into **Shared GPU Memory (System RAM)** — simultaneously starving CPU RAM and collapsing generation speed.
   - In Python: `dispatch_manager.py` imports `transformers.AutoTokenizer` (pulling in extra module overhead vs ~35 MB with Rust `tokenizers.Tokenizer`). Note: `fastembed` and `docling` (PyTorch ~2.5 GB) are removed completely in favor of a lean 2-Tier Local + 1-Tier Cloud document pipeline.

7. **Critical `grep_files` Drive-Colon Bug on Windows (`tools/search_ops.py`)**
   - `rg.exe` outputs `Z:\Osia\backend\api.py:407:async def upload_attachment...`. `line.split(":", 2)` splits on the drive colon (`["Z", "\\Osia\\backend\\api.py", "407:..."]`), failing `int(parts[1])` with `ValueError` and silently dropping **100% of matches** on Windows.

8. **Blind Cross-Partition Discovery & Unsafe Delete Guard on Windows (`tools/fs_common.py`, `tools/delete_ops.py`, `tools/tool_cancel.py`)**
   - `get_global_search_roots()` only checks `/mnt`, `/media`, `/run/media`, and `/proc/mounts` — secondary Windows drives (`D:\`–`Z:\`, including `Z:\Osia`) are invisible to `find_files(root="global")`.
   - `NOISY_DIRS` lacks Windows system directories (`Windows`, `Program Files`, `Program Files (x86)`, `ProgramData`, `$Recycle.Bin`, `System Volume Information`, `AppData`).
   - `batch_delete_files` `protected` set only protects POSIX paths (`/`, `/home`, `/etc`, ...), leaving `C:\`, `C:\Windows`, `C:\Program Files`, `C:\Users`, and drive roots (`D:\`, `Z:\`) unprotected.
   - `tool_cancel.py` lacks `taskkill /F /T /PID` process-tree termination and `CREATE_NO_WINDOW` (to prevent flashing console popups).

9. **Tool Pack Regexes, Prompt OS Context & GPU Telemetry (`tools/tool_registry.py`, `backend/prompt_builder.py`, `backend/hardware_monitor.py`)**
   - `tool_registry.py` `fs_read_patterns` / `fs_write_patterns` only match `/home/|~/|\./` (missing `C:\`, `Z:\`, `~\`, `.\`, `%USERPROFILE%`), and `shell_patterns` / `_SEARCH_TOOL_SYNONYMS` miss `powershell`, `pwsh`, `cmd`, `batch`, `.ps1`, `.bat`.
   - `prompt_builder.py` `<system_context>` gives no host OS hint, causing LLMs to guess Linux `/home/...` paths or bash syntax inside `run_shell` on Windows.
   - `hardware_monitor.py` `_read_gpu()` only supports Linux DRM sysfs and NVIDIA `pynvml`/`nvidia-smi`, returning all `null` GPU metrics on Windows AMD RX 6700 XT.

10. **Flutter Windows Clipboard Paste, Runner & Test Collection (`flutter_ui/`, `launch_osia.*`, `tests/`)**
    - `message_input.dart` has `if (!Platform.isLinux) return null;` in `_readClipboardImage()` (breaking `Ctrl+V` screenshot/image paste on Windows) and `../config/extensions.json` relative path assumption.
    - `flutter_ui/windows/runner/` lacks the Win32 `osia/clipboard` `MethodChannel` and still titles the window `"osia_flutter"`.
    - `tests/test_ram.py` opens `/proc/self/status` and runs `ContextEngine()` at module import level (alongside top-level scripts `test_gemini_tool.py`, `test_ollama_*.py`, `test_e2e_stream.py`, `test_concurrent.py`), crashing `pytest` collection on Windows.

---

## 3. Memory Budget & KoboldCpp Gemma 4 12B Strategy (16 GB RAM / 12 GB VRAM)

### A. System RAM Budget (16.0 GB Total | ~8.4 GB Free at Baseline)

| Component | Est. RAM (Windows) | Notes & Optimization |
| :--- | :---: | :--- |
| Windows 11 OS + Antigravity IDE | ~7.50 GB | Observed user baseline (~7.5 GB) |
| FastAPI + SQLite + ChromaDB | ~0.25 GB | `osia_ledger.db`, `conversation_memory`, `doc_vectors` |
| In-Process Harrier 0.6B Embedder (`llama-cpp-python`) | ~0.62 GB | File-backed `use_mmap=True`; `n_ctx=1024`, `n_batch=512` on Windows $\le 18$ GB RAM |
| Rust `tokenizers.Tokenizer` (`gemma-4-31B`) | ~0.04 GB | Direct `tokenizer.json` load; saves ~0.40 GB vs `transformers` + `torch` |
| Lazy ONNX Reranker (`gte-reranker-modernbert-base`) | 0.00 GB idle / ~0.38 GB burst | Auto-unloads after `120s` idle on Windows (`600s` on Linux) |
| KoboldCpp CPU Working Set (`--usemmap`) | ~0.45 – 0.70 GB | File-mapped GGUF weights instead of ~7.0 GB anonymous heap commit |
| Flutter Windows Release UI (`osia_flutter.exe`) | ~0.18 – 0.25 GB | Native Win32 release build |
| **Total Steady-State System RAM** | **~9.05 – 9.40 GB / 16.0 GB** | **~6.5 GB headroom preserved; zero pagefile thrashing** |

### B. Dedicated VRAM Budget on RX 6700 XT (12.00 GiB under Windows WDDM)

| Component | Est. VRAM | Notes |
| :--- | :---: | :--- |
| Windows DWM + Antigravity + Flutter ANGLE | ~1.00 – 1.35 GiB | Shared desktop compositor footprint |
| `gemma-4-12B-QAT-Q4_K_XL.gguf` (`--gpulayers 50`) | ~6.41 GiB | Full GPU layer offload |
| `mtp-gemma-4-Q8_0.gguf` (`--draftmodel ... --usemtp`) | ~0.44 GiB | Speculative decoding draft model |
| `mmproj-F16.gguf` (`--mmproj ...`) | ~0.17 GiB | + ~0.35 GiB peak vision compute when encoding an image |
| KV Cache (`--quantkv q8_0`, `--swapadding 4096`, `32768` ctx) + Compute Graph | ~1.75 – 2.35 GiB | Bounded by `--ubatchsize 512` |
| **Total Dedicated VRAM** | **~9.8 – 10.7 GiB / 12.0 GiB** | **Fits within 12 GB dedicated VRAM** |

### C. Windows WDDM Spill Guardrails & Profiles
- **Tier A (Full Parity — All Linux Flags + Windows Flags, Test First):**
  - Keeps `contextsize: 32768`, `batchsize: 1024`, `--ubatchsize 512`, `visionmaxres: 2048`, `swapadding: 4096`, `quantkv: "q8_0"`, `--mmproj`, `--draftmodel ... --usemtp --draft-max 4`, `--jinja`, `--jinja_tools`, `--jinjathink false`, `--chat-template-file gemma4_prefix_stable.jinja`.
  - Adds Windows flags: `--usemmap --skiplauncher --singleinstance --host 127.0.0.1`.
- **Tier B (Tight-VRAM Fallback Profile):**
  - If Antigravity + open browsers push dedicated VRAM past ~11.8 GiB and trigger WDDM shared-RAM spill, switch `models.json` to `batchsize: 512`, `ubatchsize: 512`, `visionmaxres: 1024` (reclaims ~450–600 MiB VRAM with zero accuracy loss since `api.py` already thumbnails uploaded images to `1024x1024`).
- **Optional Unpack Optimization:**
  - Running `koboldcpp-nocuda.exe --unpack z:\Osia\koboldcpp\unpacked` once eliminates ~300 MB `%TEMP%\_MEI*` extraction on every cold start and shaves 3–5s off boot time; direct `.exe` execution also works out-of-the-box once `taskkill /F /T` is wired.

---

## 4. `requirements.txt` & Python Dependency Plan (Cross-Platform)

Keep **one unified `requirements.txt`** compatible with both Linux and Windows:

1. **Pure-Python / Prebuilt `cp313-win_amd64` Wheels (No changes needed):**
   - `fastapi`, `uvicorn[standard]` (PEP 508 markers skip `uvloop` on `win32`), `pydantic`, `httpx`, `requests`, `python-dotenv`, `python-multipart`, `chromadb`, `onnxruntime`, `numpy`, `transformers`, `tokenizers`, `tiktoken`, `sentencepiece`, `google-genai`, `groq`, `pymupdf`, `pymupdf4llm`, `pdfplumber`, `llama-cloud`, `python-docx`, `python-pptx`, `openpyxl`, `pillow`, `ddgs`, `trafilatura`, `beautifulsoup4`, `lxml`, `Pint`, `python-dateutil`, `psutil`, `pytest`.

2. **Three Targeted Dependency Adjustments:**
   - **`llama-cpp-python>=0.3.0`:**
     - On Windows (Python 3.13), PyPI may lack a prebuilt `cp313-win_amd64` wheel and attempt a CMake + MSVC source build.
     - **Setup:** Install from the prebuilt CPU wheel index (`pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu`) or build with Visual Studio C++ Build Tools.
     - **Code Fallback:** In `backend/memory_engine.py` (`_get_shared_onnx_embedder`), catch `ImportError` on `import llama_cpp` and fall back automatically to `_KoboldGgufEmbedder(use_gpu=False)` via `koboldcpp-nocuda.exe` on port `5003` (`--usemmap --skiplauncher --host 127.0.0.1`).
   - **`fastembed>=0.6.0` (Removed):**
     - Legacy ONNX embedding dependency replaced by Harrier 0.6B GGUF. Removed from `requirements.txt` and `FASTEMBED_CACHE_PATH` removed from `backend/api.py`.
   - **`docling>=2.0.0` (Removed $\rightarrow$ 2-Tier Local + 1-Tier Cloud Pipeline):**
     - Removing `docling` eliminates PyTorch (~2.5 GB) from the Python sidecar.
     - **Tier 1 Local (Digital PDFs & Native Office):** `PyMuPDF4LLM` (`tier1_pymupdf`) for clean digital PDFs, `pdfplumber` (`tier2_pdfplumber`) for ruled digital tables, and pure-Python native `.docx`/`.pptx`/`.xlsx` converters (`tier1_office` via `python-docx`, `python-pptx`, `openpyxl`, $< 20\text{ MB}$ RAM).
     - **Tier 2 Local (Noisy / Scanned PDFs on Demand):** **Unlimited-OCR v1 (`Q5_K_M`)** (`baidu/Unlimited-OCR`, mainline `deepseek2-ocr` architecture — **not** Unlimited-OCR-2 which requires custom-patched builds, and **never** Q4_K_M which hits a quality/repetition cliff). Runs with loop-guard params `--temp 0 --repeat-penalty 1.05 -n 4096`, prompt `"<|grounding|>Convert the document to markdown."`, and strips `<|ref|>...<|/ref|>` / `<|det|>...<|/det|>` grounding tags before DocRAG chunking.
     - **RX 6700 XT VRAM Handoff:** `kobold_manager.suspend_gpu_models_for_task()` stops the active chat server before spawning Unlimited-OCR on Vulkan (~3.5–4 GB VRAM), then the next chat turn reloads the chat model automatically (with CPU MoE fallback on GPU-less laptops).
     - **Tier 3 Cloud (`LlamaCloud`):** `tier3_llamaparse` gated strictly behind `privacy_mode=False` and `LLAMA_CLOUD_API_KEY`.
     - **Verification Note:** Once Unlimited-OCR v1 `Q5_K_M` GGUF + mmproj finish downloading into `koboldcpp/`, run a 30-second Vulkan smoke test with `"<|grounding|>Convert the document to markdown."` to confirm clean loading.

---

## 5. Step-by-Step Cross-Platform Implementation Plan

### Phase 1: KoboldCpp Process Lifecycle, Capability Detection & Gemma 4 12B Windows Flags — `[DONE]`
- **`backend/kobold_manager.py`** `[DONE]`
  1. `[DONE]` Add `resolve_kobold_dir()` (honoring `OSIA_MODELS_DIR`), `resolve_kobold_executable()` (checking `OSIA_KOBOLD_BIN`, `koboldcpp-nocuda.exe`, `koboldcpp.exe`, `koboldcpp_cu12.exe`, `koboldcpp-rocm.exe`, `unpacked/koboldcpp.exe` on Windows; preserving `koboldcpp-linux-x64-nocuda` on Linux), and `detect_system_capabilities()` for installer/onboarding hardware detection.
  2. `[DONE]` Guard `wake_gpu_clocks(level)`: return immediately `if not sys.platform.startswith("linux"): return` so Windows never invokes `sudo tee /sys/class/drm/...`.
  3. `[DONE]` Extend `build_kobold_launch_cmd(...)`:
     - Support `--ubatchsize`, `--usemmap`, `--usedirectio`, `--skiplauncher`, `--singleinstance`, `--host`, and platform-specific `windows_extra_flags` / `linux_extra_flags` without changing Linux CLI output (preserving existing unit tests).
     - When `sys.platform == "win32"` (unless explicitly disabled in `cfg`): append `--usedirectio` (switched from `--usemmap` after live WDDM RAM spike diagnosis), `--skiplauncher`, `--singleinstance`, and `--host 127.0.0.1`.
  4. `[DONE]` Harden `ensure_model_running()` `subprocess.Popen`:
     - On `sys.platform == "win32"`, pass `creationflags=subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP` and capture recent `_log_reader` lines for crash diagnostics.
  5. `[DONE]` Cross-platform process-tree & port termination (`_terminate_kobold_proc`, `_force_free_port`):
     - On Windows: run `taskkill /F /T /PID <pid>` (with `CREATE_NO_WINDOW`) + `psutil.net_connections` / `netstat -ano` port-owner cleanup so PyInstaller's `_MEI*` Vulkan worker never orphans in VRAM.
     - On Linux: keep `proc.terminate()`/`kill()` + `lsof -t -i:{port}` + `kill -9`.
  6. `[DONE]` Add `suspend_gpu_models_for_task(reason)` and `resume_suspended_gpu_models()` for safe RX 6700 XT VRAM handoff.
- **`backend/models.json`** `[DONE]`
  - Keep all existing `gemma-4-12b-qat` settings intact (removed `"ubatchsize": 512` after live Vulkan testing); added hidden `"Unlimited-OCR"` entry (`port: 5005`, `Unlimited-OCR-Q5_K_M.gguf`, `mmproj-Unlimited-OCR-F16.gguf`, `--noflashattention`, `--noshift`).

### Phase 2: Backend RAM Optimization, OCR Pipeline, Shutdown & Windows AMD GPU Telemetry — `[DONE]`
- **`backend/memory_engine.py`** `[DONE]`
  - `[DONE]` Update `_KoboldGgufEmbedder` to call `kobold_manager.resolve_kobold_executable()` and add `--usedirectio --skiplauncher --singleinstance --host 127.0.0.1` + `CREATE_NO_WINDOW` on Windows.
  - `[DONE]` In `_LlamaCppGgufEmbedder.__init__`: on Windows when total RAM $\le 18$ GB (or `OSIA_LOW_RAM=1`), use `n_ctx=1024`, `n_batch=1024`, `use_mmap=True` (saving ~180 MB RAM).
  - `[DONE]` In `_get_shared_onnx_embedder()`: fall back to `_KoboldGgufEmbedder(use_gpu=False)` on `(ImportError, OSError, RuntimeError)` (also handles non-AVX-512 CPUs hitting `WinError -1073741795` on prebuilt `llama-cpp-python`).
- **`backend/dispatch_manager.py`** `[DONE]`
  - `[DONE]` In `_get_gemma_tokenizer()`: load `google/gemma-4-31B`'s `tokenizer.json` directly via `huggingface_hub.hf_hub_download` + Rust `tokenizers.Tokenizer` first, falling back to `AutoTokenizer.from_pretrained` if needed.
- **`backend/onnx_reranker.py` & `backend/document_engine.py`** `[DONE]`
  - `[DONE]` In `onnx_reranker.py`: default `RERANK_IDLE_UNLOAD_SECONDS` to `120.0` on Windows (`600.0` on Linux).
  - `[DONE]` In `document_engine.py`: removed `docling` as hard dependency; implemented native `.docx`/`.pptx`/`.xlsx` (`tier1_office`), **RapidOCR-ONNX** (`tier2_rapidocr`, default Tier 2 scanned-PDF OCR — 0 VRAM, ~3.95s/page, +0.10 GB RAM), lazy optional **Docling** fallback (`tier3_docling`), and **Unlimited-OCR v1 (`Q5_K_M`)** (`tier2_unlimited_ocr`, opt-in/fallback with VRAM handoff & loop guards).
- **`backend/api.py`** `[DONE]`
  - `[DONE]` Remove `FASTEMBED_CACHE_PATH`, add `GET /api/v1/system/capabilities`, and use `signal.raise_signal(signal.SIGINT)` in `shutdown_server()` on `win32` so FastAPI `lifespan` teardown runs cleanly.
- **`backend/hardware_monitor.py`** `[DONE]`
  - `[DONE]` Add `_read_windows_gpu()` using `ctypes` + `dxgi.dll`, Win32 `pdh.dll` (`\GPU Adapter Memory(*)\Dedicated Usage`), and AMD ADL2 (`atiadlxx.dll` `ADL2_New_QueryPMLogData_Get`) to report discrete AMD RX 6700 XT `gpu_vendor`, `gpu_util_percent`, `gpu_vram_used_gb`, `gpu_vram_total_gb`, `gpu_vram_percent`, and `gpu_hotspot_temp_c`.

### Phase 3: Cross-Platform Tools Subsystem & Prompt OS Awareness — `[DONE]`
- **`tools/search_ops.py`** `[DONE]`
  - `[DONE]` Fix `grep_files()` ripgrep line parser: replace `line.split(":", 2)` with `re.match(r"^([A-Za-z]:[^:]+|[^:]+):(\d+):(.*)$", line)` so Windows drive-letter paths (`Z:\Osia\...`) parse cleanly alongside POSIX paths.
  - `[DONE]` Use `os.path.normcase()` when checking `inside_root` in `find_files()` on Windows.
- **`tools/fs_common.py`** `[DONE]`
  - `[DONE]` Extend `NOISY_DIRS` with Windows system/cache directories (`'Windows'`, `'Program Files'`, `'Program Files (x86)'`, `'ProgramData'`, `'$Recycle.Bin'`, `'$WinREAgent'`, `'System Volume Information'`, `'Recovery'`, `'PerfLogs'`, `'MSOCache'`, `'AppData'`).
  - `[DONE]` Extend `get_global_search_roots()` with a `sys.platform == "win32"` branch: keep `Path.home()` for the OS drive, and enumerate mounted non-OS fixed/removable logical drives (`D:\`–`Z:\`, via `psutil.disk_partitions(all=False)` with `os.listdrives()` fallback) so `Z:\Osia` and secondary drives are discovered automatically.
  - `[DONE]` In `get_unmounted_partitions()`: return `[]` immediately on non-Linux without invoking `lsblk`.
- **`tools/delete_ops.py`** `[DONE]`
  - `[DONE]` Extend `batch_delete_files()` `protected` set on `os.name == "nt"` with active drive roots (`C:\`–`Z:\`), `Path.home().parent` (`C:\Users`), `%SystemRoot%`, `%ProgramFiles%`, `%ProgramFiles(x86)%`, and `%ProgramData%` (with `os.path.normcase()` normalization).
- **`tools/tool_cancel.py`** `[DONE]`
  - `[DONE]` In `run_cancellable_subprocess()`: pass `creationflags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP` on `os.name == "nt"`.
  - `[DONE]` In `_terminate_proc()`: on `os.name == "nt"`, run `taskkill /F /T /PID <proc.pid>` (with `CREATE_NO_WINDOW`, falling back to `proc.kill()`).
- **`tools/tool_registry.py`** `[DONE]`
  - `[DONE]` Extend `fs_read_patterns` and `fs_write_patterns` path regexes to match Windows paths (`(?:[a-zA-Z]:[\\/]|~[\\/]|\.[\\/]|%[a-zA-Z_]+%)`) alongside `/home/|~/|\./`.
  - `[DONE]` Extend `shell_patterns` and `_SEARCH_TOOL_SYNONYMS` with `powershell`, `pwsh`, `cmd`, `batch\s+script`, `.ps1`, `.bat`.
  - `[DONE]` In `_parse_gemma_args()`: add a safe fallback for unescaped Windows backslashes inside double-quoted tool args when `json.loads(fixed_keys)` raises `json.JSONDecodeError`.
- **`backend/prompt_builder.py`** `[DONE]`
  - `[DONE]` Add a static, turn-invariant 1-line environment descriptor (`_STATIC_ENVIRONMENT_LINE`) inside `<system_context>` (e.g. `Environment: Windows (win32) | Home: C:\Users\... | Shell: cmd/PowerShell` vs `Environment: Linux | Home: /home/... | Shell: bash`) — strictly static per session so KoboldCpp KV-cache prefix stability (`messages[0]`) stays 100% invariant.

### Phase 4: Flutter Desktop Windows UI, Native Clipboard & Process Supervisor — `[DONE]`
- **`flutter_ui/lib/main.dart`** `[DONE]`
  - `[DONE]` Update `_findApiPy()` to walk up from **both** `Directory.current` and `File(Platform.resolvedExecutable).parent` so release builds always find `backend\api.py` even when launched from Explorer.
  - `[DONE]` Update Python discovery on Windows to check `$projectRoot\venv\Scripts\python.exe`, `$projectRoot\.venv\Scripts\python.exe`, `$repoRoot\venv\Scripts\python.exe`, and `'python'` on `PATH` (and likewise `$projectRoot/venv/bin/python` + `$repoRoot/venv/bin/python` on Linux).
  - `[DONE]` Fix `_shutdownBackend()` on Windows: never call `_backendProcess!.kill(ProcessSignal.sigkill)` on `Platform.isWindows`; after `POST /api/v1/shutdown`, wait briefly and fall back to `taskkill /F /T /PID` on Windows (`sigterm` $\rightarrow$ `sigkill` on POSIX).
- **`flutter_ui/windows/runner/main.cpp` & `flutter_window.cpp`** `[DONE]`
  - `[DONE]` Update window title in `main.cpp` from `L"osia_flutter"` to `L"OSIA"`.
  - `[DONE]` Register `flutter::MethodChannel<flutter::EncodableValue>` `"osia/clipboard"` in `flutter_window.cpp` handling `"getClipboardImage"` via Win32 Clipboard APIs (`"PNG"`, `CF_DIB` $\rightarrow$ BMP with explicit `static_cast<DWORD>` casts for `/WX`, and `CF_HDROP` copied image files), matching Linux `my_application.cc`.
- **`flutter_ui/lib/screens/widgets/message_input.dart`** `[DONE]`
  - `[DONE]` Enable `_readClipboardImage()` on both `Platform.isLinux` and `Platform.isWindows` (invoking `_clipboardChannel.invokeMethod<Uint8List>('getClipboardImage')` on both, adding `'bmp'` support, and keeping `wl-paste`/`xclip` strictly inside `if (Platform.isLinux)`).
  - `[DONE]` Update `_pickFiles()` to check both `config/extensions.json` and `../config/extensions.json`.

### Phase 5: Windows Launchers & Setup Documentation — `[DONE]`
- **New `launch_osia.ps1` & `launch_osia.bat`** `[DONE]` (leaving `launch_osia.sh` untouched):
  - `[DONE]` Resolve `Z:\Osia\venv\Scripts\python.exe` (or `..\venv\Scripts\python.exe` / `python`).
  - `[DONE]` Check `http://127.0.0.1:8000/api/v1/health`; if not running, start `backend\api.py` in background redirecting to `backend\osia_backend.log` and poll health up to 20s.
  - `[DONE]` Launch `release\osia_flutter.exe` or `flutter_ui\build\windows\x64\runner\Release\osia_flutter.exe` (or fall back to `flutter run -d windows` in dev mode) inside a `try / finally` block that calls `POST http://127.0.0.1:8000/api/v1/shutdown` and cleans up the backend PID when the UI window closes.
- **Update `SETUP.md`:** `[DONE]`
  - `[DONE]` Add Windows setup instructions (`venv`, `llama-cpp-python` prebuilt CPU wheel index, `koboldcpp-nocuda.exe`, `flutter build windows --release`, `.\launch_osia.ps1`) alongside the existing Linux instructions.

### Phase 6: Test Suite Cross-Platform Cleanup & Live Gemma 4 12B Verification — `[DONE]`
1. **Guard Standalone Scripts in `tests/`:** `[DONE]`
   - `[DONE]` Guard top-level execution with `if __name__ == "__main__":` in `tests/test_ram.py` (with `psutil` RSS fallback), `tests/test_gemini_tool.py`, `tests/test_ollama_native.py`, `tests/test_ollama_nothink.py`, `tests/test_ollama_stream.py`, `tests/test_e2e_stream.py`, and `tests/test_concurrent.py`.
   - `[DONE]` Add `psutil.Process().memory_info().rss` fallback to `_get_process_rss_mb()` in `tests/test_onnx_reranker.py`.
   - `[DONE]` Added `tests/test_phase1_phase2_windows.py` covering executable resolution, Windows/Linux `build_kobold_launch_cmd()`, `grep_files` drive-colon parsing, Windows multi-drive `get_global_search_roots()`, `batch_delete_files` Windows protected roots, and `tool_registry` Windows path/shell detection (13/13 passed; core 5 suites 44/44 passed).

2. **Live Hardware Verification with Gemma 4 12B (All Flags) in KoboldCpp:** `[DONE]`
   - Verified cold boot (`11.00s` with `--usedirectio`), System RAM delta (`+2.0 GB`, eliminating the 15.9 GB thrash), RX 6700 XT dedicated VRAM (`10.43 / 11.96 GiB`), AMD ADL2 hotspot (`86°C`) & GPU util (`79%`), `/api/v1/health` (`3.54s`), `/api/v1/system/metrics`, and clean teardown.

---

## 6. Additional Improvements Completed During Live Windows Testing `[DONE]`

1. **Windows WDDM RAM Spike & Cold-Boot Fix (`--usedirectio` replacing `--usemmap`)** `[DONE]`
   - Live testing revealed `--usemmap` on Windows AMD Vulkan caused Windows to commit +6–8 GB of system RAM (hitting 14.7–15.9 GB pagefile thrash on both Gemma 4 12B and Ternary Bonsai). Switching Windows default to `--usedirectio` cut Gemma 4 12B cold boot in half (`22.35s` $\rightarrow$ `11.00s`), reduced RAM delta to `+2.0 GB`, and boosted prompt processing from `~172 T/s` to `~276 T/s`.
2. **Fast `is_port_in_use()` Socket Timeout (`backend/kobold_manager.py`)** `[DONE]`
   - Added `s.settimeout(0.08)` so checking 4 idle KoboldCpp ports on Windows no longer stalls `/api/v1/health` for ~8 seconds (reduced from ~8s to `3.54s`).
3. **Full Windows AMD GPU Telemetry (`backend/hardware_monitor.py`)** `[DONE]`
   - Added Win32 `pdh.dll` (`\GPU Adapter Memory(*)\Dedicated Usage`) for accurate system-wide VRAM reporting alongside Win32 AMD ADL2 (`atiadlxx.dll` `ADL2_New_QueryPMLogData_Get`) for live RX 6700 XT GPU utilization (%) and hotspot temperature (°C).
4. **Zero-`.env` Safe Boot (`backend/llm_transport.py` & `backend/api.py`)** `[DONE]`
   - Made `self.groq_client` optional when `GROQ_API_KEY` is absent so OSIA boots cleanly with zero `.env` keys.
   - Disabled FastAPI $\ge 0.165$ `_native_telemetry` wrapper in `api.py` to prevent ChromaDB OTEL `get_logger()` crash.
   - Muted noisy `GET /api/v1/system/metrics` polling lines in `EndpointFilter` to keep backend console logs clean.
5. **RapidOCR-ONNX Default Tier 2 OCR + Docling Fallback + DocRAG Range Lookup (`backend/document_engine.py`, `backend/doc_rag_engine.py`, `requirements.txt`)** `[DONE]`
   - Replaced Unlimited-OCR as default Tier 2 scanned-PDF OCR with `rapidocr-onnxruntime` (`tier2_rapidocr`): 3.2× faster (`35.54s` vs `114.19s` on 9 noisy pages), `0.00 GB` VRAM (chat model stays loaded), `+0.10 GB` RAM, emits `## Page {idx}` headings, and normalizes noisy OCR numbering (`4o.`/`42.Fill`).
   - Added lazy optional `_convert_tier3_docling()` fallback and retained `_convert_tier2_unlimited_ocr()` (with `## Page {idx}` headers & loop guards) as opt-in/fallback.
   - Added `_try_range_lookup()` in `DocRAGEngine.search()` to deterministically resolve page ranges (`pages 6-8`) and numbered question ranges (`solve questions 42-60`), verified `60/60` questions captured and `19/19` returned for `42-60`.
6. **MSVC `/WX` Build Fix (`flutter_ui/windows/runner/flutter_window.cpp`)** `[DONE]`
   - Fixed `warning C4334` (`error C2220`) by explicitly casting `DWORD` shift operands in `CF_DIB` BMP header construction.
