# OSIA Setup & Onboarding Guide

This guide walks through setting up **OSIA (On-device Sovereign Intent Agent)** on **Windows (AMD ROCm / NVIDIA CUDA / Vulkan)** and **Linux**.

## Hardware Requirements

- **6–8 GB VRAM (e.g., RTX 4050 / RX 6600):** Runs 4B–9B GGUF models locally (e.g., **Qwen 3.5 4B / 9B** at `Q4_K_M`) alongside local CPU embeddings (`harrier-oss-v1-0.6b.Q8_0.gguf`) and CPU `rapidocr-onnxruntime` (0 VRAM).
- **12 GB+ VRAM (Recommended, e.g., RX 6700 XT / RTX 3060 / 4070):** Runs **Gemma 4 12B QAT (`Q4_K_XL`)** or **Ternary-Bonsai-2.5 27B (`Q2_0`)** with vision `mmproj` and speculative MTP decoding.
- **No GPU?** You can still run OSIA with cloud models (Gemini / Groq / NVIDIA NIM) while keeping memory, RAG, and tools 100% local.

---

## 1. Python Backend Setup

1. Clone the repository and enter the project root:
   ```bash
   git clone https://github.com/Arya-RCTech/osia.git
   cd osia
   ```
2. Create and activate a virtual environment:
   - **Windows (PowerShell):**
     ```powershell
     python -m venv venv
     .\venv\Scripts\Activate.ps1
     ```
   - **Linux:**
     ```bash
     python3 -m venv venv
     source venv/bin/activate
     ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   - **Windows note:** If `llama-cpp-python` tries to compile from source or fails on CPUs without AVX-512, OSIA automatically falls back to `llama-server --embedding` on CPU port `5003` (`harrier-oss-v1-0.6b.Q8_0.gguf`). Prebuilt CPU wheels are also available via:
     ```powershell
     pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
     ```

---

## 2. Desktop UI (Prebuilt Windows Pack — No Flutter Required)

You do **not** need to install the Flutter SDK on Windows if you grab the prebuilt release pack:

- **Option A — Prebuilt Windows Release Pack (Recommended):**
  1. Download `osia_flutter_windows_x64.zip` from the GitHub **Releases** page.
  2. Extract its contents into `osia/release/` so that `release/osia_flutter.exe` exists.
  3. All Python backend & tool files remain completely native and editable.
- **Option B — Build from Source (Windows or Linux):**
  - **Windows (PowerShell):**
    ```powershell
    cd flutter_ui
    flutter pub get
    flutter build windows --release
    ```
    *(Optional: copy `flutter_ui/build/windows/x64/runner/Release/*` into `release/`.)*
  - **Linux:**
    ```bash
    cd flutter_ui
    flutter pub get
    flutter build linux --release
    mkdir -p ../release
    cp -a build/linux/x64/release/bundle/. ../release/
    ```

---

## 3. Local Inference Engine (`llama-server`)

OSIA manages `llama-server` automatically (single GPU model at a time, automatic VRAM handoff, SSD slot caching) — **do not launch `llama-server` manually**, or you will hit port conflicts.

OSIA auto-detects `llama-server.exe` (or `llama-server` on Linux) in `llama_rocm/`, `llama_server/`, `llm_models/`, or on `PATH` (or via `OSIA_LLAMA_SERVER_BIN`):

- **Windows — NVIDIA CUDA (RTX 30/40/50 series, including RTX 4050):**
  1. Download the latest Windows CUDA release (`llama-*-bin-win-cuda-12.4-x64.zip` + `cudart-llama-bin-win-cuda-12.4-x64.zip`) from [`ggml-org/llama.cpp` Releases](https://github.com/ggml-org/llama.cpp/releases).
  2. Extract both archives into `osia/llama_server/` so `llama_server/llama-server.exe` and its CUDA DLLs sit together.
  3. NVIDIA GPU telemetry (VRAM, temp, utilization, power) works automatically via `nvidia-smi` / `pynvml`.
- **Windows — AMD ROCm (RX 6000 / 7000 series):**
  1. Download the matching `gfx103X` or `gfx110X` ROCm build from [`lemonade-sdk/llamacpp-rocm` Releases](https://github.com/lemonade-sdk/llamacpp-rocm/releases).
  2. Extract into `osia/llama_rocm/` so `llama_rocm/llama-server.exe` is present.
- **Linux (CUDA / ROCm / Vulkan):**
  - Place `llama-server` in `llama_server/`, `llama_rocm/`, `llm_models/`, or on `PATH`.

---

## 4. Local Models (`llm_models/` & `backend/models.json`)

See [`llm_models/README.md`](llm_models/README.md) for direct download links and VRAM recommendations.

1. **Required for local semantic memory & RAG (CPU, 0 VRAM):**
   - Download `harrier-oss-v1-0.6b.Q8_0.gguf` (~640 MB) into `llm_models/`.
2. **Choose your local chat GGUF(s):**
   - Drop your `.gguf` weights (and optional `mmproj` / `mtp` files) into `llm_models/`.
   - **Automatic dropdown guard:** Any local model in `backend/models.json` whose `.gguf` file is not found in `llm_models/` is automatically hidden from the chat model dropdown — no broken entries.
   - Edit `backend/models.json` to add or customize your local models (e.g., a 6 GB VRAM Qwen 3.5 entry) and set `defaults.chat_model`.
   - Keep the prefix-stable Jinja templates (`llm_models/*.jinja`) intact — they preserve KV-cache hits across multi-turn tool calls.
3. **SSD KV/DeltaNet slot cache:** Stored automatically in `database/slot_cache/` (default 2.0 GB LRU cap, adjustable in Settings).

---

## 5. Launch & First-Run Onboarding

Start the full stack (backend + Flutter Desktop UI + graceful shutdown) from the repo root:

- **Windows:** Double-click `launch_osia.bat`, or run in PowerShell:
  ```powershell
  .\launch_osia.ps1
  ```
  *(Use `.\launch_osia.ps1 -Dev` to run via `flutter run -d windows` during UI development.)*
- **Linux:**
  ```bash
  ./launch_osia.sh
  ```

### First-Run Setup (Inside the App)
On first launch, OSIA automatically creates `database/`, SQLite tables, `database/slot_cache/`, `database/attachments/`, and `hf_cache/`.

1. **Open Settings (gear icon in the sidebar):**
   - **API Keys (Zero-`.env` Encrypted Vault):** Add optional keys for Google Gemini, Groq, NVIDIA NIM, Tavily (web search), LlamaCloud, or Hugging Face. Keys are encrypted at rest in `database/secrets.vault` using **Windows DPAPI / AES-256-GCM** (or Linux Keyring) and hot-reload immediately — no plaintext `.env` file needed.
   - **Local Models & Storage:** Verify your detected local GGUFs, choose your default local model, OCR engine (`rapidocr` default = 0 VRAM), and SSD slot-cache budget.
   - **User Profile:** Fill in your preferences/context (saved locally to `user_profile.json`, which is gitignored) for persistent personalization.

---

## 6. Verification & Tests

Run the isolated test suite (uses temporary databases — safe to run anytime):
```bash
pytest
```
