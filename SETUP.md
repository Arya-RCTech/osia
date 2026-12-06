# OSIA Setup Guide

This guide walks through setting up **OSIA (On-device Sovereign Intent Agent)** on **Linux** and **Windows**.

## Hardware Requirements

- **Minimum:** 8 GB VRAM (smaller local models, or CPU + cloud fallbacks)
- **Recommended:** 12 GB+ VRAM (runs **Gemma 4 12B QAT** or **Ternary-Bonsai-2.5 27B Q2_0** locally via KoboldCpp Vulkan, alongside in-process GGUF embeddings and ONNX reranking)
- **No GPU?** You can still run OSIA with cloud models (Gemini / Groq free tiers) while keeping memory and tools local.

---

## 1. Python Backend Setup

1. Clone the repository and enter the project root:
   ```bash
   git clone https://github.com/Arya-RCTech/osia.git
   cd osia
   ```
2. Create and activate a virtual environment:
   - **Linux:**
     ```bash
     python3 -m venv venv
     source venv/bin/activate
     ```
   - **Windows (PowerShell):**
     ```powershell
     python -m venv venv
     .\venv\Scripts\Activate.ps1
     ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   - **Windows note:** If `llama-cpp-python` attempts a source build or fails at runtime on CPUs without AVX-512, OSIA automatically falls back to KoboldCpp's CPU embedding server (`harrier-oss-v1-0.6b.Q8_0.gguf` on port `5003`). You can also install prebuilt CPU wheels via:
     ```powershell
     pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
     ```

---

## 2. Environment Variables (`.env`)

Create a `.env` file in the project root. Local chat, memory, and file tools work offline; cloud keys are optional fallbacks.

```env
# Optional cloud LLM fallbacks (free tiers available)
GROQ_API_KEY=your_groq_key_here
GEMINI_API_KEY=your_google_key_here

# Optional: speeds up HuggingFace tokenizer/reranker caching
HF_TOKEN=your_huggingface_token_here

# Optional: web search & cloud PDF fallback (only used when Privacy Mode is OFF)
TAVILY_API_KEY=your_tavily_key_here
LLAMA_CLOUD_API_KEY=your_llamacloud_key_here
```

---

## 3. Local Models & `llama-server`

OSIA manages local `llama-server` processes automatically (with legacy KoboldCpp fallback in `backend/kobold_manager.py`) — **do not launch the server manually**, or you will hit port conflicts.

1. Place the `llama-server` binary in `llama_rocm/` (or `llm_models/`):
   - **Windows (AMD RX 6000/7000):** Extract `lemonade-sdk/llamacpp-rocm` (`gfx103X` / `gfx110X`) into `llama_rocm/` so `llama_rocm/llama-server.exe` is present.
   - **Linux:** Place `llama-server` (Vulkan/ROCm/CUDA) in `llama_rocm/` or `llm_models/`, or on `PATH`.
2. Place your `.gguf` model weights in `llm_models/`:
   - **Local Chat LLM:** e.g. `gemma-4-12B-QAT-Q4_K_XL.gguf` (plus `mmproj-F16.gguf` for vision and `mtp-gemma-4-Q8_0.gguf` for speculative MTP decoding) and `Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf`
   - **Local Embedder:** `harrier-oss-v1-0.6b.Q8_0.gguf` (`microsoft/harrier-oss-v1-0.6b`, loaded via `llama-server --embedding` on CPU port `5003` or in-process via `llama-cpp-python`)
   - **Local Scanned-PDF OCR:** `rapidocr-onnxruntime` is default (0 VRAM); optional `Unlimited-OCR-Q5_K_M.gguf` + `mmproj-Unlimited-OCR-F16.gguf` runs via `llama-server` with automatic GPU handoff
   - The prefix-stable Jinja templates (`llm_models/*.jinja`) are already included in this repo.
3. Verify filenames, ports, and GPU flags in `backend/models.json` and `backend/llama_server_manager.py`.
   - SSD KV/DeltaNet slot cache is stored automatically in `database/slot_cache/` (LRU-capped at 6 GB).
   - **Gemma 4 KV-cache note:** avoid `q4_0` KV quantization; `q8_0` (`-ctk q8_0 -ctv q8_0`) is stable.

---

## 4. Flutter Desktop UI

From `flutter_ui/`:

- **Linux:**
  ```bash
  cd flutter_ui
  flutter pub get
  flutter build linux --release
  mkdir -p ../release
  cp -a build/linux/x64/release/bundle/. ../release/
  ```
  Launch the full stack from the repo root:
  ```bash
  ./launch_osia.sh
  ```
  (Or `flutter run -d linux` in development.)

- **Windows (PowerShell):**
  ```powershell
  cd flutter_ui
  flutter pub get
  flutter build windows --release
  ```
  Launch the full stack (backend + Flutter UI + clean shutdown) from the repo root:
  ```powershell
  .\launch_osia.ps1
  ```
  (Or double-click `launch_osia.bat`, or run `.\launch_osia.ps1 -Dev` for `flutter run -d windows`.)

---

## 5. Personalization & Tests

- Edit `user_profile.json` with your preferences/context for consistent personalization.
- Run the test suite (uses isolated temporary databases — safe to run anytime):
  ```bash
  pytest
  ```
