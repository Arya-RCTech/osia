# OSIA Setup Guide

This guide walks through setting up **OSIA (On-device Sovereign Intent Agent)** on Linux.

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
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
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

## 3. Local Models & KoboldCpp

OSIA manages KoboldCpp processes automatically — **do not launch KoboldCpp manually**, or you will hit port conflicts.

1. Download the KoboldCpp binary (e.g. `koboldcpp-linux-x64-nocuda` for AMD/Intel Vulkan, or the CUDA build for NVIDIA) and place it in `koboldcpp/`.
2. Place your `.gguf` model weights in `koboldcpp/`:
   - **Local Chat LLM:** e.g. `gemma-4-12B-QAT-Q4_K_XL.gguf` (plus optional `mmproj-F16.gguf` for vision and `mtp-gemma-4-Q8_0.gguf` for speculative decoding)
   - **Local Embedder:** `harrier-oss-v1-0.6b.Q8_0.gguf` (`microsoft/harrier-oss-v1-0.6b`, loaded in-process via `llama-cpp-python`)
   - The prefix-stable Jinja templates (`koboldcpp/*.jinja`) are already included in this repo.
3. Verify filenames, ports, and GPU flags in `backend/models.json` and `backend/kobold_manager.py`.
   - Default GPU backend is **Vulkan** (`--usevulkan`). On NVIDIA, you can switch to `--usecublas` in `backend/kobold_manager.py`.
   - **Gemma 4 KV-cache note:** avoid `q4_0` KV quantization; `q8_0` (`--quantkv q8_0`) is stable.

---

## 4. Flutter Desktop UI

From `flutter_ui/`:

```bash
cd flutter_ui
flutter pub get
flutter build linux --release
```

Copy the release bundle to `release/` (optional, used by `launch_osia.sh`):

```bash
mkdir -p ../release
cp -a build/linux/x64/release/bundle/. ../release/
```

Then launch the full stack (backend + Flutter UI + clean shutdown trap) from the repo root:

```bash
./launch_osia.sh
```

Or during development, run `flutter run -d linux` from `flutter_ui/`.

---

## 5. Personalization & Tests

- Edit `user_profile.json` with your preferences/context for consistent personalization.
- Run the test suite (uses isolated temporary databases — safe to run anytime):
  ```bash
  pytest
  ```
