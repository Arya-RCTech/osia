# Local Models Directory (`llm_models/`)

Place your local `.gguf` model weights (chat LLMs, optional `mmproj` vision projectors, optional `mtp` draft heads, and the local embedding model) in this directory.

> **Keep the `.jinja` files intact:** `gemma4_prefix_stable.jinja` and `bonsai_prefix_stable.jinja` are OSIA's prefix-stable chat templates for near-100% KV-cache reuse across multi-turn tool calls.

> **Auto-hide guard:** Any local model configured in `backend/models.json` whose `.gguf` file is missing from this directory is automatically hidden from the UI model dropdown.

---

## 1. Required: Local Embedding Model (CPU, ~0.64 GB RAM, 0 VRAM)

OSIA uses **Microsoft Harrier-OSS-v1-0.6B (`Q8_0`)** for 4-domain persistent memory and document RAG:

- **Filename expected by `backend/models.json`:** `harrier-oss-v1-0.6b.Q8_0.gguf`
- **Upstream model card:** [microsoft/harrier-oss-v1-0.6b](https://huggingface.co/microsoft/harrier-oss-v1-0.6b)
- **GGUF downloads:**
  - [mradermacher/harrier-oss-v1-0.6b-GGUF](https://huggingface.co/mradermacher/harrier-oss-v1-0.6b-GGUF) (grab `harrier-oss-v1-0.6b.Q8_0.gguf`)
  - [SuperPauly/harrier-oss-v1-0.6b-gguf](https://huggingface.co/SuperPauly/harrier-oss-v1-0.6b-gguf) (alternative mirror with `Q8_0` / `Q5_K_M`)

---

## 2. Local Chat Models (Pick for Your VRAM)

### 6–8 GB VRAM (e.g. NVIDIA RTX 4050 / RX 6600)
Recommended: **Qwen 3.5 (4B or 9B)** at `Q4_K_M` / `Q4_K_XL` (runs smoothly with `bonsai_prefix_stable.jinja` or standard `--jinja` and `-ctk q8_0 -ctv q8_0`):
- **Qwen 3.5 GGUFs:** [Search Qwen3.5 GGUF on Hugging Face](https://huggingface.co/models?search=Qwen3.5+GGUF) *(placeholder — add your chosen `.gguf` filename to `backend/models.json`)*

### 12 GB+ VRAM (e.g. AMD RX 6700 XT / RTX 3060 / 4070)
Pre-configured in `backend/models.json`:

| Model | Expected Filename(s) | Download / Source |
| :--- | :--- | :--- |
| **Gemma 4 12B QAT** *(default)* | `gemma-4-12B-QAT-Q4_K_XL.gguf`<br>`mmproj-F16.gguf` *(vision)*<br>`mtp-gemma-4-Q8_0.gguf` *(optional MTP)* | [Search Gemma 4 12B QAT GGUF on Hugging Face](https://huggingface.co/models?search=gemma-4-12b-qat+gguf) |
| **Ternary-Bonsai-2.5 27B** | `Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf`<br>`Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf` *(vision)* | [Search Ternary-Bonsai-2.5 GGUF on Hugging Face](https://huggingface.co/models?search=Ternary-Bonsai-2.5+GGUF) |

---

## 3. Optional: Local Scanned-PDF OCR

By default, OSIA uses **`rapidocr-onnxruntime`** on CPU (0 VRAM, installed automatically via `requirements.txt`). You only need these GGUFs if you switch Settings → OCR Engine to **Unlimited-OCR**:

- `Unlimited-OCR-Q5_K_M.gguf` + `mmproj-Unlimited-OCR-F16.gguf` — [Search Unlimited-OCR GGUF on Hugging Face](https://huggingface.co/models?search=Unlimited-OCR+GGUF)

---

## 4. `llama-server` Binary Location

Place your platform's `llama-server` binary (do **not** run it manually — OSIA manages lifecycle & ports):
- **NVIDIA CUDA / Vulkan:** `../llama_server/llama-server.exe` — [`ggml-org/llama.cpp` Releases](https://github.com/ggml-org/llama.cpp/releases)
- **AMD ROCm (Windows):** `../llama_rocm/llama-server.exe` — [`lemonade-sdk/llamacpp-rocm` Releases](https://github.com/lemonade-sdk/llamacpp-rocm/releases)

See [`../SETUP.md`](../SETUP.md) for full setup and onboarding instructions.
