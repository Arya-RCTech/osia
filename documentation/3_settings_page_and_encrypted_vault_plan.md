# OSIA Settings Page & Encrypted Secrets Vault Plan

> **Goal:** Replace plaintext `.env` files with a **zero-`.env`, UI-driven Settings Page** backed by an **OS-native encrypted local secrets vault**, with live hot-reloading of provider clients, local model/hardware configuration, and onboarding readiness across **Windows** and **Linux**.

---

## 1. Secrets & Configuration Inventory

All secrets currently read via `os.getenv(...)` / `registry.get_api_key(...)`:

| Key ID | Purpose | Consumer(s) | Required? |
|---|---|---|---|
| `GEMINI_API_KEY` | Google Gemini / Gemma Cloud models (`gemma-4-31b-it`, `gemini-3.8-flash`, `gemini-3.5-flash-lite`) | `model_registry.py`, `llm_transport.py` | Optional (cloud fallback) |
| `GROQ_API_KEY` | Groq Cloud models | `model_registry.py`, `llm_transport.py` | Optional (cloud fallback) |
| `NVIDIA_API_KEY` | NVIDIA NIM models (`nemotron-3-super`, `kimi-k3`, `deepseek-v4-pro`) | `model_registry.py`, `llm_transport.py` | Optional (cloud fallback) |
| `TAVILY_API_KEY` | Web search tool (`web_search`) | `tools/web_ops.py` | Optional |
| `LLAMA_CLOUD_API_KEY` | Tier 3 Cloud PDF fallback (only when Privacy Mode is OFF) | `backend/document_engine.py` | Optional |
| `HF_TOKEN` | Faster/authenticated HuggingFace tokenizer & model downloads | `backend/api.py`, `dispatch_manager.py`, `onnx_reranker.py` | Optional |

Non-secret user settings (stored in plaintext JSON `database/settings.json` or SQLite `app_settings` table):
- **Models & Hardware:** `models_dir` (`OSIA_MODELS_DIR`), `default_local_model`, `ocr_device` (`gpu` default / `cpu`), `low_ram_mode` (`auto` / `on` / `off`), `reranker_idle_unload_s`, active GPU layer overrides.
- **Privacy & Documents:** `privacy_mode_default` (`true` by default), `auto_ocr_scanned_pdfs` (`true`), `auto_reload_chat_after_ocr` (`true`).
- **UI & Personalization:** `ui_zoom_scale` (persisting `OsiaZoom.scale`), `default_thinking_enabled`, `user_profile` editor (syncs with `user_profile.json`).

---

## 2. Encrypted Vault Architecture (Zero `.env` Files)

### Storage Design: `backend/secrets_vault.py`
Never write plaintext API keys to `.env`, `models.json`, logs, or SQLite columns. Store ciphertext in a single local file `database/secrets.vault` (JSON envelope) encrypted with **AES-256-GCM** (via `cryptography` `AESGCM` / `Fernet`), using a **32-byte Master Key** protected by the OS:

1. **Windows (Primary — zero extra dependencies):**
   - Use Win32 **DPAPI** (`crypt32.dll` `CryptProtectData` / `CryptUnprotectData` via `ctypes`, `CRYPTPROTECT_LOCAL_MACHINE = 0` so it is bound to the current Windows user account).
   - Either protect the 32-byte AES master key with DPAPI (stored as `dpapi_master_key_b64` in `database/secrets.vault`) or protect the entire JSON payload directly with DPAPI.
   - **Zero external daemons, zero passwords to remember**, survives reboots, unreadable by other OS users or if `secrets.vault` is copied to another machine.
2. **Linux (Primary — Secret Service / GNOME Keyring / KWallet):**
   - Use `keyring` (`SecretStorage` / D-Bus Secret Service) to store/retrieve the 32-byte AES master key under service `"osia-desktop"`, account `"vault-master-key"`.
   - **Headless / Minimal Linux Fallback:** If no desktop keyring daemon is running, derive a machine+user bound key (Argon2id/PBKDF2 over `/etc/machine-id` + UID + random salt stored in `0600` file `~/.config/osia/vault.key`) and surface a clear `"Keyring unavailable — using file-locked key (0600)"` badge in Settings.
3. **File Permissions & Safety:**
   - `secrets.vault` created with owner-only permissions (`0600` on POSIX, current-user ACL on Windows).
   - Never returned in plaintext over HTTP — `GET /api/v1/settings/secrets` returns **only** `{key_id: {is_set: bool, masked_preview: "AIza...9xQp", updated_at: iso}}`.
   - Values are only sent **write-only** from Flutter UI → localhost `POST /api/v1/settings/secrets` (bound strictly to `127.0.0.1`).

---

## 3. Backend Integration & Live Hot-Reload

1. **Unified Secret Lookup (`backend/secrets_vault.py`):**
   - `secrets_vault.get_secret(key_id)` checks:
     1. In-memory decrypted vault cache (loaded at FastAPI startup)
     2. Fallback to `os.environ.get(key_id)` *only* for developer/CI overrides (never requires a `.env` file).
   - Update `model_registry.get_api_key(provider)`, `document_engine.py` (`LLAMA_CLOUD_API_KEY`), `tools/web_ops.py` (`TAVILY_API_KEY`), and `api.py` (`HF_TOKEN` injection into `os.environ` at runtime) to read from `secrets_vault`.
2. **Hot-Reload Without Restart:**
   - Add `LLMTransport.reload_clients()` so saving/deleting a key in the Settings UI immediately re-initializes `groq_client`, `google_client` (`genai.Client`), and `nvidia` OpenAI client without restarting `api.py` or unloading local KoboldCpp models.
3. **API Endpoints (`backend/api.py`):**
   - `GET /api/v1/settings` — returns non-secret app settings + system capabilities (`detect_system_capabilities()`).
   - `PATCH /api/v1/settings` — persists non-secret settings to `database/settings.json` and applies live toggles.
   - `GET /api/v1/settings/secrets` — returns masked status (`is_set`, `masked_preview`, `storage_backend: "windows_dpapi" | "linux_keyring"`) for each key ID. **Never returns raw secrets.**
   - `PUT /api/v1/settings/secrets/{key_id}` — encrypts & saves a single key, calls `transport.reload_clients()`.
   - `DELETE /api/v1/settings/secrets/{key_id}` — removes key from vault and clears the in-memory client.
   - `POST /api/v1/settings/secrets/{key_id}/test` — lightweight live validation ping (e.g., `models.list()` for Gemini/Groq/NVIDIA, ping for Tavily/LlamaCloud) returning `{ok, latency_ms, error}`.

---

## 4. Flutter Desktop Settings UI (`flutter_ui/`)

### Navigation & Layout
- Add a clean gear icon button in the left sidebar footer (`chat_screen.dart`) opening a dedicated **Settings Screen** (or modal overlay matching `OsiaColors` dark theme) with a left category rail:
  1. **API Keys & Vault**
     - Displays vault security badge (e.g., `🔒 Encrypted via Windows DPAPI` / `🔒 Encrypted via Linux Keyring`).
     - Cards for **Google Gemini**, **Groq**, **NVIDIA NIM**, **Tavily Web Search**, **LlamaCloud OCR**, and **HuggingFace Token**:
       - Masked status indicator (`Configured ••••9xQp` vs `Not set`).
       - Obscured password input + eye toggle, **Save**, **Test Connection** (spinner → green check / error message), and **Remove** buttons.
       - Optional "Clear All Keys" danger button with confirmation dialog.
  2. **Local Models & Hardware**
     - Live hardware banner from `GET /api/v1/system/capabilities` (CPU, RAM, GPU vendor & VRAM, KoboldCpp binary detected).
     - Models directory picker (`koboldcpp/` path), status badges for installed GGUFs (`Gemma 4 12B`, `Harrier 0.6B`, `Unlimited-OCR v1 Q5_K_M`), and future hook for one-click GGUF downloads (onboarding/installer integration).
     - OCR toggle: **GPU VRAM Handoff (Recommended)** vs CPU fallback, plus **Auto-reload chat model after OCR**.
  3. **Privacy & Memory**
     - Default Privacy Mode toggle (blocks all cloud LLM & LlamaCloud calls when ON).
     - Reranker idle unload timeout slider (`60s`–`600s`).
  4. **Profile & Appearance**
     - Interactive `user_profile.json` editor + UI text zoom slider (`OsiaZoom.scale`).

---

## 5. Phased Implementation Order (When Ready)

1. **Step 1 (Backend Vault):** Implement `backend/secrets_vault.py` (Win32 DPAPI + Linux `keyring`/AES-256-GCM) with unit tests verifying round-trip encryption, masking, deletion, and zero plaintext on disk.
2. **Step 2 (Backend Wiring & Endpoints):** Wire `secrets_vault` into `model_registry.py`, `llm_transport.py` (`reload_clients()`), `document_engine.py`, `tools/web_ops.py`, and add `/api/v1/settings*` endpoints in `backend/api.py`.
3. **Step 3 (Flutter Settings UI):** Create `flutter_ui/lib/services/settings_service.dart` and `flutter_ui/lib/screens/settings_screen.dart`, wire sidebar gear button, and verify live save + test-connection + hot-reload.
4. **Step 4 (Verification):** Run `pyrefly check`, `pytest`, and `flutter analyze`.
