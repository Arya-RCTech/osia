# model_registry.py — Single source of truth loader for models.json
# Part of Osia Build 2.0
#
# Usage:
#   from model_registry import registry
#
#   registry.default_chat_model()       -> "gemma-4-31b-it"
#   registry.default_cheap_model()      -> "llama-3.3-70b-versatile"
#   registry.provider_for("gemma-4-31b-it")  -> "google"
#   registry.get_api_key("groq")        -> value of GROQ_API_KEY from .env
#   registry.max_output_tokens("gemma-4-31b-it")  -> 4500
#   registry.rag_budget("gemma-4-31b-it")          -> 4000
#   registry.all_models()               -> {id: config_dict, ...}
#   registry.for_api()                  -> list of {id, display_name, provider}

import json
import os
from pathlib import Path


_MODELS_FILE = Path(__file__).parent / "models.json"


class ModelRegistry:
    """
    Loads models.json once at import time and exposes typed helpers.

    Reload at runtime by calling registry.reload() — useful if you hot-swap
    models.json without restarting the server (dev workflow).
    """

    _MODEL_ALIASES = {
        "OnDuty": "gemma-4-12b-qat",
    }

    def __init__(self, path: Path = _MODELS_FILE):
        self._path = path
        self._data: dict = {}
        self.reload()

    def resolve_model_id(self, model_id: str) -> str:
        """Resolve legacy model aliases (e.g. 'OnDuty') to canonical models.json IDs."""
        return self._MODEL_ALIASES.get(model_id, model_id)

    # -------------------------------------------------------------------------
    # Loader
    # -------------------------------------------------------------------------
    def reload(self) -> None:
        """Re-read models.json from disk."""
        try:
            with open(self._path, encoding="utf-8") as f:
                self._data = json.load(f)
            print(f"✅ ModelRegistry: loaded {len(self._data.get('models', {}))} models from {self._path.name}")
        except FileNotFoundError:
            print(f"⚠️  ModelRegistry: {self._path} not found — using empty config")
            self._data = {"defaults": {}, "providers": {}, "models": {}}
        except json.JSONDecodeError as e:
            print(f"❌ ModelRegistry: JSON parse error in {self._path}: {e}")
            self._data = {"defaults": {}, "providers": {}, "models": {}}

    # -------------------------------------------------------------------------
    # Defaults
    # -------------------------------------------------------------------------
    def default_chat_model(self) -> str:
        return self._data.get("defaults", {}).get("chat_model", "")

    def default_cheap_model(self) -> str:
        return self._data.get("defaults", {}).get("cheap_model", "")

    # -------------------------------------------------------------------------
    # Per-model helpers
    # -------------------------------------------------------------------------
    def get(self, model_id: str) -> dict:
        """Return the full config dict for a model, or {} if not found."""
        canonical_id = self.resolve_model_id(model_id)
        return self._data.get("models", {}).get(canonical_id, {})

    def provider_for(self, model_id: str) -> str:
        """Return the provider name ('groq' or 'google') for a model."""
        return self.get(model_id).get("provider", "groq")

    def max_output_tokens(self, model_id: str) -> int:
        return self.get(model_id).get("max_output_tokens", 2048)

    def rag_budget(self, model_id: str) -> int:
        return self.get(model_id).get("rag_budget_tokens", 2000)

    def max_context_tokens(self, model_id: str) -> int:
        return self.get(model_id).get("max_context_tokens", 7000)

    def supports_thinking(self, model_id: str) -> bool:
        return self.get(model_id).get("supports_thinking", False)

    def is_multimodal(self, model_id: str) -> bool:
        cfg = self.get(model_id)
        if not cfg.get("multimodal", False):
            return False
        if cfg.get("provider") in ("koboldcpp", "llama_server"):
            mmproj = cfg.get("mmproj_filename")
            if not mmproj:
                return False
            try:
                from llama_server_manager import resolve_models_dir
                return (resolve_models_dir() / str(mmproj)).is_file()
            except Exception:
                return bool(mmproj)
        return True

    def is_routable(self, model_id: str) -> bool:
        return self.get(model_id).get("routable", False)

    def attachment_max_tokens(self, model_id: str) -> int:
        return self.get(model_id).get("attachment_max_tokens", 2000)

    def rpm_limit(self, model_id: str) -> int:
        return self.get(model_id).get("rpm_limit", 30)

    def rpd_limit(self, model_id: str) -> int:
        return self.get(model_id).get("rpd_limit", 1000)

    def tpm_limit(self, model_id: str) -> int:
        return self.get(model_id).get("tpm_limit", 100000)

    def tpd_limit(self, model_id: str) -> int:
        return self.get(model_id).get("tpd_limit", 5000000)

    def get_port(self, model_id: str) -> int | None:
        return self.get(model_id).get("port")

    def get_gguf_filename(self, model_id: str) -> str | None:
        return self.get(model_id).get("gguf_filename")

    def get_gpulayers(self, model_id: str) -> int | None:
        return self.get(model_id).get("gpulayers")

    # -------------------------------------------------------------------------
    # API key resolution (reads env vars named in providers block)
    # -------------------------------------------------------------------------
    def get_api_key(self, provider: str) -> str | None:
        """
        Look up the API key for a provider from the encrypted local secrets vault
        (falling back to environment variables for dev/CI overrides).

        Example models.json entry:
            "providers": { "groq": { "api_key_env": "GROQ_API_KEY" } }
        """
        env_var = (
            self._data.get("providers", {})
            .get(provider, {})
            .get("api_key_env")
        )
        if not env_var:
            return None
        try:
            from secrets_vault import vault
            val = vault.get_secret(env_var)
            if val:
                return val
        except Exception:
            pass
        return os.getenv(env_var)

    def get_api_key_for_model(self, model_id: str) -> str | None:
        """Shortcut: resolve the API key for whichever provider owns model_id."""
        provider = self.provider_for(model_id)
        return self.get_api_key(provider)

    # -------------------------------------------------------------------------
    # Bulk accessors
    # -------------------------------------------------------------------------
    def all_models(self) -> dict:
        """Return the full {model_id: config} dict."""
        return self._data.get("models", {})

    def routable_models(self) -> dict:
        """Return only models marked as routable for auto-routing."""
        return {mid: cfg for mid, cfg in self.all_models().items() if cfg.get("routable", False)}

    def model_groups(self) -> dict:
        """Return model_groups config (e.g. gemma_cloud, gemini_flash, summariser)."""
        return self._data.get("model_groups", {})

    def get_group_for_model(self, model_id: str) -> tuple[str | None, list[str]]:
        """Find which group a model belongs to and return (group_name, group_members)."""
        for group_name, members in self.model_groups().items():
            if model_id in members:
                return group_name, members
        return None, [model_id]

    def resolve_models_dir(self) -> Path:
        """Resolve the local GGUF models directory (OSIA_MODELS_DIR > settings.json > llm_models/)."""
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

        project_root = self._path.resolve().parent.parent
        for cand in (
            project_root / "llm_models",
            project_root.parent / "llm_models",
            project_root / "koboldcpp",
            project_root.parent / "koboldcpp",
        ):
            if cand.exists():
                return cand
        return project_root / "llm_models"

    def is_local_model_available(
        self,
        model_id: str,
        cfg: dict | None = None,
        models_dir: Path | None = None,
    ) -> bool:
        """Return True if a model is cloud-backed or its local GGUF file exists on disk."""
        model_cfg = cfg if cfg is not None else self.get(model_id)
        if not model_cfg:
            return False
        if model_cfg.get("provider") not in ("llama_server", "koboldcpp"):
            return True
        gguf = str(model_cfg.get("gguf_filename") or "").strip()
        if not gguf:
            return False
        target_dir = models_dir if models_dir is not None else self.resolve_models_dir()
        return (target_dir / gguf).is_file()

    def for_api(
        self,
        include_missing_local: bool = False,
        models_dir: Path | None = None,
    ) -> list[dict]:
        """
        Return a JSON-serialisable list suitable for the /api/v1/models endpoint.
        Order: Auto -> Gemma 4 12B (QAT) -> Gemini 3.8 Flash -> Qwen 3.8 local -> Gemma -> Qwen cloud -> Nvidia.
        Internal models (Embedder, summariser, gpt-oss) are hidden.
        By default (include_missing_local=False), local llama_server/koboldcpp models whose
        GGUF file is not present on disk are omitted so the UI dropdown never lists broken entries.
        """
        models_dict = self.all_models()
        hidden = {"Embedder", "Unlimited-OCR", "gemini-3.5-flash-lite", "openai/gpt-oss-120b"}
        resolved_dir = models_dir if models_dir is not None else self.resolve_models_dir()

        # Auto entry first
        result = [{
            "id": "auto",
            "display_name": "Auto",
            "provider": "auto",
            "supports_thinking": True,
            "multimodal": True,
            "max_context_tokens": 32768,
            "is_default": True,
        }]

        # Explicit ordering: gemma-4-12b-qat, Ternary-Bonsai-2.5, Qwen4-35B-A3B, Gemini 3.8 Flash, Qwen local, Gemma, Qwen cloud, Nvidia
        ordered_ids = [
            "gemma-4-12b-qat",
            "Ternary-Bonsai-2.5",
            "Qwen4-35B-A3B",
            "Qwen3.5-9B",
            "gemini-3.8-flash",
            "Qwen3.8-27B-IQ3",
            "Qwen3.8-27B-Q2",
            "gemma-4-31b-it",
            "gemma-4-26b-a4b-it",
            "qwen/qwen3.8-27b",
            "Qwen3.5-4B",
            "nvidia/nemotron-3-super-120b-a12b",
            "moonshotai/kimi-k3",
            "deepseek-ai/deepseek-v4-pro-0813",
        ]

        for model_id in ordered_ids:
            if model_id in hidden or model_id not in models_dict:
                continue
            cfg = models_dict[model_id]
            if not include_missing_local and not self.is_local_model_available(model_id, cfg, resolved_dir):
                continue
            result.append({
                "id": model_id,
                "display_name": cfg.get("display_name", model_id),
                "provider": cfg.get("provider", "groq"),
                "supports_thinking": cfg.get("supports_thinking", False),
                "multimodal": cfg.get("multimodal", False),
                "max_context_tokens": int(cfg.get("max_context_tokens", 32768)),
                "is_default": False,
            })

        # Any remaining models not in ordered_ids (future-proofing)
        for model_id, cfg in models_dict.items():
            if model_id in hidden or model_id in ordered_ids:
                continue
            if not include_missing_local and not self.is_local_model_available(model_id, cfg, resolved_dir):
                continue
            result.append({
                "id": model_id,
                "display_name": cfg.get("display_name", model_id),
                "provider": cfg.get("provider", "groq"),
                "supports_thinking": cfg.get("supports_thinking", False),
                "multimodal": cfg.get("multimodal", False),
                "max_context_tokens": int(cfg.get("max_context_tokens", 32768)),
                "is_default": False,
            })

        return result


# ---------------------------------------------------------------------------
# Module-level singleton — import this everywhere
# ---------------------------------------------------------------------------
registry = ModelRegistry()
