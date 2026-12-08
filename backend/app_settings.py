"""
Non-secret application settings & user_profile.json store for Project OSIA.

Persists user preferences to `database/settings.json` and exposes typed helpers
for reading/updating both app settings and `user_profile.json`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import threading
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_SETTINGS_PATH = _PROJECT_ROOT / "database" / "settings.json"
_DEFAULT_PROFILE_PATH = _PROJECT_ROOT / "user_profile.json"

DEFAULT_SETTINGS: dict[str, Any] = {
    "models_dir": "",
    "default_local_model": "gemma-4-12b-qat",
    "ocr_engine": "rapidocr",  # "rapidocr" | "unlimited_ocr" | "docling"
    "ocr_device": "gpu",  # "gpu" | "cpu"
    "auto_reload_chat_after_ocr": True,
    "low_ram_mode": "auto",  # "auto" | "on" | "off"
    "reranker_idle_unload_s": 120 if sys.platform == "win32" else 600,
    "slot_cache_max_gb": 5.0,
    "privacy_mode_default": True,
    "default_thinking_enabled": False,
    "ui_zoom_scale": 1.0,
}

_ALLOWED_OCR_ENGINES = {"rapidocr", "unlimited_ocr", "docling"}
_ALLOWED_OCR_DEVICES = {"gpu", "cpu"}
_ALLOWED_LOW_RAM_MODES = {"auto", "on", "off"}


class AppSettingsStore:
    """Thread-safe JSON store for non-secret OSIA settings."""

    def __init__(
        self,
        settings_path: Path | None = None,
        profile_path: Path | None = None,
    ):
        self._path = Path(settings_path) if settings_path is not None else _DEFAULT_SETTINGS_PATH
        self._profile_path = (
            Path(profile_path) if profile_path is not None else _DEFAULT_PROFILE_PATH
        )
        self._lock = threading.RLock()
        self._settings: dict[str, Any] = dict(DEFAULT_SETTINGS)
        self._load()

    def _load(self) -> None:
        with self._lock:
            merged = dict(DEFAULT_SETTINGS)
            if self._path.exists():
                try:
                    raw = json.loads(self._path.read_text(encoding="utf-8"))
                    if isinstance(raw, dict):
                        for key in DEFAULT_SETTINGS:
                            if key in raw:
                                merged[key] = raw[key]
                except Exception as e:
                    print(f"⚠️ AppSettingsStore: failed to read {self._path.name}: {e}")
            self._settings = merged
            self._apply_runtime_env()

    def _persist(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self._settings, indent=2), encoding="utf-8")
        os.replace(tmp, self._path)

    def _apply_runtime_env(self) -> None:
        """Apply relevant settings to process environment for backend modules."""
        models_dir = str(self._settings.get("models_dir") or "").strip()
        if models_dir:
            os.environ["OSIA_MODELS_DIR"] = models_dir
        low_ram = str(self._settings.get("low_ram_mode") or "auto")
        if low_ram == "on":
            os.environ["OSIA_LOW_RAM"] = "1"
        elif low_ram == "off":
            os.environ["OSIA_LOW_RAM"] = "0"
        else:
            os.environ.pop("OSIA_LOW_RAM", None)

    def get_all(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._settings)

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            return self._settings.get(key, default)

    def update(self, patch: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            for key, value in patch.items():
                if key not in DEFAULT_SETTINGS:
                    continue
                if key == "ocr_engine" and value not in _ALLOWED_OCR_ENGINES:
                    raise ValueError(f"Invalid ocr_engine: {value}")
                if key == "ocr_device" and value not in _ALLOWED_OCR_DEVICES:
                    raise ValueError(f"Invalid ocr_device: {value}")
                if key == "low_ram_mode" and value not in _ALLOWED_LOW_RAM_MODES:
                    raise ValueError(f"Invalid low_ram_mode: {value}")
                if key == "reranker_idle_unload_s":
                    value = max(30, min(1800, int(value)))
                if key == "slot_cache_max_gb":
                    value = round(max(0.5, min(12.0, float(value))), 1)
                if key == "ui_zoom_scale":
                    value = round(max(0.8, min(1.4, float(value))), 2)
                if key in ("auto_reload_chat_after_ocr", "privacy_mode_default", "default_thinking_enabled"):
                    value = bool(value)
                if key in ("models_dir", "default_local_model"):
                    value = str(value).strip()
                self._settings[key] = value
            self._persist()
            self._apply_runtime_env()
            return dict(self._settings)

    # ------------------------------------------------------------------
    # user_profile.json helpers
    # ------------------------------------------------------------------
    def get_user_profile(self) -> dict[str, Any]:
        with self._lock:
            if not self._profile_path.exists():
                return {}
            try:
                data = json.loads(self._profile_path.read_text(encoding="utf-8"))
                return data if isinstance(data, dict) else {}
            except Exception:
                return {}

    def update_user_profile(self, profile: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            tmp = self._profile_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(profile, indent=2, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, self._profile_path)
            return dict(profile)


# Module-level singleton
app_settings = AppSettingsStore()
