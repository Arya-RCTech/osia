"""Unit tests for backend/secrets_vault.py and backend/app_settings.py."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app_settings import AppSettingsStore
from secrets_vault import SecretsVault, mask_secret


def test_mask_secret_formats_safely():
    assert mask_secret("") == ""
    assert mask_secret("abc") == "••••"
    assert mask_secret("12345678") == "••••78"
    assert mask_secret("AIzaSyD-1234567890-9xQp") == "AIza••••9xQp"


def test_vault_roundtrip_and_zero_plaintext_on_disk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    vault_file = tmp_path / "secrets.vault"

    v1 = SecretsVault(vault_path=vault_file)
    assert v1.get_secret("GEMINI_API_KEY") is None

    secret_val = "AIzaSyTestSecretKey_9876543210_ZXYW"
    status = v1.set_secret("GEMINI_API_KEY", secret_val)
    assert status["is_set"] is True
    assert status["masked_preview"] == "AIza••••ZXYW"
    assert vault_file.exists()

    # Raw disk file must NEVER contain the plaintext secret
    raw_disk = vault_file.read_text(encoding="utf-8")
    assert secret_val not in raw_disk
    assert "AIzaSy" not in raw_disk
    envelope = json.loads(raw_disk)
    assert envelope["version"] == 1
    assert "ciphertext" in envelope and "nonce" in envelope

    # Re-open from disk in a brand-new instance and verify decryption
    v2 = SecretsVault(vault_path=vault_file)
    assert v2.get_secret("GEMINI_API_KEY") == secret_val

    # list_status must never expose raw values
    listing = v2.list_status()
    assert "keys" in listing
    listed_gemini = next(k for k in listing["keys"] if k["key_id"] == "GEMINI_API_KEY")
    assert listed_gemini["is_set"] is True
    assert listed_gemini["source"] == "vault"
    assert listed_gemini["masked_preview"] == "AIza••••ZXYW"
    assert secret_val not in json.dumps(listing)

    # Delete and verify removal persists
    assert v2.delete_secret("GEMINI_API_KEY") is True
    v3 = SecretsVault(vault_path=vault_file)
    assert v3.get_secret("GEMINI_API_KEY") is None


def test_vault_rejects_unknown_key_and_empty_value(tmp_path: Path):
    v = SecretsVault(vault_path=tmp_path / "secrets.vault")
    with pytest.raises(ValueError):
        v.set_secret("UNKNOWN_KEY", "abc")
    with pytest.raises(ValueError):
        v.set_secret("GEMINI_API_KEY", "   ")


def test_vault_clear_all(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    vault_file = tmp_path / "secrets.vault"
    v = SecretsVault(vault_path=vault_file)
    v.set_secret("GEMINI_API_KEY", "AIza1234567890")
    v.set_secret("GROQ_API_KEY", "gsk_1234567890")
    v.clear_all()

    v2 = SecretsVault(vault_path=vault_file)
    assert v2.get_secret("GEMINI_API_KEY") is None
    assert v2.get_secret("GROQ_API_KEY") is None


def test_app_settings_persistence_and_validation(tmp_path: Path):
    settings_file = tmp_path / "settings.json"
    profile_file = tmp_path / "user_profile.json"
    store = AppSettingsStore(settings_path=settings_file, profile_path=profile_file)

    updated = store.update({
        "ocr_engine": "docling",
        "reranker_idle_unload_s": 240,
        "ui_zoom_scale": 1.15,
        "privacy_mode_default": False,
    })
    assert updated["ocr_engine"] == "docling"
    assert updated["reranker_idle_unload_s"] == 240
    assert updated["ui_zoom_scale"] == 1.15
    assert updated["privacy_mode_default"] is False

    # Reload from disk
    store2 = AppSettingsStore(settings_path=settings_file, profile_path=profile_file)
    assert store2.get("ocr_engine") == "docling"
    assert store2.get("ui_zoom_scale") == 1.15

    # Invalid value rejected
    with pytest.raises(ValueError):
        store2.update({"ocr_engine": "invalid_engine"})

    # Profile roundtrip
    store2.update_user_profile({"name": "Arya", "role": "Engineer"})
    assert store2.get_user_profile() == {"name": "Arya", "role": "Engineer"}
