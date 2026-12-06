"""
Encrypted local secrets vault for Project OSIA (Zero-.env architecture).

Stores API keys as an AES-256-GCM encrypted JSON envelope in
`database/secrets.vault`. The 32-byte AES master key is protected by the host
OS:
  - Windows: Win32 DPAPI (`crypt32.dll` CryptProtectData / CryptUnprotectData,
    bound to the current Windows user account — zero external dependencies).
  - Linux: Desktop Secret Service via `keyring` (GNOME Keyring / KWallet), with
    a machine+user-bound `0600` fallback file when headless.
"""

from __future__ import annotations

import base64
import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import secrets
import sys
import threading
from typing import Any

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_VAULT_PATH = _PROJECT_ROOT / "database" / "secrets.vault"

SECRET_KEY_SPECS: list[dict[str, str]] = [
    {
        "key_id": "GEMINI_API_KEY",
        "label": "Google Gemini",
        "category": "Cloud LLMs",
        "description": "Gemini & Gemma Cloud models",
        "placeholder": "AIza...",
    },
    {
        "key_id": "GROQ_API_KEY",
        "label": "Groq",
        "category": "Cloud LLMs",
        "description": "Fast cloud inference via Groq",
        "placeholder": "gsk_...",
    },
    {
        "key_id": "NVIDIA_API_KEY",
        "label": "NVIDIA NIM",
        "category": "Cloud LLMs",
        "description": "Nemotron, Kimi & DeepSeek via NIM",
        "placeholder": "nvapi-...",
    },
    {
        "key_id": "TAVILY_API_KEY",
        "label": "Tavily",
        "category": "Search & Tools",
        "description": "Primary web search provider",
        "placeholder": "tvly-...",
    },
    {
        "key_id": "LLAMA_CLOUD_API_KEY",
        "label": "LlamaCloud",
        "category": "Documents",
        "description": "Cloud PDF parser (when Privacy Mode is off)",
        "placeholder": "llx-...",
    },
    {
        "key_id": "HF_TOKEN",
        "label": "Hugging Face",
        "category": "Models",
        "description": "Authenticated tokenizer & GGUF downloads",
        "placeholder": "hf_...",
    },
]

ALLOWED_SECRET_KEYS: set[str] = {spec["key_id"] for spec in SECRET_KEY_SPECS}

_BACKEND_LABELS: dict[str, str] = {
    "windows_dpapi": "Windows DPAPI",
    "linux_keyring": "Linux Keyring",
    "linux_file_locked": "File-Locked (0600)",
    "file_locked": "File-Locked (0600)",
}


def mask_secret(value: str) -> str:
    """Return a non-reversible preview string like 'AIza••••9xQp'."""
    cleaned = value.strip()
    if not cleaned:
        return ""
    if len(cleaned) <= 8:
        return "••••" + cleaned[-2:] if len(cleaned) >= 4 else "••••"
    return f"{cleaned[:4]}••••{cleaned[-4:]}"


# ---------------------------------------------------------------------------
# Win32 DPAPI helpers (Windows only)
# ---------------------------------------------------------------------------
class _DATA_BLOB(ctypes.Structure):
    _fields_ = [
        ("cbData", wintypes.DWORD),
        ("pbData", ctypes.POINTER(ctypes.c_char)),
    ]


_CRYPTPROTECT_UI_FORBIDDEN = 0x01
_DPAPI_ENTROPY = b"osia-secrets-vault-v1"


def _make_blob(data: bytes) -> tuple[_DATA_BLOB, Any]:
    buf = ctypes.create_string_buffer(data, len(data))
    blob = _DATA_BLOB(len(data), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char)))
    return blob, buf


def _dpapi_protect(raw: bytes) -> bytes:
    crypt32 = ctypes.windll.crypt32  # type: ignore[attr-defined]
    kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]

    in_blob, _in_buf = _make_blob(raw)
    ent_blob, _ent_buf = _make_blob(_DPAPI_ENTROPY)
    out_blob = _DATA_BLOB()

    ok = crypt32.CryptProtectData(
        ctypes.byref(in_blob),
        "OSIA Vault Master Key",
        ctypes.byref(ent_blob),
        None,
        None,
        _CRYPTPROTECT_UI_FORBIDDEN,
        ctypes.byref(out_blob),
    )
    if not ok:
        raise OSError(f"CryptProtectData failed with Win32 error {ctypes.GetLastError()}")
    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        kernel32.LocalFree(out_blob.pbData)


def _dpapi_unprotect(protected: bytes) -> bytes:
    crypt32 = ctypes.windll.crypt32  # type: ignore[attr-defined]
    kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]

    in_blob, _in_buf = _make_blob(protected)
    ent_blob, _ent_buf = _make_blob(_DPAPI_ENTROPY)
    out_blob = _DATA_BLOB()

    ok = crypt32.CryptUnprotectData(
        ctypes.byref(in_blob),
        None,
        ctypes.byref(ent_blob),
        None,
        None,
        _CRYPTPROTECT_UI_FORBIDDEN,
        ctypes.byref(out_blob),
    )
    if not ok:
        raise OSError(f"CryptUnprotectData failed with Win32 error {ctypes.GetLastError()}")
    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        kernel32.LocalFree(out_blob.pbData)


# ---------------------------------------------------------------------------
# POSIX Keyring / File-Locked Master Key helpers
# ---------------------------------------------------------------------------
_KEYRING_SERVICE = "osia-desktop"
_KEYRING_ACCOUNT = "vault-master-key"


def _posix_machine_binding() -> bytes:
    parts: list[bytes] = [str(os.getuid() if hasattr(os, "getuid") else 0).encode("utf-8")]
    for candidate in ("/etc/machine-id", "/var/lib/dbus/machine-id"):
        p = Path(candidate)
        if p.exists():
            try:
                parts.append(p.read_text(encoding="utf-8").strip().encode("utf-8"))
                break
            except OSError:
                pass
    parts.append(b"osia-vault-v1")
    return b":".join(parts)


def _posix_fallback_key_path(vault_path: Path) -> Path:
    xdg = os.environ.get("XDG_CONFIG_HOME")
    if xdg:
        return Path(xdg) / "osia" / "vault.key"
    home_cfg = Path.home() / ".config" / "osia" / "vault.key"
    try:
        home_cfg.parent.mkdir(parents=True, exist_ok=True)
        return home_cfg
    except OSError:
        return vault_path.parent / ".vault.key"


def _chmod_owner_only(path: Path) -> None:
    if os.name == "posix":
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# SecretsVault
# ---------------------------------------------------------------------------
class SecretsVault:
    """Thread-safe encrypted local secrets store."""

    def __init__(self, vault_path: Path | None = None):
        self._vault_path = Path(vault_path) if vault_path is not None else _DEFAULT_VAULT_PATH
        self._lock = threading.RLock()
        self._entries: dict[str, dict[str, str]] = {}
        self._master_key: bytes | None = None
        self._wrapped_master_key_b64: str | None = None
        self._storage_backend: str = (
            "windows_dpapi" if sys.platform == "win32" else "linux_file_locked"
        )
        self._loaded = False
        self._load_from_disk()

    @property
    def vault_path(self) -> Path:
        return self._vault_path

    @property
    def storage_backend(self) -> str:
        return self._storage_backend

    @property
    def storage_label(self) -> str:
        return _BACKEND_LABELS.get(self._storage_backend, self._storage_backend)

    # ------------------------------------------------------------------
    # Master key management
    # ------------------------------------------------------------------
    def _ensure_master_key(self) -> bytes:
        if self._master_key is not None:
            return self._master_key

        if sys.platform == "win32":
            raw_key = secrets.token_bytes(32)
            wrapped = _dpapi_protect(raw_key)
            self._master_key = raw_key
            self._wrapped_master_key_b64 = base64.b64encode(wrapped).decode("ascii")
            self._storage_backend = "windows_dpapi"
            return raw_key

        # Linux / macOS: try OS keyring first
        try:
            import keyring  # type: ignore[import-not-found]

            existing = keyring.get_password(_KEYRING_SERVICE, _KEYRING_ACCOUNT)
            if existing:
                raw_key = base64.b64decode(existing.encode("ascii"))
                if len(raw_key) == 32:
                    self._master_key = raw_key
                    self._storage_backend = "linux_keyring"
                    return raw_key
            raw_key = secrets.token_bytes(32)
            keyring.set_password(
                _KEYRING_SERVICE,
                _KEYRING_ACCOUNT,
                base64.b64encode(raw_key).decode("ascii"),
            )
            self._master_key = raw_key
            self._storage_backend = "linux_keyring"
            return raw_key
        except Exception:
            pass

        # Headless POSIX fallback: 0600 key file derived with machine binding
        key_file = _posix_fallback_key_path(self._vault_path)
        key_file.parent.mkdir(parents=True, exist_ok=True)
        if key_file.exists():
            salt = base64.b64decode(key_file.read_text(encoding="utf-8").strip())
        else:
            salt = secrets.token_bytes(32)
            key_file.write_text(base64.b64encode(salt).decode("ascii"), encoding="utf-8")
            _chmod_owner_only(key_file)
        raw_key = hashlib.pbkdf2_hmac(
            "sha256",
            _posix_machine_binding(),
            salt,
            200_000,
            dklen=32,
        )
        self._master_key = raw_key
        self._storage_backend = (
            "linux_file_locked" if sys.platform.startswith("linux") else "file_locked"
        )
        return raw_key

    def _unwrap_master_key(self, envelope: dict[str, Any]) -> bytes:
        backend = str(envelope.get("backend", ""))
        if backend == "windows_dpapi" and sys.platform == "win32":
            wrapped_b64 = envelope.get("master_key_wrapped")
            if not isinstance(wrapped_b64, str) or not wrapped_b64:
                raise ValueError("Missing DPAPI-wrapped master key in secrets.vault")
            raw_key = _dpapi_unprotect(base64.b64decode(wrapped_b64.encode("ascii")))
            if len(raw_key) != 32:
                raise ValueError("Invalid decrypted master key length")
            self._master_key = raw_key
            self._wrapped_master_key_b64 = wrapped_b64
            self._storage_backend = "windows_dpapi"
            return raw_key

        if backend == "linux_keyring":
            import keyring  # type: ignore[import-not-found]

            stored = keyring.get_password(_KEYRING_SERVICE, _KEYRING_ACCOUNT)
            if not stored:
                raise ValueError("OS keyring master key not found")
            raw_key = base64.b64decode(stored.encode("ascii"))
            self._master_key = raw_key
            self._storage_backend = "linux_keyring"
            return raw_key

        # File-locked fallback
        key_file = _posix_fallback_key_path(self._vault_path)
        salt = base64.b64decode(key_file.read_text(encoding="utf-8").strip())
        raw_key = hashlib.pbkdf2_hmac(
            "sha256",
            _posix_machine_binding(),
            salt,
            200_000,
            dklen=32,
        )
        self._master_key = raw_key
        self._storage_backend = backend or "file_locked"
        return raw_key

    # ------------------------------------------------------------------
    # Disk I/O
    # ------------------------------------------------------------------
    def _load_from_disk(self) -> None:
        with self._lock:
            self._loaded = True
            if not self._vault_path.exists():
                self._entries = {}
                return
            try:
                envelope = json.loads(self._vault_path.read_text(encoding="utf-8"))
                key = self._unwrap_master_key(envelope)
                nonce = base64.b64decode(envelope["nonce"].encode("ascii"))
                ct = base64.b64decode(envelope["ciphertext"].encode("ascii"))
                plaintext = AESGCM(key).decrypt(nonce, ct, b"osia-secrets-vault-v1")
                payload = json.loads(plaintext.decode("utf-8"))
                entries = payload.get("secrets", {})
                if isinstance(entries, dict):
                    self._entries = {
                        str(k): {
                            "value": str(v.get("value", "")),
                            "updated_at": str(v.get("updated_at", "")),
                        }
                        for k, v in entries.items()
                        if isinstance(v, dict) and v.get("value")
                    }
                self._sync_runtime_env()
            except Exception as e:
                print(f"⚠️ SecretsVault: could not decrypt {self._vault_path.name}: {e}")
                self._entries = {}

    def _persist_to_disk(self) -> None:
        key = self._ensure_master_key()
        nonce = secrets.token_bytes(12)
        payload = json.dumps({"secrets": self._entries}, separators=(",", ":")).encode("utf-8")
        ct = AESGCM(key).encrypt(nonce, payload, b"osia-secrets-vault-v1")

        envelope: dict[str, Any] = {
            "version": 1,
            "backend": self._storage_backend,
            "nonce": base64.b64encode(nonce).decode("ascii"),
            "ciphertext": base64.b64encode(ct).decode("ascii"),
        }
        if self._wrapped_master_key_b64 is not None:
            envelope["master_key_wrapped"] = self._wrapped_master_key_b64

        self._vault_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self._vault_path.with_suffix(".vault.tmp")
        tmp_path.write_text(json.dumps(envelope, indent=2), encoding="utf-8")
        _chmod_owner_only(tmp_path)
        os.replace(tmp_path, self._vault_path)
        _chmod_owner_only(self._vault_path)

    def _sync_runtime_env(self) -> None:
        """Keep HF_TOKEN synced in process env for huggingface_hub libraries."""
        hf = self._entries.get("HF_TOKEN", {}).get("value")
        if hf:
            os.environ["HF_TOKEN"] = hf

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def get_secret(self, key_id: str) -> str | None:
        """Return decrypted secret from vault, falling back to os.environ."""
        with self._lock:
            entry = self._entries.get(key_id)
            if entry and entry.get("value"):
                return entry["value"]
        env_val = os.environ.get(key_id)
        if env_val and env_val.strip():
            return env_val.strip()
        return None

    def set_secret(self, key_id: str, value: str) -> dict[str, Any]:
        if key_id not in ALLOWED_SECRET_KEYS:
            raise ValueError(f"Unsupported secret key_id: {key_id}")
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Secret value cannot be empty")
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._entries[key_id] = {"value": cleaned, "updated_at": now_iso}
            self._persist_to_disk()
            if key_id == "HF_TOKEN":
                os.environ["HF_TOKEN"] = cleaned
        return {
            "key_id": key_id,
            "is_set": True,
            "source": "vault",
            "masked_preview": mask_secret(cleaned),
            "updated_at": now_iso,
        }

    def delete_secret(self, key_id: str) -> bool:
        if key_id not in ALLOWED_SECRET_KEYS:
            raise ValueError(f"Unsupported secret key_id: {key_id}")
        with self._lock:
            existed = key_id in self._entries
            if existed:
                del self._entries[key_id]
                self._persist_to_disk()
            if key_id == "HF_TOKEN":
                os.environ.pop("HF_TOKEN", None)
            return existed

    def clear_all(self) -> None:
        with self._lock:
            self._entries.clear()
            self._persist_to_disk()
            os.environ.pop("HF_TOKEN", None)

    def list_status(self) -> dict[str, Any]:
        """Return masked status for all known keys (never raw values)."""
        with self._lock:
            keys_out: list[dict[str, Any]] = []
            for spec in SECRET_KEY_SPECS:
                kid = spec["key_id"]
                vault_entry = self._entries.get(kid)
                if vault_entry and vault_entry.get("value"):
                    keys_out.append(
                        {
                            **spec,
                            "is_set": True,
                            "source": "vault",
                            "masked_preview": mask_secret(vault_entry["value"]),
                            "updated_at": vault_entry.get("updated_at", ""),
                        }
                    )
                else:
                    env_val = (os.environ.get(kid) or "").strip()
                    keys_out.append(
                        {
                            **spec,
                            "is_set": bool(env_val),
                            "source": "env" if env_val else "none",
                            "masked_preview": mask_secret(env_val) if env_val else "",
                            "updated_at": "",
                        }
                    )
            return {
                "storage_backend": self._storage_backend,
                "storage_label": self.storage_label,
                "vault_exists": self._vault_path.exists(),
                "keys": keys_out,
            }


# Module-level singleton
vault = SecretsVault()
