"""Windows Credential Manager vault wrapper using keyring with injectable test backend."""

from __future__ import annotations

import threading
from typing import Protocol

AZURE_TRANSLATOR_KEY = "azure_translator_key"
GOOGLE_CLOUD_TRANSLATE_KEY = "google_cloud_translate_key"


class KeyringBackend(Protocol):
    """Protocol matching keyring.get_password / set_password / delete_password."""

    def get_password(self, service_name: str, username: str) -> str | None:
        """Retrieve a stored secret or None if absent."""

    def set_password(self, service_name: str, username: str, password: str) -> None:
        """Persist a secret for (service_name, username)."""

    def delete_password(self, service_name: str, username: str) -> None:
        """Remove a stored secret."""


class InMemoryKeyringBackend:
    """In-memory KeyringBackend double for offline tests and --demo mode."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._store: dict[tuple[str, str], str] = {}

    def get_password(self, service_name: str, username: str) -> str | None:
        with self._lock:
            return self._store.get((service_name, username))

    def set_password(self, service_name: str, username: str, password: str) -> None:
        with self._lock:
            self._store[(service_name, username)] = password

    def delete_password(self, service_name: str, username: str) -> None:
        with self._lock:
            key = (service_name, username)
            if key not in self._store:
                raise KeyError(username)
            del self._store[key]


class CredentialStore:
    """Thread-safe secret storage backed by Windows Credential Manager (via keyring)."""

    def __init__(
        self,
        service_name: str = "TTS-STT",
        backend: KeyringBackend | None = None,
    ) -> None:
        self.service_name = service_name
        self._backend = backend

    def _get_backend(self) -> KeyringBackend:
        if self._backend is not None:
            return self._backend
        import keyring

        return keyring

    def get_key(self, key_name: str) -> str | None:
        """Return the stored secret for key_name, or None when absent/blank."""
        secret = self._get_backend().get_password(self.service_name, key_name)
        if secret is None:
            return None
        cleaned = secret.strip()
        return cleaned if cleaned else None

    def set_key(self, key_name: str, secret: str) -> None:
        """Store a non-empty secret in the credential vault."""
        cleaned = secret.strip()
        if not cleaned:
            raise ValueError("API key cannot be empty")
        self._get_backend().set_password(self.service_name, key_name, cleaned)

    def delete_key(self, key_name: str) -> None:
        """Delete a stored secret idempotently (missing entries are a no-op)."""
        backend = self._get_backend()
        try:
            backend.delete_password(self.service_name, key_name)
        except KeyError:
            return
        except Exception as exc:  # noqa: BLE001
            try:
                from keyring.errors import PasswordDeleteError

                if isinstance(exc, PasswordDeleteError):
                    return
            except ImportError:
                pass
            if "not found" in str(exc).lower():
                return
            raise

    def has_key(self, key_name: str) -> bool:
        """Return True if a non-empty secret exists for key_name."""
        return self.get_key(key_name) is not None
