"""Credential storage for Bambu Lab P2S LAN access codes (macOS Keychain + InMemory).

Security invariant: printer IP, serial, and LAN access code are NEVER written to
any file inside the repository, ``projects/``, logs, or ``ledger.jsonl``.
Production uses macOS login Keychain via ``keyring`` under service
``com.3d-harness.bambu-p2s``; tests use ``InMemoryCredentialStore``.
"""

from __future__ import annotations

import json
from typing import Any, Protocol, runtime_checkable

import keyring
from keyring.errors import PasswordDeleteError
from pydantic import Field

from harness.config import KEYCHAIN_SERVICE_NAME
from harness.contracts import HarnessModel


class PrinterCredentials(HarnessModel):
    """Bambu Lab P2S LAN-Only + Developer Mode connection credentials.

    ``access_code`` is always redacted in ``repr()`` and ``str()`` output.
    """

    ip: str = Field(min_length=1)
    serial: str = Field(min_length=1)
    access_code: str = Field(min_length=1)
    go2rtc_frame_url: str | None = None

    def redacted_dict(self) -> dict[str, str | None]:
        """Return a log-safe dictionary with ``access_code`` masked."""
        return {
            "ip": self.ip,
            "serial": self.serial,
            "access_code": "***",
            "go2rtc_frame_url": self.go2rtc_frame_url,
        }

    def __repr__(self) -> str:
        return (
            f"PrinterCredentials(ip={self.ip!r}, serial={self.serial!r}, "
            f"access_code='***', go2rtc_frame_url={self.go2rtc_frame_url!r})"
        )

    def __str__(self) -> str:
        return self.__repr__()


@runtime_checkable
class CredentialStore(Protocol):
    """Protocol for secret-isolated printer credential storage."""

    def get_credentials(self, profile: str = "default") -> PrinterCredentials | None:
        """Return stored credentials for ``profile``, or ``None`` if unset."""

    def set_credentials(self, creds: PrinterCredentials, profile: str = "default") -> None:
        """Persist credentials for ``profile`` without writing any workspace files."""

    def delete_credentials(self, profile: str = "default") -> None:
        """Delete credentials for ``profile`` if present."""

    def has_credentials(self, profile: str = "default") -> bool:
        """Return True if credentials exist for ``profile``."""


class InMemoryCredentialStore:
    """Non-interactive pure-RAM credential store for unit/integration tests and MockP2SAdapter."""

    def __init__(self, initial: dict[str, PrinterCredentials] | None = None) -> None:
        self._store: dict[str, PrinterCredentials] = dict(initial) if initial else {}

    def get_credentials(self, profile: str = "default") -> PrinterCredentials | None:
        creds = self._store.get(profile)
        return creds.model_copy() if creds is not None else None

    def set_credentials(self, creds: PrinterCredentials, profile: str = "default") -> None:
        self._store[profile] = creds.model_copy()

    def delete_credentials(self, profile: str = "default") -> None:
        self._store.pop(profile, None)

    def has_credentials(self, profile: str = "default") -> bool:
        return profile in self._store


class _KeyringBackendProtocol(Protocol):
    def get_password(self, service_name: str, username: str) -> str | None: ...

    def set_password(self, service_name: str, username: str, password: str) -> None: ...

    def delete_password(self, service_name: str, username: str) -> None: ...


class MacOSKeychainStore:
    """Production credential store backed exclusively by macOS Keychain via ``keyring``.

    Stores IP, serial, and LAN access code under service ``com.3d-harness.bambu-p2s``.
    Never creates or writes any files on disk.
    """

    def __init__(
        self,
        service_name: str = KEYCHAIN_SERVICE_NAME,
        *,
        backend: _KeyringBackendProtocol | None = None,
    ) -> None:
        self.service_name = service_name
        self._backend: Any = backend if backend is not None else keyring

    def _account_name(self, profile: str) -> str:
        clean = profile.strip()
        if not clean:
            raise ValueError("Credential profile name must not be empty")
        return f"p2s:{clean}"

    def get_credentials(self, profile: str = "default") -> PrinterCredentials | None:
        raw = self._backend.get_password(self.service_name, self._account_name(profile))
        if not raw:
            return None
        payload = json.loads(raw)
        return PrinterCredentials.model_validate(payload)

    def set_credentials(self, creds: PrinterCredentials, profile: str = "default") -> None:
        serialized = creds.model_dump_json()
        self._backend.set_password(self.service_name, self._account_name(profile), serialized)

    def delete_credentials(self, profile: str = "default") -> None:
        try:
            self._backend.delete_password(self.service_name, self._account_name(profile))
        except PasswordDeleteError:
            return

    def has_credentials(self, profile: str = "default") -> bool:
        return self.get_credentials(profile) is not None


__all__ = [
    "CredentialStore",
    "InMemoryCredentialStore",
    "MacOSKeychainStore",
    "PrinterCredentials",
]
