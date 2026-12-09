"""Credential storage for Bambu Lab P2S LAN access codes (macOS Keychain + InMemory).

Security invariant: printer IP, serial, and LAN access code are NEVER written to
any file inside the repository, ``projects/``, logs, or ``ledger.jsonl``.
Production uses macOS login Keychain via ``keyring`` under service
``com.3d-harness.bambu-p2s``; tests use ``InMemoryCredentialStore``.
"""

from __future__ import annotations

import json
import urllib.parse
from typing import Any, Protocol, runtime_checkable

import keyring
from keyring.errors import PasswordDeleteError
from pydantic import ConfigDict, Field, field_serializer

from harness.config import KEYCHAIN_SERVICE_NAME
from harness.contracts import HarnessModel


def _redact_url_for_display(raw_url: str | None) -> str | None:
    """Redact credentials, host/IP, query tokens, and fragments from a URL."""
    if raw_url is None:
        return None
    cleaned = raw_url.strip()
    if not cleaned:
        return None
    try:
        parts = urllib.parse.urlsplit(cleaned)
    except ValueError:
        return "***"
    if not parts.scheme or not parts.netloc:
        return "***"
    path = parts.path or ""
    query_part = "?***" if parts.query else ""
    frag_part = "#***" if parts.fragment else ""
    return f"{parts.scheme}://***{path}{query_part}{frag_part}"


class PrinterCredentials(HarnessModel):
    """Bambu Lab P2S LAN-Only + Developer Mode connection credentials.

    ``ip``, ``serial``, ``access_code``, and ``go2rtc_frame_url`` credentials/tokens
    are always redacted in ``repr()``, ``str()``, ``redacted_dict()``, ``model_dump()``,
    ``model_dump_json()``, and Pydantic ``ValidationError`` output.
    """

    model_config = ConfigDict(
        extra="forbid",
        populate_by_name=True,
        hide_input_in_errors=True,
    )

    ip: str = Field(min_length=1, repr=False)
    serial: str = Field(min_length=1, repr=False)
    access_code: str = Field(min_length=1, repr=False)
    go2rtc_frame_url: str | None = Field(default=None, repr=False)

    @field_serializer("ip", "serial", "access_code", when_used="always")
    def _serialize_secret_field(self, _value: str) -> str:
        return "***"

    @field_serializer("go2rtc_frame_url", when_used="always")
    def _serialize_go2rtc_url(self, value: str | None) -> str | None:
        return _redact_url_for_display(value)

    def _to_keychain_json(self) -> str:
        """Serialize raw credentials strictly for OS Keychain storage (never for logs/files)."""
        return json.dumps(
            {
                "ip": self.ip,
                "serial": self.serial,
                "access_code": self.access_code,
                "go2rtc_frame_url": self.go2rtc_frame_url,
            }
        )

    def redacted_dict(self) -> dict[str, str | None]:
        """Return a log-safe dictionary with all sensitive connection fields masked."""
        return {
            "ip": "***",
            "serial": "***",
            "access_code": "***",
            "go2rtc_frame_url": _redact_url_for_display(self.go2rtc_frame_url),
        }

    def __repr__(self) -> str:
        safe_url = _redact_url_for_display(self.go2rtc_frame_url)
        return (
            "PrinterCredentials(ip='***', serial='***', "
            f"access_code='***', go2rtc_frame_url={safe_url!r})"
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
        serialized = creds._to_keychain_json()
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
