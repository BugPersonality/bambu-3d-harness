"""Keychain credential store isolation, redaction, and zero workspace file leakage tests."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from harness.printer import (
    InMemoryCredentialStore,
    MacOSKeychainStore,
    PrinterCredentials,
)


class _FakeKeyringBackend:
    def __init__(self) -> None:
        self.data: dict[tuple[str, str], str] = {}

    def get_password(self, service_name: str, username: str) -> str | None:
        return self.data.get((service_name, username))

    def set_password(self, service_name: str, username: str, password: str) -> None:
        self.data[(service_name, username)] = password

    def delete_password(self, service_name: str, username: str) -> None:
        self.data.pop((service_name, username), None)


def test_keychain_never_writes_access_code_to_project_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    secret_code = "SUPERSECRET_LAN_98765432"
    creds = PrinterCredentials(ip="192.168.1.77", serial="01P00A123456789", access_code=secret_code)

    # Repr / str / redacted_dict must NEVER contain the access code
    assert secret_code not in repr(creds)
    assert secret_code not in str(creds)
    assert creds.redacted_dict()["access_code"] == "***"

    # Exercise both InMemoryCredentialStore and MacOSKeychainStore (with non-interactive backend)
    mem_store = InMemoryCredentialStore()
    mem_store.set_credentials(creds)
    assert mem_store.has_credentials() is True
    loaded_mem = mem_store.get_credentials()
    assert loaded_mem is not None and loaded_mem.access_code == secret_code
    mem_store.delete_credentials()
    assert mem_store.has_credentials() is False

    fake_kr = _FakeKeyringBackend()
    kc_store = MacOSKeychainStore(backend=fake_kr)
    kc_store.set_credentials(creds)
    assert kc_store.service_name == "com.3d-harness.bambu-p2s"
    loaded_kc = kc_store.get_credentials()
    assert loaded_kc is not None and loaded_kc.access_code == secret_code
    kc_store.delete_credentials()
    assert kc_store.get_credentials() is None

    # Verify ZERO files were created in tmp_path containing the secret!
    for file_path in tmp_path.rglob("*"):
        if file_path.is_file():
            raw = file_path.read_bytes()
            assert secret_code.encode("utf-8") not in raw
            assert hashlib.sha256(secret_code.encode()).hexdigest().encode() not in raw
