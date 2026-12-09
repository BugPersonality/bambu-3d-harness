"""Bambu Lab P2S hardware integration: macOS Keychain credentials and LAN/Mock adapters.

Uses PEP 562 lazy attribute loading so importing pure submodules such as
``harness.printer.telemetry`` or ``harness.printer.mock_adapter`` never eagerly pulls
``paho``, ``httpx``, ``keyring``, or ``PIL``.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from harness.printer.base import PrinterAdapter
    from harness.printer.ftps import ImplicitFTP_TLS, probe_emmc_upload_dir
    from harness.printer.keychain import (
        CredentialStore,
        InMemoryCredentialStore,
        MacOSKeychainStore,
        PrinterCredentials,
    )
    from harness.printer.lan_adapter import BambuP2SLanAdapter
    from harness.printer.mock_adapter import MockP2SAdapter, default_p2s_ams_trays
    from harness.printer.telemetry import (
        decode_hms_code,
        deep_merge_bambu_state,
        parse_hms_alerts,
        parse_p2s_telemetry_payload,
        redact_secrets,
    )

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "BambuP2SLanAdapter": ("harness.printer.lan_adapter", "BambuP2SLanAdapter"),
    "CredentialStore": ("harness.printer.keychain", "CredentialStore"),
    "ImplicitFTP_TLS": ("harness.printer.ftps", "ImplicitFTP_TLS"),
    "InMemoryCredentialStore": ("harness.printer.keychain", "InMemoryCredentialStore"),
    "MacOSKeychainStore": ("harness.printer.keychain", "MacOSKeychainStore"),
    "MockP2SAdapter": ("harness.printer.mock_adapter", "MockP2SAdapter"),
    "PrinterAdapter": ("harness.printer.base", "PrinterAdapter"),
    "PrinterCredentials": ("harness.printer.keychain", "PrinterCredentials"),
    "decode_hms_code": ("harness.printer.telemetry", "decode_hms_code"),
    "deep_merge_bambu_state": ("harness.printer.telemetry", "deep_merge_bambu_state"),
    "default_p2s_ams_trays": ("harness.printer.mock_adapter", "default_p2s_ams_trays"),
    "parse_hms_alerts": ("harness.printer.telemetry", "parse_hms_alerts"),
    "parse_p2s_telemetry_payload": ("harness.printer.telemetry", "parse_p2s_telemetry_payload"),
    "probe_emmc_upload_dir": ("harness.printer.ftps", "probe_emmc_upload_dir"),
    "redact_secrets": ("harness.printer.telemetry", "redact_secrets"),
}

__all__ = [
    "BambuP2SLanAdapter",
    "CredentialStore",
    "ImplicitFTP_TLS",
    "InMemoryCredentialStore",
    "MacOSKeychainStore",
    "MockP2SAdapter",
    "PrinterAdapter",
    "PrinterCredentials",
    "decode_hms_code",
    "deep_merge_bambu_state",
    "default_p2s_ams_trays",
    "parse_hms_alerts",
    "parse_p2s_telemetry_payload",
    "probe_emmc_upload_dir",
    "redact_secrets",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(importlib.import_module(module_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
