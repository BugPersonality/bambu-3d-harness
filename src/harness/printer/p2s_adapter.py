"""Backwards-compatible facade re-exporting Bambu Lab P2S adapter & telemetry modules.

Decomposed into focused submodules:
- ``harness.printer.telemetry``: HMS decoding, ``pushall``/delta merge, telemetry normalization,
  and secret redaction (zero network/``PIL`` deps)
- ``harness.printer.ftps``: Python 3.12 ``ImplicitFTP_TLS`` (``:990``) and eMMC probe
- ``harness.printer.base``: ``PrinterAdapter`` ABC with ``@final`` Template Method safety gates
- ``harness.printer.lan_adapter``: production ``BambuP2SLanAdapter``
- ``harness.printer.mock_adapter``: offline ``MockP2SAdapter`` and ``default_p2s_ams_trays``
"""

from __future__ import annotations

from harness.printer.base import PrinterAdapter
from harness.printer.ftps import (
    ImplicitFTP_TLS,
    _create_bambu_tls_context,
    probe_emmc_upload_dir,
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

__all__ = [
    "BambuP2SLanAdapter",
    "ImplicitFTP_TLS",
    "MockP2SAdapter",
    "PrinterAdapter",
    "_create_bambu_tls_context",
    "decode_hms_code",
    "deep_merge_bambu_state",
    "default_p2s_ams_trays",
    "parse_hms_alerts",
    "parse_p2s_telemetry_payload",
    "probe_emmc_upload_dir",
    "redact_secrets",
]
