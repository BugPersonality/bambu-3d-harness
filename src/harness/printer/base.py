"""Abstract ``PrinterAdapter`` base class with Template Method safety-gate enforcement.

``start_print`` and ``start_ams_drying`` are ``@final`` Template Methods that ALWAYS run
``verify_print_execution`` (with zero-TOCTOU single-read ``plate_bytes``) and
``validate_ams_drying`` BEFORE invoking subclass ``_execute_start_print`` /
``_execute_start_ams_drying``. No adapter subclass can accidentally skip safety gates.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import re
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Final, final

from harness.contracts import (
    VT_TRAY_SLOT,
    AmsTrayInfo,
    CalibrationProfile,
    CeremonyTier,
    HmsAlert,
    PrintChecklistAck,
    PrinterRunState,
    PrinterTelemetrySnapshot,
    SafetyGateResult,
    StagedPrintTicket,
)
from harness.guards.print_guard import (
    PrintGuardError,
    Tier3ReviewWaiver,
    validate_ams_drying,
    verify_print_execution,
)

logger = logging.getLogger(__name__)
TelemetryListener = Callable[[PrinterTelemetrySnapshot], None]
_LISTENER_INIT_LOCK = threading.Lock()
_PLATE_SUFFIX: Final[str] = ".gcode.3mf"
_MAX_REMOTE_PLATE_NAME_LEN: Final[int] = 64
_SAFE_ASCII_RE: Final[re.Pattern[str]] = re.compile(r"[^A-Za-z0-9._-]+")


def sanitize_remote_plate_name(
    project_id: str,
    iteration: str,
    filename: str,
    *,
    max_len: int = _MAX_REMOTE_PLATE_NAME_LEN,
) -> str:
    """Sanitize a printer eMMC plate filename to ASCII ``[A-Za-z0-9._-]``, ``<= max_len`` chars.

    Always ends in ``.gcode.3mf``, rejects path separators/control chars/hidden dots, and
    appends a short deterministic hash when truncating or replacing non-ASCII stems.
    """
    effective_max = max(len(_PLATE_SUFFIX) + 1, int(max_len))
    max_stem_len = effective_max - len(_PLATE_SUFFIX)

    raw_full = f"{project_id}_{iteration}_{Path(filename).name}"
    raw_lower = raw_full.lower()
    if raw_lower.endswith(_PLATE_SUFFIX):
        raw_stem = raw_full[: -len(_PLATE_SUFFIX)]
    elif raw_lower.endswith(".3mf"):
        raw_stem = raw_full[:-4]
    else:
        raw_stem = raw_full

    digest8 = hashlib.sha256(raw_full.encode("utf-8", errors="replace")).hexdigest()[:8]
    cleaned = _SAFE_ASCII_RE.sub("_", raw_stem)
    while ".." in cleaned:
        cleaned = cleaned.replace("..", "_")
    cleaned = re.sub(r"_+", "_", cleaned).strip("._-")

    if not cleaned:
        cleaned = f"plate_{digest8}"

    if len(cleaned) > max_stem_len:
        if max_stem_len >= 10:
            prefix_cap = max_stem_len - 9  # room for "_" + 8 hex chars
            prefix = cleaned[:prefix_cap].rstrip("._-")
            cleaned = f"{prefix}_{digest8}" if prefix else f"p_{digest8}"[:max_stem_len]
        else:
            cleaned = cleaned[:max_stem_len].rstrip("._-") or "p"

    return f"{cleaned}{_PLATE_SUFFIX}"


class PrinterAdapter(ABC):
    """Abstract interface for Bambu Lab P2S + AMS 2 Pro telemetry and safety-gated actuation."""

    _telemetry_listeners_lock: threading.Lock
    _telemetry_listeners: list[TelemetryListener]

    def _ensure_listener_registry(self) -> tuple[threading.Lock, list[TelemetryListener]]:
        """Lazily init thread-safe telemetry listener registry (safe without super().__init__)."""
        if not hasattr(self, "_telemetry_listeners_lock"):
            with _LISTENER_INIT_LOCK:
                if not hasattr(self, "_telemetry_listeners_lock"):
                    self._telemetry_listeners_lock = threading.Lock()
                    self._telemetry_listeners = []
        return self._telemetry_listeners_lock, self._telemetry_listeners

    def add_telemetry_listener(self, cb: TelemetryListener) -> None:
        """Subscribe a callback invoked on telemetry updates (zero polling, zero LLM tokens)."""
        lock, listeners = self._ensure_listener_registry()
        with lock:
            if cb not in listeners:
                listeners.append(cb)

    def remove_telemetry_listener(self, cb: TelemetryListener) -> None:
        """Unsubscribe a previously registered telemetry callback (safe no-op if absent)."""
        lock, listeners = self._ensure_listener_registry()
        with lock:
            if cb in listeners:
                listeners.remove(cb)

    def _notify_telemetry_listeners(self, snapshot: PrinterTelemetrySnapshot) -> None:
        """Dispatch ``snapshot`` to all subscribed listeners outside the registry lock."""
        lock, listeners = self._ensure_listener_registry()
        with lock:
            callbacks = list(listeners)
        for cb in callbacks:
            try:
                cb(snapshot)
            except Exception:
                logger.exception("Telemetry listener raised an unhandled exception")

    @abstractmethod
    def connect(self) -> None:
        """Establish telemetry connection to the printer."""

    @abstractmethod
    def disconnect(self) -> None:
        """Close any active network connections cleanly."""

    @abstractmethod
    def get_telemetry(self) -> PrinterTelemetrySnapshot:
        """Return the latest normalized telemetry snapshot."""

    def get_ams_trays(self) -> list[AmsTrayInfo]:
        """Return current AMS 2 Pro slot states."""
        return list(self.get_telemetry().ams_trays)

    def get_hms_alerts(self) -> list[HmsAlert]:
        """Return current decoded HMS alerts."""
        return list(self.get_telemetry().hms_alerts)

    @abstractmethod
    def list_files(self, remote_dir: str | None = None) -> list[str]:
        """List files stored on the printer's internal eMMC."""

    @abstractmethod
    def upload_plate(self, local_plate_path: Path, remote_filename: str | None = None) -> str:
        """Upload a ``plate.gcode.3mf`` file and return its printer-side URI."""

    def _actuation_lock(self) -> contextlib.AbstractContextManager[object]:
        """Optional lock context around telemetry check + hardware actuation (e.g. mock state)."""
        return contextlib.nullcontext()

    def _on_start_print_blocked(
        self,
        staged_ticket: StagedPrintTicket,
        gate: SafetyGateResult,
    ) -> None:
        """Optional hook called when ``verify_print_execution`` blocks ``start_print``."""
        _ = (staged_ticket, gate)

    @abstractmethod
    def _execute_start_print(
        self,
        *,
        staged_ticket: StagedPrintTicket,
        plate_path: Path,
        plate_bytes: bytes,
        remote_name: str,
        use_ams: bool,
        ams_mapping: list[int] | None,
    ) -> None:
        """Transmit verified ``plate_bytes`` and start the print after safety checks pass."""

    @final
    def start_print(
        self,
        staged_ticket: StagedPrintTicket,
        plate_path: Path,
        checklist_ack: PrintChecklistAck,
        *,
        use_ams: bool | None = None,
        ams_mapping: list[int] | None = None,
        raise_on_block: bool = False,
        tier3_waiver: Tier3ReviewWaiver | None = None,
        project_tier: CeremonyTier | None = None,
    ) -> SafetyGateResult:
        """Verify Pre-Flight safety gate (zero-TOCTOU), upload plate, and start the print job."""
        # Read bytes once BEFORE lock/gate to eliminate TOCTOU swaps between verify and upload
        plate_bytes = plate_path.read_bytes() if plate_path.is_file() else None
        remote_name = sanitize_remote_plate_name(
            staged_ticket.project_id,
            staged_ticket.iteration,
            plate_path.name,
        )
        if use_ams is None:
            effective_use_ams = not (
                staged_ticket.required_ams_slots == [VT_TRAY_SLOT]
                or (
                    not staged_ticket.required_ams_slots
                    and staged_ticket.filament_slots == [VT_TRAY_SLOT]
                )
            )
        else:
            effective_use_ams = bool(use_ams)

        with self._actuation_lock():
            telemetry = self.get_telemetry()
            gate = verify_print_execution(
                staged_ticket,
                plate_path,
                checklist_ack,
                telemetry,
                plate_bytes=plate_bytes,
                tier3_waiver=tier3_waiver,
                project_tier=project_tier,
            )
            if not gate.allowed:
                self._on_start_print_blocked(staged_ticket, gate)
            else:
                if effective_use_ams and (
                    VT_TRAY_SLOT in staged_ticket.required_ams_slots
                    or VT_TRAY_SLOT in staged_ticket.filament_slots
                ):
                    raise ValueError(
                        "FAIL-CLOSED: External spool (vt_tray slot 254) ticket cannot execute "
                        "with use_ams=True; pass use_ams=False (or omit use_ams to auto-select "
                        "external spool)"
                    )
                assert plate_bytes is not None
                self._execute_start_print(
                    staged_ticket=staged_ticket,
                    plate_path=plate_path,
                    plate_bytes=plate_bytes,
                    remote_name=remote_name,
                    use_ams=effective_use_ams,
                    ams_mapping=ams_mapping,
                )

        if not gate.allowed and raise_on_block:
            raise PrintGuardError(gate.reasons)
        return gate

    @abstractmethod
    def pause_print(self) -> bool:
        """Pause the currently running print (safe reversible intervention)."""

    def resume_print(self) -> bool:
        """Resume a paused print job (human-only actuation gate enforced by MCP app tool)."""
        raise NotImplementedError(f"{type(self).__name__} does not implement resume_print()")

    def stop_print(self) -> bool:
        """Cancel/stop an active or paused print job (human-only actuation gate)."""
        raise NotImplementedError(f"{type(self).__name__} does not implement stop_print()")

    def skip_objects(self, obj_ids: Sequence[int]) -> bool:
        """Skip one or more sliced objects by ``identify_id`` (cumulative union)."""
        _ = obj_ids
        raise NotImplementedError(f"{type(self).__name__} does not implement skip_objects()")

    def _on_start_ams_drying_blocked(
        self,
        *,
        temp_c: float,
        duration_h: float,
        gate: SafetyGateResult,
    ) -> None:
        """Optional hook called when ``validate_ams_drying`` blocks ``start_ams_drying``."""
        _ = (temp_c, duration_h, gate)

    @abstractmethod
    def _execute_start_ams_drying(
        self,
        *,
        temp_c: float,
        duration_h: float,
        rotate_tray: bool,
        ams_id: int,
    ) -> None:
        """Send AMS 2 Pro drying command after safety interlocks pass."""

    @final
    def start_ams_drying(
        self,
        temp_c: float,
        duration_h: float,
        *,
        human_pla_removed_confirmed: bool = False,
        has_external_24v_adapter: bool | None = None,
        rotate_tray: bool = False,
        ams_id: int | None = None,
        profile: CalibrationProfile | None = None,
        raise_on_block: bool = False,
    ) -> SafetyGateResult:
        """Verify AMS 2 Pro safety interlocks and start filament drying."""
        with self._actuation_lock():
            if ams_id is not None and (
                isinstance(ams_id, bool) or not isinstance(ams_id, int) or ams_id < 0
            ):
                gate = SafetyGateResult(
                    allowed=False,
                    reasons=[
                        f"HARD BLOCK: Invalid ams_id {ams_id!r}; expected non-negative integer >= 0"
                    ],
                )
                self._on_start_ams_drying_blocked(
                    temp_c=temp_c,
                    duration_h=duration_h,
                    gate=gate,
                )
            else:
                telemetry = self.get_telemetry()
                effective_ams_id = (
                    ams_id
                    if ams_id is not None
                    else (telemetry.primary_ams_id if telemetry.primary_ams_id is not None else 0)
                )
                effective_state = (
                    PrinterRunState.OFFLINE if not telemetry.online else telemetry.state
                )
                # Fail-closed AND gate when caller supplies explicit 24V override
                effective_24v = (
                    (telemetry.has_external_24v_adapter is True)
                    if has_external_24v_adapter is None
                    else (
                        (has_external_24v_adapter is True)
                        and (telemetry.has_external_24v_adapter is True)
                    )
                )
                gate = validate_ams_drying(
                    temp_c=temp_c,
                    duration_h=duration_h,
                    trays=telemetry.ams_trays,
                    human_pla_removed_confirmed=human_pla_removed_confirmed,
                    has_external_24v_adapter=effective_24v,
                    printer_state=effective_state,
                    rotate_tray=rotate_tray,
                    ams_id=effective_ams_id,
                    profile=profile,
                )
                if not gate.allowed:
                    self._on_start_ams_drying_blocked(
                        temp_c=temp_c,
                        duration_h=duration_h,
                        gate=gate,
                    )
                else:
                    self._execute_start_ams_drying(
                        temp_c=temp_c,
                        duration_h=duration_h,
                        rotate_tray=rotate_tray,
                        ams_id=effective_ams_id,
                    )

        if not gate.allowed and raise_on_block:
            raise PrintGuardError(gate.reasons)
        return gate

    @abstractmethod
    def stop_ams_drying(self, ams_id: int = 0) -> bool:
        """Stop an active AMS 2 Pro drying cycle."""

    @abstractmethod
    def set_chamber_light(self, on: bool) -> bool:
        """Turn the P2S chamber LED light ON or OFF."""

    @abstractmethod
    def capture_bed_snapshot(self, output_path: Path) -> Path:
        """Capture a single bed camera frame to ``output_path``."""


__all__ = ["PrinterAdapter", "TelemetryListener", "sanitize_remote_plate_name"]
