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
    AMS_2_PRO_MAX_TEMP_C,
    MAX_AMS_SLOT,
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
_AMS_HT_UNVERIFIED_MIN_ID: Final[int] = 128


def build_positional_ams_mapping(
    staged_ticket: StagedPrintTicket,
    telemetry: PrinterTelemetrySnapshot,
    *,
    ams_id: int | None = None,
) -> list[int]:
    """Build Bambu MQTT positional ``ams_mapping`` from 1-based slicer filament slots.

    Creates ``[-1] * max_slot`` and places ``(ams_id * 4) + tray_id`` at index ``slot - 1``
    for each used 1-based slicer filament slot (supporting multi-AMS slots ``1..16`` across
    AMS units ``0..3``). Fails closed when ``vt_tray=254`` is requested under AMS mapping,
    when ``ams_id >= 128`` (AMS HT / unverified mapping), or when any required tray is missing
    or empty.
    """
    if (
        VT_TRAY_SLOT in staged_ticket.required_ams_slots
        or VT_TRAY_SLOT in staged_ticket.filament_slots
    ):
        raise ValueError(
            "FAIL-CLOSED: External spool (vt_tray slot 254) cannot be mapped via AMS "
            "build_positional_ams_mapping; use use_ams=False"
        )

    raw_slots = (
        list(staged_ticket.filament_slots)
        if staged_ticket.filament_slots
        else list(staged_ticket.required_ams_slots)
    )
    if not raw_slots and staged_ticket.filament_usage:
        raw_slots = sorted({u.slot for u in staged_ticket.filament_usage})
    if not raw_slots:
        raise ValueError("Cannot determine the AMS filament slots for this ticket.")

    clean_slots: list[int] = []
    for raw_slot in raw_slots:
        if (
            isinstance(raw_slot, bool)
            or not isinstance(raw_slot, int)
            or not (1 <= raw_slot <= MAX_AMS_SLOT)
        ):
            raise ValueError(
                f"FAIL-CLOSED: Invalid 1-based AMS filament slot {raw_slot!r} "
                f"(expected 1..{MAX_AMS_SLOT})"
            )
        if raw_slot not in clean_slots:
            clean_slots.append(raw_slot)
    clean_slots.sort()

    resolved_ams_id = ams_id
    if resolved_ams_id is None:
        if telemetry.primary_ams_id is not None:
            resolved_ams_id = telemetry.primary_ams_id
        elif telemetry.ams_trays:
            resolved_ams_id = telemetry.ams_trays[0].ams_id
        else:
            resolved_ams_id = 0

    if (
        isinstance(resolved_ams_id, bool)
        or not isinstance(resolved_ams_id, int)
        or resolved_ams_id < 0
    ):
        raise ValueError(f"Invalid AMS unit id: {resolved_ams_id!r}")
    if resolved_ams_id >= _AMS_HT_UNVERIFIED_MIN_ID:
        raise ValueError(
            f"FAIL-CLOSED: AMS unit id {resolved_ams_id} (>= {_AMS_HT_UNVERIFIED_MIN_ID}, "
            "AMS HT / unverified mapping) cannot be mapped automatically to ams_mapping"
        )

    max_slot = max(clean_slots)
    is_multi_ams = max_slot > 4
    low_slot_ams_id = 0 if (is_multi_ams and ams_id is None) else resolved_ams_id
    scoped_trays = {
        tray.tray_id: tray for tray in telemetry.ams_trays if tray.ams_id == low_slot_ams_id
    }
    mapping = [-1] * max_slot
    for slot in clean_slots:
        if slot <= 4:
            tray = scoped_trays.get(slot - 1)
            if tray is None or not tray.present:
                raise ValueError(
                    f"FAIL-CLOSED: Required AMS slot {slot} on AMS unit {low_slot_ams_id} "
                    "is missing or empty in live telemetry"
                )
            if tray.ams_id >= _AMS_HT_UNVERIFIED_MIN_ID:
                raise ValueError(
                    f"FAIL-CLOSED: Tray in slot {slot} belongs to AMS unit {tray.ams_id} "
                    f"(>= {_AMS_HT_UNVERIFIED_MIN_ID})"
                )
            tray_id = tray.tray_id if tray.tray_id is not None else (slot - 1)
            if not (0 <= tray_id <= 3):
                raise ValueError(
                    f"FAIL-CLOSED: Unsupported tray_id {tray_id} for AMS slot {slot} "
                    f"on AMS unit {low_slot_ams_id}"
                )
            mapping[slot - 1] = (low_slot_ams_id * 4) + tray_id
            continue

        target_ams_id = (slot - 1) // 4
        target_tray_id = (slot - 1) % 4
        target_local_slot = target_tray_id + 1
        matched = next(
            (
                t
                for t in telemetry.ams_trays
                if 0 <= t.ams_id <= 3
                and t.ams_id == target_ams_id
                and (t.slot == slot or t.slot == target_local_slot or t.tray_id == target_tray_id)
            ),
            None,
        )
        if matched is None or not matched.present:
            raise ValueError(
                f"FAIL-CLOSED: Required AMS slot {slot} (AMS {target_ams_id} slot "
                f"{target_local_slot}) is missing or empty in live telemetry"
            )
        if matched.ams_id >= _AMS_HT_UNVERIFIED_MIN_ID:
            raise ValueError(
                f"FAIL-CLOSED: Tray in slot {slot} belongs to AMS unit {matched.ams_id} "
                f"(>= {_AMS_HT_UNVERIFIED_MIN_ID})"
            )
        resolved_tray_id = matched.tray_id if matched.tray_id is not None else target_tray_id
        if not (0 <= resolved_tray_id <= 3):
            raise ValueError(
                f"FAIL-CLOSED: Unsupported tray_id {resolved_tray_id} for AMS slot {slot} "
                f"on AMS unit {target_ams_id}"
            )
        mapping[slot - 1] = (target_ams_id * 4) + resolved_tray_id
    return mapping


def submitted_job_name(ticket: StagedPrintTicket) -> str:
    """A local pNNN alone is ambiguous across projects and repeated print attempts."""
    identity = f"{ticket.project_id}/{ticket.iteration}/{ticket.created_at}/{ticket.plate_sha256}"
    return f"{ticket.ticket_id}-{hashlib.sha256(identity.encode()).hexdigest()[:20]}"


def valid_dry_settings(temp_c: float, duration_h: float) -> bool:
    """Only accept cycles the AMS 2 Pro can receive without rounding."""
    return (
        isinstance(temp_c, (int, float))
        and 30 <= temp_c <= AMS_2_PRO_MAX_TEMP_C
        and temp_c % 1 == 0
        and isinstance(duration_h, (int, float))
        and not isinstance(duration_h, bool)
        and 1 <= duration_h <= 24
        and duration_h % 1 == 0
    )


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

    def _submission_pending(self) -> bool:
        return False

    def _pending_gate(self, raise_on_block: bool) -> SafetyGateResult:
        reasons = ["Previous submission pending. Cannot verify IDLE or AMS 24V/4A power."]
        if raise_on_block:
            raise PrintGuardError(reasons)
        return SafetyGateResult(allowed=False, reasons=reasons)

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
    ) -> Callable[[], None] | None:
        """A slow uploader returns its publish callback for a second live safety check."""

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
        required = set(staged_ticket.required_ams_slots)
        sliced = set(staged_ticket.filament_slots)
        effective_use_ams = (required or sliced) != {VT_TRAY_SLOT}
        if use_ams is not None and use_ams is not effective_use_ams:
            raise ValueError("use_ams conflicts with the ticket's AMS or external (254) source.")

        def verify(telemetry: PrinterTelemetrySnapshot) -> SafetyGateResult:
            return verify_print_execution(
                staged_ticket,
                plate_path,
                checklist_ack,
                telemetry,
                plate_bytes=plate_bytes,
                tier3_waiver=tier3_waiver,
                project_tier=project_tier,
            )

        with self._actuation_lock():
            if self._submission_pending():
                return self._pending_gate(raise_on_block)
            telemetry = self.get_telemetry()
            gate = verify(telemetry)
            if not gate.allowed:
                self._on_start_print_blocked(staged_ticket, gate)
            else:
                if effective_use_ams:
                    # The gate checked every required slot. Only sliced slots define the route.
                    mapping = build_positional_ams_mapping(staged_ticket, telemetry)
                else:
                    if len(sliced) > 1:
                        raise ValueError("External spool cannot supply multiple filament slots.")
                    slot = next(iter(sliced), VT_TRAY_SLOT)
                    mapping = [-1] * (slot - 1 if slot != VT_TRAY_SLOT else 0) + [VT_TRAY_SLOT]
                if ams_mapping is not None and (
                    ams_mapping != mapping or any(type(value) is not int for value in ams_mapping)
                ):
                    raise ValueError("ams_mapping conflicts with the verified spool assignment.")
                assert plate_bytes is not None
                publish = self._execute_start_print(
                    staged_ticket=staged_ticket,
                    plate_path=plate_path,
                    plate_bytes=plate_bytes,
                    remote_name=remote_name,
                    use_ams=effective_use_ams,
                    ams_mapping=mapping,
                )
                if publish is not None:
                    current = self.get_telemetry()
                    gate = verify(current)
                    if (
                        current.primary_ams_id != telemetry.primary_ams_id
                        or current.ams_trays != telemetry.ams_trays
                        or current.vt_tray != telemetry.vt_tray
                    ):
                        gate = SafetyGateResult(
                            allowed=False,
                            reasons=[*gate.reasons, "Spool assignment changed during upload."],
                            warnings=gate.warnings,
                        )
                    if gate.allowed:
                        publish()
                    else:
                        self._on_start_print_blocked(staged_ticket, gate)

        if not gate.allowed and raise_on_block:
            raise PrintGuardError(gate.reasons)
        return gate

    @abstractmethod
    def pause_print(self) -> bool:
        """Pause the currently running print (safe reversible intervention)."""

    def resume_print(self, *, expected_job_name: str | None = None) -> bool:
        """Resume a paused print job (human-only actuation gate enforced by MCP app tool)."""
        raise NotImplementedError(f"{type(self).__name__} does not implement resume_print()")

    def stop_print(self, *, expected_job_name: str | None = None) -> bool:
        """Cancel/stop an active or paused print job (human-only actuation gate)."""
        raise NotImplementedError(f"{type(self).__name__} does not implement stop_print()")

    def skip_objects(self, obj_ids: Sequence[int], *, expected_job_name: str | None = None) -> bool:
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
            if self._submission_pending():
                return self._pending_gate(raise_on_block)
            if not valid_dry_settings(temp_c, duration_h):
                gate = SafetyGateResult(
                    allowed=False,
                    reasons=["AMS 2 Pro requires whole degrees (30–65 °C) and hours (1–24)."],
                )
                self._on_start_ams_drying_blocked(
                    temp_c=temp_c, duration_h=duration_h, gate=gate
                )
            elif ams_id is not None and (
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


__all__ = [
    "PrinterAdapter",
    "TelemetryListener",
    "sanitize_remote_plate_name",
    "submitted_job_name",
    "valid_dry_settings",
]
