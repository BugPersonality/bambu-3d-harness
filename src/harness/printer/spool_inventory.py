"""Spool inventory backends (Spoolman HTTP + atomic local JSON fallback) and consumption ledger.

Supports multi-AMS configurations across slots ``1..16`` (up to 4 AMS units) plus the
external spool holder (``vt_tray = 254``). Local fallback persistence is strictly stored
outside the git repository under ``~/.local/share/3d-harness/spools.json`` with ``0o700``
directory permissions, ``0o600`` file permissions, exclusive ``fcntl.flock`` locking, and
atomic ``os.replace`` writes.

Early-stop deduction safety invariant:
When a print terminates before completion (``progress_pct < 100.0``), filament deduction
is prorated strictly across trays observed active (``active_trays``). Untouched loaded
trays are never charged.
"""

from __future__ import annotations

import fcntl
import json
import math
import os
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Final, Protocol, runtime_checkable
from urllib.parse import urlparse

import httpx
from pydantic import Field, field_validator, model_validator

from harness.contracts import HarnessModel, normalize_material_id, utc_now
from harness.io_atomic import atomic_write_text

MIN_AMS_SLOT: Final[int] = 1
MAX_AMS_SLOT: Final[int] = 16
VT_TRAY_SLOT: Final[int] = 254
SPOOLMAN_URL_ENV: Final[str] = "HARNESS_SPOOLMAN_URL"
LOCAL_SPOOL_STORE_ENV: Final[str] = "HARNESS_SPOOL_STORE_PATH"
DEFAULT_SPOOLMAN_TIMEOUT_S: Final[float] = 3.0
_STORE_SCHEMA_VERSION: Final[int] = 2
Amount = Annotated[float, Field(ge=0, allow_inf_nan=False)]


def is_valid_ams_slot(slot: int) -> bool:
    """Return True iff ``slot`` is a valid multi-AMS slot (``1..16``) or ``vt_tray`` (``254``)."""
    if isinstance(slot, bool):
        return False
    try:
        s = int(slot)
    except (TypeError, ValueError):
        return False
    return (MIN_AMS_SLOT <= s <= MAX_AMS_SLOT) or s == VT_TRAY_SLOT


def validate_ams_slot(slot: int) -> int:
    """Validate and return an AMS slot index (``1..16``) or external ``vt_tray`` (``254``)."""
    if isinstance(slot, bool):
        raise ValueError(f"AMS slot must be an integer in 1..16 or 254 (vt_tray), got {slot!r}")
    s = int(slot)
    if not is_valid_ams_slot(s):
        raise ValueError(f"AMS slot must be in 1..16 or 254 (vt_tray), got {s}")
    return s


def ams_slot_to_unit_and_tray(slot: int) -> tuple[int, int]:
    """Map 1-based global slot (``1..16`` or ``254``) to ``(ams_id, tray_id)``."""
    s = validate_ams_slot(slot)
    if s == VT_TRAY_SLOT:
        return (255, VT_TRAY_SLOT)
    zero_based = s - 1
    return (zero_based // 4, zero_based % 4)


def unit_and_tray_to_ams_slot(ams_id: int, tray_id: int) -> int:
    """Map Bambu MQTT ``(ams_id, tray_id)`` to 1-based global slot (``1..16`` or ``254``)."""
    if tray_id == VT_TRAY_SLOT:
        return VT_TRAY_SLOT
    if not (0 <= ams_id <= 3):
        raise ValueError(f"ams_id must be in 0..3 for multi-AMS mapping, got {ams_id}")
    if not (0 <= tray_id <= 3):
        raise ValueError(f"tray_id must be in 0..3 (or 254 for vt_tray), got {tray_id}")
    return (ams_id * 4) + tray_id + 1


def default_local_spool_store_path() -> Path:
    """Return the default untracked local spool store path outside the git repository."""
    env_override = os.environ.get(LOCAL_SPOOL_STORE_ENV, "").strip()
    if env_override:
        return Path(env_override).expanduser().resolve()
    return (Path.home() / ".local" / "share" / "3d-harness" / "spools.json").resolve()


class Reservation(HarnessModel):
    plate_sha256: str
    slots: list[int]
    required_g: Amount


class Consumption(HarnessModel):
    grams: Amount | None
    cost_rub: Amount | None = None
    purchase_rub: Amount | None = None
    purchase_net_g: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    recorded_at: datetime = Field(default_factory=utc_now)


class SpoolRecord(HarnessModel):
    """Canonical filament spool inventory record across Spoolman and local JSON stores."""

    spool_id: str = Field(min_length=1)
    material_id: str = Field(default="pla_basic", min_length=1)
    vendor: str = "Bambu Lab"
    name: str = ""
    color_name: str = ""
    color_hex: str = Field(default="#D9DEE6", pattern=r"^#[0-9a-fA-F]{6}([0-9a-fA-F]{2})?$")
    remaining_weight_g: Amount | None = None
    upper_weight_g: Amount | None = None
    interval_width_g: Amount | None = None
    initial_weight_g: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    used_weight_g: Amount = 0
    price_rub: Amount | None = None
    tare_g: Amount | None = None
    stock_source: str = "unknown"
    stock_at: datetime | None = None
    filament_id: int | None = Field(default=None, gt=0)
    reservations: dict[str, Reservation] = Field(default_factory=dict)
    consumption: dict[str, Consumption] = Field(default_factory=dict)
    ams_slot: int | None = None
    tray_uuid: str | None = None
    archived: bool = False
    extra: dict[str, Any] = Field(default_factory=dict)
    updated_at: datetime | None = None

    @field_validator("material_id")
    @classmethod
    def _normalize_material(cls, value: str) -> str:
        return normalize_material_id(value)

    @field_validator("ams_slot")
    @classmethod
    def _check_ams_slot(cls, value: int | None) -> int | None:
        if value is None:
            return None
        return validate_ams_slot(value)

    @field_validator("tray_uuid")
    @classmethod
    def _clean_uuid(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None

    @model_validator(mode="after")
    def _sync_weights(self) -> SpoolRecord:
        low, high = self.remaining_weight_g, self.upper_weight_g
        if high is not None and (low is None or high < low):
            raise ValueError("Invalid remaining weight interval")
        if self.initial_weight_g is not None and (high or low or 0) > self.initial_weight_g:
            raise ValueError("Remaining weight exceeds original net weight")
        return self

    @property
    def needs_reconciliation(self) -> bool:
        return any(event.grams is None for event in self.consumption.values())

    @property
    def stock_uncertain(self) -> bool:
        # A newer weighing settles stock but cannot tell us each aborted job's share.
        return self.stock_source == "legacy_unverified" or any(
            event.grams is None and (not self.stock_at or event.recorded_at >= self.stock_at)
            for event in self.consumption.values()
        )

    def apply_delta(self, grams: float) -> None:
        """Preserve the measured interval even when its lower end hits zero."""
        if self.remaining_weight_g is not None:
            if self.upper_weight_g is None:
                self.remaining_weight_g = max(0, round(self.remaining_weight_g - grams, 4))
            else:
                if self.interval_width_g is None:
                    self.interval_width_g = self.upper_weight_g - self.remaining_weight_g
                self.upper_weight_g = max(0, round(self.upper_weight_g - grams, 4))
                self.remaining_weight_g = max(
                    0, round(self.upper_weight_g - self.interval_width_g, 4)
                )
        self.used_weight_g = max(0, round(self.used_weight_g + grams, 4))
        self.updated_at = utc_now()


class SpoolConsumptionEvent(HarnessModel):
    """Per-slot filament deduction outcome for a single print job."""

    ams_slot: int
    spool_id: str | None = None
    tray_uuid: str | None = None
    planned_grams: float = Field(ge=0.0)
    deducted_grams: float = Field(ge=0.0)
    remaining_weight_g: float | None = Field(default=None, ge=0.0)
    was_active: bool = True
    applied: bool = False
    skipped_reason: str | None = None

    @field_validator("ams_slot")
    @classmethod
    def _check_slot(cls, value: int) -> int:
        return validate_ams_slot(value)


class SpoolDeductionResult(HarnessModel):
    """Aggregated result of :func:`deduct_print_consumption` across all planned trays."""

    ok: bool
    backend: str
    progress_pct: float = Field(ge=0.0, le=100.0)
    early_stop: bool
    needs_reconciliation: bool = False
    total_planned_grams: float = Field(ge=0.0)
    total_deducted_grams: float = Field(ge=0.0)
    events: list[SpoolConsumptionEvent] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


@runtime_checkable
class SpoolInventoryBackend(Protocol):
    """Uniform protocol implemented by Spoolman REST and local JSON spool stores."""

    @property
    def backend_name(self) -> str: ...

    def is_available(self) -> bool: ...

    def list_spools(self, *, include_archived: bool = False) -> list[SpoolRecord]: ...

    def get_spool(self, spool_id: str) -> SpoolRecord | None: ...

    def find_spool_by_slot(self, ams_slot: int) -> SpoolRecord | None: ...

    def find_spool_by_uuid(self, tray_uuid: str) -> SpoolRecord | None: ...

    def upsert_spool(self, spool: SpoolRecord) -> SpoolRecord: ...

    def consume_spool(
        self,
        spool_id: str,
        used_grams: float,
        *,
        note: str | None = None,
    ) -> SpoolRecord: ...


def _decode_spoolman_extra_value(raw: Any) -> Any:
    """Decode Spoolman ``extra`` values which are frequently JSON-encoded strings."""
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return text
    return raw


def _normalize_hex_color(raw: Any, fallback: str = "#D9DEE6") -> str:
    """Normalize a 6- or 8-char hex string (with or without leading ``#``) to ``#RRGGBB``."""
    if not isinstance(raw, str):
        return fallback
    cleaned = raw.strip().lstrip("#")
    if len(cleaned) in (6, 8) and all(ch in "0123456789abcdefABCDEF" for ch in cleaned):
        return f"#{cleaned.upper()}"
    return fallback


def _parse_spoolman_spool(payload: Mapping[str, Any]) -> SpoolRecord:
    """Convert a Spoolman ``/api/v1/spool`` JSON object into a :class:`SpoolRecord`."""
    raw_id = payload.get("id")
    if raw_id is None:
        raise ValueError("Spoolman payload missing required 'id' field")

    filament = payload.get("filament")
    filament_map: Mapping[str, Any] = filament if isinstance(filament, Mapping) else {}
    vendor_obj = filament_map.get("vendor")
    vendor_name = (
        str(vendor_obj.get("name", "Bambu Lab")) if isinstance(vendor_obj, Mapping) else "Bambu Lab"
    )

    raw_extra = payload.get("extra")
    extra_decoded: dict[str, Any] = {}
    if isinstance(raw_extra, Mapping):
        for k, v in raw_extra.items():
            extra_decoded[str(k)] = _decode_spoolman_extra_value(v)

    ams_slot: int | None = None
    for slot_key in ("ams_slot", "slot", "tray_slot"):
        candidate = extra_decoded.get(slot_key)
        if candidate is not None:
            try:
                parsed_slot = int(candidate)
            except (TypeError, ValueError):
                continue
            if is_valid_ams_slot(parsed_slot):
                ams_slot = parsed_slot
                break

    tray_uuid: str | None = None
    for uuid_key in ("tray_uuid", "bambu_tray_uuid", "rfid_uid", "uuid"):
        candidate = extra_decoded.get(uuid_key)
        if isinstance(candidate, str) and candidate.strip():
            tray_uuid = candidate.strip()
            break

    net = payload.get("initial_weight") or filament_map.get("weight")
    initial_w = float(net) if net and float(net) > 0 else None
    used_w = max(0.0, float(payload.get("used_weight") or 0.0))
    remaining_raw = payload.get("remaining_weight")
    if remaining_raw is not None:
        remaining_w = max(0.0, float(remaining_raw))
    elif initial_w is not None and payload.get("used_weight") is not None:
        remaining_w = max(0.0, initial_w - used_w)
    else:
        remaining_w = None

    material_raw = str(filament_map.get("material") or filament_map.get("name") or "unknown")
    color_hex = _normalize_hex_color(filament_map.get("color_hex"))
    name = str(filament_map.get("name") or "")
    color_name = str(extra_decoded.get("color_name") or name)

    updated_at: datetime | None = None
    for ts_key in ("last_used", "registered"):
        ts_val = payload.get(ts_key)
        if isinstance(ts_val, str) and ts_val.strip():
            try:
                updated_at = datetime.fromisoformat(ts_val.replace("Z", "+00:00"))
                break
            except ValueError:
                continue

    return SpoolRecord(
        spool_id=str(raw_id),
        material_id=material_raw,
        vendor=vendor_name,
        name=name,
        color_name=color_name,
        color_hex=color_hex,
        remaining_weight_g=remaining_w,
        initial_weight_g=initial_w,
        filament_id=filament_map.get("id"),
        tare_g=payload.get("spool_weight"),
        stock_source="spoolman" if remaining_w is not None else "unknown",
        stock_at=updated_at,
        used_weight_g=used_w,
        ams_slot=ams_slot,
        tray_uuid=tray_uuid,
        archived=bool(payload.get("archived", False)),
        extra=extra_decoded,
        updated_at=updated_at,
    )


def _validate_http_base_url(base_url: str) -> str:
    cleaned = base_url.strip().rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(
            f"Invalid Spoolman base URL {base_url!r}: expected http:// or https:// URL"
        )
    return cleaned


class SpoolmanHttpAdapter:
    """Primary REST spool inventory client targeting Spoolman ``/api/v1/spool``."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        timeout_s: float = DEFAULT_SPOOLMAN_TIMEOUT_S,
        client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        raw_url = base_url if base_url is not None else os.environ.get(SPOOLMAN_URL_ENV, "")
        if not raw_url.strip():
            raise ValueError(f"Spoolman base URL not provided and {SPOOLMAN_URL_ENV} is unset")
        if timeout_s <= 0.0:
            raise ValueError(f"timeout_s must be positive, got {timeout_s}")

        self._base_url = _validate_http_base_url(raw_url)
        self._timeout_s = float(timeout_s)
        self._owns_client = client is None
        self._client = client or httpx.Client(
            base_url=self._base_url,
            timeout=self._timeout_s,
            transport=transport,
        )

    @property
    def backend_name(self) -> str:
        return "spoolman"

    @property
    def base_url(self) -> str:
        return self._base_url

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> SpoolmanHttpAdapter:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _url(self, path: str) -> str:
        rel = path if path.startswith("/") else f"/{path}"
        return f"{self._base_url}{rel}"

    def is_available(self) -> bool:
        """Probe Spoolman readiness safely without raising on network failures."""
        for probe_path in ("/api/v1/health", "/api/v1/info", "/api/v1/spool"):
            try:
                resp = self._client.get(self._url(probe_path), timeout=self._timeout_s)
            except (httpx.HTTPError, OSError):
                return False
            if resp.status_code == 200:
                return True
            if resp.status_code not in {404, 405}:
                return False
        return False

    def list_spools(self, *, include_archived: bool = False) -> list[SpoolRecord]:
        params = {"allow_archived": "true"} if include_archived else {}
        resp = self._client.get(
            self._url("/api/v1/spool"),
            params=params,
            timeout=self._timeout_s,
        )
        resp.raise_for_status()
        raw_items = resp.json()
        if not isinstance(raw_items, list):
            raise ValueError("Spoolman /api/v1/spool returned non-list payload")
        records = [_parse_spoolman_spool(item) for item in raw_items if isinstance(item, Mapping)]
        if not include_archived:
            records = [r for r in records if not r.archived]
        return records

    def get_spool(self, spool_id: str) -> SpoolRecord | None:
        clean_id = str(spool_id).strip()
        if not clean_id:
            return None
        resp = self._client.get(
            self._url(f"/api/v1/spool/{clean_id}"),
            timeout=self._timeout_s,
        )
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, Mapping):
            raise ValueError(f"Spoolman /api/v1/spool/{clean_id} returned non-object payload")
        return _parse_spoolman_spool(data)

    def find_spool_by_slot(self, ams_slot: int) -> SpoolRecord | None:
        slot = validate_ams_slot(ams_slot)
        for spool in self.list_spools(include_archived=False):
            if spool.ams_slot == slot:
                return spool
        return None

    def find_spool_by_uuid(self, tray_uuid: str) -> SpoolRecord | None:
        needle = tray_uuid.strip().lower()
        if not needle:
            return None
        for spool in self.list_spools(include_archived=False):
            if spool.tray_uuid and spool.tray_uuid.strip().lower() == needle:
                return spool
        return None

    def upsert_spool(self, spool: SpoolRecord) -> SpoolRecord:
        extra_payload: dict[str, str] = {str(k): json.dumps(v) for k, v in spool.extra.items()}
        if spool.ams_slot is not None:
            extra_payload["ams_slot"] = json.dumps(spool.ams_slot)
        if spool.tray_uuid is not None:
            extra_payload["tray_uuid"] = json.dumps(spool.tray_uuid)
        if spool.color_name:
            extra_payload["color_name"] = json.dumps(spool.color_name)

        body: dict[str, Any] = {
            "archived": spool.archived,
            "extra": extra_payload,
        }
        if spool.initial_weight_g is not None:
            body["initial_weight"] = round(spool.initial_weight_g, 3)
        if spool.remaining_weight_g is not None:
            if spool.upper_weight_g is not None or spool.needs_reconciliation:
                raise ValueError("Reconcile remaining weight before updating Spoolman")
            body["remaining_weight"] = round(spool.remaining_weight_g, 3)
        elif spool.used_weight_g:
            body["used_weight"] = round(spool.used_weight_g, 3)
        if spool.filament_id is not None:
            body["filament_id"] = spool.filament_id
        existing = self.get_spool(spool.spool_id) if spool.spool_id.isdecimal() else None
        if existing is not None:
            resp = self._client.patch(
                self._url(f"/api/v1/spool/{spool.spool_id}"),
                json=body,
                timeout=self._timeout_s,
            )
        else:
            if spool.filament_id is None:
                raise ValueError("Creating a Spoolman spool requires filament_id")
            resp = self._client.post(
                self._url("/api/v1/spool"),
                json=body,
                timeout=self._timeout_s,
            )
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, Mapping):
            raise ValueError("Spoolman upsert returned non-object payload")
        return _parse_spoolman_spool(data)

    def consume_spool(
        self,
        spool_id: str,
        used_grams: float,
        *,
        note: str | None = None,
    ) -> SpoolRecord:
        if not math.isfinite(used_grams) or used_grams < 0.0:
            raise ValueError(f"used_grams must be non-negative, got {used_grams}")
        clean_id = str(spool_id).strip()
        if not clean_id:
            raise ValueError("spool_id must not be empty")
        if used_grams == 0.0:
            existing = self.get_spool(clean_id)
            if existing is None:
                raise KeyError(f"Spool {clean_id!r} not found in Spoolman")
            return existing

        payload: dict[str, Any] = {"use_weight": round(float(used_grams), 4)}
        resp = self._client.put(
            self._url(f"/api/v1/spool/{clean_id}/use"),
            json=payload,
            timeout=self._timeout_s,
        )
        if resp.status_code == 404:
            raise KeyError(f"Spool {clean_id!r} not found in Spoolman")
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, Mapping):
            raise ValueError(f"Spoolman /api/v1/spool/{clean_id}/use returned non-object payload")
        return _parse_spoolman_spool(data)


class LocalJsonSpoolStore:
    """Atomic, flock-serialized JSON spool store kept strictly outside the git repository."""

    def __init__(self, store_path: Path | str | None = None) -> None:
        resolved = (
            Path(store_path).expanduser().resolve()
            if store_path is not None
            else default_local_spool_store_path()
        )
        self._store_path = resolved
        self._lock_path = resolved.parent / f".{resolved.name}.lock"

    @property
    def backend_name(self) -> str:
        return "local_json"

    @property
    def store_path(self) -> Path:
        return self._store_path

    def is_available(self) -> bool:
        return True

    def _ensure_private_dir(self) -> None:
        parent = self._store_path.parent
        parent.mkdir(mode=0o700, parents=True, exist_ok=True)

    @contextmanager
    def _locked(self) -> Iterator[None]:
        self._ensure_private_dir()
        fd = os.open(str(self._lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            os.fchmod(fd, 0o600)
            fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def snapshot(self) -> dict[str, SpoolRecord]:
        """One atomic file generation, without creating directories or a lock file."""
        if not self._store_path.is_file():
            return {}
        raw_text = self._store_path.read_text(encoding="utf-8")
        data = json.loads(raw_text)
        if not isinstance(data, Mapping) or data.get("schema_version", 1) not in (
            1,
            _STORE_SCHEMA_VERSION,
        ):
            raise ValueError(f"Corrupt spool store JSON (expected object): {self._store_path}")
        raw_spools = data.get("spools")
        if not isinstance(raw_spools, list):
            raise ValueError(f"Corrupt spool store JSON ('spools' not list): {self._store_path}")
        out: dict[str, SpoolRecord] = {}
        for item in raw_spools:
            rec = SpoolRecord.model_validate(item)
            if data.get("schema_version", 1) == 1:
                # v1 may have inferred the net and remaining grams from a default 1 kg.
                rec.stock_source = "legacy_unverified"
                if rec.initial_weight_g is not None:
                    rec.extra["legacy_net_hint_g"] = rec.initial_weight_g
                    rec.initial_weight_g = None
            if rec.spool_id in out:
                raise ValueError(f"Duplicate spool {rec.spool_id}")
            out[rec.spool_id] = rec
        return out

    @contextmanager
    def edit(self) -> Iterator[dict[str, SpoolRecord]]:
        """Commit a complete multi-spool operation or leave the previous snapshot intact."""
        with self._locked():
            records = self.snapshot()
            yield records
            self._write_records_unlocked(records)

    def _write_records_unlocked(self, records: Mapping[str, SpoolRecord]) -> None:
        self._ensure_private_dir()
        payload = {
            "schema_version": _STORE_SCHEMA_VERSION,
            "updated_at": utc_now().isoformat(),
            "spools": [
                SpoolRecord.model_validate(rec.model_dump()).model_dump(mode="json")
                for _, rec in sorted(records.items(), key=lambda kv: kv[0])
            ],
        }
        serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
        atomic_write_text(self._store_path, serialized)

    def list_spools(self, *, include_archived: bool = False) -> list[SpoolRecord]:
        records = list(self.snapshot().values())
        if not include_archived:
            records = [r for r in records if not r.archived]
        return sorted(records, key=lambda r: (r.ams_slot is None, r.ams_slot or 999, r.spool_id))

    def get_spool(self, spool_id: str) -> SpoolRecord | None:
        return self.snapshot().get(str(spool_id))

    def find_spool_by_slot(self, ams_slot: int) -> SpoolRecord | None:
        slot = validate_ams_slot(ams_slot)
        for rec in self.list_spools(include_archived=False):
            if rec.ams_slot == slot:
                return rec
        return None

    def find_spool_by_uuid(self, tray_uuid: str) -> SpoolRecord | None:
        needle = tray_uuid.strip().lower()
        if not needle:
            return None
        for rec in self.list_spools(include_archived=False):
            if rec.tray_uuid and rec.tray_uuid.strip().lower() == needle:
                return rec
        return None

    def upsert_spool(self, spool: SpoolRecord) -> SpoolRecord:
        with self.edit() as records:
            previous = records.get(spool.spool_id)
            if previous and previous.updated_at != spool.updated_at:
                raise ValueError("Stale spool update, reload first")
            # Ensure at most one active spool claims a given physical AMS slot
            if spool.ams_slot is not None and not spool.archived:
                for sid, existing in list(records.items()):
                    if sid != spool.spool_id and existing.ams_slot == spool.ams_slot:
                        records[sid] = existing.model_copy(
                            update={"ams_slot": None, "updated_at": utc_now()}
                        )
            updated = spool.model_copy(update={"updated_at": utc_now()})
            records[updated.spool_id] = updated
            return updated

    def consume_spool(
        self,
        spool_id: str,
        used_grams: float,
        *,
        note: str | None = None,
    ) -> SpoolRecord:
        return self.consume_once(spool_id, used_grams, note)[0]

    def consume_once(
        self, spool_id: str, used_grams: float, note: str | None
    ) -> tuple[SpoolRecord, bool]:
        if not math.isfinite(used_grams) or used_grams < 0.0:
            raise ValueError(f"used_grams must be non-negative, got {used_grams}")
        clean_id = str(spool_id).strip()
        with self.edit() as records:
            current = records.get(clean_id)
            if current is None:
                raise KeyError(f"Spool {clean_id!r} not found in local store {self._store_path}")
            if used_grams == 0.0:
                return current, False
            if note:
                key = f"legacy:{note}"
                prior = current.consumption.get(key)
                if prior:
                    if prior.grams != used_grams:
                        raise ValueError("Conflicting consumption for this attempt")
                    return current, False
                current.consumption[key] = Consumption(grams=used_grams)
                current.extra["last_consumption_note"] = note
            current.apply_delta(used_grams)
            return current, True


def create_default_spool_backend(
    *,
    spoolman_url: str | None = None,
    store_path: Path | str | None = None,
    timeout_s: float = DEFAULT_SPOOLMAN_TIMEOUT_S,
    client: httpx.Client | None = None,
    transport: httpx.BaseTransport | None = None,
) -> SpoolInventoryBackend:
    """Create the default spool inventory backend (Spoolman HTTP when reachable, else local JSON).

    Never raises when Spoolman is unconfigured or unreachable — falls back cleanly to
    :class:`LocalJsonSpoolStore`.
    """
    configured_url = (
        spoolman_url if spoolman_url is not None else os.environ.get(SPOOLMAN_URL_ENV, "").strip()
    )
    if configured_url:
        try:
            adapter = SpoolmanHttpAdapter(
                configured_url,
                timeout_s=timeout_s,
                client=client,
                transport=transport,
            )
            if adapter.is_available():
                return adapter
            adapter.close()
        except (ValueError, httpx.HTTPError, OSError):
            pass
    return LocalJsonSpoolStore(store_path=store_path)


def _resolve_spool_for_slot(
    backend: SpoolInventoryBackend,
    slot: int,
    *,
    slot_to_spool_id: Mapping[int, str] | None,
    slot_to_tray_uuid: Mapping[int, str] | None,
) -> tuple[SpoolRecord | None, str | None]:
    """Resolve the spool assigned to ``slot`` by explicit ID, RFID UUID, or AMS slot."""
    tray_uuid = slot_to_tray_uuid.get(slot) if slot_to_tray_uuid else None
    if slot_to_spool_id and slot in slot_to_spool_id:
        rec = backend.get_spool(slot_to_spool_id[slot])
        if rec is None or rec.archived:
            return None, tray_uuid
        if tray_uuid and (rec.tray_uuid or "").casefold() != tray_uuid.casefold():
            raise ValueError("Spool ID conflicts with tray UUID, reconcile after moving spool")
        return rec, rec.tray_uuid or tray_uuid
    if tray_uuid:
        matching = [
            s
            for s in backend.list_spools()
            if (s.tray_uuid or "").casefold() == tray_uuid.casefold()
        ]
        if len(matching) > 1:
            raise ValueError("Multiple spools claim the same tray UUID")
        return (matching[0] if matching else None), tray_uuid
    rec = backend.find_spool_by_slot(slot)
    if rec is not None:
        return rec, rec.tray_uuid or tray_uuid
    return None, tray_uuid


def deduct_print_consumption(
    backend: SpoolInventoryBackend,
    planned_grams_by_slot: Mapping[int, float],
    *,
    progress_pct: float = 100.0,
    active_trays: Iterable[int] | None = None,
    slot_to_spool_id: Mapping[int, str] | None = None,
    slot_to_tray_uuid: Mapping[int, str] | None = None,
    note: str | None = None,
) -> SpoolDeductionResult:
    """Deduct filament consumption for a completed or early-stopped print job.

    Multi-AMS & early-stop rules:
    - Accepts AMS slots ``1..16`` (up to 4 AMS units) and external ``vt_tray=254``.
    - When ``progress_pct < 100.0`` (early stop / cancel / failure), deduction is prorated
      strictly across trays listed in ``active_trays`` (``planned_grams * progress_pct / 100``).
      Untouched loaded trays are NEVER charged.
    - If ``progress_pct < 100.0`` and ``active_trays`` is ``None`` or empty, no tray is
      charged (fail-safe against blind guesswork) and a warning is emitted.
    """
    if not (0.0 <= progress_pct <= 100.0):
        raise ValueError(f"progress_pct must be between 0 and 100, got {progress_pct}")

    validated_planned: dict[int, float] = {}
    for raw_slot, grams in planned_grams_by_slot.items():
        slot = validate_ams_slot(raw_slot)
        grams_f = float(grams)
        if not math.isfinite(grams_f) or grams_f < 0.0:
            raise ValueError(f"Planned grams for slot {slot} must be non-negative, got {grams_f}")
        validated_planned[slot] = grams_f

    active_set: set[int] | None = None
    if active_trays is not None:
        active_set = {validate_ams_slot(s) for s in active_trays}

    early_stop = progress_pct < 100.0
    ratio = progress_pct / 100.0

    events: list[SpoolConsumptionEvent] = []
    warnings: list[str] = []
    errors: list[str] = []

    if early_stop and not active_set:
        warnings.append(
            "early_stop_without_active_trays: print stopped at "
            f"{progress_pct:.1f}% with no observed active_trays; zero filament deducted "
            "to avoid charging untouched spools."
        )
    elif early_stop:
        warnings.append("Partial progress is an estimate. Reconcile consumption by weighing.")

    total_planned = round(sum(validated_planned.values()), 4)
    total_deducted = 0.0

    for slot in sorted(validated_planned.keys()):
        planned_g = validated_planned[slot]
        tray_uuid = slot_to_tray_uuid.get(slot) if slot_to_tray_uuid else None

        if early_stop:
            was_active = bool(active_set and slot in active_set)
        elif active_set is not None:
            was_active = slot in active_set
        else:
            was_active = True

        if not was_active:
            events.append(
                SpoolConsumptionEvent(
                    ams_slot=slot,
                    tray_uuid=tray_uuid,
                    planned_grams=planned_g,
                    deducted_grams=0.0,
                    was_active=False,
                    applied=False,
                    skipped_reason="untouched_loaded_tray",
                )
            )
            continue

        deduct_g = round(planned_g * ratio, 4)
        if deduct_g <= 0.0:
            events.append(
                SpoolConsumptionEvent(
                    ams_slot=slot,
                    tray_uuid=tray_uuid,
                    planned_grams=planned_g,
                    deducted_grams=0.0,
                    was_active=True,
                    applied=False,
                    skipped_reason="zero_consumption",
                )
            )
            continue

        try:
            spool, resolved_uuid = _resolve_spool_for_slot(
                backend,
                slot,
                slot_to_spool_id=slot_to_spool_id,
                slot_to_tray_uuid=slot_to_tray_uuid,
            )
        except (httpx.HTTPError, OSError, ValueError) as exc:
            errors.append(f"Failed resolving spool for slot {slot}: {exc}")
            events.append(
                SpoolConsumptionEvent(
                    ams_slot=slot,
                    tray_uuid=tray_uuid,
                    planned_grams=planned_g,
                    deducted_grams=0.0,
                    was_active=True,
                    applied=False,
                    skipped_reason="backend_error",
                )
            )
            continue

        if spool is None:
            warnings.append(
                f"No spool record mapped to active slot {slot}; skipped {deduct_g:.2f} g"
            )
            events.append(
                SpoolConsumptionEvent(
                    ams_slot=slot,
                    tray_uuid=resolved_uuid,
                    planned_grams=planned_g,
                    deducted_grams=0.0,
                    was_active=True,
                    applied=False,
                    skipped_reason="spool_not_found",
                )
            )
            continue

        try:
            if isinstance(backend, LocalJsonSpoolStore):
                updated, applied = backend.consume_once(spool.spool_id, deduct_g, note)
                if not applied:
                    events.append(
                        SpoolConsumptionEvent(
                            ams_slot=slot,
                            spool_id=spool.spool_id,
                            planned_grams=planned_g,
                            deducted_grams=0,
                            remaining_weight_g=updated.remaining_weight_g,
                            skipped_reason="duplicate_attempt",
                        )
                    )
                    continue
            else:
                updated = backend.consume_spool(spool.spool_id, deduct_g, note=note)
        except (httpx.HTTPError, OSError, KeyError, ValueError) as exc:
            errors.append(f"Failed deducting {deduct_g:.2f} g from spool {spool.spool_id}: {exc}")
            events.append(
                SpoolConsumptionEvent(
                    ams_slot=slot,
                    spool_id=spool.spool_id,
                    tray_uuid=resolved_uuid,
                    planned_grams=planned_g,
                    deducted_grams=0.0,
                    remaining_weight_g=spool.remaining_weight_g,
                    was_active=True,
                    applied=False,
                    skipped_reason="backend_error",
                )
            )
            continue

        if updated.remaining_weight_g is not None and updated.remaining_weight_g <= 0.0:
            warnings.append(
                f"Spool {updated.spool_id} (slot {slot}) reached 0.0 g remaining weight"
            )
        total_deducted = round(total_deducted + deduct_g, 4)
        events.append(
            SpoolConsumptionEvent(
                ams_slot=slot,
                spool_id=updated.spool_id,
                tray_uuid=updated.tray_uuid or resolved_uuid,
                planned_grams=planned_g,
                deducted_grams=deduct_g,
                remaining_weight_g=updated.remaining_weight_g,
                was_active=True,
                applied=True,
                skipped_reason=None,
            )
        )

    return SpoolDeductionResult(
        ok=len(errors) == 0,
        backend=backend.backend_name,
        progress_pct=float(progress_pct),
        early_stop=early_stop,
        needs_reconciliation=early_stop or bool(errors) or bool(warnings),
        total_planned_grams=total_planned,
        total_deducted_grams=total_deducted,
        events=events,
        warnings=warnings,
        errors=errors,
    )


__all__ = [
    "DEFAULT_SPOOLMAN_TIMEOUT_S",
    "LOCAL_SPOOL_STORE_ENV",
    "MAX_AMS_SLOT",
    "MIN_AMS_SLOT",
    "SPOOLMAN_URL_ENV",
    "VT_TRAY_SLOT",
    "LocalJsonSpoolStore",
    "SpoolConsumptionEvent",
    "SpoolDeductionResult",
    "SpoolInventoryBackend",
    "SpoolRecord",
    "SpoolmanHttpAdapter",
    "ams_slot_to_unit_and_tray",
    "create_default_spool_backend",
    "deduct_print_consumption",
    "default_local_spool_store_path",
    "is_valid_ams_slot",
    "unit_and_tray_to_ams_slot",
    "validate_ams_slot",
]
