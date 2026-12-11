"""Deterministic event-driven Phase P5 Live Print Watchdog for Bambu Lab P2S + AMS 2 Pro.

Subscribes via :meth:`PrinterAdapter.add_telemetry_listener` (zero polling, zero LLM tokens):
- **GREEN (0 tokens):** ``stage_code == 0 and layer_num >= 1`` gating, milestone snapshots
  (``L001``, ``L003``, ``P25``, ``P50``, ``P75``, ``FINAL``), 15 m² room air timers
  (``> 2 h`` PLA window, immediate PETG-CF window + HEPA/carbon, 20 min post-print
  purification, and PETG-CF ``< 35 °C`` Textured PEI bed cooldown gate).
- **YELLOW (strictly reversible ``pause_print`` only):**
  - Immediate auto-pause on unpaused ``CRITICAL`` (``0001``) HMS, non-cancel
    ``print_error_code`` (excluding ``0300_400C``), clumping HMS
    (``0C00_0300_0002_001C`` / ``0C00_0300_0002_000E``), thermistor rail fault,
    or sustained thermal excursion (``> 15 °C`` nozzle ``> 30 s``, ``> 10 °C`` bed
    ``> 45 s`` while printing).
  - Multi-frame ``VERIFYING`` state machine for spaghetti HMS / Edge CV: captures
    2–3 distinct confirming frames separated by ``verify_interval_s`` (default 25 s);
    **NEVER pauses on a single frame**.
- Auto-finalizes ``prints/pNNN/telemetry.json`` (:class:`PrintTelemetryLog`) and
  ``prints/pNNN/snapshots/index.json`` on ``FINISH`` / ``FAILED`` / ``IDLE`` or ``stop()``.
"""

from __future__ import annotations

import contextlib
import json
import logging
import queue
import threading
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any, Final, Literal

from pydantic import ValidationError

from harness.config import PRINT_ID_RE, PrintFiles, ProjectFiles, get_watchdog_advisory_only
from harness.contracts import (
    AirQualityTimerState,
    EdgeCvVerdict,
    HmsAlert,
    LedgerEntry,
    PlateObjectInfo,
    PrinterConnectionMode,
    PrinterRunState,
    PrinterTelemetrySnapshot,
    PrintMonitorStatus,
    PrintTelemetryLog,
    PrintTelemetrySample,
    PrintWatchdogConfig,
    ProjectPhase,
    Severity,
    StagedPrintTicket,
    WatchdogEvent,
    WatchdogHealth,
    WatchdogMilestoneSnapshot,
    utc_now,
)
from harness.io_atomic import atomic_write_text, flock_directory, sha256_file
from harness.printer.base import PrinterAdapter, submitted_job_name
from harness.printer.edge_cv import (
    EdgeDefectDetector,
    EwmaDefectSmoother,
    NoOpEdgeDefectDetector,
)
from harness.printer.submission import read_print_ticket
from harness.printer.telemetry import (
    CAMERA_DEGRADED_HMS_CODES,
    CLUMPING_HMS_CODES,
    FAULT_STAGE_CODES,
    PLATE_MARKER_HMS_CODES,
    SPAGHETTI_HMS_CODES,
    USER_CANCEL_PRINT_ERROR_CODE,
    USER_PAUSE_STAGE_CODES,
    decode_print_error,
)
from harness.project import append_ledger, update_project_state

logger = logging.getLogger(__name__)

# Frozen P5 thresholds (Section 8)
NOZZLE_DEVIATION_THRESHOLD_C: Final[float] = 15.0
NOZZLE_SUSTAINED_SECONDS: Final[float] = 30.0
NOZZLE_MIN_MONITORED_TARGET_C: Final[float] = 170.0
NOZZLE_RAIL_MIN_C: Final[float] = 5.0
NOZZLE_RAIL_MAX_C: Final[float] = 310.0

BED_DEVIATION_THRESHOLD_C: Final[float] = 10.0
BED_SUSTAINED_SECONDS: Final[float] = 45.0
BED_MIN_MONITORED_TARGET_C: Final[float] = 40.0

DEFAULT_VERIFY_INTERVAL_S: Final[float] = 25.0  # within 20-45 s window
DEFAULT_VERIFY_REQUIRED_FRAMES: Final[int] = 2  # 2-3 confirming frames; NEVER 1
DEFAULT_CV_SAMPLE_INTERVAL_S: Final[float] = 15.0

PLA_WINDOW_THRESHOLD_S: Final[int] = 7200  # 2 hours
POST_PRINT_PURIFY_TARGET_S: Final[int] = 1200  # 20 minutes HEPA H13 + carbon
PETG_CF_SAFE_REMOVE_TEMP_C: Final[float] = 35.0

MAX_TEMP_HISTORY_POINTS: Final[int] = 60
MAX_TELEMETRY_SAMPLES: Final[int] = 360
MAX_EVENTS_RETAINED: Final[int] = 100
_WATCHDOG_QUEUE_MAXSIZE: Final[int] = 128

_RESUME_BLOCKING_FAULT_STAGES: Final[frozenset[int]] = FAULT_STAGE_CODES - {6}
_TERMINAL_STATES: Final[frozenset[PrinterRunState]] = frozenset(
    {PrinterRunState.FINISH, PrinterRunState.FAILED}
)


def _classify_material_profile(
    material_ids: list[str],
) -> Literal["pla_basic", "petg_cf", "other"]:
    joined = " ".join(m.strip().lower() for m in material_ids)
    if "petg" in joined or "cf" in joined:
        return "petg_cf"
    if "pla" in joined:
        return "pla_basic"
    return "other"


def _infer_hms_defect_tag(code: str) -> str | None:
    if code in SPAGHETTI_HMS_CODES:
        return "spaghetti"
    if code == "0C00_0300_0002_001C" or code == "0300_1300_0002_0001":
        return "nozzle_clumping"
    if code == "0C00_0300_0002_000E":
        return "nozzle_clog"
    if code in CAMERA_DEGRADED_HMS_CODES:
        return "camera_degraded"
    if code in PLATE_MARKER_HMS_CODES:
        return "build_plate_marker"
    if code.startswith(("0300_0100_0001_", "0300_0200_0001_")):
        return "thermal_anomaly"
    if code.startswith("0700_2") and code.endswith("_0009"):
        return "nozzle_clog"
    if code.startswith(("0700_8010_", "0700_4000_", "0700_0100_")) or (
        code.startswith("0700_2") and code.endswith(("_0003", "_0004"))
    ):
        return "ams_tangle"
    return None


def matches_print_job(ticket: StagedPrintTicket, telemetry: PrinterTelemetrySnapshot) -> bool:
    """Local pNNN IDs repeat across projects. A submission alone is not a running job."""
    status = "simulated" if telemetry.mode is PrinterConnectionMode.MOCK else "started"
    return (
        ticket.status == status
        and telemetry.online
        and telemetry.active_job_name == submitted_job_name(ticket)
    )


def _bed_safe(completed: bool, telemetry: PrinterTelemetrySnapshot | None) -> bool:
    return (
        completed
        and telemetry is not None
        and telemetry.online
        and telemetry.state is PrinterRunState.FINISH
        and 0 < telemetry.bed_temp_c < PETG_CF_SAFE_REMOVE_TEMP_C
    )


class PrintWatchdog:
    """Event-driven Phase P5 Live Print Watchdog subscribed to a :class:`PrinterAdapter`."""

    def __init__(
        self,
        adapter: PrinterAdapter,
        project_dir: Path,
        ticket: StagedPrintTicket,
        *,
        detector: EdgeDefectDetector | None = None,
        clock: Callable[[], float] | None = None,
        now_fn: Callable[[], datetime] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        advisory_only: bool | None = None,
        config: PrintWatchdogConfig | None = None,
        verify_interval_s: float = DEFAULT_VERIFY_INTERVAL_S,
        verify_required_frames: int = DEFAULT_VERIFY_REQUIRED_FRAMES,
        cv_sample_interval_s: float = DEFAULT_CV_SAMPLE_INTERVAL_S,
        nozzle_sustained_s: float = NOZZLE_SUSTAINED_SECONDS,
        bed_sustained_s: float = BED_SUSTAINED_SECONDS,
        led_warmup_s: float = 0.0,
    ) -> None:
        if verify_required_frames < 2:
            raise ValueError(
                f"verify_required_frames must be >= 2 (never pause on 1 frame), "
                f"got {verify_required_frames}"
            )
        self._adapter = adapter
        self._project_dir = project_dir.resolve()
        self._ticket = ticket
        self._submitted_name = submitted_job_name(ticket) if ticket.status == "submitted" else None
        self._project_id = project_dir.resolve().name
        self._print_id = ticket.ticket_id
        self._print_dir = self._project_dir / ProjectFiles.PRINTS_DIR / self._print_id
        self._snapshots_dir = self._print_dir / PrintFiles.SNAPSHOTS_DIR
        self._detector: EdgeDefectDetector = detector or NoOpEdgeDefectDetector()
        self._clock: Callable[[], float] = clock or time.monotonic
        self._now_fn: Callable[[], datetime] = now_fn or utc_now
        self._sleep_fn: Callable[[float], None] = sleep_fn or time.sleep
        if advisory_only is not None:
            self._advisory_only = bool(advisory_only)
        elif config is not None:
            self._advisory_only = bool(config.advisory_only)
        else:
            self._advisory_only = get_watchdog_advisory_only()
        self._verify_interval_s = max(0.0, float(verify_interval_s))
        self._verify_required_frames = int(verify_required_frames)
        self._cv_sample_interval_s = max(0.0, float(cv_sample_interval_s))
        self._nozzle_sustained_s = max(0.0, float(nozzle_sustained_s))
        self._bed_sustained_s = max(0.0, float(bed_sustained_s))
        self._led_warmup_s = max(0.0, float(led_warmup_s))

        self._lock = threading.RLock()
        self._process_lock = threading.Lock()
        self._idle_cond = threading.Condition()
        self._dispatch_queue: queue.Queue[PrinterTelemetrySnapshot | None] = queue.Queue(
            maxsize=_WATCHDOG_QUEUE_MAXSIZE
        )
        self._worker_thread: threading.Thread | None = None
        self._pending_count: int = 0
        self._dispatch_closed: bool = False
        self._suppress_reentrant_depth = 0
        self._subscribed = False
        self._active = False
        self._finalized = False
        self._has_seen_active_state = False

        self._material_profile = _classify_material_profile(list(ticket.material_ids))
        self._smoother = EwmaDefectSmoother(material_ids=list(ticket.material_ids))
        self._edge_cv_verdict = EdgeCvVerdict(
            available=False,
            backend=self._detector.backend,
            ewma_alpha=self._smoother.alpha,
            yellow_threshold=self._smoother.yellow_threshold,
            verify_threshold=self._smoother.verify_threshold,
            required_consecutive_frames=self._smoother.required_consecutive_frames,
            status_note=(
                "Edge CV ready"
                if self._detector.backend != "none"
                else "Edge CV not configured — P2S onboard NPU + thermal watchdog active"
            ),
        )

        self._health: WatchdogHealth = WatchdogHealth.IDLE
        self._started_at: datetime | None = None
        self._started_mono: float | None = None
        self._finished_at: datetime | None = None
        self._finished_mono: float | None = None
        self._updated_at: datetime = self._now_fn()

        self._last_telemetry: PrinterTelemetrySnapshot | None = None
        self._prev_state: PrinterRunState | None = None
        self._camera_degraded: bool = False
        self._latest_snapshot_url: str | None = None
        self._latest_snapshot_sha256: str | None = None
        self._latest_snapshot_at: datetime | None = None

        self._captured_milestones: set[str] = set()
        self._milestones: list[WatchdogMilestoneSnapshot] = []
        self._verifying_frames: list[WatchdogMilestoneSnapshot] = []
        self._verifying_reason: str = ""
        self._last_verify_mono: float | None = None
        self._last_cv_eval_mono: float | None = None

        self._nozzle_excursion_start: float | None = None
        self._bed_excursion_start: float | None = None

        self._events: list[WatchdogEvent] = []
        self._event_seq: int = 0
        self._emitted_one_shots: set[str] = set()

        self._hms_codes_seen: set[str] = set()
        self._print_errors_seen: set[str] = set()
        self._inferred_defects: set[str] = set()
        self._plate_objects: list[PlateObjectInfo] = list(ticket.plate_objects)
        self._skipped_object_ids: list[int] = sorted(
            {obj.identify_id for obj in self._plate_objects if obj.skipped}
        )
        self._label_object_enabled: bool = bool(ticket.label_object_enabled)

        self._max_layer_reached: int = 0
        self._total_layers: int = 0
        self._peak_nozzle_temp_c: float = 0.0
        self._peak_bed_temp_c: float = 0.0
        self._peak_chamber_temp_c: float | None = None
        self._max_ams_humidity_pct: int | None = None
        self._pause_count: int = 0
        self._auto_pause_count: int = 0

        self._temp_history: list[tuple[int, float, float, float, float]] = []
        self._samples: list[PrintTelemetrySample] = []
        self._last_sample_mono: float | None = None
        self._telemetry_log_rel_path: str | None = None
        self._terminal_ledger_logged: bool = False

    @property
    def project_id(self) -> str:
        return self._project_id

    @property
    def print_id(self) -> str:
        return self._print_id

    @property
    def active(self) -> bool:
        with self._lock:
            return self._active

    @property
    def advisory_only(self) -> bool:
        return self._advisory_only

    @property
    def health(self) -> WatchdogHealth:
        with self._lock:
            return self._health

    def start(
        self,
        *,
        initial_telemetry: PrinterTelemetrySnapshot | None = None,
        evaluate_initial: bool = False,
    ) -> None:
        """Subscribe to live telemetry updates (0 polling, 0 LLM tokens)."""
        with self._lock:
            if self._subscribed:
                return
            self._print_dir.mkdir(parents=True, exist_ok=True)
            self._snapshots_dir.mkdir(parents=True, exist_ok=True)
            now_dt = self._now_fn()
            now_mono = self._clock()
            self._updated_at = now_dt
            self._active = True
            self._finalized = False
            self._health = WatchdogHealth.IDLE
            if initial_telemetry is not None and matches_print_job(self._ticket, initial_telemetry):
                self._started_at = now_dt
                self._started_mono = now_mono
                self._health = WatchdogHealth.PREPARING
                self._last_telemetry = initial_telemetry
                self._prev_state = initial_telemetry.state
                self._record_peaks_and_sample(initial_telemetry, now_dt, now_mono, force=True)
                if initial_telemetry.state in {
                    PrinterRunState.PREPARE,
                    PrinterRunState.RUNNING,
                    PrinterRunState.PAUSE,
                }:
                    self._has_seen_active_state = True
                if (
                    initial_telemetry.state is PrinterRunState.RUNNING
                    and initial_telemetry.stage_code == 0
                    and initial_telemetry.layer_num >= 1
                ):
                    self._health = WatchdogHealth.GREEN

            self._start_worker_thread()
            self._adapter.add_telemetry_listener(self._on_telemetry)
            self._subscribed = True

        if evaluate_initial or (self._submitted_name and initial_telemetry is not None):
            snap = initial_telemetry or self._adapter.get_telemetry()
            self.handle_telemetry(snap)

    def _start_worker_thread(self) -> None:
        with self._idle_cond:
            if self._worker_thread is not None and self._worker_thread.is_alive():
                self._dispatch_closed = False
                return
            # Clear any leftover sentinel from a previous run
            while True:
                try:
                    self._dispatch_queue.get_nowait()
                except queue.Empty:
                    break
            self._pending_count = 0
            self._dispatch_closed = False
            worker = threading.Thread(
                target=self._worker_loop,
                name=f"watchdog-{self._print_id}",
                daemon=True,
            )
            self._worker_thread = worker
            worker.start()

    def _put_sentinel_locked(self) -> None:
        while True:
            try:
                self._dispatch_queue.put_nowait(None)
                return
            except queue.Full:
                try:
                    dropped = self._dispatch_queue.get_nowait()
                    if dropped is not None:
                        self._pending_count = max(0, self._pending_count - 1)
                except queue.Empty:
                    return

    def _worker_loop(self) -> None:
        while True:
            item = self._dispatch_queue.get()
            if item is None:
                return
            try:
                with self._lock:
                    still_active = self._active
                if still_active:
                    self.handle_telemetry(item)
            except Exception:
                logger.exception("PrintWatchdog worker failed processing telemetry snapshot")
            finally:
                with self._idle_cond:
                    self._pending_count = max(0, self._pending_count - 1)
                    if self._pending_count == 0:
                        self._idle_cond.notify_all()

    def wait_idle(self, timeout: float = 5.0) -> bool:
        """Block until all queued telemetry notifications have finished processing."""
        deadline = time.monotonic() + max(0.0, float(timeout))
        with self._idle_cond:
            while self._pending_count > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return False
                self._idle_cond.wait(timeout=remaining)
            return True

    def _stop_worker(self, *, drain: bool = True, timeout: float = 5.0) -> None:
        """Unsubscribe and join the background worker strictly outside ``self._lock``."""
        with self._lock:
            if self._subscribed:
                self._adapter.remove_telemetry_listener(self._on_telemetry)
                self._subscribed = False
            if not drain:
                self._active = False

        with self._idle_cond:
            self._dispatch_closed = True
            if not drain:
                while True:
                    try:
                        dropped = self._dispatch_queue.get_nowait()
                    except queue.Empty:
                        break
                    if dropped is not None:
                        self._pending_count = max(0, self._pending_count - 1)
            worker = self._worker_thread
            if worker is not None and worker.is_alive():
                self._put_sentinel_locked()
            self._idle_cond.notify_all()

        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout=max(0.0, float(timeout)))
            with self._idle_cond:
                if not worker.is_alive():
                    self._worker_thread = None

        with self._lock:
            self._active = False

    def stop(self, *, drain: bool = True, timeout: float = 5.0) -> PrintTelemetryLog:
        """Unsubscribe from telemetry updates, drain worker cleanly, and finalize artifacts."""
        self._stop_worker(drain=drain, timeout=timeout)
        return self.finalize()

    def _on_telemetry(self, snapshot: PrinterTelemetrySnapshot) -> None:
        with self._lock:
            if self._suppress_reentrant_depth > 0 or not self._active:
                return
        with self._idle_cond:
            if self._dispatch_closed or self._worker_thread is None:
                return
            while True:
                try:
                    self._dispatch_queue.put_nowait(snapshot)
                    self._pending_count += 1
                    break
                except queue.Full:
                    try:
                        dropped = self._dispatch_queue.get_nowait()
                        if dropped is not None:
                            self._pending_count = max(0, self._pending_count - 1)
                    except queue.Empty:
                        break
            self._idle_cond.notify_all()

    def _call_adapter_suppressed(self, fn: Callable[[], Any]) -> Any:
        with self._lock:
            self._suppress_reentrant_depth += 1
        try:
            return fn()
        finally:
            with self._lock:
                self._suppress_reentrant_depth -= 1

    def _next_event_id(self) -> str:
        self._event_seq += 1
        return f"wd-{self._print_id}-{self._event_seq:04d}"

    def _add_event(
        self,
        *,
        severity: Severity,
        category: Literal[
            "spaghetti",
            "nozzle_clumping",
            "nozzle_clog",
            "thermal_anomaly",
            "ams_fault",
            "build_plate_marker",
            "camera_degraded",
            "air_quality_2h_pla",
            "air_quality_post_print",
            "petg_cf_cooldown",
            "printer_paused_fault",
            "milestone",
            "verification",
            "watchdog_auto_pause",
            "human_action",
            "other",
        ],
        title: str,
        message: str,
        hms_codes: list[str] | None = None,
        print_error_code: str | None = None,
        cv_raw_score: float | None = None,
        cv_ewma_score: float | None = None,
        snapshot: WatchdogMilestoneSnapshot | None = None,
        recommended_action: Literal[
            "monitor", "inspect", "pause", "skip_object", "ventilate", "wait_cooldown"
        ] = "monitor",
        auto_paused: bool = False,
        log_ledger_event: Literal["watchdog_alert", "watchdog_auto_paused"] | None = None,
    ) -> WatchdogEvent:
        evt = WatchdogEvent(
            event_id=self._next_event_id(),
            created_at=self._now_fn(),
            severity=severity,
            category=category,
            title=title,
            message=message,
            hms_codes=list(hms_codes) if hms_codes else [],
            print_error_code=print_error_code,
            cv_raw_score=cv_raw_score,
            cv_ewma_score=cv_ewma_score,
            snapshot_rel_url=snapshot.url if snapshot is not None else None,
            snapshot_sha256=snapshot.sha256 if snapshot is not None else None,
            recommended_action=recommended_action,
            auto_paused=auto_paused,
            acknowledged=False,
        )
        self._events.append(evt)
        if len(self._events) > MAX_EVENTS_RETAINED:
            self._events = self._events[-MAX_EVENTS_RETAINED:]

        if log_ledger_event is not None:
            with contextlib.suppress(Exception):
                append_ledger(
                    self._project_dir,
                    LedgerEntry(
                        event_type=log_ledger_event,
                        project_id=self._project_id,
                        actor="watchdog",
                        iteration=self._ticket.iteration,
                        ticket_id=self._print_id,
                        status="warn" if log_ledger_event == "watchdog_alert" else "ok",
                        artifact_sha256=snapshot.sha256 if snapshot is not None else None,
                        summary=title,
                        details={
                            "event_id": evt.event_id,
                            "category": category,
                            "hms_codes": evt.hms_codes,
                            "print_error_code": print_error_code,
                            "auto_paused": auto_paused,
                        },
                    ),
                )
        return evt

    def _capture_snapshot(
        self,
        milestone: Literal[
            "L001",
            "L003",
            "P25",
            "P50",
            "P75",
            "FINAL",
            "VERIFY",
            "HMS",
            "THERMAL",
            "AUTO_PAUSE",
            "MANUAL",
        ],
        telemetry: PrinterTelemetrySnapshot,
        *,
        note: str = "",
        restore_light: bool = True,
        run_cv: bool = False,
    ) -> tuple[WatchdogMilestoneSnapshot | None, Path | None]:
        """Briefly turn chamber LED ON if off, capture bed snapshot, hash, and index.

        Blocking adapter I/O and Edge CV inference execute strictly OUTSIDE ``self._lock``.
        """
        with self._lock:
            self._snapshots_dir.mkdir(parents=True, exist_ok=True)
            idx = len(self._milestones) + 1
            fname = (
                f"{milestone.lower()}_l{telemetry.layer_num:03d}_p{telemetry.progress_pct:03d}"
                f"_{idx:03d}.jpg"
            )
            out_path = self._snapshots_dir / fname

        was_off = telemetry.chamber_light_on is False
        turned_on = False
        if was_off:
            with contextlib.suppress(Exception):
                self._call_adapter_suppressed(lambda: self._adapter.set_chamber_light(True))
                turned_on = True
                if self._led_warmup_s > 0.0:
                    self._sleep_fn(self._led_warmup_s)

        try:
            saved_path = self._call_adapter_suppressed(
                lambda: self._adapter.capture_bed_snapshot(out_path)
            )
            digest = sha256_file(saved_path)
        except Exception as exc:
            with self._lock:
                self._camera_degraded = True
                self._inferred_defects.add("camera_degraded")
                if "camera_capture_error" not in self._emitted_one_shots:
                    self._emitted_one_shots.add("camera_capture_error")
                    self._add_event(
                        severity=Severity.WARN,
                        category="camera_degraded",
                        title="Bed camera snapshot failed",
                        message=(
                            f"Could not capture {milestone} bed snapshot ({exc}); "
                            "thermal and HMS watchdog remains active without false CV pauses."
                        ),
                        recommended_action="inspect",
                        log_ledger_event="watchdog_alert",
                    )
            return None, None
        finally:
            if turned_on and restore_light:
                with contextlib.suppress(Exception):
                    self._call_adapter_suppressed(lambda: self._adapter.set_chamber_light(False))

        cv_raw: float | None = None
        cv_ewma: float | None = None
        if run_cv and self._detector.is_available():
            raw_res = self._detector.score_image(saved_path)
            with self._lock:
                self._last_cv_eval_mono = self._clock()
                verdict = self._smoother.update(raw_res, evaluated_at=self._now_fn())
                self._edge_cv_verdict = verdict
                cv_raw = verdict.raw_score
                cv_ewma = verdict.ewma_score

        rel_path = (
            f"{ProjectFiles.PRINTS_DIR}/{self._print_id}/"
            f"{PrintFiles.SNAPSHOTS_DIR}/{saved_path.name}"
        )
        url = f"/projects/{self._project_id}/{rel_path}"
        with self._lock:
            captured_at = self._now_fn()
            snap_rec = WatchdogMilestoneSnapshot(
                milestone=milestone,
                captured_at=captured_at,
                layer_num=telemetry.layer_num,
                progress_pct=telemetry.progress_pct,
                rel_path=rel_path,
                url=url,
                sha256=digest,
                cv_raw_score=cv_raw,
                cv_ewma_score=cv_ewma,
                note=note,
            )
            self._milestones.append(snap_rec)
            self._latest_snapshot_url = url
            self._latest_snapshot_sha256 = digest
            self._latest_snapshot_at = captured_at
            self._write_snapshots_index()
        return snap_rec, saved_path

    def _write_snapshots_index(self) -> None:
        self._snapshots_dir.mkdir(parents=True, exist_ok=True)
        index_payload = {
            "schema_version": "1.0",
            "project_id": self._project_id,
            "print_id": self._print_id,
            "iteration": self._ticket.iteration,
            "updated_at": self._now_fn().isoformat(),
            "snapshots": [m.model_dump(mode="json") for m in self._milestones],
        }
        atomic_write_text(
            self._snapshots_dir / "index.json",
            json.dumps(index_payload, indent=2, ensure_ascii=False) + "\n",
        )

    def _record_peaks_and_sample(
        self,
        telemetry: PrinterTelemetrySnapshot,
        now_dt: datetime,
        now_mono: float,
        *,
        force: bool = False,
    ) -> None:
        self._max_layer_reached = max(self._max_layer_reached, telemetry.layer_num)
        self._total_layers = max(self._total_layers, telemetry.total_layer_num)
        self._peak_nozzle_temp_c = max(self._peak_nozzle_temp_c, telemetry.nozzle_temp_c)
        self._peak_bed_temp_c = max(self._peak_bed_temp_c, telemetry.bed_temp_c)
        if telemetry.chamber_temp_c is not None:
            self._peak_chamber_temp_c = (
                telemetry.chamber_temp_c
                if self._peak_chamber_temp_c is None
                else max(self._peak_chamber_temp_c, telemetry.chamber_temp_c)
            )
        if telemetry.ams_humidity_pct is not None:
            self._max_ams_humidity_pct = (
                telemetry.ams_humidity_pct
                if self._max_ams_humidity_pct is None
                else max(self._max_ams_humidity_pct, telemetry.ams_humidity_pct)
            )
        if telemetry.skipped_object_ids:
            merged_skips = sorted(set(self._skipped_object_ids) | set(telemetry.skipped_object_ids))
            self._skipped_object_ids = merged_skips
            skipped_set = set(merged_skips)
            self._plate_objects = [
                obj.model_copy(update={"skipped": obj.identify_id in skipped_set})
                for obj in self._plate_objects
            ]

        start_ref = self._started_mono if self._started_mono is not None else now_mono
        elapsed_s = max(0, int(now_mono - start_ref))

        if force or self._last_sample_mono is None or (now_mono - self._last_sample_mono) >= 5.0:
            self._last_sample_mono = now_mono
            self._temp_history.append(
                (
                    elapsed_s,
                    round(telemetry.nozzle_temp_c, 2),
                    round(telemetry.nozzle_target_c, 2),
                    round(telemetry.bed_temp_c, 2),
                    round(telemetry.bed_target_c, 2),
                )
            )
            if len(self._temp_history) > MAX_TEMP_HISTORY_POINTS:
                self._temp_history = self._temp_history[-MAX_TEMP_HISTORY_POINTS:]

            sample = PrintTelemetrySample(
                timestamp=now_dt,
                elapsed_s=elapsed_s,
                state=telemetry.state,
                stage_code=telemetry.stage_code,
                layer_num=telemetry.layer_num,
                progress_pct=telemetry.progress_pct,
                nozzle_temp_c=telemetry.nozzle_temp_c,
                nozzle_target_c=telemetry.nozzle_target_c,
                bed_temp_c=telemetry.bed_temp_c,
                bed_target_c=telemetry.bed_target_c,
                chamber_temp_c=telemetry.chamber_temp_c,
                ams_humidity_pct=telemetry.ams_humidity_pct,
                cv_ewma_score=self._smoother.ewma_score,
            )
            self._samples.append(sample)
            if len(self._samples) > MAX_TELEMETRY_SAMPLES:
                # Keep first sample + even decimation of tail
                self._samples = [self._samples[0], *self._samples[-(MAX_TELEMETRY_SAMPLES - 1) :]]

    def _compute_air_timers(
        self,
        telemetry: PrinterTelemetrySnapshot | None,
        now_mono: float,
        *,
        emit_events: bool = False,
    ) -> AirQualityTimerState:
        start_ref = self._started_mono if self._started_mono is not None else now_mono
        if self._finished_mono is not None:
            elapsed_print_s = max(0, int(self._finished_mono - start_ref))
        else:
            elapsed_print_s = max(0, int(now_mono - start_ref))

        bed_temp_c = telemetry.bed_temp_c if telemetry is not None else 0.0
        is_petg = self._material_profile == "petg_cf"
        pla_2h_reached = (not is_petg) and elapsed_print_s >= PLA_WINDOW_THRESHOLD_S
        window_required = is_petg or pla_2h_reached

        post_print_active = False
        post_print_remaining_s = 0
        petg_cooldown_active = False
        bed_safe = _bed_safe(self._health is WatchdogHealth.COMPLETED, telemetry)

        if self._finished_mono is not None:
            since_finish = max(0, int(now_mono - self._finished_mono))
            post_print_remaining_s = max(0, POST_PRINT_PURIFY_TARGET_S - since_finish)
            post_print_active = post_print_remaining_s > 0
            if is_petg:
                petg_cooldown_active = not bed_safe

        if emit_events:
            if pla_2h_reached and "air_quality_2h_pla" not in self._emitted_one_shots:
                self._emitted_one_shots.add("air_quality_2h_pla")
                self._add_event(
                    severity=Severity.WARN,
                    category="air_quality_2h_pla",
                    title="2-hour PLA runtime reached — crack window",
                    message=(
                        "PLA print exceeded 2 hours in 15 m² home office. Keep HEPA H13 + "
                        "carbon purifier running and crack window for fresh air."
                    ),
                    recommended_action="ventilate",
                    log_ledger_event="watchdog_alert",
                )
            if post_print_active and "air_quality_post_print" not in self._emitted_one_shots:
                self._emitted_one_shots.add("air_quality_post_print")
                self._add_event(
                    severity=Severity.INFO,
                    category="air_quality_post_print",
                    title="Post-print 20-min HEPA + carbon air purge active",
                    message=(
                        "Keep HEPA H13 + granular carbon purifier running for 20 minutes "
                        "after print completion in the 15 m² study."
                    ),
                    recommended_action="ventilate",
                )
            if petg_cooldown_active and "petg_cf_cooldown" not in self._emitted_one_shots:
                self._emitted_one_shots.add("petg_cf_cooldown")
                self._add_event(
                    severity=Severity.WARN,
                    category="petg_cf_cooldown",
                    title="Wait for PETG-CF plate cooldown (< 35 °C)",
                    message=(
                        f"Textured PEI bed is {bed_temp_c:.1f} °C. Let PETG-CF cool below "
                        "35 °C before flexing the plate to protect the PEI coating."
                    ),
                    recommended_action="wait_cooldown",
                )

        if self._finished_mono is not None:
            parts: list[str] = []
            if post_print_active:
                mins = (post_print_remaining_s + 59) // 60
                parts.append(f"Run HEPA H13 + carbon purifier for {mins} more min")
            if petg_cooldown_active:
                parts.append(f"Wait for Textured PEI bed to cool ({bed_temp_c:.1f} °C -> < 35 °C)")
            advisory = "; ".join(parts) if parts else "Post-print air purge complete."
        elif is_petg:
            advisory = (
                "PETG-CF active (15 m² office): crack window now + run HEPA H13 & carbon "
                "purifier on Medium/High. Never dry-sand PETG-CF indoors."
            )
        elif pla_2h_reached:
            advisory = (
                "PLA print > 2 h (15 m² office): crack window for micro-ventilation + "
                "keep HEPA H13 & carbon purifier running."
            )
        else:
            advisory = (
                "PLA Basic active (15 m² office): run HEPA H13 + carbon purifier; "
                "crack window if print exceeds 2 hours."
            )

        return AirQualityTimerState(
            material_profile=self._material_profile,
            window_ventilation_required=window_required,
            hepa_carbon_required=True,
            pla_2h_threshold_reached=pla_2h_reached,
            elapsed_print_s=elapsed_print_s,
            post_print_purify_active=post_print_active,
            post_print_purify_remaining_s=post_print_remaining_s,
            post_print_purify_target_s=POST_PRINT_PURIFY_TARGET_S,
            petg_cf_cooldown_active=petg_cooldown_active,
            bed_temp_c=bed_temp_c,
            bed_safe_to_remove=bed_safe,
            advisory_text=advisory,
        )

    def _claim_advisory_once(self, key: str) -> bool:
        """Return True if trigger should fire now (always True when active auto-pause enabled)."""
        if not self._advisory_only:
            return True
        with self._lock:
            if key in self._emitted_one_shots:
                self._health = WatchdogHealth.YELLOW
                return False
            self._emitted_one_shots.add(key)
            return True

    def _execute_auto_pause(
        self,
        telemetry: PrinterTelemetrySnapshot,
        *,
        category: Literal[
            "spaghetti",
            "nozzle_clumping",
            "nozzle_clog",
            "thermal_anomaly",
            "watchdog_auto_pause",
        ],
        title: str,
        message: str,
        hms_codes: list[str] | None = None,
        print_error_code: str | None = None,
        snapshot: WatchdogMilestoneSnapshot | None = None,
        recommended_action: Literal["inspect", "pause", "skip_object"] = "inspect",
    ) -> bool:
        """Issue strictly reversible ``pause_print`` (or emit advisory alert in advisory-only mode).

        Never holds ``self._lock`` across blocking camera or MQTT pause I/O.
        """
        if snapshot is None:
            snapshot, _ = self._capture_snapshot(
                "AUTO_PAUSE",
                telemetry,
                note=title,
                restore_light=False,
                run_cv=False,
            )

        paused = False
        effective_title = title
        effective_message = message
        effective_action: Literal["inspect", "pause", "skip_object"] = recommended_action

        if self._advisory_only:
            if effective_title.startswith("Auto-paused "):
                effective_title = f"Advisory alert ({effective_title[len('Auto-paused ') :]})"
            else:
                effective_title = f"Advisory alert: {effective_title}"
            effective_message = (
                f"{effective_message} Watchdog is in advisory-only mode (auto-pause disabled); "
                "inspect and pause manually in 3D Studio if needed."
            )
            effective_action = "skip_object" if recommended_action == "skip_object" else "pause"
        elif telemetry.state is PrinterRunState.RUNNING:
            try:
                sent = bool(self._call_adapter_suppressed(self._adapter.pause_print))
                paused = sent and telemetry.mode is PrinterConnectionMode.MOCK
                if not paused:
                    effective_title = "Pause requested" if sent else "Pause declined"
                    effective_message = f"{message} Check the printer for confirmation."
            except Exception as exc:
                logger.warning("Watchdog auto-pause adapter call failed: %s", exc)
                paused = False

        with self._lock:
            if paused:
                self._auto_pause_count += 1
                self._pause_count += 1
                self._health = WatchdogHealth.PAUSED_BY_WATCHDOG
            else:
                self._health = (
                    WatchdogHealth.PAUSED_BY_PRINTER
                    if telemetry.state is PrinterRunState.PAUSE
                    else WatchdogHealth.YELLOW
                )

            self._verifying_frames.clear()
            self._last_verify_mono = None
            self._add_event(
                severity=Severity.CRITICAL,
                category=category,
                title=effective_title,
                message=effective_message,
                hms_codes=hms_codes,
                print_error_code=print_error_code,
                cv_raw_score=self._edge_cv_verdict.raw_score,
                cv_ewma_score=self._edge_cv_verdict.ewma_score,
                snapshot=snapshot,
                recommended_action=effective_action,
                auto_paused=paused,
                log_ledger_event="watchdog_auto_paused" if paused else "watchdog_alert",
            )
        return paused

    def _handle_terminal_state(
        self,
        telemetry: PrinterTelemetrySnapshot,
        now_dt: datetime,
        now_mono: float,
    ) -> None:
        capture_final = False
        with self._lock:
            if self._finished_mono is None:
                self._finished_mono = now_mono
                self._finished_at = now_dt
            if "FINAL" not in self._captured_milestones and telemetry.state in _TERMINAL_STATES:
                self._captured_milestones.add("FINAL")
                capture_final = True

        if capture_final:
            self._capture_snapshot(
                "FINAL",
                telemetry,
                note=f"Final snapshot on {telemetry.state.value}",
                restore_light=True,
                run_cv=False,
            )

        with self._lock:
            if telemetry.state is PrinterRunState.FINISH:
                self._health = WatchdogHealth.COMPLETED
            elif telemetry.state is PrinterRunState.FAILED:
                if telemetry.print_error_code == USER_CANCEL_PRINT_ERROR_CODE:
                    self._health = WatchdogHealth.CANCELLED
                else:
                    self._health = WatchdogHealth.FAILED
            else:
                # Returned to IDLE after print had started
                if self._health not in {
                    WatchdogHealth.COMPLETED,
                    WatchdogHealth.CANCELLED,
                    WatchdogHealth.FAILED,
                }:
                    self._health = WatchdogHealth.IDLE

            self._compute_air_timers(telemetry, now_mono, emit_events=True)
            self._update_ticket_and_ledger_on_terminal(telemetry)

            # Cleanly unsubscribe & finalize P5 -> P6 artifacts
            if self._subscribed:
                self._adapter.remove_telemetry_listener(self._on_telemetry)
                self._subscribed = False
            self._active = False

        with self._idle_cond:
            self._dispatch_closed = True
            if self._worker_thread is not None and self._worker_thread.is_alive():
                self._put_sentinel_locked()
            self._idle_cond.notify_all()

        self.finalize()

    def _update_ticket_and_ledger_on_terminal(
        self,
        telemetry: PrinterTelemetrySnapshot,
    ) -> None:
        if self._terminal_ledger_logged:
            return
        self._terminal_ledger_logged = True

        new_ticket_status: Literal["completed", "cancelled"] | None = None
        ledger_evt: Literal["print_completed", "print_failed", "print_stopped"] | None = None
        ledger_status: Literal["ok", "fail", "warn"] = "ok"
        summary = ""

        if self._health is WatchdogHealth.COMPLETED:
            new_ticket_status = "completed"
            ledger_evt = "print_completed"
            summary = f"Print {self._print_id} completed (layer {self._max_layer_reached})"
        elif self._health is WatchdogHealth.CANCELLED:
            new_ticket_status = "cancelled"
            ledger_evt = "print_stopped"
            ledger_status = "warn"
            summary = f"Print {self._print_id} cancelled by user ({USER_CANCEL_PRINT_ERROR_CODE})"
        elif self._health is WatchdogHealth.FAILED:
            ledger_evt = "print_failed"
            ledger_status = "fail"
            summary = (
                f"Print {self._print_id} failed "
                f"(error={telemetry.print_error_code or 'unknown'})"
            )

        if new_ticket_status is not None:
            staged_path = self._print_dir / PrintFiles.STAGED_JSON
            with contextlib.suppress(Exception), flock_directory(self._project_dir):
                if staged_path.is_file():
                    existing = StagedPrintTicket.model_validate_json(
                        staged_path.read_text(encoding="utf-8")
                    )
                    if existing == self._ticket and existing.status == "started":
                        updated = existing.model_copy(update={"status": new_ticket_status})
                        atomic_write_text(
                            staged_path, updated.model_dump_json(indent=2) + "\n"
                        )

        if ledger_evt is not None:
            with contextlib.suppress(Exception):
                append_ledger(
                    self._project_dir,
                    LedgerEntry(
                        event_type=ledger_evt,
                        project_id=self._project_id,
                        actor="watchdog",
                        iteration=self._ticket.iteration,
                        ticket_id=self._print_id,
                        status=ledger_status,
                        summary=summary,
                        details={
                            "final_health": self._health.value,
                            "max_layer_reached": self._max_layer_reached,
                            "auto_pause_count": self._auto_pause_count,
                            "hms_codes_seen": sorted(self._hms_codes_seen),
                            "print_errors_seen": sorted(self._print_errors_seen),
                        },
                    ),
                )

    def _confirm_running(self, telemetry: PrinterTelemetrySnapshot) -> bool:
        """Do not attribute unrelated traffic, or a stale FINISH, to a submitted job."""
        if self._ticket.status != "submitted":
            return matches_print_job(self._ticket, telemetry)
        if (
            not telemetry.online
            or telemetry.mode is PrinterConnectionMode.MOCK
            or telemetry.state is not PrinterRunState.RUNNING
            or telemetry.active_job_name != self._submitted_name
        ):
            return False
        path = self._print_dir / PrintFiles.STAGED_JSON
        with flock_directory(self._project_dir):
            if read_print_ticket(self._project_dir, self._print_id) != self._ticket:
                return False
            confirmed = self._ticket.model_copy(update={"status": "started"})
            atomic_write_text(path, confirmed.model_dump_json(indent=2) + "\n")
            self._ticket = confirmed
        append_ledger(
            self._project_dir,
            LedgerEntry(
                project_id=self._project_id,
                event_type="print_started",
                ticket_id=self._print_id,
                actor="watchdog",
                iteration=confirmed.iteration,
                artifact_sha256=confirmed.plate_sha256,
                summary="Device reported RUNNING for the submitted job.",
            ),
        )
        update_project_state(
            self._project_dir,
            lambda state: (
                state.model_copy(update={"phase": ProjectPhase.PRINT})
                if (
                    state.phase is ProjectPhase.PREFLIGHT
                    and state.active_version == confirmed.iteration
                )
                else state
            ),
        )
        return True

    def handle_telemetry(self, telemetry: PrinterTelemetrySnapshot) -> PrintMonitorStatus:
        """Process a single live telemetry snapshot deterministically (0 LLM tokens).

        Serialized via ``self._process_lock`` while keeping ``self._lock`` strictly
        short-held (never held across blocking camera, MQTT, or Edge CV I/O).
        """
        with self._process_lock:
            if not self._confirm_running(telemetry):
                with self._lock:
                    self._last_telemetry = None
                return self.get_status(live_telemetry=telemetry)
            is_terminal = False
            with self._lock:
                now_dt = self._now_fn()
                now_mono = self._clock()
                self._updated_at = now_dt
                prev_state = self._prev_state
                self._prev_state = telemetry.state
                self._last_telemetry = telemetry

                if self._started_mono is None:
                    self._started_mono = now_mono
                    self._started_at = now_dt

                self._record_peaks_and_sample(telemetry, now_dt, now_mono)

                # Collect seen HMS & print_error codes
                for alert in telemetry.hms_alerts:
                    self._hms_codes_seen.add(alert.code)
                    tag = _infer_hms_defect_tag(alert.code)
                    if tag is not None:
                        self._inferred_defects.add(tag)

                if telemetry.print_error_code is not None:
                    self._print_errors_seen.add(telemetry.print_error_code)
                    if telemetry.print_error_code == "0300_4015":
                        self._inferred_defects.add("nozzle_clumping")

                # Offline check
                if not telemetry.online or telemetry.state is PrinterRunState.OFFLINE:
                    self._health = WatchdogHealth.OFFLINE
                    self._nozzle_excursion_start = None
                    self._bed_excursion_start = None
                    return self.get_status(live_telemetry=telemetry)

                # Track active state entry
                if telemetry.state in {
                    PrinterRunState.PREPARE,
                    PrinterRunState.RUNNING,
                    PrinterRunState.PAUSE,
                }:
                    self._has_seen_active_state = True

                # Terminal transitions: FINISH, FAILED, or return to IDLE after active print
                is_terminal = telemetry.state in _TERMINAL_STATES or (
                    telemetry.state is PrinterRunState.IDLE and self._has_seen_active_state
                )

            if is_terminal:
                self._handle_terminal_state(telemetry, now_dt, now_mono)
                return self.get_status(live_telemetry=telemetry)

            # Evaluate critical/serious HMS & print_error even during PREPARE/RUNNING
            critical_hms: list[HmsAlert] = [
                a for a in telemetry.hms_alerts if a.severity in {Severity.CRITICAL, Severity.FAIL}
            ]
            clumping_hms: list[HmsAlert] = [
                a for a in telemetry.hms_alerts if a.code in CLUMPING_HMS_CODES
            ]
            non_cancel_error = (
                telemetry.print_error_code
                if (
                    telemetry.print_error_code is not None
                    and telemetry.print_error_code != USER_CANCEL_PRINT_ERROR_CODE
                )
                else None
            )

            need_pause_fault_event = False
            with self._lock:
                # Update 15 m² air quality timers
                self._compute_air_timers(telemetry, now_mono, emit_events=True)

                # Transition PAUSE -> RUNNING resets EWMA & verification state
                if (
                    prev_state is PrinterRunState.PAUSE
                    and telemetry.state is PrinterRunState.RUNNING
                ):
                    self._smoother.reset()
                    self._verifying_frames.clear()
                    self._last_verify_mono = None
                    self._nozzle_excursion_start = None
                    self._bed_excursion_start = None
                    self._emitted_one_shots = {
                        k for k in self._emitted_one_shots if not k.startswith("advisory:")
                    }
                    self._health = (
                        WatchdogHealth.GREEN
                        if (telemetry.stage_code == 0 and telemetry.layer_num >= 1)
                        else WatchdogHealth.PREPARING
                    )

                # Camera degraded & plate marker advisories (YELLOW, NEVER auto-pause)
                for alert in telemetry.hms_alerts:
                    if alert.code in CAMERA_DEGRADED_HMS_CODES:
                        self._camera_degraded = True
                        key = f"hms:{alert.code}"
                        if key not in self._emitted_one_shots:
                            self._emitted_one_shots.add(key)
                            self._add_event(
                                severity=Severity.WARN,
                                category="camera_degraded",
                                title="Camera feed degraded (onboard AI paused)",
                                message=alert.message,
                                hms_codes=[alert.code],
                                recommended_action="inspect",
                                log_ledger_event="watchdog_alert",
                            )
                    elif alert.code in PLATE_MARKER_HMS_CODES:
                        key = f"hms:{alert.code}"
                        if key not in self._emitted_one_shots:
                            self._emitted_one_shots.add(key)
                            self._add_event(
                                severity=Severity.WARN,
                                category="build_plate_marker",
                                title="Build plate marker not detected",
                                message=alert.message,
                                hms_codes=[alert.code],
                                recommended_action="inspect",
                                log_ledger_event="watchdog_alert",
                            )
                    elif (
                        alert.module == "ams"
                        and alert.severity is Severity.WARN
                        and alert.code not in CLUMPING_HMS_CODES
                    ):
                        key = f"hms:{alert.code}"
                        if key not in self._emitted_one_shots:
                            self._emitted_one_shots.add(key)
                            self._add_event(
                                severity=Severity.WARN,
                                category="ams_fault",
                                title=f"AMS advisory ({alert.code})",
                                message=alert.message,
                                hms_codes=[alert.code],
                                recommended_action="inspect",
                                log_ledger_event="watchdog_alert",
                            )

                # PAUSE state classification
                if telemetry.state is PrinterRunState.PAUSE:
                    self._nozzle_excursion_start = None
                    self._bed_excursion_start = None
                    if prev_state is not PrinterRunState.PAUSE and (
                        self._health is not WatchdogHealth.PAUSED_BY_WATCHDOG
                    ):
                        self._pause_count += 1
                    if self._health is not WatchdogHealth.PAUSED_BY_WATCHDOG:
                        if telemetry.stage_code in USER_PAUSE_STAGE_CODES:
                            self._health = WatchdogHealth.PAUSED_BY_USER
                        elif (
                            telemetry.stage_code in FAULT_STAGE_CODES
                            or critical_hms
                            or clumping_hms
                            or non_cancel_error is not None
                            or any(a.module == "ams" for a in telemetry.hms_alerts)
                        ):
                            self._health = WatchdogHealth.PAUSED_BY_PRINTER
                            pause_key = f"printer_pause:{telemetry.stage_code}:{non_cancel_error}"
                            if pause_key not in self._emitted_one_shots:
                                self._emitted_one_shots.add(pause_key)
                                need_pause_fault_event = True
                        else:
                            self._health = WatchdogHealth.PAUSED_BY_USER

            if telemetry.state is PrinterRunState.PAUSE:
                if need_pause_fault_event:
                    snap, _ = self._capture_snapshot(
                        "HMS",
                        telemetry,
                        note="Printer paused on firmware fault",
                        restore_light=False,
                        run_cv=False,
                    )
                    with self._lock:
                        self._add_event(
                            severity=Severity.WARN,
                            category="printer_paused_fault",
                            title=f"Printer paused ({telemetry.stage_label or 'fault'})",
                            message=(
                                "Printer firmware paused the job. Inspect the nozzle/AMS "
                                "and resume from 3D Studio once resolved."
                            ),
                            hms_codes=[a.code for a in telemetry.hms_alerts],
                            print_error_code=non_cancel_error,
                            snapshot=snap,
                            recommended_action="inspect",
                            log_ledger_event="watchdog_alert",
                        )
                return self.get_status(live_telemetry=telemetry)

            # Immediate deterministic triggers while RUNNING (I/O outside self._lock!)
            if telemetry.state is PrinterRunState.RUNNING:
                if critical_hms:
                    codes = [a.code for a in critical_hms]
                    is_thermal_hms = any(
                        c.startswith(("0300_0100_0001_", "0300_0200_0001_")) for c in codes
                    )
                    if is_thermal_hms:
                        with self._lock:
                            self._inferred_defects.add("thermal_anomaly")
                    crit_key = f"advisory:critical_hms:{','.join(sorted(codes))}"
                    if self._claim_advisory_once(crit_key):
                        snap, _ = self._capture_snapshot(
                            "HMS",
                            telemetry,
                            note=f"Critical HMS {codes[0]}",
                            restore_light=False,
                            run_cv=False,
                        )
                        self._execute_auto_pause(
                            telemetry,
                            category="thermal_anomaly" if is_thermal_hms else "watchdog_auto_pause",
                            title=f"Auto-paused on critical HMS ({codes[0]})",
                            message="; ".join(f"{a.code}: {a.message}" for a in critical_hms),
                            hms_codes=codes,
                            snapshot=snap,
                        )
                        return self.get_status(live_telemetry=telemetry)

                if clumping_hms:
                    codes = [a.code for a in clumping_hms]
                    cat: Literal["nozzle_clumping", "nozzle_clog"] = (
                        "nozzle_clog"
                        if all(c == "0C00_0300_0002_000E" for c in codes)
                        else "nozzle_clumping"
                    )
                    with self._lock:
                        self._inferred_defects.add(cat)
                    clump_key = f"advisory:clumping_hms:{','.join(sorted(codes))}"
                    if self._claim_advisory_once(clump_key):
                        snap, _ = self._capture_snapshot(
                            "HMS",
                            telemetry,
                            note=f"Clumping HMS {codes[0]}",
                            restore_light=False,
                            run_cv=False,
                        )
                        self._execute_auto_pause(
                            telemetry,
                            category=cat,
                            title=f"Auto-paused on nozzle clumping/clog ({codes[0]})",
                            message="; ".join(f"{a.code}: {a.message}" for a in clumping_hms),
                            hms_codes=codes,
                            snapshot=snap,
                        )
                        return self.get_status(live_telemetry=telemetry)

                if non_cancel_error is not None:
                    _, err_msg = decode_print_error(non_cancel_error)
                    if self._claim_advisory_once(f"advisory:print_error:{non_cancel_error}"):
                        snap, _ = self._capture_snapshot(
                            "HMS",
                            telemetry,
                            note=f"Print error {non_cancel_error}",
                            restore_light=False,
                            run_cv=False,
                        )
                        self._execute_auto_pause(
                            telemetry,
                            category=(
                                "nozzle_clumping"
                                if non_cancel_error == "0300_4015"
                                else "watchdog_auto_pause"
                            ),
                            title=f"Auto-paused on print error {non_cancel_error}",
                            message=err_msg or f"Bambu print error {non_cancel_error}",
                            print_error_code=non_cancel_error,
                            snapshot=snap,
                        )
                        return self.get_status(live_telemetry=telemetry)

                # Instant hotend thermistor rail fault
                if telemetry.nozzle_target_c >= NOZZLE_MIN_MONITORED_TARGET_C and (
                    telemetry.nozzle_temp_c < NOZZLE_RAIL_MIN_C
                    or telemetry.nozzle_temp_c > NOZZLE_RAIL_MAX_C
                ):
                    with self._lock:
                        self._inferred_defects.add("thermal_anomaly")
                    if self._claim_advisory_once("advisory:thermal_rail"):
                        snap, _ = self._capture_snapshot(
                            "THERMAL",
                            telemetry,
                            note="Nozzle thermistor rail fault",
                            restore_light=False,
                            run_cv=False,
                        )
                        self._execute_auto_pause(
                            telemetry,
                            category="thermal_anomaly",
                            title="Auto-paused on nozzle sensor rail fault",
                            message=(
                                f"Nozzle temperature {telemetry.nozzle_temp_c:.1f} °C out of safe "
                                f"sensor range "
                                f"[{NOZZLE_RAIL_MIN_C:.0f}, {NOZZLE_RAIL_MAX_C:.0f}] °C."
                            ),
                            snapshot=snap,
                        )
                        return self.get_status(live_telemetry=telemetry)

            # Stage gating: strictly require stage_code == 0 and layer_num >= 1
            is_active_extrusion = (
                telemetry.state is PrinterRunState.RUNNING
                and telemetry.stage_code == 0
                and telemetry.layer_num >= 1
            )
            if not is_active_extrusion:
                det_available = self._detector.is_available()
                with self._lock:
                    self._nozzle_excursion_start = None
                    self._bed_excursion_start = None
                    self._verifying_frames.clear()
                    self._last_verify_mono = None
                    self._edge_cv_verdict = self._smoother.mask_for_stage(
                        backend=self._detector.backend,
                        available=det_available,
                        stage_label=telemetry.stage_label,
                        evaluated_at=now_dt,
                    )
                    if (
                        non_cancel_error is not None
                        and f"err:{non_cancel_error}" not in self._emitted_one_shots
                    ):
                        self._emitted_one_shots.add(f"err:{non_cancel_error}")
                        _, err_msg = decode_print_error(non_cancel_error)
                        self._add_event(
                            severity=Severity.CRITICAL,
                            category=(
                                "nozzle_clumping" if non_cancel_error == "0300_4015" else "other"
                            ),
                            title=f"Prep fault {non_cancel_error}",
                            message=err_msg or f"Bambu print error {non_cancel_error}",
                            print_error_code=non_cancel_error,
                            recommended_action="inspect",
                            log_ledger_event="watchdog_alert",
                        )
                        self._health = WatchdogHealth.YELLOW
                    else:
                        self._health = WatchdogHealth.PREPARING
                return self.get_status(live_telemetry=telemetry)

            # ------------------------------------------------------------------
            # Active steady-state printing (stage_code == 0 and layer_num >= 1)
            # ------------------------------------------------------------------

            # 1. Sustained thermal excursion checks (>15 C nozzle >30 s; >10 C bed >45 s)
            thermal_pause_kind: Literal["nozzle", "bed"] | None = None
            thermal_dur: float = 0.0
            with self._lock:
                if (
                    telemetry.nozzle_target_c >= NOZZLE_MIN_MONITORED_TARGET_C
                    and abs(telemetry.nozzle_temp_c - telemetry.nozzle_target_c)
                    > NOZZLE_DEVIATION_THRESHOLD_C
                ):
                    if self._nozzle_excursion_start is None:
                        self._nozzle_excursion_start = now_mono
                    elif (now_mono - self._nozzle_excursion_start) > self._nozzle_sustained_s:
                        self._inferred_defects.add("thermal_anomaly")
                        thermal_dur = now_mono - self._nozzle_excursion_start
                        thermal_pause_kind = "nozzle"
                else:
                    self._nozzle_excursion_start = None

                if thermal_pause_kind is None:
                    if (
                        telemetry.bed_target_c >= BED_MIN_MONITORED_TARGET_C
                        and abs(telemetry.bed_temp_c - telemetry.bed_target_c)
                        > BED_DEVIATION_THRESHOLD_C
                    ):
                        if self._bed_excursion_start is None:
                            self._bed_excursion_start = now_mono
                        elif (now_mono - self._bed_excursion_start) > self._bed_sustained_s:
                            self._inferred_defects.add("thermal_anomaly")
                            thermal_dur = now_mono - self._bed_excursion_start
                            thermal_pause_kind = "bed"
                    else:
                        self._bed_excursion_start = None

            if thermal_pause_kind == "nozzle" and self._claim_advisory_once(
                "advisory:thermal_nozzle"
            ):
                snap, _ = self._capture_snapshot(
                    "THERMAL",
                    telemetry,
                    note=f"Nozzle temp deviation sustained {thermal_dur:.0f}s",
                    restore_light=False,
                    run_cv=False,
                )
                self._execute_auto_pause(
                    telemetry,
                    category="thermal_anomaly",
                    title="Auto-paused on sustained nozzle temperature failure",
                    message=(
                        f"Nozzle {telemetry.nozzle_temp_c:.1f} °C deviated > "
                        f"{NOZZLE_DEVIATION_THRESHOLD_C:.0f} °C from target "
                        f"{telemetry.nozzle_target_c:.1f} °C for {thermal_dur:.1f} s "
                        f"(> {self._nozzle_sustained_s:.0f} s)."
                    ),
                    snapshot=snap,
                )
                return self.get_status(live_telemetry=telemetry)

            if thermal_pause_kind == "bed" and self._claim_advisory_once("advisory:thermal_bed"):
                snap, _ = self._capture_snapshot(
                    "THERMAL",
                    telemetry,
                    note=f"Bed temp deviation sustained {thermal_dur:.0f}s",
                    restore_light=False,
                    run_cv=False,
                )
                self._execute_auto_pause(
                    telemetry,
                    category="thermal_anomaly",
                    title="Auto-paused on sustained heatbed temperature failure",
                    message=(
                        f"Heatbed {telemetry.bed_temp_c:.1f} °C deviated > "
                        f"{BED_DEVIATION_THRESHOLD_C:.0f} °C from target "
                        f"{telemetry.bed_target_c:.1f} °C for {thermal_dur:.1f} s "
                        f"(> {self._bed_sustained_s:.0f} s)."
                    ),
                    snapshot=snap,
                )
                return self.get_status(live_telemetry=telemetry)

            # 2. Milestone snapshots: L001, L003, P25, P50, P75
            milestone_triggers: tuple[
                tuple[Literal["L001", "L003", "P25", "P50", "P75"], bool], ...
            ] = (
                ("L001", telemetry.layer_num >= 1),
                ("L003", telemetry.layer_num >= 3),
                ("P25", telemetry.progress_pct >= 25),
                ("P50", telemetry.progress_pct >= 50),
                ("P75", telemetry.progress_pct >= 75),
            )
            pending_milestones: list[Literal["L001", "L003", "P25", "P50", "P75"]] = []
            with self._lock:
                for tag, cond in milestone_triggers:
                    if cond and tag not in self._captured_milestones:
                        self._captured_milestones.add(tag)
                        pending_milestones.append(tag)

            last_milestone_snap: WatchdogMilestoneSnapshot | None = None
            for tag in pending_milestones:
                snap, _ = self._capture_snapshot(
                    tag,
                    telemetry,
                    note=f"Milestone {tag}",
                    restore_light=True,
                    run_cv=True,
                )
                if snap is not None:
                    last_milestone_snap = snap

            # 3. Multi-frame VERIFYING state machine (spaghetti HMS / Edge CV — NEVER 1 frame!)
            spaghetti_hms = [a for a in telemetry.hms_alerts if a.code in SPAGHETTI_HMS_CODES]
            has_spaghetti_hms = bool(spaghetti_hms)

            with self._lock:
                is_verifying = self._health is WatchdogHealth.VERIFYING
            if is_verifying:
                self._advance_verifying_state(
                    telemetry,
                    now_mono=now_mono,
                    has_spaghetti_hms=has_spaghetti_hms,
                    spaghetti_hms=spaghetti_hms,
                )
                return self.get_status(live_telemetry=telemetry)

            # Check if Edge CV should sample periodically when not yet VERIFYING
            with self._lock:
                cv_suspect = self._is_cv_suspect()
                should_probe_cv = (
                    not has_spaghetti_hms
                    and not cv_suspect
                    and not self._camera_degraded
                    and (
                        self._last_cv_eval_mono is None
                        or (now_mono - self._last_cv_eval_mono) >= self._cv_sample_interval_s
                    )
                )

            if should_probe_cv and self._detector.is_available():
                snap_cv, _ = self._capture_snapshot(
                    "VERIFY",
                    telemetry,
                    note="Periodic Edge CV check",
                    restore_light=True,
                    run_cv=True,
                )
                if snap_cv is not None:
                    last_milestone_snap = snap_cv
                with self._lock:
                    cv_suspect = self._is_cv_suspect()

            spag_adv_key = (
                f"advisory:spaghetti:{','.join(sorted(a.code for a in spaghetti_hms)) or 'cv'}"
            )
            with self._lock:
                spag_already_advised = self._advisory_only and (
                    spag_adv_key in self._emitted_one_shots
                )

            if (has_spaghetti_hms or cv_suspect) and not spag_already_advised:
                verifying_reason = (
                    f"spaghetti HMS {spaghetti_hms[0].code}"
                    if has_spaghetti_hms
                    else "Edge CV defect threshold crossed"
                )
                if last_milestone_snap is not None and not has_spaghetti_hms:
                    frame1: WatchdogMilestoneSnapshot | None = last_milestone_snap
                else:
                    frame1, _ = self._capture_snapshot(
                        "VERIFY",
                        telemetry,
                        note=(
                            f"Verify frame 1/{self._verify_required_frames}: "
                            f"{verifying_reason}"
                        ),
                        restore_light=False,
                        run_cv=True,
                    )

                with self._lock:
                    # Enter VERIFYING with Frame #1 (NEVER pause on 1 frame!)
                    self._health = WatchdogHealth.VERIFYING
                    self._verifying_frames.clear()
                    self._last_verify_mono = now_mono
                    self._verifying_reason = verifying_reason
                    if frame1 is not None:
                        self._verifying_frames.append(frame1)
                    self._add_event(
                        severity=Severity.WARN,
                        category="spaghetti",
                        title="Verifying suspected print defect (frame 1)",
                        message=(
                            f"Suspected defect ({self._verifying_reason}). Capturing "
                            f"{self._verify_required_frames} confirming frames before pausing."
                        ),
                        hms_codes=[a.code for a in spaghetti_hms],
                        cv_raw_score=self._edge_cv_verdict.raw_score,
                        cv_ewma_score=self._edge_cv_verdict.ewma_score,
                        snapshot=frame1,
                        recommended_action="inspect",
                        auto_paused=False,
                        log_ledger_event="watchdog_alert",
                    )
                return self.get_status(live_telemetry=telemetry)

            # Healthy active printing (GREEN or YELLOW if advisory/EWMA yellow)
            with self._lock:
                has_unacked_warn = any(
                    not e.acknowledged
                    and e.severity in {Severity.WARN, Severity.FAIL, Severity.CRITICAL}
                    for e in self._events
                )
                if self._smoother.crossed_yellow or self._camera_degraded or has_unacked_warn:
                    self._health = WatchdogHealth.YELLOW
                else:
                    self._health = WatchdogHealth.GREEN

            return self.get_status(live_telemetry=telemetry)

    def _is_cv_suspect(self) -> bool:
        """Require EWMA or consecutive-frame streak (never bypass EWMA with a single raw spike)."""
        v = self._edge_cv_verdict
        if not v.available or v.masked_by_stage:
            return False
        if self._smoother.streak_reached:
            return True
        if v.ewma_score is None:
            return False
        return v.ewma_score >= self._smoother.yellow_threshold

    def _advance_verifying_state(
        self,
        telemetry: PrinterTelemetrySnapshot,
        *,
        now_mono: float,
        has_spaghetti_hms: bool,
        spaghetti_hms: list[HmsAlert],
    ) -> None:
        with self._lock:
            if (
                self._last_verify_mono is not None
                and (now_mono - self._last_verify_mono) < self._verify_interval_s
            ):
                return
            self._last_verify_mono = now_mono
            frame_idx = len(self._verifying_frames) + 1
            req_frames = self._verify_required_frames

        # Capture confirming frame + run Edge CV strictly OUTSIDE self._lock
        snap, _ = self._capture_snapshot(
            "VERIFY",
            telemetry,
            note=f"Verify frame {frame_idx}/{req_frames}",
            restore_light=False,
            run_cv=True,
        )

        should_auto_pause = False
        frame_count = 0
        verifying_reason = ""
        multi_obj = False
        with self._lock:
            verdict = self._edge_cv_verdict
            cv_active = verdict.available and not verdict.masked_by_stage
            cv_still_suspect = (
                cv_active
                and verdict.ewma_score is not None
                and verdict.ewma_score >= self._smoother.yellow_threshold
            )
            cv_verified_high = (
                cv_active
                and verdict.ewma_score is not None
                and verdict.ewma_score >= self._smoother.verify_threshold
            )
            cv_clean = (
                cv_active
                and verdict.raw_score is not None
                and verdict.raw_score < self._smoother.yellow_threshold
                and (
                    verdict.ewma_score is None
                    or verdict.ewma_score < self._smoother.yellow_threshold
                )
            )

            confirmed = cv_still_suspect or (has_spaghetti_hms and not cv_clean)
            if not confirmed:
                # False alarm cleared on confirming frame -> return to GREEN without pausing!
                self._verifying_frames.clear()
                self._last_verify_mono = None
                self._health = WatchdogHealth.GREEN
                self._add_event(
                    severity=Severity.INFO,
                    category="verification",
                    title="Verification cleared — print healthy",
                    message=(
                        "Confirming frame did not reproduce suspected defect; resuming GREEN watch."
                    ),
                    cv_raw_score=verdict.raw_score,
                    cv_ewma_score=verdict.ewma_score,
                    snapshot=snap,
                    recommended_action="monitor",
                )
                return

            if snap is not None:
                existing_digests = {f.sha256 for f in self._verifying_frames}
                if snap.sha256 not in existing_digests:
                    self._verifying_frames.append(snap)

            frame_count = len(self._verifying_frames)
            has_min_frames = frame_count >= max(2, self._verify_required_frames)
            if has_spaghetti_hms:
                should_auto_pause = has_min_frames
            else:
                # Pure Edge CV without spaghetti HMS must satisfy BOTH >=2 confirming frames
                # AND EWMA verify_threshold + material streak (3 PLA / 4 PETG-CF)
                should_auto_pause = (
                    has_min_frames and cv_verified_high and self._smoother.streak_reached
                )

            if should_auto_pause:
                self._inferred_defects.add("spaghetti")
                multi_obj = self._label_object_enabled and len(self._plate_objects) >= 2
                verifying_reason = self._verifying_reason

        if should_auto_pause:
            spag_adv_key = (
                f"advisory:spaghetti:{','.join(sorted(a.code for a in spaghetti_hms)) or 'cv'}"
            )
            if self._claim_advisory_once(spag_adv_key):
                self._execute_auto_pause(
                    telemetry,
                    category="spaghetti",
                    title=f"Auto-paused after {frame_count} confirming defect frames",
                    message=(
                        f"Defect persisted across {frame_count} distinct frames "
                        f"({verifying_reason}). Inspect the build plate in 3D Studio to "
                        "skip object, resume, or stop."
                    ),
                    hms_codes=[a.code for a in spaghetti_hms],
                    snapshot=snap,
                    recommended_action="skip_object" if multi_obj else "inspect",
                )

    def acknowledge_alert(self, event_id: str, *, dismiss: bool = True) -> bool:
        """Mark a watchdog event acknowledged and clear YELLOW/VERIFYING if no alerts remain."""
        with self._lock:
            found = False
            updated: list[WatchdogEvent] = []
            for evt in self._events:
                if evt.event_id == event_id:
                    found = True
                    updated.append(evt.model_copy(update={"acknowledged": dismiss}))
                else:
                    updated.append(evt)
            if not found:
                return False
            self._events = updated
            if dismiss and self._health in {WatchdogHealth.YELLOW, WatchdogHealth.VERIFYING}:
                has_unacked = any(
                    not e.acknowledged
                    and e.severity in {Severity.WARN, Severity.FAIL, Severity.CRITICAL}
                    for e in self._events
                )
                if not has_unacked:
                    self._verifying_frames.clear()
                    self._last_verify_mono = None
                    if (
                        self._last_telemetry is not None
                        and self._last_telemetry.state is PrinterRunState.RUNNING
                    ):
                        self._health = WatchdogHealth.GREEN
            return True

    def notify_resumed(self) -> None:
        """Reset EWMA streak & verification state after human-approved ``app_resume_print``."""
        with self._lock:
            self._smoother.reset()
            self._verifying_frames.clear()
            self._last_verify_mono = None
            self._nozzle_excursion_start = None
            self._bed_excursion_start = None
            self._emitted_one_shots = {
                k for k in self._emitted_one_shots if not k.startswith("advisory:")
            }
            self._health = WatchdogHealth.GREEN
            self._add_event(
                severity=Severity.INFO,
                category="human_action",
                title="Print resumed by operator",
                message="Human confirmed issue resolved; Watchdog EWMA and thermal timers reset.",
                recommended_action="monitor",
            )

    def notify_stopped(self, reason: str = "") -> PrintTelemetryLog:
        """Finalize watchdog cleanly after human-approved ``app_stop_print``."""
        # Stop & join background worker strictly OUTSIDE self._lock to avoid deadlock
        self._stop_worker(drain=False)
        with self._lock:
            now_dt = self._now_fn()
            now_mono = self._clock()
            if self._finished_mono is None:
                self._finished_mono = now_mono
                self._finished_at = now_dt
            self._health = WatchdogHealth.CANCELLED
            self._add_event(
                severity=Severity.WARN,
                category="human_action",
                title="Print stopped by operator",
                message=reason.strip() or "Print job cancelled via 3D Studio.",
                print_error_code=USER_CANCEL_PRINT_ERROR_CODE,
                recommended_action="ventilate",
            )
            self._compute_air_timers(self._last_telemetry, now_mono, emit_events=True)
        return self.finalize()

    def notify_objects_skipped(self, object_ids: list[int]) -> None:
        """Record human-approved skipped object IDs in monitor state."""
        with self._lock:
            merged = sorted(set(self._skipped_object_ids) | set(object_ids))
            self._skipped_object_ids = merged
            skipped_set = set(merged)
            self._plate_objects = [
                obj.model_copy(update={"skipped": obj.identify_id in skipped_set})
                for obj in self._plate_objects
            ]
            self._add_event(
                severity=Severity.INFO,
                category="human_action",
                title=f"Skipped plate object(s): {sorted(set(object_ids))}",
                message=f"Cumulative skipped object IDs: {merged}.",
                recommended_action="monitor",
            )

    def build_telemetry_log(self) -> PrintTelemetryLog:
        """Build the P5 -> P6 :class:`PrintTelemetryLog` summary."""
        with self._lock:
            now_mono = self._clock()
            start_ref = self._started_mono if self._started_mono is not None else now_mono
            end_ref = self._finished_mono if self._finished_mono is not None else now_mono
            duration_s = max(0, int(end_ref - start_ref))
            final_state = (
                self._last_telemetry.state
                if self._last_telemetry is not None
                else PrinterRunState.UNKNOWN
            )
            return PrintTelemetryLog(
                project_id=self._project_id,
                print_id=self._print_id,
                iteration=self._ticket.iteration,
                material_ids=list(self._ticket.material_ids),
                started_at=self._started_at,
                finished_at=self._finished_at,
                duration_s=duration_s,
                final_health=self._health,
                final_printer_state=final_state,
                max_layer_reached=self._max_layer_reached,
                total_layers=self._total_layers,
                peak_nozzle_temp_c=round(self._peak_nozzle_temp_c, 2),
                peak_bed_temp_c=round(self._peak_bed_temp_c, 2),
                peak_chamber_temp_c=(
                    round(self._peak_chamber_temp_c, 2)
                    if self._peak_chamber_temp_c is not None
                    else None
                ),
                max_ams_humidity_pct=self._max_ams_humidity_pct,
                pause_count=self._pause_count,
                auto_pause_count=self._auto_pause_count,
                skipped_object_ids=list(self._skipped_object_ids),
                hms_codes_seen=sorted(self._hms_codes_seen),
                print_errors_seen=sorted(self._print_errors_seen),
                inferred_defects=sorted(self._inferred_defects),
                events=list(self._events),
                milestones=list(self._milestones),
                snapshot_rel_paths=[m.rel_path for m in self._milestones],
                samples=list(self._samples),
            )

    def finalize(self) -> PrintTelemetryLog:
        """Persist ``prints/pNNN/telemetry.json`` and ``snapshots/index.json`` atomically."""
        with self._lock:
            self._print_dir.mkdir(parents=True, exist_ok=True)
            log = self.build_telemetry_log()
            tel_path = self._print_dir / PrintFiles.TELEMETRY_JSON
            if self._started_at is None and (self._submitted_name or tel_path.exists()):
                return log
            atomic_write_text(tel_path, log.model_dump_json(indent=2) + "\n")
            self._write_snapshots_index()
            self._telemetry_log_rel_path = (
                f"{ProjectFiles.PRINTS_DIR}/{self._print_id}/{PrintFiles.TELEMETRY_JSON}"
            )
            self._finalized = True
            return log

    def get_status(
        self,
        *,
        live_telemetry: PrinterTelemetrySnapshot | None = None,
    ) -> PrintMonitorStatus:
        """Return a live :class:`PrintMonitorStatus` for MCP & 3D Studio."""
        with self._lock:
            tel = live_telemetry or self._last_telemetry
            if tel is not None and not matches_print_job(self._ticket, tel):
                tel = None
            now_mono = self._clock()
            air = self._compute_air_timers(tel, now_mono, emit_events=False)

            state = tel.state if tel is not None else PrinterRunState.UNKNOWN
            online = self._active and tel is not None and tel.online
            has_blocking_fault = bool(
                tel is not None
                and (
                    any(
                        a.severity in {Severity.CRITICAL, Severity.FAIL}
                        or a.code in CLUMPING_HMS_CODES
                        for a in tel.hms_alerts
                    )
                    or (
                        tel.print_error_code is not None
                        and tel.print_error_code != USER_CANCEL_PRINT_ERROR_CODE
                    )
                    or bool(
                        tel.mc_print_error_code
                        and tel.mc_print_error_code.strip()
                        not in {"", "0", "0x0", "0000", "0000_0000"}
                    )
                    or tel.stage_code in _RESUME_BLOCKING_FAULT_STAGES
                )
            )
            skipped_set = set(self._skipped_object_ids) | {
                obj.identify_id for obj in self._plate_objects if obj.skipped
            }
            if tel is not None and tel.skipped_object_ids:
                skipped_set |= set(tel.skipped_object_ids)
            remaining_objects = [
                obj for obj in self._plate_objects if obj.identify_id not in skipped_set
            ]

            can_pause = online and state is PrinterRunState.RUNNING
            can_resume = online and state is PrinterRunState.PAUSE and not has_blocking_fault
            can_stop = online and state in {
                PrinterRunState.PREPARE,
                PrinterRunState.RUNNING,
                PrinterRunState.PAUSE,
            }
            can_skip = (
                online
                and state in {PrinterRunState.RUNNING, PrinterRunState.PAUSE}
                and self._label_object_enabled
                and len(self._plate_objects) >= 2
                and len(remaining_objects) >= 2
            )

            active_alerts = [
                e
                for e in self._events
                if not e.acknowledged
                and e.severity in {Severity.WARN, Severity.FAIL, Severity.CRITICAL}
            ]

            return PrintMonitorStatus(
                active=self._active and tel is not None,
                advisory_only=self._advisory_only,
                project_id=self._project_id,
                print_id=self._print_id,
                iteration=self._ticket.iteration,
                health=self._health if tel is not None or not self._active else WatchdogHealth.IDLE,
                updated_at=self._updated_at,
                started_at=self._started_at,
                finished_at=self._finished_at,
                camera_degraded=self._camera_degraded,
                verifying_frames_collected=len(self._verifying_frames),
                verifying_frames_required=self._verify_required_frames,
                latest_snapshot_url=self._latest_snapshot_url,
                latest_snapshot_sha256=self._latest_snapshot_sha256,
                latest_snapshot_at=self._latest_snapshot_at,
                milestones=list(self._milestones),
                edge_cv=self._edge_cv_verdict,
                air_timers=air,
                events=list(self._events),
                active_alerts=active_alerts,
                plate_objects=[
                    obj.model_copy(update={"skipped": obj.identify_id in skipped_set})
                    for obj in self._plate_objects
                ],
                label_object_enabled=self._label_object_enabled,
                skipped_object_ids=sorted(skipped_set),
                can_pause=can_pause,
                can_resume=can_resume,
                can_stop=can_stop,
                can_skip_objects=can_skip,
                temp_history=list(self._temp_history),
                telemetry_log_rel_path=self._telemetry_log_rel_path,
            )


def load_persisted_print_monitor_status(
    project_dir: Path,
    print_id: str | None = None,
    *,
    live_telemetry: PrinterTelemetrySnapshot | None = None,
) -> PrintMonitorStatus | None:
    """Reconstruct a read-only :class:`PrintMonitorStatus` from disk when no live watchdog runs."""
    prints_dir = project_dir / ProjectFiles.PRINTS_DIR
    if not prints_dir.is_dir() or prints_dir.is_symlink():
        return None
    if print_id is None:
        print_id = max(
            (
                d.name
                for d in prints_dir.iterdir()
                if PRINT_ID_RE.fullmatch(d.name)
                and not d.is_symlink()
                and (d / PrintFiles.STAGED_JSON).is_file()
            ),
            default=None,
        )
    if print_id is None:
        return None
    try:
        ticket = read_print_ticket(project_dir, print_id)
    except (OSError, ValueError):
        return None

    tel_path = prints_dir / print_id / PrintFiles.TELEMETRY_JSON
    tel_log: PrintTelemetryLog | None = None
    if (
        ticket.status in {"started", "completed", "cancelled", "simulated"}
        and tel_path.is_file()
        and not tel_path.is_symlink()
    ):
        with contextlib.suppress(OSError, ValidationError, ValueError):
            history = PrintTelemetryLog.model_validate_json(tel_path.read_bytes())
            if (
                history.project_id == ticket.project_id
                and history.print_id == ticket.ticket_id
                and history.iteration == ticket.iteration
            ):
                tel_log = history

    mat_profile = _classify_material_profile(ticket.material_ids)
    completed = (
        tel_log is not None
        and tel_log.finished_at is not None
        and tel_log.final_health is WatchdogHealth.COMPLETED
        and tel_log.final_printer_state is PrinterRunState.FINISH
        and ticket.status in {"completed", "simulated"}
    )
    if live_telemetry and (
        live_telemetry.active_job_name != submitted_job_name(ticket)
        or (live_telemetry.mode is PrinterConnectionMode.MOCK) != (ticket.status == "simulated")
        or not completed
    ):
        live_telemetry = None
    bed_safe = _bed_safe(completed, live_telemetry)
    plate_objects = ticket.plate_objects
    skipped_set = {o.identify_id for o in plate_objects if o.skipped}
    if tel_log is not None:
        skipped_set.update(tel_log.skipped_object_ids)
    skipped = sorted(skipped_set)

    milestones = list(tel_log.milestones) if tel_log is not None else []
    latest_snap = milestones[-1] if milestones else None
    events = list(tel_log.events) if tel_log is not None else []
    active_alerts = [
        e
        for e in events
        if not e.acknowledged and e.severity in {Severity.WARN, Severity.FAIL, Severity.CRITICAL}
    ]
    temp_history = [
        (s.elapsed_s, s.nozzle_temp_c, s.nozzle_target_c, s.bed_temp_c, s.bed_target_c)
        for s in (tel_log.samples[-MAX_TEMP_HISTORY_POINTS:] if tel_log is not None else [])
    ]

    return PrintMonitorStatus(
        active=False,
        advisory_only=get_watchdog_advisory_only(),
        project_id=ticket.project_id,
        print_id=print_id,
        iteration=ticket.iteration,
        health=tel_log.final_health if tel_log is not None else WatchdogHealth.IDLE,
        started_at=tel_log.started_at if tel_log is not None else None,
        finished_at=tel_log.finished_at if tel_log is not None else None,
        latest_snapshot_url=latest_snap.url if latest_snap is not None else None,
        latest_snapshot_sha256=latest_snap.sha256 if latest_snap is not None else None,
        latest_snapshot_at=latest_snap.captured_at if latest_snap is not None else None,
        milestones=milestones,
        air_timers=AirQualityTimerState(
            material_profile=mat_profile,
            window_ventilation_required=(mat_profile == "petg_cf"),
            hepa_carbon_required=True,
            elapsed_print_s=tel_log.duration_s if tel_log is not None else 0,
            petg_cf_cooldown_active=(
                tel_log is not None
                and tel_log.finished_at is not None
                and mat_profile == "petg_cf"
                and not bed_safe
            ),
            bed_temp_c=live_telemetry.bed_temp_c if live_telemetry else 0.0,
            bed_safe_to_remove=bed_safe,
            advisory_text=ticket.air_quality_advisory,
        ),
        events=events,
        active_alerts=active_alerts,
        plate_objects=[
            o.model_copy(update={"skipped": o.identify_id in skipped_set}) for o in plate_objects
        ],
        label_object_enabled=ticket.label_object_enabled,
        skipped_object_ids=skipped,
        temp_history=temp_history,
        telemetry_log_rel_path=(
            f"{ProjectFiles.PRINTS_DIR}/{print_id}/{PrintFiles.TELEMETRY_JSON}"
            if tel_log is not None
            else None
        ),
    )


__all__ = [
    "BED_DEVIATION_THRESHOLD_C",
    "BED_MIN_MONITORED_TARGET_C",
    "BED_SUSTAINED_SECONDS",
    "DEFAULT_CV_SAMPLE_INTERVAL_S",
    "DEFAULT_VERIFY_INTERVAL_S",
    "DEFAULT_VERIFY_REQUIRED_FRAMES",
    "NOZZLE_DEVIATION_THRESHOLD_C",
    "NOZZLE_MIN_MONITORED_TARGET_C",
    "NOZZLE_RAIL_MAX_C",
    "NOZZLE_RAIL_MIN_C",
    "NOZZLE_SUSTAINED_SECONDS",
    "PETG_CF_SAFE_REMOVE_TEMP_C",
    "PLA_WINDOW_THRESHOLD_S",
    "POST_PRINT_PURIFY_TARGET_S",
    "PrintWatchdog",
    "load_persisted_print_monitor_status",
    "matches_print_job",
]
