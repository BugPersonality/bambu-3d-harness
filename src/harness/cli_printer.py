"""Printer onboarding, read-only diagnostics, Touch-ID CLI execution, and Studio server CLI.

Security invariants:
- ``harness printer setup`` collects the LAN access code EXCLUSIVELY via ``getpass.getpass()``
  (zero ``--access-code`` CLI flag) and stores secrets ONLY in macOS Keychain.
- ``harness printer status``, ``forget``, and ``smoke-test`` perform ZERO physical actuation
  and redact IP, serial, access code, and camera URL credentials from every output surface.
- ``harness printer execute <project> <pNNN>`` strictly requires 4-item checklist confirmation
  AND live macOS ``LocalAuthentication`` (Touch ID / password) approval BEFORE invoking the
  fail-closed ``PrinterAdapter.start_print`` safety gate.
- ``harness studio serve`` binds strictly to ``127.0.0.1`` with ``StandaloneHttpTransport``
  Touch ID protection and never prints session cookies or UI tokens.
"""

from __future__ import annotations

import argparse
import contextlib
import getpass
import io
import json
import os
import sys
import tempfile
import time
import urllib.parse
import webbrowser
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PIL import Image
from pydantic import ValidationError

from harness.config import (
    KEYCHAIN_SERVICE_NAME,
    P2S_FTPS_PORT,
    PRINT_ID_RE,
    STUDIO_LOOPBACK_HOST,
    PrintFiles,
    ProjectFiles,
)
from harness.contracts import (
    LedgerEntry,
    PrintChecklistAck,
    ProjectPhase,
    StagedPrintTicket,
    utc_now,
)
from harness.io_atomic import atomic_write_text, flock_directory
from harness.printer.ftps import ImplicitFTP_TLS, probe_emmc_upload_dir
from harness.printer.keychain import CredentialStore, MacOSKeychainStore, PrinterCredentials
from harness.printer.local_auth import (
    LocalAuthContext,
    LocalAuthVerifier,
    default_local_auth_verifier,
)
from harness.printer.telemetry import redact_secrets
from harness.project import append_ledger, load_project_state, resolve_project_dir

InputPromptFn = Callable[[str], str]
SecretPromptFn = Callable[[str], str]


def _emit(payload: Any, *, as_json: bool, text: str) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False, default=str), flush=True)
    else:
        print(text, flush=True)


def _extract_secret_tokens(creds: PrinterCredentials | None) -> tuple[str, ...]:
    if creds is None:
        return ()
    tokens = [creds.access_code, creds.serial, creds.ip]
    if creds.go2rtc_frame_url:
        tokens.append(creds.go2rtc_frame_url)
        parsed = urllib.parse.urlsplit(creds.go2rtc_frame_url)
        if parsed.password:
            tokens.append(parsed.password)
        if parsed.username:
            tokens.append(parsed.username)
        if parsed.query:
            tokens.append(parsed.query)
    return tuple(t for t in tokens if t)


def _safe_redact(text: str, secret_tokens: tuple[str, ...]) -> str:
    return redact_secrets(text, secrets=secret_tokens)


def register_printer_and_studio_subparsers(sub: Any) -> None:
    """Register ``harness printer ...`` and ``harness studio serve`` on the CLI parser."""
    # ------------------------------------------------------------------
    # harness printer ...
    # ------------------------------------------------------------------
    p_printer = sub.add_parser(
        "printer",
        help="Bambu P2S onboarding, Keychain status, read-only smoke-test, and Touch-ID execute.",
    )
    p_printer_sub = p_printer.add_subparsers(dest="printer_cmd", required=True)

    # NOTE: Strictly ZERO --access-code flag! Access code is always read via getpass().
    p_setup = p_printer_sub.add_parser(
        "setup",
        help="Store Bambu P2S LAN credentials in macOS Keychain (interactive hidden access code).",
    )
    p_setup.add_argument(
        "--ip", default=None, help="Printer LAN IPv4 address (prompted if omitted)."
    )
    p_setup.add_argument(
        "--serial", default=None, help="Printer serial number (prompted if omitted)."
    )
    p_setup.add_argument(
        "--go2rtc-url",
        dest="go2rtc_url",
        default=None,
        help="Optional go2rtc frame snapshot URL.",
    )
    p_setup.add_argument(
        "--profile", default="default", help="Credential profile name (default: default)."
    )
    p_setup.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")

    p_pstatus = p_printer_sub.add_parser(
        "status",
        help="Read-only Keychain configuration check and optional live telemetry snapshot.",
    )
    p_pstatus.add_argument(
        "--profile", default="default", help="Credential profile name (default: default)."
    )
    p_pstatus.add_argument(
        "--live",
        action="store_true",
        help="Attempt a brief read-only LAN MQTT telemetry snapshot.",
    )
    p_pstatus.add_argument(
        "--mock",
        action="store_true",
        help="Read telemetry from offline MockP2SAdapter instead of LAN.",
    )
    p_pstatus.add_argument(
        "--timeout",
        type=float,
        default=5.0,
        help="Seconds to wait for live MQTT pushall telemetry (default: 5.0).",
    )
    p_pstatus.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")

    p_forget = p_printer_sub.add_parser(
        "forget",
        help="Delete stored Bambu P2S credentials from macOS Keychain.",
    )
    p_forget.add_argument(
        "--profile", default="default", help="Credential profile name (default: default)."
    )
    p_forget.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")

    p_smoke = p_printer_sub.add_parser(
        "smoke-test",
        help="Strictly read-only/diagnostic P2S MQTT, FTPS, and camera probe (zero actuation).",
    )
    p_smoke.add_argument(
        "--profile", default="default", help="Credential profile name (default: default)."
    )
    p_smoke.add_argument(
        "--timeout",
        type=float,
        default=10.0,
        help="Seconds to wait for MQTT/FTPS/camera probes (default: 10.0).",
    )
    p_smoke.add_argument(
        "--skip-ftps-write",
        action="store_true",
        help="Skip benign FTPS probe-file upload+delete check (directory listing only).",
    )
    p_smoke.add_argument(
        "--skip-camera",
        action="store_true",
        help="Skip RTSPS/go2rtc bed camera snapshot probe.",
    )
    p_smoke.add_argument(
        "--dump-dir",
        type=Path,
        default=None,
        help="Optional directory to write redacted diagnostic JSON and bed snapshot.",
    )
    p_smoke.add_argument(
        "--mock",
        action="store_true",
        help="Run diagnostic pipeline against offline MockP2SAdapter.",
    )
    p_smoke.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")

    p_exec = p_printer_sub.add_parser(
        "execute",
        help="Touch-ID-gated execution of a staged print ticket (prints/<pNNN>/staged.json).",
    )
    p_exec.add_argument("project", help="Project ID or path to project directory.")
    p_exec.add_argument("print_id", help="Staged print ticket ID (e.g. p001).")
    p_exec.add_argument(
        "--profile",
        default="default",
        help="Keychain printer profile name (default: 'default').",
    )
    p_exec.add_argument(
        "--timeout",
        type=float,
        default=10.0,
        help="Seconds to wait for live MQTT pushall telemetry before starting (default: 10.0).",
    )
    p_exec.add_argument(
        "--mock",
        action="store_true",
        help="Use offline MockP2SAdapter instead of live LAN printer adapter.",
    )
    p_exec.add_argument(
        "--bed-clear",
        action="store_true",
        help="Confirm build plate is clean, dry, and physically clear.",
    )
    p_exec.add_argument(
        "--plate-verified",
        action="store_true",
        help="Confirm installed plate matches sliced profile.",
    )
    p_exec.add_argument(
        "--ventilation-ok",
        action="store_true",
        help="Confirm correct AMS spools and 15 m² ventilation/HEPA+carbon.",
    )
    p_exec.add_argument(
        "--nozzle-verified",
        action="store_true",
        help="Confirm installed nozzle and layer preview match ticket.",
    )
    p_exec.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")

    # ------------------------------------------------------------------
    # harness studio serve
    # ------------------------------------------------------------------
    p_studio = sub.add_parser(
        "studio",
        help="Standalone loopback 3D Studio server for Codex App / Codex CLI (Touch-ID gated).",
    )
    p_studio_sub = p_studio.add_subparsers(dest="studio_cmd", required=True)

    p_serve = p_studio_sub.add_parser(
        "serve",
        help="Start 127.0.0.1 3D Studio with Touch-ID StandaloneHttpTransport and print URL.",
    )
    p_serve.add_argument("--project", default=None, help="Optional initial project ID.")
    p_serve.add_argument("--iteration", default=None, help="Optional initial iteration (vNNN).")
    p_serve.add_argument(
        "--port",
        type=int,
        default=0,
        help="Loopback 127.0.0.1 port (default: 0 for ephemeral free port).",
    )
    p_serve.add_argument(
        "--studio-html",
        type=Path,
        default=None,
        help="Optional override path for single-file studio/dist/index.html.",
    )
    p_serve.add_argument(
        "--mock",
        action="store_true",
        help="Use offline MockP2SAdapter instead of live LAN printer adapter.",
    )
    p_serve.add_argument(
        "--open",
        action="store_true",
        dest="open_browser",
        help="Open the loopback 3D Studio URL in the default browser.",
    )
    p_serve.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Optional seconds to run before shutting down cleanly.",
    )
    p_serve.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")


def run_printer_setup(
    args: argparse.Namespace,
    *,
    store: CredentialStore | None = None,
    input_fn: InputPromptFn = input,
    getpass_fn: SecretPromptFn = getpass.getpass,
) -> int:
    """Interactive Keychain setup using hidden ``getpass`` for the LAN access code."""
    cred_store = store if store is not None else MacOSKeychainStore()
    profile = str(args.profile).strip() or "default"

    raw_ip = args.ip if args.ip is not None else input_fn("Bambu P2S LAN IP address: ")
    raw_serial = args.serial if args.serial is not None else input_fn("Bambu P2S Serial Number: ")
    raw_access = getpass_fn("Bambu P2S LAN Access Code (hidden): ")
    raw_go2rtc = args.go2rtc_url

    ip = str(raw_ip or "").strip()
    serial = str(raw_serial or "").strip()
    access_code = str(raw_access or "").strip()
    go2rtc_url = (
        str(raw_go2rtc).strip()
        if raw_go2rtc is not None and str(raw_go2rtc).strip()
        else None
    )

    if not ip or not serial or not access_code:
        print(
            "error: IP address, serial number, and LAN access code are all required.",
            file=sys.stderr,
        )
        return 1

    creds = PrinterCredentials(
        ip=ip,
        serial=serial,
        access_code=access_code,
        go2rtc_frame_url=go2rtc_url,
    )
    cred_store.set_credentials(creds, profile=profile)
    payload = {
        "ok": True,
        "profile": profile,
        "keychain_service": KEYCHAIN_SERVICE_NAME,
        "stored": True,
        "credentials": creds.redacted_dict(),
    }
    _emit(
        payload,
        as_json=args.as_json,
        text=(
            f"Saved Bambu P2S credentials in macOS Keychain "
            f"(service={KEYCHAIN_SERVICE_NAME}, profile={profile}; values redacted)."
        ),
    )
    return 0


def run_printer_status(
    args: argparse.Namespace,
    *,
    store: CredentialStore | None = None,
    adapter_factory: Callable[[], Any] | None = None,
) -> int:
    """Read-only Keychain status & optional live/mock telemetry snapshot."""
    cred_store = store if store is not None else MacOSKeychainStore()
    profile = str(args.profile).strip() or "default"
    creds = cred_store.get_credentials(profile=profile)
    secret_tokens = _extract_secret_tokens(creds)

    payload: dict[str, Any] = {
        "ok": True,
        "profile": profile,
        "keychain_service": KEYCHAIN_SERVICE_NAME,
        "configured": creds is not None,
        "credentials": creds.redacted_dict() if creds is not None else None,
        "printer_mode_env": os.environ.get("HARNESS_PRINTER_MODE", "mock").strip().lower(),
        "telemetry": None,
    }

    if args.mock or args.live:
        adapter: Any = None
        try:
            if adapter_factory is not None:
                adapter = adapter_factory()
            elif args.mock:
                from harness.printer.mock_adapter import MockP2SAdapter

                adapter = MockP2SAdapter()
            else:
                if creds is None:
                    payload["ok"] = False
                    payload["error"] = "credentials_not_configured"
                    _emit(
                        payload,
                        as_json=args.as_json,
                        text=(
                            f"No Keychain credentials found for profile {profile!r}. "
                            "Run `uv run harness printer setup` first."
                        ),
                    )
                    return 1
                from harness.printer.lan_adapter import BambuP2SLanAdapter

                adapter = BambuP2SLanAdapter(
                    cred_store,
                    profile=profile,
                    timeout_s=max(1.0, float(args.timeout)),
                )
                adapter.connect()
                deadline = time.monotonic() + max(0.2, float(args.timeout))
                while time.monotonic() < deadline:
                    if adapter.get_telemetry().online:
                        break
                    time.sleep(0.1)

            snap = adapter.get_telemetry()
            payload["telemetry"] = snap.model_dump(mode="json")
        except Exception as exc:
            payload["ok"] = False
            payload["error"] = _safe_redact(str(exc), secret_tokens)
            _emit(
                payload,
                as_json=args.as_json,
                text=f"Printer status check failed: {payload['error']}",
            )
            return 1
        finally:
            if adapter is not None:
                with contextlib.suppress(Exception):
                    adapter.disconnect()

    tel = payload.get("telemetry")
    if isinstance(tel, dict):
        text = (
            f"Printer Keychain [{profile}]: configured={payload['configured']} | "
            f"mode={tel.get('mode')} online={tel.get('online')} state={tel.get('state')} "
            f"nozzle={tel.get('nozzle_diameter_mm')}mm "
            f"plate={tel.get('plate_type') or 'unreported'} "
            f"trays={len(tel.get('ams_trays') or [])} hms={len(tel.get('hms_alerts') or [])}"
        )
    else:
        text = (
            f"Printer Keychain [{profile}]: configured={payload['configured']} "
            f"(service={KEYCHAIN_SERVICE_NAME}, "
            f"HARNESS_PRINTER_MODE={payload['printer_mode_env']})."
        )
    _emit(payload, as_json=args.as_json, text=text)
    return 0


def run_printer_forget(
    args: argparse.Namespace,
    *,
    store: CredentialStore | None = None,
) -> int:
    """Remove Bambu P2S credentials for ``profile`` from macOS Keychain."""
    cred_store = store if store is not None else MacOSKeychainStore()
    profile = str(args.profile).strip() or "default"
    existed = cred_store.has_credentials(profile=profile)
    cred_store.delete_credentials(profile=profile)
    payload = {
        "ok": True,
        "profile": profile,
        "keychain_service": KEYCHAIN_SERVICE_NAME,
        "removed": existed,
    }
    _emit(
        payload,
        as_json=args.as_json,
        text=(
            f"Removed Keychain credentials for profile {profile!r}."
            if existed
            else f"No Keychain credentials were stored for profile {profile!r}."
        ),
    )
    return 0


def run_printer_smoke_test(
    args: argparse.Namespace,
    *,
    store: CredentialStore | None = None,
    adapter_factory: Callable[[], Any] | None = None,
    ftps_factory: Callable[[float], ImplicitFTP_TLS] | None = None,
) -> int:
    """Run strictly read-only / diagnostic MQTT, FTPS, and camera smoke tests (zero actuation)."""
    cred_store = store if store is not None else MacOSKeychainStore()
    profile = str(args.profile).strip() or "default"
    timeout_s = max(0.5, float(args.timeout))
    dump_dir: Path | None = args.dump_dir.expanduser().resolve() if args.dump_dir else None
    if dump_dir is not None:
        dump_dir.mkdir(parents=True, exist_ok=True)

    creds = None if args.mock else cred_store.get_credentials(profile=profile)
    secret_tokens = _extract_secret_tokens(creds)

    steps: dict[str, dict[str, Any]] = {}
    if args.mock:
        steps["keychain"] = {
            "status": "skipped",
            "duration_ms": 0,
            "detail": "Offline --mock mode; Keychain credentials not required.",
        }
    elif creds is None:
        steps["keychain"] = {
            "status": "fail",
            "duration_ms": 0,
            "detail": (
                f"No credentials in macOS Keychain for profile {profile!r}. "
                "Run `uv run harness printer setup` first."
            ),
        }
        report = {"ok": False, "profile": profile, "mock": False, "steps": steps}
        _emit(
            report,
            as_json=args.as_json,
            text=f"Smoke test failed: {steps['keychain']['detail']}",
        )
        return 1
    else:
        steps["keychain"] = {
            "status": "pass",
            "duration_ms": 0,
            "detail": f"Credentials loaded from {KEYCHAIN_SERVICE_NAME} ({creds.redacted_dict()})",
        }

    adapter: Any = None
    telemetry_dump: dict[str, Any] | None = None
    try:
        # 1. MQTT telemetry read-only probe
        t0 = time.monotonic()
        try:
            if adapter_factory is not None:
                adapter = adapter_factory()
            elif args.mock:
                from harness.printer.mock_adapter import MockP2SAdapter

                adapter = MockP2SAdapter()
            else:
                from harness.printer.lan_adapter import BambuP2SLanAdapter

                adapter = BambuP2SLanAdapter(cred_store, profile=profile, timeout_s=timeout_s)
                adapter.connect()
                deadline = time.monotonic() + timeout_s
                while time.monotonic() < deadline:
                    if adapter.get_telemetry().online:
                        break
                    time.sleep(0.1)

            snap = adapter.get_telemetry()
            telemetry_dump = snap.model_dump(mode="json")
            dur_ms = round((time.monotonic() - t0) * 1000)
            if snap.online:
                steps["mqtt_telemetry"] = {
                    "status": "pass",
                    "duration_ms": dur_ms,
                    "detail": (
                        f"online=True state={snap.state.value} "
                        f"nozzle={snap.nozzle_diameter_mm}mm "
                        f"plate={snap.plate_type or 'unreported'} "
                        f"trays={len(snap.ams_trays)} hms={len(snap.hms_alerts)}"
                    ),
                }
            else:
                steps["mqtt_telemetry"] = {
                    "status": "fail",
                    "duration_ms": dur_ms,
                    "detail": "Connected but no live pushall telemetry received before timeout.",
                }
        except Exception as exc:
            steps["mqtt_telemetry"] = {
                "status": "fail",
                "duration_ms": round((time.monotonic() - t0) * 1000),
                "detail": _safe_redact(str(exc), secret_tokens),
            }

        # 2. FTPS probe (directory listing + optional benign upload/delete)
        t1 = time.monotonic()
        try:
            if args.mock:
                files = adapter.list_files() if adapter is not None else []
                steps["ftps_probe"] = {
                    "status": "pass",
                    "duration_ms": round((time.monotonic() - t1) * 1000),
                    "detail": f"Mock eMMC listing succeeded ({len(files)} file(s)).",
                }
            else:
                assert creds is not None
                ftp = (
                    ftps_factory(timeout_s)
                    if ftps_factory is not None
                    else ImplicitFTP_TLS(timeout=timeout_s)
                )
                try:
                    ftp.connect(host=creds.ip, port=P2S_FTPS_PORT, timeout=timeout_s)
                    ftp.login("bblp", creds.access_code)
                    ftp.prot_p()
                    remote_dir, uri_prefix = probe_emmc_upload_dir(ftp)
                    entries = ftp.nlst()
                    write_note = "write-probe skipped"
                    if not args.skip_ftps_write:
                        probe_name = "_harness_smoke_probe.txt"
                        probe_bytes = io.BytesIO(b"3d-harness-ftps-smoke-probe\n")
                        ftp.storbinary(f"STOR {probe_name}", probe_bytes)
                        with contextlib.suppress(Exception):
                            ftp.delete(probe_name)
                        write_note = "write+delete probe OK"
                    steps["ftps_probe"] = {
                        "status": "pass",
                        "duration_ms": round((time.monotonic() - t1) * 1000),
                        "detail": (
                            f"dir={remote_dir} ({uri_prefix}) entries={len(entries)} ({write_note})"
                        ),
                    }
                finally:
                    with contextlib.suppress(Exception):
                        ftp.quit()
        except Exception as exc:
            steps["ftps_probe"] = {
                "status": "fail",
                "duration_ms": round((time.monotonic() - t1) * 1000),
                "detail": _safe_redact(str(exc), secret_tokens),
            }

        # 3. Camera snapshot probe (read-only)
        if args.skip_camera:
            steps["camera"] = {
                "status": "skipped",
                "duration_ms": 0,
                "detail": "Skipped by --skip-camera.",
            }
        else:
            t2 = time.monotonic()
            tmp_ctx: Any = contextlib.nullcontext()
            try:
                if dump_dir is not None:
                    snap_target = dump_dir / "bed_snapshot.png"
                else:
                    tmp_ctx = tempfile.TemporaryDirectory(prefix="harness-smoke-cam-")
                    snap_target = Path(tmp_ctx.__enter__()) / "bed_snapshot.png"

                if adapter is None:
                    raise RuntimeError("Printer adapter unavailable for camera probe")
                saved_path = adapter.capture_bed_snapshot(snap_target)
                with Image.open(saved_path) as img:
                    img_fmt = img.format
                    w, h = img.size
                    img.verify()
                size_bytes = saved_path.stat().st_size
                steps["camera"] = {
                    "status": "pass",
                    "duration_ms": round((time.monotonic() - t2) * 1000),
                    "detail": f"Captured valid {img_fmt} snapshot ({w}x{h}, {size_bytes} B).",
                }
            except Exception as exc:
                steps["camera"] = {
                    "status": "fail",
                    "duration_ms": round((time.monotonic() - t2) * 1000),
                    "detail": _safe_redact(str(exc), secret_tokens),
                }
            finally:
                with contextlib.suppress(Exception):
                    if isinstance(tmp_ctx, tempfile.TemporaryDirectory):
                        tmp_ctx.cleanup()
    finally:
        if adapter is not None:
            with contextlib.suppress(Exception):
                adapter.disconnect()

    overall_ok = all(step["status"] in {"pass", "skipped"} for step in steps.values())
    report = {
        "ok": overall_ok,
        "profile": profile,
        "mock": bool(args.mock),
        "steps": steps,
        "telemetry": telemetry_dump,
    }

    if dump_dir is not None:
        redacted_json = _safe_redact(
            json.dumps(report, indent=2, ensure_ascii=False, default=str),
            secret_tokens,
        )
        atomic_write_text(dump_dir / "smoke_report.json", redacted_json + "\n")

    lines = [
        f"P2S Smoke Test ({'PASS' if overall_ok else 'FAIL'}) "
        f"[profile={profile}, mock={bool(args.mock)}]:"
    ]
    for name, info in steps.items():
        lines.append(
            f"  - {name}: {info['status'].upper()} ({info['duration_ms']} ms) — {info['detail']}"
        )
    if dump_dir is not None:
        lines.append(f"  Diagnostics dumped to: {dump_dir / 'smoke_report.json'}")

    _emit(report, as_json=args.as_json, text="\n".join(lines))
    return 0 if overall_ok else 1


def _confirm_cli_checklist(
    args: argparse.Namespace,
    *,
    input_fn: InputPromptFn | None = None,
) -> PrintChecklistAck:
    """Resolve the 4-item Pre-Flight checklist from explicit flags or interactive Y/N prompts."""
    items = (
        (
            "bed_clear_confirmed",
            bool(args.bed_clear),
            "Build plate is clean, dry, and physically clear? [y/N]: ",
        ),
        (
            "plate_clean_and_correct",
            bool(args.plate_verified),
            "Installed plate matches sliced profile? [y/N]: ",
        ),
        (
            "material_and_ventilation_ok",
            bool(args.ventilation_ok),
            "Correct AMS spools loaded & 15 m² HEPA+carbon ventilation active? [y/N]: ",
        ),
        (
            "nozzle_and_preview_verified",
            bool(args.nozzle_verified),
            "Installed nozzle diameter & layer preview verified? [y/N]: ",
        ),
    )
    resolved: dict[str, bool] = {}
    interactive_allowed = input_fn is not None or sys.stdin.isatty()
    prompt_fn = input_fn if input_fn is not None else input

    for field_name, flag_val, prompt_text in items:
        if flag_val:
            resolved[field_name] = True
        elif interactive_allowed:
            try:
                ans = str(prompt_fn(prompt_text) or "").strip().lower()
            except EOFError:
                ans = ""
            resolved[field_name] = ans in {"y", "yes"}
        else:
            resolved[field_name] = False

    return PrintChecklistAck(**resolved)


def run_printer_execute(
    args: argparse.Namespace,
    repo_root: Path | None,
    *,
    store: CredentialStore | None = None,
    auth_verifier: LocalAuthVerifier | None = None,
    adapter_factory: Callable[[], Any] | None = None,
    input_fn: InputPromptFn | None = None,
) -> int:
    """Touch-ID-gated CLI execution of a staged print ticket using canonical safety gates."""
    proj_dir = resolve_project_dir(args.project, repo_root=repo_root)
    clean_pid = str(args.print_id).strip()
    if not PRINT_ID_RE.fullmatch(clean_pid):
        raise ValueError(f"Invalid print_id {args.print_id!r}; expected pNNN (e.g. p001)")

    staged_path = proj_dir / ProjectFiles.PRINTS_DIR / clean_pid / PrintFiles.STAGED_JSON
    if not staged_path.is_file():
        raise FileNotFoundError(f"Staged print ticket not found: {staged_path}")

    try:
        ticket = StagedPrintTicket.model_validate_json(staged_path.read_text(encoding="utf-8"))
    except (OSError, ValidationError, ValueError) as exc:
        raise ValueError(f"Corrupt staged print ticket {staged_path}: {exc}") from None

    if ticket.project_id != proj_dir.name:
        raise ValueError(
            f"Ticket project_id mismatch ({ticket.project_id!r} != {proj_dir.name!r})"
        )

    plate_path = (proj_dir / ticket.plate_rel_path).resolve()
    if not plate_path.is_relative_to(proj_dir.resolve()):
        raise ValueError(f"Staged plate path escapes project root: {ticket.plate_rel_path!r}")

    if ticket.status != "staged":
        not_staged_msg = (
            f"Ticket {ticket.ticket_id} is in status {ticket.status!r}; "
            "only 'staged' tickets may be executed."
        )
        payload = {
            "ok": False,
            "allowed": False,
            "started": False,
            "ticket_id": ticket.ticket_id,
            "error": "ticket_not_staged",
            "reasons": [not_staged_msg],
        }
        _emit(payload, as_json=args.as_json, text=f"Blocked: {not_staged_msg}")
        return 2

    est_min = max(1, round(ticket.estimated_time_s / 60.0)) if ticket.estimated_time_s else 0
    material_str = ", ".join(ticket.material_ids) if ticket.material_ids else "unknown"
    summary_lines = [
        f"Staged Print Ticket: {proj_dir.name} / {ticket.ticket_id} ({ticket.iteration})",
        f"  Materials : {material_str}",
        f"  Nozzle    : {ticket.expected_nozzle_mm} mm | Plate: {ticket.expected_plate_type}",
        f"  Estimate  : {est_min} min | {ticket.total_weight_g:.1f} g",
        f"  Plate SHA : {ticket.plate_sha256[:12]}... ({ticket.plate_rel_path})",
    ]
    if ticket.air_quality_advisory:
        summary_lines.append(f"  Air/Safety: {ticket.air_quality_advisory}")
    if ticket.warnings:
        summary_lines.append("  Warnings  : " + "; ".join(ticket.warnings))
    if not args.as_json:
        print("\n".join(summary_lines), flush=True)

    ack = _confirm_cli_checklist(args, input_fn=input_fn)
    if not ack.all_confirmed:
        reasons = [
            "All 4 Pre-Flight checklist confirmations are required before Touch ID approval."
        ]
        append_ledger(
            proj_dir,
            LedgerEntry(
                event_type="print_blocked",
                project_id=proj_dir.name,
                actor="user",
                iteration=ticket.iteration,
                ticket_id=ticket.ticket_id,
                status="blocked",
                artifact_sha256=ticket.plate_sha256,
                summary=f"CLI execute blocked for {ticket.ticket_id}: incomplete checklist",
                details={"reasons": reasons},
            ),
        )
        payload = {
            "ok": False,
            "allowed": False,
            "started": False,
            "ticket_id": ticket.ticket_id,
            "error": "checklist_incomplete",
            "reasons": reasons,
        }
        _emit(payload, as_json=args.as_json, text=f"Print blocked: {reasons[0]}")
        return 2

    cred_store: CredentialStore | None = None
    profile = str(getattr(args, "profile", "default") or "default").strip() or "default"
    raw_timeout = float(getattr(args, "timeout", 10.0))
    timeout_s = (
        raw_timeout
        if 0.2 <= raw_timeout <= 300.0
        else (0.2 if raw_timeout < 0.2 else 10.0)
    )
    if adapter_factory is None and not args.mock:
        cred_store = store if store is not None else MacOSKeychainStore()
        creds = cred_store.get_credentials(profile=profile)
        if creds is None:
            reasons = [
                f"No Keychain credentials found for profile {profile!r}. "
                "Run `uv run harness printer setup` first "
                "(or pass `--mock` explicitly for offline simulation)."
            ]
            payload = {
                "ok": False,
                "allowed": False,
                "started": False,
                "ticket_id": ticket.ticket_id,
                "error": "credentials_not_configured",
                "reasons": reasons,
            }
            _emit(payload, as_json=args.as_json, text=f"Print blocked: {reasons[0]}")
            return 2

    verifier = auth_verifier if auth_verifier is not None else default_local_auth_verifier()
    auth_ctx = LocalAuthContext(
        action="cli_execute_print",
        project_id=proj_dir.name,
        ticket_id=ticket.ticket_id,
        material=material_str,
        estimated_time_s=ticket.estimated_time_s,
        total_weight_g=ticket.total_weight_g,
        plate_sha256=ticket.plate_sha256,
    )
    auth_res = verifier.verify(auth_ctx)
    if not auth_res.approved:
        reasons = [f"macOS LocalAuthentication ({auth_res.status}): {auth_res.reason}"]
        append_ledger(
            proj_dir,
            LedgerEntry(
                event_type="print_blocked",
                project_id=proj_dir.name,
                actor="user",
                iteration=ticket.iteration,
                ticket_id=ticket.ticket_id,
                status="blocked",
                artifact_sha256=ticket.plate_sha256,
                summary=f"CLI execute blocked for {ticket.ticket_id}: local auth {auth_res.status}",
                details={"reasons": reasons, "auth_status": auth_res.status},
            ),
        )
        payload = {
            "ok": False,
            "allowed": False,
            "started": False,
            "ticket_id": ticket.ticket_id,
            "error": f"local_auth_{auth_res.status}",
            "reasons": reasons,
        }
        _emit(payload, as_json=args.as_json, text=f"Touch ID approval failed: {auth_res.reason}")
        return 2

    adapter: Any = None
    try:
        if adapter_factory is not None:
            adapter = adapter_factory()
        elif args.mock:
            from harness.printer.mock_adapter import MockP2SAdapter

            adapter = MockP2SAdapter()
        else:
            assert cred_store is not None
            from harness.printer.lan_adapter import BambuP2SLanAdapter

            adapter = BambuP2SLanAdapter(
                cred_store,
                profile=profile,
                timeout_s=max(1.0, timeout_s),
            )
            adapter.connect()
            deadline = time.monotonic() + timeout_s
            while time.monotonic() < deadline:
                if adapter.get_telemetry().online:
                    break
                time.sleep(0.05)

        old_phase: ProjectPhase | None = None
        started_ticket: StagedPrintTicket | None = None
        with flock_directory(proj_dir):
            cur_ticket = StagedPrintTicket.model_validate_json(
                staged_path.read_text(encoding="utf-8")
            )
            if cur_ticket.status != "staged":
                reasons = [
                    f"Ticket {cur_ticket.ticket_id} changed status to {cur_ticket.status!r}."
                ]
                payload = {
                    "ok": False,
                    "allowed": False,
                    "started": False,
                    "ticket_id": cur_ticket.ticket_id,
                    "error": "ticket_not_staged",
                    "reasons": reasons,
                }
                _emit(payload, as_json=args.as_json, text=f"Print blocked: {reasons[0]}")
                return 2

            gate = adapter.start_print(cur_ticket, plate_path, ack, raise_on_block=False)
            if not gate.allowed:
                append_ledger(
                    proj_dir,
                    LedgerEntry(
                        event_type="print_blocked",
                        project_id=proj_dir.name,
                        actor="user",
                        iteration=cur_ticket.iteration,
                        ticket_id=cur_ticket.ticket_id,
                        status="blocked",
                        artifact_sha256=cur_ticket.plate_sha256,
                        summary=f"CLI execute blocked by safety gate for {cur_ticket.ticket_id}",
                        details={"reasons": gate.reasons, "warnings": gate.warnings},
                    ),
                )
                payload = {
                    "ok": False,
                    "allowed": False,
                    "started": False,
                    "ticket_id": cur_ticket.ticket_id,
                    "error": "safety_gate_blocked",
                    "reasons": gate.reasons,
                    "warnings": gate.warnings,
                }
                _emit(
                    payload,
                    as_json=args.as_json,
                    text="Print blocked by safety gate: " + "; ".join(gate.reasons),
                )
                return 2

            started_ticket = cur_ticket.model_copy(update={"status": "started"})
            atomic_write_text(staged_path, started_ticket.model_dump_json(indent=2) + "\n")
            cur_state = load_project_state(proj_dir)
            old_phase = cur_state.phase
            if old_phase is not ProjectPhase.PRINT:
                updated_state = cur_state.model_copy(
                    update={"phase": ProjectPhase.PRINT, "updated_at": utc_now()}
                )
                atomic_write_text(
                    proj_dir / ProjectFiles.STATE,
                    updated_state.model_dump_json(indent=2) + "\n",
                )

        assert started_ticket is not None
        if old_phase is not None and old_phase is not ProjectPhase.PRINT:
            append_ledger(
                proj_dir,
                LedgerEntry(
                    event_type="phase_changed",
                    project_id=proj_dir.name,
                    actor="user",
                    iteration=started_ticket.iteration,
                    status="ok",
                    summary=f"Started physical print {started_ticket.ticket_id} via CLI (Touch ID)",
                    details={"from": old_phase.value, "to": ProjectPhase.PRINT.value},
                ),
            )
        append_ledger(
            proj_dir,
            LedgerEntry(
                event_type="print_started",
                project_id=proj_dir.name,
                actor="user",
                iteration=started_ticket.iteration,
                ticket_id=started_ticket.ticket_id,
                status="ok",
                artifact_sha256=started_ticket.plate_sha256,
                summary=(
                    f"Started print {started_ticket.ticket_id} ({started_ticket.iteration}) "
                    "via Touch-ID CLI"
                ),
                details={"warnings": gate.warnings, "via": "cli_execute"},
            ),
        )
        post_tel = adapter.get_telemetry()
        payload = {
            "ok": True,
            "allowed": True,
            "started": True,
            "ticket_id": started_ticket.ticket_id,
            "warnings": gate.warnings,
            "ticket": started_ticket.model_dump(mode="json"),
            "telemetry": post_tel.model_dump(mode="json"),
        }
        _emit(
            payload,
            as_json=args.as_json,
            text=(
                f"Print {started_ticket.ticket_id} started on Bambu P2S "
                f"(SHA-256 & Touch ID verified, state={post_tel.state.value})."
            ),
        )
        return 0
    finally:
        if adapter is not None:
            with contextlib.suppress(Exception):
                adapter.disconnect()


def run_studio_serve(
    args: argparse.Namespace,
    repo_root: Path | None,
    *,
    auth_verifier: LocalAuthVerifier | None = None,
    adapter_factory: Callable[[], Any] | None = None,
) -> int:
    """Start standalone loopback ``127.0.0.1`` 3D Studio with Touch-ID action endpoints."""
    from harness.mcp_server import create_mcp_server
    from harness.printer.mock_adapter import MockP2SAdapter

    adapter: Any | None = None
    if adapter_factory is not None:
        adapter = adapter_factory()
    elif args.mock:
        adapter = MockP2SAdapter()

    server = create_mcp_server(
        repo_root=repo_root,
        adapter=adapter,
        studio_html_path=args.studio_html,
        asset_host=STUDIO_LOOPBACK_HOST,
        asset_port=int(args.port),
        allow_missing_studio_html=True,
        local_auth_verifier=auth_verifier,
    )
    try:
        base_url = server.asset_server.base_url
        query: dict[str, str] = {}
        if args.project and str(args.project).strip():
            query["project"] = str(args.project).strip()
        if args.iteration and str(args.iteration).strip():
            query["iteration"] = str(args.iteration).strip()
        qs = urllib.parse.urlencode(query)
        studio_url = f"{base_url}/studio?{qs}" if qs else f"{base_url}/studio"

        payload = {
            "ok": True,
            "host": STUDIO_LOOPBACK_HOST,
            "port": server.asset_server.port,
            "base_url": base_url,
            "studio_url": studio_url,
            "auth_mode": "macos_local_authentication",
        }
        _emit(
            payload,
            as_json=args.as_json,
            text=(
                f"3D Studio standalone server running (loopback only, Touch-ID gated):\n"
                f"  {studio_url}\n"
                "Press Ctrl+C to stop."
            ),
        )
        if args.open_browser:
            with contextlib.suppress(Exception):
                webbrowser.open(studio_url)

        duration = args.duration
        if duration is not None:
            if float(duration) < 0.0:
                raise ValueError(f"--duration must be >= 0, got {duration}")
            deadline = time.monotonic() + float(duration)
            while time.monotonic() < deadline:
                time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))
        else:
            try:
                while True:
                    time.sleep(0.25)
            except KeyboardInterrupt:
                pass
        return 0
    finally:
        server.close()


def handle_printer_command(args: argparse.Namespace, repo_root: Path | None) -> int:
    """Dispatch ``harness printer <setup|status|forget|smoke-test|execute>``."""
    if args.printer_cmd == "setup":
        return run_printer_setup(args)
    if args.printer_cmd == "status":
        return run_printer_status(args)
    if args.printer_cmd == "forget":
        return run_printer_forget(args)
    if args.printer_cmd == "smoke-test":
        return run_printer_smoke_test(args)
    if args.printer_cmd == "execute":
        return run_printer_execute(args, repo_root)
    return 1


def handle_studio_command(args: argparse.Namespace, repo_root: Path | None) -> int:
    """Dispatch ``harness studio serve``."""
    if args.studio_cmd == "serve":
        return run_studio_serve(args, repo_root)
    return 1


__all__ = [
    "handle_printer_command",
    "handle_studio_command",
    "register_printer_and_studio_subparsers",
    "run_printer_execute",
    "run_printer_forget",
    "run_printer_setup",
    "run_printer_smoke_test",
    "run_printer_status",
    "run_studio_serve",
]
