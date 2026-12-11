"""Native macOS ``LocalAuthentication`` (Touch ID / system password) human-presence verifier.

Compiles and caches a tiny Swift helper binary via ``swiftc`` that invokes
``LAContext().evaluatePolicy(.deviceOwnerAuthentication, localizedReason: ...)``
with deterministic exit codes:
- ``0``: approved by the physically present device owner
- ``1``: denied or cancelled
- ``2``: unavailable (no biometry/passcode, headless non-GUI session, or unsupported platform)

Security invariants:
- Fail-closed on every error, timeout, missing toolchain, or non-macOS host.
- Action context is sanitized to remove control characters and never includes secrets.
- Supports clean dependency injection via :class:`LocalAuthVerifier` so unit tests
  never prompt real Touch ID during offline ``pytest`` runs.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Literal, Protocol, runtime_checkable

LocalAuthStatus = Literal["approved", "denied", "unavailable"]

_DEFAULT_AUTH_TIMEOUT_S: Final[float] = 120.0
_DEFAULT_COMPILE_TIMEOUT_S: Final[float] = 60.0
_MAX_REASON_CHARS: Final[int] = 280
_CONTROL_WS_RE: Final[re.Pattern[str]] = re.compile(r"[\x00-\x1f\x7f]+")

_SWIFT_AUTH_HELPER_SOURCE: Final[str] = """\
import Foundation
import LocalAuthentication

final class AuthOutcomeBox: @unchecked Sendable {
    var exitCode: Int32 = 1
    var errorMessage: String? = nil
}

let args = CommandLine.arguments
let rawReason = args.count >= 2 ? args[1].trimmingCharacters(in: .whitespacesAndNewlines) : ""
let reason = rawReason.isEmpty ? "Approve 3D Harness physical printer action" : rawReason

let context = LAContext()
var canEvalError: NSError?
guard context.canEvaluatePolicy(.deviceOwnerAuthentication, error: &canEvalError) else {
    let message = canEvalError?.localizedDescription ?? "macOS LocalAuthentication unavailable"
    FileHandle.standardError.write(Data((message + "\\n").utf8))
    exit(2)
}

let semaphore = DispatchSemaphore(value: 0)
let box = AuthOutcomeBox()

context.evaluatePolicy(.deviceOwnerAuthentication, localizedReason: reason) { success, err in
    if success {
        box.exitCode = 0
    } else if let nsErr = err as NSError? {
        box.errorMessage = nsErr.localizedDescription
        if nsErr.domain == LAErrorDomain,
           let code = LAError.Code(rawValue: nsErr.code),
           (code == .biometryNotAvailable || code == .passcodeNotSet) {
            box.exitCode = 2
        } else {
            box.exitCode = 1
        }
    } else {
        box.errorMessage = "Authentication denied"
        box.exitCode = 1
    }
    semaphore.signal()
}

semaphore.wait()
if let msg = box.errorMessage {
    FileHandle.standardError.write(Data((msg + "\\n").utf8))
}
exit(box.exitCode)
"""

_SWIFT_SOURCE_SHA16: Final[str] = hashlib.sha256(
    _SWIFT_AUTH_HELPER_SOURCE.encode("utf-8")
).hexdigest()[:16]

_ACTION_LABELS: Final[dict[str, str]] = {
    "unlock_studio": "Unlock Standalone 3D Studio Controls",
    "app_start_print": "Start Physical Print",
    "cli_execute_print": "Start Physical Print (CLI)",
    "app_start_ams_drying": "Start AMS 2 Pro Drying",
    "app_pause_print": "Pause Active Print",
    "app_resume_print": "Resume Paused Print",
    "app_stop_print": "Cancel / Stop Print",
    "app_skip_objects": "Skip Plate Objects",
}


def _sanitize_dialog_text(raw: str) -> str:
    cleaned = _CONTROL_WS_RE.sub(" ", raw).strip()
    return re.sub(r"\s{2,}", " ", cleaned)


def _format_duration_short(seconds: int | float | None) -> str | None:
    if seconds is None or isinstance(seconds, bool):
        return None
    if not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds <= 0:
        return None
    total_min = max(1, round(seconds / 60.0))
    hours, mins = divmod(total_min, 60)
    if hours > 0:
        return f"{hours}h {mins}m"
    return f"{mins}m"


@dataclass(frozen=True, slots=True)
class LocalAuthContext:
    """Human-readable physical action context rendered in the macOS Touch ID dialog."""

    action: str
    summary: str = ""
    project_id: str | None = None
    ticket_id: str | None = None
    material: str | None = None
    estimated_time_s: int | float | None = None
    total_weight_g: float | None = None
    plate_sha256: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    iteration: str | None = None
    view_id: str | None = None
    view_revision: str | None = None

    def format_localized_reason(self) -> str:
        """Build a concise, sanitized, human-readable prompt for ``LAContext``."""
        label = _ACTION_LABELS.get(self.action, _sanitize_dialog_text(self.action) or "Action")
        parts: list[str] = [f"approve 3D Harness: {label}"]

        if self.ticket_id and self.ticket_id.strip():
            parts.append(f"ticket {_sanitize_dialog_text(self.ticket_id)}")
        if self.iteration:
            parts.append(f"version {_sanitize_dialog_text(self.iteration)}")
        if self.view_id:
            parts.append(f"view {_sanitize_dialog_text(self.view_id)}")
        if self.view_revision:
            parts.append(f"revision {_sanitize_dialog_text(self.view_revision)[:12]}")
        if self.project_id and self.project_id.strip():
            parts.append(f"project {_sanitize_dialog_text(self.project_id)}")
        if self.material and self.material.strip():
            parts.append(f"material {_sanitize_dialog_text(self.material)}")

        dur_str = _format_duration_short(self.estimated_time_s)
        if dur_str is not None:
            parts.append(f"time {dur_str}")

        if (
            self.total_weight_g is not None
            and not isinstance(self.total_weight_g, bool)
            and isinstance(self.total_weight_g, (int, float))
            and math.isfinite(self.total_weight_g)
            and self.total_weight_g > 0
        ):
            parts.append(f"mass {self.total_weight_g:.1f}g")

        if self.plate_sha256 and self.plate_sha256.strip():
            short_sha = _sanitize_dialog_text(self.plate_sha256)[:12]
            if short_sha:
                parts.append(f"sha {short_sha}")

        if self.summary and self.summary.strip():
            clean_summary = _sanitize_dialog_text(self.summary)
            if clean_summary:
                parts.append(clean_summary)

        joined = " | ".join(parts)
        if len(joined) > _MAX_REASON_CHARS:
            return joined[: _MAX_REASON_CHARS - 3].rstrip() + "..."
        return joined


@dataclass(frozen=True, slots=True)
class LocalAuthResult:
    """Outcome of a human-presence verification attempt (always fail-closed)."""

    approved: bool
    status: LocalAuthStatus
    reason: str
    mechanism: str = "macos_local_authentication"


@runtime_checkable
class LocalAuthVerifier(Protocol):
    """Protocol for injectable human-presence verifiers (Touch ID in prod, mocks in tests)."""

    def verify(self, context: LocalAuthContext) -> LocalAuthResult:
        """Verify physical human approval for ``context``; return fail-closed result."""


class CallbackLocalAuthVerifier:
    """Deterministic injectable verifier for offline tests and harnesses."""

    def __init__(
        self,
        handler: Callable[[LocalAuthContext], LocalAuthResult | bool],
        *,
        mechanism: str = "callback_test_verifier",
    ) -> None:
        self._handler = handler
        self._mechanism = mechanism
        self.calls: list[LocalAuthContext] = []

    def verify(self, context: LocalAuthContext) -> LocalAuthResult:
        self.calls.append(context)
        try:
            outcome = self._handler(context)
        except Exception as exc:
            return LocalAuthResult(
                approved=False,
                status="unavailable",
                reason=f"Local authentication verifier error: {exc}",
                mechanism=self._mechanism,
            )
        if isinstance(outcome, LocalAuthResult):
            return outcome
        if outcome is True:
            return LocalAuthResult(
                approved=True,
                status="approved",
                reason="Approved by test local auth verifier",
                mechanism=self._mechanism,
            )
        return LocalAuthResult(
            approved=False,
            status="denied",
            reason="Denied by test local auth verifier",
            mechanism=self._mechanism,
        )


def default_local_auth_cache_dir() -> Path:
    """Return user-scoped private cache directory for the compiled Swift helper binary."""
    override = os.environ.get("HARNESS_LOCAL_AUTH_CACHE_DIR", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return (Path.home() / ".cache" / "3d-harness" / "local_auth").resolve()


class MacOSLocalAuthVerifier:
    """Native macOS Touch ID / password verifier backed by a cached ``swiftc`` helper binary."""

    def __init__(
        self,
        *,
        cache_dir: Path | None = None,
        swiftc_path: str = "swiftc",
        auth_timeout_s: float = _DEFAULT_AUTH_TIMEOUT_S,
        compile_timeout_s: float = _DEFAULT_COMPILE_TIMEOUT_S,
        platform_name: str | None = None,
    ) -> None:
        self._cache_dir = cache_dir
        self._swiftc_path = swiftc_path
        self._auth_timeout_s = max(1.0, float(auth_timeout_s))
        self._compile_timeout_s = max(5.0, float(compile_timeout_s))
        self._platform_name = platform_name
        self._compile_lock = threading.Lock()

    @property
    def helper_binary_path(self) -> Path:
        base = self._cache_dir if self._cache_dir is not None else default_local_auth_cache_dir()
        return base / f"harness-local-auth-{_SWIFT_SOURCE_SHA16}"

    def _active_platform(self) -> str:
        return self._platform_name if self._platform_name is not None else sys.platform

    def ensure_helper_compiled(self) -> Path:
        """Compile and cache the Swift ``LocalAuthentication`` helper binary atomically."""
        if self._active_platform() != "darwin":
            raise RuntimeError("macOS LocalAuthentication helper is only supported on macOS")

        target = self.helper_binary_path
        if target.is_file() and os.access(target, os.X_OK):
            return target

        with self._compile_lock:
            if target.is_file() and os.access(target, os.X_OK):
                return target

            cache_dir = target.parent
            cache_dir.mkdir(parents=True, exist_ok=True)
            os.chmod(cache_dir, 0o700)

            with tempfile.TemporaryDirectory(prefix="local-auth-build-", dir=str(cache_dir)) as td:
                tmp_dir = Path(td)
                src_path = tmp_dir / "local_auth_helper.swift"
                tmp_bin = tmp_dir / f"{target.name}.tmp"
                src_path.write_text(_SWIFT_AUTH_HELPER_SOURCE, encoding="utf-8")

                proc = subprocess.run(
                    [
                        self._swiftc_path,
                        "-O",
                        "-framework",
                        "LocalAuthentication",
                        str(src_path),
                        "-o",
                        str(tmp_bin),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=self._compile_timeout_s,
                    check=False,
                )
                if proc.returncode != 0 or not tmp_bin.is_file():
                    err_tail = (proc.stderr or proc.stdout or "").strip()[-400:]
                    raise RuntimeError(
                        f"swiftc failed compiling LocalAuthentication helper "
                        f"(rc={proc.returncode}): {err_tail}"
                    )
                os.chmod(tmp_bin, 0o700)
                os.replace(tmp_bin, target)

            return target

    def verify(self, context: LocalAuthContext) -> LocalAuthResult:
        """Invoke macOS Touch ID / password dialog for ``context`` (strictly fail-closed)."""
        if self._active_platform() != "darwin":
            return LocalAuthResult(
                approved=False,
                status="unavailable",
                reason="macOS LocalAuthentication is unavailable on this platform.",
            )

        try:
            helper = self.ensure_helper_compiled()
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
            return LocalAuthResult(
                approved=False,
                status="unavailable",
                reason=f"Unable to prepare macOS LocalAuthentication helper: {exc}",
            )

        reason_text = context.format_localized_reason()
        try:
            proc = subprocess.run(
                [str(helper), reason_text],
                capture_output=True,
                text=True,
                timeout=self._auth_timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return LocalAuthResult(
                approved=False,
                status="denied",
                reason="macOS LocalAuthentication timed out before approval.",
            )
        except OSError as exc:
            return LocalAuthResult(
                approved=False,
                status="unavailable",
                reason=f"Failed executing macOS LocalAuthentication helper: {exc}",
            )

        stderr_msg = _sanitize_dialog_text(proc.stderr or "")
        if proc.returncode == 0:
            return LocalAuthResult(
                approved=True,
                status="approved",
                reason="Approved via macOS LocalAuthentication (Touch ID / system password).",
            )
        if proc.returncode == 1:
            return LocalAuthResult(
                approved=False,
                status="denied",
                reason=stderr_msg or "Authentication denied or cancelled by user.",
            )
        if proc.returncode == 2:
            return LocalAuthResult(
                approved=False,
                status="unavailable",
                reason=stderr_msg or "macOS LocalAuthentication unavailable on this host.",
            )
        return LocalAuthResult(
            approved=False,
            status="unavailable",
            reason=(
                stderr_msg
                or f"macOS LocalAuthentication helper exited unexpectedly (rc={proc.returncode})."
            ),
        )


def default_local_auth_verifier() -> LocalAuthVerifier:
    """Return the default production verifier (:class:`MacOSLocalAuthVerifier`)."""
    return MacOSLocalAuthVerifier()


__all__ = [
    "CallbackLocalAuthVerifier",
    "LocalAuthContext",
    "LocalAuthResult",
    "LocalAuthStatus",
    "LocalAuthVerifier",
    "MacOSLocalAuthVerifier",
    "default_local_auth_cache_dir",
    "default_local_auth_verifier",
]
