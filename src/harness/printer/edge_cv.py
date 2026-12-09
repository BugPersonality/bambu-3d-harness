"""Optional local Edge CV defect detection (PrintGuard HTTP / ONNX) with EWMA smoothing.

Zero cold-import footprint: ``httpx``, ``onnxruntime``, ``PIL``, and ``numpy`` are
imported strictly lazily inside detector methods so importing this module (or
``harness.printer.watchdog``) never pulls heavy runtime libraries.

Falls back 100% safely to :class:`NoOpEdgeDefectDetector` when neither a local
PrintGuard sidecar nor an ONNX model is configured or reachable.
"""

from __future__ import annotations

import importlib
import ipaddress
import math
import os
import urllib.parse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Final, Literal, Protocol, runtime_checkable

from harness.contracts import EdgeCvVerdict, utc_now

ENV_PRINTGUARD_URL: Final[str] = "HARNESS_PRINTGUARD_URL"
ENV_PRINTGUARD_TOKEN: Final[str] = "HARNESS_PRINTGUARD_TOKEN"
ENV_PRINTGUARD_SCORE_PATH: Final[str] = "HARNESS_PRINTGUARD_SCORE_PATH"
ENV_PRINTGUARD_ALLOW_LAN: Final[str] = "HARNESS_PRINTGUARD_ALLOW_LAN"
ENV_PRINTGUARD_ONNX_MODEL: Final[str] = "HARNESS_PRINTGUARD_ONNX_MODEL"
ENV_PRINTGUARD_PROTOTYPES: Final[str] = "HARNESS_PRINTGUARD_PROTOTYPES"

DEFAULT_EWMA_ALPHA: Final[float] = 0.30
PLA_YELLOW_THRESHOLD: Final[float] = 0.55
PLA_VERIFY_THRESHOLD: Final[float] = 0.75
PLA_REQUIRED_STREAK: Final[int] = 3
PETG_CF_YELLOW_THRESHOLD: Final[float] = 0.65
PETG_CF_VERIFY_THRESHOLD: Final[float] = 0.85
PETG_CF_REQUIRED_STREAK: Final[int] = 4

_LOOPBACK_HOSTS: Final[frozenset[str]] = frozenset({"127.0.0.1", "localhost", "::1"})
_MAX_IMAGE_BYTES: Final[int] = 10 * 1024 * 1024  # 10 MiB hard frame cap


@dataclass(frozen=True)
class EdgeCvRawResult:
    """Single-frame raw inference result returned by an :class:`EdgeDefectDetector`."""

    available: bool
    backend: Literal["none", "http", "onnx"]
    raw_score: float | None
    defect_class: str | None = None
    status_note: str = ""


@runtime_checkable
class EdgeDefectDetector(Protocol):
    """Protocol implemented by local PrintGuard HTTP, ONNX, and no-op edge CV providers."""

    @property
    def backend(self) -> Literal["none", "http", "onnx"]:
        """Backend identifier (``"none"``, ``"http"``, or ``"onnx"``)."""

    def is_available(self) -> bool:
        """Return True if the local edge CV provider is ready to score bed snapshots."""

    def score_image(self, image_path: Path) -> EdgeCvRawResult:
        """Score a single bed snapshot image and return a defect probability in ``[0.0, 1.0]``."""


def _clamp_prob(value: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return min(1.0, max(0.0, float(value)))


def _is_petg_cf_material(material_ids: Sequence[str] | str | None) -> bool:
    if material_ids is None:
        return False
    items = [material_ids] if isinstance(material_ids, str) else list(material_ids)
    return any("petg" in str(m).lower() or "cf" in str(m).lower() for m in items)


def validate_printguard_url(url: str, *, allow_lan: bool = False) -> str:
    """Validate PrintGuard sidecar URL with loopback-only SSRF guard (optional RFC1918 LAN)."""
    cleaned = url.strip().rstrip("/")
    if not cleaned:
        raise ValueError("PrintGuard URL must not be empty")
    parsed = urllib.parse.urlsplit(cleaned)
    if parsed.scheme.lower() not in {"http", "https"}:
        raise ValueError(f"Unsupported PrintGuard URL scheme {parsed.scheme!r}")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("PrintGuard URL must not contain userinfo credentials")
    if parsed.query or parsed.fragment:
        raise ValueError("PrintGuard URL must not contain query parameters or fragments")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError("PrintGuard URL is missing a hostname")

    if host in _LOOPBACK_HOSTS:
        return cleaned

    try:
        ip = ipaddress.ip_address(host)
    except ValueError as exc:
        raise ValueError(
            f"PrintGuard host {host!r} rejected by SSRF guard (loopback only)"
        ) from exc

    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped

    if ip.is_unspecified:
        raise ValueError(
            f"PrintGuard host {host!r} rejected by SSRF guard (unspecified address forbidden)"
        )
    if ip.is_loopback:
        return cleaned
    if (
        allow_lan
        and ip.is_private
        and not ip.is_link_local
        and not ip.is_multicast
        and not ip.is_unspecified
    ):
        return cleaned
    raise ValueError(f"PrintGuard host {host!r} rejected by SSRF guard (loopback required)")


def _parse_printguard_score_payload(data: Any) -> tuple[float | None, str | None]:
    """Tolerantly extract defect score ``[0.0, 1.0]`` and optional class from PrintGuard JSON."""
    if not isinstance(data, Mapping):
        return None, None

    containers: list[Mapping[str, Any]] = [data]
    for nested_key in ("prediction", "result", "data", "detection"):
        nested = data.get(nested_key)
        if isinstance(nested, Mapping):
            containers.append(nested)

    score: float | None = None
    for box in containers:
        for key in (
            "score",
            "failure_probability",
            "defect_score",
            "defect_probability",
            "spaghetti_score",
            "probability",
            "confidence",
        ):
            val = box.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
                score = _clamp_prob(float(val))
                break
        if score is not None:
            break

    defect_class: str | None = None
    for box in containers:
        for key in ("defect_class", "label", "class_name", "status"):
            val = box.get(key)
            if isinstance(val, str) and val.strip():
                defect_class = val.strip()
                break
        if defect_class is not None:
            break

    return score, defect_class


class EwmaDefectSmoother:
    """Deterministic material-aware EWMA smoother & consecutive-frame streak tracker."""

    def __init__(
        self,
        *,
        material_ids: Sequence[str] | str | None = None,
        alpha: float = DEFAULT_EWMA_ALPHA,
        yellow_threshold: float | None = None,
        verify_threshold: float | None = None,
        required_consecutive_frames: int | None = None,
    ) -> None:
        if not (0.0 < alpha <= 1.0):
            raise ValueError(f"EWMA alpha must be in (0, 1], got {alpha!r}")
        is_cf = _is_petg_cf_material(material_ids)
        self.alpha: float = float(alpha)
        self.yellow_threshold: float = (
            float(yellow_threshold)
            if yellow_threshold is not None
            else (PETG_CF_YELLOW_THRESHOLD if is_cf else PLA_YELLOW_THRESHOLD)
        )
        self.verify_threshold: float = (
            float(verify_threshold)
            if verify_threshold is not None
            else (PETG_CF_VERIFY_THRESHOLD if is_cf else PLA_VERIFY_THRESHOLD)
        )
        self.required_consecutive_frames: int = (
            int(required_consecutive_frames)
            if required_consecutive_frames is not None
            else (PETG_CF_REQUIRED_STREAK if is_cf else PLA_REQUIRED_STREAK)
        )
        self._ewma_score: float = 0.0
        self._has_score: bool = False
        self._consecutive_defect_frames: int = 0

    @property
    def ewma_score(self) -> float | None:
        return self._ewma_score if self._has_score else None

    @property
    def consecutive_defect_frames(self) -> int:
        return self._consecutive_defect_frames

    @property
    def crossed_yellow(self) -> bool:
        return self._has_score and self._ewma_score >= self.yellow_threshold

    @property
    def crossed_verify(self) -> bool:
        return self._has_score and self._ewma_score >= self.verify_threshold

    @property
    def streak_reached(self) -> bool:
        return self._consecutive_defect_frames >= self.required_consecutive_frames

    def reset(self) -> None:
        """Reset EWMA score and defect streak (on stage mask, resume, or new print)."""
        self._ewma_score = 0.0
        self._has_score = False
        self._consecutive_defect_frames = 0

    def mask_for_stage(
        self,
        *,
        backend: Literal["none", "http", "onnx"] = "none",
        available: bool = False,
        stage_label: str | None = None,
        evaluated_at: datetime | None = None,
    ) -> EdgeCvVerdict:
        """Reset EWMA state and return a stage-masked :class:`EdgeCvVerdict`."""
        self.reset()
        note = (
            f"Edge CV masked during {stage_label}"
            if stage_label
            else "Edge CV masked during non-extrusion printer stage"
        )
        return EdgeCvVerdict(
            available=available,
            backend=backend,
            evaluated_at=evaluated_at or utc_now(),
            raw_score=None,
            ewma_score=None,
            ewma_alpha=self.alpha,
            yellow_threshold=self.yellow_threshold,
            verify_threshold=self.verify_threshold,
            consecutive_defect_frames=0,
            required_consecutive_frames=self.required_consecutive_frames,
            defect_class=None,
            masked_by_stage=True,
            status_note=note,
        )

    def update(
        self,
        raw: EdgeCvRawResult,
        *,
        evaluated_at: datetime | None = None,
    ) -> EdgeCvVerdict:
        """Fold a raw single-frame inference into EWMA state and return :class:`EdgeCvVerdict`."""
        ts = evaluated_at or utc_now()
        if not raw.available or raw.raw_score is None:
            return EdgeCvVerdict(
                available=False,
                backend=raw.backend,
                evaluated_at=ts,
                raw_score=None,
                ewma_score=self.ewma_score,
                ewma_alpha=self.alpha,
                yellow_threshold=self.yellow_threshold,
                verify_threshold=self.verify_threshold,
                consecutive_defect_frames=self._consecutive_defect_frames,
                required_consecutive_frames=self.required_consecutive_frames,
                defect_class=raw.defect_class,
                masked_by_stage=False,
                status_note=raw.status_note,
            )

        clamped = _clamp_prob(raw.raw_score)
        prev = self._ewma_score if self._has_score else 0.0
        self._ewma_score = round(self.alpha * clamped + (1.0 - self.alpha) * prev, 6)
        self._has_score = True
        if self._ewma_score >= self.verify_threshold:
            self._consecutive_defect_frames += 1
        else:
            self._consecutive_defect_frames = 0

        return EdgeCvVerdict(
            available=True,
            backend=raw.backend,
            evaluated_at=ts,
            raw_score=round(clamped, 6),
            ewma_score=self._ewma_score,
            ewma_alpha=self.alpha,
            yellow_threshold=self.yellow_threshold,
            verify_threshold=self.verify_threshold,
            consecutive_defect_frames=self._consecutive_defect_frames,
            required_consecutive_frames=self.required_consecutive_frames,
            defect_class=raw.defect_class,
            masked_by_stage=False,
            status_note=raw.status_note or "Edge CV active",
        )


class NoOpEdgeDefectDetector:
    """100% safe fallback detector when no local PrintGuard backend is configured."""

    @property
    def backend(self) -> Literal["none", "http", "onnx"]:
        return "none"

    def is_available(self) -> bool:
        return False

    def score_image(self, image_path: Path) -> EdgeCvRawResult:
        _ = image_path
        return EdgeCvRawResult(
            available=False,
            backend="none",
            raw_score=None,
            status_note="Edge CV not configured — P2S onboard NPU + thermal watchdog active",
        )


class PrintGuardHttpDetector:
    """Local PrintGuard sidecar HTTP client with strict loopback SSRF guard & graceful fallback."""

    def __init__(
        self,
        base_url: str,
        *,
        bearer_token: str | None = None,
        score_path: str = "/api/v1/score",
        timeout_s: float = 2.0,
        allow_lan: bool = False,
    ) -> None:
        self._base_url = validate_printguard_url(base_url, allow_lan=allow_lan)
        self._bearer_token = bearer_token.strip() if bearer_token else None
        clean_path = score_path.strip() or "/api/v1/score"
        if not clean_path.startswith("/"):
            clean_path = "/" + clean_path
        self._score_path = clean_path
        self._timeout_s = max(0.1, float(timeout_s))

    @property
    def backend(self) -> Literal["none", "http", "onnx"]:
        return "http"

    @property
    def base_url(self) -> str:
        return self._base_url

    def _headers(self) -> dict[str, str]:
        if self._bearer_token:
            return {"Authorization": f"Bearer {self._bearer_token}"}
        return {}

    def is_available(self) -> bool:
        """Probe local PrintGuard ``GET /api/health`` with short timeout; never raises."""
        import httpx

        try:
            resp = httpx.get(
                f"{self._base_url}/api/health",
                headers=self._headers(),
                timeout=self._timeout_s,
                trust_env=False,
            )
            return resp.status_code == 200
        except Exception:
            return False

    def score_image(self, image_path: Path) -> EdgeCvRawResult:
        """POST JPEG/PNG frame to PrintGuard sidecar; degrades gracefully on error."""
        if not image_path.is_file():
            return EdgeCvRawResult(
                available=False,
                backend="http",
                raw_score=None,
                status_note=f"Snapshot file not found: {image_path.name}",
            )
        try:
            raw_bytes = image_path.read_bytes()
        except OSError as exc:
            return EdgeCvRawResult(
                available=False,
                backend="http",
                raw_score=None,
                status_note=f"Failed reading snapshot: {exc}",
            )
        if not raw_bytes or len(raw_bytes) > _MAX_IMAGE_BYTES:
            return EdgeCvRawResult(
                available=False,
                backend="http",
                raw_score=None,
                status_note="Snapshot empty or exceeds 10 MiB cap",
            )

        import httpx

        mime = "image/png" if image_path.suffix.lower() == ".png" else "image/jpeg"
        try:
            resp = httpx.post(
                f"{self._base_url}{self._score_path}",
                headers=self._headers(),
                files={"file": (image_path.name, raw_bytes, mime)},
                timeout=self._timeout_s,
                trust_env=False,
            )
            resp.raise_for_status()
            payload = resp.json()
        except Exception as exc:
            return EdgeCvRawResult(
                available=False,
                backend="http",
                raw_score=None,
                status_note=f"PrintGuard HTTP unavailable ({type(exc).__name__})",
            )

        score, defect_class = _parse_printguard_score_payload(payload)
        if score is None:
            return EdgeCvRawResult(
                available=False,
                backend="http",
                raw_score=None,
                status_note="PrintGuard HTTP response missing numeric defect score",
            )
        return EdgeCvRawResult(
            available=True,
            backend="http",
            raw_score=score,
            defect_class=defect_class,
            status_note="PrintGuard HTTP active",
        )


def _softmax_prob_index1(v0: float, v1: float) -> float:
    m = max(v0, v1)
    e0 = math.exp(v0 - m)
    e1 = math.exp(v1 - m)
    denom = e0 + e1
    return _clamp_prob(e1 / denom) if denom > 0.0 else 0.0


def _sigmoid(val: float) -> float:
    if val >= 0.0:
        z = math.exp(-val)
        return _clamp_prob(1.0 / (1.0 + z))
    z = math.exp(val)
    return _clamp_prob(z / (1.0 + z))


class PrintGuardOnnxDetector:
    """Direct local ONNX Runtime detector (strictly lazy ``onnxruntime`` & ``PIL`` imports)."""

    def __init__(
        self,
        model_path: Path | str,
        *,
        prototypes_path: Path | str | None = None,
    ) -> None:
        self._model_path = Path(model_path).expanduser().resolve()
        self._prototypes_path = (
            Path(prototypes_path).expanduser().resolve() if prototypes_path is not None else None
        )
        self._session: Any | None = None
        self._input_name: str | None = None
        self._prototypes: tuple[Any, Any] | None = None
        self._init_error: str | None = None

    @property
    def backend(self) -> Literal["none", "http", "onnx"]:
        return "onnx"

    def _ensure_session(self) -> bool:
        if self._session is not None:
            return True
        if self._init_error is not None:
            return False
        if not self._model_path.is_file():
            self._init_error = f"ONNX model not found: {self._model_path.name}"
            return False
        try:
            ort = importlib.import_module("onnxruntime")
            avail = list(ort.get_available_providers())
            providers = [
                ep
                for ep in ("CoreMLExecutionProvider", "CPUExecutionProvider")
                if ep in avail
            ]
            if not providers:
                providers = avail or ["CPUExecutionProvider"]
            session = ort.InferenceSession(str(self._model_path), providers=providers)
            inputs = session.get_inputs()
            if not inputs:
                self._init_error = "ONNX model declares zero inputs"
                return False
            self._session = session
            self._input_name = str(inputs[0].name)

            if self._prototypes_path is not None and self._prototypes_path.is_file():
                np = importlib.import_module("numpy")
                npz = np.load(str(self._prototypes_path))
                if "ok_centroid" in npz and "defect_centroid" in npz:
                    self._prototypes = (
                        np.asarray(npz["ok_centroid"], dtype=np.float32).reshape(-1),
                        np.asarray(npz["defect_centroid"], dtype=np.float32).reshape(-1),
                    )
                elif "prototypes" in npz:
                    arr = np.asarray(npz["prototypes"], dtype=np.float32)
                    if arr.ndim == 2 and arr.shape[0] >= 2:
                        self._prototypes = (arr[0].reshape(-1), arr[1].reshape(-1))
            return True
        except Exception as exc:
            self._init_error = f"ONNX Runtime unavailable ({type(exc).__name__}: {exc})"
            return False

    def is_available(self) -> bool:
        return self._ensure_session()

    def score_image(self, image_path: Path) -> EdgeCvRawResult:
        """Preprocess RGB 224×224 ImageNet NCHW float32 tensor and run local ONNX inference."""
        if not image_path.is_file():
            return EdgeCvRawResult(
                available=False,
                backend="onnx",
                raw_score=None,
                status_note=f"Snapshot file not found: {image_path.name}",
            )
        if not self._ensure_session():
            return EdgeCvRawResult(
                available=False,
                backend="onnx",
                raw_score=None,
                status_note=self._init_error or "ONNX Runtime unavailable",
            )

        assert self._session is not None
        assert self._input_name is not None
        try:
            np = importlib.import_module("numpy")
            pil_image = importlib.import_module("PIL.Image")

            with pil_image.open(image_path) as img:
                rgb = img.convert("RGB").resize((224, 224))
                arr = np.asarray(rgb, dtype=np.float32) / 255.0

            mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
            norm = (arr - mean) / std
            tensor = np.transpose(norm, (2, 0, 1))[None, :, :, :].astype(np.float32)

            outputs = self._session.run(None, {self._input_name: tensor})
            if not outputs:
                return EdgeCvRawResult(
                    available=False,
                    backend="onnx",
                    raw_score=None,
                    status_note="ONNX session produced empty output",
                )
            vec = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
            if vec.size == 0:
                return EdgeCvRawResult(
                    available=False,
                    backend="onnx",
                    raw_score=None,
                    status_note="ONNX output tensor is empty",
                )
            if vec.size == 1:
                raw_val = float(vec[0])
                score = _clamp_prob(raw_val) if 0.0 <= raw_val <= 1.0 else _sigmoid(raw_val)
            elif vec.size == 2:
                score = _softmax_prob_index1(float(vec[0]), float(vec[1]))
            elif self._prototypes is not None and vec.size == self._prototypes[0].size:
                ok_c, def_c = self._prototypes
                d_ok = float(np.linalg.norm(vec - ok_c))
                d_def = float(np.linalg.norm(vec - def_c))
                score = _softmax_prob_index1(-d_ok, -d_def)
            else:
                # Fallback: treat element 1 as defect logit vs element 0
                score = _softmax_prob_index1(float(vec[0]), float(vec[1]))

            return EdgeCvRawResult(
                available=True,
                backend="onnx",
                raw_score=score,
                defect_class="defect" if score >= 0.5 else "ok",
                status_note="PrintGuard ONNX active",
            )
        except Exception as exc:
            return EdgeCvRawResult(
                available=False,
                backend="onnx",
                raw_score=None,
                status_note=f"ONNX inference failed ({type(exc).__name__})",
            )


def create_edge_defect_detector(
    *,
    http_url: str | None = None,
    http_token: str | None = None,
    score_path: str | None = None,
    allow_lan: bool | None = None,
    onnx_model_path: Path | str | None = None,
    onnx_prototypes_path: Path | str | None = None,
    timeout_s: float = 2.0,
) -> EdgeDefectDetector:
    """Create configured local PrintGuard detector (HTTP -> ONNX -> 100% safe NoOp fallback)."""
    resolved_url = http_url if http_url is not None else os.environ.get(ENV_PRINTGUARD_URL)
    if resolved_url and resolved_url.strip():
        resolved_token = (
            http_token if http_token is not None else os.environ.get(ENV_PRINTGUARD_TOKEN)
        )
        resolved_path = (
            score_path
            if score_path is not None
            else (os.environ.get(ENV_PRINTGUARD_SCORE_PATH) or "/api/v1/score")
        )
        resolved_lan = (
            allow_lan
            if allow_lan is not None
            else (os.environ.get(ENV_PRINTGUARD_ALLOW_LAN, "").strip() in {"1", "true", "yes"})
        )
        try:
            return PrintGuardHttpDetector(
                resolved_url,
                bearer_token=resolved_token,
                score_path=resolved_path,
                timeout_s=timeout_s,
                allow_lan=resolved_lan,
            )
        except ValueError:
            return NoOpEdgeDefectDetector()

    resolved_onnx = (
        onnx_model_path
        if onnx_model_path is not None
        else os.environ.get(ENV_PRINTGUARD_ONNX_MODEL)
    )
    if resolved_onnx and str(resolved_onnx).strip():
        resolved_proto = (
            onnx_prototypes_path
            if onnx_prototypes_path is not None
            else os.environ.get(ENV_PRINTGUARD_PROTOTYPES)
        )
        return PrintGuardOnnxDetector(
            resolved_onnx,
            prototypes_path=resolved_proto if resolved_proto else None,
        )

    return NoOpEdgeDefectDetector()


__all__ = [
    "DEFAULT_EWMA_ALPHA",
    "ENV_PRINTGUARD_ALLOW_LAN",
    "ENV_PRINTGUARD_ONNX_MODEL",
    "ENV_PRINTGUARD_PROTOTYPES",
    "ENV_PRINTGUARD_SCORE_PATH",
    "ENV_PRINTGUARD_TOKEN",
    "ENV_PRINTGUARD_URL",
    "PETG_CF_REQUIRED_STREAK",
    "PETG_CF_VERIFY_THRESHOLD",
    "PETG_CF_YELLOW_THRESHOLD",
    "PLA_REQUIRED_STREAK",
    "PLA_VERIFY_THRESHOLD",
    "PLA_YELLOW_THRESHOLD",
    "EdgeCvRawResult",
    "EdgeDefectDetector",
    "EwmaDefectSmoother",
    "NoOpEdgeDefectDetector",
    "PrintGuardHttpDetector",
    "PrintGuardOnnxDetector",
    "create_edge_defect_detector",
    "validate_printguard_url",
]
