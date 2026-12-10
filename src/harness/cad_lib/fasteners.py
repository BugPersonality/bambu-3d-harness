"""P2S-calibrated metric fastener, thread, nut-trap, and bearing-seat CAD primitives.

Thin clean-room wrappers over ``bd_warehouse 0.3.0`` (``build123d 0.14.0``) that inject
Bambu Lab P2S clearances from ``workshop/printer-calibration.json`` (with slicer
``xy_hole_compensation_mm = 0.0``) and FDM-specific DfAM features:

- ``screw_clearance_bore``: ISO 273 M2–M8 clearance bores (close/normal/loose) with
  optional 45° self-supporting horizontal teardrop profile.
- ``screw_counterbore_cutter``: ISO 4762 socket-head cap screw counterbore with an
  optional ``0.2 mm`` sacrificial single-layer bridge membrane for upside-down
  support-free printing.
- ``screw_countersink_cutter``: ISO 90° flat-head countersink cutter (ISO 10642 / 14581).
- ``captive_hex_nut_trap``: ISO 4032 M2–M8 drop-in or side-slot captive hex nut pocket.
- ``captive_square_nut_trap``: DIN 562 (M3/M4 thin) & DIN 557 (M5+) square nut pocket.
- ``printable_iso_thread``: FDM-compensated coarse M6–M20+ helical ISO thread using
  ``bd_warehouse.thread.IsoThread(..., simple=False)`` (solid external shaft or
  phase-locked subtractive internal-thread cutter).
- ``bearing_seat_pocket``: Calibrated ``608``, ``688``, and ``6000`` ball-bearing seat
  pocket cutter with press-fit or slip-fit clearance and outer-race retention lip.

Coordinate convention:
- Vertical subtractive cutters align their entry mouth at ``Z = 0.0`` extending down
  into ``-Z``, with ``+overshoot_mm`` above ``Z = 0.0`` for artifact-free OCCT booleans.
- Horizontal bores and side-entry traps document their reference origin explicitly.
- Positive external threads rest flat at ``Z_min = 0.0`` centered in XY.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Final, Literal

import bd_warehouse.fastener as bdw_fastener
import bd_warehouse.thread as bdw_thread
import build123d as bd

from harness.cad_lib.mounts import teardrop_bore
from harness.cad_lib.profiles import get_clearance, load_calibration_profile
from harness.contracts import CalibrationProfile, FitClass, MaterialId

ScrewFitClass = Literal["close", "normal", "loose"]
SquareNutStandard = Literal["auto", "din562", "din557"]
BearingFitClass = Literal["press", "slip"]
BearingCode = Literal["608", "688", "6000"]

# Standard ISO 261 metric coarse pitch table: nominal size -> (diameter_mm, pitch_mm, bd_size)
_METRIC_COARSE_TABLE: Final[dict[str, tuple[float, float, str]]] = {
    "M2": (2.0, 0.4, "M2-0.4"),
    "M2.5": (2.5, 0.45, "M2.5-0.45"),
    "M3": (3.0, 0.5, "M3-0.5"),
    "M4": (4.0, 0.7, "M4-0.7"),
    "M5": (5.0, 0.8, "M5-0.8"),
    "M6": (6.0, 1.0, "M6-1"),
    "M8": (8.0, 1.25, "M8-1.25"),
    "M10": (10.0, 1.5, "M10-1.5"),
    "M12": (12.0, 1.75, "M12-1.75"),
    "M14": (14.0, 2.0, "M14-2"),
    "M16": (16.0, 2.0, "M16-2"),
    "M18": (18.0, 2.5, "M18-2.5"),
    "M20": (20.0, 2.5, "M20-2.5"),
    "M22": (22.0, 2.5, "M22-2.5"),
    "M24": (24.0, 3.0, "M24-3"),
    "M27": (27.0, 3.0, "M27-3"),
    "M30": (30.0, 3.5, "M30-3.5"),
}

_SCREW_SUPPORTED_SIZES: Final[frozenset[str]] = frozenset(
    {"M2", "M2.5", "M3", "M4", "M5", "M6", "M8", "M10"}
)

# DIN 562 thin square nut nominal dimensions: size -> (across_flats_s_mm, thickness_m_mm)
# (bd_warehouse 0.3.0 ships din557 M5+ only; DIN 562 provides M3/M4 thin square nuts.)
_DIN562_TABLE: Final[dict[str, tuple[float, float]]] = {
    "M3": (5.5, 1.8),
    "M4": (7.0, 2.2),
    "M5": (8.0, 2.7),
    "M6": (10.0, 3.2),
    "M8": (13.0, 4.0),
}

_METRIC_SPEC_RE: Final[re.Pattern[str]] = re.compile(
    r"^M(\d+(?:\.\d+)?)(?:\s*[-xX]\s*(\d+(?:\.\d+)?))?$"
)


@dataclass(frozen=True)
class NutSpec:
    """Nominal metric nut dimensions (mm) and standard identifier."""

    size: str
    standard: str
    across_flats_mm: float
    thickness_mm: float
    across_corners_mm: float


@dataclass(frozen=True)
class BearingSpec:
    """Standard deep-groove ball bearing dimensions (mm)."""

    code: str
    inner_diameter_mm: float
    outer_diameter_mm: float
    width_mm: float
    skt_size: str


_BEARING_TABLE: Final[dict[str, BearingSpec]] = {
    "608": BearingSpec(
        code="608",
        inner_diameter_mm=8.0,
        outer_diameter_mm=22.0,
        width_mm=7.0,
        skt_size="M8-22-7",
    ),
    "688": BearingSpec(
        code="688",
        inner_diameter_mm=8.0,
        outer_diameter_mm=16.0,
        width_mm=5.0,
        skt_size="M8-16-5",
    ),
    "6000": BearingSpec(
        code="6000",
        inner_diameter_mm=10.0,
        outer_diameter_mm=26.0,
        width_mm=8.0,
        skt_size="M10-26-8",
    ),
}


def _resolve_fit_class(fit: FitClass | str) -> FitClass:
    if isinstance(fit, FitClass):
        return fit
    cleaned = str(fit).strip().lower()
    if cleaned in {"slip", "loose", "sliding"}:
        return FitClass.SLIDING
    if cleaned in {"close", "tight", "press"}:
        return FitClass.PRESS
    if cleaned in {"normal", "snug"}:
        return FitClass.SNUG
    return FitClass(cleaned)


def _normalize_metric_size(size: str) -> tuple[str, float, float, str]:
    """Parse ``'M3'`` or ``'M3-0.5'`` -> ``(key, major_diameter_mm, pitch_mm, bdw_size)``."""
    raw = size.strip().upper()
    if raw in _METRIC_COARSE_TABLE:
        dia, pitch, bdw_size = _METRIC_COARSE_TABLE[raw]
        return (raw, dia, pitch, bdw_size)

    match = _METRIC_SPEC_RE.fullmatch(raw)
    if not match:
        raise ValueError(
            f"Invalid metric fastener size {size!r}; expected e.g. 'M3', 'M5', or 'M10-1.5'"
        )
    dia_str = match.group(1)
    dia = float(dia_str)
    # Canonical integer/decimal label (e.g. 3.0 -> "M3", 2.5 -> "M2.5")
    key = f"M{int(dia)}" if dia.is_integer() else f"M{dia:g}"
    if match.group(2) is not None:
        pitch = float(match.group(2))
        pitch_str = f"{int(pitch)}" if pitch.is_integer() else f"{pitch:g}"
        return (key, dia, pitch, f"{key}-{pitch_str}")
    if key in _METRIC_COARSE_TABLE:
        t_dia, t_pitch, bdw_size = _METRIC_COARSE_TABLE[key]
        return (key, t_dia, t_pitch, bdw_size)
    raise ValueError(
        f"Unknown coarse pitch for metric size {size!r}; pass explicit pitch like 'M22-2.5'"
    )


def _screw_fit_to_cal_and_bdw(fit: ScrewFitClass) -> tuple[str, FitClass]:
    cleaned = fit.strip().lower()
    mapping: dict[str, tuple[str, FitClass]] = {
        "close": ("Close", FitClass.PRESS),
        "normal": ("Normal", FitClass.SNUG),
        "loose": ("Loose", FitClass.SLIDING),
    }
    if cleaned not in mapping:
        raise ValueError(f"fit must be one of 'close', 'normal', 'loose', got {fit!r}")
    return mapping[cleaned]


def _get_shcs(size: str) -> tuple[str, bdw_fastener.SocketHeadCapScrew]:
    key, _, _, bdw_size = _normalize_metric_size(size)
    if key not in _SCREW_SUPPORTED_SIZES:
        raise ValueError(
            f"Unsupported metric screw size {size!r}; expected one of "
            f"{sorted(_SCREW_SUPPORTED_SIZES)}"
        )
    screw = bdw_fastener.SocketHeadCapScrew(
        size=bdw_size,
        length=10.0,
        fastener_type="iso4762",
        simple=True,
        mode=bd.Mode.PRIVATE,
    )
    return (key, screw)


def get_hex_nut_spec(size: str = "M3") -> NutSpec:
    """Return ISO 4032 hex nut dimensions via ``bd_warehouse.fastener.HexNut``."""
    key, _, _, bdw_size = _normalize_metric_size(size)
    if key not in _SCREW_SUPPORTED_SIZES:
        raise ValueError(
            f"Unsupported hex nut size {size!r}; expected one of {sorted(_SCREW_SUPPORTED_SIZES)}"
        )
    nut = bdw_fastener.HexNut(
        size=bdw_size,
        fastener_type="iso4032",
        simple=True,
        mode=bd.Mode.PRIVATE,
    )
    flats = float(nut.nut_data["s"])
    thick = float(nut.nut_data["m"])
    corners = flats * (2.0 / math.sqrt(3.0))
    return NutSpec(
        size=key,
        standard="iso4032",
        across_flats_mm=flats,
        thickness_mm=thick,
        across_corners_mm=corners,
    )


def get_square_nut_spec(
    size: str = "M3",
    *,
    standard: SquareNutStandard = "auto",
) -> NutSpec:
    """Return DIN 562 (M3/M4 thin) or DIN 557 (M5+) square nut dimensions.

    Uses ``bd_warehouse.fastener.SquareNut(..., fastener_type="din557")`` for DIN 557
    (M5+) and exact DIN 562 tables for M3/M4 thin square nuts.
    """
    key, _, _, bdw_size = _normalize_metric_size(size)
    std = standard.strip().lower()
    if std not in {"auto", "din562", "din557"}:
        raise ValueError(f"standard must be 'auto', 'din562', or 'din557', got {standard!r}")

    resolved_std = ("din562" if key in {"M3", "M4"} else "din557") if std == "auto" else std

    if resolved_std == "din562":
        if key not in _DIN562_TABLE:
            raise ValueError(
                f"DIN 562 square nut size {size!r} unsupported; expected one of "
                f"{sorted(_DIN562_TABLE)}"
            )
        flats, thick = _DIN562_TABLE[key]
    else:
        supported_din557 = bdw_fastener.SquareNut.sizes("din557")
        if bdw_size not in supported_din557:
            raise ValueError(
                f"DIN 557 square nut size {size!r} ({bdw_size}) unsupported by bd_warehouse; "
                f"use standard='din562' for M3/M4 or choose from {sorted(supported_din557)}"
            )
        nut = bdw_fastener.SquareNut(
            size=bdw_size,
            fastener_type="din557",
            simple=True,
            mode=bd.Mode.PRIVATE,
        )
        flats = float(nut.nut_data["s"])
        thick = float(nut.nut_data["m"])

    return NutSpec(
        size=key,
        standard=resolved_std,
        across_flats_mm=flats,
        thickness_mm=thick,
        across_corners_mm=flats * math.sqrt(2.0),
    )


def get_bearing_spec(bearing: BearingCode | str = "608") -> BearingSpec:
    """Return nominal deep-groove ball-bearing dimensions for ``608``, ``688``, or ``6000``."""
    code = str(bearing).strip()
    if code not in _BEARING_TABLE:
        raise ValueError(
            f"Unsupported bearing code {bearing!r}; expected one of {sorted(_BEARING_TABLE)}"
        )
    return _BEARING_TABLE[code]


def screw_clearance_bore(
    size: str = "M3",
    length_mm: float = 12.0,
    *,
    fit: ScrewFitClass = "normal",
    teardrop: bool = False,
    axis: Literal["Z", "X", "Y"] | None = None,
    apex_angle_deg: float = 45.0,
    material: str | MaterialId = MaterialId.PLA_BASIC,
    overshoot_mm: float = 0.5,
    profile: CalibrationProfile | None = None,
) -> bd.Part:
    """Build a P2S-calibrated metric screw clearance bore cutter (M2–M8).

    Uses ISO 273 clearance diameters from ``bd_warehouse`` plus P2S FDM hole
    compensation from ``workshop/printer-calibration.json``.

    - When ``teardrop=False`` and ``axis`` is ``"Z"`` (default), returns a vertical
      cylindrical bore cutter with entry mouth at ``Z = 0.0`` extending down to
      ``Z = -length_mm`` (with ``+overshoot_mm`` above ``Z = 0.0``).
    - When ``teardrop=True`` (defaults to ``axis="X"``), delegates to
      :func:`harness.cad_lib.mounts.teardrop_bore` for support-free horizontal printing.
    """
    if length_mm <= 0.0:
        raise ValueError(f"length_mm must be positive, got {length_mm}")
    if overshoot_mm < 0.0:
        raise ValueError(f"overshoot_mm must be >= 0, got {overshoot_mm}")

    cal = profile or load_calibration_profile()
    bdw_fit, cal_fit = _screw_fit_to_cal_and_bdw(fit)
    _, screw = _get_shcs(size)
    iso_dia = float(screw.clearance_hole_diameters[bdw_fit])
    # Add 1x P2S radial clearance to the ISO diameter (0.5x per side) to offset FDM shrinkage
    bore_dia = iso_dia + get_clearance(material, cal_fit, profile=cal)

    resolved_axis = ("X" if teardrop else "Z") if axis is None else axis.upper()
    if resolved_axis not in {"X", "Y", "Z"}:
        raise ValueError(f"axis must be 'X', 'Y', or 'Z', got {axis!r}")

    if teardrop:
        if resolved_axis == "Z":
            raise ValueError("teardrop=True requires horizontal axis ('X' or 'Y'), not 'Z'")
        horiz_axis: Literal["X", "Y"] = "X" if resolved_axis == "X" else "Y"
        return teardrop_bore(
            diameter_mm=bore_dia,
            length_mm=length_mm + 2.0 * overshoot_mm,
            apex_angle_deg=apex_angle_deg,
            axis=horiz_axis,
        )

    if resolved_axis == "Z":
        with bd.BuildPart() as bp, bd.Locations((0.0, 0.0, -length_mm)):
            bd.Cylinder(
                radius=bore_dia / 2.0,
                height=length_mm + overshoot_mm,
                align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
            )
        part = bp.part
        assert part is not None
        return part

    # Horizontal plain cylinder centered at origin along X or Y
    total_len = length_mm + 2.0 * overshoot_mm
    rot = (0.0, 90.0, 0.0) if resolved_axis == "X" else (90.0, 0.0, 0.0)
    with bd.BuildPart() as bp:
        bd.Cylinder(
            radius=bore_dia / 2.0,
            height=total_len,
            rotation=rot,
            align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.CENTER),
        )
    part = bp.part
    assert part is not None
    return part


def screw_counterbore_cutter(
    size: str = "M3",
    shaft_depth_mm: float = 10.0,
    *,
    head_depth_mm: float | None = None,
    fit: ScrewFitClass = "normal",
    sacrificial_bridge: bool = False,
    bridge_thickness_mm: float = 0.2,
    material: str | MaterialId = MaterialId.PLA_BASIC,
    overshoot_mm: float = 0.5,
    profile: CalibrationProfile | None = None,
) -> bd.Part:
    """Build a P2S-calibrated ISO 4762 socket-head cap screw counterbore cutter.

    Entry mouth lies at ``Z = 0.0`` (with ``+overshoot_mm`` above ``Z = 0.0``), head
    pocket extends to ``Z = -head_depth``, and shaft bore extends below that by
    ``shaft_depth_mm``.

    Set ``sacrificial_bridge=True`` when printing counterbores upside-down (mouth on
    the build plate): leaves an uncut ``bridge_thickness_mm`` (default ``0.2 mm``,
    1 layer) diaphragm between the wide head pocket and narrow shaft bore so the
    slicer bridges cleanly across the counterbore without supports.
    """
    if shaft_depth_mm <= 0.0:
        raise ValueError(f"shaft_depth_mm must be positive, got {shaft_depth_mm}")
    if overshoot_mm < 0.0:
        raise ValueError(f"overshoot_mm must be >= 0, got {overshoot_mm}")
    if sacrificial_bridge and not (0.1 <= bridge_thickness_mm <= 0.6):
        raise ValueError(
            f"bridge_thickness_mm must be between 0.1 and 0.6 mm, got {bridge_thickness_mm}"
        )
    if sacrificial_bridge and shaft_depth_mm <= bridge_thickness_mm + 0.2:
        raise ValueError(
            f"shaft_depth_mm ({shaft_depth_mm:.2f} mm) must exceed bridge_thickness_mm "
            f"({bridge_thickness_mm:.2f} mm) by at least 0.2 mm"
        )

    cal = profile or load_calibration_profile()
    bdw_fit, cal_fit = _screw_fit_to_cal_and_bdw(fit)
    _, screw = _get_shcs(size)

    snug_clr = get_clearance(material, FitClass.SNUG, profile=cal)
    shaft_dia = float(screw.clearance_hole_diameters[bdw_fit]) + get_clearance(
        material, cal_fit, profile=cal
    )
    head_dia = float(screw.head_diameter) + 2.0 * max(snug_clr, 0.20)
    resolved_head_depth = (
        float(screw.head_height) + 0.3 if head_depth_mm is None else float(head_depth_mm)
    )
    if resolved_head_depth <= 0.0:
        raise ValueError(f"head_depth_mm must be positive, got {resolved_head_depth}")

    with bd.BuildPart() as bp:
        # Upper socket-head pocket: Z in [-resolved_head_depth, +overshoot_mm]
        with bd.Locations((0.0, 0.0, -resolved_head_depth)):
            bd.Cylinder(
                radius=head_dia / 2.0,
                height=resolved_head_depth + overshoot_mm,
                align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
            )
        # Lower shaft clearance bore (leaves an uncut bridge_thickness_mm membrane when enabled)
        bridge_gap = bridge_thickness_mm if sacrificial_bridge else 0.0
        shaft_bot_z = -(resolved_head_depth + shaft_depth_mm)
        # Overlap slightly into head pocket when no bridge so OCCT fuses cleanly into 1 solid
        overlap = 0.0 if sacrificial_bridge else 0.05
        shaft_cyl_height = (shaft_depth_mm - bridge_gap) + overlap
        with bd.Locations((0.0, 0.0, shaft_bot_z)):
            bd.Cylinder(
                radius=shaft_dia / 2.0,
                height=shaft_cyl_height,
                align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
            )

    part = bp.part
    assert part is not None
    return part


def screw_countersink_cutter(
    size: str = "M3",
    shaft_depth_mm: float = 10.0,
    *,
    countersink_angle_deg: float = 90.0,
    flush_recess_mm: float = 0.2,
    fit: ScrewFitClass = "normal",
    material: str | MaterialId = MaterialId.PLA_BASIC,
    overshoot_mm: float = 0.5,
    profile: CalibrationProfile | None = None,
) -> bd.Part:
    """Build a P2S-calibrated ISO 90° flat-head countersink screw cutter (M2–M8).

    Entry mouth lies at ``Z = 0.0`` (with ``+overshoot_mm`` above ``Z = 0.0``).
    Uses ISO 10642 (M3–M8) / ISO 14581 (M2, M2.5) head dimensions from ``bd_warehouse``
    with a small ``flush_recess_mm`` top cylindrical land so the screw head sits safely
    flush below the printed face.
    """
    if shaft_depth_mm <= 0.0:
        raise ValueError(f"shaft_depth_mm must be positive, got {shaft_depth_mm}")
    if not (60.0 <= countersink_angle_deg <= 120.0):
        raise ValueError(
            f"countersink_angle_deg must be between 60 and 120 deg, got {countersink_angle_deg}"
        )
    if flush_recess_mm < 0.0 or overshoot_mm < 0.0:
        raise ValueError("flush_recess_mm and overshoot_mm must be >= 0")

    cal = profile or load_calibration_profile()
    key, _, _, bdw_size = _normalize_metric_size(size)
    if key not in _SCREW_SUPPORTED_SIZES:
        raise ValueError(
            f"Unsupported countersunk screw size {size!r}; expected one of "
            f"{sorted(_SCREW_SUPPORTED_SIZES)}"
        )

    bdw_fit, cal_fit = _screw_fit_to_cal_and_bdw(fit)
    cs_type: Literal["iso10642", "iso14581"] = (
        "iso10642" if bdw_size in bdw_fastener.CounterSunkScrew.sizes("iso10642") else "iso14581"
    )
    cs_screw = bdw_fastener.CounterSunkScrew(
        size=bdw_size,
        length=12.0,
        fastener_type=cs_type,
        simple=True,
        mode=bd.Mode.PRIVATE,
    )
    snug_clr = get_clearance(material, FitClass.SNUG, profile=cal)
    r_shaft = (
        float(cs_screw.clearance_hole_diameters[bdw_fit])
        + get_clearance(material, cal_fit, profile=cal)
    ) / 2.0
    r_head = float(cs_screw.head_diameter) / 2.0 + snug_clr
    if r_head <= r_shaft + 0.15:
        r_head = r_shaft + 0.5

    half_angle_rad = math.radians(countersink_angle_deg / 2.0)
    cone_depth = (r_head - r_shaft) / math.tan(half_angle_rad)

    z_top = overshoot_mm
    z_cone_top = -flush_recess_mm
    z_cone_bot = z_cone_top - cone_depth
    z_shaft_bot = z_cone_bot - shaft_depth_mm

    pts: list[tuple[float, float]] = [
        (0.0, z_shaft_bot),
        (r_shaft, z_shaft_bot),
        (r_shaft, z_cone_bot),
        (r_head, z_cone_top),
        (r_head, z_top),
        (0.0, z_top),
    ]

    with bd.BuildPart() as bp:
        with bd.BuildSketch(bd.Plane.XZ):
            with bd.BuildLine():
                bd.Polyline(*pts, close=True)
            bd.make_face()
        bd.revolve(axis=bd.Axis.Z)

    part = bp.part
    assert part is not None
    return part


def captive_hex_nut_trap(
    size: str = "M3",
    *,
    style: Literal["drop_in", "side_slot"] = "drop_in",
    slot_depth_mm: float = 12.0,
    pocket_depth_mm: float | None = None,
    material: str | MaterialId = MaterialId.PLA_BASIC,
    fit: FitClass | str = FitClass.SNUG,
    overshoot_mm: float = 0.5,
    profile: CalibrationProfile | None = None,
) -> bd.Part:
    """Build a P2S-calibrated ISO 4032 captive hex nut pocket cutter (M2–M8).

    - ``style="drop_in"``: Hexagonal pocket centered in XY with entry mouth at ``Z = 0.0``
      extending down into ``-Z`` (plus ``+overshoot_mm``).
    - ``style="side_slot"``: Horizontal captive nut slot resting at ``Z = 0.0`` with the
      hex seat centered at ``(0, 0)`` and an insertion chute extending along ``+X`` by
      ``slot_depth_mm + overshoot_mm``.
    """
    if style not in {"drop_in", "side_slot"}:
        raise ValueError(f"style must be 'drop_in' or 'side_slot', got {style!r}")
    if overshoot_mm < 0.0:
        raise ValueError(f"overshoot_mm must be >= 0, got {overshoot_mm}")

    cal = profile or load_calibration_profile()
    fit_enum = _resolve_fit_class(fit)
    clr = get_clearance(material, fit_enum, profile=cal)
    spec = get_hex_nut_spec(size)

    flats_eff = spec.across_flats_mm + 2.0 * clr
    # RegularPolygon(radius=circumradius, side_count=6, major_radius=True):
    # flats lie parallel to X at y = +-flats_eff/2 when rotation=0.
    circum_r = flats_eff / math.sqrt(3.0)
    thick_eff = spec.thickness_mm + max(0.25, clr + 0.10)

    if style == "drop_in":
        depth = (thick_eff + 0.35) if pocket_depth_mm is None else float(pocket_depth_mm)
        if depth < spec.thickness_mm:
            raise ValueError(
                f"pocket_depth_mm ({depth:.2f} mm) is shallower than {spec.size} nut thickness "
                f"({spec.thickness_mm:.2f} mm)"
            )
        with bd.BuildPart() as bp:
            with bd.BuildSketch(bd.Plane.XY.offset(-depth)):
                bd.RegularPolygon(radius=circum_r, side_count=6)
            bd.extrude(amount=depth + overshoot_mm)
        part = bp.part
        assert part is not None
        return part

    # side_slot: hex seat centered at (0, 0) with parallel flats along Y = +-flats_eff/2,
    # and rectangular entry chute extending along +X to slot_depth_mm + overshoot_mm.
    if slot_depth_mm <= 0.0:
        raise ValueError(f"slot_depth_mm must be positive, got {slot_depth_mm}")
    slot_height = thick_eff if pocket_depth_mm is None else float(pocket_depth_mm)
    if slot_height < spec.thickness_mm:
        raise ValueError(
            f"pocket_depth_mm ({slot_height:.2f} mm) is thinner than {spec.size} nut thickness "
            f"({spec.thickness_mm:.2f} mm)"
        )
    chute_len = max(slot_depth_mm, circum_r) + overshoot_mm
    with bd.BuildPart() as bp:
        with bd.BuildSketch(bd.Plane.XY):
            bd.RegularPolygon(radius=circum_r, side_count=6)
            with bd.Locations((chute_len / 2.0, 0.0)):
                bd.Rectangle(chute_len, flats_eff)
        bd.extrude(amount=slot_height)
    part = bp.part
    assert part is not None
    return part


def captive_square_nut_trap(
    size: str = "M3",
    *,
    standard: SquareNutStandard = "auto",
    style: Literal["side_slot", "drop_in"] = "side_slot",
    slot_depth_mm: float = 12.0,
    pocket_depth_mm: float | None = None,
    material: str | MaterialId = MaterialId.PLA_BASIC,
    fit: FitClass | str = FitClass.SNUG,
    overshoot_mm: float = 0.5,
    profile: CalibrationProfile | None = None,
) -> bd.Part:
    """Build a P2S-calibrated DIN 562 (M3/M4) / DIN 557 (M5+) captive square nut trap.

    - ``standard="auto"`` selects ``din562`` (thin square nuts) for M3/M4 and ``din557``
      (via ``bd_warehouse.fastener.SquareNut``) for M5+.
    - ``style="side_slot"`` (default): horizontal pocket resting at ``Z = 0.0`` centered
      at ``(0, 0)`` with an insertion channel along ``+X``.
    - ``style="drop_in"``: square pocket centered in XY with mouth at ``Z = 0.0`` extending
      down into ``-Z`` (plus ``+overshoot_mm``).
    """
    if style not in {"side_slot", "drop_in"}:
        raise ValueError(f"style must be 'side_slot' or 'drop_in', got {style!r}")
    if overshoot_mm < 0.0:
        raise ValueError(f"overshoot_mm must be >= 0, got {overshoot_mm}")

    cal = profile or load_calibration_profile()
    fit_enum = _resolve_fit_class(fit)
    clr = get_clearance(material, fit_enum, profile=cal)
    spec = get_square_nut_spec(size, standard=standard)

    width_eff = spec.across_flats_mm + 2.0 * clr
    thick_eff = spec.thickness_mm + max(0.25, clr + 0.10)

    if style == "drop_in":
        depth = (thick_eff + 0.35) if pocket_depth_mm is None else float(pocket_depth_mm)
        if depth < spec.thickness_mm:
            raise ValueError(
                f"pocket_depth_mm ({depth:.2f} mm) is shallower than {spec.size} "
                f"{spec.standard} nut thickness ({spec.thickness_mm:.2f} mm)"
            )
        with bd.BuildPart() as bp:
            with bd.BuildSketch(bd.Plane.XY.offset(-depth)):
                bd.Rectangle(width_eff, width_eff)
            bd.extrude(amount=depth + overshoot_mm)
        part = bp.part
        assert part is not None
        return part

    if slot_depth_mm <= 0.0:
        raise ValueError(f"slot_depth_mm must be positive, got {slot_depth_mm}")
    slot_height = thick_eff if pocket_depth_mm is None else float(pocket_depth_mm)
    if slot_height < spec.thickness_mm:
        raise ValueError(
            f"pocket_depth_mm ({slot_height:.2f} mm) is thinner than {spec.size} "
            f"{spec.standard} nut thickness ({spec.thickness_mm:.2f} mm)"
        )
    x_min = -width_eff / 2.0
    x_max = max(width_eff / 2.0, slot_depth_mm) + overshoot_mm
    total_len = x_max - x_min
    center_x = 0.5 * (x_min + x_max)
    with bd.BuildPart() as bp:
        with bd.BuildSketch(bd.Plane.XY), bd.Locations((center_x, 0.0)):
            bd.Rectangle(total_len, width_eff)
        bd.extrude(amount=slot_height)
    part = bp.part
    assert part is not None
    return part


def printable_iso_thread(
    size: str = "M10",
    length_mm: float = 12.0,
    *,
    external: bool = True,
    pitch_mm: float | None = None,
    radial_clearance_mm: float | None = None,
    as_cutter: bool | None = None,
    hand: Literal["right", "left"] = "right",
    end_finishes: tuple[
        Literal["raw", "square", "fade", "chamfer"],
        Literal["raw", "square", "fade", "chamfer"],
    ] = ("chamfer", "chamfer"),
    material: str | MaterialId = MaterialId.PLA_BASIC,
    fit: FitClass | str = FitClass.SNUG,
    profile: CalibrationProfile | None = None,
) -> bd.Part:
    """Build a real helical FDM-compensated ISO coarse metric thread (M6–M20+).

    Always uses ``bd_warehouse.thread.IsoThread(..., simple=False)`` so genuine helical
    flanks build cleanly in ``build123d 0.14.0``.

    - ``external=True``: returns a single positive solid threaded shaft resting flat at
      ``Z = 0.0``, undersized radially by ``radial_clearance_mm``.
    - ``external=False`` with ``as_cutter=True`` (default): returns a **phase-locked**
      subtractive internal-thread cutter oversized radially by ``radial_clearance_mm``
      (spanning ``Z in [-pitch, length_mm + pitch]`` so subtracting it from a housing
      mates cleanly with ``external=True`` with zero interference).
    - ``external=False`` with ``as_cutter=False``: returns the additive female thread
      ridge solid from ``IsoThread(..., external=False, simple=False)``.
    """
    if length_mm <= 0.0:
        raise ValueError(f"length_mm must be positive, got {length_mm}")

    _, major_nom, default_pitch, _ = _normalize_metric_size(size)
    if major_nom < 5.5:
        raise ValueError(
            f"Printable FDM threads require nominal diameter >= M6 (got {size!r}); "
            "use heat_set_insert_pocket or captive_hex_nut_trap for M2–M5 on a 0.4 mm nozzle."
        )
    pitch = default_pitch if pitch_mm is None else float(pitch_mm)
    if pitch < 0.8:
        raise ValueError(
            f"pitch_mm={pitch:.2f} mm is too fine for reliable 0.4 mm nozzle FDM printing "
            "(minimum 0.8 mm; prefer ISO coarse pitch >= 1.0 mm)."
        )
    if length_mm < 1.5 * pitch:
        raise ValueError(
            f"length_mm ({length_mm:.2f} mm) must be at least 1.5x pitch ({1.5 * pitch:.2f} mm)"
        )

    cal = profile or load_calibration_profile()
    fit_enum = _resolve_fit_class(fit)
    if radial_clearance_mm is None:
        # Per-member radial offset: ~0.12-0.20 mm per member -> ~0.24-0.40 mm pair clearance
        raw_clr = 0.65 * get_clearance(material, fit_enum, profile=cal)
        rad_clr = min(raw_clr, 0.22 * pitch)
    else:
        if radial_clearance_mm < 0.0:
            raise ValueError(f"radial_clearance_mm must be >= 0, got {radial_clearance_mm}")
        rad_clr = float(radial_clearance_mm)

    if external:
        eff_major = major_nom - 2.0 * rad_clr
        thread_obj = bdw_thread.IsoThread(
            major_diameter=eff_major,
            pitch=pitch,
            length=length_mm,
            external=True,
            hand=hand,
            end_finishes=end_finishes,
            simple=False,
            mode=bd.Mode.PRIVATE,
        )
        # Overlap core slightly into thread root for a watertight single-solid union
        core_r = max(0.5, float(thread_obj.root_radius) + 0.05)
        core = bd.Cylinder(
            radius=core_r,
            height=length_mm,
            align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
            mode=bd.Mode.PRIVATE,
        )
        fused = core + thread_obj
        solids = list(fused.solids())
        return bd.Part(children=solids)

    use_cutter = True if as_cutter is None else bool(as_cutter)
    eff_major = major_nom + 2.0 * rad_clr
    if use_cutter:
        # Start at Z = -pitch (exact 1-pitch phase lock) so helical ridges match external=True
        cutter_len = length_mm + 2.0 * pitch
        thread_obj = bdw_thread.IsoThread(
            major_diameter=eff_major,
            pitch=pitch,
            length=cutter_len,
            external=True,
            hand=hand,
            end_finishes=("raw", "raw"),
            simple=False,
            mode=bd.Mode.PRIVATE,
        )
        core_r = max(0.5, float(thread_obj.root_radius) + 0.05)
        core = bd.Cylinder(
            radius=core_r,
            height=cutter_len,
            align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
            mode=bd.Mode.PRIVATE,
        )
        fused = bd.Pos(0.0, 0.0, -pitch) * (core + thread_obj)
        solids = list(fused.solids())
        return bd.Part(children=solids)

    female_ridge = bdw_thread.IsoThread(
        major_diameter=eff_major,
        pitch=pitch,
        length=length_mm,
        external=False,
        hand=hand,
        end_finishes=end_finishes,
        simple=False,
        mode=bd.Mode.PRIVATE,
    )
    return bd.Part(children=list(female_ridge.solids()))


def bearing_seat_pocket(
    bearing: BearingCode | str = "608",
    *,
    fit: BearingFitClass = "press",
    retention_lip: bool = True,
    lip_radial_mm: float = 1.2,
    lip_thickness_mm: float = 1.4,
    depth_clearance_mm: float = 0.2,
    lead_in_chamfer_mm: float = 0.4,
    material: str | MaterialId = MaterialId.PLA_BASIC,
    overshoot_mm: float = 0.5,
    profile: CalibrationProfile | None = None,
) -> bd.Part:
    """Build a P2S-calibrated deep-groove ball-bearing seat pocket cutter.

    Supports ``608`` (8×22×7 mm), ``688`` (8×16×5 mm), and ``6000`` (10×26×8 mm).
    Entry mouth sits at ``Z = 0.0`` (with ``+overshoot_mm`` above ``Z = 0.0`` and a
    45° entry lead-in chamfer). When ``retention_lip=True``, adds a stepped inner-race
    clearance through-bore below the bearing floor so the outer race seats against an
    integral shoulder while the rotating inner race and shaft spin freely.
    """
    spec = get_bearing_spec(bearing)
    fit_norm = fit.strip().lower()
    if fit_norm not in {"press", "slip"}:
        raise ValueError(f"fit must be 'press' or 'slip', got {fit!r}")
    if depth_clearance_mm < 0.0 or overshoot_mm < 0.0:
        raise ValueError("depth_clearance_mm and overshoot_mm must be >= 0")

    cal = profile or load_calibration_profile()
    cal_fit = FitClass.PRESS if fit_norm == "press" else FitClass.SNUG
    clr = get_clearance(material, cal_fit, profile=cal)

    r_outer = spec.outer_diameter_mm / 2.0 + clr
    seat_depth = spec.width_mm + depth_clearance_mm
    chamfer = max(0.0, min(lead_in_chamfer_mm, seat_depth * 0.25, 1.0))

    pts: list[tuple[float, float]] = []
    if retention_lip:
        if lip_radial_mm <= 0.4 or lip_thickness_mm <= 0.4:
            raise ValueError("lip_radial_mm and lip_thickness_mm must be > 0.4 mm")
        min_shaft_clear_r = spec.inner_diameter_mm / 2.0 + 1.0
        r_lip = r_outer - lip_radial_mm
        if r_lip < min_shaft_clear_r:
            raise ValueError(
                f"lip_radial_mm={lip_radial_mm:.2f} mm leaves inner-race clearance radius "
                f"{r_lip:.2f} mm < {min_shaft_clear_r:.2f} mm for bearing {spec.code}"
            )
        z_bottom = -(seat_depth + lip_thickness_mm + overshoot_mm)
        pts.extend(
            [
                (0.0, z_bottom),
                (r_lip, z_bottom),
                (r_lip, -seat_depth),
                (r_outer, -seat_depth),
            ]
        )
    else:
        pts.extend(
            [
                (0.0, -seat_depth),
                (r_outer, -seat_depth),
            ]
        )

    if chamfer > 0.01:
        pts.append((r_outer, -chamfer))
        pts.append((r_outer + chamfer, 0.0))
        if overshoot_mm > 0.0:
            pts.append((r_outer + chamfer, overshoot_mm))
        pts.append((0.0, overshoot_mm))
    else:
        pts.append((r_outer, overshoot_mm))
        pts.append((0.0, overshoot_mm))

    with bd.BuildPart() as bp:
        with bd.BuildSketch(bd.Plane.XZ):
            with bd.BuildLine():
                bd.Polyline(*pts, close=True)
            bd.make_face()
        bd.revolve(axis=bd.Axis.Z)

    part = bp.part
    assert part is not None
    return part


__all__ = [
    "BearingCode",
    "BearingFitClass",
    "BearingSpec",
    "NutSpec",
    "ScrewFitClass",
    "SquareNutStandard",
    "bearing_seat_pocket",
    "captive_hex_nut_trap",
    "captive_square_nut_trap",
    "get_bearing_spec",
    "get_hex_nut_spec",
    "get_square_nut_spec",
    "printable_iso_thread",
    "screw_clearance_bore",
    "screw_counterbore_cutter",
    "screw_countersink_cutter",
]
