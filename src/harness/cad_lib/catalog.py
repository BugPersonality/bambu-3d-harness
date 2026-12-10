"""Zero-OCCT bilingual (RU+EN) SQLite FTS5 catalog for ``harness.cad_lib``.

Strict import invariant:
- Importing this module MUST NEVER import ``OCP``, ``build123d``, ``bd_warehouse``,
  ``trimesh``, ``manifold3d``, or ``shapely`` so MCP discovery, CLI search, and
  read-only agent roles stay instantaneous and memory-light.

Extensibility:
- Built-in entries cover all current ``cad_lib`` modules (``fasteners``, ``hinges``,
  ``brackets``, ``joints``, ``inserts``, ``magnets``, ``closures``, ``mounts``,
  ``coupons``, ``plate``, ``profiles``, ``mechanics``, ``rails``, ``gears``).
- Future modules (e.g. ``mechanics``, ``rails``, ``gears``) can register specs via
  :func:`register_component` without altering catalog search internals.
"""

from __future__ import annotations

import re
import sqlite3
import threading
from dataclasses import dataclass
from typing import Any, Final, Literal

ComponentKind = Literal["solid", "cutter", "assembly", "profile", "helper"]

RESERVED_EXTENSION_CATEGORIES: Final[tuple[str, ...]] = ("mechanics", "rails", "gears")

_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"[0-9A-Za-zА-Яа-яЁё]+", re.UNICODE)
_CYRILLIC_RE: Final[re.Pattern[str]] = re.compile(r"[а-яА-ЯёЁ]")


@dataclass(frozen=True)
class ComponentParameterSpec:
    """Single documented parameter on a :class:`LibraryComponentSpec`."""

    name: str
    type_hint: str
    default: str | None
    description: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "type_hint": self.type_hint,
            "default": self.default,
            "description": self.description,
        }


@dataclass(frozen=True)
class LibraryComponentSpec:
    """Structured metadata, bilingual search tags, DfAM notes, and runnable snippet."""

    name: str
    module: str
    category: str
    kind: ComponentKind
    summary_en: str
    summary_ru: str
    signature: str
    parameters: tuple[ComponentParameterSpec, ...]
    tags_en: tuple[str, ...]
    tags_ru: tuple[str, ...]
    dfam_notes: tuple[str, ...]
    calibration_rules: tuple[str, ...]
    usage_snippet: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "module": self.module,
            "category": self.category,
            "kind": self.kind,
            "summary_en": self.summary_en,
            "summary_ru": self.summary_ru,
            "signature": self.signature,
            "parameters": [p.to_dict() for p in self.parameters],
            "tags_en": list(self.tags_en),
            "tags_ru": list(self.tags_ru),
            "dfam_notes": list(self.dfam_notes),
            "calibration_rules": list(self.calibration_rules),
            "usage_snippet": self.usage_snippet,
        }


@dataclass(frozen=True)
class LibrarySearchHit:
    """BM25-ranked search match returned by :func:`search_cad_library`."""

    spec: LibraryComponentSpec
    bm25_score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.spec.name,
            "module": self.spec.module,
            "category": self.spec.category,
            "kind": self.spec.kind,
            "summary_en": self.spec.summary_en,
            "summary_ru": self.spec.summary_ru,
            "signature": self.spec.signature,
            "bm25_score": round(self.bm25_score, 4),
            "dfam_notes": list(self.spec.dfam_notes),
            "calibration_rules": list(self.spec.calibration_rules),
        }


def _normalize_text(text: str) -> str:
    """Fold case, normalize Russian ``ё -> е``, and expand underscores for FTS5 indexing."""
    return text.lower().replace("ё", "е").replace("_", " ")


def _token_to_fts_clause(tok: str) -> str:
    """Convert one normalized token to a safe FTS5 token or prefix clause.

    Russian morphology (case/plural endings) is not stemmed by SQLite's English Porter
    tokenizer, so Cyrillic tokens of length >= 5 also match a trimmed root prefix.
    """
    clean = tok.replace('"', "")
    if not clean:
        return ""
    if _CYRILLIC_RE.search(clean):
        if len(clean) >= 7:
            stem = clean[:-2]
            return f'("{clean}"* OR "{stem}"*)'
        if len(clean) >= 5:
            stem = clean[:-1]
            return f'("{clean}"* OR "{stem}"*)'
        return f'"{clean}"*'
    # ASCII/English tokens: let Porter stem exact token AND allow prefix matching for partials
    if len(clean) >= 4 and clean.isalpha():
        return f'("{clean}" OR "{clean}"*)'
    return f'"{clean}"'


def _build_fts_queries(query: str) -> tuple[str, str]:
    """Return ``(strict_and_query, relaxed_or_query)`` FTS5 MATCH expressions."""
    norm = _normalize_text(query.strip())
    tokens = [t for t in _TOKEN_RE.findall(norm) if t]
    if not tokens:
        return ("", "")
    clauses = [c for c in (_token_to_fts_clause(t) for t in tokens) if c]
    if not clauses:
        return ("", "")
    if len(clauses) == 1:
        return (clauses[0], clauses[0])
    return (" AND ".join(clauses), " OR ".join(clauses))


# ---------------------------------------------------------------------------
# Built-in CAD Library Registry
# ---------------------------------------------------------------------------


def _p(name: str, type_hint: str, default: str | None, description: str) -> ComponentParameterSpec:
    return ComponentParameterSpec(
        name=name, type_hint=type_hint, default=default, description=description
    )


_BUILTIN_SPECS: Final[tuple[LibraryComponentSpec, ...]] = (
    # =========================================================================
    # FASTENERS (harness.cad_lib.fasteners)
    # =========================================================================
    LibraryComponentSpec(
        name="screw_clearance_bore",
        module="harness.cad_lib.fasteners",
        category="fasteners",
        kind="cutter",
        summary_en=(
            "P2S-calibrated ISO 273 metric screw clearance bore (M2–M8, close/normal/loose) "
            "with optional 45° horizontal teardrop profile."
        ),
        summary_ru=(
            "Откалиброванное под P2S сквозное отверстие под метрический винт (M2–M8) "
            "с опцией каплевидного профиля 45° для горизонтальной печати без поддержек."
        ),
        signature=(
            "screw_clearance_bore(size='M3', length_mm=12.0, *, fit='normal', "
            "teardrop=False, axis=None, apex_angle_deg=45.0, material='pla_basic', "
            "overshoot_mm=0.5, profile=None) -> bd.Part"
        ),
        parameters=(
            _p("size", "str", "'M3'", "Metric size M2–M8 (e.g. 'M3', 'M4', 'M5-0.8')."),
            _p("length_mm", "float", "12.0", "Bore length in mm."),
            _p("fit", "Literal['close','normal','loose']", "'normal'", "ISO 273 clearance class."),
            _p("teardrop", "bool", "False", "Use 45° support-free teardrop profile along X or Y."),
            _p(
                "axis",
                "Literal['Z','X','Y'] | None",
                "None",
                "Bore axis (default Z; X if teardrop).",
            ),
            _p("material", "str | MaterialId", "'pla_basic'", "P2S calibration material."),
        ),
        tags_en=(
            "screw",
            "bolt",
            "clearance hole",
            "through hole",
            "bore",
            "fastener",
            "metric",
            "m2",
            "m3",
            "m4",
            "m5",
            "m6",
            "m8",
            "teardrop",
            "iso273",
        ),
        tags_ru=(
            "винт",
            "болт",
            "отверстие",
            "сквозное отверстие",
            "крепеж",
            "крепежный",
            "метрический",
            "капля",
            "каплевидное",
            "зазор",
            "сверление",
        ),
        dfam_notes=(
            (
                "Compensates FDM hole shrinkage directly in CAD while keeping slicer "
                "xy_hole_compensation=0."
            ),
            "Set teardrop=True for horizontal bores along X/Y so ceilings self-support at 45°.",
        ),
        calibration_rules=(
            "[CAL-02] xy_hole_compensation_mm = 0.0 (all bore compensation lives in CAD).",
            "[CAL-04] press/snug/sliding clearances from workshop/printer-calibration.json.",
        ),
        usage_snippet=(
            "from library import screw_clearance_bore\n"
            "plate = bd.Box(20.0, 20.0, 8.0, align=(bd.Align.CENTER, bd.Align.CENTER, "
            "bd.Align.MIN))\n"
            "cutter = screw_clearance_bore('M4', length_mm=9.0, fit='normal')\n"
            "result = plate - (bd.Pos(0.0, 0.0, 8.0) * cutter)"
        ),
    ),
    LibraryComponentSpec(
        name="screw_counterbore_cutter",
        module="harness.cad_lib.fasteners",
        category="fasteners",
        kind="cutter",
        summary_en=(
            "ISO 4762 socket-head cap screw counterbore cutter (M2–M8) with optional "
            "0.2 mm sacrificial single-layer bridge for upside-down support-free printing."
        ),
        summary_ru=(
            "Цековка под цилиндрическую головку винта с внутренним шестигранником ISO 4762 (M2–M8) "
            "с опцией жертвенного однослойного мостика 0.2 мм для печати вверх дном без поддержек."
        ),
        signature=(
            "screw_counterbore_cutter(size='M3', shaft_depth_mm=10.0, *, head_depth_mm=None, "
            "fit='normal', sacrificial_bridge=False, bridge_thickness_mm=0.2, "
            "material='pla_basic', overshoot_mm=0.5, profile=None) -> bd.Part"
        ),
        parameters=(
            _p("size", "str", "'M3'", "Metric SHCS size M2–M8."),
            _p("shaft_depth_mm", "float", "10.0", "Shaft clearance bore depth below head floor."),
            _p(
                "head_depth_mm",
                "float | None",
                "None",
                "Socket head pocket depth (defaults head_h+0.3).",
            ),
            _p(
                "sacrificial_bridge",
                "bool",
                "False",
                "Leave 0.2 mm membrane for upside-down bridging.",
            ),
            _p("bridge_thickness_mm", "float", "0.2", "Sacrificial diaphragm thickness (1 layer)."),
        ),
        tags_en=(
            "counterbore",
            "shcs",
            "socket head",
            "cap screw",
            "sacrificial bridge",
            "upside down",
            "recessed bolt",
            "iso4762",
            "fastener",
            "m3",
            "m4",
            "m5",
        ),
        tags_ru=(
            "цековка",
            "потай под головку",
            "винт с цилиндрической головкой",
            "жертвенный мостик",
            "мостик 0.2 мм",
            "печать без поддержек",
            "крепеж",
            "шестигранник",
        ),
        dfam_notes=(
            "Enable sacrificial_bridge=True whenever counterbore opens toward Z=0 build plate.",
            (
                "Punch through the 0.2 mm single-layer skin with the screw or drill bit after "
                "printing."
            ),
        ),
        calibration_rules=(
            "[CAL-02] xy_hole_compensation_mm = 0.0.",
            "[CAL-04] snug clearance around socket head; 0.20 mm single-layer bridge.",
        ),
        usage_snippet=(
            "from library import screw_counterbore_cutter\n"
            "block = bd.Box(20.0, 20.0, 12.0, align=(bd.Align.CENTER, bd.Align.CENTER, "
            "bd.Align.MIN))\n"
            "cb = screw_counterbore_cutter('M4', shaft_depth_mm=8.0, sacrificial_bridge=True)\n"
            "result = block - (bd.Pos(0.0, 0.0, 12.0) * cb)"
        ),
    ),
    LibraryComponentSpec(
        name="screw_countersink_cutter",
        module="harness.cad_lib.fasteners",
        category="fasteners",
        kind="cutter",
        summary_en=(
            "ISO 90° flat-head countersink screw cutter (M2–M8, ISO 10642 / 14581) "
            "with flush top recess and P2S clearance."
        ),
        summary_ru=(
            "Зенковка 90° под потайной винт ISO 10642 / 14581 (M2–M8) с утоплением головки "
            "заподлицо и откалиброванным зазором P2S."
        ),
        signature=(
            "screw_countersink_cutter(size='M3', shaft_depth_mm=10.0, *, "
            "countersink_angle_deg=90.0, flush_recess_mm=0.2, fit='normal', "
            "material='pla_basic', overshoot_mm=0.5, profile=None) -> bd.Part"
        ),
        parameters=(
            _p("size", "str", "'M3'", "Metric countersunk screw size M2–M8."),
            _p("shaft_depth_mm", "float", "10.0", "Shaft bore depth below 90° cone."),
            _p("countersink_angle_deg", "float", "90.0", "Included cone angle (90° ISO standard)."),
            _p("flush_recess_mm", "float", "0.2", "Extra recess keeping flat head below top face."),
        ),
        tags_en=(
            "countersink",
            "flat head",
            "flush screw",
            "90 deg",
            "iso10642",
            "fastener",
            "chamfered hole",
            "m3",
            "m4",
            "m5",
        ),
        tags_ru=(
            "зенковка",
            "потайной винт",
            "винт впотай",
            "заподлицо",
            "конус 90",
            "крепеж",
            "плоская головка",
        ),
        dfam_notes=(
            (
                "90° included angle gives 45° cone flanks, making upside-down countersinks "
                "self-supporting."
            ),
            (
                "0.2 mm flush_recess_mm prevents flat-head screws from proud-protruding on "
                "textured PEI."
            ),
        ),
        calibration_rules=(
            "[CAL-02] xy_hole_compensation_mm = 0.0.",
            "[CAL-04] snug clearance applied to head radius and shaft bore.",
        ),
        usage_snippet=(
            "from library import screw_countersink_cutter\n"
            "plate = bd.Box(20.0, 20.0, 10.0, align=(bd.Align.CENTER, bd.Align.CENTER, "
            "bd.Align.MIN))\n"
            "cs = screw_countersink_cutter('M3', shaft_depth_mm=8.0)\n"
            "result = plate - (bd.Pos(0.0, 0.0, 10.0) * cs)"
        ),
    ),
    LibraryComponentSpec(
        name="captive_hex_nut_trap",
        module="harness.cad_lib.fasteners",
        category="fasteners",
        kind="cutter",
        summary_en=(
            "P2S-calibrated ISO 4032 captive hex nut pocket cutter (M2–M8) in drop-in or "
            "side-entry slot styles."
        ),
        summary_ru=(
            "Ловушка под шестигранную гайку ISO 4032 (M2–M8) с посадкой сверху (drop-in) "
            "или боковым пазом (side-slot) и зазорами P2S."
        ),
        signature=(
            "captive_hex_nut_trap(size='M3', *, style='drop_in', slot_depth_mm=12.0, "
            "pocket_depth_mm=None, material='pla_basic', fit='snug', "
            "overshoot_mm=0.5, profile=None) -> bd.Part"
        ),
        parameters=(
            _p("size", "str", "'M3'", "Metric ISO 4032 hex nut size M2–M8."),
            _p(
                "style",
                "Literal['drop_in','side_slot']",
                "'drop_in'",
                "Top pocket or side-entry slot.",
            ),
            _p("slot_depth_mm", "float", "12.0", "Side-slot insertion chute reach along +X."),
            _p("fit", "FitClass | str", "'snug'", "Calibration fit class (press/snug/sliding)."),
        ),
        tags_en=(
            "hex nut",
            "nut trap",
            "captive nut",
            "nut pocket",
            "iso4032",
            "side slot",
            "drop in",
            "fastener",
            "m3",
            "m4",
            "m5",
            "m6",
            "m8",
        ),
        tags_ru=(
            "гайка",
            "шестигранная гайка",
            "ловушка гайки",
            "карман под гайку",
            "боковой паз",
            "крепеж",
            "вставная гайка",
        ),
        dfam_notes=(
            "Use style='side_slot' to trap nuts mid-wall without pause-print or heat-set inserts.",
            "Leave at least 2.0 mm radial wall around the hex flats to resist wrench torque.",
        ),
        calibration_rules=(
            "[CAL-02] xy_hole_compensation_mm = 0.0.",
            "[CAL-04] snug clearance applied to across-flats width and thickness.",
        ),
        usage_snippet=(
            "from library import captive_hex_nut_trap\n"
            "boss = bd.Box(16.0, 16.0, 10.0, align=(bd.Align.CENTER, bd.Align.CENTER, "
            "bd.Align.MIN))\n"
            "trap = captive_hex_nut_trap('M4', style='drop_in')\n"
            "result = boss - (bd.Pos(0.0, 0.0, 10.0) * trap)"
        ),
    ),
    LibraryComponentSpec(
        name="captive_square_nut_trap",
        module="harness.cad_lib.fasteners",
        category="fasteners",
        kind="cutter",
        summary_en=(
            "P2S-calibrated captive square nut trap supporting DIN 562 thin nuts (M3/M4) "
            "and DIN 557 standard square nuts (M5+) in side-slot or drop-in style."
        ),
        summary_ru=(
            "Ловушка под квадратную гайку DIN 562 (тонкие M3/M4) и DIN 557 (M5+) "
            "с боковым пазом или посадкой сверху — не проворачивается в пластике."
        ),
        signature=(
            "captive_square_nut_trap(size='M3', *, standard='auto', style='side_slot', "
            "slot_depth_mm=12.0, pocket_depth_mm=None, material='pla_basic', fit='snug', "
            "overshoot_mm=0.5, profile=None) -> bd.Part"
        ),
        parameters=(
            _p("size", "str", "'M3'", "Metric square nut size M3–M8."),
            _p(
                "standard",
                "Literal['auto','din562','din557']",
                "'auto'",
                "Auto selects DIN 562 M3/M4, DIN 557 M5+.",
            ),
            _p(
                "style",
                "Literal['side_slot','drop_in']",
                "'side_slot'",
                "Side-entry chute or top drop-in.",
            ),
            _p("slot_depth_mm", "float", "12.0", "Side-slot insertion chute reach along +X."),
        ),
        tags_en=(
            "square nut",
            "nut trap",
            "captive nut",
            "din562",
            "din557",
            "prusa nut",
            "side slot",
            "fastener",
            "m3",
            "m4",
            "m5",
            "m6",
            "m8",
        ),
        tags_ru=(
            "квадратная гайка",
            "гайка",
            "ловушка гайки",
            "дин 562",
            "дин 557",
            "боковой паз",
            "крепеж",
            "не проворачивается",
        ),
        dfam_notes=(
            "Square nuts resist stripping in plastic much better than hex nuts under high torque.",
            (
                "DIN 562 thin M3 (1.8 mm) and M4 (2.2 mm) nuts fit compact 3D-printed housings "
                "cleanly."
            ),
        ),
        calibration_rules=(
            "[CAL-02] xy_hole_compensation_mm = 0.0.",
            "[CAL-04] snug clearance applied to square width and slot thickness.",
        ),
        usage_snippet=(
            "from library import captive_square_nut_trap\n"
            "block = bd.Box(18.0, 16.0, 10.0, align=(bd.Align.CENTER, bd.Align.CENTER, "
            "bd.Align.MIN))\n"
            "slot = captive_square_nut_trap('M3', style='side_slot', slot_depth_mm=10.0)\n"
            "result = block - (bd.Pos(0.0, 0.0, 3.5) * slot)"
        ),
    ),
    LibraryComponentSpec(
        name="printable_iso_thread",
        module="harness.cad_lib.fasteners",
        category="fasteners",
        kind="solid",
        summary_en=(
            "Real helical FDM-compensated ISO coarse thread (M6–M20+) via IsoThread(simple=False): "
            "solid male shaft (external=True) or phase-locked female cutter (external=False)."
        ),
        summary_ru=(
            "Реальная винтовая печатная ISO-резьба (M6–M20+) с FDM-компенсацией зазора: "
            "наружный резьбовой стержень (external=True) или фазово-синхронизированный "
            "резак внутренней резьбы (external=False)."
        ),
        signature=(
            "printable_iso_thread(size='M10', length_mm=12.0, *, external=True, pitch_mm=None, "
            "radial_clearance_mm=None, as_cutter=None, hand='right', "
            "end_finishes=('chamfer','chamfer'), material='pla_basic', fit='snug', "
            "profile=None) -> bd.Part"
        ),
        parameters=(
            _p("size", "str", "'M10'", "Coarse ISO thread M6–M20+ (e.g. 'M8', 'M10', 'M16')."),
            _p("length_mm", "float", "12.0", "Threaded engagement length in mm."),
            _p(
                "external", "bool", "True", "True = male shaft; False = female thread cutter/ridge."
            ),
            _p(
                "radial_clearance_mm",
                "float | None",
                "None",
                "Optional explicit radial offset (auto from P2S cal).",
            ),
            _p(
                "as_cutter",
                "bool | None",
                "None",
                "When external=False, True returns phase-locked cutter.",
            ),
        ),
        tags_en=(
            "thread",
            "iso thread",
            "screw thread",
            "bolt",
            "nut",
            "helical",
            "printable thread",
            "m6",
            "m8",
            "m10",
            "m12",
            "m16",
            "m20",
            "fastener",
        ),
        tags_ru=(
            "резьба",
            "печатная резьба",
            "метрическая резьба",
            "винтовая резьба",
            "болт",
            "гайка",
            "внешняя резьба",
            "внутренняя резьба",
            "крепеж",
        ),
        dfam_notes=(
            (
                "Use M6+ coarse pitches (>= 1.0 mm) on 0.4 mm nozzle; below M6 use heat-set "
                "inserts or nuts."
            ),
            "Print threads vertically (Z axis) at 0.12–0.16 mm layer height for smooth 60° flanks.",
            (
                "Phase-locked external=False cutter guarantees 0.0 mm³ interference against "
                "external=True."
            ),
        ),
        calibration_rules=(
            "[CAL-02] xy_hole_compensation_mm = 0.0.",
            (
                "[CAL-04] radial thread clearance derived from calibration profile and capped at "
                "0.22*pitch."
            ),
        ),
        usage_snippet=(
            "from library import printable_iso_thread\n"
            "result = printable_iso_thread('M10', length_mm=12.0, external=True)"
        ),
    ),
    LibraryComponentSpec(
        name="bearing_seat_pocket",
        module="harness.cad_lib.fasteners",
        category="fasteners",
        kind="cutter",
        summary_en=(
            "Calibrated 608 / 688 / 6000 ball-bearing seat pocket cutter with press-fit or "
            "slip-fit clearance, entry chamfer, and outer-race retention lip."
        ),
        summary_ru=(
            "Откалиброванное посадочное гнездо под шарикоподшипник 608 / 688 / 6000 "
            "с запрессовкой или скользящей посадкой, заходной фаской и упорным буртиком."
        ),
        signature=(
            "bearing_seat_pocket(bearing='608', *, fit='press', retention_lip=True, "
            "lip_radial_mm=1.2, lip_thickness_mm=1.4, depth_clearance_mm=0.2, "
            "lead_in_chamfer_mm=0.4, material='pla_basic', overshoot_mm=0.5, "
            "profile=None) -> bd.Part"
        ),
        parameters=(
            _p(
                "bearing",
                "Literal['608','688','6000']",
                "'608'",
                "Standard deep-groove bearing code.",
            ),
            _p(
                "fit",
                "Literal['press','slip']",
                "'press'",
                "Press-fit or slip-fit radial clearance.",
            ),
            _p(
                "retention_lip",
                "bool",
                "True",
                "Add stepped outer-race shoulder with inner-race clearance.",
            ),
            _p("lip_radial_mm", "float", "1.2", "Radial overlap of outer-race shoulder."),
        ),
        tags_en=(
            "bearing",
            "ball bearing",
            "608",
            "688",
            "6000",
            "skateboard bearing",
            "roller bearing",
            "bearing pocket",
            "bearing seat",
            "retention lip",
            "press fit",
        ),
        tags_ru=(
            "подшипник",
            "шарикоподшипник",
            "посадка подшипника",
            "гнездо подшипника",
            "608",
            "688",
            "6000",
            "запрессовка",
            "буртик",
            "ролик",
            "вращение",
        ),
        dfam_notes=(
            (
                "608 (8×22×7 mm), 688 (8×16×5 mm), and 6000 (10×26×8 mm) outer races seat "
                "squarely against the lip."
            ),
            (
                "Inner-race through-bore automatically clears the rotating inner ring by >= 1.0 "
                "mm radially."
            ),
        ),
        calibration_rules=(
            "[CAL-02] xy_hole_compensation_mm = 0.0.",
            "[CAL-04] press_mm (0.12 PLA / 0.15 PETG-CF) for press-fit; snug_mm for slip-fit.",
        ),
        usage_snippet=(
            "from library import bearing_seat_pocket\n"
            "housing = bd.Cylinder(radius=16.0, height=10.0, align=(bd.Align.CENTER, "
            "bd.Align.CENTER, bd.Align.MIN))\n"
            "seat = bearing_seat_pocket('608', fit='press', retention_lip=True)\n"
            "result = housing - (bd.Pos(0.0, 0.0, 10.0) * seat)"
        ),
    ),
    # =========================================================================
    # HINGES & PIVOTS (harness.cad_lib.hinges)
    # =========================================================================
    LibraryComponentSpec(
        name="knuckle_pin_hinge",
        module="harness.cad_lib.hinges",
        category="hinges",
        kind="assembly",
        summary_en=(
            "Support-free multi-knuckle M3 or 1.75 mm filament-pin hinge (pair or single leaf) "
            "with 45° chamfered knuckles and teardrop pin bore."
        ),
        summary_ru=(
            "Многопетлевой шарнир под винт M3 или ось из прутка 1.75 мм (пара створок или одна) "
            "с фасками 45° и каплевидным каналом оси для печати без поддержек."
        ),
        signature=(
            "knuckle_pin_hinge(total_length_mm=40.0, leaf_width_mm=16.0, leaf_thickness_mm=3.2, *, "
            "knuckle_count=5, pin_diameter_mm=3.0, knuckle_od_mm=None, leaf='pair', "
            "mounting_holes=2, mounting_screw_size='M3', material='pla_basic', "
            "profile=None) -> bd.Compound | bd.Part"
        ),
        parameters=(
            _p("total_length_mm", "float", "40.0", "Total hinge length along Y axis."),
            _p("leaf_width_mm", "float", "16.0", "Wing width of each leaf extending outward."),
            _p("leaf_thickness_mm", "float", "3.2", "Flat leaf plate thickness."),
            _p("knuckle_count", "int", "5", "Number of alternating knuckles (>= 3)."),
            _p("pin_diameter_mm", "float", "3.0", "Pin diameter (3.0 mm M3 or 1.75 mm filament)."),
            _p(
                "leaf",
                "Literal['pair','leaf_a','leaf_b']",
                "'pair'",
                "Build both leaves or one leaf.",
            ),
        ),
        tags_en=(
            "hinge",
            "knuckle hinge",
            "pin hinge",
            "m3 hinge",
            "filament hinge",
            "door hinge",
            "lid hinge",
            "box hinge",
            "leaf",
            "pivot",
        ),
        tags_ru=(
            "шарнир",
            "петля",
            "дверная петля",
            "петля на оси",
            "шарнир на винте",
            "ось из филамента",
            "створка",
            "крышка",
            "шкатулка",
        ),
        dfam_notes=(
            "45° flat-bottom barrel geometry eliminates circular underside overhang sag on Z=0.",
            "45° teardrop pin bore prints horizontally without supports or binding.",
        ),
        calibration_rules=(
            "[CAL-04] sliding clearance applied to pin bore, axial knuckle gaps, and radial gaps.",
            "[CAL-03] 45° self-supporting barrel flanks and knuckle chamfers.",
        ),
        usage_snippet=(
            "from library import knuckle_pin_hinge\n"
            "result = knuckle_pin_hinge(total_length_mm=40.0, pin_diameter_mm=3.0, leaf='pair')"
        ),
    ),
    LibraryComponentSpec(
        name="detent_visor_pivot",
        module="harness.cad_lib.hinges",
        category="hinges",
        kind="assembly",
        summary_en=(
            "Indexed rotational visor/lid pivot with dual XY-plane compliant detent arms, "
            "45° V-notches, M4 axial retention bolt/nut seat, and P2S clearances."
        ),
        summary_ru=(
            "Индексированный поворотный шарнир-фиксатор для визора/козырька/крышки с пружинными "
            "усиками в плоскости XY, щелчковыми лунками, осевой фиксацией и зазорами P2S."
        ),
        signature=(
            "detent_visor_pivot(outer_diameter_mm=34.0, height_mm=10.5, *, num_positions=5, "
            "sweep_deg=120.0, detent_depth_mm=0.7, pivot_screw_size='M4', arm_length_mm=16.0, "
            "arm_width_mm=12.0, part='both', material='pla_basic', "
            "profile=None) -> bd.Compound | bd.Part"
        ),
        parameters=(
            _p("outer_diameter_mm", "float", "34.0", "Outer stator hub diameter (>= 24 mm)."),
            _p("height_mm", "float", "10.5", "Stator stack height (>= nut floor + 3 mm)."),
            _p("num_positions", "int", "5", "Number of indexed click stops (2–12)."),
            _p("sweep_deg", "float", "120.0", "Total angular sweep across detent positions."),
            _p("detent_depth_mm", "float", "0.7", "Radial click-stop bump engagement depth."),
            _p(
                "part",
                "Literal['both','stator','rotor','assembled']",
                "'both'",
                "Print layout or single half.",
            ),
        ),
        tags_en=(
            "visor",
            "visor pivot",
            "detent",
            "detent hinge",
            "indexed pivot",
            "ratchet",
            "click stop",
            "lid pivot",
            "helmet visor",
            "lamp pivot",
            "rotational detent",
            "compliant pivot",
            "hinge",
        ),
        tags_ru=(
            "визор",
            "козырек",
            "козырёк",
            "шарнир визора",
            "фиксатор",
            "щелчковый шарнир",
            "трещотка",
            "поворотный узел",
            "шарнир с фиксацией",
            "крышка",
            "шлем",
            "позиционный шарнир",
            "детент",
        ),
        dfam_notes=(
            (
                "Both stator and rotor print flat on Z=0 with zero supports; compliant arms flex "
                "in strong XY."
            ),
            (
                "Dual diametrically opposed spring arms balance radial detent loads and prevent "
                "cocking."
            ),
            "Center M4 counterbore + captive hex nut pocket provides adjustable axial retention.",
        ),
        calibration_rules=(
            "[CAL-04] sliding clearance between rotor hub and stator cavity.",
            "[CAL-05] XY-plane compliant spring fingers avoid weak Z-layer bending.",
        ),
        usage_snippet=(
            "from library import detent_visor_pivot\n"
            "result = detent_visor_pivot(outer_diameter_mm=34.0, num_positions=5, part='both')"
        ),
    ),
    LibraryComponentSpec(
        name="print_in_place_hinge",
        module="harness.cad_lib.hinges",
        category="hinges",
        kind="assembly",
        summary_en=(
            "Captive 45° double-cone print-in-place hinge with calibrated perpendicular P2S "
            "air gap so both leaves print assembled without fusing or supports."
        ),
        summary_ru=(
            "Неразборный print-in-place шарнир на встречных конусах 45° с откалиброванным "
            "воздушным зазором P2S — печатается в сборе за один проход без поддержек и слипания."
        ),
        signature=(
            "print_in_place_hinge(total_length_mm=44.0, leaf_width_mm=16.0, "
            "leaf_thickness_mm=4.0, *, "
            "knuckle_count=5, knuckle_od_mm=None, air_gap_mm=None, mounting_holes=2, "
            "mounting_screw_size='M3', material='pla_basic', profile=None) -> bd.Compound"
        ),
        parameters=(
            _p("total_length_mm", "float", "44.0", "Total hinge length along Y axis (>= 24 mm)."),
            _p("leaf_width_mm", "float", "16.0", "Width of each leaf wing."),
            _p("leaf_thickness_mm", "float", "4.0", "Flat leaf thickness (>= 3 mm)."),
            _p("knuckle_count", "int", "5", "Number of interlocking knuckles (>= 3)."),
            _p(
                "air_gap_mm",
                "float | None",
                "None",
                "Perpendicular PIP air gap (default >= 0.32 mm).",
            ),
        ),
        tags_en=(
            "print in place",
            "pip hinge",
            "hinge",
            "conical hinge",
            "captive hinge",
            "no assembly",
            "45 deg cone",
            "support free",
            "box hinge",
        ),
        tags_ru=(
            "шарнир в сборе",
            "петля в сборе",
            "print in place",
            "пип шарнир",
            "конусный шарнир",
            "без сборки",
            "воздушный зазор",
            "петля",
            "шарнир",
        ),
        dfam_notes=(
            (
                "Female cone sockets are offset by air_gap_mm * sqrt(2) for exact perpendicular "
                "air gap."
            ),
            "All conical surfaces sit at 45° so internal pivots print cleanly with zero supports.",
        ),
        calibration_rules=(
            "[CAL-04] PIP air gap defaults to max(0.32, sliding_mm + 0.06) mm.",
            "[CAL-03] 45° self-supporting cones and barrel underside.",
        ),
        usage_snippet=(
            "from library import print_in_place_hinge\n"
            "result = print_in_place_hinge(total_length_mm=44.0, knuckle_count=5)"
        ),
    ),
    # =========================================================================
    # BRACKETS & MOUNTS (harness.cad_lib.brackets)
    # =========================================================================
    LibraryComponentSpec(
        name="cable_winding_ear",
        module="harness.cad_lib.brackets",
        category="brackets",
        kind="solid",
        summary_en=(
            "Robust curved cable-wrap horn with generous root fillet, underside gusset, and "
            "built-in orthotropic cantilever bending check (safe under 15 N pull)."
        ),
        summary_ru=(
            "Усиленное ушко/рожок для намотки кабеля с крупным корневым скруглением, косынкой "
            "и встроенной проверкой консольного изгиба на нагрузку 15 Н."
        ),
        signature=(
            "cable_winding_ear(reach_mm=18.0, width_mm=16.0, thickness_mm=6.0, *, "
            "hook_lip_mm=7.0, root_fillet_mm=3.5, gusset_depth_mm=6.0, "
            "base_plate_thickness_mm=4.0, design_load_n=15.0, min_safety_factor=1.5, "
            "load_crosses_layers=True, strict=True, material='pla_basic', profile=None) -> bd.Part"
        ),
        parameters=(
            _p("reach_mm", "float", "18.0", "Cantilever projection from mounting wall (+X)."),
            _p("width_mm", "float", "16.0", "Extrusion depth along Z (on-bed width)."),
            _p("thickness_mm", "float", "6.0", "Horn neck thickness."),
            _p(
                "root_fillet_mm",
                "float",
                "3.5",
                "Concave root fillet (>= 1.5 mm when strict=True).",
            ),
            _p("gusset_depth_mm", "float", "6.0", "45° underside reinforcement gusset depth."),
            _p(
                "design_load_n",
                "float",
                "15.0",
                "Pull load for built-in cantilever stress check (N).",
            ),
        ),
        tags_en=(
            "cable ear",
            "cable wrap",
            "cable winding",
            "cord keeper",
            "cable horn",
            "cable hook",
            "wire wrap",
            "cantilever",
            "bracket",
            "gusset",
            "15n",
        ),
        tags_ru=(
            "ушко",
            "ушко для кабеля",
            "намотка кабеля",
            "кабель",
            "провод",
            "рожок",
            "крючок для провода",
            "держатель кабеля",
            "косынка",
            "прочность",
            "консоль",
        ),
        dfam_notes=(
            (
                "Rejects fragile thin/unfilleted ears automatically via "
                "check_cable_winding_ear_strength."
            ),
            "Prints flat in XY so continuous perimeter filaments carry cable pull tension.",
            "Rounded saddle and tip radii prevent wire insulation chafing.",
        ),
        calibration_rules=(
            "[CAL-05] Conservative Z-interlayer allowable stress: PLA 14 MPa / PETG-CF 11 MPa.",
            "[CAL-05] Root fillet >= 1.5 mm cuts stress concentration K_t from 2.2 down to ~1.15.",
        ),
        usage_snippet=(
            "from library import cable_winding_ear\n"
            "result = cable_winding_ear(reach_mm=18.0, width_mm=16.0, thickness_mm=6.0)"
        ),
    ),
    LibraryComponentSpec(
        name="gusset_rib",
        module="harness.cad_lib.brackets",
        category="brackets",
        kind="solid",
        summary_en=(
            "Triangular or concave-scalloped structural reinforcement rib sitting in (+X, +Z) "
            "corner with nozzle-safe flat tips."
        ),
        summary_ru=(
            "Треугольное или вогнутое ребро жёсткости (косынка) для усиления углов и кронштейнов "
            "с безопасными для сопла 0.4 мм притуплёнными вершинами."
        ),
        signature=(
            "gusset_rib(length_x_mm=15.0, height_z_mm=15.0, thickness_mm=3.0, *, "
            "concave_radius_mm=0.0, tip_flat_mm=1.2, material='pla_basic', "
            "profile=None) -> bd.Part"
        ),
        parameters=(
            _p("length_x_mm", "float", "15.0", "Horizontal leg length along +X."),
            _p("height_z_mm", "float", "15.0", "Vertical leg height along +Z."),
            _p("thickness_mm", "float", "3.0", "Rib thickness centered in Y."),
            _p(
                "concave_radius_mm",
                "float",
                "0.0",
                "Optional concave scallop radius (> 0.55*chord).",
            ),
            _p("tip_flat_mm", "float", "1.2", "Flat nose width avoiding razor-thin slicer tips."),
        ),
        tags_en=(
            "gusset",
            "rib",
            "brace",
            "corner brace",
            "reinforcement",
            "bracket",
            "stiffener",
            "triangular rib",
            "fillet rib",
        ),
        tags_ru=(
            "косынка",
            "ребро жесткости",
            "ребро жёсткости",
            "усилитель",
            "раскос",
            "кронштейн",
            "угловое усиление",
        ),
        dfam_notes=(
            "Enforces thickness_mm >= calibrated min_wall_mm (1.2 mm PLA / 1.6 mm PETG-CF).",
            "tip_flat_mm avoids feather-thin knife edges that detach or curl during printing.",
        ),
        calibration_rules=(
            "[CAL-04] min_wall_target_mm enforced from workshop/printer-calibration.json.",
            "[CAL-05] Use gussets on every L-bracket and load-bearing cantilever wall.",
        ),
        usage_snippet=(
            "from library import gusset_rib\n"
            "result = gusset_rib(length_x_mm=16.0, height_z_mm=16.0, thickness_mm=3.2, "
            "concave_radius_mm=18.0)"
        ),
    ),
    LibraryComponentSpec(
        name="mounting_ear_tab",
        module="harness.cad_lib.brackets",
        category="brackets",
        kind="solid",
        summary_en=(
            "Filleted base mounting flange tab with calibrated metric screw clearance, "
            "counterbore, countersink, or adjustable slot."
        ),
        summary_ru=(
            "Монтажное ушко/лапка с корневыми скруглениями и калиброванным отверстием "
            "под винт (сквозное, цековка, зенковка или регулируемый паз)."
        ),
        signature=(
            "mounting_ear_tab(screw_size='M4', thickness_mm=4.0, *, reach_mm=12.0, "
            "width_mm=None, bore_style='clearance', slot_length_mm=4.0, "
            "root_fillet_mm=3.0, material='pla_basic', profile=None) -> bd.Part"
        ),
        parameters=(
            _p("screw_size", "str", "'M4'", "Metric screw size M2–M8."),
            _p("thickness_mm", "float", "4.0", "Flange thickness in Z."),
            _p("reach_mm", "float", "12.0", "Distance from mounting wall X=0 to screw center."),
            _p(
                "bore_style",
                "Literal['clearance','counterbore','countersink','slot']",
                "'clearance'",
                "Fastener hole style.",
            ),
            _p("root_fillet_mm", "float", "3.0", "Concave root fillet into parent wall."),
        ),
        tags_en=(
            "mounting ear",
            "mounting tab",
            "flange",
            "bolt tab",
            "screw tab",
            "ear",
            "bracket",
            "wall mount",
            "slotted tab",
        ),
        tags_ru=(
            "монтажное ушко",
            "лапка крепления",
            "фланец",
            "проушина",
            "кронштейн",
            "крепление на стену",
            "паз под винт",
        ),
        dfam_notes=(
            (
                "Auto-sizes tab width >= 2.5x bore diameter so clamping washers never crush thin "
                "edges."
            ),
            (
                "Concave root fillets prevent peel-off cracks where the flange meets an "
                "enclosure wall."
            ),
        ),
        calibration_rules=(
            "[CAL-02] Uses P2S-calibrated screw bores from harness.cad_lib.fasteners.",
            "[CAL-05] Root fillet >= 3.0 mm and 45° bottom elephant-foot relief chamfer.",
        ),
        usage_snippet=(
            "from library import mounting_ear_tab\n"
            "result = mounting_ear_tab('M4', thickness_mm=4.5, reach_mm=12.0, "
            "bore_style='counterbore')"
        ),
    ),
    LibraryComponentSpec(
        name="gopro_action_flange",
        module="harness.cad_lib.brackets",
        category="brackets",
        kind="solid",
        summary_en=(
            "Standard 15 mm 2-prong or 3-prong GoPro action-camera mount flange with "
            "45° teardrop M5 bore and captive ISO 4032 M5 hex nut pocket."
        ),
        summary_ru=(
            "Стандартное крепление GoPro 15 мм (2 или 3 проушины) с каплевидным отверстием M5 "
            "и встроенным гнездом под шестигранную гайку M5 ISO 4032."
        ),
        signature=(
            "gopro_action_flange(prongs=3, *, include_nut_pocket=True, center_height_mm=11.5, "
            "base_thickness_mm=3.0, teardrop_bore_enabled=True, material='pla_basic', "
            "profile=None) -> bd.Part"
        ),
        parameters=(
            _p("prongs", "Literal[2, 3]", "3", "2-prong or 3-prong interlocking GoPro fingers."),
            _p(
                "include_nut_pocket",
                "bool",
                "True",
                "Recess captive M5 hex nut pocket on +Y outer prong.",
            ),
            _p("center_height_mm", "float", "11.5", "Pivot hole Z height above base."),
            _p(
                "teardrop_bore_enabled",
                "bool",
                "True",
                "Use support-free 45° horizontal M5 teardrop bore.",
            ),
        ),
        tags_en=(
            "gopro",
            "action camera",
            "camera mount",
            "3 prong",
            "2 prong",
            "flange",
            "m5 nut",
            "tripod mount",
            "bracket",
            "helmet mount",
        ),
        tags_ru=(
            "гопро",
            "gopro",
            "экшн камера",
            "крепление камеры",
            "проушины",
            "кронштейн камеры",
            "гайка м5",
            "штатив",
        ),
        dfam_notes=(
            "3-prong stack preserves exact 15.0 mm nominal width with calibrated ~3.2 mm gaps.",
            "Teardrop M5 horizontal bore prints cleanly upright without supports.",
        ),
        calibration_rules=(
            "[CAL-04] sliding clearance on finger gaps; snug clearance on M5 captive hex nut.",
            "[CAL-03] 45° teardrop horizontal bore eliminates roof droop.",
        ),
        usage_snippet=(
            "from library import gopro_action_flange\n"
            "result = gopro_action_flange(prongs=3, include_nut_pocket=True)"
        ),
    ),
    LibraryComponentSpec(
        name="split_tube_clamp",
        module="harness.cad_lib.brackets",
        category="brackets",
        kind="solid",
        summary_en=(
            "C-clamp or 2-piece tube/rod clamp printed flat in XY with M3/M4/M5 pinch ears, "
            "45° teardrop pinch bolt bore, and recessed captive hex nut trap."
        ),
        summary_ru=(
            "Разрезной хомут (C-образный или из 2 половин) на трубу/штангу с зажимными ушками "
            "под винт M3/M4/M5 и встроенным гнездом под гайку."
        ),
        signature=(
            "split_tube_clamp(tube_diameter_mm=20.0, width_mm=14.0, *, wall_thickness_mm=4.0, "
            "style='c_clamp', screw_size='M4', pinch_gap_mm=2.0, ear_length_mm=None, "
            "material='pla_basic', profile=None) -> bd.Part | bd.Compound"
        ),
        parameters=(
            _p("tube_diameter_mm", "float", "20.0", "Outer diameter of clamped tube or rod (mm)."),
            _p("width_mm", "float", "14.0", "Clamp axial height along Z."),
            _p("wall_thickness_mm", "float", "4.0", "Ring radial wall thickness."),
            _p(
                "style",
                "Literal['c_clamp','two_piece']",
                "'c_clamp'",
                "Single C-clamp or 2-piece collar.",
            ),
            _p("screw_size", "Literal['M3','M4','M5']", "'M4'", "Pinch bolt and captive nut size."),
        ),
        tags_en=(
            "clamp",
            "tube clamp",
            "pipe clamp",
            "rod clamp",
            "c clamp",
            "collar",
            "handlebar mount",
            "pinch clamp",
            "split clamp",
            "bracket",
        ),
        tags_ru=(
            "хомут",
            "зажим",
            "хомут на трубу",
            "крепление на трубу",
            "штанга",
            "руль",
            "разрезной хомут",
            "скоба",
            "кронштейн",
        ),
        dfam_notes=(
            "Tube axis runs along Z so continuous XY filament loops resist clamping hoop tension.",
            "Choose style='two_piece' for PETG-CF or stiff tubes where C-clamp flex is undesired.",
        ),
        calibration_rules=(
            "[CAL-04] snug clearance on bore and captive hex nut; teardrop pinch bore.",
            "[CAL-05] Continuous XY perimeter loops avoid Z-layer splitting under bolt preload.",
        ),
        usage_snippet=(
            "from library import split_tube_clamp\n"
            "result = split_tube_clamp(tube_diameter_mm=20.0, width_mm=14.0, "
            "style='c_clamp', screw_size='M4')"
        ),
    ),
    LibraryComponentSpec(
        name="strap_slot_loop",
        module="harness.cad_lib.brackets",
        category="brackets",
        kind="solid",
        summary_en=(
            "Webbing/Velcro strap pass-through loop resting flat on Z=0 with generously "
            "rounded contact bar edges so straps glide without fraying."
        ),
        summary_ru=(
            "Петля/прорезь под стропу или липучку Velcro со скруглёнными кромками перемычки, "
            "чтобы стропа не перетиралась при нагрузке."
        ),
        signature=(
            "strap_slot_loop(strap_width_mm=25.0, strap_thickness_mm=3.0, *, "
            "bar_thickness_mm=4.5, wall_thickness_mm=4.0, edge_fillet_mm=None, "
            "base_flange=True, material='pla_basic', profile=None) -> bd.Part"
        ),
        parameters=(
            _p(
                "strap_width_mm",
                "float",
                "25.0",
                "Webbing or Velcro strap width (e.g. 20/25/38 mm).",
            ),
            _p(
                "strap_thickness_mm",
                "float",
                "3.0",
                "Webbing thickness (single or doubled Velcro).",
            ),
            _p("bar_thickness_mm", "float", "4.5", "Retainer bar cross-section thickness."),
            _p("edge_fillet_mm", "float | None", "None", "Anti-fray contact edge fillet radius."),
        ),
        tags_en=(
            "strap",
            "strap loop",
            "webbing",
            "velcro",
            "slot loop",
            "buckle",
            "keeper",
            "tie down",
            "lanyard",
            "belt loop",
            "bracket",
        ),
        tags_ru=(
            "стропа",
            "ремень",
            "липучка",
            "велькро",
            "петля под ремень",
            "прорезь под стропу",
            "пряжка",
            "темляк",
            "крепление ремня",
        ),
        dfam_notes=(
            (
                "Prints flat in XY with zero bridges/overhangs and continuous closed loops "
                "around the slot."
            ),
            "Rounded bar fillets prevent sharp stair-stepped edges from fraying nylon webbing.",
        ),
        calibration_rules=(
            "[CAL-04] sliding clearance added to strap width and thickness.",
            "[CAL-05] min_wall_target_mm enforced on retainer bar and side posts.",
        ),
        usage_snippet=(
            "from library import strap_slot_loop\n"
            "result = strap_slot_loop(strap_width_mm=25.0, strap_thickness_mm=3.0)"
        ),
    ),
    # =========================================================================
    # JOINTS (harness.cad_lib.joints)
    # =========================================================================
    LibraryComponentSpec(
        name="alignment_pin",
        module="harness.cad_lib.joints",
        category="joints",
        kind="solid",
        summary_en=(
            "Cylindrical registration/alignment dowel pin with 45° lead-in and bottom chamfers."
        ),
        summary_ru="Цилиндрический центрирующий штифт с заходной и нижней фасками 45°.",
        signature=(
            "alignment_pin(diameter_mm=6.0, length_mm=8.0, lead_in_chamfer_mm=0.5, "
            "bottom_chamfer_mm=0.4) -> bd.Part"
        ),
        parameters=(
            _p("diameter_mm", "float", "6.0", "Nominal pin outer diameter (mm)."),
            _p("length_mm", "float", "8.0", "Pin height along +Z."),
            _p("lead_in_chamfer_mm", "float", "0.5", "Top 45° hand-assembly lead-in chamfer."),
            _p("bottom_chamfer_mm", "float", "0.4", "Bottom 45° elephant-foot relief chamfer."),
        ),
        tags_en=("alignment pin", "dowel", "locating pin", "peg", "registration", "joint"),
        tags_ru=("штифт", "центрирующий штифт", "направляющая", "соединение", "стыковка"),
        dfam_notes=(
            "Pair with alignment_socket using matching diameter_mm and P2S calibration fit class.",
        ),
        calibration_rules=(
            "[CAL-04] Nominal pin mates with calibrated alignment_socket clearance.",
        ),
        usage_snippet=(
            "from library import alignment_pin\n"
            "result = alignment_pin(diameter_mm=6.0, length_mm=8.0)"
        ),
    ),
    LibraryComponentSpec(
        name="alignment_socket",
        module="harness.cad_lib.joints",
        category="joints",
        kind="cutter",
        summary_en=(
            "Subtractive alignment pin socket cutter with calibrated P2S clearance and 45° "
            "entry cone."
        ),
        summary_ru="Резак гнезда под центрирующий штифт с зазором P2S и заходным конусом 45°.",
        signature=(
            "alignment_socket(pin_diameter_mm=6.0, depth_mm=8.5, material='pla_basic', "
            "fit='snug', lead_in_chamfer_mm=0.5, overshoot_mm=0.5, profile=None) -> bd.Part"
        ),
        parameters=(
            _p("pin_diameter_mm", "float", "6.0", "Matching alignment_pin nominal diameter."),
            _p("depth_mm", "float", "8.5", "Socket bore depth into -Z."),
            _p("fit", "FitClass | str", "'snug'", "press / snug / sliding clearance."),
        ),
        tags_en=("alignment socket", "dowel hole", "pin socket", "mating bore", "joint"),
        tags_ru=("гнездо штифта", "ответное отверстие", "посадка штифта", "соединение"),
        dfam_notes=("Mouth sits at Z=0.0 with +0.5 mm top overshoot for clean OCCT subtraction.",),
        calibration_rules=(
            "[CAL-02] xy_hole_compensation_mm = 0.0.",
            "[CAL-04] bore = pin_diameter_mm + 2 * get_clearance(material, fit).",
        ),
        usage_snippet=(
            "from library import alignment_socket\n"
            "block = bd.Box(16.0, 16.0, 12.0, align=(bd.Align.CENTER, bd.Align.CENTER, "
            "bd.Align.MIN))\n"
            "result = block - (bd.Pos(0.0, 0.0, 12.0) * alignment_socket(6.0, 8.5))"
        ),
    ),
    LibraryComponentSpec(
        name="alignment_socket_diameter",
        module="harness.cad_lib.joints",
        category="joints",
        kind="helper",
        summary_en="Compute calibrated socket bore diameter (pin + 2 * per-side P2S clearance).",
        summary_ru="Расчёт калиброванного диаметра гнезда под штифт (pin + 2 * зазор P2S).",
        signature=(
            "alignment_socket_diameter(pin_diameter_mm, material='pla_basic', "
            "fit='snug', *, profile=None) -> float"
        ),
        parameters=(
            _p("pin_diameter_mm", "float", None, "Nominal mating pin diameter."),
            _p("material", "str | MaterialId", "'pla_basic'", "Calibration material."),
            _p("fit", "FitClass | str", "'snug'", "Fit class (press/snug/sliding)."),
        ),
        tags_en=("socket diameter", "clearance formula", "hole tolerance", "pin fit", "joint"),
        tags_ru=("диаметр гнезда", "допуск отверстия", "расчет зазора", "посадка"),
        dfam_notes=("Returns single float bore diameter matching alignment_socket.",),
        calibration_rules=("[CAL-04] Reads press/snug/sliding clearances from calibration JSON.",),
        usage_snippet=(
            "from library import alignment_socket_diameter\n"
            "dia = alignment_socket_diameter(6.0, material='pla_basic', fit='snug')\n"
            "blk = bd.Box(14.0, 14.0, 8.0, align=(bd.Align.CENTER, bd.Align.CENTER, "
            "bd.Align.MIN))\n"
            "result = blk - bd.Cylinder(radius=dia / 2.0, height=10.0, "
            "align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))"
        ),
    ),
    LibraryComponentSpec(
        name="dovetail_tenon",
        module="harness.cad_lib.joints",
        category="joints",
        kind="solid",
        summary_en="Sliding dovetail tenon along Y with 60° flanks and lead-in chamfers.",
        summary_ru="Шип «ласточкин хвост» с гранями 60° и заходными фасками для сдвижного стыка.",
        signature=(
            "dovetail_tenon(base_width_mm=10.0, height_mm=5.0, length_mm=15.0, "
            "angle_deg=60.0, lead_in_chamfer_mm=0.5) -> bd.Part"
        ),
        parameters=(
            _p("base_width_mm", "float", "10.0", "Narrow neck width at Z=0."),
            _p("height_mm", "float", "5.0", "Tenon Z height."),
            _p("length_mm", "float", "15.0", "Sliding engagement length along Y."),
            _p("angle_deg", "float", "60.0", "Flank angle from horizontal (35°–85°)."),
        ),
        tags_en=("dovetail", "tenon", "sliding joint", "rail", "modular split", "joint"),
        tags_ru=("ласточкин хвост", "шип", "сдвижное соединение", "разъемный стык", "стык"),
        dfam_notes=(
            (
                "60° flank angle prints cleanly without supports and locks multi-part assemblies "
                "mechanically."
            ),
        ),
        calibration_rules=(
            "[CAL-03] 60° flank angle (30° from vertical) is well inside 45° overhang limit.",
        ),
        usage_snippet=(
            "from library import dovetail_tenon\n"
            "result = dovetail_tenon(base_width_mm=10.0, height_mm=5.0, length_mm=15.0)"
        ),
    ),
    LibraryComponentSpec(
        name="dovetail_slot",
        module="harness.cad_lib.joints",
        category="joints",
        kind="cutter",
        summary_en=(
            "Subtractive sliding dovetail slot cutter offset perpendicularly by P2S clearance."
        ),
        summary_ru="Резак паза «ласточкин хвост» с перпендикулярным смещением стенок на зазор P2S.",
        signature=(
            "dovetail_slot(base_width_mm=10.0, height_mm=5.0, length_mm=15.0, angle_deg=60.0, "
            "material='pla_basic', fit='snug', overshoot_mm=0.5, profile=None) -> bd.Part"
        ),
        parameters=(
            _p("base_width_mm", "float", "10.0", "Matching tenon base width."),
            _p("height_mm", "float", "5.0", "Matching tenon height."),
            _p("length_mm", "float", "15.0", "Slot length along Y."),
            _p("fit", "FitClass | str", "'snug'", "P2S fit class (snug or sliding)."),
        ),
        tags_en=("dovetail slot", "dovetail groove", "sliding groove", "joint", "cutter"),
        tags_ru=("паз ласточкин хвост", "ласточкин хвост", "ответный паз", "соединение"),
        dfam_notes=(
            (
                "Applies perpendicular flank offset clearance / sin(angle) so slanted walls "
                "match P2S tolerance."
            ),
        ),
        calibration_rules=(
            "[CAL-04] Perpendicular flank + ceiling clearance from calibration profile.",
        ),
        usage_snippet=(
            "from library import dovetail_slot\n"
            "blk = bd.Box(24.0, 15.0, 10.0, align=(bd.Align.CENTER, bd.Align.CENTER, "
            "bd.Align.MIN))\n"
            "result = blk - dovetail_slot(base_width_mm=10.0, height_mm=5.0, length_mm=15.0)"
        ),
    ),
    LibraryComponentSpec(
        name="cantilever_snap_fit",
        module="harness.cad_lib.joints",
        category="joints",
        kind="solid",
        summary_en=(
            "Tapered XY-oriented cantilever snap-fit clip with root bending strain calculation "
            "and PETG-CF brittleness warnings."
        ),
        summary_ru=(
            "Коническая консольная защёлка (snap-fit) в плоскости XY с расчётом деформации "
            "изгиба у корня и проверкой хрупкости PETG-CF."
        ),
        signature=(
            "cantilever_snap_fit(length_mm=14.0, base_thickness_mm=2.0, tip_thickness_mm=1.0, "
            "width_mm=6.0, hook_overhang_mm=1.2, material='pla_basic', "
            "orientation='xy') -> SnapFitResult"
        ),
        parameters=(
            _p("length_mm", "float", "14.0", "Cantilever beam length (mm)."),
            _p("base_thickness_mm", "float", "2.0", "Beam thickness at root."),
            _p("tip_thickness_mm", "float", "1.0", "Tapered beam thickness at tip."),
            _p("hook_overhang_mm", "float", "1.2", "Retention barb undercut depth."),
            _p("orientation", "Literal['xy','z']", "'xy'", "Keep 'xy' so filaments carry tension."),
        ),
        tags_en=("snap fit", "clip", "latch", "cantilever", "barb", "closure", "joint"),
        tags_ru=("защелка", "защёлка", "клипса", "консольная защелка", "фиксатор", "крышка"),
        dfam_notes=(
            "Always print orientation='xy' so bending tension follows continuous XY extrusions.",
            "Avoid thin snap-fits in brittle PETG-CF; prefer PLA Basic or bolted/dovetail joints.",
        ),
        calibration_rules=(
            "[CAL-05] Safe bending strain <= 2.0% (PLA Basic) / <= 1.2% (PETG-CF).",
        ),
        usage_snippet=(
            "from library import cantilever_snap_fit\n"
            "snap = cantilever_snap_fit(length_mm=14.0, base_thickness_mm=2.0, "
            "tip_thickness_mm=1.0)\n"
            "result = snap.part"
        ),
    ),
    LibraryComponentSpec(
        name="apply_bottom_chamfer",
        module="harness.cad_lib.joints",
        category="joints",
        kind="helper",
        summary_en="Apply a 45° elephant-foot relief chamfer to bottom bed-contact edges at Z_min.",
        summary_ru=(
            "Снимает фаску 45° по нижнему контуру контакта со столом (Z=0) против «слоновьей ноги»."
        ),
        signature="apply_bottom_chamfer(part, chamfer_mm=0.5, *, z_tol_mm=0.05) -> bd.Part",
        parameters=(
            _p("part", "bd.Part", None, "Solid resting on Z_min."),
            _p("chamfer_mm", "float", "0.5", "45° bottom relief chamfer size (mm)."),
        ),
        tags_en=("bottom chamfer", "elephant foot", "bed edge", "45 deg chamfer", "joint"),
        tags_ru=("нижняя фаска", "слоновья нога", "фаска 45", "край стола"),
        dfam_notes=(
            "Prefer 45° bottom chamfers over bottom fillets, which start near 90° and curl on PEI.",
        ),
        calibration_rules=(
            "[CAL-03] 45° bottom chamfers prevent elephant-foot binding and curling.",
        ),
        usage_snippet=(
            "from library import apply_bottom_chamfer\n"
            "box = bd.Box(20.0, 20.0, 10.0, align=(bd.Align.CENTER, bd.Align.CENTER, "
            "bd.Align.MIN))\n"
            "result = apply_bottom_chamfer(box, chamfer_mm=0.5)"
        ),
    ),
    LibraryComponentSpec(
        name="safe_edge_radius",
        module="harness.cad_lib.joints",
        category="joints",
        kind="helper",
        summary_en=(
            "Safely read radius (mm) of a circular build123d Edge without raising ValueError."
        ),
        summary_ru="Безопасное чтение радиуса кругового ребра build123d без исключения ValueError.",
        signature="safe_edge_radius(edge) -> float | None",
        parameters=(_p("edge", "bd.Edge", None, "build123d Edge to inspect."),),
        tags_en=("edge radius", "safe radius", "circle edge", "build123d helper", "occt"),
        tags_ru=("радиус ребра", "безопасный радиус", "вспомогательная функция"),
        dfam_notes=(
            "Prevents build123d hasattr(edge, 'radius') crashes on straight/spline edges.",
        ),
        calibration_rules=("General build123d 0.14.0 OCCT safety helper.",),
        usage_snippet=(
            "from library import safe_edge_radius\n"
            "cyl = bd.Cylinder(radius=8.0, height=6.0, align=(bd.Align.CENTER, "
            "bd.Align.CENTER, bd.Align.MIN))\n"
            "radii = [r for e in cyl.edges() if (r := safe_edge_radius(e)) is not None]\n"
            "assert radii and abs(radii[0] - 8.0) < 1e-3\n"
            "result = cyl"
        ),
    ),
    # =========================================================================
    # INSERTS (harness.cad_lib.inserts)
    # =========================================================================
    LibraryComponentSpec(
        name="heat_set_insert_pocket",
        module="harness.cad_lib.inserts",
        category="inserts",
        kind="cutter",
        summary_en=(
            "CNC Kitchen / Ruthex M2–M5 brass heat-set insert bore cutter with 45° entry cone."
        ),
        summary_ru=(
            "Резак отверстия под вплавляемую латунную гайку CNC Kitchen / Ruthex (M2–M5) с "
            "фаской 45°."
        ),
        signature=(
            "heat_set_insert_pocket(size='M3', material='pla_basic', *, depth_mm=None, "
            "lead_in_chamfer_mm=0.4, overshoot_mm=0.5) -> bd.Part"
        ),
        parameters=(
            _p(
                "size", "Literal['M2','M3','M4','M5']", "'M3'", "Brass heat-set insert thread size."
            ),
            _p(
                "material",
                "str | MaterialId",
                "'pla_basic'",
                "PLA Basic or PETG-CF calibrated bore.",
            ),
            _p("depth_mm", "float | None", "None", "Override bore depth (>= insert_length_mm)."),
        ),
        tags_en=(
            "heat set insert",
            "brass insert",
            "ruthex",
            "cnc kitchen",
            "threaded insert",
            "insert pocket",
            "m2",
            "m3",
            "m4",
            "m5",
        ),
        tags_ru=(
            "вплавляемая гайка",
            "латунная втулка",
            "бонка",
            "резьбовая вставка",
            "паяльник",
            "вплавляемая втулка",
            "m3",
            "m4",
        ),
        dfam_notes=(
            "Includes 0.4 mm self-centering 45° entry cone for straight soldering-iron pressing.",
            "Always preserve >= 1.8 mm (M3 PLA) / >= 2.0 mm (M3 PETG-CF) radial boss wall.",
        ),
        calibration_rules=(
            "[CAL-04] Material-specific CNC Kitchen diameters for PLA and PETG-CF.",
        ),
        usage_snippet=(
            "from library import heat_set_insert_pocket\n"
            "boss = bd.Cylinder(radius=5.0, height=10.0, align=(bd.Align.CENTER, "
            "bd.Align.CENTER, bd.Align.MIN))\n"
            "result = boss - (bd.Pos(0.0, 0.0, 10.0) * heat_set_insert_pocket('M3'))"
        ),
    ),
    LibraryComponentSpec(
        name="heat_set_insert_boss",
        module="harness.cad_lib.inserts",
        category="inserts",
        kind="solid",
        summary_en=(
            "Validated cylindrical heat-set insert boss enforcing minimum radial hoop-stress wall."
        ),
        summary_ru=(
            "Цилиндрическая бобышка под вплавляемую гайку с контролем минимальной толщины стенки."
        ),
        signature=(
            "heat_set_insert_boss(size='M3', material='pla_basic', *, outer_diameter_mm=None, "
            "height_mm=None, bottom_floor_mm=2.0, lead_in_chamfer_mm=0.4) -> bd.Part"
        ),
        parameters=(
            _p(
                "size", "Literal['M2','M3','M4','M5']", "'M3'", "Brass heat-set insert thread size."
            ),
            _p(
                "outer_diameter_mm",
                "float | None",
                "None",
                "Outer boss OD (raises if wall too thin).",
            ),
            _p("height_mm", "float | None", "None", "Total boss Z height."),
        ),
        tags_en=(
            "insert boss",
            "heat set boss",
            "threaded boss",
            "standoff",
            "brass insert",
            "m3",
            "m4",
        ),
        tags_ru=("бобышка", "стойка под вставку", "вплавляемая гайка", "бонка под винт"),
        dfam_notes=("Raises ValueError if outer_diameter_mm violates hoop-stress wall minimum.",),
        calibration_rules=(
            "[CAL-04] Enforces PETG-CF extra radial wall against brittle hoop cracking.",
        ),
        usage_snippet=(
            "from library import heat_set_insert_boss\n"
            "result = heat_set_insert_boss('M3', material='pla_basic')"
        ),
    ),
    LibraryComponentSpec(
        name="get_insert_spec",
        module="harness.cad_lib.inserts",
        category="inserts",
        kind="helper",
        summary_en=(
            "Return calibrated CNC Kitchen / Ruthex M2–M5 heat-set insert dimension dataclass."
        ),
        summary_ru=(
            "Возвращает калиброванные размеры вплавляемой гайки CNC Kitchen / Ruthex (M2–M5)."
        ),
        signature="get_insert_spec(size, material='pla_basic') -> HeatSetInsertSpec",
        parameters=(
            _p("size", "Literal['M2','M3','M4','M5']", None, "Insert thread size."),
            _p("material", "str | MaterialId", "'pla_basic'", "Calibration material."),
        ),
        tags_en=("insert spec", "heat set dimensions", "ruthex table", "m3 insert"),
        tags_ru=("размеры вставки", "таблица вплавляемых гаек", "бонка"),
        dfam_notes=("Query hole_diameter_mm, min_hole_depth_mm, and min_radial_wall_mm directly.",),
        calibration_rules=("[CAL-04] Single source of truth for M2–M5 heat-set geometry.",),
        usage_snippet=(
            "from library import get_insert_spec, heat_set_insert_boss\n"
            "spec = get_insert_spec('M4', material='petg_cf')\n"
            "result = heat_set_insert_boss('M4', material='petg_cf', "
            "outer_diameter_mm=spec.hole_diameter_mm + 2.0 * spec.min_radial_wall_mm + 1.0)"
        ),
    ),
    # =========================================================================
    # MAGNETS (harness.cad_lib.magnets)
    # =========================================================================
    LibraryComponentSpec(
        name="magnet_pocket_press_fit",
        module="harness.cad_lib.magnets",
        category="magnets",
        kind="cutter",
        summary_en="Open-top press-fit neodymium disc magnet pocket cutter with 45° entry chamfer.",
        summary_ru=(
            "Открытое посадочное гнездо под круглый неодимовый магнит с запрессовкой и фаской."
        ),
        signature=(
            "magnet_pocket_press_fit(diameter_mm=6.0, thickness_mm=3.0, material='pla_basic', *, "
            "lead_in_chamfer_mm=0.4, depth_clearance_mm=0.15, overshoot_mm=0.5, "
            "profile=None) -> bd.Part"
        ),
        parameters=(
            _p("diameter_mm", "float", "6.0", "Disc magnet nominal diameter (mm)."),
            _p("thickness_mm", "float", "3.0", "Disc magnet nominal thickness (mm)."),
            _p("material", "str | MaterialId", "'pla_basic'", "P2S press-fit clearance material."),
        ),
        tags_en=(
            "magnet",
            "neodymium",
            "disc magnet",
            "magnet pocket",
            "press fit",
            "magnetic latch",
        ),
        tags_ru=(
            "магнит",
            "неодимовый магнит",
            "гнездо под магнит",
            "магнитная защелка",
            "запрессовка",
        ),
        dfam_notes=("Mouth sits at Z=0.0; orient magnet polarity consistently before pressing.",),
        calibration_rules=("[CAL-04] press_mm clearance (0.12 mm PLA / 0.15 mm PETG-CF).",),
        usage_snippet=(
            "from library import magnet_pocket_press_fit\n"
            "blk = bd.Box(14.0, 14.0, 6.0, align=(bd.Align.CENTER, bd.Align.CENTER, "
            "bd.Align.MIN))\n"
            "result = blk - (bd.Pos(0.0, 0.0, 6.0) * magnet_pocket_press_fit(6.0, 3.0))"
        ),
    ),
    LibraryComponentSpec(
        name="magnet_pocket_captive",
        module="harness.cad_lib.magnets",
        category="magnets",
        kind="cutter",
        summary_en=(
            "Enclosed pause-print (M400 U1) captive disc magnet cavity with >= 0.6 mm sealing skin."
        ),
        summary_ru=(
            "Скрытый карман под впаиваемый на паузе (M400 U1) магнит с закрывающим слоем >= 0.6 мм."
        ),
        signature=(
            "magnet_pocket_captive(diameter_mm=6.0, thickness_mm=3.0, material='pla_basic', *, "
            "top_skin_mm=0.6, z_clearance_mm=0.25, profile=None) -> CaptiveMagnetPocket"
        ),
        parameters=(
            _p("diameter_mm", "float", "6.0", "Disc magnet nominal diameter."),
            _p("thickness_mm", "float", "3.0", "Disc magnet nominal thickness."),
            _p(
                "top_skin_mm", "float", "0.6", "Sealing layers above magnet (>= 0.4 mm / 3 layers)."
            ),
        ),
        tags_en=("captive magnet", "embedded magnet", "pause print", "magnet", "sealed magnet"),
        tags_ru=("скрытый магнит", "магнит на паузе", "запаянный магнит", "магнит", "карман"),
        dfam_notes=(
            (
                "Uses snug XY clearance + 0.25 mm Z clearance so nozzle never clips magnet after "
                "M400 U1 pause."
            ),
            (
                "Remember hardened steel P2S nozzle is ferromagnetic: add superglue drop if "
                "magnet lifts."
            ),
        ),
        calibration_rules=(
            "[CAL-04] snug XY clearance + >= 0.6 mm top skin (3 layers at 0.20 mm).",
        ),
        usage_snippet=(
            "from library import magnet_pocket_captive\n"
            "cap = magnet_pocket_captive(diameter_mm=6.0, thickness_mm=3.0)\n"
            "blk = bd.Box(16.0, 16.0, 6.0, align=(bd.Align.CENTER, bd.Align.CENTER, "
            "bd.Align.MIN))\n"
            "result = blk - (bd.Pos(0.0, 0.0, 6.0) * cap.cutter)"
        ),
    ),
    LibraryComponentSpec(
        name="magnet_bar_pocket",
        module="harness.cad_lib.magnets",
        category="magnets",
        kind="cutter",
        summary_en="Rectangular bar-magnet pocket cutter with corner fillets and P2S clearance.",
        summary_ru=(
            "Прямоугольный карман под призматический магнит со скруглениями углов и зазором P2S."
        ),
        signature=(
            "magnet_bar_pocket(length_mm, width_mm, thickness_mm, material='pla_basic', "
            "fit='press', *, corner_fillet_mm=0.4, depth_clearance_mm=0.15, "
            "overshoot_mm=0.5, profile=None) -> bd.Part"
        ),
        parameters=(
            _p("length_mm", "float", None, "Bar magnet length (X)."),
            _p("width_mm", "float", None, "Bar magnet width (Y)."),
            _p("thickness_mm", "float", None, "Bar magnet thickness (Z)."),
        ),
        tags_en=("bar magnet", "rectangular magnet", "block magnet", "magnet pocket", "magnet"),
        tags_ru=("прямоугольный магнит", "магнитная планка", "магнит", "гнездо под магнит"),
        dfam_notes=(
            "Corner fillets match printed corner rounding so rectangular magnets seat cleanly.",
        ),
        calibration_rules=(
            "[CAL-04] press/snug clearance from workshop/printer-calibration.json.",
        ),
        usage_snippet=(
            "from library import magnet_bar_pocket\n"
            "blk = bd.Box(26.0, 14.0, 6.0, align=(bd.Align.CENTER, bd.Align.CENTER, "
            "bd.Align.MIN))\n"
            "result = blk - (bd.Pos(0.0, 0.0, 6.0) * magnet_bar_pocket(20.0, 6.0, 3.0))"
        ),
    ),
    # =========================================================================
    # CLOSURES (harness.cad_lib.closures)
    # =========================================================================
    LibraryComponentSpec(
        name="bayonet_cap",
        module="harness.cad_lib.closures",
        category="closures",
        kind="solid",
        summary_en=(
            "Support-free fluted bayonet twist-lock cap with <= 43° underside lug ramps, "
            "tactile detent domes, and ergonomic finger grip."
        ),
        summary_ru=(
            "Байонетная крышка с поворотным замком без поддержек: выступы со скосами <= 43°, "
            "тактильные фиксаторы-купола и рифлёный хват под пальцы."
        ),
        signature=(
            "bayonet_cap(bore_diameter_mm, cap_thickness_mm=4.0, *, n_lugs=3, "
            "lug_width_mm=5.0, lug_depth_mm=2.2, lug_axial_mm=2.6, twist_deg=35.0, "
            "detent_height_mm=0.5, grip_flutes=12, flange_overhang_mm=4.5, "
            "roof_angle_deg=43.0, material='pla_basic', fit='sliding', profile=None) -> bd.Part"
        ),
        parameters=(
            _p("bore_diameter_mm", "float", None, "Mating housing bore diameter (> 6 mm)."),
            _p("cap_thickness_mm", "float", "4.0", "Base flange height (>= 2 mm)."),
            _p("n_lugs", "int", "3", "Number of radial locking lugs (>= 2)."),
            _p("twist_deg", "float", "35.0", "Quarter/twist lock angle."),
            _p("grip_flutes", "int", "12", "Peripheral finger grip flutes."),
        ),
        tags_en=(
            "bayonet",
            "bayonet cap",
            "twist lock",
            "quarter turn",
            "lid",
            "cap",
            "closure",
            "container lid",
            "fluted cap",
            "detent",
        ),
        tags_ru=(
            "байонет",
            "байонетная крышка",
            "поворотная крышка",
            "крышка",
            "замок",
            "байонетный замок",
            "колпачок",
            "рифление",
            "фиксатор",
        ),
        dfam_notes=(
            "Prints flange-down on Z=0 with <= 43° lug undersides and zero supports.",
            (
                "Pair directly with bayonet_housing_cutters using identical bore_diameter_mm & "
                "lug specs."
            ),
        ),
        calibration_rules=(
            "[CAL-03] <= 43° self-supporting lug ramps and bottom relief chamfer.",
            "[CAL-04] sliding clearance automatically applied to plug radius.",
        ),
        usage_snippet=(
            "from library import bayonet_cap\nresult = bayonet_cap(bore_diameter_mm=28.0, n_lugs=3)"
        ),
    ),
    LibraryComponentSpec(
        name="bayonet_housing_cutters",
        module="harness.cad_lib.closures",
        category="closures",
        kind="cutter",
        summary_en=(
            "Support-free bayonet twist-lock housing cutters (entry slots, <= 43° conical "
            "locking tracks, and tactile stop dimples) pairing with bayonet_cap."
        ),
        summary_ru=(
            "Набор резаков ответного байонетного корпуса (входные пазы, канавки с потолком <= 43° "
            "и лунки фиксации) в пару к bayonet_cap."
        ),
        signature=(
            "bayonet_housing_cutters(bore_diameter_mm, wall_thickness_mm=5.0, *, n_lugs=3, "
            "lug_width_mm=5.0, lug_depth_mm=2.2, lug_axial_mm=2.6, twist_deg=35.0, "
            "roof_angle_deg=43.0, material='pla_basic', fit='sliding', "
            "overshoot_mm=0.5, profile=None) -> BayonetHousingGeometry"
        ),
        parameters=(
            _p("bore_diameter_mm", "float", None, "Inner housing bore diameter."),
            _p(
                "wall_thickness_mm",
                "float",
                "5.0",
                "Radial wall around bore (keeps >= 1 mm outer skin).",
            ),
            _p("n_lugs", "int", "3", "Matching lug count."),
            _p("twist_deg", "float", "35.0", "Circumferential lock rotation angle."),
        ),
        tags_en=("bayonet housing", "bayonet track", "twist lock", "closure", "cutter", "bayonet"),
        tags_ru=("байонет", "корпус байонета", "байонетный паз", "поворотный замок", "крышка"),
        dfam_notes=(
            (
                "Revolved <= 43° locking-track roof eliminates horizontal overhang supports "
                "inside housing."
            ),
        ),
        calibration_rules=(
            "[CAL-03] 43° ceiling ramp; [CAL-04] sliding clearance on track & slots.",
        ),
        usage_snippet=(
            "from library import bayonet_housing_cutters\n"
            "geom = bayonet_housing_cutters(bore_diameter_mm=28.0, wall_thickness_mm=5.0)\n"
            "outer = bd.Cylinder(radius=19.0, height=18.0, align=(bd.Align.CENTER, "
            "bd.Align.CENTER, bd.Align.MIN))\n"
            "bore = bd.Cylinder(radius=14.0, height=19.0, align=(bd.Align.CENTER, "
            "bd.Align.CENTER, bd.Align.MIN))\n"
            "result = (outer - bore) - (bd.Pos(0.0, 0.0, 18.0) * geom.combined)"
        ),
    ),
    LibraryComponentSpec(
        name="cantilever_snap_fit_catch",
        module="harness.cad_lib.closures",
        category="closures",
        kind="solid",
        summary_en=(
            "Mating striker/keeper catch pairing with cantilever_snap_fit (35° lead-in ramp, "
            "60° releasable or 85° locking retention shoulder)."
        ),
        summary_ru=(
            "Ответный упор/зацеп для консольной защёлки cantilever_snap_fit (заход 35°, "
            "удерживающий скос 60° разборный или 85° неразборный)."
        ),
        signature=(
            "cantilever_snap_fit_catch(beam_width_mm=6.0, undercut_mm=1.2, *, "
            "entry_angle_deg=35.0, retention_angle_deg=60.0, wall_thickness_mm=3.0, "
            "crest_length_mm=2.0, material='pla_basic', fit='snug', profile=None) -> bd.Part"
        ),
        parameters=(
            _p("beam_width_mm", "float", "6.0", "Matching snap-fit beam width."),
            _p("undercut_mm", "float", "1.2", "Matching hook overhang depth."),
            _p("retention_angle_deg", "float", "60.0", "60° releasable; 85° semi-permanent."),
        ),
        tags_en=("snap fit catch", "keeper", "striker", "latch", "snap fit", "closure"),
        tags_ru=("ответная часть защелки", "зацеп", "защелка", "защёлка", "фиксатор"),
        dfam_notes=("Prints flat in XY with zero overhangs; continuous XY paths take shear load.",),
        calibration_rules=("[CAL-04] snug clearance added to undercut depth and beam width.",),
        usage_snippet=(
            "from library import cantilever_snap_fit_catch\n"
            "result = cantilever_snap_fit_catch(beam_width_mm=6.0, undercut_mm=1.2)"
        ),
    ),
    # =========================================================================
    # MOUNTS & TUNNELS (harness.cad_lib.mounts)
    # =========================================================================
    LibraryComponentSpec(
        name="teardrop_bore",
        module="harness.cad_lib.mounts",
        category="mounts",
        kind="cutter",
        summary_en="Support-free horizontal teardrop bore cutter with 45° self-supporting +Z apex.",
        summary_ru=(
            "Горизонтальное каплевидное отверстие с самонесущей вершиной 45° в +Z без поддержек."
        ),
        signature=(
            "teardrop_bore(diameter_mm, length_mm, *, apex_angle_deg=45.0, "
            "axis='X', n_arc=44) -> bd.Part"
        ),
        parameters=(
            _p("diameter_mm", "float", None, "Bore diameter (include clearance if needed)."),
            _p("length_mm", "float", None, "Horizontal extrusion length along axis."),
            _p("apex_angle_deg", "float", "45.0", "Roof flank angle from vertical (43°–45°)."),
            _p("axis", "Literal['X','Y']", "'X'", "Horizontal bore axis."),
        ),
        tags_en=("teardrop", "horizontal hole", "support free bore", "shaft hole", "mount"),
        tags_ru=("капля", "каплевидное отверстие", "горизонтальное отверстие", "без поддержек"),
        dfam_notes=("Eliminates top-of-circle overhang collapse on horizontal shafts and bolts.",),
        calibration_rules=(
            "[CAL-03] 43°–45° pointed roof never exceeds P2S overhang safe threshold.",
        ),
        usage_snippet=(
            "from library import teardrop_bore\n"
            "blk = bd.Box(16.0, 16.0, 16.0, align=(bd.Align.CENTER, bd.Align.CENTER, "
            "bd.Align.MIN))\n"
            "result = blk - (bd.Pos(0.0, 0.0, 8.0) * teardrop_bore(6.0, 18.0, axis='X'))"
        ),
    ),
    LibraryComponentSpec(
        name="keyhole_mount_cutter",
        module="harness.cad_lib.mounts",
        category="mounts",
        kind="cutter",
        summary_en=(
            "Support-free wall keyhole mount cutter with 43° flared internal shoulder and "
            "self-supporting blind peaked vault."
        ),
        summary_ru=(
            "Настенный паз «замочная скважина» без поддержек с конусом 43° и глухим сводом "
            "для печати плоской задней стенкой на столе."
        ),
        signature=(
            "keyhole_mount_cutter(head_diameter_mm=8.5, shaft_diameter_mm=4.5, "
            "head_thickness_mm=3.5, slot_travel_mm=8.0, back_wall_mm=2.4, *, blind=True, "
            "roof_angle_deg=43.0, material='pla_basic', fit='sliding', "
            "overshoot_mm=0.5, profile=None) -> bd.Part"
        ),
        parameters=(
            _p("head_diameter_mm", "float", "8.5", "Wall screw head diameter."),
            _p("shaft_diameter_mm", "float", "4.5", "Wall screw shaft diameter."),
            _p("slot_travel_mm", "float", "8.0", "Vertical hang-on engagement travel (+Y)."),
            _p("blind", "bool", "True", "Close pocket top with 43° self-supporting peaked vault."),
        ),
        tags_en=("keyhole", "wall mount", "picture hanger", "screw hang", "blind mount"),
        tags_ru=(
            "замочная скважина",
            "настенное крепление",
            "повесить на стену",
            "паз под саморез",
        ),
        dfam_notes=(
            "Print back-face down at Z=0; zero flat internal bridges or supports required.",
        ),
        calibration_rules=("[CAL-03] 43° internal flare + vault; [CAL-04] sliding clearance.",),
        usage_snippet=(
            "from library import keyhole_mount_cutter\n"
            "wall = bd.Box(24.0, 32.0, 16.0, align=(bd.Align.CENTER, bd.Align.CENTER, "
            "bd.Align.MIN))\n"
            "result = wall - keyhole_mount_cutter(head_diameter_mm=8.5, shaft_diameter_mm=4.5)"
        ),
    ),
    LibraryComponentSpec(
        name="gothic_vault_profile",
        module="harness.cad_lib.mounts",
        category="mounts",
        kind="profile",
        summary_en=(
            "2D self-supporting gothic arch Face (<= 43° roof) for wide horizontal tunnels/cutouts."
        ),
        summary_ru=(
            "Двумерный профиль готической арки (<= 43°) для широких горизонтальных тоннелей "
            "без поддержек."
        ),
        signature=(
            "gothic_vault_profile(width_mm, straight_height_mm=0.0, *, "
            "overhang_deg=43.0, n_arc=32) -> bd.Face"
        ),
        parameters=(
            _p("width_mm", "float", None, "Base span width of arch (mm)."),
            _p("straight_height_mm", "float", "0.0", "Vertical side wall height below arch."),
            _p("overhang_deg", "float", "43.0", "Max roof overhang angle from vertical."),
        ),
        tags_en=("gothic arch", "vault", "tunnel", "cable tunnel", "support free arch", "profile"),
        tags_ru=("готическая арка", "свод", "тоннель", "окно без поддержек", "арка"),
        dfam_notes=(
            "Replaces wide flat bridges (> 25 mm) with crisp self-supporting pointed vaults.",
        ),
        calibration_rules=("[CAL-03] Keeps tunnel ceiling strictly <= 43° from vertical.",),
        usage_snippet=(
            "from library import gothic_vault_profile\n"
            "face = gothic_vault_profile(width_mm=20.0, straight_height_mm=6.0)\n"
            "with bd.BuildPart() as bp:\n"
            "    with bd.BuildSketch(bd.Plane.XZ):\n"
            "        bd.insert(face)\n"
            "    bd.extrude(amount=20.0)\n"
            "result = bp.part"
        ),
    ),
    # =========================================================================
    # COUPONS (harness.cad_lib.coupons)
    # =========================================================================
    LibraryComponentSpec(
        name="build_p2s_calibration_coupon",
        module="harness.cad_lib.coupons",
        category="coupons",
        kind="assembly",
        summary_en=(
            "Fast ~10-min Day-1 P2S tolerance coupon (4/6/8 mm holes, 0.10–0.30 mm clearance "
            "steps, "
            "0.8/1.2/1.6 mm thin walls, and Ø 6 mm gauge pin)."
        ),
        summary_ru=(
            "Быстрый 10-минутный калибровочный купон P2S (отверстия 4/6/8 мм, шаги зазоров "
            "0.10–0.30 мм, стенки 0.8/1.2/1.6 мм и эталонный штифт 6 мм)."
        ),
        signature=(
            "build_p2s_calibration_coupon(material='pla_basic', *, include_pin=True, "
            "engrave_labels=True) -> bd.Compound | bd.Part"
        ),
        parameters=(
            _p(
                "material",
                "str | MaterialId",
                "'pla_basic'",
                "Target filament (tags P2S PLA or P2S CF).",
            ),
            _p("include_pin", "bool", "True", "Include matching Ø 6.0 mm flanged gauge pin."),
            _p(
                "engrave_labels", "bool", "True", "Deboss stencil-safe index bars and material tag."
            ),
        ),
        tags_en=("calibration coupon", "tolerance test", "fit test", "gauge pin", "coupon", "p2s"),
        tags_ru=("купон", "калибровочный купон", "тест зазоров", "пробник", "калибровка"),
        dfam_notes=("Designed to print in ~10–15 min and <= 15 g with zero supports.",),
        calibration_rules=(
            "[CAL-02] Slice with xy_hole_compensation_mm = 0.0 to measure true clearances.",
        ),
        usage_snippet=(
            "from library import build_p2s_calibration_coupon\n"
            "result = build_p2s_calibration_coupon(material='pla_basic', include_pin=True, "
            "engrave_labels=False)"
        ),
    ),
    LibraryComponentSpec(
        name="build_fit_test_coupon",
        module="harness.cad_lib.coupons",
        category="coupons",
        kind="solid",
        summary_en=(
            "Crop a compact ~10-min Risk-First fit-test slice around a critical interface "
            "from a larger CAD model, auto-seated at Z=0 and centered in XY."
        ),
        summary_ru=(
            "Вырезает быстрый (~10 мин, <= 15 г) проверочный фрагмент стыка из крупной детали "
            "по bounding-box с автоматической посадкой на Z=0 и центрированием."
        ),
        signature=(
            "build_fit_test_coupon(part, crop_bbox_mm, *, pad_mm=0.0, seat_on_bed=True, "
            "center_xy=True) -> bd.Part | bd.Compound"
        ),
        parameters=(
            _p("part", "bd.Shape", None, "Full CAD solid to crop."),
            _p(
                "crop_bbox_mm",
                "tuple[float,...]",
                None,
                "(xmin, ymin, zmin, xmax, ymax, zmax) in mm.",
            ),
            _p("pad_mm", "float", "0.0", "Optional uniform crop padding."),
        ),
        tags_en=("fit test", "crop coupon", "test slice", "coupon", "risk first", "fit check"),
        tags_ru=("тест посадки", "купон посадки", "пробный срез", "купон", "примерка"),
        dfam_notes=("Keep fit-test coupons <= 15 min / <= 15 g (never print a mini-chassis).",),
        calibration_rules=("Matches AGENTS.md Invariant #7 Risk-First Fit-Test Coupon budget.",),
        usage_snippet=(
            "from library import build_fit_test_coupon\n"
            "body = bd.Box(80.0, 60.0, 20.0, align=(bd.Align.CENTER, bd.Align.CENTER, "
            "bd.Align.MIN))\n"
            "result = build_fit_test_coupon(body, (-12.0, -12.0, 0.0, 12.0, 12.0, 10.0))"
        ),
    ),
    # =========================================================================
    # PLATE & PRINT-BY-OBJECT (harness.cad_lib.plate)
    # =========================================================================
    LibraryComponentSpec(
        name="pack_plate_2d",
        module="harness.cad_lib.plate",
        category="plate",
        kind="helper",
        summary_en=(
            "2D P2S build-plate packer avoiding front-left cutter zone and enforcing "
            "72 mm Print-by-Object toolhead clearances."
        ),
        summary_ru=(
            "Двумерная раскладка деталей на столе P2S с обходом зоны резака и соблюдением "
            "зазоров пообъектной печати Print-by-Object (72 мм)."
        ),
        signature=(
            "pack_plate_2d(parts, *, margin_mm=6.0, mode='by_layer', plate_size_xy=(245.0,245.0), "
            "build_volume_xy=(256.0,256.0), cutter_zone_xy=(18.0,28.0), "
            "extruder_clearance_radius_mm=72.0, avoid_cutter_zone=True, center_xy=True, "
            "allow_rotation=True) -> list[PlacedPart]"
        ),
        parameters=(
            _p("parts", "Sequence[Any]", None, "PlatePartInput entries or build123d shapes."),
            _p("margin_mm", "float", "6.0", "Minimum XY spacing between parts in by_layer mode."),
            _p(
                "mode",
                "Literal['by_layer','by_object']",
                "'by_layer'",
                "Layer or Print-by-Object spacing.",
            ),
        ),
        tags_en=("plate", "pack plate", "layout", "nest", "print by object", "build plate", "p2s"),
        tags_ru=("стол", "раскладка на столе", "компоновка", "пообъектная печать", "пластина"),
        dfam_notes=("Automatically keeps parts clear of the front-left P2S filament cutter zone.",),
        calibration_rules=("[CAL-03] P2S 256×256 mm bed, 18×28 mm cutter zone, 72 mm PbO radius.",),
        usage_snippet=(
            "from library import PlatePartInput, pack_plate_2d\n"
            "placed = pack_plate_2d([PlatePartInput('a', (24.0, 18.0), 8.0), "
            "PlatePartInput('b', (20.0, 16.0), 6.0)])\n"
            "solids = [bd.Pos(p.center_xy_mm[0], p.center_xy_mm[1], 0.0) * "
            "bd.Box(p.size_xy_mm[0], p.size_xy_mm[1], p.height_mm, align=(bd.Align.CENTER, "
            "bd.Align.CENTER, bd.Align.MIN)) for p in placed]\n"
            "result = bd.Compound(children=solids)"
        ),
    ),
    LibraryComponentSpec(
        name="validate_print_by_object_clearance",
        module="harness.cad_lib.plate",
        category="plate",
        kind="helper",
        summary_en=(
            "Verify P2S Print-by-Object toolhead radius (72 mm) and gantry rod height (32.5 "
            "mm) clearances."
        ),
        summary_ru=(
            "Проверка зазоров пообъектной печати Print-by-Object P2S (радиус головы 72 мм, "
            "портал 32.5 мм)."
        ),
        signature=(
            "validate_print_by_object_clearance(objects, *, build_volume_xy=(256.0,256.0), "
            "cutter_zone_xy=(18.0,28.0), extruder_clearance_radius_mm=72.0, "
            "height_to_rod_mm=32.5, dist_to_rod_mm=36.5, height_to_lid_mm=256.0, "
            "centered_plate=True) -> PrintByObjectCheckResult"
        ),
        parameters=(
            _p("objects", "Sequence[Any]", None, "PlacedPart objects or positioned shapes."),
            _p("extruder_clearance_radius_mm", "float", "72.0", "P2S toolhead keep-out radius."),
            _p(
                "height_to_rod_mm", "float", "32.5", "Max height before gantry-rod collision check."
            ),
        ),
        tags_en=("print by object", "pbo", "collision check", "toolhead clearance", "plate"),
        tags_ru=("пообъектная печать", "проверка столкновений", "зазор головы", "стол"),
        dfam_notes=("Use before enabling Print-by-Object to avoid zero-swap AMS head crashes.",),
        calibration_rules=("[CAL-03] Verified P2S toolhead radius=72 mm, height_to_rod=32.5 mm.",),
        usage_snippet=(
            "from library import PlatePartInput, validate_print_by_object_clearance\n"
            "items = [PlatePartInput('a', (20.0, 20.0), 12.0, (-60.0, 0.0)), "
            "PlatePartInput('b', (20.0, 20.0), 12.0, (60.0, 0.0))]\n"
            "chk = validate_print_by_object_clearance(items)\n"
            "assert chk.ok\n"
            "result = bd.Compound(children=[bd.Pos(i.center_xy_mm[0], i.center_xy_mm[1], "
            "0.0) * bd.Box(20.0, 20.0, 12.0, align=(bd.Align.CENTER, bd.Align.CENTER, "
            "bd.Align.MIN)) for i in items])"
        ),
    ),
    # =========================================================================
    # PROFILES & CALIBRATION (harness.cad_lib.profiles)
    # =========================================================================
    LibraryComponentSpec(
        name="load_calibration_profile",
        module="harness.cad_lib.profiles",
        category="profiles",
        kind="helper",
        summary_en=(
            "Load validated P2S single-source calibration profile from "
            "workshop/printer-calibration.json."
        ),
        summary_ru="Загрузка единого файла калибровки P2S из workshop/printer-calibration.json.",
        signature="load_calibration_profile(path=None, *, repo_root=None) -> CalibrationProfile",
        parameters=(
            _p("path", "Path | None", "None", "Optional explicit calibration JSON path."),
            _p("repo_root", "Path | None", "None", "Optional repository root override."),
        ),
        tags_en=("calibration", "printer profile", "p2s profile", "ssot", "workshop"),
        tags_ru=("калибровка", "профиль принтера", "настройки p2s", "параметры"),
        dfam_notes=(
            "Always read clearances and DfAM limits from calibration rather than hardcoding.",
        ),
        calibration_rules=("[CAL-01] workshop/printer-calibration.json is single-source truth.",),
        usage_snippet=(
            "from library import load_calibration_profile\n"
            "cal = load_calibration_profile()\n"
            "wall = cal.materials['pla_basic'].min_wall_target_mm\n"
            "result = bd.Box(12.0, 12.0, wall * 4.0, align=(bd.Align.CENTER, "
            "bd.Align.CENTER, bd.Align.MIN))"
        ),
    ),
    LibraryComponentSpec(
        name="get_clearance",
        module="harness.cad_lib.profiles",
        category="profiles",
        kind="helper",
        summary_en=(
            "Return calibrated per-side CAD clearance (mm) for material and fit class "
            "(press/snug/sliding)."
        ),
        summary_ru=(
            "Возвращает калиброванный зазор на сторону (мм) для материала и типа посадки "
            "(press/snug/sliding)."
        ),
        signature="get_clearance(material='pla_basic', fit='snug', *, profile=None) -> float",
        parameters=(
            _p("material", "str | MaterialId", "'pla_basic'", "PLA Basic or PETG-CF."),
            _p("fit", "FitClass | str", "'snug'", "press (0.12), snug (0.18), or sliding (0.28)."),
        ),
        tags_en=("clearance", "tolerance", "fit", "press", "snug", "sliding", "gap"),
        tags_ru=("зазор", "допуск", "посадка", "запрессовка", "скользящая посадка"),
        dfam_notes=(
            "Single source of truth for per-side CAD gap with xy_hole_compensation_mm=0.0.",
        ),
        calibration_rules=("[CAL-04] PLA: 0.12/0.18/0.28 mm; PETG-CF: 0.15/0.20/0.30 mm.",),
        usage_snippet=(
            "from library import get_clearance\n"
            "clr = get_clearance('pla_basic', 'snug')\n"
            "result = bd.Cylinder(radius=5.0 + clr, height=6.0, align=(bd.Align.CENTER, "
            "bd.Align.CENTER, bd.Align.MIN))"
        ),
    ),
    LibraryComponentSpec(
        name="get_min_wall_mm",
        module="harness.cad_lib.profiles",
        category="profiles",
        kind="helper",
        summary_en="Return target minimum structural wall thickness (1.2 mm PLA / 1.6 mm PETG-CF).",
        summary_ru="Возвращает минимальную целевую толщину стенки (1.2 мм PLA / 1.6 мм PETG-CF).",
        signature="get_min_wall_mm(material='pla_basic', *, profile=None) -> float",
        parameters=(_p("material", "str | MaterialId", "'pla_basic'", "Material identifier."),),
        tags_en=("min wall", "wall thickness", "shell", "dfam", "profile"),
        tags_ru=("минимальная стенка", "толщина стенки", "стенка", "dfam"),
        dfam_notes=("Never design load-bearing walls below min_wall_target_mm.",),
        calibration_rules=(
            "[CAL-04] 1.2 mm (3 perimeters) PLA Basic; 1.6 mm (4 perimeters) PETG-CF.",
        ),
        usage_snippet=(
            "from library import get_min_wall_mm\n"
            "w = get_min_wall_mm('petg_cf')\n"
            "result = bd.Box(20.0, w, 10.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))"
        ),
    ),
    LibraryComponentSpec(
        name="get_overhang_thresholds",
        module="harness.cad_lib.profiles",
        category="profiles",
        kind="helper",
        summary_en="Return (safe_angle_deg, warn_max_angle_deg) overhang limits from vertical.",
        summary_ru=(
            "Возвращает предельные углы нависания от вертикали (безопасный и предупредительный)."
        ),
        signature=(
            "get_overhang_thresholds(material='pla_basic', *, profile=None) -> tuple[float, float]"
        ),
        parameters=(_p("material", "str | MaterialId", "'pla_basic'", "Material identifier."),),
        tags_en=("overhang", "angle", "support free", "45 deg", "profile"),
        tags_ru=("нависание", "угол нависания", "без поддержек", "45 градусов"),
        dfam_notes=("PLA Basic: (45°, 55°); PETG-CF: (40°, 50°).",),
        calibration_rules=(
            "[CAL-03] Overhang limits read from workshop/printer-calibration.json.",
        ),
        usage_snippet=(
            "from library import get_overhang_thresholds, teardrop_bore\n"
            "safe_deg, _ = get_overhang_thresholds('pla_basic')\n"
            "result = teardrop_bore(6.0, 12.0, apex_angle_deg=safe_deg)"
        ),
    ),
    LibraryComponentSpec(
        name="get_bridge_limit_mm",
        module="harness.cad_lib.profiles",
        category="profiles",
        kind="helper",
        summary_en=(
            "Return maximum unsupported horizontal bridge span in mm (25 mm PLA / 20 mm PETG-CF)."
        ),
        summary_ru=(
            "Возвращает максимальный пролёт моста без поддержек (25 мм PLA / 20 мм PETG-CF)."
        ),
        signature="get_bridge_limit_mm(material='pla_basic', *, profile=None) -> float",
        parameters=(_p("material", "str | MaterialId", "'pla_basic'", "Material identifier."),),
        tags_en=("bridge", "bridge span", "unsupported span", "dfam", "profile"),
        tags_ru=("мост", "пролет моста", "мостик", "перекрытие"),
        dfam_notes=("Above bridge_max_mm, replace flat ceilings with gothic_vault_profile.",),
        calibration_rules=("[CAL-03] PLA 25 mm max unsupported bridge; PETG-CF 20 mm.",),
        usage_snippet=(
            "from library import get_bridge_limit_mm\n"
            "span = min(16.0, get_bridge_limit_mm('pla_basic'))\n"
            "result = bd.Box(span, 6.0, 3.0, align=(bd.Align.CENTER, bd.Align.CENTER, "
            "bd.Align.MIN))"
        ),
    ),
    LibraryComponentSpec(
        name="get_default_ams_slot",
        module="harness.cad_lib.profiles",
        category="profiles",
        kind="helper",
        summary_en="Return the first configured AMS 2 Pro slot matching a material ID.",
        summary_ru="Возвращает первый настроенный слот AMS 2 Pro для указанного материала.",
        signature=(
            "get_default_ams_slot(material='pla_basic', *, profile=None) -> AmsSpoolSlotConfig "
            "| None"
        ),
        parameters=(_p("material", "str | MaterialId", "'pla_basic'", "Material identifier."),),
        tags_en=("ams", "ams slot", "filament slot", "color", "spool", "profile"),
        tags_ru=("ams", "слот ams", "катушка", "филамент", "цвет"),
        dfam_notes=(
            "Default P2S AMS: Slots 1–3 PLA Basic (Yellow/White/Red), Slot 4 PETG-CF Black.",
        ),
        calibration_rules=("[CAL-06] AMS slot table read from workshop/printer-calibration.json.",),
        usage_snippet=(
            "from library import get_default_ams_slot\n"
            "slot_cfg = get_default_ams_slot('pla_basic')\n"
            "assert slot_cfg is not None and slot_cfg.slot == 1\n"
            "result = bd.Box(10.0, 10.0, 4.0, align=(bd.Align.CENTER, bd.Align.CENTER, "
            "bd.Align.MIN))"
        ),
    ),
    LibraryComponentSpec(
        name="has_incompatible_monolithic_materials",
        module="harness.cad_lib.profiles",
        category="profiles",
        kind="helper",
        summary_en=(
            "Check whether a part mixes incompatible monolithic materials (e.g. PLA + PETG-CF)."
        ),
        summary_ru=(
            "Проверяет смешивание несовместимых материалов в монолитной детали (PLA + PETG-CF)."
        ),
        signature="has_incompatible_monolithic_materials(materials) -> bool",
        parameters=(
            _p("materials", "Iterable[str | MaterialId]", None, "Materials assigned to one solid."),
        ),
        tags_en=("material compatibility", "pla petg", "monolithic", "ams safety", "delamination"),
        tags_ru=("совместимость материалов", "pla petg", "расслоение", "безопасность ams"),
        dfam_notes=("PLA and PETG-CF do NOT bond chemically; separate into mechanical joints.",),
        calibration_rules=("[CAL-06] Never fuse PLA + PETG-CF monolithically.",),
        usage_snippet=(
            "from library import has_incompatible_monolithic_materials\n"
            "assert has_incompatible_monolithic_materials(['pla_basic', 'petg_cf'])\n"
            "result = bd.Box(12.0, 12.0, 4.0, align=(bd.Align.CENTER, bd.Align.CENTER, "
            "bd.Align.MIN))"
        ),
    ),
    # ------------------------------------------------------------------
    # mechanics — pure-Python orthotropic FDM structural calculators
    # ------------------------------------------------------------------
    LibraryComponentSpec(
        name="check_cantilever_ear",
        module="harness.cad_lib.mechanics",
        category="mechanics",
        kind="helper",
        summary_en=(
            "Check protruding cantilever ear/tab bending, shear, and root K_t under orthotropic "
            "FDM allowables (PLA 14 MPa / PETG-CF 11 MPa Z-layer)."
        ),
        summary_ru=(
            "Проверяет изгиб, срез и концентрацию напряжений в корне консольного ушка/выступа "
            "с учётом межслойной прочности FDM (PLA 14 МПа / PETG-CF 11 МПа)."
        ),
        signature=(
            "check_cantilever_ear(length_mm, thickness_mm, width_mm, load_n=15.0, *, "
            "fillet_radius_mm=0.0, layer_orientation='z_interlayer', material='pla_basic', "
            "target_fos=2.0, profile=None) -> MechanicsCheckResult"
        ),
        parameters=(
            _p("length_mm", "float", None, "Protrusion lever arm length from root (mm)."),
            _p("thickness_mm", "float", None, "Root section thickness in bending direction (mm)."),
            _p("width_mm", "float", None, "Root section width perpendicular to bending (mm)."),
            _p("load_n", "float", "15.0", "Applied tip load in Newtons."),
            _p("fillet_radius_mm", "float", "0.0", "Root fillet radius (0 -> sharp K_t=2.2)."),
            _p(
                "layer_orientation",
                "LayerOrientation",
                "'z_interlayer'",
                "'z_interlayer' (worst-case layer peel) or 'xy_inplane'.",
            ),
            _p("material", "str | MaterialId", "'pla_basic'", "PLA Basic or PETG-CF."),
            _p("target_fos", "float", "2.0", "Target safety factor (default 2.0)."),
        ),
        tags_en=("cantilever", "bending", "fos", "safety factor", "root fillet", "stress"),
        tags_ru=("консоль", "изгиб", "запас прочности", "прочность", "галтель", "расслоение"),
        dfam_notes=(
            "Sharp 90-degree roots incur K_t=2.2; add r >= 1.5-2.0 mm fillet or gusset.",
            "Pure Python, zero OCCT import, safe inside CAD sandbox scripts.",
        ),
        calibration_rules=(
            "[CAL-05] Conservative Z-layer allowables: PLA 14 MPa, PETG-CF 11 MPa.",
        ),
        usage_snippet=(
            "from library import check_cantilever_ear\n"
            "res = check_cantilever_ear(14.0, 5.0, 12.0, 15.0, fillet_radius_mm=2.0)\n"
            "assert res.ok, res.summary\n"
            "result = bd.Box(14.0, 12.0, 5.0, align=(bd.Align.CENTER, bd.Align.CENTER, "
            "bd.Align.MIN))"
        ),
    ),
    LibraryComponentSpec(
        name="check_snap_fit",
        module="harness.cad_lib.mechanics",
        category="mechanics",
        kind="helper",
        summary_en=(
            "Check tapered cantilever snap-fit root bending strain and insertion/retention forces."
        ),
        summary_ru=(
            "Проверяет деформацию в корне защёлки и усилия защёлкивания/удержания для PLA/PETG-CF."
        ),
        signature=(
            "check_snap_fit(length_mm, base_thickness_mm, width_mm, deflection_mm, *, "
            "tip_thickness_mm=None, fillet_radius_mm=0.5, lead_angle_deg=30.0, "
            "retention_angle_deg=45.0, friction_coeff=0.2, orientation='xy', "
            "material='pla_basic', target_fos=1.5, profile=None) -> MechanicsCheckResult"
        ),
        parameters=(
            _p("length_mm", "float", None, "Snap beam free length (mm)."),
            _p("base_thickness_mm", "float", None, "Beam thickness at root (mm)."),
            _p("width_mm", "float", None, "Beam width (mm)."),
            _p("deflection_mm", "float", None, "Required undercut deflection (mm)."),
            _p("tip_thickness_mm", "float | None", "None", "Optional tip thickness for taper."),
            _p("fillet_radius_mm", "float", "0.5", "Root fillet radius (mm)."),
            _p("orientation", "Literal['xy', 'z']", "'xy'", "Print plane of flexing beam."),
            _p("material", "str | MaterialId", "'pla_basic'", "Material identifier."),
        ),
        tags_en=("snap fit", "strain", "deflection", "latch mechanics", "cantilever strain"),
        tags_ru=("расчет защелки", "деформация", "усилие защелкивания", "механика"),
        dfam_notes=(
            "Print snap-fit beams flat in XY; keep strain below 2.0% PLA / 1.2% PETG-CF.",
        ),
        calibration_rules=(
            "[CAL-05] Max allowable strain from workshop/printer-calibration.json.",
        ),
        usage_snippet=(
            "from library import check_snap_fit\n"
            "res = check_snap_fit(18.0, 2.0, 6.0, 1.0, tip_thickness_mm=1.2, orientation='xy')\n"
            "assert res.ok, res.summary\n"
            "result = bd.Box(18.0, 6.0, 2.0, align=(bd.Align.CENTER, bd.Align.CENTER, "
            "bd.Align.MIN))"
        ),
    ),
    LibraryComponentSpec(
        name="check_insert_boss",
        module="harness.cad_lib.mechanics",
        category="mechanics",
        kind="helper",
        summary_en=(
            "Check heat-set insert boss OD, radial wall thickness, depth, and pull-out shear."
        ),
        summary_ru=(
            "Проверяет внешний диаметр бобышки под вплавляемую втулку, стенку и вырыв."
        ),
        signature=(
            "check_insert_boss(size, boss_od_mm, *, boss_depth_mm=None, pullout_load_n=50.0, "
            "hole_diameter_mm=None, insert_length_mm=None, material='pla_basic', "
            "target_fos=2.0, profile=None) -> MechanicsCheckResult"
        ),
        parameters=(
            _p("size", "InsertSizeAll", None, "Metric insert size: M2, M2.5, M3, M4, or M5."),
            _p("boss_od_mm", "float", None, "Outer boss diameter (mm)."),
            _p("boss_depth_mm", "float | None", "None", "Optional boss depth (mm)."),
            _p("pullout_load_n", "float", "50.0", "Axial pull-out load (N)."),
            _p("material", "str | MaterialId", "'pla_basic'", "Material identifier."),
        ),
        tags_en=("insert boss", "pullout", "radial wall", "heat set mechanics"),
        tags_ru=("вырыв втулки", "бобышка прочность", "расчет втулки", "механика"),
        dfam_notes=("Keep radial wall >= 1.6 mm around heat-set hole to avoid melt blowout.",),
        calibration_rules=("[CAL-05] Minimum radial wall and Z-layer pull-out shear check.",),
        usage_snippet=(
            "from library import check_insert_boss\n"
            "res = check_insert_boss('M3', 9.0, boss_depth_mm=7.5, pullout_load_n=50.0)\n"
            "assert res.ok, res.summary\n"
            "result = bd.Cylinder(4.5, 7.5, align=(bd.Align.CENTER, bd.Align.CENTER, "
            "bd.Align.MIN))"
        ),
    ),
    LibraryComponentSpec(
        name="check_bolt_bearing_and_tearout",
        module="harness.cad_lib.mechanics",
        category="mechanics",
        kind="helper",
        summary_en="Check bolted lug bearing stress and dual-plane edge-distance shear tear-out.",
        summary_ru="Проверяет смятие отверстия под болт и срез перемычки до края (tear-out).",
        signature=(
            "check_bolt_bearing_and_tearout(bolt_diameter_mm, plate_thickness_mm, "
            "edge_distance_mm, shear_load_n, *, hole_diameter_mm=None, "
            "layer_orientation='xy_inplane', material='pla_basic', target_fos=2.0, "
            "profile=None) -> MechanicsCheckResult"
        ),
        parameters=(
            _p("bolt_diameter_mm", "float", None, "Nominal bolt diameter (mm)."),
            _p("plate_thickness_mm", "float", None, "Flange thickness (mm)."),
            _p("edge_distance_mm", "float", None, "Hole center to free edge distance (mm)."),
            _p("shear_load_n", "float", None, "Applied bolt shear force (N)."),
            _p("layer_orientation", "LayerOrientation", "'xy_inplane'", "Load-to-layer axis."),
            _p("material", "str | MaterialId", "'pla_basic'", "Material identifier."),
        ),
        tags_en=("bolt bearing", "tearout", "edge distance", "shear", "lug mechanics"),
        tags_ru=("смятие отверстия", "срез до края", "расстояние до края", "болт прочность"),
        dfam_notes=("Keep edge_distance_mm >= 1.5 * bolt_diameter_mm for reliable lug shear.",),
        calibration_rules=("[CAL-05] Orthotropic bearing & shear tear-out verification.",),
        usage_snippet=(
            "from library import check_bolt_bearing_and_tearout\n"
            "res = check_bolt_bearing_and_tearout(4.0, 5.0, 8.0, 40.0)\n"
            "assert res.ok, res.summary\n"
            "result = bd.Box(16.0, 16.0, 5.0, align=(bd.Align.CENTER, bd.Align.CENTER, "
            "bd.Align.MIN))"
        ),
    ),
    LibraryComponentSpec(
        name="check_magnet_hold",
        module="harness.cad_lib.mechanics",
        category="mechanics",
        kind="helper",
        summary_en=(
            "Check neodymium magnet holding margin against pull-off, shear friction, and plastic "
            "air gap attenuation."
        ),
        summary_ru=(
            "Проверяет удерживающую силу неодимовых магнитов с учётом зазора через пластик и "
            "сдвига."
        ),
        signature=(
            "check_magnet_hold(magnet_pull_n, *, num_magnets=1, normal_load_n=0.0, "
            "shear_load_n=0.0, friction_coeff=0.25, air_gap_mm=0.0, magnet_diameter_mm=6.0, "
            "target_fos=2.0, material='pla_basic') -> MechanicsCheckResult"
        ),
        parameters=(
            _p("magnet_pull_n", "float", None, "Direct-contact pull force of one magnet (N)."),
            _p("num_magnets", "int", "1", "Number of magnets sharing load."),
            _p("normal_load_n", "float", "0.0", "Direct pull-off load (N)."),
            _p("shear_load_n", "float", "0.0", "Sliding shear load (N)."),
            _p("air_gap_mm", "float", "0.0", "Plastic cover or air gap thickness (mm)."),
            _p("magnet_diameter_mm", "float", "6.0", "Magnet diameter for gap decay model (mm)."),
        ),
        tags_en=("magnet hold", "magnetic pull", "air gap", "friction", "retention force"),
        tags_ru=("удержание магнита", "сила магнита", "зазор пластика", "магнитный расчет"),
        dfam_notes=("A 0.6 mm printed cover drops pull force sharply; check shear friction too.",),
        calibration_rules=("[CAL-05] Factor in plastic skin thickness on captive magnet pockets.",),
        usage_snippet=(
            "from library import check_magnet_hold\n"
            "res = check_magnet_hold(12.0, num_magnets=2, normal_load_n=4.0, air_gap_mm=0.4)\n"
            "assert res.ok, res.summary\n"
            "result = bd.Cylinder(5.0, 4.0, align=(bd.Align.CENTER, bd.Align.CENTER, "
            "bd.Align.MIN))"
        ),
    ),
    LibraryComponentSpec(
        name="check_living_hinge",
        module="harness.cad_lib.mechanics",
        category="mechanics",
        kind="helper",
        summary_en=(
            "Check living-hinge bend strain and flag brittle PLA/PETG-CF vs compliant TPU/PP."
        ),
        summary_ru=(
            "Проверяет деформацию гибкого шарнира и предупреждает о хрупкости PLA/PETG-CF."
        ),
        signature=(
            "check_living_hinge(thickness_mm, hinge_length_mm, bend_angle_deg=180.0, *, "
            "material='pla_basic', target_fos=1.5, profile=None) -> MechanicsCheckResult"
        ),
        parameters=(
            _p("thickness_mm", "float", None, "Living-hinge web thickness (mm)."),
            _p("hinge_length_mm", "float", None, "Flexible web arc length (mm)."),
            _p("bend_angle_deg", "float", "180.0", "Target bend angle in degrees."),
            _p("material", "str | MaterialId", "'pla_basic'", "PLA/PETG-CF/TPU/PP."),
        ),
        tags_en=("living hinge", "bend strain", "flex web", "brittle polymer"),
        tags_ru=("гибкий шарнир", "изгиб пленки", "хрупкость pla", "расчет шарнира"),
        dfam_notes=(
            "PLA Basic and PETG-CF fatigue quickly in living hinges; use knuckle_pin_hinge or TPU.",
        ),
        calibration_rules=("[CAL-05] Use TPU/PP for repeated living hinges; pin hinges for PLA.",),
        usage_snippet=(
            "from library import check_living_hinge\n"
            "res = check_living_hinge(0.6, 6.0, 180.0, material='tpu')\n"
            "assert res.ok, res.summary\n"
            "result = bd.Box(12.0, 6.0, 0.6, align=(bd.Align.CENTER, bd.Align.CENTER, "
            "bd.Align.MIN))"
        ),
    ),
    # ------------------------------------------------------------------
    # joints — lever play & tolerance stackup helper
    # ------------------------------------------------------------------
    LibraryComponentSpec(
        name="compute_lever_play",
        module="harness.cad_lib.joints",
        category="joints",
        kind="helper",
        summary_en=(
            "Compute pivot angular play, radial/axial clearance stackup, and tip wobble "
            "at a lever tip using the exact pin-bore cocking equation and P2S tolerances."
        ),
        summary_ru=(
            "Рассчитывает угловой люфт шарнира, суммарный радиально-осевой зазор и "
            "биение конца рычага по точной модели перекоса оси в отверстии под допуски P2S."
        ),
        signature=(
            "compute_lever_play(pin_diameter_mm, engagement_length_mm, lever_length_mm, *, "
            "bore_diameter_mm=None, axial_clearance_mm=None, manufacturing_tolerance_mm=0.0, "
            "material='pla_basic', fit='sliding', max_tip_wobble_mm=1.5, profile=None) "
            "-> LeverPlayResult"
        ),
        parameters=(
            _p("pin_diameter_mm", "float", None, "Nominal pivot pin diameter (mm)."),
            _p("engagement_length_mm", "float", None, "Bearing boss engagement length (mm)."),
            _p("lever_length_mm", "float", None, "Distance from pivot axis to lever tip (mm)."),
            _p("bore_diameter_mm", "float | None", "None", "Explicit bore diameter override (mm)."),
            _p("axial_clearance_mm", "float | None", "None", "Axial end-float override (mm)."),
            _p("manufacturing_tolerance_mm", "float", "0.0", "Extra printer wear/stackup (mm)."),
            _p("fit", "FitClass | str", "'sliding'", "P2S calibration fit class."),
            _p("max_tip_wobble_mm", "float", "1.5", "Target tip wobble budget (mm)."),
        ),
        tags_en=(
            "lever play",
            "tip wobble",
            "pivot wobble",
            "angular play",
            "hinge slop",
            "tolerance stackup",
            "cocking",
            "pin bore",
        ),
        tags_ru=(
            "люфт рычага",
            "люфт шарнира",
            "угловой люфт",
            "биение рычага",
            "расчет люфта",
            "перекос оси",
            "допуски",
            "шарнир",
        ),
        dfam_notes=(
            (
                "Long levers amplify pin-bore clearance; lengthen engagement_length_mm or add "
                "a clevis."
            ),
            (
                "Pulls calibrated per-side clearances automatically from "
                "workshop/printer-calibration.json."
            ),
        ),
        calibration_rules=(
            "[CAL-04] Uses calibrated press/snug/sliding clearances from printer-calibration.json.",
        ),
        usage_snippet=(
            "from library import compute_lever_play\n"
            "play = compute_lever_play(4.0, 14.0, 45.0, fit='snug', max_tip_wobble_mm=2.5)\n"
            "assert play.within_tolerance, play.warnings\n"
            "result = bd.Box(45.0, 10.0, 6.0, align=(bd.Align.CENTER, bd.Align.CENTER, "
            "bd.Align.MIN))"
        ),
    ),
    # ------------------------------------------------------------------
    # rails — Picatinny, Arca-Swiss, DIN TS35, and 2020 V-slot hardware
    # ------------------------------------------------------------------
    LibraryComponentSpec(
        name="picatinny_rail",
        module="harness.cad_lib.rails",
        category="rails",
        kind="solid",
        summary_en=(
            "MIL-STD-1913 Picatinny rail segment (21.2 mm 45-deg dovetail, 5.23 mm recoil "
            "slots on 10 mm pitch), support-free and seated flat at Z=0."
        ),
        summary_ru=(
            "Планка Пикатинни MIL-STD-1913 (ласточкин хвост 21.2 мм 45°, поперечные слоты "
            "5.23 мм с шагом 10 мм) для печати без поддержек на Z=0."
        ),
        signature=(
            "picatinny_rail(slots=5, *, length_mm=None, base_height_mm=3.4, "
            "slot_width_mm=5.23, slot_pitch_mm=10.0, slot_depth_mm=3.0, "
            "bottom_chamfer_mm=0.4, mounting_hole_diameter_mm=None, "
            "material='pla_basic', profile=None) -> bd.Part"
        ),
        parameters=(
            _p("slots", "int", "5", "Number of MIL-STD-1913 recoil cross-slots (>= 1)."),
            _p(
                "length_mm",
                "float | None",
                "None",
                "Total rail length along Y (default slots*10).",
            ),
            _p("base_height_mm", "float", "3.4", "Base pedestal height below dovetail neck (mm)."),
            _p("mounting_hole_diameter_mm", "float | None", "None", "Optional Z through-holes."),
            _p("material", "str | MaterialId", "'pla_basic'", "P2S calibration material."),
        ),
        tags_en=(
            "picatinny",
            "mil-std-1913",
            "weaver rail",
            "accessory rail",
            "dovetail rail",
            "recoil slot",
            "rail",
        ),
        tags_ru=(
            "пикатинни",
            "планка пикатинни",
            "вивер",
            "рельса",
            "направляющая",
            "ласточкин хвост",
            "кронштейн",
        ),
        dfam_notes=(
            (
                "45-degree hexagonal dovetail prints cleanly without supports; add 0.4 mm "
                "bottom chamfer."
            ),
            "Set mounting_hole_diameter_mm for calibrated vertical M3/M4 mounting bores.",
        ),
        calibration_rules=(
            "[CAL-03] 45-degree dovetail bevels stay inside P2S support-free overhang budget.",
            "[CAL-04] Optional mounting bores automatically apply P2S snug clearance.",
        ),
        usage_snippet=(
            "from library import picatinny_rail\n"
            "result = picatinny_rail(slots=4, mounting_hole_diameter_mm=3.0)"
        ),
    ),
    LibraryComponentSpec(
        name="picatinny_clamp",
        module="harness.cad_lib.rails",
        category="rails",
        kind="solid",
        summary_en=(
            "P2S-calibrated MIL-STD-1913 Picatinny receiver clamp with 45-deg dovetail jaws, "
            "recoil-slot locking lug, and optional split pinch kerf + teardrop cross-bolt."
        ),
        summary_ru=(
            "Ответный зажим на планку Пикатинни с откалиброванным зазором P2S, стопорным "
            "упором в слот отдачи и зажимным винтом через каплевидное отверстие."
        ),
        signature=(
            "picatinny_clamp(length_mm=24.0, *, wall_thickness_mm=4.0, top_thickness_mm=4.0, "
            "jaw_lip_mm=1.8, recoil_lug=True, split_pinch=True, bolt_diameter_mm=4.0, "
            "material='pla_basic', fit='snug', profile=None) -> bd.Part"
        ),
        parameters=(
            _p("length_mm", "float", "24.0", "Clamp body length along rail Y axis (mm)."),
            _p("wall_thickness_mm", "float", "4.0", "Side jaw wall thickness (mm)."),
            _p("recoil_lug", "bool", "True", "Add central 5.23 mm recoil-slot locking lug."),
            _p("split_pinch", "bool", "True", "Add top pinch flex kerf + transverse cross-bolt."),
            _p("bolt_diameter_mm", "float", "4.0", "Pinch bolt nominal diameter (mm)."),
            _p("fit", "FitClass | str", "'snug'", "P2S mating clearance class."),
        ),
        tags_en=(
            "picatinny clamp",
            "picatinny mount",
            "rail clamp",
            "mil-std-1913",
            "dovetail receiver",
            "recoil lug",
            "rail",
        ),
        tags_ru=(
            "зажим пикатинни",
            "крепление пикатинни",
            "кронштейн на планку",
            "рельсовый зажим",
            "пикатинни",
            "рельса",
        ),
        dfam_notes=(
            "Applies perpendicular c*sqrt(2) clearance along 45-deg dovetail flanks for clean fit.",
            (
                "Transverse pinch bolt uses a 45-deg teardrop bore so horizontal printing needs "
                "no supports."
            ),
        ),
        calibration_rules=(
            "[CAL-04] Mates cleanly with picatinny_rail using P2S snug/sliding clearance.",
        ),
        usage_snippet=(
            "from library import picatinny_clamp\n"
            "result = picatinny_clamp(length_mm=24.0, recoil_lug=True, split_pinch=True)"
        ),
    ),
    LibraryComponentSpec(
        name="arca_swiss_plate",
        module="harness.cad_lib.rails",
        category="rails",
        kind="solid",
        summary_en=(
            "38 mm 45-degree dovetail Arca-Swiss tripod quick-release camera plate with "
            "optional 1/4-20 tripod mounting slot, printed flat on Z=0 without supports."
        ),
        summary_ru=(
            "Быстросъёмная штативная площадка Arca-Swiss 38 мм (ласточкин хвост 45°) с "
            "пазом под винт 1/4-20 для печати без поддержек на Z=0."
        ),
        signature=(
            "arca_swiss_plate(length_mm=50.0, *, width_mm=38.0, height_mm=9.0, "
            "dovetail_angle_deg=45.0, lower_lip_mm=1.6, dovetail_height_mm=5.0, "
            "bottom_chamfer_mm=0.4, include_quarter_inch_slot=True, "
            "material='pla_basic', profile=None) -> bd.Part"
        ),
        parameters=(
            _p("length_mm", "float", "50.0", "Plate length along Y axis (mm)."),
            _p("width_mm", "float", "38.0", "Nominal Arca-Swiss dovetail width (38.0 mm)."),
            _p("height_mm", "float", "9.0", "Total plate thickness (mm)."),
            _p("include_quarter_inch_slot", "bool", "True", "Cut 1/4-20 camera screw slot."),
            _p("material", "str | MaterialId", "'pla_basic'", "P2S calibration material."),
        ),
        tags_en=(
            "arca swiss",
            "arca-swiss",
            "tripod plate",
            "quick release",
            "camera plate",
            "dovetail plate",
            "38mm",
            "rail",
        ),
        tags_ru=(
            "арка свисс",
            "arca swiss",
            "штативная площадка",
            "быстросъемная площадка",
            "камера",
            "штатив",
            "ласточкин хвост",
        ),
        dfam_notes=(
            "Dovetail tapers inward toward +Z so zero supports are needed on P2S.",
            "Use PETG-CF with 4 wall loops for heavier DSLR/mirrorless camera rigs.",
        ),
        calibration_rules=(
            "[CAL-04] 1/4-20 tripod slot includes calibrated P2S snug clearance.",
        ),
        usage_snippet=(
            "from library import arca_swiss_plate\n"
            "result = arca_swiss_plate(length_mm=48.0, include_quarter_inch_slot=True)"
        ),
    ),
    LibraryComponentSpec(
        name="arca_swiss_clamp",
        module="harness.cad_lib.rails",
        category="rails",
        kind="solid",
        summary_en=(
            "Mating 38 mm 45-degree Arca-Swiss dovetail receiver clamp with calibrated "
            "sliding clearance, base tripod bore, and teardrop side lock-bolt hole."
        ),
        summary_ru=(
            "Ответный зажим Arca-Swiss 38 мм под ласточкин хвост 45° со скользящим зазором "
            "P2S, центральным креплением к штативу и боковым винтом фиксации."
        ),
        signature=(
            "arca_swiss_clamp(length_mm=42.0, *, width_mm=38.0, base_thickness_mm=5.0, "
            "lower_lip_mm=1.6, dovetail_height_mm=5.0, dovetail_angle_deg=45.0, "
            "jaw_wall_mm=7.0, base_mount_hole_mm=6.5, lock_bolt_diameter_mm=4.0, "
            "material='pla_basic', fit='sliding', profile=None) -> bd.Part"
        ),
        parameters=(
            _p("length_mm", "float", "42.0", "Clamp receiver length along Y axis (mm)."),
            _p("width_mm", "float", "38.0", "Nominal Arca-Swiss width (38.0 mm)."),
            _p("base_thickness_mm", "float", "5.0", "Base floor thickness (mm)."),
            _p("jaw_wall_mm", "float", "7.0", "Side jaw wall width (mm)."),
            _p("lock_bolt_diameter_mm", "float | None", "4.0", "Side lock bolt bore diameter."),
            _p("fit", "FitClass | str", "'sliding'", "P2S dovetail mating fit class."),
        ),
        tags_en=(
            "arca swiss clamp",
            "arca-swiss",
            "tripod clamp",
            "quick release clamp",
            "camera clamp",
            "dovetail receiver",
            "rail",
        ),
        tags_ru=(
            "зажим арка свисс",
            "штативный зажим",
            "держатель камеры",
            "быстросъемный зажим",
            "ласточкин хвост",
            "штатив",
        ),
        dfam_notes=(
            (
                "Perpendicular sliding clearance on 45-deg jaws gives zero interference with "
                "arca_swiss_plate."
            ),
            "Side lock bolt bore uses a support-free horizontal teardrop profile.",
        ),
        calibration_rules=(
            "[CAL-04] Uses P2S sliding clearance perpendicular to the 45-degree dovetail jaws.",
        ),
        usage_snippet=(
            "from library import arca_swiss_clamp\n"
            "result = arca_swiss_clamp(length_mm=40.0, lock_bolt_diameter_mm=4.0)"
        ),
    ),
    LibraryComponentSpec(
        name="din_rail_clip",
        module="harness.cad_lib.rails",
        category="rails",
        kind="solid",
        summary_en=(
            "35 mm EN 60715 TS35 DIN rail snap-on clip printed flat in XY with compliant "
            "flex latch arm, >= 2.2 mm open deflection pocket, and extended release tab."
        ),
        summary_ru=(
            "Клипса-защёлка на DIN-рейку 35 мм (EN 60715 TS35) с пружинным рычагом в "
            "плоскости XY, открытым карманом прогиба >= 2.2 мм и язычком снятия."
        ),
        signature=(
            "din_rail_clip(width_mm=15.0, *, rail_width_mm=35.0, "
            "rail_flange_thickness_mm=1.5, back_thickness_mm=5.0, "
            "flex_arm_thickness_mm=2.4, release_tab_length_mm=10.0, "
            "mounting_hole_diameter_mm=3.2, material='pla_basic', fit='snug', "
            "profile=None) -> bd.Part"
        ),
        parameters=(
            _p("width_mm", "float", "15.0", "Clip extrusion width along DIN rail (Z height, mm)."),
            _p("rail_width_mm", "float", "35.0", "DIN rail width (35.0 mm standard TS35)."),
            _p("back_thickness_mm", "float", "5.0", "Rigid back spine thickness (mm)."),
            _p("flex_arm_thickness_mm", "float", "2.4", "Compliant XY snap-arm thickness (mm)."),
            _p("release_tab_length_mm", "float", "10.0", "Finger/screwdriver release tab (mm)."),
            _p("mounting_hole_diameter_mm", "float | None", "3.2", "Optional M3 teardrop bores."),
        ),
        tags_en=(
            "din rail",
            "ts35",
            "en 60715",
            "din clip",
            "snap clip",
            "electrical cabinet",
            "plc mount",
            "rail",
        ),
        tags_ru=(
            "дин рейка",
            "din рейка",
            "клипса din",
            "крепление на din рейку",
            "электрощит",
            "щиток",
            "защелка на рейку",
            "ts35",
        ),
        dfam_notes=(
            "Printed flat in XY so continuous perimeter loops carry latch bending without Z peel.",
            "Leaves >= 2.2 mm open deflection space behind the latch arm even when bolted flush.",
        ),
        calibration_rules=(
            "[CAL-04] Flange pocket and M3 mounting bores use P2S calibrated snug clearance.",
            "[CAL-05] Flex arm bends strictly in XY plane to avoid Z-layer delamination.",
        ),
        usage_snippet=(
            "from library import din_rail_clip\n"
            "result = din_rail_clip(width_mm=15.0, mounting_hole_diameter_mm=3.2)"
        ),
    ),
    LibraryComponentSpec(
        name="vslot_2020_t_nut",
        module="harness.cad_lib.rails",
        category="rails",
        kind="solid",
        summary_en=(
            "Support-free drop-in / slide-in T-nut for 2020 aluminum extrusion (6 mm V-slot "
            "/ T-slot) with 45-degree chamfered shoulder and calibrated bolt bore."
        ),
        summary_ru=(
            "Сухарь / Т-гайка для алюминиевого профиля 2020 (паз 6 мм V-slot / T-slot) "
            "с фасками 45° без поддержек и откалиброванным отверстием под винт."
        ),
        signature=(
            "vslot_2020_t_nut(length_mm=12.0, *, bolt_diameter_mm=4.0, "
            "flange_width_mm=10.2, neck_width_mm=6.0, flange_height_mm=2.4, "
            "total_height_mm=4.6, material='pla_basic', fit='snug', profile=None) -> bd.Part"
        ),
        parameters=(
            _p("length_mm", "float", "12.0", "T-nut length along extrusion slot (mm)."),
            _p("bolt_diameter_mm", "float", "4.0", "Center M3/M4/M5 screw bore diameter (mm)."),
            _p("flange_width_mm", "float", "10.2", "Internal T-cavity flange width (mm)."),
            _p("neck_width_mm", "float", "6.0", "Extrusion slot mouth width (6.0 mm)."),
            _p("fit", "FitClass | str", "'snug'", "P2S sliding/snug clearance class."),
        ),
        tags_en=(
            "2020",
            "v-slot",
            "vslot",
            "t-slot",
            "t-nut",
            "aluminum extrusion",
            "extrusion nut",
            "rail",
        ),
        tags_ru=(
            "профиль 2020",
            "алюминиевый профиль",
            "сухарь 2020",
            "т гайка",
            "паз 6 мм",
            "станочный профиль",
            "крепеж профиля",
        ),
        dfam_notes=(
            "45-degree shoulder transitions from internal cavity to 6 mm slot neck support-free.",
            "For high clamping load, pair with a captive steel hex/square nut or heat-set insert.",
        ),
        calibration_rules=(
            "[CAL-04] Deducts 2*clearance from flange/neck widths for smooth slide-in fit on P2S.",
        ),
        usage_snippet=(
            "from library import vslot_2020_t_nut\n"
            "result = vslot_2020_t_nut(length_mm=12.0, bolt_diameter_mm=4.0)"
        ),
    ),
    LibraryComponentSpec(
        name="vslot_2020_bracket",
        module="harness.cad_lib.rails",
        category="rails",
        kind="solid",
        summary_en=(
            "90-degree corner L-bracket for 2020 V-slot/T-slot extrusion printed flat on its "
            "side with flush gusset rib, M5 teardrop bores, and 45-deg anti-rotation slot keys."
        ),
        summary_ru=(
            "Уголок 90° для алюминиевого профиля 2020 с косынкой жёсткости, каплевидными "
            "отверстиями M5 и направляющими выступами в паз 6 мм против проворота."
        ),
        signature=(
            "vslot_2020_bracket(leg_length_mm=28.0, *, width_mm=20.0, "
            "plate_thickness_mm=4.5, gusset_thickness_mm=4.0, bolt_diameter_mm=5.0, "
            "include_slot_keys=True, material='pla_basic', fit='snug', "
            "profile=None) -> bd.Part"
        ),
        parameters=(
            _p("leg_length_mm", "float", "28.0", "Outer length of each 90-degree leg (mm)."),
            _p("width_mm", "float", "20.0", "Bracket width matching 2020 profile (mm)."),
            _p("plate_thickness_mm", "float", "4.5", "Leg flange wall thickness (mm)."),
            _p("gusset_thickness_mm", "float", "4.0", "Corner reinforcing gusset thickness (mm)."),
            _p("bolt_diameter_mm", "float", "5.0", "Mounting bolt nominal diameter (M5)."),
            _p("include_slot_keys", "bool", "True", "Add 6 mm anti-rotation slot alignment keys."),
        ),
        tags_en=(
            "2020 bracket",
            "v-slot bracket",
            "vslot",
            "t-slot",
            "corner bracket",
            "l-bracket",
            "aluminum extrusion",
            "gusset",
            "rail",
        ),
        tags_ru=(
            "уголок 2020",
            "кронштейн 2020",
            "профиль 2020",
            "угловой кронштейн",
            "алюминиевый профиль",
            "косынка",
            "крепеж профиля",
        ),
        dfam_notes=(
            "Printed on its side so continuous XY layers wrap around the 90-deg corner & gusset.",
            "Slot alignment keys include 45-deg bottom ramps for 100% support-free printing.",
        ),
        calibration_rules=(
            "[CAL-03] 45-deg slot key ramps and teardrop bolt holes stay support-free.",
            "[CAL-04] Slot keys and bolt bores use calibrated P2S snug clearance.",
        ),
        usage_snippet=(
            "from library import vslot_2020_bracket\n"
            "result = vslot_2020_bracket(leg_length_mm=28.0, include_slot_keys=True)"
        ),
    ),
    # ------------------------------------------------------------------
    # gears — py_gearworks P2S-calibrated involute gears & helpers
    # ------------------------------------------------------------------
    LibraryComponentSpec(
        name="printable_spur_gear",
        module="harness.cad_lib.gears",
        category="gears",
        kind="solid",
        summary_en=(
            "P2S-calibrated involute spur gear via py_gearworks with automatic pair backlash, "
            "optional raised hub, calibrated shaft bore, and canonical Z=0 seating."
        ),
        summary_ru=(
            "Откалиброванная под P2S прямозубая эвольвентная шестерня (py_gearworks) с "
            "автоматическим боковым зазором, опциональной ступицей и посадкой на вал."
        ),
        signature=(
            "printable_spur_gear(teeth=20, module_mm=2.0, face_width_mm=8.0, *, "
            "pressure_angle_deg=20.0, backlash_mm=None, profile_shift=0.0, "
            "bore_diameter_mm=5.0, hub_diameter_mm=None, hub_height_mm=0.0, "
            "root_fillet_coeff=0.2, enable_undercut=None, angle_deg=0.0, "
            "material='pla_basic', bore_fit='snug', profile=None) -> bd.Part"
        ),
        parameters=(
            _p("teeth", "int", "20", "Tooth count (>= 6; auto-undercut below 17 teeth)."),
            _p(
                "module_mm",
                "float",
                "2.0",
                "Gear module in mm (>= 0.5; recommend >= 1.0 on 0.4 mm).",
            ),
            _p("face_width_mm", "float", "8.0", "Gear face width / thickness in Z (mm)."),
            _p(
                "backlash_mm",
                "float | None",
                "None",
                "Total pair backlash (defaults P2S sliding).",
            ),
            _p("bore_diameter_mm", "float | None", "5.0", "Nominal shaft bore diameter (mm)."),
            _p("hub_diameter_mm", "float | None", "None", "Optional raised hub outer diameter."),
            _p("angle_deg", "float", "0.0", "Z rotation phase angle (use gear_mesh_phase_deg)."),
        ),
        tags_en=(
            "gear",
            "spur gear",
            "involute gear",
            "cog",
            "pinion",
            "gearbox",
            "drive gear",
            "py_gearworks",
        ),
        tags_ru=(
            "шестерня",
            "прямозубая шестерня",
            "зубчатое колесо",
            "эвольвентная шестерня",
            "редуктор",
            "передача",
            "привод",
        ),
        dfam_notes=(
            "Splits total pair backlash evenly across both meshing gears for zero interference.",
            "Use module_mm >= 1.0 mm on a 0.4 mm nozzle for crisp tooth profiles.",
        ),
        calibration_rules=(
            "[CAL-02] xy_hole_compensation_mm = 0.0 (shaft bore & backlash compensated in CAD).",
            "[CAL-04] Default backlash = P2S sliding clearance; bore uses snug clearance.",
        ),
        usage_snippet=(
            "from library import printable_spur_gear\n"
            "result = printable_spur_gear(teeth=18, module_mm=2.0, face_width_mm=8.0, "
            "bore_diameter_mm=5.0)"
        ),
    ),
    LibraryComponentSpec(
        name="printable_helical_gear",
        module="harness.cad_lib.gears",
        category="gears",
        kind="solid",
        summary_en=(
            "P2S-calibrated involute helical gear (normal module, |helix_angle_deg| <= 45°) "
            "for quieter smooth-meshing drives; pair with opposite-sign helix angles."
        ),
        summary_ru=(
            "Откалиброванная под P2S косозубая эвольвентная шестерня (угол наклона <= 45° "
            "без поддержек) для тихой плавной передачи; в паре используйте противоположные знаки."
        ),
        signature=(
            "printable_helical_gear(teeth=20, module_mm=2.0, face_width_mm=10.0, *, "
            "helix_angle_deg=20.0, pressure_angle_deg=20.0, backlash_mm=None, "
            "profile_shift=0.0, bore_diameter_mm=5.0, hub_diameter_mm=None, "
            "hub_height_mm=0.0, root_fillet_coeff=0.2, enable_undercut=None, "
            "angle_deg=0.0, material='pla_basic', bore_fit='snug', profile=None) -> bd.Part"
        ),
        parameters=(
            _p("teeth", "int", "20", "Tooth count (>= 6)."),
            _p("module_mm", "float", "2.0", "Normal module in mm (>= 0.5)."),
            _p("face_width_mm", "float", "10.0", "Gear face width in Z (mm)."),
            _p(
                "helix_angle_deg",
                "float",
                "20.0",
                "Helix angle in 1..45 deg (+/- for mating pair).",
            ),
            _p("bore_diameter_mm", "float | None", "5.0", "Nominal shaft bore diameter (mm)."),
            _p("angle_deg", "float", "0.0", "Meshing Z-phase angle from gear_mesh_phase_deg."),
        ),
        tags_en=(
            "helical gear",
            "gear",
            "quiet gear",
            "angled teeth",
            "involute",
            "gearbox",
            "py_gearworks",
        ),
        tags_ru=(
            "косозубая шестерня",
            "шестерня",
            "зубчатое колесо",
            "тихая передача",
            "редуктор",
            "винтовой зуб",
        ),
        dfam_notes=(
            "Helix angle is capped at 45 deg to stay self-supporting on P2S without supports.",
            (
                "Pair +beta and -beta helical gears at gear_center_distance(z1, z2, m, "
                "helix_angle_deg=beta)."
            ),
        ),
        calibration_rules=(
            "[CAL-03] |helix_angle_deg| <= 45 deg respects P2S overhang budget.",
            "[CAL-04] Transverse pair backlash derived automatically from P2S sliding clearance.",
        ),
        usage_snippet=(
            "from library import printable_helical_gear\n"
            "result = printable_helical_gear(teeth=18, module_mm=2.0, face_width_mm=10.0, "
            "helix_angle_deg=20.0)"
        ),
    ),
    LibraryComponentSpec(
        name="printable_herringbone_gear",
        module="harness.cad_lib.gears",
        category="gears",
        kind="solid",
        summary_en=(
            "P2S-calibrated double-helical herringbone gear cancelling axial thrust, "
            "support-free up to 45° helix angle with automatic pair backlash."
        ),
        summary_ru=(
            "Откалиброванная шевронная шестерня (двойная косозубая, без осевой нагрузки) "
            "с автоматическим зазором P2S и печатью без поддержек до угла 45°."
        ),
        signature=(
            "printable_herringbone_gear(teeth=20, module_mm=2.0, face_width_mm=12.0, *, "
            "helix_angle_deg=20.0, pressure_angle_deg=20.0, backlash_mm=None, "
            "profile_shift=0.0, bore_diameter_mm=5.0, hub_diameter_mm=None, "
            "hub_height_mm=0.0, root_fillet_coeff=0.2, enable_undercut=None, "
            "angle_deg=0.0, material='pla_basic', bore_fit='snug', profile=None) -> bd.Part"
        ),
        parameters=(
            _p("teeth", "int", "20", "Tooth count (>= 6)."),
            _p("module_mm", "float", "2.0", "Normal module in mm (>= 0.5)."),
            _p("face_width_mm", "float", "12.0", "Total double-helical face width in Z (mm)."),
            _p(
                "helix_angle_deg",
                "float",
                "20.0",
                "Helix angle in 1..45 deg (+/- for mating pair).",
            ),
            _p("bore_diameter_mm", "float | None", "5.0", "Nominal shaft bore diameter (mm)."),
            _p("angle_deg", "float", "0.0", "Meshing Z-phase angle from gear_mesh_phase_deg."),
        ),
        tags_en=(
            "herringbone gear",
            "double helical",
            "chevron gear",
            "gear",
            "zero axial thrust",
            "extruder gear",
            "gearbox",
        ),
        tags_ru=(
            "шевронная шестерня",
            "шеврон",
            "двойная косозубая",
            "шестерня",
            "зубчатое колесо",
            "без осевой нагрузки",
            "редуктор",
        ),
        dfam_notes=(
            "Self-centers axially with zero thrust load; ideal for planetary & extruder drives.",
            (
                "Pair opposite-sign helix_angle_deg (+20/-20) with gear_center_distance & "
                "gear_mesh_phase_deg."
            ),
        ),
        calibration_rules=(
            "[CAL-03] |helix_angle_deg| <= 45 deg prints cleanly without supports.",
            "[CAL-04] Uses calibrated P2S pair backlash and snug shaft bore.",
        ),
        usage_snippet=(
            "from library import printable_herringbone_gear\n"
            "result = printable_herringbone_gear(teeth=18, module_mm=2.0, face_width_mm=12.0, "
            "helix_angle_deg=20.0)"
        ),
    ),
    LibraryComponentSpec(
        name="gear_center_distance",
        module="harness.cad_lib.gears",
        category="gears",
        kind="helper",
        summary_en=(
            "Compute exact shaft center-to-center distance (mm) for a meshing spur, helical, "
            "or herringbone external gear pair (normal-module helical convention)."
        ),
        summary_ru=(
            "Вычисляет точное межосевое расстояние (мм) для зацепления пары прямозубых, "
            "косозубых или шевронных шестерён с учётом угла наклона и смещения профиля."
        ),
        signature=(
            "gear_center_distance(teeth_1, teeth_2, module_mm=2.0, *, helix_angle_deg=0.0, "
            "profile_shift_1=0.0, profile_shift_2=0.0, extra_clearance_mm=0.0) -> float"
        ),
        parameters=(
            _p("teeth_1", "int", None, "Tooth count of gear 1 (>= 6)."),
            _p("teeth_2", "int", None, "Tooth count of gear 2 (>= 6)."),
            _p("module_mm", "float", "2.0", "Normal module in mm (>= 0.5)."),
            _p("helix_angle_deg", "float", "0.0", "Helix angle magnitude (0 for spur, <= 45 deg)."),
            _p(
                "extra_clearance_mm",
                "float",
                "0.0",
                "Optional extra radial center clearance (mm).",
            ),
        ),
        tags_en=(
            "gear center distance",
            "shaft spacing",
            "axle distance",
            "gear pair",
            "meshing",
            "gear helper",
        ),
        tags_ru=(
            "межосевое расстояние",
            "расстояние между осями",
            "зацепление шестерен",
            "пара шестерен",
            "расчет шестерен",
        ),
        dfam_notes=(
            "Matches py_gearworks normal-module helical geometry exactly.",
            "Combine with gear_mesh_phase_deg to verify zero tooth interference in CAD assemblies.",
        ),
        calibration_rules=(
            (
                "[CAL-04] Keep extra_clearance_mm=0.0 when using default_gear_backlash_mm "
                "tooth thinning."
            ),
        ),
        usage_snippet=(
            "from library import gear_center_distance, gear_mesh_phase_deg, printable_spur_gear\n"
            "cd = gear_center_distance(12, 20, module_mm=2.0)\n"
            "g1 = printable_spur_gear(12, 2.0, 6.0)\n"
            "g2 = bd.Pos(cd, 0.0, 0.0) * printable_spur_gear(20, 2.0, 6.0, "
            "angle_deg=gear_mesh_phase_deg(12, 20))\n"
            "result = bd.Compound(children=[g1, g2])"
        ),
    ),
    LibraryComponentSpec(
        name="gear_pitch_diameter",
        module="harness.cad_lib.gears",
        category="gears",
        kind="helper",
        summary_en=(
            "Compute transverse pitch diameter (mm) for spur, helical, or herringbone gears."
        ),
        summary_ru=(
            "Вычисляет делительный диаметр (мм) прямозубой, косозубой или шевронной шестерни."
        ),
        signature=(
            "gear_pitch_diameter(teeth, module_mm=2.0, *, helix_angle_deg=0.0) -> float"
        ),
        parameters=(
            _p("teeth", "int", None, "Tooth count (>= 6)."),
            _p("module_mm", "float", "2.0", "Normal module in mm (>= 0.5)."),
            _p("helix_angle_deg", "float", "0.0", "Helix angle in degrees (0 for spur)."),
        ),
        tags_en=("pitch diameter", "gear diameter", "gear sizing", "gear helper"),
        tags_ru=("делительный диаметр", "диаметр шестерни", "размер шестерни", "расчет шестерен"),
        dfam_notes=("Tip OD is approximately pitch_diameter + 2 * module_mm.",),
        calibration_rules=("[CAL-04] Use pitch diameter to size housings and radial clearances.",),
        usage_snippet=(
            "from library import gear_pitch_diameter, printable_spur_gear\n"
            "d_p = gear_pitch_diameter(16, module_mm=2.0)\n"
            "assert abs(d_p - 32.0) < 1e-6\n"
            "result = printable_spur_gear(16, 2.0, 6.0)"
        ),
    ),
    LibraryComponentSpec(
        name="gear_mesh_phase_deg",
        module="harness.cad_lib.gears",
        category="gears",
        kind="helper",
        summary_en=(
            "Compute exact Z-rotation meshing phase angle (deg) for gear 2 placed at "
            "(+center_distance, 0, 0) to align tooth tips into mating tooth valleys."
        ),
        summary_ru=(
            "Вычисляет точный угол фазы поворота Z (в градусах) для второй шестерни на "
            "расстоянии межосевого шага, чтобы зубья входили во впадины без пересечения."
        ),
        signature=(
            "gear_mesh_phase_deg(teeth_1, teeth_2, *, gear1_angle_deg=0.0) -> float"
        ),
        parameters=(
            _p("teeth_1", "int", None, "Tooth count of gear 1 at origin."),
            _p("teeth_2", "int", None, "Tooth count of gear 2 at (+center_distance, 0, 0)."),
            _p("gear1_angle_deg", "float", "0.0", "Z rotation angle of gear 1 (deg)."),
        ),
        tags_en=("gear phase", "mesh phase", "tooth alignment", "gear assembly", "gear helper"),
        tags_ru=("фаза зацепления", "совмещение зубьев", "сборка шестерен", "расчет шестерен"),
        dfam_notes=(
            "Matches py_gearworks convention where angle=0 centers a tooth tip along +X.",
        ),
        calibration_rules=(
            "[CAL-04] Enables zero-overlap B-Rep meshing checks in CAD assemblies.",
        ),
        usage_snippet=(
            "from library import gear_center_distance, gear_mesh_phase_deg, printable_spur_gear\n"
            "phase = gear_mesh_phase_deg(14, 21)\n"
            "result = printable_spur_gear(21, 2.0, 6.0, angle_deg=phase)"
        ),
    ),
    LibraryComponentSpec(
        name="default_gear_backlash_mm",
        module="harness.cad_lib.gears",
        category="gears",
        kind="helper",
        summary_en=(
            "Return P2S-calibrated total meshing pair backlash (mm) for a filament material "
            "from workshop/printer-calibration.json."
        ),
        summary_ru=(
            "Возвращает откалиброванный под P2S суммарный боковой зазор зацепления (мм) "
            "для выбранного пластика из workshop/printer-calibration.json."
        ),
        signature=(
            "default_gear_backlash_mm(material='pla_basic', *, profile=None) -> float"
        ),
        parameters=(
            _p("material", "str | MaterialId", "'pla_basic'", "Filament material identifier."),
            _p("profile", "CalibrationProfile | None", "None", "Optional profile override."),
        ),
        tags_en=("gear backlash", "backlash", "gear clearance", "p2s calibration", "gear helper"),
        tags_ru=("боковой зазор", "люфт шестерни", "зазор зацепления", "калибровка шестерен"),
        dfam_notes=(
            (
                "Defaults to P2S sliding clearance (0.28 mm PLA Basic / 0.30 mm PETG-CF), "
                "split 50/50 per gear."
            ),
        ),
        calibration_rules=(
            "[CAL-04] Sourced directly from workshop/printer-calibration.json sliding clearance.",
        ),
        usage_snippet=(
            "from library import default_gear_backlash_mm, printable_spur_gear\n"
            "bl = default_gear_backlash_mm('pla_basic')\n"
            "assert 0.1 <= bl <= 0.6\n"
            "result = printable_spur_gear(16, 2.0, 6.0, backlash_mm=bl)"
        ),
    ),
)


class CadLibraryIndex:
    """Thread-safe in-memory SQLite FTS5 (``porter unicode61``) bilingual CAD library index."""

    def __init__(
        self, specs: tuple[LibraryComponentSpec, ...] | list[LibraryComponentSpec]
    ) -> None:
        self._lock = threading.RLock()
        self._specs_by_name: dict[str, LibraryComponentSpec] = {}
        self._conn = sqlite3.connect(":memory:", check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute(
                """
                CREATE VIRTUAL TABLE cad_library_fts USING fts5(
                    name,
                    category,
                    tags_en,
                    tags_ru,
                    summary_en,
                    summary_ru,
                    dfam_notes,
                    params_text,
                    exact_name UNINDEXED,
                    exact_category UNINDEXED,
                    tokenize = 'porter unicode61'
                )
                """
            )
            for spec in specs:
                self.add(spec)

    def add(self, spec: LibraryComponentSpec) -> None:
        """Insert or replace a component spec in the in-memory FTS5 index."""
        with self._lock:
            if spec.name in self._specs_by_name:
                self._conn.execute(
                    "DELETE FROM cad_library_fts WHERE exact_name = ?",
                    (spec.name,),
                )
            self._specs_by_name[spec.name] = spec

            params_text = " ".join(f"{p.name} {p.description}" for p in spec.parameters)
            self._conn.execute(
                """
                INSERT INTO cad_library_fts (
                    name, category, tags_en, tags_ru, summary_en, summary_ru,
                    dfam_notes, params_text, exact_name, exact_category
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    _normalize_text(spec.name),
                    _normalize_text(spec.category),
                    _normalize_text(" ".join(spec.tags_en)),
                    _normalize_text(" ".join(spec.tags_ru)),
                    _normalize_text(spec.summary_en),
                    _normalize_text(spec.summary_ru),
                    _normalize_text(" ".join(spec.dfam_notes)),
                    _normalize_text(params_text),
                    spec.name,
                    spec.category,
                ),
            )
            self._conn.commit()

    def get(self, name: str) -> LibraryComponentSpec | None:
        """Look up a component by exact or case-insensitive name."""
        with self._lock:
            if name in self._specs_by_name:
                return self._specs_by_name[name]
            needle = name.strip().lower()
            for key, spec in self._specs_by_name.items():
                if key.lower() == needle:
                    return spec
            return None

    def categories(self) -> list[str]:
        """Return sorted list of currently populated component categories."""
        with self._lock:
            return sorted({s.category for s in self._specs_by_name.values()})

    def all_specs(self, *, category: str | None = None) -> list[LibraryComponentSpec]:
        """Return all registered specs (optionally filtered by category)."""
        cat_norm = category.strip().lower() if category else None
        with self._lock:
            items = [
                s
                for s in self._specs_by_name.values()
                if cat_norm is None or s.category.lower() == cat_norm
            ]
        return sorted(items, key=lambda s: (s.category, s.name))

    def _run_fts_query(
        self,
        match_expr: str,
        *,
        category: str | None,
        limit: int,
    ) -> list[LibrarySearchHit]:
        where_clauses = ["cad_library_fts MATCH ?"]
        params: list[object] = [match_expr]
        if category:
            where_clauses.append("exact_category = ?")
            params.append(category.strip().lower())
        params.append(limit)
        sql = f"""
            SELECT
                exact_name,
                bm25(
                    cad_library_fts,
                    12.0, 5.0, 5.0, 5.0, 2.5, 2.5, 1.0, 1.0
                ) AS score
            FROM cad_library_fts
            WHERE {" AND ".join(where_clauses)}
            ORDER BY score ASC, exact_name ASC
            LIMIT ?
        """
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            hits: list[LibrarySearchHit] = []
            for row in rows:
                spec = self._specs_by_name.get(str(row["exact_name"]))
                if spec is not None:
                    hits.append(LibrarySearchHit(spec=spec, bm25_score=float(row["score"])))
        return hits

    def search(
        self,
        query: str,
        *,
        category: str | None = None,
        limit: int = 10,
    ) -> list[LibrarySearchHit]:
        """Execute bilingual RU+EN BM25 FTS5 search with AND-first, OR-fallback ranking."""
        if limit <= 0:
            return []

        cleaned = query.strip()
        if not cleaned or cleaned == "*":
            specs = self.all_specs(category=category)[:limit]
            return [LibrarySearchHit(spec=s, bm25_score=0.0) for s in specs]

        strict_q, relaxed_q = _build_fts_queries(cleaned)
        if not strict_q:
            return []

        with self._lock:
            # Exact component-name boost if query directly names a registered component
            exact_spec = self.get(cleaned)
            cat_norm = category.strip().lower() if category else None
            exact_hit: LibrarySearchHit | None = None
            if exact_spec is not None and (cat_norm is None or exact_spec.category == cat_norm):
                exact_hit = LibrarySearchHit(spec=exact_spec, bm25_score=-1000.0)

            hits = self._run_fts_query(strict_q, category=cat_norm, limit=limit)

            # Backfill with relaxed OR ranking if strict AND yielded fewer than `limit` matches
            if relaxed_q != strict_q and len(hits) < limit:
                seen = {h.spec.name for h in hits}
                or_hits = self._run_fts_query(relaxed_q, category=cat_norm, limit=limit * 2)
                for oh in or_hits:
                    if oh.spec.name not in seen:
                        # Slight penalty (+5.0) so strict AND matches always outrank partial OR hits
                        hits.append(LibrarySearchHit(spec=oh.spec, bm25_score=oh.bm25_score + 5.0))
                        seen.add(oh.spec.name)
                    if len(hits) >= limit:
                        break

            if exact_hit is not None:
                hits = [exact_hit, *(h for h in hits if h.spec.name != exact_hit.spec.name)]

            return hits[:limit]


_DEFAULT_INDEX_LOCK = threading.RLock()
_DEFAULT_INDEX: CadLibraryIndex | None = None


def _get_index() -> CadLibraryIndex:
    global _DEFAULT_INDEX
    with _DEFAULT_INDEX_LOCK:
        if _DEFAULT_INDEX is None:
            _DEFAULT_INDEX = CadLibraryIndex(_BUILTIN_SPECS)
        return _DEFAULT_INDEX


def register_component(spec: LibraryComponentSpec) -> None:
    """Register or update a component in the global CAD library catalog.

    Allows future extension modules (e.g. ``mechanics``, ``rails``, ``gears``) to
    publish searchable specs cleanly without editing ``catalog.py``.
    """
    _get_index().add(spec)


def list_cad_categories() -> list[str]:
    """Return all active CAD library categories in alphabetical order."""
    return _get_index().categories()


def list_cad_components(*, category: str | None = None) -> list[LibraryComponentSpec]:
    """Return all registered CAD library components (optionally filtered by category)."""
    return _get_index().all_specs(category=category)


def search_cad_library(
    query: str,
    *,
    category: str | None = None,
    limit: int = 10,
) -> list[LibrarySearchHit]:
    """Search the bilingual RU+EN P2S CAD component catalog via SQLite FTS5 BM25."""
    return _get_index().search(query, category=category, limit=limit)


def get_cad_component(name: str) -> LibraryComponentSpec | None:
    """Return the full :class:`LibraryComponentSpec` (signature, DfAM notes, snippet) or None."""
    return _get_index().get(name)


__all__ = [
    "RESERVED_EXTENSION_CATEGORIES",
    "CadLibraryIndex",
    "ComponentKind",
    "ComponentParameterSpec",
    "LibraryComponentSpec",
    "LibrarySearchHit",
    "get_cad_component",
    "list_cad_categories",
    "list_cad_components",
    "register_component",
    "search_cad_library",
]
