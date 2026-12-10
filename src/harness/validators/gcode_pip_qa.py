"""Deterministic layer-by-layer G-code Print-In-Place (PIP) bead air-gap verifier.

Streams ``.gcode`` or ``.gcode.3mf`` archives safely (ZIP-slip & decompressed byte caps),
tracks ``G0``/``G1`` moves plus ``G2``/``G3`` arc linearization (``I``/``J`` and ``R``),
constructs buffered extrusion bead polygons per layer, indexes distinct physical islands
with ``shapely.STRtree``, and emits:
- ``PIP_LAYER_FUSION`` (``FAIL``) when distinct PIP bodies/islands fuse or overlap at layer Z
- ``PIP_AIR_GAP_TIGHT`` (``WARN``) when minimum inter-island air gap is ``0 < gap < min_safe_gap``

Strictly opt-in (``is_pip=True``) so monolithic non-PIP parts are never falsely flagged.
"""

from __future__ import annotations

import base64
import math
import re
import zipfile
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import shapely
from shapely.geometry import LineString, Polygon
from shapely.ops import nearest_points

from harness.contracts import QAFinding, Severity
from harness.mesh.slicing import iter_polygons
from harness.mesh.threemf import is_safe_zip_member

DEFAULT_LINE_WIDTH_MM: float = 0.42
DEFAULT_MIN_SAFE_GAP_MM: float = 0.15
DEFAULT_ARC_CHORD_TOL_MM: float = 0.02
MAX_GCODE_BYTES: int = 128 * 1024 * 1024  # 128 MiB streaming safety cap
MAX_GCODE_LINE_BYTES: int = 1024 * 1024  # 1 MiB per-line cap
FUSION_GAP_TOL_MM: float = 1e-4
_MIN_STROKE_OVERLAP_AREA_MM2: float = 0.02
_CROSS_LAYER_MAX_GAP_MM: float = 1.0
_CROSS_LAYER_MIN_OVERLAP_MM2: float = 0.10

_WORD_RE = re.compile(r"([A-Za-z])([+-]?(?:\d+(?:\.\d*)?|\.\d+))")
_CONFIG_BLOCK_START_RE = re.compile(r"^;\s*CONFIG_BLOCK_START\b", re.IGNORECASE)
_CONFIG_BLOCK_END_RE = re.compile(r"^;\s*CONFIG_BLOCK_END\b", re.IGNORECASE)
_HEADER_BLOCK_START_RE = re.compile(r"^;\s*HEADER_BLOCK_START\b", re.IGNORECASE)
_HEADER_BLOCK_END_RE = re.compile(r"^;\s*HEADER_BLOCK_END\b", re.IGNORECASE)
_EXEC_BLOCK_START_RE = re.compile(r"^;\s*EXECUTABLE_BLOCK_START\b", re.IGNORECASE)
_FLUSH_START_RE = re.compile(r"^;\s*V?FLUSH_START\b", re.IGNORECASE)
_FLUSH_END_RE = re.compile(r"^;\s*V?FLUSH_END\b", re.IGNORECASE)
_WIPE_START_RE = re.compile(r"^;\s*WIPE_START\b", re.IGNORECASE)
_WIPE_END_RE = re.compile(r"^;\s*WIPE_END\b", re.IGNORECASE)
_FEATURE_RE = re.compile(r"^;\s*(?:FEATURE|TYPE)\s*:\s*(.+)$", re.IGNORECASE)
_LINE_WIDTH_RE = re.compile(
    r"^;\s*(?:LINE_WIDTH|line_width|outer_wall_line_width)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)",
    re.IGNORECASE,
)
_PRINT_OBJ_RE = re.compile(r"^;\s*printing\s+object\s+(.+)$", re.IGNORECASE)
_STOP_OBJ_RE = re.compile(r"^;\s*stop\s+printing\s+object\b", re.IGNORECASE)
_EXCL_START_RE = re.compile(r"^EXCLUDE_OBJECT_START\b.*\bNAME=([^\s;]+)", re.IGNORECASE)
_EXCL_END_RE = re.compile(r"^EXCLUDE_OBJECT_END\b", re.IGNORECASE)
_M624_RE = re.compile(r"^M624\s+([^\s;]+)", re.IGNORECASE)
_M625_RE = re.compile(r"^M625\b", re.IGNORECASE)
_IGNORED_FEATURES = frozenset(
    {
        "skirt",
        "brim",
        "prime tower",
        "wipe tower",
        "support",
        "support interface",
        "support transition",
        "custom",
    }
)
_OUTER_WALL_FEATURES = frozenset({"outer wall", "external perimeter", "overhang wall"})


@dataclass(frozen=True)
class LayerPipGapSummary:
    """Per-layer PIP island count, minimum inter-island air gap, and fusion verdict."""

    layer_index: int
    z_mm: float
    island_count: int
    min_gap_mm: float | None
    gap_location_mm: tuple[float, float] | None
    fused: bool
    tight: bool
    fusion_reason: str | None = None


@dataclass(frozen=True)
class GcodePipQAReport:
    """Structured deterministic report returned by :func:`run_gcode_pip_qa`."""

    ok: bool
    status: Literal["pass", "warn", "fail", "skipped"]
    pip_enabled: bool
    source_path: str
    gcode_entry: str | None
    layers_checked: int
    multi_island_layers: int
    arcs_linearized: int
    line_width_mm: float
    min_safe_gap_mm: float
    min_observed_gap_mm: float | None
    worst_layer_z_mm: float | None
    fused_layers: list[float] = field(default_factory=list)
    tight_layers: list[float] = field(default_factory=list)
    layer_summaries: list[LayerPipGapSummary] = field(default_factory=list)
    findings: list[QAFinding] = field(default_factory=list)


@dataclass(frozen=True)
class _ExtrusionStroke:
    coords: tuple[tuple[float, float], ...]
    line_width_mm: float
    object_id: str | None
    is_outer_wall: bool


def linearize_gcode_arc(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    clockwise: bool,
    i_off: float | None = None,
    j_off: float | None = None,
    radius: float | None = None,
    chord_tol_mm: float = DEFAULT_ARC_CHORD_TOL_MM,
) -> list[tuple[float, float]]:
    """Linearize a ``G2`` (CW) or ``G3`` (CCW) XY arc (``I``/``J`` or ``R``) into XY points."""
    if i_off is not None or j_off is not None:
        cx = x0 + (i_off or 0.0)
        cy = y0 + (j_off or 0.0)
    elif radius is not None and math.isfinite(radius) and abs(radius) > 1e-9:
        dx = x1 - x0
        dy = y1 - y0
        chord = math.hypot(dx, dy)
        if chord <= 1e-9:
            return [(x0, y0)]
        r_abs = abs(radius)
        h_sq = max(0.0, r_abs * r_abs - 0.25 * chord * chord)
        h = math.sqrt(h_sq)
        mx = 0.5 * (x0 + x1)
        my = 0.5 * (y0 + y1)
        # Left perpendicular unit vector to chord: (-dy/chord, dx/chord)
        nx = -dy / chord
        ny = dx / chord
        # Minor arc (R > 0): CCW center is left (+1), CW center is right (-1); flip for R < 0
        sign = (-1.0 if clockwise else 1.0) * (1.0 if radius > 0.0 else -1.0)
        cx = mx + sign * h * nx
        cy = my + sign * h * ny
    else:
        return [(x0, y0), (x1, y1)]

    r0 = math.hypot(x0 - cx, y0 - cy)
    r1 = math.hypot(x1 - cx, y1 - cy)
    r_eff = 0.5 * (r0 + r1)
    if r_eff <= 1e-6:
        return [(x0, y0), (x1, y1)]

    a0 = math.atan2(y0 - cy, x0 - cx)
    a1 = math.atan2(y1 - cy, x1 - cx)
    if clockwise:
        delta = a1 - a0
        if delta >= -1e-9:
            delta -= 2.0 * math.pi
    else:
        delta = a1 - a0
        if delta <= 1e-9:
            delta += 2.0 * math.pi

    cos_arg = max(-1.0, min(1.0, 1.0 - max(1e-4, chord_tol_mm) / r_eff))
    max_step_rad = min(math.radians(10.0), max(1e-3, 2.0 * math.acos(cos_arg)))
    n_segs = max(4, min(256, math.ceil(abs(delta) / max_step_rad)))

    pts: list[tuple[float, float]] = [(x0, y0)]
    for k in range(1, n_segs):
        t = k / n_segs
        ang = a0 + delta * t
        rk = r0 + (r1 - r0) * t
        pts.append((cx + rk * math.cos(ang), cy + rk * math.sin(ang)))
    pts.append((x1, y1))
    return pts


def _stream_gcode_lines(
    source_path: Path,
    *,
    plate_index: int = 1,
    max_bytes: int = MAX_GCODE_BYTES,
) -> tuple[str | None, Iterator[str]]:
    """Open a ``.gcode`` or ``.gcode.3mf`` safely with ZIP-slip and byte-size guards."""
    if not source_path.is_file():
        raise FileNotFoundError(f"G-code / 3MF file not found: {source_path}")

    is_archive = source_path.suffix.lower() == ".3mf" or zipfile.is_zipfile(source_path)
    if not is_archive:

        def _iter_plain() -> Iterator[str]:
            total = 0
            with source_path.open("rb") as fh:
                while True:
                    raw = fh.readline(MAX_GCODE_LINE_BYTES + 1)
                    if not raw:
                        break
                    if len(raw) > MAX_GCODE_LINE_BYTES:
                        raise ValueError(
                            f"G-code line exceeds {MAX_GCODE_LINE_BYTES} byte cap in {source_path}"
                        )
                    total += len(raw)
                    if total > max_bytes:
                        raise ValueError(
                            f"G-code stream exceeds {max_bytes} byte safety cap in {source_path}"
                        )
                    yield raw.decode("utf-8", errors="ignore")

        return (None, _iter_plain())

    with zipfile.ZipFile(source_path, "r") as zf:
        names = zf.namelist()
        for name in names:
            if not is_safe_zip_member(name):
                raise ValueError(f"Unsafe ZIP member path (zip-slip blocked): {name!r}")

        preferred = f"Metadata/plate_{plate_index}.gcode"
        selected: str | None = preferred if preferred in names else None
        if selected is None:
            plate_gcodes = sorted(
                n for n in names if n.startswith("Metadata/plate_") and n.endswith(".gcode")
            )
            any_gcodes = sorted(n for n in names if n.lower().endswith(".gcode"))
            candidates = plate_gcodes or any_gcodes
            if not candidates:
                raise ValueError(f"No .gcode entry found inside 3MF archive: {source_path}")
            selected = candidates[0]

        info = zf.getinfo(selected)
        if info.file_size > max_bytes:
            raise ValueError(
                f"ZIP entry {selected!r} exceeds size cap ({info.file_size} > {max_bytes} bytes)"
            )

    def _iter_zip_member(member_name: str) -> Iterator[str]:
        total = 0
        with (
            zipfile.ZipFile(source_path, "r") as zf,
            zf.open(member_name, "r") as raw_stream,
        ):
            while True:
                raw = raw_stream.readline(MAX_GCODE_LINE_BYTES + 1)
                if not raw:
                    break
                if len(raw) > MAX_GCODE_LINE_BYTES:
                    raise ValueError(
                        f"G-code line exceeds {MAX_GCODE_LINE_BYTES} byte cap in {member_name!r}"
                    )
                total += len(raw)
                if total > max_bytes:
                    raise ValueError(
                        f"ZIP entry {member_name!r} decompressed stream exceeds {max_bytes} bytes"
                    )
                yield raw.decode("utf-8", errors="ignore")

    return (selected, _iter_zip_member(selected))


def _decode_m624_object_id(token: str) -> str | None:
    """Decode Bambu ``M624 <payload>`` mask, ignoring zero/multi-bit timelapse masks."""
    cleaned = token.strip()
    if not cleaned:
        return None
    if len(cleaned) >= 8 and len(cleaned) % 4 == 0:
        try:
            raw = base64.b64decode(cleaned, validate=True)
        except Exception:
            raw = b""
        if len(raw) >= 4 and ("=" in cleaned or raw.endswith(b"\x00\x00")):
            mask = int.from_bytes(raw, "little")
            if mask.bit_count() == 1:
                return f"m624:{mask.bit_length() - 1}"
            return None
    return cleaned


def _stroke_to_polygon(
    stroke: _ExtrusionStroke,
    *,
    half_width_scale: float = 0.5,
) -> Polygon | None:
    if len(stroke.coords) < 2:
        return None
    ls = LineString(stroke.coords)
    if ls.length <= 1e-6:
        return None
    r = max(0.01, stroke.line_width_mm * half_width_scale)
    cap = "round" if half_width_scale >= 0.499 else "flat"
    poly = ls.buffer(r, cap_style=cap, join_style="round", quad_segs=6)
    polys = iter_polygons(poly)
    return polys[0] if polys else None


def _pair_midpoint(a: Polygon, b: Polygon) -> tuple[float, float]:
    p1, p2 = nearest_points(a, b)
    return (
        round(0.5 * (float(p1.x) + float(p2.x)), 3),
        round(0.5 * (float(p1.y) + float(p2.y)), 3),
    )


def _check_layer_beads(
    layer_idx: int,
    z_mm: float,
    strokes: list[_ExtrusionStroke],
    *,
    has_feature_tags: bool,
    min_safe_gap_mm: float,
    prev_narrow_pairs: list[tuple[Polygon, Polygon]],
) -> tuple[LayerPipGapSummary, list[tuple[Polygon, Polygon]]]:
    """Evaluate bead islands and inter-island gaps for one G-code Z layer using STRtree."""
    bead_polys: list[Polygon] = []
    by_object: dict[str, list[Polygon]] = {}
    outer_candidates: list[tuple[_ExtrusionStroke, Polygon]] = []

    for st in strokes:
        poly = _stroke_to_polygon(st, half_width_scale=0.5)
        if poly is None:
            continue
        bead_polys.append(poly)
        if st.object_id is not None:
            by_object.setdefault(st.object_id, []).append(poly)
        if st.is_outer_wall or not has_feature_tags:
            shrunk = _stroke_to_polygon(st, half_width_scale=0.48)
            if shrunk is not None:
                outer_candidates.append((st, shrunk))

    if not bead_polys:
        return (
            LayerPipGapSummary(
                layer_index=layer_idx,
                z_mm=z_mm,
                island_count=0,
                min_gap_mm=None,
                gap_location_mm=None,
                fused=False,
                tight=False,
            ),
            prev_narrow_pairs,
        )

    # 1. Object-labeled PIP verification (exact per-object island separation via STRtree)
    if len(by_object) >= 2:
        obj_islands: list[tuple[str, Polygon]] = []
        for obj_id, polys in sorted(by_object.items()):
            for isl in iter_polygons(shapely.unary_union(polys)):
                obj_islands.append((obj_id, isl))
        geoms = [p for _, p in obj_islands]
        tree = shapely.STRtree(geoms)
        search_r = max(min_safe_gap_mm + 0.05, 0.25)
        min_gap: float | None = None
        min_loc: tuple[float, float] | None = None
        fused = False
        fusion_reason: str | None = None

        for i, (obj_i, poly_i) in enumerate(obj_islands):
            for j in tree.query(poly_i.buffer(search_r), predicate="intersects"):
                jj = int(j)
                if jj <= i or obj_islands[jj][0] == obj_i:
                    continue
                poly_j = geoms[jj]
                dist = float(poly_i.distance(poly_j))
                if min_gap is None or dist < min_gap:
                    min_gap = dist
                    min_loc = _pair_midpoint(poly_i, poly_j)
                if dist <= FUSION_GAP_TOL_MM:
                    fused = True
                    fusion_reason = (
                        f"objects {obj_i!r} and {obj_islands[jj][0]!r} overlap at Z={z_mm:.2f} mm"
                    )
        # If all inter-object gaps exceeded search_r, compute exact minimum over all pairs
        if min_gap is None and len(obj_islands) >= 2:
            for i, (obj_i, poly_i) in enumerate(obj_islands):
                for jj in range(i + 1, len(obj_islands)):
                    if obj_islands[jj][0] == obj_i:
                        continue
                    dist = float(poly_i.distance(geoms[jj]))
                    if min_gap is None or dist < min_gap:
                        min_gap = dist
                        min_loc = _pair_midpoint(poly_i, geoms[jj])

        tight = (not fused) and (min_gap is not None) and (min_gap < min_safe_gap_mm)
        return (
            LayerPipGapSummary(
                layer_index=layer_idx,
                z_mm=z_mm,
                island_count=len(obj_islands),
                min_gap_mm=round(min_gap, 4) if min_gap is not None else None,
                gap_location_mm=min_loc,
                fused=fused,
                tight=tight,
                fusion_reason=fusion_reason,
            ),
            [],
        )

    # 2. Unlabeled / single-mesh PIP verification: build connected physical islands
    raw_islands = iter_polygons(shapely.unary_union(bead_polys))
    if has_feature_tags and outer_candidates:
        # Exclude detached interior infill/inner-wall specks lacking any outer wall
        outer_union = shapely.unary_union([p for _, p in outer_candidates])
        islands = [isl for isl in raw_islands if isl.intersects(outer_union)]
    else:
        islands = raw_islands
    fused = False
    fusion_reason = None
    fusion_loc: tuple[float, float] | None = None

    # 2a. Same-layer outer-wall / unlabelled stroke fusion check (catches single-layer fusion)
    if len(outer_candidates) >= 2:
        cand_polys = [p for _, p in outer_candidates]
        c_tree = shapely.STRtree(cand_polys)
        for i, (_st_i, poly_i) in enumerate(outer_candidates):
            for j in c_tree.query(poly_i, predicate="intersects"):
                jj = int(j)
                if jj <= i:
                    continue
                inter = poly_i.intersection(cand_polys[jj])
                if not inter.is_empty and float(inter.area) >= _MIN_STROKE_OVERLAP_AREA_MM2:
                    fused = True
                    rp = inter.representative_point()
                    fusion_loc = (round(float(rp.x), 3), round(float(rp.y), 3))
                    fusion_reason = (
                        f"extrusion beads laterally overlap ({float(inter.area):.3f} mm^2) "
                        f"at Z={z_mm:.2f} mm"
                    )
                    break
            if fused:
                break
        # Also detect exact 0.00 mm zero-gap bead tangency on tagged outer walls
        if not fused and has_feature_tags:
            full_outer = [
                p
                for st, _ in outer_candidates
                if (p := _stroke_to_polygon(st, half_width_scale=0.5)) is not None
            ]
            if len(full_outer) >= 2:
                f_tree = shapely.STRtree(full_outer)
                for i, fp_i in enumerate(full_outer):
                    for j in f_tree.query(fp_i.buffer(FUSION_GAP_TOL_MM), predicate="intersects"):
                        jj = int(j)
                        if jj <= i:
                            continue
                        inter = fp_i.intersection(full_outer[jj])
                        if not inter.is_empty and (
                            float(inter.area) >= _MIN_STROKE_OVERLAP_AREA_MM2
                            or float(inter.length) >= 0.5
                        ):
                            fused = True
                            rp = inter.representative_point()
                            fusion_loc = (round(float(rp.x), 3), round(float(rp.y), 3))
                            fusion_reason = (
                                f"outer-wall beads touch with zero air gap at Z={z_mm:.2f} mm"
                            )
                            break
                    if fused:
                        break

    # 2b. Cross-layer merge of previously separated narrow-gap PIP islands
    if not fused and prev_narrow_pairs and islands:
        for curr_isl in islands:
            for prev_a, prev_b in prev_narrow_pairs:
                if (
                    float(curr_isl.intersection(prev_a).area) >= _CROSS_LAYER_MIN_OVERLAP_MM2
                    and float(curr_isl.intersection(prev_b).area) >= _CROSS_LAYER_MIN_OVERLAP_MM2
                ):
                    fused = True
                    fusion_loc = _pair_midpoint(prev_a, prev_b)
                    fusion_reason = (
                        f"previously separated PIP islands merged into one solid at Z={z_mm:.2f} mm"
                    )
                    break
            if fused:
                break

    # 2c. STRtree pairwise inter-island air-gap measurement
    min_gap = 0.0 if fused else None
    min_loc = fusion_loc
    next_narrow_pairs: list[tuple[Polygon, Polygon]] = []
    if len(islands) >= 2:
        isl_tree = shapely.STRtree(islands)
        search_r = max(min_safe_gap_mm + 0.05, _CROSS_LAYER_MAX_GAP_MM)
        for i, poly_i in enumerate(islands):
            for j in isl_tree.query(poly_i.buffer(search_r), predicate="intersects"):
                jj = int(j)
                if jj <= i:
                    continue
                poly_j = islands[jj]
                dist = float(poly_i.distance(poly_j))
                if dist <= _CROSS_LAYER_MAX_GAP_MM:
                    next_narrow_pairs.append((poly_i, poly_j))
                if min_gap is None or dist < min_gap:
                    min_gap = dist
                    min_loc = _pair_midpoint(poly_i, poly_j)
                if dist <= FUSION_GAP_TOL_MM and not fused:
                    fused = True
                    fusion_loc = _pair_midpoint(poly_i, poly_j)
                    fusion_reason = f"zero air gap between islands at Z={z_mm:.2f} mm"
        if min_gap is None:
            for i, poly_i in enumerate(islands):
                for jj in range(i + 1, len(islands)):
                    dist = float(poly_i.distance(islands[jj]))
                    if min_gap is None or dist < min_gap:
                        min_gap = dist
                        min_loc = _pair_midpoint(poly_i, islands[jj])

    tight = (not fused) and (min_gap is not None) and (min_gap < min_safe_gap_mm)
    return (
        LayerPipGapSummary(
            layer_index=layer_idx,
            z_mm=z_mm,
            island_count=len(islands),
            min_gap_mm=round(min_gap, 4) if min_gap is not None else None,
            gap_location_mm=min_loc,
            fused=fused,
            tight=tight,
            fusion_reason=fusion_reason,
        ),
        next_narrow_pairs if next_narrow_pairs else prev_narrow_pairs,
    )


def analyze_gcode_lines(
    lines: Iterable[str],
    *,
    source_path: str = "<memory>",
    gcode_entry: str | None = None,
    is_pip: bool = False,
    line_width_mm: float | None = None,
    min_safe_gap_mm: float = DEFAULT_MIN_SAFE_GAP_MM,
    arc_chord_tol_mm: float = DEFAULT_ARC_CHORD_TOL_MM,
    max_layers: int | None = None,
) -> GcodePipQAReport:
    """Parse streamed G-code lines and run deterministic per-layer PIP bead-gap QA."""
    if not math.isfinite(min_safe_gap_mm) or min_safe_gap_mm <= 0.0:
        raise ValueError(f"min_safe_gap_mm must be positive and finite, got {min_safe_gap_mm}")
    if line_width_mm is not None and (not math.isfinite(line_width_mm) or line_width_mm <= 0.0):
        raise ValueError(f"line_width_mm must be positive and finite, got {line_width_mm}")
    if not math.isfinite(arc_chord_tol_mm) or arc_chord_tol_mm <= 0.0:
        raise ValueError(f"arc_chord_tol_mm must be positive and finite, got {arc_chord_tol_mm}")

    effective_default_width = (
        float(line_width_mm) if line_width_mm is not None else DEFAULT_LINE_WIDTH_MM
    )
    if not is_pip:
        return GcodePipQAReport(
            ok=True,
            status="skipped",
            pip_enabled=False,
            source_path=source_path,
            gcode_entry=gcode_entry,
            layers_checked=0,
            multi_island_layers=0,
            arcs_linearized=0,
            line_width_mm=round(effective_default_width, 4),
            min_safe_gap_mm=round(float(min_safe_gap_mm), 4),
            min_observed_gap_mm=None,
            worst_layer_z_mm=None,
        )

    abs_xyz = True
    abs_e = True
    cur_x = 0.0
    cur_y = 0.0
    cur_z = 0.0
    cur_e = 0.0
    cur_width = effective_default_width
    cur_feature = ""
    cur_object: str | None = None
    m624_stack: list[str | None] = []
    in_config_block = False
    in_header_block = False
    in_flush = False
    in_wipe = False
    has_feature_tags = False
    arcs_linearized = 0

    layers_strokes: dict[float, list[_ExtrusionStroke]] = {}
    layer_order: list[float] = []
    active_pts: list[tuple[float, float]] = []
    active_z: float | None = None
    active_width = cur_width
    active_obj: str | None = None
    active_outer = False

    def _flush_stroke() -> None:
        nonlocal active_pts, active_z
        if active_z is not None and len(active_pts) >= 2:
            if active_z not in layers_strokes:
                layers_strokes[active_z] = []
                layer_order.append(active_z)
            layers_strokes[active_z].append(
                _ExtrusionStroke(
                    coords=tuple(active_pts),
                    line_width_mm=active_width,
                    object_id=active_obj,
                    is_outer_wall=active_outer,
                )
            )
        active_pts = []
        active_z = None

    for raw_line in lines:
        stripped = raw_line.strip()
        if not stripped:
            continue
        if in_config_block:
            if _CONFIG_BLOCK_END_RE.match(stripped):
                in_config_block = False
            continue
        if in_header_block:
            if _HEADER_BLOCK_END_RE.match(stripped):
                in_header_block = False
            continue
        if stripped.startswith(";"):
            if _CONFIG_BLOCK_START_RE.match(stripped):
                _flush_stroke()
                in_config_block = True
                continue
            if _HEADER_BLOCK_START_RE.match(stripped):
                _flush_stroke()
                in_header_block = True
                continue
            if _EXEC_BLOCK_START_RE.match(stripped):
                _flush_stroke()
                in_flush = False
                in_wipe = False
                continue
            if _FLUSH_START_RE.match(stripped):
                _flush_stroke()
                in_flush = True
                continue
            if _FLUSH_END_RE.match(stripped):
                in_flush = False
                continue
            if _WIPE_START_RE.match(stripped):
                _flush_stroke()
                in_wipe = True
                continue
            if _WIPE_END_RE.match(stripped):
                in_wipe = False
                continue
            if m_feat := _FEATURE_RE.match(stripped):
                _flush_stroke()
                cur_feature = m_feat.group(1).strip().lower()
                has_feature_tags = True
                continue
            if line_width_mm is None and (m_lw := _LINE_WIDTH_RE.match(stripped)):
                parsed_w = float(m_lw.group(1))
                if 0.1 <= parsed_w <= 2.0:
                    cur_width = parsed_w
                continue
            if m_obj := _PRINT_OBJ_RE.match(stripped):
                _flush_stroke()
                cur_object = m_obj.group(1).strip()
                continue
            if _STOP_OBJ_RE.match(stripped):
                _flush_stroke()
                cur_object = None
                continue
            continue

        code_part = stripped.split(";", 1)[0].strip()
        if not code_part:
            continue
        if m_excl := _EXCL_START_RE.match(code_part):
            _flush_stroke()
            cur_object = m_excl.group(1).strip()
            continue
        if _EXCL_END_RE.match(code_part):
            _flush_stroke()
            cur_object = None
            continue
        if m_624 := _M624_RE.match(code_part):
            m624_stack.append(cur_object)
            decoded_obj = _decode_m624_object_id(m_624.group(1))
            if decoded_obj is not None and decoded_obj != cur_object:
                _flush_stroke()
                cur_object = decoded_obj
            continue
        if _M625_RE.match(code_part):
            prev_obj = m624_stack.pop() if m624_stack else None
            if prev_obj != cur_object:
                _flush_stroke()
                cur_object = prev_obj
            continue

        words = _WORD_RE.findall(code_part)
        if not words:
            continue
        cmd = f"{words[0][0].upper()}{int(float(words[0][1]))}"
        params = {k.upper(): float(v) for k, v in words[1:]}

        if cmd == "G90":
            abs_xyz = True
            continue
        if cmd == "G91":
            abs_xyz = False
            continue
        if cmd == "M82":
            abs_e = True
            continue
        if cmd == "M83":
            abs_e = False
            continue
        if cmd == "G92":
            if "X" in params or "Y" in params or "Z" in params:
                _flush_stroke()
            if "X" in params:
                cur_x = params["X"]
            if "Y" in params:
                cur_y = params["Y"]
            if "Z" in params:
                cur_z = params["Z"]
            if "E" in params:
                cur_e = params["E"]
            continue
        if cmd not in {"G0", "G1", "G2", "G3"}:
            continue

        nx = (params["X"] if abs_xyz else cur_x + params["X"]) if "X" in params else cur_x
        ny = (params["Y"] if abs_xyz else cur_y + params["Y"]) if "Y" in params else cur_y
        nz = (params["Z"] if abs_xyz else cur_z + params["Z"]) if "Z" in params else cur_z

        if "E" in params:
            e_val = params["E"]
            de = (e_val - cur_e) if abs_e else e_val
            cur_e = e_val if abs_e else cur_e + e_val
        else:
            de = 0.0

        is_arc = cmd in {"G2", "G3"}
        extruding = (
            cmd != "G0"
            and de > 1e-6
            and not in_flush
            and not in_wipe
            and cur_feature not in _IGNORED_FEATURES
            and (is_arc or math.hypot(nx - cur_x, ny - cur_y) > 1e-6)
        )

        if not extruding:
            _flush_stroke()
            cur_x, cur_y, cur_z = nx, ny, nz
            continue

        if is_arc:
            seg_pts = linearize_gcode_arc(
                cur_x,
                cur_y,
                nx,
                ny,
                clockwise=(cmd == "G2"),
                i_off=params.get("I"),
                j_off=params.get("J"),
                radius=params.get("R"),
                chord_tol_mm=arc_chord_tol_mm,
            )
            arcs_linearized += 1
        else:
            seg_pts = [(cur_x, cur_y), (nx, ny)]

        z_key = round(nz, 3)
        is_outer = cur_feature in _OUTER_WALL_FEATURES
        if (
            active_z != z_key
            or active_obj != cur_object
            or active_outer != is_outer
            or abs(active_width - cur_width) > 1e-4
        ):
            _flush_stroke()
            active_z = z_key
            active_width = cur_width
            active_obj = cur_object
            active_outer = is_outer
            active_pts = list(seg_pts)
        else:
            active_pts.extend(seg_pts[1:])

        cur_x, cur_y, cur_z = nx, ny, nz

    _flush_stroke()

    if max_layers is not None and max_layers > 0:
        layer_order = layer_order[:max_layers]

    summaries: list[LayerPipGapSummary] = []
    fused_layers: list[float] = []
    tight_layers: list[float] = []
    prev_narrow_pairs: list[tuple[Polygon, Polygon]] = []
    min_observed: float | None = None
    worst_z: float | None = None
    worst_loc: tuple[float, float] | None = None
    first_fusion_reason: str | None = None
    first_fusion_z: float | None = None
    first_fusion_loc: tuple[float, float] | None = None

    for idx, z_key in enumerate(layer_order):
        summary, prev_narrow_pairs = _check_layer_beads(
            idx,
            z_key,
            layers_strokes[z_key],
            has_feature_tags=has_feature_tags,
            min_safe_gap_mm=min_safe_gap_mm,
            prev_narrow_pairs=prev_narrow_pairs,
        )
        summaries.append(summary)
        if summary.fused:
            fused_layers.append(z_key)
            if first_fusion_z is None:
                first_fusion_z = z_key
                first_fusion_loc = summary.gap_location_mm
                first_fusion_reason = summary.fusion_reason
        elif summary.tight:
            tight_layers.append(z_key)

        if summary.min_gap_mm is not None and (
            min_observed is None or summary.min_gap_mm < min_observed
        ):
            min_observed = summary.min_gap_mm
            worst_z = z_key
            worst_loc = summary.gap_location_mm

    findings: list[QAFinding] = []
    if fused_layers:
        fz = first_fusion_z if first_fusion_z is not None else fused_layers[0]
        loc3 = (first_fusion_loc[0], first_fusion_loc[1], fz) if first_fusion_loc else None
        findings.append(
            QAFinding(
                code="PIP_LAYER_FUSION",
                severity=Severity.FAIL,
                message=(
                    f"Print-in-place bead fusion detected across {len(fused_layers)} layer(s), "
                    f"first at Z={fz:.2f} mm ({first_fusion_reason or 'zero inter-island gap'})."
                ),
                location_cad_mm=loc3,
                metric_value=0.0,
                threshold_value=round(float(min_safe_gap_mm), 4),
                suggestion=(
                    f"Increase print-in-place CAD air gap or reduce line width so sliced beads "
                    f"maintain >= {min_safe_gap_mm:.2f} mm clearance on every layer."
                ),
            )
        )
    elif tight_layers and min_observed is not None:
        tz = worst_z if worst_z is not None else tight_layers[0]
        loc3 = (worst_loc[0], worst_loc[1], tz) if worst_loc else None
        findings.append(
            QAFinding(
                code="PIP_AIR_GAP_TIGHT",
                severity=Severity.WARN,
                message=(
                    f"Tight print-in-place air gap {min_observed:.3f} mm (< {min_safe_gap_mm:.2f} "
                    f"mm safe threshold) on {len(tight_layers)} layer(s), tightest at Z={tz:.2f} "
                    "mm."
                ),
                location_cad_mm=loc3,
                metric_value=round(min_observed, 4),
                threshold_value=round(float(min_safe_gap_mm), 4),
                suggestion=(
                    f"Widen print-in-place CAD clearance so sliced inter-bead gap is >= "
                    f"{min_safe_gap_mm:.2f} mm (e.g. >= 0.25-0.30 mm nominal on P2S 0.4 mm nozzle)."
                ),
            )
        )

    status: Literal["pass", "warn", "fail"]
    if fused_layers:
        status = "fail"
        ok = False
    elif tight_layers:
        status = "warn"
        ok = True
    else:
        status = "pass"
        ok = True

    return GcodePipQAReport(
        ok=ok,
        status=status,
        pip_enabled=True,
        source_path=source_path,
        gcode_entry=gcode_entry,
        layers_checked=len(summaries),
        multi_island_layers=sum(1 for s in summaries if s.island_count >= 2),
        arcs_linearized=arcs_linearized,
        line_width_mm=round(cur_width, 4),
        min_safe_gap_mm=round(float(min_safe_gap_mm), 4),
        min_observed_gap_mm=round(min_observed, 4) if min_observed is not None else None,
        worst_layer_z_mm=round(worst_z, 3) if worst_z is not None else None,
        fused_layers=fused_layers,
        tight_layers=tight_layers,
        layer_summaries=summaries,
        findings=findings,
    )


def run_gcode_pip_qa(
    path: Path | str,
    *,
    is_pip: bool = False,
    line_width_mm: float | None = None,
    min_safe_gap_mm: float = DEFAULT_MIN_SAFE_GAP_MM,
    plate_index: int = 1,
    arc_chord_tol_mm: float = DEFAULT_ARC_CHORD_TOL_MM,
    max_bytes: int = MAX_GCODE_BYTES,
    max_layers: int | None = None,
) -> GcodePipQAReport:
    """Run deterministic layer-by-layer G-code PIP air-gap QA on ``.gcode`` or ``.gcode.3mf``."""
    src = Path(path)
    if not is_pip:
        return analyze_gcode_lines(
            (),
            source_path=str(src),
            gcode_entry=None,
            is_pip=False,
            line_width_mm=line_width_mm,
            min_safe_gap_mm=min_safe_gap_mm,
            arc_chord_tol_mm=arc_chord_tol_mm,
            max_layers=max_layers,
        )

    gcode_entry, line_iter = _stream_gcode_lines(
        src, plate_index=plate_index, max_bytes=max_bytes
    )
    return analyze_gcode_lines(
        line_iter,
        source_path=str(src),
        gcode_entry=gcode_entry,
        is_pip=True,
        line_width_mm=line_width_mm,
        min_safe_gap_mm=min_safe_gap_mm,
        arc_chord_tol_mm=arc_chord_tol_mm,
        max_layers=max_layers,
    )


__all__ = [
    "DEFAULT_ARC_CHORD_TOL_MM",
    "DEFAULT_LINE_WIDTH_MM",
    "DEFAULT_MIN_SAFE_GAP_MM",
    "FUSION_GAP_TOL_MM",
    "MAX_GCODE_BYTES",
    "MAX_GCODE_LINE_BYTES",
    "GcodePipQAReport",
    "LayerPipGapSummary",
    "analyze_gcode_lines",
    "linearize_gcode_arc",
    "run_gcode_pip_qa",
]
