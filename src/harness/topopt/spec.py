"""Strict Pydantic v2 schemas, P2S material coupling, and 6-DOF RBM validator for TopOpt.

Strictly zero heavy imports: stdlib + ``pydantic`` + ``harness.config`` +
``harness.contracts`` + ``harness.cad_lib.profiles`` ONLY (zero ``numpy``,
``scipy``, ``pyamg``, ``mcubes``, ``PIL``, ``trimesh``, ``manifold3d``,
``OCP``, or ``build123d``).
"""

from __future__ import annotations

import importlib.util
import json
import math
import struct
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Final, Literal

from pydantic import Field, PrivateAttr, field_validator, model_validator

from harness.cad_lib.profiles import (
    get_material_calibration,
    load_calibration_profile,
    normalize_material_id,
)
from harness.config import BUILD_VOLUME_MM
from harness.contracts import CalibrationProfile, HarnessModel, MaterialId, Vec3

BuildDirection = Literal["+Z", "-Z", "+X", "-X", "+Y", "-Y"]

BUILD_DIRECTIONS: Final[tuple[BuildDirection, ...]] = ("+Z", "-Z", "+X", "-X", "+Y", "-Y")
MAX_ACTIVE_VOXELS: Final[int] = 65_000
MAX_TOTAL_GRID_VOXELS: Final[int] = 150_000
AUTO_FIT_OVERSHOOT_RATIO: Final[float] = 0.15
PASSIVE_SOLID_WARN_THRESHOLD: Final[float] = 0.30
MIN_MEMBER_SIZE_FLOOR_MM: Final[float] = 2.0

_RBM_MODE_NAMES: Final[tuple[str, ...]] = (
    "translation_x",
    "translation_y",
    "translation_z",
    "rotation_x",
    "rotation_y",
    "rotation_z",
)

MESH_REGION_EXTENSIONS: Final[frozenset[str]] = frozenset(
    {".stl", ".3mf", ".obj", ".glb", ".gltf", ".step", ".stp"}
)

# FDM orthotropic elastic constants (MPa) calibrated for Bambu Lab P2S filaments
_ORTHOTROPIC_PRESETS: Final[dict[str, tuple[float, float, float, float, float]]] = {
    # (E_xy_mpa, E_z_mpa, nu_xy, nu_xz, G_xz_mpa)
    str(MaterialId.PLA_BASIC): (3200.0, 2400.0, 0.35, 0.35, 950.0),
    str(MaterialId.PLA_PLUS): (3400.0, 2550.0, 0.35, 0.35, 1000.0),
    str(MaterialId.PETG_CF): (5500.0, 2200.0, 0.35, 0.38, 900.0),
}


class TopOptDependencyError(ImportError):
    """Raised when optional topology optimization dependencies (``pyamg``/``mcubes``) are absent."""

    def __init__(self, missing: Sequence[str] | str, message: str | None = None) -> None:
        missing_list = [missing] if isinstance(missing, str) else [str(m) for m in missing]
        self.missing: tuple[str, ...] = tuple(missing_list)
        if message is None:
            joined = ", ".join(self.missing) if self.missing else "topopt extras"
            message = (
                f"Missing optional topology optimization dependency ({joined}). "
                "Install the optional extra with: uv sync --extra topopt"
            )
        super().__init__(message)


def check_topopt_dependencies(
    required: Sequence[str] = ("pyamg", "mcubes"),
) -> None:
    """Verify optional TopOpt modules exist without importing them (zero cold-import leakage)."""
    missing = [name for name in required if importlib.util.find_spec(name) is None]
    if missing:
        raise TopOptDependencyError(missing)


def _assert_finite_vec3(v: Vec3, label: str) -> Vec3:
    if not all(math.isfinite(float(c)) for c in v):
        raise ValueError(f"{label} must contain finite coordinates, got {v!r}")
    return (float(v[0]), float(v[1]), float(v[2]))


class MaterialElasticity(HarnessModel):
    """Transversely isotropic FDM elasticity & P2S printability thresholds."""

    material_id: str = Field(min_length=1)
    e_xy_mpa: float = Field(gt=0.0)
    e_z_mpa: float = Field(gt=0.0)
    ez_over_exy: float = Field(gt=0.0, le=1.5)
    nu_xy: float = Field(gt=0.0, lt=0.49)
    nu_xz: float = Field(gt=0.0, lt=0.49)
    g_xz_mpa: float = Field(gt=0.0)
    overhang_safe_deg: float = Field(gt=5.0, lt=85.0)
    overhang_warn_max_deg: float = Field(gt=5.0, lt=89.0)
    min_wall_target_mm: float = Field(gt=0.0)
    min_member_size_floor_mm: float = Field(default=MIN_MEMBER_SIZE_FLOOR_MM, ge=2.0)


def get_material_elasticity(
    material: str | MaterialId = MaterialId.PLA_BASIC,
    *,
    profile: CalibrationProfile | None = None,
) -> MaterialElasticity:
    """Return orthotropic FDM elasticity and P2S calibration thresholds for ``material``."""
    cal = profile or load_calibration_profile()
    mat_id = normalize_material_id(material)
    mat_cal = get_material_calibration(mat_id, profile=cal)
    preset = _ORTHOTROPIC_PRESETS.get(mat_id) or _ORTHOTROPIC_PRESETS[str(MaterialId.PLA_BASIC)]
    e_xy, e_z, nu_xy, nu_xz, g_xz = preset
    return MaterialElasticity(
        material_id=mat_id,
        e_xy_mpa=e_xy,
        e_z_mpa=e_z,
        ez_over_exy=round(e_z / e_xy, 6),
        nu_xy=nu_xy,
        nu_xz=nu_xz,
        g_xz_mpa=g_xz,
        overhang_safe_deg=mat_cal.overhang_safe_deg,
        overhang_warn_max_deg=mat_cal.overhang_warn_max_deg,
        min_wall_target_mm=mat_cal.min_wall_target_mm,
        min_member_size_floor_mm=max(MIN_MEMBER_SIZE_FLOOR_MM, mat_cal.min_wall_target_mm),
    )


class BoxRegion(HarnessModel):
    """Axis-aligned box region in CAD Z-up millimeters (supports planar faces with min == max)."""

    kind: Literal["box"] = "box"
    min_mm: Vec3
    max_mm: Vec3

    @model_validator(mode="after")
    def _validate_bounds(self) -> BoxRegion:
        self.min_mm = _assert_finite_vec3(self.min_mm, "BoxRegion.min_mm")
        self.max_mm = _assert_finite_vec3(self.max_mm, "BoxRegion.max_mm")
        for axis_name, lo, hi in zip(("X", "Y", "Z"), self.min_mm, self.max_mm, strict=True):
            if lo > hi:
                raise ValueError(
                    f"BoxRegion.min_mm[{axis_name}] ({lo}) must be <= max_mm[{axis_name}] ({hi})"
                )
        return self

    def bounds_mm(self) -> tuple[Vec3, Vec3]:
        """Return ``(min_mm, max_mm)`` axis-aligned bounding box."""
        return (self.min_mm, self.max_mm)

    def contains_point(self, x: float, y: float, z: float, *, tol: float = 1e-6) -> bool:
        """Return True iff ``(x, y, z)`` lies inside or within ``tol`` of the box."""
        return (
            self.min_mm[0] - tol <= x <= self.max_mm[0] + tol
            and self.min_mm[1] - tol <= y <= self.max_mm[1] + tol
            and self.min_mm[2] - tol <= z <= self.max_mm[2] + tol
        )


class CylinderRegion(HarnessModel):
    """Axis-aligned right circular cylinder centered at ``center_mm`` along ``axis``."""

    kind: Literal["cylinder"] = "cylinder"
    center_mm: Vec3
    axis: Literal["x", "y", "z"] = "z"
    radius_mm: float = Field(gt=0.0, allow_inf_nan=False)
    height_mm: float = Field(gt=0.0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _validate_center(self) -> CylinderRegion:
        self.center_mm = _assert_finite_vec3(self.center_mm, "CylinderRegion.center_mm")
        return self

    def bounds_mm(self) -> tuple[Vec3, Vec3]:
        """Return ``(min_mm, max_mm)`` enclosing AABB."""
        cx, cy, cz = self.center_mm
        r = self.radius_mm
        h2 = 0.5 * self.height_mm
        if self.axis == "x":
            return ((cx - h2, cy - r, cz - r), (cx + h2, cy + r, cz + r))
        if self.axis == "y":
            return ((cx - r, cy - h2, cz - r), (cx + r, cy + h2, cz + r))
        return ((cx - r, cy - r, cz - h2), (cx + r, cy + r, cz + h2))

    def contains_point(self, x: float, y: float, z: float, *, tol: float = 1e-6) -> bool:
        """Return True iff ``(x, y, z)`` lies inside or within ``tol`` of the cylinder."""
        dx = x - self.center_mm[0]
        dy = y - self.center_mm[1]
        dz = z - self.center_mm[2]
        h2 = 0.5 * self.height_mm + tol
        r_lim = self.radius_mm + tol
        if self.axis == "x":
            return abs(dx) <= h2 and (dy * dy + dz * dz) <= r_lim * r_lim
        if self.axis == "y":
            return abs(dy) <= h2 and (dx * dx + dz * dz) <= r_lim * r_lim
        return abs(dz) <= h2 and (dx * dx + dy * dy) <= r_lim * r_lim


def _subsample_points(points: list[Vec3], max_samples: int = 64) -> list[Vec3]:
    """Deterministically subsample up to ``max_samples`` spread points (pure Python)."""
    n = len(points)
    if n <= max_samples:
        return list(points)
    step = n / float(max_samples)
    return [points[min(n - 1, int(i * step))] for i in range(max_samples)]


def _bounds_from_points(points: Sequence[Vec3]) -> tuple[Vec3, Vec3]:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    zs = [p[2] for p in points]
    return ((min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs)))


def _probe_stl_pure_python(path: Path) -> tuple[Vec3, Vec3, list[Vec3]]:
    raw = path.read_bytes()
    pts: list[Vec3] = []
    is_binary = False
    if len(raw) >= 84:
        tri_count = struct.unpack_from("<I", raw, 80)[0]
        if tri_count > 0 and len(raw) == 84 + 50 * tri_count:
            is_binary = True
            stride = max(1, (tri_count * 3) // 256)
            min_x = min_y = min_z = math.inf
            max_x = max_y = max_z = -math.inf
            idx = 0
            for x0, y0, z0, x1, y1, z1, x2, y2, z2 in struct.iter_unpack("<12x9f2x", raw[84:]):
                for x, y, z in ((x0, y0, z0), (x1, y1, z1), (x2, y2, z2)):
                    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                        raise ValueError(f"STL mesh contains non-finite vertex coordinates: {path}")
                    min_x = min(min_x, x)
                    min_y = min(min_y, y)
                    min_z = min(min_z, z)
                    max_x = max(max_x, x)
                    max_y = max(max_y, y)
                    max_z = max(max_z, z)
                    if idx % stride == 0:
                        pts.append((float(x), float(y), float(z)))
                    idx += 1
            if not math.isfinite(min_x):
                raise ValueError(f"Binary STL contains zero triangles: {path}")
            return ((min_x, min_y, min_z), (max_x, max_y, max_z), _subsample_points(pts))

    if not is_binary:
        text = raw.decode("utf-8", errors="ignore")
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.lower().startswith("vertex "):
                parts = stripped.split()
                if len(parts) >= 4:
                    pt = (float(parts[1]), float(parts[2]), float(parts[3]))
                    if not all(math.isfinite(c) for c in pt):
                        raise ValueError(f"ASCII STL contains non-finite vertex: {path}")
                    pts.append(pt)
    if not pts:
        raise ValueError(f"STL file contains no valid vertices: {path}")
    lo, hi = _bounds_from_points(pts)
    return (lo, hi, _subsample_points(pts))


def _probe_3mf_pure_python(path: Path) -> tuple[Vec3, Vec3, list[Vec3]]:
    unit_scales: dict[str, float] = {
        "micron": 0.001,
        "millimeter": 1.0,
        "centimeter": 10.0,
        "inch": 25.4,
        "foot": 304.8,
        "meter": 1000.0,
    }

    def _parse_3mf_transform(attr: str | None) -> tuple[float, ...] | None:
        if not attr:
            return None
        vals = [float(tok) for tok in attr.strip().split()]
        if len(vals) != 12 or not all(math.isfinite(v) for v in vals):
            return None
        return tuple(vals)

    def _apply_3mf_transform(pt: Vec3, mat: tuple[float, ...] | None) -> Vec3:
        if mat is None:
            return pt
        x, y, z = pt
        return (
            x * mat[0] + y * mat[3] + z * mat[6] + mat[9],
            x * mat[1] + y * mat[4] + z * mat[7] + mat[10],
            x * mat[2] + y * mat[5] + z * mat[8] + mat[11],
        )

    with zipfile.ZipFile(path, "r") as zf:
        model_name = next(
            (name for name in zf.namelist() if name.lower().endswith(".model")),
            None,
        )
        if model_name is None:
            raise ValueError(f"3MF archive missing .model payload: {path}")
        root = ET.fromstring(zf.read(model_name))

    scale = unit_scales.get((root.attrib.get("unit") or "millimeter").lower(), 1.0)
    obj_verts: dict[str, list[Vec3]] = {}
    for elem in root.iter():
        if elem.tag.endswith("}object") or elem.tag == "object":
            oid = elem.attrib.get("id")
            if not oid:
                continue
            verts: list[Vec3] = []
            for v_el in elem.iter():
                if v_el.tag.endswith("}vertex") or v_el.tag == "vertex":
                    x = float(v_el.attrib["x"])
                    y = float(v_el.attrib["y"])
                    z = float(v_el.attrib["z"])
                    verts.append((x, y, z))
            if verts:
                obj_verts[oid] = verts

    pts: list[Vec3] = []
    for elem in root.iter():
        if elem.tag.endswith("}item") or elem.tag == "item":
            oid = elem.attrib.get("objectid")
            if oid and oid in obj_verts:
                mat = _parse_3mf_transform(elem.attrib.get("transform"))
                for v in obj_verts[oid]:
                    tv = _apply_3mf_transform(v, mat)
                    pts.append((tv[0] * scale, tv[1] * scale, tv[2] * scale))
    if not pts:
        for verts in obj_verts.values():
            for v in verts:
                pts.append((v[0] * scale, v[1] * scale, v[2] * scale))
    if not pts:
        raise ValueError(f"3MF file contains no mesh vertices: {path}")
    lo, hi = _bounds_from_points(pts)
    return (lo, hi, _subsample_points(pts))


def _probe_obj_pure_python(path: Path) -> tuple[Vec3, Vec3, list[Vec3]]:
    pts: list[Vec3] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("v "):
            parts = line.split()
            if len(parts) >= 4:
                pts.append((float(parts[1]), float(parts[2]), float(parts[3])))
    if not pts:
        raise ValueError(f"OBJ file contains no valid vertices: {path}")
    lo, hi = _bounds_from_points(pts)
    return (lo, hi, _subsample_points(pts))


def _probe_gltf_pure_python(path: Path) -> tuple[Vec3, Vec3, list[Vec3]]:
    if path.suffix.lower() == ".glb":
        raw = path.read_bytes()
        if len(raw) < 20 or raw[:4] != b"glTF":
            raise ValueError(f"Invalid GLB header: {path}")
        chunk_len, chunk_type = struct.unpack_from("<II", raw, 12)
        if chunk_type != 0x4E4F534A or 20 + chunk_len > len(raw):
            raise ValueError(f"Missing JSON chunk in GLB: {path}")
        doc = json.loads(raw[20 : 20 + chunk_len].decode("utf-8"))
    else:
        doc = json.loads(path.read_text(encoding="utf-8"))

    accessors = doc.get("accessors", [])
    pos_mins: list[Vec3] = []
    pos_maxs: list[Vec3] = []
    for mesh_obj in doc.get("meshes", []):
        for prim in mesh_obj.get("primitives", []):
            pos_idx = prim.get("attributes", {}).get("POSITION")
            if pos_idx is None or not (0 <= pos_idx < len(accessors)):
                continue
            acc = accessors[pos_idx]
            a_min = acc.get("min")
            a_max = acc.get("max")
            if (
                isinstance(a_min, list)
                and isinstance(a_max, list)
                and len(a_min) >= 3
                and len(a_max) >= 3
            ):
                # glTF Y-up meters -> CAD Z-up mm: (X, -Z, Y) * 1000
                cad_lo = (
                    float(a_min[0]) * 1000.0,
                    -float(a_max[2]) * 1000.0,
                    float(a_min[1]) * 1000.0,
                )
                cad_hi = (
                    float(a_max[0]) * 1000.0,
                    -float(a_min[2]) * 1000.0,
                    float(a_max[1]) * 1000.0,
                )
                pos_mins.append(cad_lo)
                pos_maxs.append(cad_hi)
    if not pos_mins:
        raise ValueError(f"glTF/GLB file has no POSITION accessor bounds: {path}")
    lo = (
        min(p[0] for p in pos_mins),
        min(p[1] for p in pos_mins),
        min(p[2] for p in pos_mins),
    )
    hi = (
        max(p[0] for p in pos_maxs),
        max(p[1] for p in pos_maxs),
        max(p[2] for p in pos_maxs),
    )
    return (lo, hi, [])


def _probe_step_geometry(path: Path) -> tuple[Vec3, Vec3, list[Vec3]]:
    """Compute exact B-Rep AABB & sample vertices for a STEP/STP solid (lazy OCCT import)."""
    import build123d as bd

    shape = bd.import_step(str(path))
    bb = shape.bounding_box()
    lo = (float(bb.min.X), float(bb.min.Y), float(bb.min.Z))
    hi = (float(bb.max.X), float(bb.max.Y), float(bb.max.Z))
    if not all(math.isfinite(c) for c in (*lo, *hi)):
        raise ValueError(f"STEP file produced non-finite bounding box: {path}")
    raw_verts, _raw_tris = shape.tessellate(0.5)
    pts = [(float(v.X), float(v.Y), float(v.Z)) for v in raw_verts]
    return (lo, hi, _subsample_points(pts))


def _probe_mesh_geometry_pure_python(path: Path) -> tuple[Vec3, Vec3, list[Vec3]]:
    """Probe AABB & representative vertices for STL/3MF/OBJ/GLB/GLTF (pure Python) or STEP."""
    if not path.is_file():
        raise ValueError(f"MeshRegion file not found: {path}")
    ext = path.suffix.lower()
    if ext == ".stl":
        return _probe_stl_pure_python(path)
    if ext == ".3mf":
        return _probe_3mf_pure_python(path)
    if ext == ".obj":
        return _probe_obj_pure_python(path)
    if ext in {".glb", ".gltf"}:
        return _probe_gltf_pure_python(path)
    if ext in {".step", ".stp"}:
        return _probe_step_geometry(path)
    raise ValueError(
        f"Unsupported MeshRegion extension {ext!r}; supported: {sorted(MESH_REGION_EXTENSIONS)}"
    )


class MeshRegion(HarnessModel):
    """CAD/mesh-backed volumetric region (STL, 3MF, OBJ, GLB, GLTF, or STEP) in CAD Z-up mm."""

    kind: Literal["mesh"] = "mesh"
    mesh_path: str = Field(min_length=1)
    bounds_min_mm: Vec3 | None = None
    bounds_max_mm: Vec3 | None = None
    dilation_mm: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)

    _probed_bounds_mm: tuple[Vec3, Vec3] | None = PrivateAttr(default=None)
    _probed_samples_mm: list[Vec3] = PrivateAttr(default_factory=list)

    @model_validator(mode="after")
    def _validate_mesh_region(self) -> MeshRegion:
        ext = Path(self.mesh_path).suffix.lower()
        if ext not in MESH_REGION_EXTENSIONS:
            raise ValueError(
                f"MeshRegion.mesh_path {self.mesh_path!r} must have extension in "
                f"{sorted(MESH_REGION_EXTENSIONS)}"
            )
        if (self.bounds_min_mm is None) != (self.bounds_max_mm is None):
            raise ValueError(
                "MeshRegion must specify both bounds_min_mm and bounds_max_mm or omit both"
            )
        if self.bounds_min_mm is not None and self.bounds_max_mm is not None:
            self.bounds_min_mm = _assert_finite_vec3(
                self.bounds_min_mm, "MeshRegion.bounds_min_mm"
            )
            self.bounds_max_mm = _assert_finite_vec3(
                self.bounds_max_mm, "MeshRegion.bounds_max_mm"
            )
            for axis_name, lo, hi in zip(
                ("X", "Y", "Z"), self.bounds_min_mm, self.bounds_max_mm, strict=True
            ):
                if lo > hi:
                    raise ValueError(
                        f"MeshRegion.bounds_min_mm[{axis_name}] ({lo}) must be <= "
                        f"bounds_max_mm[{axis_name}] ({hi})"
                    )
            self._probed_bounds_mm = (self.bounds_min_mm, self.bounds_max_mm)
            p = Path(self.mesh_path)
            if p.is_file():
                try:
                    _, _, samples = _probe_mesh_geometry_pure_python(p)
                    self._probed_samples_mm = samples
                except ValueError:
                    self._probed_samples_mm = []
        else:
            lo_b, hi_b, samples = _probe_mesh_geometry_pure_python(Path(self.mesh_path))
            self._probed_bounds_mm = (lo_b, hi_b)
            self._probed_samples_mm = samples
        return self

    def bounds_mm(self) -> tuple[Vec3, Vec3]:
        """Return ``(min_mm, max_mm)`` enclosing AABB expanded by ``dilation_mm``."""
        if self._probed_bounds_mm is None:
            lo_b, hi_b, samples = _probe_mesh_geometry_pure_python(Path(self.mesh_path))
            self._probed_bounds_mm = (lo_b, hi_b)
            self._probed_samples_mm = samples
        lo, hi = self._probed_bounds_mm
        d = float(self.dilation_mm)
        if d > 0.0:
            return (
                (lo[0] - d, lo[1] - d, lo[2] - d),
                (hi[0] + d, hi[1] + d, hi[2] + d),
            )
        return (lo, hi)

    def sample_points_mm(self) -> list[Vec3]:
        """Return representative surface/vertex sample points (pure Python)."""
        return list(self._probed_samples_mm)

    def contains_point(self, x: float, y: float, z: float, *, tol: float = 1e-6) -> bool:
        """Pure-Python conservative AABB containment test (exact mesh voxelization in solver)."""
        lo, hi = self.bounds_mm()
        return (
            lo[0] - tol <= x <= hi[0] + tol
            and lo[1] - tol <= y <= hi[1] + tol
            and lo[2] - tol <= z <= hi[2] + tol
        )


RegionSpec = Annotated[BoxRegion | CylinderRegion | MeshRegion, Field(discriminator="kind")]


class NamedRegion(HarnessModel):
    """Named passive keep-in (``passive_solid``) or keep-out (``passive_void``) region."""

    name: str = Field(min_length=1)
    region: RegionSpec


class FixedRegion(HarnessModel):
    """Named Dirichlet displacement boundary condition constraining ``(ux, uy, uz)`` axes."""

    name: str = Field(min_length=1)
    region: RegionSpec
    axes: tuple[bool, bool, bool] = (True, True, True)

    @model_validator(mode="before")
    @classmethod
    def _coerce_fix_axis_aliases(cls, data: object) -> object:
        """Accept ``fix_x``/``fix_y``/``fix_z`` boolean aliases and map cleanly to ``axes``."""
        if not isinstance(data, dict):
            return data
        alias_keys = ("fix_x", "fix_y", "fix_z")
        if not any(k in data for k in alias_keys):
            return data
        out = dict(data)
        if "axes" in out:
            raw_axes = out["axes"]
            if not isinstance(raw_axes, (list, tuple)) or len(raw_axes) != 3:
                return out
            explicit = tuple(bool(a) for a in raw_axes)
            alias_vals: list[bool] = []
            for idx, key in enumerate(alias_keys):
                if key in out:
                    val = out.pop(key)
                    if not isinstance(val, bool):
                        raise ValueError(f"FixedRegion.{key} must be a boolean, got {val!r}")
                    alias_vals.append(val)
                else:
                    alias_vals.append(explicit[idx])
            if tuple(alias_vals) != explicit:
                raise ValueError(
                    "FixedRegion cannot specify conflicting 'axes' and 'fix_x/fix_y/fix_z'"
                )
            return out

        vals: list[bool] = []
        for key in alias_keys:
            if key in out:
                raw_val = out.pop(key)
                if not isinstance(raw_val, bool):
                    raise ValueError(f"FixedRegion.{key} must be a boolean, got {raw_val!r}")
                vals.append(raw_val)
            else:
                vals.append(False)
        out["axes"] = (vals[0], vals[1], vals[2])
        return out

    @model_validator(mode="after")
    def _validate_at_least_one_axis(self) -> FixedRegion:
        if not any(self.axes):
            raise ValueError(
                f"FixedRegion {self.name!r} must constrain at least one translational axis"
            )
        return self


class LoadCase(HarnessModel):
    """Named static force load case applied over a region in Newtons."""

    name: str = Field(min_length=1)
    region: RegionSpec
    force_n: Vec3
    weight: float = Field(default=1.0, gt=0.0, allow_inf_nan=False)
    is_perturbation: bool = False

    @model_validator(mode="after")
    def _validate_nonzero_force(self) -> LoadCase:
        fx, fy, fz = _assert_finite_vec3(self.force_n, f"LoadCase[{self.name}].force_n")
        self.force_n = (fx, fy, fz)
        mag = math.sqrt(fx * fx + fy * fy + fz * fz)
        if mag <= 1e-9:
            raise ValueError(
                f"LoadCase {self.name!r} force_n must be non-zero, got {self.force_n!r}"
            )
        return self


# ---------------------------------------------------------------------------
# Pure-Python 6-DOF rigid-body constraint rank validator (zero NumPy)
# ---------------------------------------------------------------------------
def _region_intersects_domain(
    region: RegionSpec,
    origin_mm: Vec3,
    domain_mm: Vec3,
    *,
    tol: float = 1e-6,
) -> bool:
    rmin, rmax = region.bounds_mm()
    for a in range(3):
        d_lo = origin_mm[a]
        d_hi = origin_mm[a] + domain_mm[a]
        if rmax[a] < d_lo - tol or rmin[a] > d_hi + tol:
            return False
    return True


def _sample_region_points_in_domain(
    region: RegionSpec,
    origin_mm: Vec3,
    domain_mm: Vec3,
    *,
    tol: float = 1e-6,
) -> list[Vec3]:
    """Return representative boundary/interior sample points of ``region`` clipped to domain."""
    d_lo = origin_mm
    d_hi = (
        origin_mm[0] + domain_mm[0],
        origin_mm[1] + domain_mm[1],
        origin_mm[2] + domain_mm[2],
    )
    pts: list[Vec3] = []
    if isinstance(region, BoxRegion):
        xs_lo = max(region.min_mm[0], d_lo[0])
        xs_hi = min(region.max_mm[0], d_hi[0])
        ys_lo = max(region.min_mm[1], d_lo[1])
        ys_hi = min(region.max_mm[1], d_hi[1])
        zs_lo = max(region.min_mm[2], d_lo[2])
        zs_hi = min(region.max_mm[2], d_hi[2])
        if xs_lo > xs_hi + tol or ys_lo > ys_hi + tol or zs_lo > zs_hi + tol:
            return []
        xs = [xs_lo] if abs(xs_hi - xs_lo) <= tol else [xs_lo, xs_hi]
        ys = [ys_lo] if abs(ys_hi - ys_lo) <= tol else [ys_lo, ys_hi]
        zs = [zs_lo] if abs(zs_hi - zs_lo) <= tol else [zs_lo, zs_hi]
        for x in xs:
            for y in ys:
                for z in zs:
                    pts.append((x, y, z))
        return pts

    if isinstance(region, MeshRegion):
        samples = region.sample_points_mm()
        in_dom = [
            pt
            for pt in samples
            if (
                d_lo[0] - tol <= pt[0] <= d_hi[0] + tol
                and d_lo[1] - tol <= pt[1] <= d_hi[1] + tol
                and d_lo[2] - tol <= pt[2] <= d_hi[2] + tol
            )
        ]
        if len(in_dom) >= 3:
            return in_dom
        r_lo, r_hi = region.bounds_mm()
        xs_lo = max(r_lo[0], d_lo[0])
        xs_hi = min(r_hi[0], d_hi[0])
        ys_lo = max(r_lo[1], d_lo[1])
        ys_hi = min(r_hi[1], d_hi[1])
        zs_lo = max(r_lo[2], d_lo[2])
        zs_hi = min(r_hi[2], d_hi[2])
        if xs_lo > xs_hi + tol or ys_lo > ys_hi + tol or zs_lo > zs_hi + tol:
            return []
        xs = [xs_lo] if abs(xs_hi - xs_lo) <= tol else [xs_lo, xs_hi]
        ys = [ys_lo] if abs(ys_hi - ys_lo) <= tol else [ys_lo, ys_hi]
        zs = [zs_lo] if abs(zs_hi - zs_lo) <= tol else [zs_lo, zs_hi]
        for x in xs:
            for y in ys:
                for z in zs:
                    pts.append((x, y, z))
        return pts

    # CylinderRegion
    cx, cy, cz = region.center_mm
    r = region.radius_mm
    h2 = 0.5 * region.height_mm
    axis_idx = {"x": 0, "y": 1, "z": 2}[region.axis]
    ax_lo = max(region.center_mm[axis_idx] - h2, d_lo[axis_idx])
    ax_hi = min(region.center_mm[axis_idx] + h2, d_hi[axis_idx])
    if ax_lo > ax_hi + tol:
        return []
    ax_vals = [ax_lo] if abs(ax_hi - ax_lo) <= tol else [ax_lo, 0.5 * (ax_lo + ax_hi), ax_hi]
    radial_offsets: list[tuple[float, float]] = [(0.0, 0.0)]
    for k in range(16):
        ang = 2.0 * math.pi * k / 16.0
        radial_offsets.append((r * math.cos(ang), r * math.sin(ang)))
        radial_offsets.append((0.5 * r * math.cos(ang), 0.5 * r * math.sin(ang)))

    for av in ax_vals:
        for u, v in radial_offsets:
            if region.axis == "x":
                px, py, pz = av, cy + u, cz + v
            elif region.axis == "y":
                px, py, pz = cx + u, av, cz + v
            else:
                px, py, pz = cx + u, cy + v, av
            if (
                d_lo[0] - tol <= px <= d_hi[0] + tol
                and d_lo[1] - tol <= py <= d_hi[1] + tol
                and d_lo[2] - tol <= pz <= d_hi[2] + tol
            ):
                pts.append((px, py, pz))
    return pts


def _jacobi_symmetric_eigen_6x6(
    matrix: list[list[float]],
    *,
    max_sweeps: int = 80,
) -> tuple[list[float], list[list[float]]]:
    """Compute exact eigenvalues & eigenvectors of a 6x6 symmetric matrix in pure Python."""
    n = 6
    a = [row[:] for row in matrix]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]

    for _ in range(max_sweeps):
        max_val = 0.0
        p = 0
        q = 1
        for i in range(n):
            for j in range(i + 1, n):
                val = abs(a[i][j])
                if val > max_val:
                    max_val = val
                    p, q = i, j
        if max_val <= 1e-14:
            break

        app = a[p][p]
        aqq = a[q][q]
        apq = a[p][q]
        tau = (aqq - app) / (2.0 * apq)
        t = (
            1.0 / (tau + math.sqrt(1.0 + tau * tau))
            if tau >= 0.0
            else -1.0 / (-tau + math.sqrt(1.0 + tau * tau))
        )
        c = 1.0 / math.sqrt(1.0 + t * t)
        s = t * c

        a[p][p] = app - t * apq
        a[q][q] = aqq + t * apq
        a[p][q] = 0.0
        a[q][p] = 0.0
        for k in range(n):
            if k in (p, q):
                continue
            akp = a[k][p]
            akq = a[k][q]
            a[k][p] = c * akp - s * akq
            a[p][k] = a[k][p]
            a[k][q] = s * akp + c * akq
            a[q][k] = a[k][q]
        for k in range(n):
            vkp = v[k][p]
            vkq = v[k][q]
            v[k][p] = c * vkp - s * vkq
            v[k][q] = s * vkp + c * vkq

    eigvals = [a[i][i] for i in range(n)]
    # Return eigenvectors as list of columns
    eigvecs = [[v[row][col] for row in range(n)] for col in range(n)]
    return eigvals, eigvecs


def validate_rigid_body_constraints(
    fixed_regions: Sequence[FixedRegion],
    origin_mm: Vec3,
    domain_mm: Vec3,
    *,
    rel_tol: float = 1e-8,
) -> tuple[int, list[str]]:
    """Compute exact rank of fixed DOF constraints against the 6 3D rigid-body modes.

    Returns ``(rank, unconstrained_modes)``. A statically determinate or over-constrained
    3D structure requires ``rank == 6`` (3 translations + 3 infinitesimal rotations).
    """
    if not fixed_regions:
        return (0, list(_RBM_MODE_NAMES))

    sampled_entries: list[tuple[Vec3, tuple[bool, bool, bool]]] = []
    for fr in fixed_regions:
        pts = _sample_region_points_in_domain(fr.region, origin_mm, domain_mm)
        if not pts:
            raise ValueError(
                f"FixedRegion {fr.name!r} does not intersect design domain "
                f"origin={origin_mm}, size={domain_mm}"
            )
        for pt in pts:
            sampled_entries.append((pt, fr.axes))

    # Center coordinates at constrained-point centroid so translation/rotation modes decouple
    inv_n = 1.0 / len(sampled_entries)
    cx = sum(pt[0] for pt, _ in sampled_entries) * inv_n
    cy = sum(pt[1] for pt, _ in sampled_entries) * inv_n
    cz = sum(pt[2] for pt, _ in sampled_entries) * inv_n
    char_len = max(domain_mm[0], domain_mm[1], domain_mm[2], 1.0)

    # Assemble 6x6 symmetric Gram matrix G = A^T A across all constrained scalar DOFs
    gram: list[list[float]] = [[0.0] * 6 for _ in range(6)]
    for (px, py, pz), (fix_x, fix_y, fix_z) in sampled_entries:
        rx = (px - cx) / char_len
        ry = (py - cy) / char_len
        rz = (pz - cz) / char_len
        rows: list[tuple[float, float, float, float, float, float]] = []
        if fix_x:
            rows.append((1.0, 0.0, 0.0, 0.0, rz, -ry))
        if fix_y:
            rows.append((0.0, 1.0, 0.0, -rz, 0.0, rx))
        if fix_z:
            rows.append((0.0, 0.0, 1.0, ry, -rx, 0.0))
        for row in rows:
            for i in range(6):
                ri = row[i]
                if ri == 0.0:
                    continue
                for j in range(i, 6):
                    rj = row[j]
                    if rj != 0.0:
                        gram[i][j] += ri * rj
    for i in range(6):
        for j in range(i):
            gram[i][j] = gram[j][i]

    eigvals, eigvecs = _jacobi_symmetric_eigen_6x6(gram)
    max_eig = max(eigvals) if eigvals else 0.0
    threshold = max(rel_tol * max_eig, 1e-10)

    rank = 0
    unconstrained: list[str] = []
    for lam, vec in zip(eigvals, eigvecs, strict=True):
        if lam > threshold:
            rank += 1
        else:
            # Identify dominant RBM components in this nullspace mode
            dominant = [
                _RBM_MODE_NAMES[idx]
                for idx, coeff in enumerate(vec)
                if abs(coeff) >= 0.25
            ]
            if not dominant:
                best_idx = max(range(6), key=lambda idx: abs(vec[idx]))
                dominant = [_RBM_MODE_NAMES[best_idx]]
            label = "+".join(dominant) if len(dominant) > 1 else dominant[0]
            if label not in unconstrained:
                unconstrained.append(label)
    return (rank, unconstrained)


# ---------------------------------------------------------------------------
# Voxel Grid & TopOpt Specification / Report Contracts
# ---------------------------------------------------------------------------
class VoxelGrid(HarnessModel):
    """Structured H8 voxel discretization with exact P2S overhang aspect ratio."""

    nx: int = Field(ge=2)
    ny: int = Field(ge=2)
    nz: int = Field(ge=2)
    dx_mm: float = Field(gt=0.0)
    dy_mm: float = Field(gt=0.0)
    dz_mm: float = Field(gt=0.0)
    origin_mm: Vec3 = (0.0, 0.0, 0.0)
    grid_extent_mm: Vec3
    active_voxels: int = Field(ge=8)
    total_grid_voxels: int = Field(default=0, ge=0)
    passive_void_voxels: int = Field(default=0, ge=0)
    passive_solid_voxels: int = Field(default=0, ge=0)
    active_non_void_voxels: int = Field(default=0, ge=0)
    free_design_voxels: int = Field(default=0, ge=0)
    passive_solid_fraction: float = Field(default=0.0, ge=0.0, le=1.0)
    free_design_fraction: float = Field(default=1.0, ge=0.0, le=1.0)
    requested_voxel_size_mm: float | None = None
    auto_fitted_voxel_size_mm: float | None = None
    warnings: list[str] = Field(default_factory=list)
    node_count: int = Field(ge=27)
    dof_count: int = Field(ge=81)
    build_direction: BuildDirection = "+Z"
    overhang_filter: bool = True
    overhang_safe_deg: float = Field(gt=5.0, lt=85.0)
    aspect_ratio_build_over_trans: float = Field(gt=0.0)

    @model_validator(mode="after")
    def _backfill_voxel_counts(self) -> VoxelGrid:
        total = self.nx * self.ny * self.nz
        if self.total_grid_voxels == 0:
            self.total_grid_voxels = total
        if self.active_non_void_voxels == 0 and self.passive_void_voxels < total:
            self.active_non_void_voxels = max(0, total - self.passive_void_voxels)
        if self.free_design_voxels == 0 and self.passive_solid_voxels < self.active_non_void_voxels:
            self.free_design_voxels = max(
                0, self.active_non_void_voxels - self.passive_solid_voxels
            )
        return self


class TopOptSpec(HarnessModel):
    """Validated specification for FDM-aware 3D topology optimization (``topopt_spec.json``)."""

    domain_mm: Vec3
    origin_mm: Vec3 = (0.0, 0.0, 0.0)
    voxel_size_mm: float = Field(default=2.0, gt=0.0, allow_inf_nan=False)
    max_voxels: int = Field(default=MAX_ACTIVE_VOXELS, ge=8, le=MAX_ACTIVE_VOXELS)
    max_total_grid_voxels: int = Field(
        default=MAX_TOTAL_GRID_VOXELS, ge=8, le=MAX_TOTAL_GRID_VOXELS
    )
    auto_fit_voxel_size: bool = True
    material_id: MaterialId = MaterialId.PLA_BASIC
    min_member_size_mm: float = Field(
        default=2.4, ge=MIN_MEMBER_SIZE_FLOOR_MM, allow_inf_nan=False
    )
    volume_fraction: float = Field(default=0.35, ge=0.20, le=0.60, allow_inf_nan=False)
    overhang_filter: bool = True
    build_direction: BuildDirection = "+Z"
    fixed_regions: list[FixedRegion] = Field(min_length=1)
    load_cases: list[LoadCase] = Field(min_length=1)
    inject_secondary_perturbations: bool = True
    perturbation_ratio: float = Field(default=0.15, ge=0.0, le=0.50, allow_inf_nan=False)
    passive_solid: list[NamedRegion] = Field(default_factory=list)
    passive_void: list[NamedRegion] = Field(default_factory=list)
    max_iterations: int = Field(default=60, ge=1, le=300)
    beta_schedule: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
    penalization: float = Field(default=3.0, ge=1.0, le=6.0, allow_inf_nan=False)
    cg_rtol_start: float = Field(default=1e-4, gt=0.0, le=1e-2, allow_inf_nan=False)
    cg_rtol_end: float = Field(default=1e-5, gt=0.0, le=1e-3, allow_inf_nan=False)
    amg_rebuild_interval: int = Field(default=2, ge=1, le=50)
    amg_max_cg_iters_before_rebuild: int = Field(default=45, ge=5, le=500)
    convergence_tol: float = Field(default=1e-3, gt=0.0, le=0.1, allow_inf_nan=False)
    move_limit: float = Field(default=0.2, gt=0.01, le=0.5, allow_inf_nan=False)
    iso_level: float = Field(default=0.5, gt=0.1, lt=0.9, allow_inf_nan=False)
    base_trim_mm: float = Field(default=0.0, ge=0.0, le=5.0, allow_inf_nan=False)
    taubin_iterations: int = Field(default=0, ge=0, le=30)
    smooth_interface_transition_mm: float = Field(
        default=0.0, ge=0.0, le=10.0, allow_inf_nan=False
    )
    symmetry_x: bool = False
    symmetry_y: bool = False

    @field_validator("material_id", mode="before")
    @classmethod
    def _coerce_material_id(cls, value: object) -> MaterialId:
        if isinstance(value, MaterialId):
            return value
        norm = normalize_material_id(str(value))
        return MaterialId(norm)

    @model_validator(mode="after")
    def _validate_domain_physics_and_rbms(self) -> TopOptSpec:
        self.domain_mm = _assert_finite_vec3(self.domain_mm, "domain_mm")
        self.origin_mm = _assert_finite_vec3(self.origin_mm, "origin_mm")

        for axis_name, span, limit in zip(
            ("X", "Y", "Z"), self.domain_mm, BUILD_VOLUME_MM, strict=True
        ):
            if span <= 0.0:
                raise ValueError(f"domain_mm[{axis_name}] must be positive, got {span}")
            if span > limit + 1e-6:
                raise ValueError(
                    f"domain_mm[{axis_name}] ({span:.2f} mm) exceeds P2S build volume "
                    f"limit ({limit:.1f} mm)"
                )

        if self.cg_rtol_end > self.cg_rtol_start:
            raise ValueError(
                f"cg_rtol_end ({self.cg_rtol_end}) must be <= cg_rtol_start ({self.cg_rtol_start})"
            )

        if not self.beta_schedule:
            raise ValueError("beta_schedule must be non-empty")
        for idx, b in enumerate(self.beta_schedule):
            if not math.isfinite(b) or b < 1.0:
                raise ValueError(f"beta_schedule[{idx}] must be finite and >= 1.0, got {b}")
            if idx > 0 and b < self.beta_schedule[idx - 1]:
                raise ValueError("beta_schedule must be non-decreasing")

        # Validate material calibration & rib-thickness floor
        mat_el = get_material_elasticity(self.material_id)
        if self.min_member_size_mm < mat_el.min_member_size_floor_mm - 1e-9:
            raise ValueError(
                f"min_member_size_mm ({self.min_member_size_mm:.2f} mm) must be >= "
                f"{mat_el.min_member_size_floor_mm:.2f} mm for {self.material_id.value}"
            )

        # Validate load cases intersect design domain
        for lc in self.load_cases:
            if not _region_intersects_domain(lc.region, self.origin_mm, self.domain_mm):
                raise ValueError(
                    f"LoadCase {lc.name!r} region does not intersect design domain "
                    f"origin={self.origin_mm}, size={self.domain_mm}"
                )

        # Validate active voxel cap
        _ = compute_voxel_grid(self)

        # Strict 6-DOF rigid-body constraint rank validator
        rank, unconstrained = validate_rigid_body_constraints(
            self.fixed_regions, self.origin_mm, self.domain_mm
        )
        if rank < 6:
            raise ValueError(
                f"Under-constrained fixed_regions: rigid-body constraint rank is {rank}/6. "
                f"Unconstrained rigid-body mode(s): {', '.join(unconstrained)}. "
                "Add non-collinear fixed supports or constrain additional axes so all 6 "
                "rigid-body modes (3 translations + 3 rotations) are eliminated."
            )
        return self


def symmetry_voxel_divisor(spec: TopOptSpec, nx: int, ny: int) -> int:
    """Return geometric FEM voxel divisor (1, 2, or 4) eligible for true half/quarter symmetry."""
    build_axis = spec.build_direction[1]
    divisor = 1
    if (
        spec.symmetry_x
        and nx >= 4
        and nx % 2 == 0
        and (not spec.overhang_filter or build_axis != "X")
    ):
        divisor *= 2
    if (
        spec.symmetry_y
        and ny >= 4
        and ny % 2 == 0
        and (not spec.overhang_filter or build_axis != "Y")
    ):
        divisor *= 2
    return divisor


def _axis_voxel_index_range(
    lo_val: float,
    hi_val: float,
    origin_val: float,
    pitch: float,
    count: int,
    tol: float,
) -> tuple[int, int]:
    """Return inclusive ``[i0, i1]`` voxel indices whose centers lie in ``[lo-tol, hi+tol]``."""
    i0 = max(0, math.floor((lo_val - tol - origin_val) / pitch - 0.5))
    while i0 < count and (origin_val + (i0 + 0.5) * pitch) < (lo_val - tol):
        i0 += 1
    i1 = min(count - 1, math.ceil((hi_val + tol - origin_val) / pitch - 0.5))
    while i1 >= 0 and (origin_val + (i1 + 0.5) * pitch) > (hi_val + tol):
        i1 -= 1
    return (i0, i1)


def _mark_region_voxels_pure_python(
    buf: bytearray,
    mark_val: int,
    region: RegionSpec,
    *,
    origin_mm: Vec3,
    domain_mm: Vec3,
    nx: int,
    ny: int,
    nz: int,
    dx: float,
    dy: float,
    dz: float,
    allow_mesh_aabb: bool,
) -> int:
    """Fast pure-Python voxel-center rasterizer (zero NumPy) mirroring solver region matching."""
    if isinstance(region, MeshRegion) and not allow_mesh_aabb:
        return 0

    ox, oy, oz = origin_mm
    nyz = ny * nz
    gaps = (
        max(0.0, float(domain_mm[0]) - nx * dx),
        max(0.0, float(domain_mm[1]) - ny * dy),
        max(0.0, float(domain_mm[2]) - nz * dz),
    )
    tol_stages: tuple[tuple[float, float, float], ...] = (
        (1e-6, 1e-6, 1e-6),
        (0.5 * dx + 1e-6, 0.5 * dy + 1e-6, 0.5 * dz + 1e-6),
        (0.5 * dx + 1e-6 + gaps[0], 0.5 * dy + 1e-6 + gaps[1], 0.5 * dz + 1e-6 + gaps[2]),
    )
    lo, hi = region.bounds_mm()

    for tx, ty, tz in tol_stages:
        if isinstance(region, (BoxRegion, MeshRegion)):
            i0, i1 = _axis_voxel_index_range(lo[0], hi[0], ox, dx, nx, tx)
            j0, j1 = _axis_voxel_index_range(lo[1], hi[1], oy, dy, ny, ty)
            k0, k1 = _axis_voxel_index_range(lo[2], hi[2], oz, dz, nz, tz)
            if i0 > i1 or j0 > j1 or k0 > k1:
                continue
            row_len = k1 - k0 + 1
            fill_bytes = bytes([mark_val]) * row_len
            for ix in range(i0, i1 + 1):
                base_x = ix * nyz
                for iy in range(j0, j1 + 1):
                    start = base_x + iy * nz + k0
                    buf[start : start + row_len] = fill_bytes
            return (i1 - i0 + 1) * (j1 - j0 + 1) * row_len

        # CylinderRegion
        cx, cy, cz = region.center_mm
        h2 = 0.5 * region.height_mm
        r = region.radius_mm
        if region.axis == "x":
            r_tol = max(ty, tz)
            i0, i1 = _axis_voxel_index_range(cx - h2, cx + h2, ox, dx, nx, tx)
            j0, j1 = _axis_voxel_index_range(cy - r, cy + r, oy, dy, ny, r_tol)
            k0, k1 = _axis_voxel_index_range(cz - r, cz + r, oz, dz, nz, r_tol)
        elif region.axis == "y":
            r_tol = max(tx, tz)
            i0, i1 = _axis_voxel_index_range(cx - r, cx + r, ox, dx, nx, r_tol)
            j0, j1 = _axis_voxel_index_range(cy - h2, cy + h2, oy, dy, ny, ty)
            k0, k1 = _axis_voxel_index_range(cz - r, cz + r, oz, dz, nz, r_tol)
        else:
            r_tol = max(tx, ty)
            i0, i1 = _axis_voxel_index_range(cx - r, cx + r, ox, dx, nx, r_tol)
            j0, j1 = _axis_voxel_index_range(cy - r, cy + r, oy, dy, ny, r_tol)
            k0, k1 = _axis_voxel_index_range(cz - h2, cz + h2, oz, dz, nz, tz)
        if i0 > i1 or j0 > j1 or k0 > k1:
            continue

        r_sq = (r + r_tol) * (r + r_tol)
        matched = 0
        if region.axis == "x":
            for ix in range(i0, i1 + 1):
                base_x = ix * nyz
                for iy in range(j0, j1 + 1):
                    dy_c = (oy + (iy + 0.5) * dy) - cy
                    dy_sq = dy_c * dy_c
                    if dy_sq > r_sq:
                        continue
                    base_xy = base_x + iy * nz
                    for iz in range(k0, k1 + 1):
                        dz_c = (oz + (iz + 0.5) * dz) - cz
                        if dy_sq + dz_c * dz_c <= r_sq:
                            buf[base_xy + iz] = mark_val
                            matched += 1
        elif region.axis == "y":
            for ix in range(i0, i1 + 1):
                dx_c = (ox + (ix + 0.5) * dx) - cx
                dx_sq = dx_c * dx_c
                if dx_sq > r_sq:
                    continue
                base_x = ix * nyz
                for iy in range(j0, j1 + 1):
                    base_xy = base_x + iy * nz
                    for iz in range(k0, k1 + 1):
                        dz_c = (oz + (iz + 0.5) * dz) - cz
                        if dx_sq + dz_c * dz_c <= r_sq:
                            buf[base_xy + iz] = mark_val
                            matched += 1
        else:
            row_len = k1 - k0 + 1
            fill_bytes = bytes([mark_val]) * row_len
            for ix in range(i0, i1 + 1):
                dx_c = (ox + (ix + 0.5) * dx) - cx
                dx_sq = dx_c * dx_c
                if dx_sq > r_sq:
                    continue
                base_x = ix * nyz
                for iy in range(j0, j1 + 1):
                    dy_c = (oy + (iy + 0.5) * dy) - cy
                    if dx_sq + dy_c * dy_c <= r_sq:
                        start = base_x + iy * nz + k0
                        buf[start : start + row_len] = fill_bytes
                        matched += row_len
        if matched > 0:
            return matched

    return 0


def _count_passive_voxels_pure_python(
    spec: TopOptSpec,
    *,
    nx: int,
    ny: int,
    nz: int,
    dx: float,
    dy: float,
    dz: float,
) -> tuple[int, int]:
    """Return ``(passive_void_voxels, passive_solid_voxels)`` in pure Python (zero NumPy)."""
    if not spec.passive_void and not spec.passive_solid:
        return (0, 0)
    total = nx * ny * nz
    # Guard memory before allocating bytearray on absurdly huge grids
    if total > MAX_TOTAL_GRID_VOXELS * 4:
        return (0, 0)
    buf = bytearray(total)
    for ps in spec.passive_solid:
        _mark_region_voxels_pure_python(
            buf,
            1,
            ps.region,
            origin_mm=spec.origin_mm,
            domain_mm=spec.domain_mm,
            nx=nx,
            ny=ny,
            nz=nz,
            dx=dx,
            dy=dy,
            dz=dz,
            allow_mesh_aabb=True,
        )
    for pv in spec.passive_void:
        # MeshRegion voids are kept conservative (0) here and subtracted exactly in solver.py
        _mark_region_voxels_pure_python(
            buf,
            2,
            pv.region,
            origin_mm=spec.origin_mm,
            domain_mm=spec.domain_mm,
            nx=nx,
            ny=ny,
            nz=nz,
            dx=dx,
            dy=dy,
            dz=dz,
            allow_mesh_aabb=False,
        )
    void_count = buf.count(2)
    solid_count = buf.count(1)
    return (void_count, solid_count)


def _grid_candidate_metrics(
    spec: TopOptSpec,
    d_trans: float,
    aspect: float,
) -> tuple[int, int, int, float, float, float, int, int, int, int, int]:
    """Evaluate grid counts, passive void/solid counts, and symmetry-reduced active count."""
    d_build = d_trans * aspect
    build_axis = spec.build_direction[1]
    if build_axis == "Z":
        dx, dy, dz = d_trans, d_trans, d_build
    elif build_axis == "X":
        dx, dy, dz = d_build, d_trans, d_trans
    else:
        dx, dy, dz = d_trans, d_build, d_trans

    lx, ly, lz = spec.domain_mm
    nx = max(2, round(lx / dx))
    ny = max(2, round(ly / dy))
    nz = max(2, round(lz / dz))

    nx = min(nx, max(2, math.floor(BUILD_VOLUME_MM[0] / dx)))
    ny = min(ny, max(2, math.floor(BUILD_VOLUME_MM[1] / dy)))
    nz = min(nz, max(2, math.floor(BUILD_VOLUME_MM[2] / dz)))

    total_voxels = nx * ny * nz
    void_count, solid_count = _count_passive_voxels_pure_python(
        spec, nx=nx, ny=ny, nz=nz, dx=dx, dy=dy, dz=dz
    )
    active_non_void = max(0, total_voxels - void_count)
    sym_div = symmetry_voxel_divisor(spec, nx, ny)
    eff_active_non_void = active_non_void // sym_div if sym_div > 1 else active_non_void
    return (
        nx,
        ny,
        nz,
        dx,
        dy,
        dz,
        total_voxels,
        void_count,
        solid_count,
        active_non_void,
        eff_active_non_void,
    )


def compute_voxel_grid(
    spec: TopOptSpec,
    profile: CalibrationProfile | None = None,
) -> VoxelGrid:
    """Compute exact H8 voxel pitch and grid dimensions with P2S overhang aspect ratio.

    Enforces ``spec.max_voxels`` against **active non-void voxels** (after subtracting
    ``passive_void`` and applying eligible half/quarter symmetry) plus a memory guard
    ``spec.max_total_grid_voxels``. When ``spec.auto_fit_voxel_size=True``, small overshoots
    (``<= 15%``) automatically bump ``voxel_size_mm`` with a clear warning instead of failing.
    """
    mat_el = get_material_elasticity(spec.material_id, profile=profile)
    d_trans_req = float(spec.voxel_size_mm)
    aspect = (
        1.0 / math.tan(math.radians(mat_el.overhang_safe_deg)) if spec.overhang_filter else 1.0
    )

    (
        nx,
        ny,
        nz,
        dx,
        dy,
        dz,
        total_voxels,
        void_count,
        solid_count,
        active_non_void,
        eff_active_non_void,
    ) = _grid_candidate_metrics(spec, d_trans_req, aspect)

    grid_warnings: list[str] = []
    auto_fitted_mm: float | None = None

    over_active = eff_active_non_void > spec.max_voxels
    over_total = total_voxels > spec.max_total_grid_voxels

    if over_active or over_total:
        ratio_active = eff_active_non_void / float(spec.max_voxels) if over_active else 1.0
        ratio_total = total_voxels / float(spec.max_total_grid_voxels) if over_total else 1.0
        max_ratio = max(ratio_active, ratio_total)
        overshoot = max_ratio - 1.0

        fitted = False
        if spec.auto_fit_voxel_size and overshoot <= AUTO_FIT_OVERSHOOT_RATIO + 1e-9:
            d_cand = d_trans_req * (max_ratio ** (1.0 / 3.0)) * 1.005
            for _ in range(30):
                cand = _grid_candidate_metrics(spec, d_cand, aspect)
                c_nx, c_ny, _c_nz = cand[0], cand[1], cand[2]
                c_total, c_eff = cand[6], cand[10]
                if c_eff <= spec.max_voxels and c_total <= spec.max_total_grid_voxels:
                    (
                        nx,
                        ny,
                        nz,
                        dx,
                        dy,
                        dz,
                        total_voxels,
                        void_count,
                        solid_count,
                        active_non_void,
                        eff_active_non_void,
                    ) = cand
                    auto_fitted_mm = round(d_cand, 4)
                    fitted = True
                    break
                # If symmetry parity dropped because rounding made nx or ny odd, nudge cleanly
                if spec.symmetry_x and c_nx % 2 == 1 and c_nx > 4:
                    alt_d = spec.domain_mm[0] / float(c_nx - 1)
                    if spec.build_direction[1] == "X":
                        alt_d /= aspect
                    if alt_d > d_cand:
                        d_cand = alt_d * 1.0005
                        continue
                if spec.symmetry_y and c_ny % 2 == 1 and c_ny > 4:
                    alt_d = spec.domain_mm[1] / float(c_ny - 1)
                    if spec.build_direction[1] == "Y":
                        alt_d /= aspect
                    if alt_d > d_cand:
                        d_cand = alt_d * 1.0005
                        continue
                d_cand *= 1.015

        if fitted and auto_fitted_mm is not None:
            grid_warnings.append(
                f"Auto-fitted voxel_size_mm from {d_trans_req:.3f} mm to {auto_fitted_mm:.3f} mm "
                f"(+{overshoot * 100:.1f}% overshoot <= {AUTO_FIT_OVERSHOOT_RATIO * 100:.0f}%): "
                f"grid {nx}x{ny}x{nz} = {active_non_void:,} active non-void / "
                f"{total_voxels:,} total voxels."
            )
        else:
            sym_div = symmetry_voxel_divisor(spec, nx, ny)
            scale_up = max_ratio ** (1.0 / 3.0)
            suggested = round(d_trans_req * scale_up * 1.05, 2)
            sym_note = (
                f" ({eff_active_non_void:,} reduced active FEM voxels with {sym_div}x symmetry)"
                if sym_div > 1
                else ""
            )
            if over_active:
                raise ValueError(
                    f"Grid {nx}x{ny}x{nz} = {active_non_void:,} active non-void voxels "
                    f"({total_voxels:,} total, {void_count:,} passive_void){sym_note} "
                    f"exceeds max_voxels={spec.max_voxels:,}. "
                    f"Increase voxel_size_mm to >= {suggested:.2f} mm."
                )
            raise ValueError(
                f"Grid {nx}x{ny}x{nz} = {total_voxels:,} total grid voxels exceeds "
                f"max_total_grid_voxels={spec.max_total_grid_voxels:,} memory guard. "
                f"Increase voxel_size_mm to >= {suggested:.2f} mm."
            )

    free_design = max(0, active_non_void - solid_count)
    if active_non_void > 0:
        passive_solid_frac = round(solid_count / float(active_non_void), 6)
        free_design_frac = round(free_design / float(active_non_void), 6)
    else:
        passive_solid_frac = 0.0
        free_design_frac = 0.0

    if passive_solid_frac > PASSIVE_SOLID_WARN_THRESHOLD:
        grid_warnings.append(
            f"High passive_solid_fraction ({passive_solid_frac:.1%} > "
            f"{PASSIVE_SOLID_WARN_THRESHOLD:.0%}; free design space is {free_design_frac:.1%}). "
            "Trim non-essential passive_solid keep-in zones to <= 25-30% so the optimizer "
            "can carve open organic ribs instead of a solid box with bumps."
        )

    node_count = (nx + 1) * (ny + 1) * (nz + 1)
    return VoxelGrid(
        nx=nx,
        ny=ny,
        nz=nz,
        dx_mm=dx,
        dy_mm=dy,
        dz_mm=dz,
        origin_mm=spec.origin_mm,
        grid_extent_mm=(nx * dx, ny * dy, nz * dz),
        active_voxels=total_voxels,
        total_grid_voxels=total_voxels,
        passive_void_voxels=void_count,
        passive_solid_voxels=solid_count,
        active_non_void_voxels=active_non_void,
        free_design_voxels=free_design,
        passive_solid_fraction=passive_solid_frac,
        free_design_fraction=free_design_frac,
        requested_voxel_size_mm=d_trans_req,
        auto_fitted_voxel_size_mm=auto_fitted_mm,
        warnings=grid_warnings,
        node_count=node_count,
        dof_count=3 * node_count,
        build_direction=spec.build_direction,
        overhang_filter=spec.overhang_filter,
        overhang_safe_deg=mat_el.overhang_safe_deg,
        aspect_ratio_build_over_trans=aspect,
    )


def _orthogonal_basis(vec: Vec3) -> tuple[Vec3, Vec3]:
    """Build two deterministic mutually orthogonal unit vectors perpendicular to ``vec``."""
    vx, vy, vz = vec
    norm = math.sqrt(vx * vx + vy * vy + vz * vz)
    dx, dy, dz = vx / norm, vy / norm, vz / norm
    # Choose reference axis least aligned with d
    ax, ay, az = (1.0, 0.0, 0.0) if abs(dx) < 0.9 else (0.0, 1.0, 0.0)
    # e1 = normalize(d x a)
    e1x = dy * az - dz * ay
    e1y = dz * ax - dx * az
    e1z = dx * ay - dy * ax
    n1 = math.sqrt(e1x * e1x + e1y * e1y + e1z * e1z)
    e1 = (e1x / n1, e1y / n1, e1z / n1)
    # e2 = d x e1 (already unit length)
    e2 = (
        dy * e1[2] - dz * e1[1],
        dz * e1[0] - dx * e1[2],
        dx * e1[1] - dy * e1[0],
    )
    return (e1, e2)


def expand_load_cases_with_perturbations(spec: TopOptSpec) -> list[LoadCase]:
    """Expand primary load cases with auto-injected ±ratio orthogonal lateral/torsional cases.

    For each primary load case with force ``f`` (magnitude ``F``), injects four
    symmetric secondary perturbation load cases ``f ± ratio * F * e1`` and
    ``f ± ratio * F * e2`` where ``(e1, e2)`` span the plane orthogonal to ``f``.
    This prevents razor-thin 2D structures that collapse under minor off-axis loads.
    """
    if not spec.inject_secondary_perturbations or spec.perturbation_ratio <= 0.0:
        return list(spec.load_cases)

    expanded: list[LoadCase] = []
    ratio = float(spec.perturbation_ratio)
    for lc in spec.load_cases:
        expanded.append(lc.model_copy(update={"is_perturbation": False}))
        fx, fy, fz = lc.force_n
        mag = math.sqrt(fx * fx + fy * fy + fz * fz)
        e1, e2 = _orthogonal_basis((fx, fy, fz))
        pert_weight = lc.weight * 0.25
        for basis_idx, e_vec in ((1, e1), (2, e2)):
            for sign_label, sign in (("pos", 1.0), ("neg", -1.0)):
                p_force: Vec3 = (
                    fx + sign * ratio * mag * e_vec[0],
                    fy + sign * ratio * mag * e_vec[1],
                    fz + sign * ratio * mag * e_vec[2],
                )
                expanded.append(
                    LoadCase(
                        name=f"{lc.name}__perturb_ortho{basis_idx}_{sign_label}",
                        region=lc.region,
                        force_n=p_force,
                        weight=pert_weight,
                        is_perturbation=True,
                    )
                )
    return expanded


def estimate_solve_time_s(spec: TopOptSpec, grid: VoxelGrid) -> float:
    """Calibrated wall-clock solve estimate (seconds) on Apple Silicon FP64 CPU.

    Calibrated empirically against active-DOF void elimination + symmetric scalar Gauss-Seidel
    SA-AMG + PCG (``amg_rebuild_interval=2``, ``SIMP_E_MIN=1e-6``, ``cg_rtol_end=1e-5``,
    5x looser perturbation rtol) and adjusted for half/quarter-domain symmetry reduction.
    """
    n_primary = len(spec.load_cases)
    use_pert = spec.inject_secondary_perturbations and spec.perturbation_ratio > 0
    # Perturbation channels solve at 5x looser rtol (~0.45x primary PCG cost each)
    eff_rhs = n_primary * (1.0 + 0.90) if use_pert else float(n_primary)
    sym_div = symmetry_voxel_divisor(spec, grid.nx, grid.ny)
    non_void = (
        grid.active_non_void_voxels if grid.active_non_void_voxels > 0 else grid.active_voxels
    )
    solve_vox_k = (non_void / float(sym_div)) / 1000.0
    # Interval <= 2 uses adaptive density-change AMG rebuild; larger explicit intervals incur
    # higher stale-hierarchy CG iterations during large SIMP moves.
    stale_factor = 1.0 + 0.22 * min(5, max(0, spec.amg_rebuild_interval - 2))
    tol_factor = 1.15 if spec.cg_rtol_end < 5e-6 else 1.0
    # Empirical Apple Silicon FP64 Active-DOF + GS cost:
    # ~0.042 s/kVox assembly+AMG + ~0.022 s/kVox/eff_rhs PCG (v007 28-iter: 44.0 s vs 43.0 s real)
    per_iter = 0.03 + solve_vox_k * (0.042 + 0.022 * eff_rhs) * stale_factor * tol_factor
    return round(max(0.5, per_iter * spec.max_iterations), 1)


class PostprocessOptions(HarnessModel):
    """Configurable isosurface extraction, smoothing, and CAD interface collar options."""

    iso_level: float = Field(default=0.5, gt=0.1, lt=0.9, allow_inf_nan=False)
    base_trim_mm: float = Field(default=0.0, ge=0.0, le=5.0, allow_inf_nan=False)
    taubin_iterations: int = Field(default=0, ge=0, le=30)
    smooth_interface_transition_mm: float = Field(
        default=0.0, ge=0.0, le=10.0, allow_inf_nan=False
    )


class TopOptIterationHistory(HarnessModel):
    """Per-iteration convergence telemetry emitted in ``topopt_report.json``."""

    iteration: int = Field(ge=0)
    beta: float = Field(ge=1.0)
    compliance: float = Field(ge=0.0)
    volume_fraction: float = Field(ge=0.0, le=1.05)
    grayness_mnd: float = Field(ge=0.0, le=1.05)
    max_change: float = Field(ge=0.0)
    cg_iters_total: int = Field(ge=0)
    cg_max_rel_residual: float = Field(ge=0.0)
    amg_rebuilt: bool = False


class TopOptMetrics(HarnessModel):
    """Scalar convergence and geometry metrics for MCP responses (compact, < 10 KB)."""

    initial_compliance: float = Field(ge=0.0)
    final_compliance: float = Field(ge=0.0)
    compliance_ratio: float = Field(ge=0.0)
    target_volume_fraction: float = Field(ge=0.0, le=1.0)
    achieved_volume_fraction: float = Field(ge=0.0, le=1.05)
    grayness_mnd: float = Field(ge=0.0, le=1.05)
    iterations_completed: int = Field(ge=1)
    converged: bool
    total_cg_iters: int = Field(ge=0)
    amg_rebuilds: int = Field(ge=1)
    max_cg_rel_residual: float = Field(ge=0.0)
    keep_in_satisfaction: float = Field(ge=0.0, le=1.0)
    elapsed_solve_s: float = Field(ge=0.0)
    elapsed_total_s: float = Field(ge=0.0)
    active_fem_dofs: int = Field(default=0, ge=0)
    passive_solid_fraction: float | None = Field(default=None, ge=0.0, le=1.0)
    free_design_fraction: float | None = Field(default=None, ge=0.0, le=1.0)
    stopped_early_wall_budget: bool = False
    fgmres_fallbacks: int = Field(default=0, ge=0)
    triangle_count: int = Field(default=0, ge=0)
    is_watertight: bool | None = None
    is_manifold: bool | None = None
    bbox_mm: Vec3 | None = None
    z_min_mm: float | None = None
    overhang_area_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    max_overhang_deg: float | None = Field(default=None, ge=0.0, le=90.0)
    component_count: int | None = Field(default=None, ge=0)
    dropped_island_count: int = Field(default=0, ge=0)
    bc_connected: bool | None = None
    min_fos: float | None = Field(default=None, ge=0.0)
    max_displacement_mm: float | None = Field(default=None, ge=0.0)
    max_sigma_z_mpa: float | None = Field(default=None, ge=0.0)


class TopOptReport(HarnessModel):
    """Canonical ``topopt_report.json`` artifact persisted in ``iterations/vNNN/``."""

    schema_version: str = "1.0"
    mode: Literal["preview", "solve"]
    material_id: str = Field(min_length=1)
    build_direction: BuildDirection
    overhang_filter: bool
    overhang_safe_deg: float = Field(gt=5.0, lt=85.0)
    min_member_size_mm: float = Field(ge=MIN_MEMBER_SIZE_FLOOR_MM)
    grid: VoxelGrid
    primary_load_case_count: int = Field(ge=1)
    effective_load_case_count: int = Field(ge=1)
    fixed_dof_count: int = Field(default=0, ge=0)
    rbm_rank: int = Field(default=6, ge=0, le=6)
    estimated_solve_s: float = Field(ge=0.0)
    metrics: TopOptMetrics | None = None
    history: list[TopOptIterationHistory] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    artifacts: dict[str, str] = Field(default_factory=dict)
    sha256: dict[str, str] = Field(default_factory=dict)


__all__ = [
    "AUTO_FIT_OVERSHOOT_RATIO",
    "BUILD_DIRECTIONS",
    "MAX_ACTIVE_VOXELS",
    "MAX_TOTAL_GRID_VOXELS",
    "MESH_REGION_EXTENSIONS",
    "MIN_MEMBER_SIZE_FLOOR_MM",
    "PASSIVE_SOLID_WARN_THRESHOLD",
    "BoxRegion",
    "BuildDirection",
    "CylinderRegion",
    "FixedRegion",
    "LoadCase",
    "MaterialElasticity",
    "MeshRegion",
    "NamedRegion",
    "PostprocessOptions",
    "RegionSpec",
    "TopOptDependencyError",
    "TopOptIterationHistory",
    "TopOptMetrics",
    "TopOptReport",
    "TopOptSpec",
    "VoxelGrid",
    "check_topopt_dependencies",
    "compute_voxel_grid",
    "estimate_solve_time_s",
    "expand_load_cases_with_perturbations",
    "get_material_elasticity",
    "symmetry_voxel_divisor",
    "validate_rigid_body_constraints",
]
