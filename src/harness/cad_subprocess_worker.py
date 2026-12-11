"""Isolated CAD subprocess worker with runtime ``sys.addaudithook`` sandbox.

Executed via ``python -B -m harness.cad_subprocess_worker`` by
:func:`harness.cad_sandbox.run_cad_subprocess`.

Importing this module has NO side effects (it does NOT install audit hooks or
read environment variables at import time) so unit tests can directly exercise
:func:`_path_is_allowed_write`, :func:`make_cad_audit_hook`, and
:func:`_cad_audit_hook` in-process.
"""

from __future__ import annotations

import inspect
import json
import os
import re
import runpy
import sys
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Final

from harness.mesh.threemf import (
    AmsSlotOverride,
    IterationExportBundle,
    PlateSpec,
    ThreeMFObjectSpec,
    ThreeMFPartSpec,
)

_PLATE_NAME_RE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")

_BLOCKED_NET_EVENTS: Final[frozenset[str]] = frozenset(
    {
        "socket.connect",
        "socket.bind",
        "socket.sendto",
        "socket.sendmsg",
    }
)
_BLOCKED_PROC_EVENTS: Final[frozenset[str]] = frozenset(
    {
        "subprocess.Popen",
        "os.system",
        "os.posix_spawn",
        "os.posix_spawnp",
        "os.exec",
        "os.fork",
        "os.forkpty",
    }
)
_BLOCKED_UNSCOPED_FS_EVENTS: Final[frozenset[str]] = frozenset(
    {
        "os.chdir",
        "os.fchmod",
        "os.fchown",
        "os.ftruncate",
    }
)
_MUTATING_FS_EVENTS: Final[frozenset[str]] = frozenset(
    {
        "os.mkdir",
        "os.makedirs",
        "os.remove",
        "os.unlink",
        "os.rmdir",
        "os.rename",
        "os.replace",
        "os.truncate",
        "os.chmod",
        "os.lchmod",
        "os.chown",
        "os.lchown",
        "os.chflags",
        "os.lchflags",
        "os.utime",
        "os.symlink",
        "os.link",
        "os.mknod",
        "os.mkfifo",
        "shutil.rmtree",
        "shutil.move",
        "shutil.copyfile",
        "shutil.copytree",
    }
)
_DIR_FD_EVENT_ARG_INDICES: Final[dict[str, tuple[int, ...]]] = {
    "os.mkdir": (2,),
    "os.remove": (1,),
    "os.unlink": (1,),
    "os.rmdir": (1,),
    "os.rename": (2, 3),
    "os.replace": (2, 3),
    "os.chmod": (2,),
    "os.chown": (3,),
    "os.utime": (3,),
    "os.symlink": (2,),
    "os.link": (2, 3),
}
_WRITE_FLAGS: Final[int] = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
_O_DIRECTORY_FLAG: Final[int] = getattr(os, "O_DIRECTORY", 0)
_DEVNULL_REALPATH: Final[str] = os.path.realpath(os.devnull)

# Populated by run_worker() immediately before registering _cad_audit_hook.
_ALLOWED_ROOTS: tuple[str, ...] = ()
_ALLOWED_READ_ROOTS: tuple[str, ...] | None = None
_ALLOWED_READ_FILES: frozenset[str] = frozenset()


def _path_is_allowed_write(
    raw_path: Any,
    allowed_roots: Sequence[str | os.PathLike[str]] | None = None,
) -> bool:
    """Return True iff ``raw_path`` resolves inside ``allowed_roots`` (or ``/dev/null``)."""
    if isinstance(raw_path, int):
        return True
    try:
        p_str = os.fsdecode(raw_path)
    except TypeError:
        return False
    if "\x00" in p_str:
        return False
    resolved = os.path.realpath(p_str)
    if resolved == "/dev/null" or resolved == _DEVNULL_REALPATH:
        return True

    roots = allowed_roots if allowed_roots is not None else _ALLOWED_ROOTS
    for root_raw in roots:
        root = os.path.realpath(os.fsdecode(root_raw))
        if resolved == root or resolved.startswith(root + os.sep):
            return True
    return False


def _path_is_allowed_read(
    raw_path: Any,
    allowed_read_roots: Sequence[str | os.PathLike[str]] | None = None,
    allowed_read_files: frozenset[str] | None = None,
) -> bool:
    """Return True iff ``raw_path`` resolves inside ``allowed_read_roots`` or files."""
    roots = allowed_read_roots if allowed_read_roots is not None else _ALLOWED_READ_ROOTS
    if roots is None:
        return True
    if isinstance(raw_path, int):
        return True
    try:
        p_str = os.fsdecode(raw_path)
    except TypeError:
        return False
    if "\x00" in p_str:
        return False
    resolved = os.path.realpath(p_str)
    if resolved in {"/", "/dev/null", _DEVNULL_REALPATH}:
        return True
    files = allowed_read_files if allowed_read_files is not None else _ALLOWED_READ_FILES
    if resolved in files:
        return True
    for root_raw in roots:
        root = os.path.realpath(os.fsdecode(root_raw))
        if resolved == root or resolved.startswith(root + os.sep):
            return True
    return False


def _is_directory_open(path_arg: Any, flags_arg: Any) -> bool:
    """Return True if a raw ``os.open`` call targets a directory (possible ``dir_fd`` pivot)."""
    if isinstance(path_arg, int):
        return False
    if isinstance(flags_arg, int) and _O_DIRECTORY_FLAG and bool(flags_arg & _O_DIRECTORY_FLAG):
        return True
    try:
        p_str = os.fsdecode(path_arg)
    except TypeError:
        return False
    if "\x00" in p_str:
        return True
    try:
        return os.path.isdir(os.path.realpath(p_str))
    except OSError:
        return False


def _enforce_cad_audit_event(
    event: str,
    args: tuple[Any, ...],
    allowed_roots: Sequence[str | os.PathLike[str]] | None = None,
    allowed_read_roots: Sequence[str | os.PathLike[str]] | None = None,
    allowed_read_files: frozenset[str] | None = None,
) -> None:
    """Enforce fail-closed CAD sandbox policies for a single Python audit event."""
    if event in _BLOCKED_NET_EVENTS:
        raise PermissionError(f"CAD sandbox denied network operation: {event}")
    if event in _BLOCKED_PROC_EVENTS:
        raise PermissionError(f"CAD sandbox denied process execution: {event}")
    if event in _BLOCKED_UNSCOPED_FS_EVENTS:
        raise PermissionError(f"CAD sandbox denied unscoped filesystem operation: {event}")
    if event == "open":
        path_arg = args[0] if len(args) > 0 else None
        mode_arg = args[1] if len(args) > 1 else None
        flags_arg = args[2] if len(args) > 2 else None
        is_write = (
            isinstance(mode_arg, str) and any(ch in mode_arg for ch in ("w", "a", "x", "+"))
        ) or (isinstance(flags_arg, int) and bool(flags_arg & _WRITE_FLAGS))
        if (
            is_write
            and path_arg is not None
            and not _path_is_allowed_write(path_arg, allowed_roots)
        ):
            raise PermissionError(f"CAD sandbox denied write outside iteration dir: {path_arg!r}")
        # Block obtaining directory file descriptors outside allowed_roots (closes dir_fd pivot)
        if (
            mode_arg is None
            and isinstance(flags_arg, int)
            and path_arg is not None
            and _is_directory_open(path_arg, flags_arg)
            and not _path_is_allowed_write(path_arg, allowed_roots)
        ):
            raise PermissionError(
                f"CAD sandbox denied directory open outside iteration dir: {path_arg!r}"
            )
        # Defense-in-depth read allowlist (protects non-macOS hosts without Seatbelt too)
        if (
            not is_write
            and path_arg is not None
            and not _path_is_allowed_read(path_arg, allowed_read_roots, allowed_read_files)
        ):
            raise PermissionError(f"CAD sandbox denied read outside allowed roots: {path_arg!r}")
    elif event in {"os.listdir", "os.scandir"}:
        dir_arg = args[0] if len(args) > 0 and args[0] is not None else "."
        if not _path_is_allowed_read(dir_arg, allowed_read_roots, allowed_read_files):
            raise PermissionError(
                f"CAD sandbox denied directory listing outside allowed roots: {dir_arg!r}"
            )
    elif event in _MUTATING_FS_EVENTS:
        for fd_idx in _DIR_FD_EVENT_ARG_INDICES.get(event, ()):
            if fd_idx < len(args):
                fd_val = args[fd_idx]
                if isinstance(fd_val, int) and not isinstance(fd_val, bool) and fd_val >= 0:
                    raise PermissionError(
                        f"CAD sandbox denied {event} using dir_fd={fd_val}"
                    )
        for arg in args:
            if isinstance(arg, (str, bytes, os.PathLike)) and not _path_is_allowed_write(
                arg, allowed_roots
            ):
                raise PermissionError(
                    f"CAD sandbox denied {event} outside iteration dir: {arg!r}"
                )


def make_cad_audit_hook(
    allowed_roots: Sequence[str | os.PathLike[str]],
    *,
    allowed_read_roots: Sequence[str | os.PathLike[str]] | None = None,
    allowed_read_files: Sequence[str | os.PathLike[str]] = (),
) -> Callable[[str, tuple[Any, ...]], None]:
    """Create a standalone audit hook bound to ``allowed_roots`` and optional read allowlist."""
    normalized_roots = tuple(os.path.realpath(os.fsdecode(r)) for r in allowed_roots)
    norm_read_roots: tuple[str, ...] | None = (
        tuple(
            dict.fromkeys(
                [
                    *normalized_roots,
                    *(os.path.realpath(os.fsdecode(r)) for r in allowed_read_roots),
                ]
            )
        )
        if allowed_read_roots is not None
        else None
    )
    norm_read_files = frozenset(os.path.realpath(os.fsdecode(f)) for f in allowed_read_files)

    def _hook(event: str, args: tuple[Any, ...]) -> None:
        _enforce_cad_audit_event(
            event,
            args,
            normalized_roots,
            allowed_read_roots=norm_read_roots,
            allowed_read_files=norm_read_files,
        )

    return _hook


def _cad_audit_hook(event: str, args: tuple[Any, ...]) -> None:
    """Module-level audit hook enforcing writes/reads strictly inside allowed roots."""
    _enforce_cad_audit_event(
        event,
        args,
        _ALLOWED_ROOTS,
        allowed_read_roots=_ALLOWED_READ_ROOTS,
        allowed_read_files=_ALLOWED_READ_FILES,
    )


def _is_brep_item(item: Any) -> bool:
    return item is not None and hasattr(item, "wrapped")


def _is_brep_candidate(val: Any) -> bool:
    """Return True if ``val`` is a ``build123d.Shape`` or non-empty sequence thereof."""
    if val is None:
        return False
    if _is_brep_item(val):
        return True
    if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
        items = list(val)
        return bool(items) and all(_is_brep_item(item) for item in items)
    return False


def _is_mesh_item(item: Any) -> bool:
    """Return True if ``item`` is a ``manifold3d.Manifold``, ``trimesh.Trimesh``, or 3MF spec."""
    if isinstance(item, (ThreeMFObjectSpec, ThreeMFPartSpec)):
        return True
    mod = getattr(type(item), "__module__", "")
    name = type(item).__name__
    return (mod.startswith("manifold3d") and name == "Manifold") or (
        mod.startswith("trimesh") and name == "Trimesh"
    )


def _is_mesh_candidate(val: Any) -> bool:
    """Return True if ``val`` is a mesh/manifold/3MF spec or non-empty sequence thereof."""
    if val is None:
        return False
    if _is_mesh_item(val):
        return True
    if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
        items = list(val)
        return bool(items) and all(_is_mesh_item(item) for item in items)
    return False


def _invoke_builder_fn(
    fn: Callable[..., Any], *, material: str, parameters: dict[str, Any] | None = None
) -> Any:
    """Pass material to compatible builders and parameters to builders that opt in.

    Uses :func:`inspect.signature` instead of swallowing ``TypeError`` so genuine
    ``TypeError`` bugs inside user CAD scripts propagate with full tracebacks.
    """
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn()

    keyword_names = {
        param.name
        for param in sig.parameters.values()
        if param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
    }
    kwargs: dict[str, Any] = {}
    if "material" in keyword_names or any(
        param.kind is inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values()
    ):
        kwargs["material"] = material
    if "parameters" in keyword_names:
        kwargs["parameters"] = parameters if parameters is not None else {}
    return fn(**kwargs)


def _artifact_fingerprints(iter_dir: Path) -> dict[str, tuple[int, int, int]]:
    """Capture ``(mtime_ns, size, inode)`` for CAD output files before running user code."""
    from harness.config import IterationFiles

    fps: dict[str, tuple[int, int, int]] = {}
    for fname in (
        IterationFiles.MODEL_3MF,
        IterationFiles.PREVIEW_GLB,
        IterationFiles.MODEL_STEP,
        IterationFiles.MODEL_STL,
    ):
        cand = iter_dir / fname
        if cand.is_file() and not cand.is_symlink():
            st = cand.stat()
            fps[fname] = (st.st_mtime_ns, st.st_size, st.st_ino)
    return fps


def _parse_bool_env(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off", ""}


def _coerce_mesh_items_for_export(items: Sequence[Any]) -> list[Any]:
    """Convert any B-Rep shapes inside a mixed mesh/3MF-spec sequence into Manifolds."""
    out: list[Any] = []
    brep_conv: Callable[..., Any] | None = None

    def _conv_brep(shape: Any) -> Any:
        nonlocal brep_conv
        if brep_conv is None:
            from harness.cad_lib.export import brep_to_manifold

            brep_conv = brep_to_manifold
        return brep_conv(shape)

    for idx, item in enumerate(items):
        if isinstance(item, ThreeMFObjectSpec):
            new_parts = [
                ThreeMFPartSpec(
                    name=p.name,
                    mesh=_conv_brep(p.mesh) if _is_brep_item(p.mesh) else p.mesh,
                    extruder=p.extruder,
                    color_hex=p.color_hex,
                    material_id=p.material_id,
                )
                for p in item.parts
            ]
            out.append(
                ThreeMFObjectSpec(
                    name=item.name, parts=new_parts, transform_mm=item.transform_mm
                )
            )
        elif isinstance(item, ThreeMFPartSpec):
            out.append(
                ThreeMFPartSpec(
                    name=item.name,
                    mesh=_conv_brep(item.mesh) if _is_brep_item(item.mesh) else item.mesh,
                    extruder=item.extruder,
                    color_hex=item.color_hex,
                    material_id=item.material_id,
                )
            )
        elif _is_brep_item(item):
            label = getattr(item, "label", None) or f"part_{idx}"
            out.append(ThreeMFPartSpec(name=str(label), mesh=_conv_brep(item)))
        else:
            out.append(item)
    return out


def _export_plate_spec(
    plate: PlateSpec,
    out_dir: Path,
    *,
    default_material: str,
    default_part_materials: list[str] | None = None,
    default_part_slots: list[int] | None = None,
    default_part_colors_hex: list[str | None] | None = None,
    bundle_ams_overrides: dict[int, AmsSlotOverride] | None = None,
    non_design_step_path: Path | str | None = None,
    non_design_step_bytes: bytes | None = None,
) -> dict[str, Any]:
    """Export one :class:`PlateSpec` to ``out_dir`` and return its JSON summary dict."""
    objs = list(plate.objects)
    if not objs:
        raise ValueError(f"PlateSpec {plate.name!r} has no objects to export")

    eff_material = plate.material or default_material
    eff_slots = list(plate.part_slots) if plate.part_slots is not None else default_part_slots
    eff_materials = (
        list(plate.part_materials) if plate.part_materials is not None else default_part_materials
    )
    materials = {"material": eff_material, "part_materials": eff_materials or [eff_material]}
    eff_colors = (
        list(plate.part_colors_hex)
        if plate.part_colors_hex is not None
        else default_part_colors_hex
    )

    merged_overrides: dict[int, AmsSlotOverride] = {}
    if bundle_ams_overrides:
        merged_overrides.update(bundle_ams_overrides)
    if plate.ams_overrides:
        merged_overrides.update(plate.ams_overrides)
    eff_overrides = merged_overrides or None

    all_pure_brep = all(_is_brep_item(o) for o in objs)
    if all_pure_brep:
        from harness.cad_lib.export import export_iteration_artifacts

        brep_res = export_iteration_artifacts(
            objs,
            out_dir,
            material=eff_material,
            part_materials=eff_materials,
            part_slots=eff_slots,
            part_colors_hex=eff_colors,
            seat_on_bed=plate.seat_on_bed,
            center_xy=plate.center_xy,
            z_color_swaps=plate.z_color_swaps,
            ams_overrides=eff_overrides,
            print_sequence=plate.print_sequence,
        )
        return {
            "materials": materials,
            "bbox_mm": list(brep_res.bbox_mm),
            "solid_count": brep_res.solid_count,
            "triangle_count": brep_res.triangle_count,
            "step_sha256": brep_res.step_sha256,
            "stl_sha256": brep_res.stl_sha256,
            "threemf_sha256": brep_res.threemf_sha256,
            "glb_sha256": brep_res.glb_sha256,
            "export_xy_shift_mm": list(brep_res.export_xy_shift_mm),
        }

    from harness.mesh.export import export_mesh_iteration_artifacts

    coerced = _coerce_mesh_items_for_export(objs)
    mesh_res = export_mesh_iteration_artifacts(
        coerced,
        out_dir,
        material=eff_material,
        part_materials=eff_materials,
        part_slots=eff_slots,
        part_colors_hex=eff_colors,
        seat_on_bed=plate.seat_on_bed,
        center_xy=plate.center_xy,
        crease_angle_deg=plate.crease_angle_deg,
        z_color_swaps=plate.z_color_swaps,
        ams_overrides=eff_overrides,
        print_sequence=plate.print_sequence,
        source_format="hybrid_mesh",
        non_design_step_path=non_design_step_path,
        non_design_step_bytes=non_design_step_bytes,
    )
    return {
        "materials": materials,
        "bbox_mm": list(mesh_res.bbox_mm),
        "solid_count": mesh_res.solid_count,
        "triangle_count": mesh_res.triangle_count,
        "step_sha256": None,
        "stl_sha256": mesh_res.stl_sha256,
        "threemf_sha256": mesh_res.threemf_sha256,
        "glb_sha256": mesh_res.glb_sha256,
        "is_watertight": mesh_res.is_watertight,
        "is_manifold": mesh_res.is_manifold,
        "export_xy_shift_mm": list(mesh_res.export_xy_shift_mm),
    }


def _export_bundle(
    bundle: IterationExportBundle,
    iter_dir: Path,
    cad_tmpdir: Path,
    *,
    default_material: str,
    default_part_materials: list[str] | None,
    default_part_slots: list[int] | None,
    default_part_colors_hex: list[str | None] | None,
    custom_glb_bytes: bytes | None,
) -> dict[str, Any]:
    """Export primary plate, optional ``assembly.*``, and ``plates/<name>/*`` cleanly."""
    from harness.config import IterationFiles
    from harness.io_atomic import atomic_write_bytes, sha256_file

    if not _PLATE_NAME_RE.fullmatch(bundle.primary_plate.name):
        raise ValueError(f"Invalid PlateSpec.name {bundle.primary_plate.name!r}")
    names: set[str] = set()
    for plate in bundle.plates:
        if not _PLATE_NAME_RE.fullmatch(plate.name) or plate.name.casefold() in names:
            raise ValueError(f"Invalid or duplicate PlateSpec.name {plate.name!r}")
        names.add(plate.name.casefold())

    summary = _export_plate_spec(
        bundle.primary_plate,
        iter_dir,
        default_material=default_material,
        default_part_materials=default_part_materials,
        default_part_slots=default_part_slots,
        default_part_colors_hex=default_part_colors_hex,
        bundle_ams_overrides=bundle.ams_overrides,
        non_design_step_path=bundle.non_design_step_path,
        non_design_step_bytes=bundle.non_design_step_bytes,
    )

    if custom_glb_bytes is not None:
        glb_path = iter_dir / IterationFiles.PREVIEW_GLB
        atomic_write_bytes(glb_path, custom_glb_bytes)
        summary["glb_sha256"] = sha256_file(glb_path)
        summary["preserved_custom_glb"] = True

    has_assembly = False
    if bundle.assembly is not None:
        asm_items = list(bundle.assembly)
        if asm_items:
            asm_tmp = cad_tmpdir / "_bundle_assembly"
            asm_tmp.mkdir(parents=True, exist_ok=True)
            asm_plate = PlateSpec(
                name="assembly",
                objects=asm_items,
                center_xy=bundle.primary_plate.center_xy,
                seat_on_bed=True,
                material=bundle.primary_plate.material or default_material,
                crease_angle_deg=bundle.primary_plate.crease_angle_deg,
                ams_overrides=bundle.ams_overrides,
            )
            _export_plate_spec(
                asm_plate,
                asm_tmp,
                default_material=default_material,
                bundle_ams_overrides=bundle.ams_overrides,
            )
            for src_name, dst_name in (
                (IterationFiles.PREVIEW_GLB, "assembly.glb"),
                (IterationFiles.MODEL_STL, "assembly.stl"),
                (IterationFiles.MODEL_3MF, "assembly.3mf"),
                (IterationFiles.MODEL_STEP, "assembly.step"),
            ):
                src_p = asm_tmp / src_name
                if src_p.is_file():
                    atomic_write_bytes(iter_dir / dst_name, src_p.read_bytes())
            has_assembly = True

    view_materials = {"default": summary.pop("materials")}
    exported_plates: list[str] = []
    if bundle.plates:
        plates_root = iter_dir / "plates"
        plates_root.mkdir(parents=True, exist_ok=True)
        for plate in bundle.plates:
            plate_dir = plates_root / plate.name
            plate_dir.mkdir(parents=True, exist_ok=True)
            plate_summary = _export_plate_spec(
                plate,
                plate_dir,
                default_material=default_material,
                bundle_ams_overrides=bundle.ams_overrides,
            )
            view_materials[f"plate:{plate.name}"] = plate_summary["materials"]
            exported_plates.append(plate.name)

    summary["has_assembly"] = has_assembly
    summary["plates"] = exported_plates
    summary["view_materials"] = view_materials
    return summary


def run_worker() -> int:
    """Execute ``HARNESS_MODEL_PY`` inside the runtime sandbox and export CAD/mesh artifacts."""
    global _ALLOWED_ROOTS, _ALLOWED_READ_ROOTS, _ALLOWED_READ_FILES

    from harness.cad_sandbox import apply_worker_rlimits
    from harness.config import IterationFiles
    from harness.io_atomic import atomic_write_bytes, sha256_file

    iter_dir = Path(os.environ["HARNESS_ITER_DIR"]).resolve()
    model_py = Path(os.environ["HARNESS_MODEL_PY"]).resolve()
    cad_tmpdir = Path(os.environ.get("HARNESS_CAD_TMPDIR") or tempfile.gettempdir()).resolve()
    tempfile.tempdir = str(cad_tmpdir)
    material = os.environ.get("HARNESS_MATERIAL", "pla_basic")
    parameters: dict[str, Any] = json.loads(os.environ.get("HARNESS_CAD_PARAMETERS", "{}"))
    part_materials: list[str] | None = json.loads(
        os.environ.get("HARNESS_PART_MATERIALS", "null")
    )
    part_slots: list[int] | None = json.loads(os.environ.get("HARNESS_PART_SLOTS", "null"))
    center_xy: bool = _parse_bool_env("HARNESS_CENTER_XY", default=True)
    part_colors_hex: list[str | None] | None = json.loads(
        os.environ.get("HARNESS_PART_COLORS_HEX", "null")
    )

    cpu_s = int(os.environ.get("HARNESS_RLIMIT_CPU_S", "120"))
    apply_worker_rlimits(cpu_seconds=cpu_s)

    _ALLOWED_ROOTS = (
        os.path.realpath(str(iter_dir)),
        os.path.realpath(str(cad_tmpdir)),
    )
    raw_read_roots = os.environ.get("HARNESS_SANDBOX_READ_ROOTS")
    if raw_read_roots:
        parsed_roots = json.loads(raw_read_roots)
        if isinstance(parsed_roots, list):
            _ALLOWED_READ_ROOTS = tuple(
                dict.fromkeys(
                    [
                        *_ALLOWED_ROOTS,
                        *(os.path.realpath(str(r)) for r in parsed_roots if isinstance(r, str)),
                    ]
                )
            )
    raw_read_files = os.environ.get("HARNESS_SANDBOX_READ_FILES")
    if raw_read_files:
        parsed_files = json.loads(raw_read_files)
        if isinstance(parsed_files, list):
            _ALLOWED_READ_FILES = frozenset(
                os.path.realpath(str(f)) for f in parsed_files if isinstance(f, str)
            )
    # Defense-in-depth: disallow dir_fd in os.open inside the worker process
    _orig_os_open = os.open

    def _guarded_os_open(
        path: Any,
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        if dir_fd is not None:
            raise PermissionError("CAD sandbox denied os.open with dir_fd")
        return _orig_os_open(path, flags, mode)

    os.open = _guarded_os_open
    sys.addaudithook(_cad_audit_hook)

    before_fps = _artifact_fingerprints(iter_dir)
    ns = runpy.run_path(str(model_py), run_name="__main__")
    after_fps = _artifact_fingerprints(iter_dir)

    def _freshly_written(fname: str) -> bool:
        return fname in after_fps and after_fps[fname] != before_fps.get(fname)

    self_exported_freshly = (
        _freshly_written(IterationFiles.MODEL_3MF)
        and _freshly_written(IterationFiles.PREVIEW_GLB)
        and (
            _freshly_written(IterationFiles.MODEL_STEP)
            or _freshly_written(IterationFiles.MODEL_STL)
        )
    )

    if not self_exported_freshly:
        # Preserve any custom preview.glb written by the script so fallback export never clobbers it
        custom_glb_bytes: bytes | None = None
        if _freshly_written(IterationFiles.PREVIEW_GLB):
            custom_glb_bytes = (iter_dir / IterationFiles.PREVIEW_GLB).read_bytes()

        # 1. Check declarative build_bundle() / build_plates() / BUNDLE hook first
        bundle: IterationExportBundle | None = None
        for bfn_name in ("build_bundle", "build_plates"):
            bfn = ns.get(bfn_name)
            if callable(bfn):
                b_out = _invoke_builder_fn(bfn, material=material, parameters=parameters)
                if not isinstance(b_out, IterationExportBundle):
                    raise RuntimeError(
                        f"{bfn_name}() must return IterationExportBundle, "
                        f"got {type(b_out).__name__}"
                    )
                bundle = b_out
                break
        if bundle is None:
            for bvar_name in ("BUNDLE", "EXPORT_BUNDLE", "bundle"):
                bval = ns.get(bvar_name)
                if isinstance(bval, IterationExportBundle):
                    bundle = bval
                    break

        if bundle is not None:
            summary = _export_bundle(
                bundle,
                iter_dir,
                cad_tmpdir,
                default_material=material,
                default_part_materials=part_materials,
                default_part_slots=part_slots,
                default_part_colors_hex=part_colors_hex,
                custom_glb_bytes=custom_glb_bytes,
            )
            print(json.dumps(summary))
            return 0

        # 2. Classic build_part() / build() / create_part() / PART path
        candidate: Any = None
        for fn_name in ("build_part", "build", "create_part"):
            fn = ns.get(fn_name)
            if callable(fn):
                candidate = _invoke_builder_fn(fn, material=material, parameters=parameters)
                if candidate is None:
                    raise RuntimeError(
                        f"{fn_name}() returned None; expected a build123d shape, "
                        "manifold3d.Manifold / trimesh.Trimesh, or IterationExportBundle"
                    )
                break
        if candidate is None:
            for var_name in ("PART", "RESULT", "MODEL", "part", "result", "model"):
                val = ns.get(var_name)
                if (
                    isinstance(val, IterationExportBundle)
                    or _is_brep_candidate(val)
                    or _is_mesh_candidate(val)
                ):
                    candidate = val
                    break
        if candidate is None:
            raise RuntimeError(
                "CAD script neither wrote model.step/model.stl + model.3mf + preview.glb "
                "nor defined build_bundle()/build_part()/build()/part"
            )

        if isinstance(candidate, IterationExportBundle):
            summary = _export_bundle(
                candidate,
                iter_dir,
                cad_tmpdir,
                default_material=material,
                default_part_materials=part_materials,
                default_part_slots=part_slots,
                default_part_colors_hex=part_colors_hex,
                custom_glb_bytes=custom_glb_bytes,
            )
            print(json.dumps(summary))
            return 0

        if _is_mesh_candidate(candidate):
            from harness.mesh.export import export_mesh_iteration_artifacts

            mesh_res = export_mesh_iteration_artifacts(
                candidate,
                iter_dir,
                material=material,
                part_materials=part_materials,
                part_slots=part_slots,
                part_colors_hex=part_colors_hex,
                center_xy=center_xy,
                source_format="hybrid_mesh",
            )
            summary = {
                "bbox_mm": list(mesh_res.bbox_mm),
                "solid_count": mesh_res.solid_count,
                "triangle_count": mesh_res.triangle_count,
                "step_sha256": None,
                "stl_sha256": mesh_res.stl_sha256,
                "threemf_sha256": mesh_res.threemf_sha256,
                "glb_sha256": mesh_res.glb_sha256,
                "is_watertight": mesh_res.is_watertight,
                "is_manifold": mesh_res.is_manifold,
                "export_xy_shift_mm": list(mesh_res.export_xy_shift_mm),
            }
        else:
            from harness.cad_lib.export import export_iteration_artifacts

            brep_res = export_iteration_artifacts(
                candidate,
                iter_dir,
                material=material,
                part_materials=part_materials,
                part_slots=part_slots,
                part_colors_hex=part_colors_hex,
                center_xy=center_xy,
            )
            summary = {
                "bbox_mm": list(brep_res.bbox_mm),
                "solid_count": brep_res.solid_count,
                "triangle_count": brep_res.triangle_count,
                "step_sha256": brep_res.step_sha256,
                "stl_sha256": brep_res.stl_sha256,
                "threemf_sha256": brep_res.threemf_sha256,
                "glb_sha256": brep_res.glb_sha256,
                "export_xy_shift_mm": list(brep_res.export_xy_shift_mm),
            }

        if custom_glb_bytes is not None:
            glb_path = iter_dir / IterationFiles.PREVIEW_GLB
            atomic_write_bytes(glb_path, custom_glb_bytes)
            summary["glb_sha256"] = sha256_file(glb_path)
            summary["preserved_custom_glb"] = True

        print(json.dumps(summary))

    return 0


__all__ = [
    "_BLOCKED_NET_EVENTS",
    "_BLOCKED_PROC_EVENTS",
    "_BLOCKED_UNSCOPED_FS_EVENTS",
    "_MUTATING_FS_EVENTS",
    "_WRITE_FLAGS",
    "IterationExportBundle",
    "PlateSpec",
    "_cad_audit_hook",
    "_invoke_builder_fn",
    "_path_is_allowed_read",
    "_path_is_allowed_write",
    "make_cad_audit_hook",
    "run_worker",
]

if __name__ == "__main__":
    raise SystemExit(run_worker())
