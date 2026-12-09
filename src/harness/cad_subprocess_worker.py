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
import runpy
import sys
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Final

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
) -> Callable[[str, tuple[Any, ...]], None]:
    """Create a standalone audit hook bound to ``allowed_roots``."""
    normalized_roots = tuple(os.path.realpath(os.fsdecode(r)) for r in allowed_roots)

    def _hook(event: str, args: tuple[Any, ...]) -> None:
        _enforce_cad_audit_event(event, args, normalized_roots)

    return _hook


def _cad_audit_hook(event: str, args: tuple[Any, ...]) -> None:
    """Module-level audit hook enforcing writes strictly inside ``_ALLOWED_ROOTS``."""
    _enforce_cad_audit_event(event, args, _ALLOWED_ROOTS)


def _is_brep_candidate(val: Any) -> bool:
    """Return True if ``val`` is a ``build123d.Shape`` or non-empty sequence thereof."""
    if val is None:
        return False
    if hasattr(val, "wrapped"):
        return True
    if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
        items = list(val)
        return bool(items) and all(hasattr(item, "wrapped") for item in items)
    return False


def _is_mesh_item(item: Any) -> bool:
    """Return True if ``item`` is a ``manifold3d.Manifold`` or ``trimesh.Trimesh``."""
    mod = getattr(type(item), "__module__", "")
    name = type(item).__name__
    return (mod.startswith("manifold3d") and name == "Manifold") or (
        mod.startswith("trimesh") and name == "Trimesh"
    )


def _is_mesh_candidate(val: Any) -> bool:
    """Return True if ``val`` is a mesh/manifold or non-empty sequence thereof."""
    if val is None:
        return False
    if _is_mesh_item(val):
        return True
    if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
        items = list(val)
        return bool(items) and all(_is_mesh_item(item) for item in items)
    return False


def _invoke_builder_fn(fn: Callable[..., Any], *, material: str) -> Any:
    """Invoke a CAD builder function, passing ``material`` only if accepted by its signature.

    Uses :func:`inspect.signature` instead of swallowing ``TypeError`` so genuine
    ``TypeError`` bugs inside user CAD scripts propagate with full tracebacks.
    """
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn()

    params = sig.parameters
    accepts_material = (
        "material" in params
        and params["material"].kind
        in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
    ) or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    if accepts_material:
        return fn(material=material)
    return fn()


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


def run_worker() -> int:
    """Execute ``HARNESS_MODEL_PY`` inside the runtime sandbox and export CAD/mesh artifacts."""
    global _ALLOWED_ROOTS

    from harness.config import IterationFiles

    iter_dir = Path(os.environ["HARNESS_ITER_DIR"]).resolve()
    model_py = Path(os.environ["HARNESS_MODEL_PY"]).resolve()
    cad_tmpdir = Path(os.environ.get("HARNESS_CAD_TMPDIR") or tempfile.gettempdir()).resolve()
    tempfile.tempdir = str(cad_tmpdir)
    material = os.environ.get("HARNESS_MATERIAL", "pla_basic")
    part_materials: list[str] | None = json.loads(
        os.environ.get("HARNESS_PART_MATERIALS", "null")
    )
    part_slots: list[int] | None = json.loads(os.environ.get("HARNESS_PART_SLOTS", "null"))

    _ALLOWED_ROOTS = (
        os.path.realpath(str(iter_dir)),
        os.path.realpath(str(cad_tmpdir)),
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
        candidate: Any = None
        for fn_name in ("build_part", "build", "create_part"):
            fn = ns.get(fn_name)
            if callable(fn):
                candidate = _invoke_builder_fn(fn, material=material)
                if candidate is None:
                    raise RuntimeError(
                        f"{fn_name}() returned None; expected a build123d shape or "
                        "manifold3d.Manifold / trimesh.Trimesh"
                    )
                break
        if candidate is None:
            for var_name in ("PART", "RESULT", "MODEL", "part", "result", "model"):
                val = ns.get(var_name)
                if _is_brep_candidate(val) or _is_mesh_candidate(val):
                    candidate = val
                    break
        if candidate is None:
            raise RuntimeError(
                "CAD script neither wrote model.step/model.stl + model.3mf + preview.glb "
                "nor defined build_part()/build()/part"
            )

        if _is_mesh_candidate(candidate):
            from harness.mesh.export import export_mesh_iteration_artifacts

            mesh_res = export_mesh_iteration_artifacts(
                candidate,
                iter_dir,
                material=material,
                part_materials=part_materials,
                part_slots=part_slots,
                source_format="hybrid_mesh",
            )
            summary: dict[str, Any] = {
                "bbox_mm": list(mesh_res.bbox_mm),
                "solid_count": mesh_res.solid_count,
                "triangle_count": mesh_res.triangle_count,
                "step_sha256": None,
                "stl_sha256": mesh_res.stl_sha256,
                "threemf_sha256": mesh_res.threemf_sha256,
                "glb_sha256": mesh_res.glb_sha256,
                "is_watertight": mesh_res.is_watertight,
                "is_manifold": mesh_res.is_manifold,
            }
        else:
            from harness.cad_lib.export import export_iteration_artifacts

            brep_res = export_iteration_artifacts(
                candidate,
                iter_dir,
                material=material,
                part_materials=part_materials,
                part_slots=part_slots,
            )
            summary = {
                "bbox_mm": list(brep_res.bbox_mm),
                "solid_count": brep_res.solid_count,
                "triangle_count": brep_res.triangle_count,
                "step_sha256": brep_res.step_sha256,
                "stl_sha256": brep_res.stl_sha256,
                "threemf_sha256": brep_res.threemf_sha256,
                "glb_sha256": brep_res.glb_sha256,
            }
        print(json.dumps(summary))

    return 0


__all__ = [
    "_BLOCKED_NET_EVENTS",
    "_BLOCKED_PROC_EVENTS",
    "_BLOCKED_UNSCOPED_FS_EVENTS",
    "_MUTATING_FS_EVENTS",
    "_WRITE_FLAGS",
    "_cad_audit_hook",
    "_invoke_builder_fn",
    "_path_is_allowed_write",
    "make_cad_audit_hook",
    "run_worker",
]

if __name__ == "__main__":
    raise SystemExit(run_worker())
