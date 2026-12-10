"""Fail-closed static AST validation and sandboxed subprocess runner for CAD scripts.

Used by ``build_cad_iteration`` to enforce two-layer defense-in-depth:
1. Static AST allowlist (:func:`validate_cad_script_ast`) executed strictly BEFORE
   allocating a new ``iterations/vNNN/`` directory or writing ``model.py``.
2. Runtime ``sys.addaudithook`` isolation inside
   ``python -B -m harness.cad_subprocess_worker``.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import harness

ALLOWED_CAD_IMPORT_ROOTS: Final[frozenset[str]] = frozenset(
    {
        "__future__",
        "abc",
        "bd_warehouse",
        "bisect",
        "build123d",
        "cmath",
        "collections",
        "copy",
        "dataclasses",
        "decimal",
        "enum",
        "ezdxf",
        "fractions",
        "functools",
        "heapq",
        "itertools",
        "json",
        "library",
        "manifold3d",
        "math",
        "numbers",
        "numpy",
        "OCP",
        "operator",
        "pathlib",
        "PIL",
        "pygltflib",
        "re",
        "scipy",
        "shapely",
        "shared",
        "statistics",
        "string",
        "svgpathtools",
        "textwrap",
        "trimesh",
        "typing",
        "uuid",
    }
)
ALLOWED_HARNESS_CAD_SUBMODULES: Final[frozenset[str]] = frozenset(
    {"cad_lib", "config", "contracts", "mesh"}
)
FORBIDDEN_CAD_CALL_NAMES: Final[frozenset[str]] = frozenset(
    {"eval", "exec", "__import__", "compile", "breakpoint"}
)
FORBIDDEN_CAD_DUNDER_ATTRS: Final[frozenset[str]] = frozenset(
    {
        "__import__",
        "__builtins__",
        "__subclasses__",
        "__globals__",
        "__loader__",
        "__spec__",
        "__reduce__",
        "__reduce_ex__",
    }
)
FORBIDDEN_CAD_METHOD_CALLS: Final[frozenset[str]] = frozenset(
    {
        "system",
        "popen",
        "rmtree",
        "remove",
        "unlink",
        "rmdir",
        "removedirs",
        "posix_spawn",
        "posix_spawnp",
    }
)
FORBIDDEN_CAD_IMPORTED_NAMES: Final[frozenset[str]] = frozenset(
    {
        "asyncio",
        "bdb",
        "builtins",
        "code",
        "codecs",
        "codeop",
        "concurrent",
        "ctypes",
        "ctypeslib",
        "fcntl",
        "ftplib",
        "gc",
        "glob",
        "http",
        "httpx",
        "imaplib",
        "importlib",
        "inspect",
        "io",
        "keyring",
        "linecache",
        "marshal",
        "multiprocessing",
        "nt",
        "ntpath",
        "open",
        "os",
        "paho",
        "pdb",
        "pickle",
        "pkgutil",
        "poplib",
        "posix",
        "posixpath",
        "pty",
        "requests",
        "resource",
        "runpy",
        "shelve",
        "shutil",
        "signal",
        "site",
        "smtplib",
        "socket",
        "sqlite3",
        "ssl",
        "subprocess",
        "sys",
        "sysconfig",
        "telnetlib",
        "tempfile",
        "threading",
        "urllib",
        "webbrowser",
        "websockets",
        "xmlrpc",
        "zipimport",
    }
)
FORBIDDEN_CAD_MODULE_ATTRS: Final[frozenset[str]] = frozenset(
    {
        "builtins",
        "ctypes",
        "ctypeslib",
        "importlib",
        "nt",
        "os",
        "posix",
        "shutil",
        "socket",
        "subprocess",
        "sys",
    }
)
_DISALLOWED_CAD_SUBMODULES: Final[frozenset[tuple[str, str]]] = frozenset(
    {
        ("numpy", "ctypeslib"),
        ("numpy", "f2py"),
        ("numpy", "testing"),
        ("scipy", "io"),
    }
)


@dataclass(frozen=True)
class CadSubprocessResult:
    """Outcome of running a CAD script inside ``harness.cad_subprocess_worker``."""

    ok: bool
    returncode: int
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False
    exec_error: str | None = None
    runner_meta: dict[str, Any] = field(default_factory=dict)


def is_allowed_cad_module(module_name: str) -> bool:
    """Return True iff ``module_name`` is explicitly allowlisted for CAD scripts."""
    parts = module_name.split(".")
    if not parts or not parts[0]:
        return False
    root = parts[0]
    if root == "harness":
        return len(parts) >= 2 and parts[1] in ALLOWED_HARNESS_CAD_SUBMODULES
    if len(parts) >= 2 and (root, parts[1]) in _DISALLOWED_CAD_SUBMODULES:
        return False
    return root in ALLOWED_CAD_IMPORT_ROOTS


def validate_cad_script_ast(source_code: str) -> str | None:
    """Fail-closed static AST validation for LLM/user-supplied CAD scripts.

    Returns an error reason string if any forbidden import, dynamic eval/exec,
    or destructive/network/hardware call is detected; returns ``None`` if safe.
    """
    if "\x00" in source_code:
        return "CAD script contains NUL byte (rejected fail-closed)."
    try:
        tree = ast.parse(source_code)
    except (SyntaxError, ValueError) as exc:
        return f"CAD script failed syntax validation (fail-closed): {exc}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if not is_allowed_cad_module(alias.name):
                    return (
                        f"Forbidden import {alias.name!r} in CAD script. "
                        "Only allowlisted CAD/math modules (build123d, bd_warehouse, "
                        "harness.cad_lib, library, math, json, pathlib, numpy, shapely, "
                        "manifold3d, trimesh, OCP, etc.) are permitted."
                    )
        elif isinstance(node, ast.ImportFrom):
            if node.level != 0:
                return "Relative imports are forbidden in CAD scripts (fail-closed)."
            mod = node.module or ""
            if mod == "harness":
                for alias in node.names:
                    if alias.name == "*" or alias.name not in ALLOWED_HARNESS_CAD_SUBMODULES:
                        return (
                            f"Forbidden import 'from harness import {alias.name}' in CAD script."
                        )
            elif not is_allowed_cad_module(mod):
                return (
                    f"Forbidden import from {mod!r} in CAD script. "
                    "Network, hardware printer, keyring, subprocess, and filesystem-destruction "
                    "modules are prohibited inside build_cad_iteration."
                )
            else:
                for alias in node.names:
                    imported = alias.name
                    if (
                        imported in FORBIDDEN_CAD_IMPORTED_NAMES
                        or imported in FORBIDDEN_CAD_CALL_NAMES
                        or imported in FORBIDDEN_CAD_DUNDER_ATTRS
                        or imported in FORBIDDEN_CAD_METHOD_CALLS
                        or (imported.startswith("_") and mod != "__future__")
                    ):
                        return (
                            f"Forbidden import 'from {mod} import {imported}' in CAD script "
                            "(unsafe re-exported module/symbol blocked fail-closed)."
                        )
                    if imported == "*" and mod not in {"build123d", "math"}:
                        return (
                            f"Forbidden wildcard import 'from {mod} import *' in CAD script."
                        )
        elif isinstance(node, ast.Name):
            if node.id in {"__import__", "__builtins__"}:
                return f"Forbidden builtin reference {node.id!r} in CAD script."
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_CAD_DUNDER_ATTRS:
                return f"Forbidden reflection attribute {node.attr!r} in CAD script."
            if node.attr in FORBIDDEN_CAD_MODULE_ATTRS:
                return f"Forbidden module attribute access '.{node.attr}' in CAD script."
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CAD_CALL_NAMES:
                return f"Forbidden call {node.func.id}() in CAD script."
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr in FORBIDDEN_CAD_METHOD_CALLS
            ):
                return f"Forbidden call .{node.func.attr}() in CAD script."

    return None


def resolve_cad_source_input(
    *,
    proj_dir: Path,
    preset: str | None,
    script_code: str | None,
    script_path: str | None,
    iteration: str | None,
    material: str,
) -> tuple[str | None, tuple[str, str] | None]:
    """Validate and load CAD script source BEFORE allocating any new iteration.

    Returns ``(source_code, None)`` when valid (``source_code`` may be ``None``
    when rebuilding an existing ``iteration`` from its on-disk ``model.py``), or
    ``(None, (error_code, error_message))`` on any validation failure.
    """
    if preset is not None:
        if preset != "p2s_calibration_coupon":
            return None, (
                "invalid_preset",
                f"Unsupported CAD preset {preset!r}; expected 'p2s_calibration_coupon'.",
            )
        source = (
            "from harness.cad_lib.coupons import build_p2s_calibration_coupon\n\n"
            f"def build_part(material={material!r}):\n"
            "    return build_p2s_calibration_coupon(material=material)\n"
        )
        return source, None

    if script_code is not None:
        if not script_code.strip():
            return None, ("invalid_script", "script_code must not be empty")
        return script_code, None

    if script_path is not None:
        raw_sp = Path(script_path)
        if "\x00" in script_path or "\\" in script_path:
            return None, ("invalid_script_path", f"Invalid script_path {script_path!r}")
        proj_real = Path(os.path.realpath(proj_dir))
        cand_sp = Path(
            os.path.realpath(raw_sp if raw_sp.is_absolute() else (proj_real / raw_sp))
        )
        if not cand_sp.is_relative_to(proj_real) or not cand_sp.is_file():
            return None, (
                "invalid_script_path",
                f"script_path {script_path!r} must exist inside the project directory",
            )
        rel_sp = cand_sp.relative_to(proj_real)
        if cand_sp.suffix.lower() != ".py" or any(p.startswith(".") for p in rel_sp.parts):
            return None, (
                "invalid_script_path",
                f"script_path {script_path!r} must be a non-hidden .py file inside project",
            )
        loaded = cand_sp.read_text(encoding="utf-8")
        if not loaded.strip():
            return None, ("invalid_script", f"script_path {script_path!r} is empty")
        return loaded, None

    if iteration is None:
        return None, (
            "missing_cad_script",
            "Provide script_code, script_path, preset='p2s_calibration_coupon', "
            "or an existing unlocked iteration with model.py.",
        )

    return None, None


def validate_project_shared_dir(proj_dir: Path) -> tuple[Path | None, str | None]:
    """Validate optional ``proj_dir / 'shared'`` helper directory via strict AST inspection.

    Returns:
    - ``(None, None)`` when ``proj_dir / 'shared'`` does not exist.
    - ``(shared_real, None)`` when ``shared/`` is contained inside ``proj_dir`` and EVERY
      ``.py`` module inside passes :func:`validate_cad_script_ast`.
    - ``(None, error_message)`` fail-closed on symlink escape, non-directory, unreadable file,
      or any AST sandbox violation.
    """
    shared_candidate = proj_dir / "shared"
    if not shared_candidate.exists() and not shared_candidate.is_symlink():
        return None, None

    proj_real = Path(os.path.realpath(proj_dir))
    if shared_candidate.is_symlink():
        return None, (
            "CAD sandbox rejected project 'shared' directory: symlinks are forbidden (fail-closed)."
        )
    if not shared_candidate.is_dir():
        return None, "CAD sandbox rejected project 'shared': expected a directory."

    shared_real = Path(os.path.realpath(shared_candidate))
    if not shared_real.is_relative_to(proj_real):
        return None, (
            "CAD sandbox rejected project 'shared' directory outside project root (fail-closed)."
        )

    for root_str, dirnames, filenames in os.walk(shared_real, followlinks=False):
        root_p = Path(root_str)
        for dname in list(dirnames):
            dp = root_p / dname
            if dp.is_symlink():
                return None, (
                    f"CAD sandbox rejected symlinked directory inside shared/: {dp.name!r}"
                )
            if dname == "__pycache__":
                dirnames.remove(dname)
        for fname in sorted(filenames):
            fp = root_p / fname
            if fp.is_symlink():
                return None, (
                    f"CAD sandbox rejected symlinked file inside shared/: {fp.name!r}"
                )
            if fp.suffix.lower() != ".py":
                continue
            fp_real = Path(os.path.realpath(fp))
            if not fp_real.is_relative_to(shared_real):
                return None, (
                    f"CAD sandbox rejected shared helper escaping shared/: {fp.name!r}"
                )
            try:
                source = fp_real.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError) as exc:
                return None, f"CAD sandbox failed to read shared helper {fp.name!r}: {exc}"
            ast_err = validate_cad_script_ast(source)
            if ast_err is not None:
                rel = fp_real.relative_to(shared_real)
                return None, f"CAD sandbox rejected shared/{rel}: {ast_err}"

    return shared_real, None


def get_harness_package_src_dir() -> Path:
    """Return the import root containing the installed ``harness`` package."""
    package_file = harness.__file__
    if not package_file:
        raise RuntimeError("Cannot determine harness package location (__file__ is unset)")
    return Path(package_file).resolve().parent.parent


def parse_runner_meta(stdout: str) -> dict[str, Any]:
    """Extract the trailing JSON summary emitted by ``cad_subprocess_worker``."""
    for line in reversed(stdout.splitlines()):
        stripped = line.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, dict):
                    return parsed
            except ValueError:
                continue
    return {}


def run_cad_subprocess(
    *,
    repo_root: Path,
    proj_dir: Path,
    iter_dir: Path,
    model_py: Path,
    material: str,
    part_materials: list[str] | None = None,
    part_slots: list[int] | None = None,
    center_xy: bool = True,
    part_colors_hex: list[str] | None = None,
    timeout_s: int = 120,
) -> CadSubprocessResult:
    """Execute ``model_py`` inside the isolated ``harness.cad_subprocess_worker`` process."""
    clamped_timeout = max(5, min(int(timeout_s), 300))

    shared_dir, shared_err = validate_project_shared_dir(proj_dir)
    if shared_err is not None:
        return CadSubprocessResult(
            ok=False,
            returncode=1,
            stderr=shared_err,
            exec_error=shared_err,
        )

    env = dict(os.environ)

    src_dir = get_harness_package_src_dir()
    base_pythonpath_parts = [str(src_dir)]
    repo_lib_parent = src_dir.parent
    if (repo_lib_parent / "library").is_dir():
        base_pythonpath_parts.append(str(repo_lib_parent))
    existing_py = env.get("PYTHONPATH", "")

    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["HARNESS_REPO_ROOT"] = str(repo_root)
    env["HARNESS_PROJECT_DIR"] = str(proj_dir)
    env["HARNESS_ITER_DIR"] = str(iter_dir)
    env["HARNESS_MODEL_PY"] = str(model_py)
    env["HARNESS_MATERIAL"] = material
    env["HARNESS_PART_MATERIALS"] = json.dumps(part_materials)
    env["HARNESS_PART_SLOTS"] = json.dumps(part_slots)
    env["HARNESS_CENTER_XY"] = "1" if center_xy else "0"
    env["HARNESS_PART_COLORS_HEX"] = json.dumps(part_colors_hex)

    try:
        with tempfile.TemporaryDirectory(prefix="harness-cad-tmp-") as cad_tmp:
            pythonpath_parts = list(base_pythonpath_parts)
            if shared_dir is not None:
                # Expose ONLY `from shared.<mod> import ...` via an isolated shim dir so
                # files like `shared/json.py` or `shared/math.py` cannot shadow stdlib modules.
                pkg_shim_root = Path(cad_tmp) / "_shared_pkg"
                pkg_shim_root.mkdir(parents=True, exist_ok=True)
                (pkg_shim_root / "shared").symlink_to(shared_dir, target_is_directory=True)
                pythonpath_parts.append(str(pkg_shim_root))
            if existing_py:
                pythonpath_parts.append(existing_py)
            env["PYTHONPATH"] = os.pathsep.join(pythonpath_parts)

            env["HARNESS_CAD_TMPDIR"] = cad_tmp
            env["TMPDIR"] = cad_tmp
            env["TEMP"] = cad_tmp
            env["TMP"] = cad_tmp
            proc = subprocess.run(
                [sys.executable, "-B", "-m", "harness.cad_subprocess_worker"],
                cwd=str(iter_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=clamped_timeout,
                check=False,
            )
    except subprocess.TimeoutExpired as exc:
        return CadSubprocessResult(
            ok=False,
            returncode=-1,
            stdout=exc.stdout.decode("utf-8", errors="replace")
            if isinstance(exc.stdout, bytes)
            else (exc.stdout or ""),
            stderr=exc.stderr.decode("utf-8", errors="replace")
            if isinstance(exc.stderr, bytes)
            else (exc.stderr or ""),
            timed_out=True,
        )
    except OSError as exc:
        return CadSubprocessResult(
            ok=False,
            returncode=-1,
            exec_error=str(exc),
        )

    runner_meta = parse_runner_meta(proc.stdout) if proc.returncode == 0 else {}
    return CadSubprocessResult(
        ok=proc.returncode == 0,
        returncode=proc.returncode,
        stdout=proc.stdout,
        stderr=proc.stderr,
        runner_meta=runner_meta,
    )


__all__ = [
    "ALLOWED_CAD_IMPORT_ROOTS",
    "ALLOWED_HARNESS_CAD_SUBMODULES",
    "FORBIDDEN_CAD_CALL_NAMES",
    "FORBIDDEN_CAD_DUNDER_ATTRS",
    "FORBIDDEN_CAD_IMPORTED_NAMES",
    "FORBIDDEN_CAD_METHOD_CALLS",
    "FORBIDDEN_CAD_MODULE_ATTRS",
    "CadSubprocessResult",
    "get_harness_package_src_dir",
    "is_allowed_cad_module",
    "parse_runner_meta",
    "resolve_cad_source_input",
    "run_cad_subprocess",
    "validate_cad_script_ast",
    "validate_project_shared_dir",
]
