"""Fail-closed static AST validation and sandboxed subprocess runner for CAD scripts.

Used by ``build_cad_iteration`` to enforce two-layer defense-in-depth:
1. Static AST allowlist (:func:`validate_cad_script_ast`) executed strictly BEFORE
   allocating a new ``iterations/vNNN/`` directory or writing ``model.py``.
2. Runtime ``sys.addaudithook`` isolation inside
   ``python -B -m harness.cad_subprocess_worker``.
"""

from __future__ import annotations

import ast
import contextlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import harness

SEATBELT_EXECUTABLE: Final[Path] = Path("/usr/bin/sandbox-exec")
WORKER_MAX_RSS_MIB: Final[int] = 4096
WORKER_RLIMIT_FSIZE_BYTES: Final[int] = 256 * 1024 * 1024
WORKER_RLIMIT_NOFILE: Final[int] = 256
_MACOS_SYSTEM_READ_SUBPATHS: Final[tuple[str, ...]] = (
    "/System",
    "/usr/lib",
    "/usr/share",
    "/Library/Preferences",
    "/Library/Apple",
    "/Library/Fonts",
    "/private/etc",
    "/etc",
    "/private/var/db/timezone",
    "/var/db/timezone",
    "/dev",
    "/opt/homebrew",
    "/usr/local/lib",
)
_LINUX_SYSTEM_READ_SUBPATHS: Final[tuple[str, ...]] = (
    "/usr/lib",
    "/usr/lib64",
    "/usr/share",
    "/lib",
    "/lib64",
    "/etc",
    "/dev",
    "/proc/self",
)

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
        "py_gearworks",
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
    rss_exceeded: bool = False
    peak_rss_mib: float | None = None
    sandbox_backend: str = "audit_hook"
    exec_error: str | None = None
    runner_meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MonitoredSubprocessResult:
    """Outcome of a wall-clock and RSS-monitored worker subprocess."""

    returncode: int
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False
    rss_exceeded: bool = False
    peak_rss_mib: float | None = None
    exec_error: str | None = None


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


def is_seatbelt_available() -> bool:
    """Return True iff running on macOS with ``/usr/bin/sandbox-exec`` present."""
    return sys.platform == "darwin" and SEATBELT_EXECUTABLE.is_file()


def _seatbelt_escape(raw: str) -> str:
    if any(ch in raw for ch in ("\x00", "\n", "\r")):
        raise ValueError(f"Unsafe control character in Seatbelt path: {raw!r}")
    return raw.replace("\\", "\\\\").replace('"', '\\"')


def _path_variants(path: Path | str) -> list[str]:
    """Return deduplicated absolute and ``realpath`` forms (handles macOS ``/var`` symlinks)."""
    raw = os.fsdecode(path)
    abs_p = os.path.abspath(raw)
    real_p = os.path.realpath(raw)
    variants: list[str] = []
    for cand in (real_p, abs_p):
        cleaned = cand.rstrip("/") if cand != "/" else "/"
        if cleaned and cleaned not in variants:
            variants.append(cleaned)
    return variants


def collect_python_runtime_read_roots() -> list[str]:
    """Return deduplicated Python runtime, virtualenv, and OS system read roots."""
    roots: list[str] = []
    seen: set[str] = set()

    def _add(p: str | Path) -> None:
        for variant in _path_variants(p):
            if variant not in seen:
                seen.add(variant)
                roots.append(variant)

    sys_roots = (
        _MACOS_SYSTEM_READ_SUBPATHS if sys.platform == "darwin" else _LINUX_SYSTEM_READ_SUBPATHS
    )
    for sys_root in sys_roots:
        _add(sys_root)

    for py_root in (
        sys.prefix,
        sys.base_prefix,
        sys.exec_prefix,
        sys.base_exec_prefix,
        Path(sys.executable).parent,
        Path(os.path.realpath(sys.executable)).parent,
    ):
        _add(py_root)

    return roots


def build_seatbelt_profile(
    *,
    write_dirs: Sequence[Path | str],
    read_dirs: Sequence[Path | str],
    read_files: Sequence[Path | str] = (),
    deny_write_dirs: Sequence[Path | str] = (),
    executable: Path | str | None = None,
) -> str:
    """Build a strict macOS Seatbelt (``sandbox-exec``) Scheme profile for CAD/TopOpt workers."""
    exe = executable if executable is not None else sys.executable
    exe_literals = _path_variants(exe)

    read_subpaths: list[str] = []
    seen_reads: set[str] = set()
    for base in (*collect_python_runtime_read_roots(), *read_dirs):
        for variant in _path_variants(base):
            if variant != "/" and variant not in seen_reads:
                seen_reads.add(variant)
                read_subpaths.append(variant)

    read_file_literals: list[str] = []
    seen_files: set[str] = set()
    for fpath in read_files:
        for variant in _path_variants(fpath):
            if variant not in seen_files:
                seen_files.add(variant)
                read_file_literals.append(variant)

    write_subpaths: list[str] = []
    seen_writes: set[str] = set()
    for wdir in write_dirs:
        for variant in _path_variants(wdir):
            if variant != "/" and variant not in seen_writes:
                seen_writes.add(variant)
                write_subpaths.append(variant)

    deny_writes: list[str] = []
    seen_denies: set[str] = set()
    for ddir in deny_write_dirs:
        for variant in _path_variants(ddir):
            if variant != "/" and variant not in seen_denies:
                seen_denies.add(variant)
                deny_writes.append(variant)

    lines: list[str] = [
        "(version 1)",
        "(deny default)",
        "(deny network*)",
        "(deny process-fork)",
        "(allow process-exec",
        *(f'    (literal "{_seatbelt_escape(p)}")' for p in exe_literals),
        ")",
        "(allow process-info* (target self))",
        "(allow signal (target self))",
        "(allow sysctl-read)",
        "(allow mach-lookup)",
        "(allow file-map-executable)",
        "(allow file-read-metadata)",
        "(allow file-read*",
        '    (literal "/")',
        *(f'    (subpath "{_seatbelt_escape(p)}")' for p in read_subpaths),
        *(f'    (literal "{_seatbelt_escape(p)}")' for p in read_file_literals),
        ")",
        "(allow file-write*",
        *(f'    (subpath "{_seatbelt_escape(p)}")' for p in write_subpaths),
        '    (literal "/dev/null")',
        ")",
    ]
    if deny_writes:
        lines.extend(
            [
                "(deny file-write*",
                *(f'    (subpath "{_seatbelt_escape(p)}")' for p in deny_writes),
                ")",
            ]
        )
    return "\n".join(lines) + "\n"


def stage_readonly_calibration_root(repo_root: Path, work_tmp: Path) -> Path:
    """Create a staged read-only ``<work_tmp>/_staged_root/workshop/printer-calibration.json``."""
    staged_root = Path(os.path.realpath(work_tmp)) / "_staged_root"
    staged_ws = staged_root / "workshop"
    staged_ws.mkdir(parents=True, exist_ok=True)
    src_cal = Path(os.path.realpath(repo_root)) / "workshop" / "printer-calibration.json"
    if src_cal.is_file():
        dst_cal = staged_ws / "printer-calibration.json"
        shutil.copy2(src_cal, dst_cal)
        os.chmod(dst_cal, 0o444)
    return staged_root


def build_sandbox_env(
    *,
    work_tmp: Path,
    pythonpath_parts: Sequence[str],
    staged_repo_root: Path,
    read_roots: Sequence[str],
    read_files: Sequence[str] = (),
    rlimit_cpu_s: int = 120,
    extra_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Construct a strict minimal environment allowlist for isolated CAD/TopOpt workers."""
    real_tmp = os.path.realpath(work_tmp)
    env: dict[str, str] = {
        "HOME": real_tmp,
        "TMPDIR": real_tmp,
        "TEMP": real_tmp,
        "TMP": real_tmp,
        "PATH": "/usr/bin:/bin",
        "PYTHONPATH": os.pathsep.join(pythonpath_parts),
        "OMP_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "NUMEXPR_NUM_THREADS": "4",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "LC_ALL": "C.UTF-8",
        "LANG": "C.UTF-8",
        "HARNESS_REPO_ROOT": os.path.realpath(staged_repo_root),
        "HARNESS_CAD_TMPDIR": real_tmp,
        "HARNESS_RLIMIT_CPU_S": str(max(5, int(rlimit_cpu_s))),
        "HARNESS_SANDBOX_READ_ROOTS": json.dumps(list(read_roots)),
        "HARNESS_SANDBOX_READ_FILES": json.dumps(list(read_files)),
    }
    if extra_env:
        env.update(extra_env)
    return env


def apply_worker_rlimits(
    *,
    cpu_seconds: int = 120,
    fsize_bytes: int = WORKER_RLIMIT_FSIZE_BYTES,
    nofile: int = WORKER_RLIMIT_NOFILE,
) -> None:
    """Apply safe POSIX resource limits inside CAD/TopOpt worker processes.

    Sets ONLY ``RLIMIT_CPU``, ``RLIMIT_FSIZE`` (256 MiB), and ``RLIMIT_NOFILE`` (256).
    Intentionally NEVER touches ``RLIMIT_NPROC`` or ``RLIMIT_AS`` (unsafe on Apple Silicon).
    """
    try:
        import resource
    except ImportError:
        return

    def _cap(limit_const: int, target: int) -> None:
        try:
            _soft, hard = resource.getrlimit(limit_const)
            capped = target if hard == resource.RLIM_INFINITY else min(target, hard)
            if capped > 0:
                resource.setrlimit(limit_const, (capped, capped))
        except (OSError, ValueError):
            pass

    _cap(resource.RLIMIT_CPU, max(5, int(cpu_seconds)))
    _cap(resource.RLIMIT_FSIZE, max(1024 * 1024, int(fsize_bytes)))
    _cap(resource.RLIMIT_NOFILE, max(64, int(nofile)))


def get_process_rss_kib(pid: int) -> int | None:
    """Return resident set size (RSS) in KiB via ``/proc/<pid>/status`` or ``ps -o rss=``."""
    proc_status = Path(f"/proc/{pid}/status")
    if proc_status.is_file():
        try:
            for line in proc_status.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1])
        except (OSError, ValueError):
            pass

    ps_bin = shutil.which("ps") or "/bin/ps"
    try:
        proc = subprocess.run(
            [ps_bin, "-o", "rss=", "-p", str(pid)],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    raw = proc.stdout.strip()
    if not raw:
        return None
    try:
        return int(raw.splitlines()[0].strip())
    except ValueError:
        return None


def run_monitored_subprocess(
    cmd: Sequence[str],
    *,
    cwd: str | Path,
    env: Mapping[str, str],
    timeout_s: float,
    max_rss_mib: int = WORKER_MAX_RSS_MIB,
    poll_interval_s: float = 0.15,
) -> MonitoredSubprocessResult:
    """Run ``cmd`` with parent wall-clock timeout and RSS memory watchdog (default 4 GiB)."""
    try:
        proc = subprocess.Popen(
            list(cmd),
            cwd=str(cwd),
            env=dict(env),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except OSError as exc:
        return MonitoredSubprocessResult(returncode=-1, exec_error=str(exc))

    stdout_chunks: list[bytes] = []
    stderr_chunks: list[bytes] = []

    def _drain(stream: Any, sink: list[bytes]) -> None:
        try:
            while True:
                chunk = stream.read(65536)
                if not chunk:
                    break
                sink.append(chunk)
        finally:
            with contextlib.suppress(OSError):
                stream.close()

    t_out = threading.Thread(target=_drain, args=(proc.stdout, stdout_chunks), daemon=True)
    t_err = threading.Thread(target=_drain, args=(proc.stderr, stderr_chunks), daemon=True)
    t_out.start()
    t_err.start()

    deadline = time.monotonic() + max(1.0, float(timeout_s))
    max_rss_kib = max(1, int(max_rss_mib)) * 1024
    peak_rss_kib = 0
    timed_out = False
    rss_exceeded = False
    exec_error: str | None = None

    try:
        while proc.poll() is None:
            rss_kib = get_process_rss_kib(proc.pid)
            if rss_kib is not None:
                peak_rss_kib = max(peak_rss_kib, rss_kib)
                if rss_kib > max_rss_kib:
                    rss_exceeded = True
                    exec_error = (
                        f"Worker exceeded RSS limit ({rss_kib / 1024.0:.1f} MiB > "
                        f"{max_rss_mib} MiB)"
                    )
                    proc.kill()
                    break
            if time.monotonic() >= deadline:
                timed_out = True
                proc.kill()
                break
            time.sleep(min(poll_interval_s, max(0.02, deadline - time.monotonic())))
    finally:
        if proc.poll() is None:
            proc.kill()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        t_out.join(timeout=5.0)
        t_err.join(timeout=5.0)

    stdout_text = b"".join(stdout_chunks).decode("utf-8", errors="replace")
    stderr_text = b"".join(stderr_chunks).decode("utf-8", errors="replace")
    peak_mib = round(peak_rss_kib / 1024.0, 2) if peak_rss_kib > 0 else None
    rc = proc.returncode if proc.returncode is not None else -1
    if timed_out or rss_exceeded:
        rc = -1
    return MonitoredSubprocessResult(
        returncode=rc,
        stdout=stdout_text,
        stderr=stderr_text,
        timed_out=timed_out,
        rss_exceeded=rss_exceeded,
        peak_rss_mib=peak_mib,
        exec_error=exec_error,
    )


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
    parameters: Mapping[str, Any] | None = None,
    timeout_s: int = 120,
    max_rss_mib: int = WORKER_MAX_RSS_MIB,
    use_seatbelt: bool | None = None,
) -> CadSubprocessResult:
    """Execute ``model_py`` inside the OS-sandboxed ``harness.cad_subprocess_worker`` process."""
    clamped_timeout = max(5, min(int(timeout_s), 300))
    try:
        parameters_json = json.dumps(dict(parameters or {}), allow_nan=False)
    except (TypeError, ValueError, RecursionError) as exc:
        message = f"CAD parameters must be a JSON object with finite values: {exc}"
        return CadSubprocessResult(ok=False, returncode=1, stderr=message, exec_error=message)

    shared_dir, shared_err = validate_project_shared_dir(proj_dir)
    if shared_err is not None:
        return CadSubprocessResult(
            ok=False,
            returncode=1,
            stderr=shared_err,
            exec_error=shared_err,
        )

    src_dir = get_harness_package_src_dir()
    repo_lib_dir = src_dir.parent / "library"
    real_iter_dir = Path(os.path.realpath(iter_dir))
    real_model_py = Path(os.path.realpath(model_py))

    seatbelt_enabled = is_seatbelt_available() if use_seatbelt is None else (
        bool(use_seatbelt) and is_seatbelt_available()
    )

    with (
        tempfile.TemporaryDirectory(prefix="harness-cad-tmp-") as cad_tmp_raw,
        tempfile.TemporaryDirectory(prefix="harness-sb-") as sb_dir_raw,
    ):
        cad_tmp = Path(os.path.realpath(cad_tmp_raw))
        sb_dir = Path(os.path.realpath(sb_dir_raw))
        # Stage read-only calibration OUTSIDE cad_tmp so neither Seatbelt nor audit hook
        # permits writes anywhere under staged_root.
        staged_root = stage_readonly_calibration_root(repo_root, sb_dir)

        pythonpath_parts = [os.path.realpath(src_dir)]
        read_dirs: list[Path | str] = [
            src_dir,
            real_iter_dir,
            iter_dir,
            cad_tmp,
            staged_root,
        ]
        if repo_lib_dir.is_dir():
            lib_shim_root = cad_tmp / "_library_pkg"
            lib_shim_root.mkdir(parents=True, exist_ok=True)
            (lib_shim_root / "library").symlink_to(
                os.path.realpath(repo_lib_dir), target_is_directory=True
            )
            pythonpath_parts.append(str(lib_shim_root))
            read_dirs.append(repo_lib_dir)

        if shared_dir is not None:
            # Expose ONLY `from shared.<mod> import ...` via an isolated shim dir so
            # files like `shared/json.py` or `shared/math.py` cannot shadow stdlib modules.
            pkg_shim_root = cad_tmp / "_shared_pkg"
            pkg_shim_root.mkdir(parents=True, exist_ok=True)
            (pkg_shim_root / "shared").symlink_to(shared_dir, target_is_directory=True)
            pythonpath_parts.append(str(pkg_shim_root))
            read_dirs.append(shared_dir)

        all_read_roots = list(
            dict.fromkeys(
                [
                    *collect_python_runtime_read_roots(),
                    *(v for d in read_dirs for v in _path_variants(d)),
                ]
            )
        )
        read_files = _path_variants(real_model_py)

        env = build_sandbox_env(
            work_tmp=cad_tmp,
            pythonpath_parts=pythonpath_parts,
            staged_repo_root=staged_root,
            read_roots=all_read_roots,
            read_files=read_files,
            rlimit_cpu_s=clamped_timeout,
            extra_env={
                "HARNESS_ITER_DIR": str(real_iter_dir),
                "HARNESS_MODEL_PY": str(real_model_py),
                "HARNESS_MATERIAL": material,
                "HARNESS_CAD_PARAMETERS": parameters_json,
                "HARNESS_PART_MATERIALS": json.dumps(part_materials),
                "HARNESS_PART_SLOTS": json.dumps(part_slots),
                "HARNESS_CENTER_XY": "1" if center_xy else "0",
                "HARNESS_PART_COLORS_HEX": json.dumps(part_colors_hex),
            },
        )

        worker_cmd = [sys.executable, "-B", "-m", "harness.cad_subprocess_worker"]
        sandbox_backend = "audit_hook"
        if seatbelt_enabled:
            sb_profile = build_seatbelt_profile(
                write_dirs=(real_iter_dir, iter_dir, cad_tmp),
                read_dirs=read_dirs,
                read_files=(real_model_py,),
                deny_write_dirs=(staged_root,),
                executable=sys.executable,
            )
            sb_path = Path(sb_dir_raw) / "cad_worker.sb"
            sb_path.write_text(sb_profile, encoding="utf-8")
            cmd = [str(SEATBELT_EXECUTABLE), "-f", str(sb_path), *worker_cmd]
            sandbox_backend = "seatbelt+audit_hook"
        else:
            cmd = worker_cmd

        mon = run_monitored_subprocess(
            cmd,
            cwd=real_iter_dir,
            env=env,
            timeout_s=clamped_timeout,
            max_rss_mib=max_rss_mib,
        )

    runner_meta = (
        parse_runner_meta(mon.stdout)
        if mon.returncode == 0 and not mon.timed_out and not mon.rss_exceeded
        else {}
    )
    return CadSubprocessResult(
        ok=mon.returncode == 0 and not mon.timed_out and not mon.rss_exceeded,
        returncode=mon.returncode,
        stdout=mon.stdout,
        stderr=mon.stderr,
        timed_out=mon.timed_out,
        rss_exceeded=mon.rss_exceeded,
        peak_rss_mib=mon.peak_rss_mib,
        sandbox_backend=sandbox_backend,
        exec_error=mon.exec_error,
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
    "SEATBELT_EXECUTABLE",
    "WORKER_MAX_RSS_MIB",
    "WORKER_RLIMIT_FSIZE_BYTES",
    "WORKER_RLIMIT_NOFILE",
    "CadSubprocessResult",
    "MonitoredSubprocessResult",
    "apply_worker_rlimits",
    "build_sandbox_env",
    "build_seatbelt_profile",
    "collect_python_runtime_read_roots",
    "get_harness_package_src_dir",
    "get_process_rss_kib",
    "is_allowed_cad_module",
    "is_seatbelt_available",
    "parse_runner_meta",
    "resolve_cad_source_input",
    "run_cad_subprocess",
    "run_monitored_subprocess",
    "stage_readonly_calibration_root",
    "validate_cad_script_ast",
    "validate_project_shared_dir",
]
