"""Fast unit tests for ``harness.cad_sandbox`` and ``harness.cad_subprocess_worker``."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from harness.cad_sandbox import (
    get_harness_package_src_dir,
    is_allowed_cad_module,
    parse_runner_meta,
    resolve_cad_source_input,
    run_cad_subprocess,
    validate_cad_script_ast,
)
from harness.cad_subprocess_worker import (
    _BLOCKED_NET_EVENTS,
    _BLOCKED_PROC_EVENTS,
    _BLOCKED_UNSCOPED_FS_EVENTS,
    _MUTATING_FS_EVENTS,
    _WRITE_FLAGS,
    _cad_audit_hook,
    _invoke_builder_fn,
    _path_is_allowed_write,
    make_cad_audit_hook,
)
from harness.config import IterationFiles


def test_builder_parameters_are_explicit_opt_in() -> None:
    def legacy(**kwargs: str) -> dict[str, str]:
        return kwargs

    def current(*, parameters: dict[str, Any]) -> dict[str, Any]:
        return parameters

    parameters = {"dimensions": {"gap_mm": 28.0}}
    assert _invoke_builder_fn(legacy, material="pla_basic", parameters=parameters) == {
        "material": "pla_basic"
    }
    assert _invoke_builder_fn(current, material="pla_basic", parameters=parameters) == parameters
    assert _invoke_builder_fn(current, material="pla_basic") == {}


class TestAstSandboxValidator:
    """Direct unit tests for static AST allowlist validation (zero subprocess overhead)."""

    @pytest.mark.parametrize(
        "module_name",
        [
            "math",
            "build123d",
            "bd_warehouse.fastener",
            "harness.cad_lib.joints",
            "harness.config",
            "harness.contracts",
            "library",
            "library.profiles",
            "numpy.linalg",
            "shapely.geometry",
            "OCP.BRepPrimAPI",
        ],
    )
    def test_allowed_cad_modules(self, module_name: str) -> None:
        assert is_allowed_cad_module(module_name) is True

    @pytest.mark.parametrize(
        "module_name",
        [
            "",
            "os",
            "sys",
            "subprocess",
            "socket",
            "httpx",
            "ftplib",
            "keyring",
            "shutil",
            "paho.mqtt.client",
            "harness",
            "harness.printer.p2s_adapter",
            "harness.guards.lock_guard",
            "harness.mcp_server",
            "harness.project",
            "numpy.ctypeslib",
            "numpy.f2py",
            "scipy.io",
        ],
    )
    def test_disallowed_cad_modules(self, module_name: str) -> None:
        assert is_allowed_cad_module(module_name) is False

    def test_accepts_valid_parametric_script(self) -> None:
        code = (
            "from __future__ import annotations\n"
            "import math\n"
            "import build123d as bd\n"
            "from harness.cad_lib.joints import apply_bottom_chamfer\n"
            "from harness import cad_lib, contracts\n"
            "def build_part(material='pla_basic'):\n"
            "    return apply_bottom_chamfer(bd.Box(20, 20, 10), chamfer_mm=0.4)\n"
        )
        assert validate_cad_script_ast(code) is None

    @pytest.mark.parametrize(
        ("bad_code", "expected_fragment"),
        [
            ("x = 1\x00", "NUL byte"),
            ("def broken(:", "syntax validation"),
            ("import os\n", "Forbidden import 'os'"),
            ("import subprocess\n", "Forbidden import 'subprocess'"),
            ("import paho.mqtt.client\n", "Forbidden import 'paho.mqtt.client'"),
            ("from . import sibling\n", "Relative imports are forbidden"),
            ("from harness import project\n", "Forbidden import 'from harness import project'"),
            ("from harness import *\n", "Forbidden import 'from harness import *'"),
            (
                "from harness.printer.p2s_adapter import BambuP2SLanAdapter\n",
                "Forbidden import from 'harness.printer.p2s_adapter'",
            ),
            ("x = __builtins__\n", "Forbidden builtin reference '__builtins__'"),
            ("x = ().__class__.__base__.__subclasses__()\n", "Forbidden reflection attribute"),
            ("x = build_part.__globals__\n", "Forbidden reflection attribute '__globals__'"),
            ("eval('1+1')\n", "Forbidden call eval()"),
            ("exec('pass')\n", "Forbidden call exec()"),
            ("compile('1', '<x>', 'eval')\n", "Forbidden call compile()"),
            ("breakpoint()\n", "Forbidden call breakpoint()"),
            ("from pathlib import Path\nPath('a').unlink()\n", "Forbidden call .unlink()"),
            ("obj.rmtree('x')\n", "Forbidden call .rmtree()"),
            ("obj.system('id')\n", "Forbidden call .system()"),
            # Phase 2A sandbox hardening: re-exported stdlib modules & module attrs
            ("from pathlib import os\n", "Forbidden import 'from pathlib import os'"),
            ("from pathlib import sys\n", "Forbidden import 'from pathlib import sys'"),
            ("from pathlib import *\n", "Forbidden wildcard import"),
            ("from numpy import ctypeslib\n", "Forbidden import 'from numpy import ctypeslib'"),
            ("import numpy.ctypeslib\n", "Forbidden import 'numpy.ctypeslib'"),
            ("from json import _default_decoder\n", "Forbidden import 'from json import"),
            ("import pathlib\npathlib.os.open('/tmp', 0)\n", "Forbidden module attribute access"),
        ],
    )
    def test_rejects_forbidden_scripts(self, bad_code: str, expected_fragment: str) -> None:
        err = validate_cad_script_ast(bad_code)
        assert err is not None
        assert expected_fragment in err


class TestAuditHookAndPathContainment:
    """Direct unit tests for ``_path_is_allowed_write`` and ``_cad_audit_hook``."""

    def test_path_is_allowed_write_rules(self, tmp_path: Path) -> None:
        iter_dir = tmp_path / "projects" / "demo" / "iterations" / "v002"
        locked_v1 = tmp_path / "projects" / "demo" / "iterations" / "v001"
        cad_tmp = tmp_path / "cad_tmp"
        iter_dir.mkdir(parents=True)
        locked_v1.mkdir(parents=True)
        cad_tmp.mkdir(parents=True)

        roots = (str(iter_dir), str(cad_tmp))

        # Allowed targets: file descriptor ints, /dev/null, inside iter_dir, inside cad_tmp
        assert _path_is_allowed_write(3, roots) is True
        assert _path_is_allowed_write("/dev/null", roots) is True
        assert _path_is_allowed_write(iter_dir, roots) is True
        assert _path_is_allowed_write(iter_dir / "model.step", roots) is True
        assert _path_is_allowed_write(str(cad_tmp / "scratch.bin").encode("utf-8"), roots) is True

        # Denied targets: sibling locked iteration, traversal, symlink escape, NUL byte, bad types
        assert _path_is_allowed_write(locked_v1 / "model.py", roots) is False
        assert _path_is_allowed_write(iter_dir / ".." / "v001" / "model.py", roots) is False
        assert _path_is_allowed_write(tmp_path / "outside.txt", roots) is False
        assert _path_is_allowed_write(f"{iter_dir}/bad\x00name.step", roots) is False
        assert _path_is_allowed_write(object(), roots) is False

        # Prefix-collision trap: v002_evil must NOT match root v002!
        prefix_twin = tmp_path / "projects" / "demo" / "iterations" / "v002_evil"
        prefix_twin.mkdir(parents=True)
        assert _path_is_allowed_write(prefix_twin / "pwn.step", roots) is False

        # Symlink inside iter_dir pointing outside iter_dir must be denied
        escape_link = iter_dir / "escape.step"
        escape_link.symlink_to(locked_v1 / "model.py")
        assert _path_is_allowed_write(escape_link, roots) is False

    def test_make_cad_audit_hook_blocks_net_proc_and_outside_writes(self, tmp_path: Path) -> None:
        iter_dir = tmp_path / "v002"
        outside_dir = tmp_path / "v001"
        iter_dir.mkdir()
        outside_dir.mkdir()
        hook = make_cad_audit_hook((str(iter_dir),))

        # Network events blocked
        for net_event in _BLOCKED_NET_EVENTS:
            with pytest.raises(PermissionError, match="network operation"):
                hook(net_event, ("127.0.0.1", 8883))

        # Process execution events blocked
        for proc_event in _BLOCKED_PROC_EVENTS:
            with pytest.raises(PermissionError, match="process execution"):
                hook(proc_event, ("/bin/sh",))

        # Read-only open outside iter_dir is allowed (e.g. reading workshop calibration / stdlib)
        hook("open", (str(outside_dir / "state.json"), "r", 0))

        # Write open outside iter_dir via mode or flags is blocked
        for bad_mode in ("w", "wb", "a", "x", "r+"):
            with pytest.raises(PermissionError, match="write outside iteration dir"):
                hook("open", (str(outside_dir / "model.py"), bad_mode, 0))

        with pytest.raises(PermissionError, match="write outside iteration dir"):
            hook("open", (str(outside_dir / "model.py"), None, os.O_WRONLY | os.O_CREAT))

        # Write open inside iter_dir is permitted
        hook("open", (str(iter_dir / "model.step"), "wb", _WRITE_FLAGS))

        # Mutating FS events outside iter_dir are blocked; inside iter_dir are permitted
        for fs_event in _MUTATING_FS_EVENTS:
            with pytest.raises(PermissionError, match=f"denied {fs_event}"):
                hook(fs_event, (str(outside_dir / "model.py"),))
            hook(fs_event, (str(iter_dir / "temp.step"),))

        # Unscoped FS events (chdir, fchmod, fchown, ftruncate) are always blocked
        for unscoped_ev in _BLOCKED_UNSCOPED_FS_EVENTS:
            with pytest.raises(PermissionError, match="unscoped filesystem operation"):
                hook(unscoped_ev, (str(iter_dir),))

        # Obtaining an outside directory fd via raw os.open is blocked (closes dir_fd pivot)
        with pytest.raises(PermissionError, match="directory open outside iteration dir"):
            hook("open", (str(outside_dir), None, os.O_RDONLY))

        # Using a non-negative dir_fd on mutating FS events is blocked
        with pytest.raises(PermissionError, match="using dir_fd=3"):
            hook("os.mkdir", ("sub", 0o755, 3))
        with pytest.raises(PermissionError, match="using dir_fd=4"):
            hook("os.remove", ("a.txt", 4))

    def test_module_level_audit_hook_fails_closed_with_empty_roots(self, tmp_path: Path) -> None:
        # With default empty _ALLOWED_ROOTS, any outside write is fail-closed denied
        with pytest.raises(PermissionError, match="CAD sandbox denied"):
            _cad_audit_hook("open", (str(tmp_path / "x.txt"), "w", 0))


class TestSandboxHelpersAndSubprocessWorker:
    """Verify source resolution, package-derived PYTHONPATH, and worker execution."""

    def test_resolve_cad_source_input_validates_before_allocation(self, tmp_path: Path) -> None:
        proj_dir = tmp_path / "proj"
        proj_dir.mkdir()
        (proj_dir / ".hidden.py").write_text("x = 1\n", encoding="utf-8")
        (proj_dir / "notes.md").write_text("# hi\n", encoding="utf-8")
        (proj_dir / "empty.py").write_text("   \n", encoding="utf-8")
        (proj_dir / "good.py").write_text("x = 42\n", encoding="utf-8")

        src, err = resolve_cad_source_input(
            proj_dir=proj_dir,
            preset="p2s_calibration_coupon",
            script_code=None,
            script_path=None,
            iteration=None,
            material="pla_basic",
        )
        assert err is None
        assert src is not None and "build_p2s_calibration_coupon" in src

        _, bad_preset = resolve_cad_source_input(
            proj_dir=proj_dir,
            preset="bogus",
            script_code=None,
            script_path=None,
            iteration=None,
            material="pla_basic",
        )
        assert bad_preset is not None and bad_preset[0] == "invalid_preset"

        _, bad_hidden = resolve_cad_source_input(
            proj_dir=proj_dir,
            preset=None,
            script_code=None,
            script_path=".hidden.py",
            iteration=None,
            material="pla_basic",
        )
        assert bad_hidden is not None and bad_hidden[0] == "invalid_script_path"

        _, bad_ext = resolve_cad_source_input(
            proj_dir=proj_dir,
            preset=None,
            script_code=None,
            script_path="notes.md",
            iteration=None,
            material="pla_basic",
        )
        assert bad_ext is not None and bad_ext[0] == "invalid_script_path"

        _, bad_empty = resolve_cad_source_input(
            proj_dir=proj_dir,
            preset=None,
            script_code=None,
            script_path="empty.py",
            iteration=None,
            material="pla_basic",
        )
        assert bad_empty is not None and bad_empty[0] == "invalid_script"

        loaded, ok_err = resolve_cad_source_input(
            proj_dir=proj_dir,
            preset=None,
            script_code=None,
            script_path="good.py",
            iteration=None,
            material="pla_basic",
        )
        assert ok_err is None and loaded == "x = 42\n"

    def test_package_src_dir_and_parse_runner_meta(self) -> None:
        src_dir = get_harness_package_src_dir()
        assert (src_dir / "harness" / "cad_subprocess_worker.py").is_file()
        assert parse_runner_meta('log line\n{"bbox_mm": [10, 20, 30]}\n') == {
            "bbox_mm": [10, 20, 30]
        }
        assert parse_runner_meta("no json here\n") == {}

    def test_run_cad_subprocess_works_with_temp_repo_root_and_blocks_escape(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Temp HARNESS_REPO_ROOT has NO src/ directory; package-derived PYTHONPATH must still work!
        temp_repo = tmp_path / "isolated_workspace"
        proj_dir = temp_repo / "projects" / "2026-12-09-demo"
        v1_dir = proj_dir / "iterations" / "v001"
        v2_dir = proj_dir / "iterations" / "v002"
        v1_dir.mkdir(parents=True)
        v2_dir.mkdir(parents=True)
        (v1_dir / "model.py").write_text("# locked\n", encoding="utf-8")

        monkeypatch.setenv("HARNESS_REPO_ROOT", str(temp_repo))

        # 1. Escape attempt from v002 into ../v001 MUST fail with audit-hook PermissionError
        bad_script = v2_dir / IterationFiles.MODEL_PY
        bad_script.write_text(
            "from pathlib import Path\nPath('../v001/model.py').write_text('# PWNED\\n')\n",
            encoding="utf-8",
        )
        res_bad = run_cad_subprocess(
            repo_root=temp_repo,
            proj_dir=proj_dir,
            iter_dir=v2_dir,
            model_py=bad_script,
            material="pla_basic",
            timeout_s=30,
        )
        assert res_bad.ok is False
        assert "CAD sandbox denied" in res_bad.stderr
        assert (v1_dir / "model.py").read_text(encoding="utf-8") == "# locked\n"

        # 1b. dir_fd escape and outside Path.mkdir MUST both be blocked at runtime too!
        outside_file = temp_repo / "dir_fd_escaped.txt"
        dir_fd_script = v2_dir / IterationFiles.MODEL_PY
        dir_fd_script.write_text(
            "import os\n"
            f"fd = os.open({str(temp_repo)!r}, os.O_RDONLY)\n"
            "wfd = os.open('dir_fd_escaped.txt', os.O_WRONLY | os.O_CREAT, 0o644, dir_fd=fd)\n"
            "os.write(wfd, b'pwn')\n",
            encoding="utf-8",
        )
        res_dirfd = run_cad_subprocess(
            repo_root=temp_repo,
            proj_dir=proj_dir,
            iter_dir=v2_dir,
            model_py=dir_fd_script,
            material="pla_basic",
            timeout_s=30,
        )
        assert res_dirfd.ok is False
        assert "CAD sandbox denied" in res_dirfd.stderr
        assert not outside_file.exists()

        outside_dir_target = temp_repo / "escaped_mkdir"
        mkdir_script = v2_dir / IterationFiles.MODEL_PY
        mkdir_script.write_text(
            f"from pathlib import Path\nPath({str(outside_dir_target)!r}).mkdir()\n",
            encoding="utf-8",
        )
        res_mkdir = run_cad_subprocess(
            repo_root=temp_repo,
            proj_dir=proj_dir,
            iter_dir=v2_dir,
            model_py=mkdir_script,
            material="pla_basic",
            timeout_s=30,
        )
        assert res_mkdir.ok is False
        assert "CAD sandbox denied" in res_mkdir.stderr
        assert not outside_dir_target.exists()

        # 2. Legitimate script writing in v002 succeeds even under temp HARNESS_REPO_ROOT
        ok_script = v2_dir / IterationFiles.MODEL_PY
        ok_script.write_text(
            "from pathlib import Path\n"
            "for name in ('model.step', 'model.3mf', 'preview.glb'):\n"
            "    Path(name).write_bytes(b'ok')\n"
            "print('{\"solid_count\": 1}')\n",
            encoding="utf-8",
        )
        res_ok = run_cad_subprocess(
            repo_root=temp_repo,
            proj_dir=proj_dir,
            iter_dir=v2_dir,
            model_py=ok_script,
            material="pla_basic",
            timeout_s=30,
        )
        assert res_ok.ok is True, res_ok.stderr
        assert res_ok.runner_meta == {"solid_count": 1}
        assert (v2_dir / "model.step").read_bytes() == b"ok"

    def test_shared_dir_does_not_shadow_stdlib_modules(self, tmp_path: Path) -> None:
        """shared/ is exposed ONLY via pkg_shim_root (`shared.*`), never ahead of stdlib."""
        temp_repo = tmp_path / "isolated_workspace"
        proj_dir = temp_repo / "projects" / "2026-12-10-shared-shadow"
        shared_dir = proj_dir / "shared"
        v1_dir = proj_dir / "iterations" / "v001"
        shared_dir.mkdir(parents=True)
        v1_dir.mkdir(parents=True)

        # Create AST-valid shared helpers named after stdlib modules `json` and `math`.
        (shared_dir / "json.py").write_text(
            "SENTINEL = 'from_shared_json'\n"
            "def dumps(*_args, **_kwargs):\n"
            "    raise RuntimeError('stdlib json was shadowed by shared/json.py!')\n",
            encoding="utf-8",
        )
        (shared_dir / "math.py").write_text(
            "SHADOW_VALUE = 999.0\n",
            encoding="utf-8",
        )

        script = v1_dir / IterationFiles.MODEL_PY
        script.write_text(
            "import json\n"
            "import math\n"
            "from pathlib import Path\n"
            "from shared.json import SENTINEL\n"
            "from shared.math import SHADOW_VALUE\n"
            "assert json.loads(json.dumps({'s': SENTINEL})) == {'s': 'from_shared_json'}\n"
            "assert abs(math.pi - 3.14159265) < 1e-5\n"
            "assert SHADOW_VALUE == 999.0\n"
            "for name in ('model.step', 'model.3mf', 'preview.glb'):\n"
            "    Path(name).write_bytes(b'ok')\n"
            "print(json.dumps({'solid_count': 1, 'sentinel': SENTINEL}))\n",
            encoding="utf-8",
        )
        assert validate_cad_script_ast(script.read_text(encoding="utf-8")) is None

        res = run_cad_subprocess(
            repo_root=temp_repo,
            proj_dir=proj_dir,
            iter_dir=v1_dir,
            model_py=script,
            material="pla_basic",
            timeout_s=30,
        )
        assert res.ok is True, res.stderr
        assert res.runner_meta == {"solid_count": 1, "sentinel": "from_shared_json"}


def test_mcp_tool_handlers_are_directly_callable_plain_functions(tmp_path: Path) -> None:
    """Verify tool handlers are top-level functions (not closures trapped in create_mcp_server)."""
    from mcp.server.lowlevel.server import Server as LowLevelMCPServer

    from harness.mcp.tools_project import handle_list_projects
    from harness.mcp_server import create_mcp_server
    from harness.printer.p2s_adapter import MockP2SAdapter

    html_file = tmp_path / "studio" / "dist" / "index.html"
    html_file.parent.mkdir(parents=True)
    html_file.write_text("<!doctype html><html><body>ok</body></html>", encoding="utf-8")

    with create_mcp_server(
        repo_root=tmp_path,
        adapter=MockP2SAdapter(),
        studio_html_path=html_file,
    ) as server:
        # Public mcp_server property exposes the low-level MCP Server instance cleanly
        assert isinstance(server.mcp_server, LowLevelMCPServer)
        assert server.mcp_server.name == "3d-harness"
        # Direct call without spawning an MCP client session
        result = handle_list_projects(server)
        assert not result.isError
        sc: dict[str, Any] | None = result.structuredContent
        assert sc is not None
        assert sc["count"] == 0
        assert sc["projects"] == []


def test_asset_server_and_studio_state_compat_and_symlink_containment(tmp_path: Path) -> None:
    """Verify lazy compat re-exports on asset_server and strict project-dir symlink blocking."""
    import harness.asset_server as asset_mod
    import harness.studio_state as state_mod
    from harness.asset_server import AssetSecurityError
    from harness.project import create_project

    assert asset_mod.build_studio_state_payload is state_mod.build_studio_state_payload
    assert callable(state_mod.is_bambu_studio_available)
    assert not hasattr(asset_mod, "is_bambu_studio_available")

    proj_dir = create_project(
        slug="real-proj",
        goal="Verify strict project dir containment",
        repo_root=tmp_path,
        date_str="2026-12-09",
    )
    assert state_mod.resolve_strict_project_dir(tmp_path, proj_dir.name) == proj_dir.resolve()

    alias_link = tmp_path / "projects" / "proj-alias"
    alias_link.symlink_to(proj_dir)
    with pytest.raises(AssetSecurityError, match="symlinks are forbidden"):
        state_mod.resolve_strict_project_dir(tmp_path, "proj-alias")

