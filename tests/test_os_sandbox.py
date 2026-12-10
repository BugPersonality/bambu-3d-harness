"""Live OS Seatbelt sandbox, rlimit, RSS watchdog, OS read-only lock, and MCP --role tests."""

from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path
from typing import Any

import pytest

from harness.cad_sandbox import (
    WORKER_MAX_RSS_MIB,
    WORKER_RLIMIT_FSIZE_BYTES,
    WORKER_RLIMIT_NOFILE,
    build_seatbelt_profile,
    is_seatbelt_available,
    run_cad_subprocess,
)
from harness.config import IterationFiles
from harness.mcp_server import VALID_SERVER_ROLES, create_mcp_server
from harness.printer.p2s_adapter import MockP2SAdapter
from harness.project import create_project, lock_iteration, next_iteration, rmtree_readonly
from harness.topopt.worker import TOPOPT_REPORT_JSON, run_topopt_worker_subprocess
from tests.factories import REPO_ROOT, setup_isolated_workspace, write_dummy_studio_html

_IS_MACOS_SEATBELT = is_seatbelt_available()


def _make_cad_workspace(tmp_path: Path) -> tuple[Path, Path, Path]:
    repo = setup_isolated_workspace(tmp_path)
    proj_dir = create_project(
        slug="os-sandbox-live",
        goal="Verify macOS Seatbelt, rlimits, env allowlist, and RSS watchdog",
        repo_root=repo,
        date_str="2026-12-10",
    )
    v1 = next_iteration(proj_dir, summary="Sandbox check", repo_root=repo)
    return repo, proj_dir, v1


class TestLiveSeatbeltAndAuditSandbox:
    """End-to-end live verification of CAD and TopOpt workers under macOS Seatbelt + rlimit."""

    def test_seatbelt_profile_structure_contains_strict_rules(self, tmp_path: Path) -> None:
        iter_dir = tmp_path / "iter"
        cad_tmp = tmp_path / "tmp"
        staged = cad_tmp / "_staged_root"
        iter_dir.mkdir()
        staged.mkdir(parents=True)
        prof = build_seatbelt_profile(
            write_dirs=(iter_dir, cad_tmp),
            read_dirs=(iter_dir, cad_tmp),
            deny_write_dirs=(staged,),
            executable=sys.executable,
        )
        assert "(deny default)" in prof
        assert "(deny network*)" in prof
        assert "(deny process-fork)" in prof
        assert "(allow process-exec" in prof
        assert '(literal "/dev/null")' in prof
        assert "(deny file-write*" in prof

    @pytest.mark.skipif(not _IS_MACOS_SEATBELT, reason="Requires macOS /usr/bin/sandbox-exec")
    def test_cad_worker_live_seatbelt_occt_export_env_rlimit_and_escapes(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        repo, proj_dir, v1 = _make_cad_workspace(tmp_path)

        # Secret outside iter_dir + secret env var MUST NOT be visible inside worker
        outside_secret = tmp_path / "host_secret.txt"
        outside_secret.write_text("TOP_SECRET_DO_NOT_READ", encoding="utf-8")
        escape_step = Path("/tmp") / f"harness_sb_escape_{os.getpid()}.step"
        escape_step.unlink(missing_ok=True)
        monkeypatch.setenv("HARNESS_FAKE_API_SECRET", "super-secret-value")

        model_py = v1 / IterationFiles.MODEL_PY
        model_py.write_text(
            "import json, os, resource, socket, subprocess\n"
            "from pathlib import Path\n"
            "import build123d as bd\n"
            "from harness.cad_lib.export import export_iteration_artifacts\n"
            "from harness.cad_lib.profiles import load_calibration_profile\n"
            "\n"
            "# 1. Staged read-only calibration profile works cleanly\n"
            "cal = load_calibration_profile()\n"
            "assert cal.xy_hole_compensation_mm == 0.0\n"
            "\n"
            "# 2. Minimal env allowlist drops inherited secrets and pins HOME=TMPDIR\n"
            "assert 'HARNESS_FAKE_API_SECRET' not in os.environ\n"
            "assert os.environ['HOME'] == os.environ['TMPDIR']\n"
            "assert os.environ['PYTHONNOUSERSITE'] == '1'\n"
            "assert os.environ['OMP_NUM_THREADS'] == '4'\n"
            "assert os.environ['OPENBLAS_NUM_THREADS'] == '4'\n"
            "\n"
            "# 3. POSIX rlimits enforced (FSIZE=256 MiB, NOFILE<=256, CPU<=60)\n"
            "fsize_soft, _ = resource.getrlimit(resource.RLIMIT_FSIZE)\n"
            "nofile_soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)\n"
            "cpu_soft, _ = resource.getrlimit(resource.RLIMIT_CPU)\n"
            f"assert fsize_soft <= {WORKER_RLIMIT_FSIZE_BYTES}\n"
            f"assert nofile_soft <= {WORKER_RLIMIT_NOFILE}\n"
            "assert cpu_soft <= 60\n"
            "\n"
            "# 4. Real build123d OCCT + 3MF + GLB export inside iter_dir succeeds\n"
            "box = bd.Box(24, 18, 10)\n"
            "res = export_iteration_artifacts(box, Path('.'), material='pla_basic')\n"
            "\n"
            "# 5. C++ OCCT write escape outside iter_dir MUST fail via Seatbelt\n"
            "occt_blocked = False\n"
            "try:\n"
            f"    bd.export_step(box, {str(escape_step)!r})\n"
            "except Exception:\n"
            "    occt_blocked = True\n"
            "assert occt_blocked, 'OCCT export_step escaped Seatbelt!'\n"
            "\n"
            "# 6. Reading host files outside allowlist (secret, maker.md, ~/.ssh) blocked\n"
            "for probe in (\n"
            f"    {str(outside_secret)!r},\n"
            f"    {str(repo / 'workshop' / 'maker.md')!r},\n"
            f"    {str(Path.home() / '.ssh' / 'config')!r},\n"
            "):\n"
            "    try:\n"
            "        open(probe, 'r').read(8)\n"
            "        raise AssertionError(f'Read unexpectedly succeeded: {probe}')\n"
            "    except PermissionError:\n"
            "        pass\n"
            "try:\n"
            f"    os.listdir({str(Path.home())!r})\n"
            "    raise AssertionError('os.listdir(HOME) unexpectedly succeeded!')\n"
            "except PermissionError:\n"
            "    pass\n"
            "\n"
            "# 6b. Writing to staged read-only calibration root MUST fail closed\n"
            "try:\n"
            "    open(os.path.join(os.environ['HARNESS_REPO_ROOT'], 'workshop', 'x.txt'), 'w')\n"
            "    raise AssertionError('Write to staged calibration root succeeded!')\n"
            "except PermissionError:\n"
            "    pass\n"
            "\n"
            "# 7. Network and subprocess spawn MUST fail closed\n"
            "for fn in (\n"
            "    lambda: socket.create_connection(('127.0.0.1', 80), timeout=1),\n"
            "    lambda: subprocess.run(['/bin/echo', 'x'], check=True),\n"
            "):\n"
            "    try:\n"
            "        fn()\n"
            "        raise AssertionError('Blocked syscall succeeded!')\n"
            "    except PermissionError:\n"
            "        pass\n"
            "\n"
            "print(json.dumps({'solid_count': res.solid_count, 'occt_blocked': occt_blocked}))\n",
            encoding="utf-8",
        )

        res = run_cad_subprocess(
            repo_root=repo,
            proj_dir=proj_dir,
            iter_dir=v1,
            model_py=model_py,
            material="pla_basic",
            timeout_s=60,
        )
        assert res.ok is True, f"stdout={res.stdout}\nstderr={res.stderr}"
        assert res.sandbox_backend == "seatbelt+audit_hook"
        assert res.runner_meta["solid_count"] == 1
        assert res.runner_meta["occt_blocked"] is True
        assert (v1 / IterationFiles.MODEL_STEP).is_file()
        assert (v1 / IterationFiles.MODEL_3MF).is_file()
        assert (v1 / IterationFiles.PREVIEW_GLB).is_file()
        assert not escape_step.exists()

    def test_cad_worker_audit_hook_read_allowlist_blocks_without_seatbelt(
        self, tmp_path: Path
    ) -> None:
        """Non-macOS defense-in-depth: sys.addaudithook blocks out-of-root reads & listings."""
        repo, proj_dir, v1 = _make_cad_workspace(tmp_path)
        outside_secret = tmp_path / "non_macos_secret.txt"
        outside_secret.write_text("SECRET", encoding="utf-8")

        model_py = v1 / IterationFiles.MODEL_PY
        model_py.write_text(
            f"open({str(outside_secret)!r}, 'r').read()\n",
            encoding="utf-8",
        )
        res = run_cad_subprocess(
            repo_root=repo,
            proj_dir=proj_dir,
            iter_dir=v1,
            model_py=model_py,
            material="pla_basic",
            timeout_s=30,
            use_seatbelt=False,
        )
        assert res.ok is False
        assert res.sandbox_backend == "audit_hook"
        assert "CAD sandbox denied read outside allowed roots" in res.stderr

        # Directory listing outside allowed roots (os.listdir & os.scandir) MUST also fail closed,
        # while normal build123d export inside iter_dir still succeeds without Seatbelt.
        model_py.write_text(
            "import json, os\n"
            "from pathlib import Path\n"
            "import build123d as bd\n"
            "from harness.cad_lib.export import export_iteration_artifacts\n"
            "for fn in (os.listdir, os.scandir):\n"
            "    try:\n"
            f"        list(fn({str(Path.home())!r}))\n"
            "        raise AssertionError(f'{fn.__name__}(HOME) unexpectedly succeeded!')\n"
            "    except PermissionError:\n"
            "        pass\n"
            "box = bd.Box(10, 10, 10)\n"
            "res = export_iteration_artifacts(box, Path('.'), material='pla_basic')\n"
            "print(json.dumps({'solid_count': res.solid_count}))\n",
            encoding="utf-8",
        )
        res_dir = run_cad_subprocess(
            repo_root=repo,
            proj_dir=proj_dir,
            iter_dir=v1,
            model_py=model_py,
            material="pla_basic",
            timeout_s=60,
            use_seatbelt=False,
        )
        assert res_dir.ok is True, f"stdout={res_dir.stdout}\nstderr={res_dir.stderr}"
        assert res_dir.sandbox_backend == "audit_hook"
        assert res_dir.runner_meta["solid_count"] == 1

    def test_parent_rss_watchdog_kills_memory_runaway_worker(self, tmp_path: Path) -> None:
        """Parent RSS watchdog kills child exceeding max_rss_mib (default 4096 MiB)."""
        assert WORKER_MAX_RSS_MIB == 4096
        repo, proj_dir, v1 = _make_cad_workspace(tmp_path)
        model_py = v1 / IterationFiles.MODEL_PY
        # Allocate 120 MiB and touch pages so RSS genuinely exceeds a tight 24 MiB test cap
        model_py.write_text(
            "import time\n"
            "buf = bytearray(120 * 1024 * 1024)\n"
            "for i in range(0, len(buf), 4096):\n"
            "    buf[i] = 1\n"
            "time.sleep(10)\n",
            encoding="utf-8",
        )
        res = run_cad_subprocess(
            repo_root=repo,
            proj_dir=proj_dir,
            iter_dir=v1,
            model_py=model_py,
            material="pla_basic",
            timeout_s=20,
            max_rss_mib=24,
        )
        assert res.ok is False
        assert res.rss_exceeded is True
        assert res.exec_error is not None and "RSS limit" in res.exec_error

    @pytest.mark.skipif(not _IS_MACOS_SEATBELT, reason="Requires macOS /usr/bin/sandbox-exec")
    def test_topopt_worker_live_seatbelt_preview_and_solve(self, tmp_path: Path) -> None:
        pytest.importorskip("pyamg")
        pytest.importorskip("mcubes")
        repo = setup_isolated_workspace(tmp_path)
        out_dir = tmp_path / "topopt_out"
        out_dir.mkdir()
        spec_file = out_dir / "_input_spec.json"
        spec_payload: dict[str, Any] = {
            "domain_mm": [24.0, 12.0, 12.0],
            "voxel_size_mm": 4.0,
            "fixed_regions": [
                {
                    "name": "wall",
                    "region": {"kind": "box", "min_mm": [0, 0, 0], "max_mm": [4, 12, 12]},
                }
            ],
            "load_cases": [
                {
                    "name": "tip",
                    "region": {"kind": "box", "min_mm": [20, 4, 4], "max_mm": [24, 8, 8]},
                    "force_n": [0.0, 0.0, -10.0],
                }
            ],
            "max_iterations": 3,
        }
        spec_file.write_text(json.dumps(spec_payload), encoding="utf-8")

        res = run_topopt_worker_subprocess(
            repo_root=repo,
            spec_file=spec_file,
            out_dir=out_dir,
            mode="solve",
            export_iteration_artifacts=True,
            timeout_s=60,
        )
        assert res.ok is True, f"stdout={res.stdout}\nstderr={res.stderr}"
        assert res.sandbox_backend == "seatbelt+audit_hook"
        assert (out_dir / TOPOPT_REPORT_JSON).is_file()
        assert (out_dir / "bc_preview.png").is_file()
        assert (out_dir / "topopt_organic.stl").is_file()
        assert (out_dir / IterationFiles.MODEL_3MF).is_file()


class TestOsReadOnlyLockAndMcpRole:
    """Verify OS 0o444/0o555 lock hardening and mcp_server --role flag."""

    def test_lock_iteration_enforces_os_readonly_permissions_and_cleanup(
        self, tmp_path: Path
    ) -> None:
        proj_dir = create_project(
            slug="os-lock-ro",
            goal="Verify OS read-only lock permissions",
            projects_dir=tmp_path / "projects",
            date_str="2026-12-10",
        )
        v1 = next_iteration(proj_dir, summary="Baseline", repo_root=tmp_path)
        model_py = v1 / IterationFiles.MODEL_PY
        model_py.write_text("# frozen\n", encoding="utf-8")

        # Symlink inside v1 pointing outside MUST NOT chmod external target
        outside_file = tmp_path / "outside_writable.txt"
        outside_file.write_text("keep writable\n", encoding="utf-8")
        os.chmod(outside_file, 0o644)
        (v1 / "ext_link.txt").symlink_to(outside_file)

        lock_iteration(proj_dir, "v001", reason="Approved freeze")

        assert stat.S_IMODE(model_py.stat().st_mode) == 0o444
        assert stat.S_IMODE((v1 / IterationFiles.PARAMS_JSON).stat().st_mode) == 0o444
        assert stat.S_IMODE(v1.stat().st_mode) == 0o555
        assert stat.S_IMODE((v1 / IterationFiles.RENDERS_DIR).stat().st_mode) == 0o555
        assert stat.S_IMODE(outside_file.stat().st_mode) == 0o644

        # Raw OS writes and new file creation inside locked v001 raise PermissionError
        with pytest.raises(PermissionError):
            model_py.write_text("# mutated\n", encoding="utf-8")
        with pytest.raises(PermissionError):
            (v1 / "new_file.txt").write_text("nope\n", encoding="utf-8")

        # Reading remains allowed, and rmtree_readonly removes temp workspaces cleanly
        assert model_py.read_text(encoding="utf-8") == "# frozen\n"
        rmtree_readonly(proj_dir)
        assert not proj_dir.exists()

    def test_mcp_server_accepts_role_parameter_and_rejects_invalid_role(
        self, tmp_path: Path
    ) -> None:
        html_path = write_dummy_studio_html(tmp_path / "studio.html")
        assert VALID_SERVER_ROLES == ("all", "builder", "critic")
        for role in VALID_SERVER_ROLES:
            with create_mcp_server(
                repo_root=REPO_ROOT,
                adapter=MockP2SAdapter(),
                studio_html_path=html_path,
                server_role=role,
            ) as srv:
                assert getattr(srv, "server_role", None) == role

        with pytest.raises(ValueError, match="Invalid server_role"):
            create_mcp_server(
                repo_root=REPO_ROOT,
                adapter=MockP2SAdapter(),
                studio_html_path=html_path,
                server_role="admin",  # type: ignore[arg-type]
            )

    def test_mcp_server_cli_parses_role_flag_and_rejects_unknown(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from harness import mcp_server

        captured: list[str] = []

        class _DummyServer:
            def run(self, *, transport: str) -> None:
                assert transport == "stdio"

            def close(self) -> None:
                return None

        def _fake_create(**kwargs: Any) -> _DummyServer:
            captured.append(str(kwargs["server_role"]))
            return _DummyServer()

        monkeypatch.setattr(mcp_server, "create_mcp_server", _fake_create)
        assert mcp_server.main([]) == 0
        assert mcp_server.main(["--role", "builder"]) == 0
        assert mcp_server.main(["--role", "critic"]) == 0
        assert captured == ["all", "builder", "critic"]

        with pytest.raises(SystemExit) as exc_info:
            mcp_server.main(["--role", "superadmin"])
        assert exc_info.value.code == 2
