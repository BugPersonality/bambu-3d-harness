"""Adversarial lock_guard tests (traversal, symlinks, case bypass, parent delete, corrupt state)."""

from __future__ import annotations

from pathlib import Path

import pytest

from harness.config import IterationFiles, ProjectFiles
from harness.guards import (
    LockViolationError,
    assert_path_unlocked,
    check_path_lock,
    evaluate_pre_tool_lock,
)
from harness.project import create_project, lock_iteration, next_iteration


@pytest.fixture
def locked_project_fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Create a project with LOCKED ``v001`` and unlocked ``v002``."""
    proj_dir = create_project(
        slug="lock-security",
        goal="Adversarial lock guard testing",
        projects_dir=tmp_path / "projects",
        date_str="2026-12-09",
    )
    v1 = next_iteration(proj_dir, summary="Initial", repo_root=tmp_path)
    (v1 / IterationFiles.MODEL_PY).write_text("print('v1')\n", encoding="utf-8")
    lock_iteration(proj_dir, "v001", reason="Frozen geometry")
    v2 = next_iteration(proj_dir, summary="Next unlocked", repo_root=tmp_path)
    return proj_dir, v1, v2


def test_lock_guard_blocks_direct_traversal_and_inbound_symlinks(
    tmp_path: Path,
    locked_project_fixture: tuple[Path, Path, Path],
) -> None:
    _proj_dir, v1, v2 = locked_project_fixture

    # 1. Direct write inside locked iteration -> DENIED
    with pytest.raises(LockViolationError):
        assert_path_unlocked(v1 / IterationFiles.MODEL_PY)

    # 2. Relative .. traversal from unlocked v002 into locked v001 -> DENIED
    traversal_path = v2 / ".." / "v001" / IterationFiles.MODEL_PY
    res_trav = check_path_lock(traversal_path)
    assert res_trav.allowed is False and res_trav.locked is True

    # 3. External file symlink pointing to locked v001/model.py -> DENIED (no project_dir!)
    ext_file_link = tmp_path / "innocent_link.py"
    ext_file_link.symlink_to(v1 / IterationFiles.MODEL_PY)
    res_ext_file = check_path_lock(ext_file_link)
    assert res_ext_file.allowed is False and res_ext_file.locked is True

    # 4. External directory symlink pointing to locked v001/, targeting new child file -> DENIED
    ext_dir_link = tmp_path / "innocent_dir"
    ext_dir_link.symlink_to(v1)
    res_ext_dir = check_path_lock(ext_dir_link / "sneaky_new_file.py")
    assert res_ext_dir.allowed is False and res_ext_dir.locked is True

    # 5. Internal symlink inside unlocked v002 pointing into locked v001 -> DENIED
    inner_link = v2 / "bridge_to_v1.py"
    inner_link.symlink_to(Path("..") / "v001" / IterationFiles.MODEL_PY)
    res_inner = check_path_lock(inner_link)
    assert res_inner.allowed is False and res_inner.locked is True

    # 6. Dangling symlink pointing to non-existent file inside locked v001 -> DENIED
    dangling_link = tmp_path / "dangling_into_v1.py"
    dangling_link.symlink_to(v1 / "future_file.py")
    res_dangling = check_path_lock(dangling_link)
    assert res_dangling.allowed is False and res_dangling.locked is True

    # Unlocked v002 file -> ALLOWED
    res_v2 = check_path_lock(v2 / IterationFiles.MODEL_PY)
    assert res_v2.allowed is True and res_v2.locked is False


def test_lock_guard_blocks_parent_delete_apfs_case_and_outbound_escape_symlinks(
    tmp_path: Path,
    locked_project_fixture: tuple[Path, Path, Path],
) -> None:
    proj_dir, _v1, _v2 = locked_project_fixture

    # 7. Parent deletion check (for_delete=True) blocks deleting iterations/ -> DENIED
    res_del_parent = check_path_lock(proj_dir / ProjectFiles.ITERATIONS_DIR, for_delete=True)
    assert res_del_parent.allowed is False and res_del_parent.locked is True

    # 7b. macOS APFS case-insensitive bypass (ITERATIONS/V001/MODEL.PY) -> DENIED
    res_case = check_path_lock(proj_dir / "ITERATIONS" / "V001" / "MODEL.PY")
    assert res_case.allowed is False and res_case.locked is True

    # 7c. Project-relative path passed alongside explicit project_dir -> DENIED
    res_proj_rel = check_path_lock("iterations/v001/model.py", project_dir=proj_dir)
    assert res_proj_rel.allowed is False and res_proj_rel.locked is True

    # 7d. B6: Symlink INSIDE locked v001 pointing OUTSIDE project (relative + project_dir) -> DENIED
    # (Create outbound symlinks on a fresh project before OS 0o555 lock seals the directory.)
    sym_proj = create_project(
        slug="lock-symlink-escape",
        goal="Verify lock_guard blocks outbound symlinks inside locked iteration",
        projects_dir=tmp_path / "sym_projects",
        date_str="2026-12-09",
    )
    sym_v1 = next_iteration(sym_proj, summary="With symlinks", repo_root=tmp_path)
    (sym_v1 / IterationFiles.MODEL_PY).write_text("print('v1')\n", encoding="utf-8")
    outside_file = tmp_path / "outside_target.py"
    outside_file.write_text("# external\n", encoding="utf-8")
    escape_file_link = sym_v1 / "escape.py"
    escape_file_link.symlink_to(outside_file)

    # 7e. B6: Directory symlink INSIDE locked v001 pointing OUTSIDE, targeting child -> DENIED
    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    escape_dir_link = sym_v1 / "sub"
    escape_dir_link.symlink_to(outside_dir)

    lock_iteration(sym_proj, "v001", reason="Freeze with symlinks")
    res_escape_rel = check_path_lock("iterations/v001/escape.py", project_dir=sym_proj)
    assert res_escape_rel.allowed is False and res_escape_rel.locked is True
    res_escape_child = check_path_lock(sym_v1 / "sub" / "child.py")
    assert res_escape_child.allowed is False and res_escape_child.locked is True


def test_lock_guard_pre_tool_evaluator_and_corrupt_state_fail_closed(
    tmp_path: Path,
    locked_project_fixture: tuple[Path, Path, Path],
) -> None:
    proj_dir, v1, v2 = locked_project_fixture

    ext_file_link = tmp_path / "innocent_link.py"
    ext_file_link.symlink_to(v1 / IterationFiles.MODEL_PY)

    # PreToolUse camelCase evaluator helper (incl. old_path/Directory/TargetFile/for_delete)
    assert evaluate_pre_tool_lock({"Path": str(ext_file_link)})["decision"] == "deny"
    old_path_hook = evaluate_pre_tool_lock({"old_path": str(v1 / IterationFiles.MODEL_PY)})
    assert old_path_hook["decision"] == "deny"
    assert (
        evaluate_pre_tool_lock(
            {"Directory": str(proj_dir / ProjectFiles.ITERATIONS_DIR)}, for_delete=True
        )["decision"]
        == "deny"
    )
    v2_hook = evaluate_pre_tool_lock({"TargetFile": str(v2 / IterationFiles.MODEL_PY)})
    assert v2_hook["decision"] == "allow"

    # Corrupt state.json -> FAIL CLOSED!
    (proj_dir / ProjectFiles.STATE).write_text("{corrupt json", encoding="utf-8")
    res_corrupt = check_path_lock(v2 / IterationFiles.MODEL_PY)
    assert res_corrupt.allowed is False and res_corrupt.locked is True
    assert "Corrupt" in res_corrupt.reason


def test_lock_guard_blocks_deleting_ancestor_above_projects_dir(
    tmp_path: Path,
    locked_project_fixture: tuple[Path, Path, Path],
) -> None:
    proj_dir, _v1, _v2 = locked_project_fixture
    projects_root = proj_dir.parent

    # Deleting projects/ or the repo root above it MUST be denied when a descendant has LOCKED items
    res_projects = check_path_lock(projects_root, for_delete=True)
    assert res_projects.allowed is False and res_projects.locked is True
    assert "LOCKED" in res_projects.reason

    res_repo = check_path_lock(tmp_path, for_delete=True)
    assert res_repo.allowed is False and res_repo.locked is True

    # Deleting an unrelated workspace with only unlocked projects is allowed
    unlocked_root = tmp_path / "unlocked_ws"
    u_proj = create_project(
        slug="unlocked-only",
        goal="No locks here",
        projects_dir=unlocked_root / "projects",
        date_str="2026-12-09",
    )
    next_iteration(u_proj, summary="unlocked v1", repo_root=unlocked_root)
    assert check_path_lock(unlocked_root / "projects", for_delete=True).allowed is True

    # Corrupt state.json inside a descendant project fails closed on parent deletion
    (u_proj / ProjectFiles.STATE).write_text("{broken", encoding="utf-8")
    res_corrupt_desc = check_path_lock(unlocked_root / "projects", for_delete=True)
    assert res_corrupt_desc.allowed is False and res_corrupt_desc.locked is True
