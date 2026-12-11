"""Exercise commit boundaries with in-process workers, no Studio or device access."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from harness.cad_sandbox import CadSubprocessResult
from harness.cad_subprocess_worker import IterationExportBundle, PlateSpec, _export_bundle
from harness.contracts import GeometryQAReport, IterationParams, PlateMaterials, SlicerQAReport
from harness.io_atomic import sha256_file
from harness.mcp import tools_cad_qa as tools
from harness.project import create_project, load_project_state, next_iteration
from harness.selection import plate_views, verified_slice, view_revision


@pytest.fixture
def draft(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Path, Path]:
    project = create_project("publication", "test", repo_root=tmp_path)
    iteration = next_iteration(project, repo_root=tmp_path)
    (iteration / "model.3mf").write_bytes(b"old")
    (iteration / "model.py").write_text("def build_part(): return 1\n")

    def build(*, iter_dir: Path, parameters: dict[str, Any], **_: Any) -> CadSubprocessResult:
        (iter_dir / "model.3mf").write_bytes(b"new")
        views = {}
        for plate in parameters.get("plates", []):
            folder = iter_dir / "plates" / plate
            folder.mkdir(parents=True)
            (folder / "model.3mf").write_text(plate)
            (folder / "preview.glb").write_text(plate)
            (folder / "plate.gcode.3mf").write_bytes(b"unverified CAD output")
            views[f"plate:{plate}"] = {"material": "pla_basic", "part_materials": ["pla_basic"]}
        return CadSubprocessResult(ok=True, returncode=0, runner_meta={"view_materials": views})

    monkeypatch.setattr(tools, "run_cad_subprocess", build)
    return SimpleNamespace(repo_root=tmp_path), project, iteration


def _geometry(model: Path, **_: Any) -> GeometryQAReport:
    return GeometryQAReport(
        ok=True, status="pass", model_sha256=sha256_file(model), bbox_mm=(2, 2, 2)
    )


def _slicer(model: Path, *, out_plate_path: Path, **_: Any) -> SlicerQAReport:
    # Inject a successful adapter result to test publication in isolation.
    with zipfile.ZipFile(out_plate_path, "w") as archive:
        archive.writestr("Metadata/plate_1.gcode", b"; mock " + model.read_bytes())
    return SlicerQAReport(
        ok=True,
        status="pass",
        source="bambu_cli",
        slicer_version="02.09.02.62",
        model_sha256=sha256_file(model),
        plate_sha256=sha256_file(out_plate_path),
        layer_count=10,
        estimated_time_s=42,
        total_weight_g=3.0,
    )


def test_nested_qa_and_removal_of_obsolete_outputs(
    draft: tuple[Any, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    server, project, iteration = draft
    monkeypatch.setattr(tools, "run_tier1_geometry_qa", _geometry)
    monkeypatch.setattr(tools, "run_tier2_slicer_qa", _slicer)
    result = tools.handle_build_cad_iteration(
        server, project.name, iteration="v001", parameters={"plates": ["a", "b"]}, run_qa=True
    )
    assert not result.isError and result.structuredContent
    assert set(result.structuredContent["qa_by_view"]) == {"plate:a", "plate:b"}
    for name in ("a", "b"):
        folder = iteration / "plates" / name
        model_sha = sha256_file(folder / "model.3mf")
        assert json.loads((folder / "qa-geometry.json").read_bytes())["model_sha256"] == model_sha
        report = verified_slice(project, iteration, f"plate:{name}")
        assert report and report.model_sha256 == model_sha
        assert report.plate_path == f"iterations/v001/plates/{name}/plate.gcode.3mf"
    ref = load_project_state(project).iterations[0]
    assert ref.model_sha256 == sha256_file(iteration / "model.3mf")
    assert ref.qa_geometry_ok is None and ref.qa_slice_ok is None
    for invalid in ("default", "assembly", "plate:missing", "plate:../a"):
        assert tools.handle_run_slicer_qa(server, project.name, view_id=invalid).isError
        assert tools.handle_run_geometry_qa(server, project.name, view_id=invalid).isError
    assert not (iteration / "qa-slice.json").exists()
    assert not (iteration / "qa-geometry.json").exists()

    for name in ("assembly.glb", "assembly.3mf", "assembly.stl", "non_design.step"):
        (iteration / name).write_bytes(b"old")
    rebuilt = tools.handle_build_cad_iteration(
        server, project.name, iteration="v001", parameters={"plates": ["a"]}
    )
    assert not rebuilt.isError
    assert plate_views(iteration) == ["plate:a"]
    assert not (iteration / "plates/b").exists()
    assert sorted(p.name for p in (iteration / "plates/a").iterdir()) == [
        "model.3mf",
        "preview.glb",
    ]
    assert not list(iteration.glob("assembly.*"))
    assert not (iteration / "non_design.step").exists()
    assert not tools.handle_build_cad_iteration(server, project.name, iteration="v001").isError
    assert plate_views(iteration) == ["plate:a"]  # omitted parameters reuse the draft
    assert not tools.handle_build_cad_iteration(
        server, project.name, iteration="v001", parameters={}
    ).isError
    assert plate_views(iteration) == ["default"]


def test_interrupted_rebuild_stays_blocked_until_recovery(
    draft: tuple[Any, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    server, project, iteration = draft
    (iteration / "review.json").write_text('{"verdict":"PASS"}')
    original = tools.atomic_write_bytes

    def fail_model(path: Path, data: bytes) -> None:
        if path.name == "model.3mf":
            raise OSError("disk full")
        original(path, data)

    with monkeypatch.context() as patch:
        patch.setattr(tools, "atomic_write_bytes", fail_model)
        result = tools.handle_build_cad_iteration(server, project.name, iteration="v001")
    assert result.isError and result.structuredContent
    assert result.structuredContent["error"] == "cad_publish_failed"
    assert result.structuredContent["incomplete"]
    assert not (iteration / "review.json").exists()
    assert tools.handle_get_iteration_evidence(server, project.name).isError
    assert tools.handle_run_slicer_qa(server, project.name).isError
    assert tools.handle_run_geometry_qa(server, project.name).isError
    assert not tools.handle_build_cad_iteration(server, project.name, iteration="v001").isError
    assert (iteration / "model.3mf").read_bytes() == b"new"
    assert not (iteration / ".build-incomplete").exists()


def test_slow_builder_cannot_replace_newer_draft(
    draft: tuple[Any, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    server, project, iteration = draft

    def slow(*, iter_dir: Path, **_: Any) -> CadSubprocessResult:
        (iter_dir / "model.3mf").write_bytes(b"late")
        (iteration / "model.3mf").write_bytes(b"competing build")
        return CadSubprocessResult(ok=True, returncode=0)

    monkeypatch.setattr(tools, "run_cad_subprocess", slow)
    result = tools.handle_build_cad_iteration(server, project.name, iteration="v001")
    assert result.isError and result.structuredContent
    assert result.structuredContent["error"] == "cad_commit_blocked"
    assert (iteration / "model.3mf").read_bytes() == b"competing build"
    assert not (iteration / ".build-incomplete").exists()


def test_state_write_failure_blocks_new_qa_files(
    draft: tuple[Any, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    server, project, iteration = draft

    def fail_state(*_: object) -> None:
        raise OSError("state write failed")

    monkeypatch.setattr(tools, "run_tier2_slicer_qa", _slicer)
    monkeypatch.setattr("harness.project.atomic_write_text", fail_state)
    result = tools.handle_run_slicer_qa(server, project.name)
    assert result.isError and result.structuredContent
    assert "state write failed" in result.structuredContent["message"]
    assert (iteration / ".build-incomplete").exists()
    assert verified_slice(project, iteration, "default") is None


def test_late_failure_cannot_remove_a_newer_slice(
    draft: tuple[Any, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    server, project, iteration = draft

    def slow(*_: object, **__: object) -> SlicerQAReport:
        monkeypatch.setattr(tools, "run_tier2_slicer_qa", _slicer)
        assert not tools.handle_run_slicer_qa(server, project.name).isError
        return SlicerQAReport(ok=False, status="slicer_unavailable")

    monkeypatch.setattr(tools, "run_tier2_slicer_qa", slow)
    result = tools.handle_run_slicer_qa(server, project.name)
    assert result.isError and result.structuredContent
    assert result.structuredContent["error"] == "slicer_qa_blocked"
    assert verified_slice(project, iteration, "default")


@pytest.mark.parametrize("tier", [1, 2])
def test_changed_view_rejects_late_qa(
    draft: tuple[Any, Path, Path], monkeypatch: pytest.MonkeyPatch, tier: int
) -> None:
    server, project, iteration = draft
    folder = iteration / "plates" / "b"
    folder.mkdir(parents=True)
    (folder / "model.3mf").write_bytes(b"b")
    original_revision = view_revision(iteration, "plate:b")

    def slow(model: Path, **kwargs: Any) -> GeometryQAReport | SlicerQAReport:
        result = _geometry(model) if tier == 1 else _slicer(model, **kwargs)
        (folder / "preview.glb").write_bytes(b"changed")
        return result

    monkeypatch.setattr(tools, "run_tier1_geometry_qa", slow)
    monkeypatch.setattr(tools, "run_tier2_slicer_qa", slow)
    if tier == 1:
        params = IterationParams.model_validate_json((iteration / "params.json").read_bytes())
        params.view_materials["plate:b"] = PlateMaterials(
            material="pla_basic", part_materials=["pla_basic"]
        )
        (iteration / "params.json").write_text(params.model_dump_json())
    check = tools.handle_run_geometry_qa if tier == 1 else tools.handle_run_slicer_qa
    assert check(server, project.name, view_id="plate:b").isError
    assert check(
        server, project.name, view_id="plate:b", expected_revision=original_revision
    ).isError
    assert not list(folder.glob("qa-*.json"))
    assert not (folder / "plate.gcode.3mf").exists()
    assert not (iteration / ".build-incomplete").exists()


@pytest.mark.parametrize("failure", ["unavailable", "exception", "synthetic", "changed"])
def test_failed_slice_retracts_layers(
    draft: tuple[Any, Path, Path], monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    server, project, iteration = draft
    monkeypatch.setattr(tools, "run_tier2_slicer_qa", _slicer)
    assert not tools.handle_run_slicer_qa(server, project.name).isError
    assert verified_slice(project, iteration, "default")
    (iteration / "review.json").write_text('{"verdict":"PASS"}')

    def failed(model: Path, **kwargs: Any) -> SlicerQAReport:
        if failure == "exception":
            raise OSError("broken slicer")
        if failure == "unavailable":
            return SlicerQAReport(ok=False, status="slicer_unavailable")
        report = _slicer(model, **kwargs)
        if failure == "changed":
            kwargs["out_plate_path"].write_bytes(b"changed")
            return report
        return report.model_copy(update={"source": "synthetic"})

    monkeypatch.setattr(tools, "run_tier2_slicer_qa", failed)
    result = tools.handle_run_slicer_qa(server, project.name)
    assert result.structuredContent and not result.structuredContent["ok"]
    assert not (iteration / "plate.gcode.3mf").exists()
    assert not (iteration / "review.json").exists()
    assert not verified_slice(project, iteration, "default")
    assert load_project_state(project).iterations[0].qa_slice_ok is False


def test_parameter_edit_preserves_material_color_and_slots(
    draft: tuple[Any, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    server, project, iteration = draft
    settings: dict[str, Any] = {
        "material": "petg_cf",
        "part_materials": ["petg_cf", "petg_cf"],
        "part_slots": [4, 6],
        "part_colors_hex": ["#112233", "#334455"],
        "center_xy": False,
    }
    original = tools.run_cad_subprocess
    calls = []

    def spy(**kwargs: Any) -> CadSubprocessResult:
        calls.append({key: kwargs[key] for key in settings})
        return original(**kwargs)

    monkeypatch.setattr(tools, "run_cad_subprocess", spy)
    assert not tools.handle_build_cad_iteration(
        server, project.name, iteration="v001", **settings
    ).isError
    assert not tools.handle_build_cad_iteration(
        server, project.name, iteration="v001", parameters={"width": 28}
    ).isError
    assert calls == [settings, settings]
    saved = json.loads((iteration / "params.json").read_bytes())
    assert saved["plate_ids"] == ["default"]
    assert {key: saved[key] for key in settings} == settings
    assert load_project_state(project).iterations[0].material == "petg_cf"
    del saved["part_slots"]
    (iteration / "params.json").write_text(json.dumps(saved))
    missing = tools.handle_build_cad_iteration(server, project.name, iteration="v001")
    assert missing.isError and missing.structuredContent
    assert "part_slots" in missing.structuredContent["message"]
    assert len(calls) == 2


def test_bundle_uses_each_plates_material_for_initial_and_repeat_qa(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = create_project("mixed-bundle", "test", repo_root=tmp_path)
    server: Any = SimpleNamespace(repo_root=tmp_path)
    observed = []

    def geometry(model: Path, **kwargs: Any) -> GeometryQAReport:
        observed.append((model.parent.name, kwargs["material"], kwargs["part_materials"]))
        return _geometry(model)

    monkeypatch.setattr(tools, "run_tier1_geometry_qa", geometry)
    monkeypatch.setattr(tools, "run_tier2_slicer_qa", _slicer)
    result = tools.handle_build_cad_iteration(
        server,
        project.name,
        material="pla_basic",
        part_materials=["pla_basic"],
        script_code=(
            "from harness.cad_lib import IterationExportBundle, PlateSpec\n"
            "from manifold3d import Manifold\n"
            "def build_bundle():\n"
            "    cube = Manifold.cube((10, 10, 10))\n"
            "    a = PlateSpec('A', [cube], material='pla_basic')\n"
            "    b = PlateSpec('B', [cube], material='petg_cf', part_materials=['petg_cf'])\n"
            "    return IterationExportBundle(a, plates=[a, b])\n"
        ),
        run_qa=True,
    )
    assert not result.isError, result.structuredContent
    iteration = project / "iterations/v001"
    assert json.loads((iteration / "params.json").read_bytes())["plate_ids"] == [
        "plate:A",
        "plate:B",
    ]
    repeated = tools.handle_run_geometry_qa(server, project.name, view_id="plate:B")
    assert not repeated.isError
    assert observed == [
        ("A", "pla_basic", ["pla_basic"]),
        ("B", "petg_cf", ["petg_cf"]),
        ("B", "petg_cf", ["petg_cf"]),
    ]


@pytest.mark.parametrize("names", [["b", "B"], ["x" * 65]])
def test_worker_rejects_bad_names_before_export(tmp_path: Path, names: list[str]) -> None:
    plates = [PlateSpec(name, []) for name in names]
    with pytest.raises(ValueError, match=r"PlateSpec\.name"):
        _export_bundle(
            IterationExportBundle(plates[0], plates=plates),
            tmp_path,
            tmp_path,
            default_material="pla_basic",
            default_part_materials=None,
            default_part_slots=None,
            default_part_colors_hex=None,
            custom_glb_bytes=None,
        )
    assert not list(tmp_path.iterdir())


def test_review_revision_normalization_preserves_invalid_values() -> None:
    sha = "a" * 64
    evidence = tools._normalize_critic_evidence({"evidence": {"view_revision": f'"{sha}"'}})
    assert evidence == {"view_revision": sha}
    assert tools._normalize_critic_evidence({"view_revision": '""'})["view_revision"] == ""


@pytest.mark.parametrize("name", ["renders/showcase/showcase.blend", "plates/B/notes.txt"])
def test_unowned_files_prevent_destructive_rebuild(
    draft: tuple[Any, Path, Path], name: str
) -> None:
    server, project, iteration = draft
    user_file = iteration / name
    user_file.parent.mkdir(parents=True)
    user_file.write_bytes(b"personal")
    (iteration / "review.json").write_text("unchanged")
    result = tools.handle_build_cad_iteration(server, project.name, iteration="v001")
    assert result.isError and result.structuredContent
    assert name in result.structuredContent["message"]
    assert user_file.read_bytes() == b"personal"
    assert (iteration / "model.3mf").read_bytes() == b"old"
    assert (iteration / "review.json").read_text() == "unchanged"
    assert not (iteration / ".build-incomplete").exists()


def _trip_b(project: Path) -> None:
    for _ in range(3):
        decision = tools._record_project_circuit_breaker(
            project,
            milestone="geometry_qa:b",
            iteration="v001",
            params={},
            defect_classes=["failure"],
            metrics={"hard_fail_count": 1},
            passed=False,
        )
    assert decision.tripped


@pytest.mark.parametrize("when", ["new", "added", "worker", "commit", "renamed"])
def test_stopped_plate_cannot_be_reintroduced_by_a_build(
    draft: tuple[Any, Path, Path], monkeypatch: pytest.MonkeyPatch, when: str
) -> None:
    server, project, iteration = draft
    if when == "renamed":
        saved = IterationParams(version="v001", parameters={"part_tag": "b"})
        (iteration / "params.json").write_text(saved.model_dump_json())
    if when in {"worker", "commit"}:
        attribute = "run_cad_subprocess" if when == "worker" else "update_project_state"
        original = getattr(tools, attribute)

        def late_stop(*args: Any, **kwargs: Any) -> Any:
            _trip_b(project)
            return original(*args, **kwargs)

        monkeypatch.setattr(tools, attribute, late_stop)
    else:
        _trip_b(project)
    result = tools.handle_build_cad_iteration(
        server,
        project.name,
        iteration=None if when == "new" else "v001",
        script_code="def build_part(): return 1\n",
        parameters={"plates": ["a" if when == "renamed" else "b"]},
        part_tag="a" if when == "renamed" else None,
    )
    assert result.isError and result.structuredContent
    assert result.structuredContent["error"] == "circuit_breaker_tripped"
    assert result.structuredContent["milestone"] == "geometry_qa:b"
    assert not (iteration.parent / "v002").exists()
    assert (iteration / "model.3mf").read_bytes() == b"old"
    assert not (iteration / ".build-incomplete").exists()
