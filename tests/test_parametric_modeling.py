"""Verify that a dimension change reaches the STEP through the CAD entry point."""

from pathlib import Path

import build123d as bd
import pytest

from harness.config import IterationFiles
from harness.mcp.tools_cad_qa import handle_build_cad_iteration
from harness.mcp_server import create_mcp_server
from harness.printer.p2s_adapter import MockP2SAdapter
from harness.project import create_project


def _measure_clip(path: Path) -> tuple[float, list[float], list[float]]:
    part = bd.import_step(path)
    assert len(part.solids()) == 1
    bounds = part.bounding_box()
    cut = bd.section(part, section_by=bd.Plane.XY.offset(bounds.center().Z))
    straight = [edge.bounding_box() for edge in cut.edges() if edge.geom_type == bd.GeomType.LINE]
    jaw_x = bounds.min.X + 4.0
    jaw_levels = sorted(bb.min.Y for bb in straight if bb.min.X < jaw_x < bb.max.X)
    assert len(jaw_levels) == 4
    gap = jaw_levels[2] - jaw_levels[1]

    rim_y = bounds.max.Y - 1.5
    throat_edges = sorted(bb.min.X for bb in straight if bb.min.Y < rim_y < bb.max.Y)
    assert len(throat_edges) == 4
    throats = [throat_edges[i + 1] - throat_edges[i] for i in (0, 2)]
    pockets = sorted(
        2.0 * edge.radius
        for edge in cut.edges()
        if edge.geom_type == bd.GeomType.CIRCLE and edge.radius > 2.5
    )
    return gap, throats, pockets


def test_desk_edge_grows_by_three_mm_with_both_cable_seats_unchanged(tmp_path: Path) -> None:
    project = create_project(slug="desk-fit", goal="Measure two cable seats", repo_root=tmp_path)
    source = (Path(__file__).parent / "fixtures" / "desk_clip_cad.py").read_text(encoding="utf-8")
    html = tmp_path / "index.html"
    html.write_text("<html></html>", encoding="utf-8")
    v1, v2 = (project / "iterations" / name for name in ("v001", "v002"))

    with create_mcp_server(
        repo_root=tmp_path, adapter=MockP2SAdapter(), studio_html_path=html
    ) as server:
        for thickness in (25.0, 28.0):
            res = handle_build_cad_iteration(
                server,
                project.name,
                script_code=source,
                parameters={"desk_thickness_mm": thickness},
            )
            assert not res.isError, res

        gap_a, throats_a, pockets_a = _measure_clip(v1 / IterationFiles.MODEL_STEP)
        gap_b, throats_b, pockets_b = _measure_clip(v2 / IterationFiles.MODEL_STEP)
        # A rebuild with the same model.py gets its input from params.json.
        res = handle_build_cad_iteration(server, project.name, iteration="v002")
        assert not res.isError, res

    assert (v1 / IterationFiles.MODEL_PY).read_text(encoding="utf-8") == source
    assert (v2 / IterationFiles.MODEL_PY).read_text(encoding="utf-8") == source
    rebuilt_gap, rebuilt_throats, rebuilt_pockets = _measure_clip(v2 / IterationFiles.MODEL_STEP)
    assert gap_a == pytest.approx(25.36, abs=1e-5)
    assert gap_b - gap_a == pytest.approx(3.0, abs=1e-5)
    assert rebuilt_gap == pytest.approx(gap_b, abs=1e-5)
    for throats in (throats_a, throats_b, rebuilt_throats):
        assert throats == pytest.approx([4.29, 4.29], abs=1e-5)
    for pockets in (pockets_a, pockets_b, rebuilt_pockets):
        assert pockets == pytest.approx([6.06, 6.06], abs=1e-5)
