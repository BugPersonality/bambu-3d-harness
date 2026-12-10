"""Tests for Stage P1-D: Searchable CAD library catalog, fasteners, hinges, brackets, MCP & CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import build123d as bd
import library
import pytest
from mcp import types

import harness.cad_lib as cad_lib
from harness.cad_lib.brackets import (
    cable_winding_ear,
    check_cable_winding_ear_strength,
    gopro_action_flange,
    gusset_rib,
    mounting_ear_tab,
    split_tube_clamp,
    strap_slot_loop,
)
from harness.cad_lib.catalog import (
    RESERVED_EXTENSION_CATEGORIES,
    CadLibraryIndex,
    ComponentParameterSpec,
    LibraryComponentSpec,
    get_cad_component,
    list_cad_categories,
    list_cad_components,
    search_cad_library,
)
from harness.cad_lib.fasteners import (
    bearing_seat_pocket,
    captive_hex_nut_trap,
    captive_square_nut_trap,
    get_bearing_spec,
    get_hex_nut_spec,
    get_square_nut_spec,
    printable_iso_thread,
    screw_clearance_bore,
    screw_counterbore_cutter,
    screw_countersink_cutter,
)
from harness.cad_lib.hinges import (
    detent_visor_pivot,
    knuckle_pin_hinge,
    print_in_place_hinge,
)
from harness.cad_sandbox import validate_cad_script_ast
from harness.cli_library import main as cli_library_main
from harness.mcp.tools_library import (
    handle_get_cad_component,
    handle_search_cad_library,
    handle_search_workshop_memory,
)
from harness.mcp_server import create_mcp_server
from harness.project import create_project

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 1. Zero-OCCT Import & Facade Parity Invariants
# ---------------------------------------------------------------------------


def test_catalog_and_cli_import_without_occt_or_build123d() -> None:
    """Importing catalog, cli_library, cad_lib, and library must never pull in OCP/build123d."""
    probe = (
        "import sys\n"
        "import harness.cad_lib.catalog as cat\n"
        "import harness.cli_library as cli_lib\n"
        "import harness.cad_lib as cad_lib\n"
        "import library\n"
        "assert cat.search_cad_library('визор')\n"
        "assert library.__all__ == cad_lib.__all__\n"
        "loaded = [m for m in ('OCP', 'build123d', 'bd_warehouse', 'trimesh', 'manifold3d') "
        "if m in sys.modules]\n"
        "assert not loaded, f'Heavy native modules eagerly imported: {loaded}'\n"
        "print('OK', len(cat.list_cad_components()))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert proc.stdout.strip().startswith("OK ")


def test_library_facade_exports_match_cad_lib_all() -> None:
    """``library.__all__`` must stay strictly identical to ``harness.cad_lib.__all__``."""
    assert library.__all__ == cad_lib.__all__
    assert len(set(library.__all__)) == len(library.__all__)

    # Every catalog component must be exported from both harness.cad_lib and library
    exported = set(cad_lib.__all__)
    for spec in list_cad_components():
        assert spec.name in exported, (
            f"Catalog component {spec.name!r} missing from cad_lib.__all__"
        )
        assert getattr(library, spec.name) is getattr(cad_lib, spec.name)


# ---------------------------------------------------------------------------
# 2. Bilingual RU + EN FTS5 Catalog Search & Extensibility
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("query", "expected_any_top3"),
    [
        ("visor", {"detent_visor_pivot"}),
        ("визор", {"detent_visor_pivot"}),
        ("козырёк", {"detent_visor_pivot"}),
        ("козырек", {"detent_visor_pivot"}),
        ("hinge", {"knuckle_pin_hinge", "print_in_place_hinge", "detent_visor_pivot"}),
        ("шарнир", {"knuckle_pin_hinge", "print_in_place_hinge", "detent_visor_pivot"}),
        ("петля", {"knuckle_pin_hinge", "print_in_place_hinge"}),
        ("cable ear", {"cable_winding_ear"}),
        ("ушко для кабеля", {"cable_winding_ear"}),
        ("кабель", {"cable_winding_ear"}),
        ("nut trap", {"captive_hex_nut_trap", "captive_square_nut_trap"}),
        ("квадратная гайка", {"captive_square_nut_trap"}),
        ("гайка", {"captive_hex_nut_trap", "captive_square_nut_trap"}),
        ("bearing", {"bearing_seat_pocket"}),
        ("подшипник", {"bearing_seat_pocket"}),
        ("clamp", {"split_tube_clamp"}),
        ("хомут", {"split_tube_clamp"}),
        ("bayonet", {"bayonet_cap", "bayonet_housing_cutters"}),
        ("байонет", {"bayonet_cap", "bayonet_housing_cutters"}),
        ("snap fit", {"cantilever_snap_fit", "cantilever_snap_fit_catch"}),
        ("защёлка", {"cantilever_snap_fit", "cantilever_snap_fit_catch"}),
        ("heat-set insert", {"heat_set_insert_pocket", "heat_set_insert_boss"}),
        ("вплавляемая гайка", {"heat_set_insert_pocket", "heat_set_insert_boss"}),
        ("magnet", {"magnet_pocket_press_fit", "magnet_pocket_captive", "magnet_bar_pocket"}),
        ("магнит", {"magnet_pocket_press_fit", "magnet_pocket_captive", "magnet_bar_pocket"}),
        ("coupon", {"build_p2s_calibration_coupon", "build_fit_test_coupon"}),
        ("купон", {"build_p2s_calibration_coupon", "build_fit_test_coupon"}),
        ("gopro", {"gopro_action_flange"}),
        ("стропа", {"strap_slot_loop"}),
        ("резьба", {"printable_iso_thread"}),
        ("жертвенный мостик", {"screw_counterbore_cutter"}),
    ],
)
def test_bilingual_fts5_search_queries(query: str, expected_any_top3: set[str]) -> None:
    hits = search_cad_library(query, limit=5)
    assert hits, f"Expected matches for bilingual query {query!r}"
    top3 = {h.spec.name for h in hits[:3]}
    assert top3 & expected_any_top3, f"Query {query!r}: top3={top3} missed {expected_any_top3}"


def test_catalog_category_filter_and_extensibility() -> None:
    cats = list_cad_categories()
    for required_cat in (
        "fasteners",
        "hinges",
        "brackets",
        "joints",
        "inserts",
        "magnets",
        "closures",
        "mounts",
        "coupons",
        "plate",
        "profiles",
    ):
        assert required_cat in cats

    hinge_hits = search_cad_library("", category="hinges", limit=20)
    assert {h.spec.name for h in hinge_hits} == {
        "detent_visor_pivot",
        "knuckle_pin_hinge",
        "print_in_place_hinge",
    }

    # Verify case-insensitive exact lookup
    spec = get_cad_component("DETENT_VISOR_PIVOT")
    assert spec is not None
    assert spec.name == "detent_visor_pivot"
    assert spec.signature
    assert spec.dfam_notes
    assert spec.calibration_rules
    assert spec.usage_snippet

    # Verify clean extensibility for future mechanics / rails / gears modules
    assert set(RESERVED_EXTENSION_CATEGORIES) == {"mechanics", "rails", "gears"}
    isolated = CadLibraryIndex(list_cad_components())
    isolated.add(
        LibraryComponentSpec(
            name="spur_gear_placeholder",
            module="harness.cad_lib.gears",
            category="gears",
            kind="solid",
            summary_en="Involute spur gear primitive.",
            summary_ru="Эвольвентная шестерня.",
            signature="spur_gear_placeholder() -> bd.Part",
            parameters=(ComponentParameterSpec("teeth", "int", "20", "Tooth count"),),
            tags_en=("gear", "spur gear"),
            tags_ru=("шестерня", "зубчатое колесо"),
            dfam_notes=("Use >= 0.8 module on 0.4 mm nozzle.",),
            calibration_rules=("[CAL-04] backlash clearance.",),
            usage_snippet="result = bd.Cylinder(10.0, 5.0)",
        )
    )
    assert "gears" in isolated.categories()
    assert isolated.search("шестерня", category="gears")[0].spec.name == "spur_gear_placeholder"


def test_catalog_thread_safety_under_concurrent_workers() -> None:
    """Global FTS5 catalog must safely serve concurrent worker threads (FastMCP/anyio)."""
    # Initialize on main thread first, then query concurrently from worker pool threads
    assert search_cad_library("visor", limit=1)[0].spec.name == "detent_visor_pivot"

    queries = [
        "visor",
        "визор",
        "hinge",
        "шарнир",
        "cable ear",
        "квадратная гайка",
        "подшипник",
        "bayonet",
    ] * 4

    def _worker(q: str) -> str:
        hits = search_cad_library(q, limit=5)
        assert hits
        spec = get_cad_component(hits[0].spec.name)
        assert spec is not None
        assert len(list_cad_categories()) >= 11
        return spec.name

    with ThreadPoolExecutor(max_workers=8) as pool:
        names = list(pool.map(_worker, queries))
    assert len(names) == len(queries)
    assert "detent_visor_pivot" in names
    assert "bearing_seat_pocket" in names


# ---------------------------------------------------------------------------
# 3. Fasteners, Hinges & Brackets Geometric & Mechanical Assertions
# ---------------------------------------------------------------------------


def test_fasteners_geometric_and_dfam_invariants() -> None:
    # Monotonic bore diameters across close < normal < loose
    d_close = screw_clearance_bore("M4", 10.0, fit="close").bounding_box().size.X
    d_norm = screw_clearance_bore("M4", 10.0, fit="normal").bounding_box().size.X
    d_loose = screw_clearance_bore("M4", 10.0, fit="loose").bounding_box().size.X
    assert d_close < d_norm < d_loose

    td_x = screw_clearance_bore("M3", 12.0, teardrop=True, axis="X")
    td_y = screw_clearance_bore("M3", 12.0, teardrop=True, axis="Y")
    assert td_x.is_valid and td_y.is_valid
    assert td_x.bounding_box().size.Z > td_x.bounding_box().size.Y  # +Z pointed teardrop apex

    # Sacrificial single-layer 0.2 mm bridge preserves uncut membrane inside counterbore
    blk = bd.Box(20.0, 20.0, 12.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    plain = blk - (bd.Pos(0.0, 0.0, 12.0) * screw_counterbore_cutter("M4", 8.0))
    bridged = blk - (
        bd.Pos(0.0, 0.0, 12.0)
        * screw_counterbore_cutter("M4", 8.0, sacrificial_bridge=True, bridge_thickness_mm=0.2)
    )
    assert plain.is_valid and bridged.is_valid
    assert bridged.volume > plain.volume + 2.0

    # Countersink M2..M8
    for sz in ("M2", "M2.5", "M3", "M4", "M6", "M8"):
        cs = screw_countersink_cutter(sz, 8.0)
        assert cs.is_valid and cs.volume > 0.0

    # Hex nut ISO 4032 M2..M8
    assert get_hex_nut_spec("M3").across_flats_mm == pytest.approx(5.5)
    for st in ("drop_in", "side_slot"):
        hn = captive_hex_nut_trap("M5", style=st)
        assert hn.is_valid and hn.volume > 0.0

    # Square nut DIN 562 (M3/M4) vs DIN 557 (M5+)
    assert get_square_nut_spec("M3").standard == "din562"
    assert get_square_nut_spec("M4").standard == "din562"
    assert get_square_nut_spec("M5").standard == "din557"
    assert get_square_nut_spec("M6").standard == "din557"
    assert get_square_nut_spec("M8").standard == "din557"
    for sz in ("M3", "M4", "M5", "M8"):
        sn = captive_square_nut_trap(sz, style="side_slot")
        assert sn.is_valid and sn.volume > 0.0

    # Printable ISO thread: zero interference between external bolt and phase-locked internal cut
    bolt = printable_iso_thread("M10", 10.0, external=True)
    cutter = printable_iso_thread("M10", 10.0, external=False)
    nut = (
        bd.Cylinder(radius=9.0, height=10.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        - cutter
    )
    overlap = bolt & nut
    overlap_vol = sum(float(s.volume) for s in overlap.solids()) if overlap else 0.0
    assert bolt.is_valid and bolt.volume > 400.0
    assert nut.is_valid and nut.volume > 1000.0
    assert overlap_vol < 1e-6

    with pytest.raises(ValueError, match="M6"):
        printable_iso_thread("M3", 10.0)

    # Bearing pockets 608 / 688 / 6000: slip OD > press OD
    for code in ("608", "688", "6000"):
        spec = get_bearing_spec(code)
        p_press = bearing_seat_pocket(code, fit="press", retention_lip=True)
        p_slip = bearing_seat_pocket(code, fit="slip", retention_lip=True)
        assert p_press.is_valid and p_slip.is_valid
        assert p_slip.bounding_box().size.X > p_press.bounding_box().size.X
        assert spec.outer_diameter_mm < p_press.bounding_box().size.X


def test_fasteners_inside_buildpart_never_leak_phantom_bd_warehouse_solids() -> None:
    """Regression guard: bd_warehouse objects must use Mode.PRIVATE inside BuildPart contexts."""
    with bd.BuildPart() as bp:
        bd.Box(20.0, 20.0, 10.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        bore = screw_clearance_bore("M3", 12.0)
        trap = captive_hex_nut_trap("M3", style="drop_in")
        sq = captive_square_nut_trap("M5", style="side_slot")
        bd.insert(bd.Pos(5.0, 0.0, 10.0) * bore, mode=bd.Mode.SUBTRACT)
        bd.insert(bd.Pos(-5.0, 0.0, 10.0) * trap, mode=bd.Mode.SUBTRACT)
        bd.insert(bd.Pos(0.0, 0.0, 3.0) * sq, mode=bd.Mode.SUBTRACT)

    assert bp.part is not None
    assert len(bp.part.solids()) == 1
    assert bp.part.bounding_box().min.Z >= -1e-4


def test_hinges_zero_overlap_and_bed_seating() -> None:
    # 1. knuckle_pin_hinge
    kh = knuckle_pin_hinge()
    assert isinstance(kh, bd.Compound)
    la, lb = list(kh.children)
    assert len(la.solids()) == 1 and len(lb.solids()) == 1
    ov_kh = la & lb
    assert (sum(float(s.volume) for s in ov_kh.solids()) if ov_kh else 0.0) < 1e-6
    assert abs(kh.bounding_box().min.Z) < 1e-3

    # 2. detent_visor_pivot (single-solid stator/rotor + zero overlap in assembled odd & even stops)
    for mode in ("both", "stator", "rotor", "assembled"):
        dp = detent_visor_pivot(part=mode)
        assert dp.is_valid and dp.volume > 0.0
        assert abs(dp.bounding_box().min.Z) < 1e-3

    for npos in (5, 4):
        asm = detent_visor_pivot(num_positions=npos, part="assembled")
        assert isinstance(asm, bd.Compound)
        st, rt = list(asm.children)
        assert st.is_valid and rt.is_valid
        assert len(st.solids()) == 1 and len(rt.solids()) == 1
        ov_dp = st & rt
        assert (sum(float(s.volume) for s in ov_dp.solids()) if ov_dp else 0.0) < 1e-6

    # 3. print_in_place_hinge
    pip = print_in_place_hinge()
    pa, pb = list(pip.children)
    assert len(pa.solids()) == 1 and len(pb.solids()) == 1
    ov_pip = pa & pb
    assert (sum(float(s.volume) for s in ov_pip.solids()) if ov_pip else 0.0) < 1e-6
    assert abs(pip.bounding_box().min.Z) < 1e-3


def test_brackets_geometry_and_cable_ear_15n_stress_guard() -> None:
    # Default cable ear safely passes 15 N pull in both PLA Basic and PETG-CF
    for mat in ("pla_basic", "petg_cf"):
        chk = check_cable_winding_ear_strength(
            reach_mm=18.0, width_mm=16.0, thickness_mm=6.0, material=mat
        )
        assert chk.passes and chk.safety_factor >= 2.0

    ear = cable_winding_ear()
    assert ear.is_valid and len(ear.solids()) == 1 and abs(ear.bounding_box().min.Z) < 1e-3

    # Sharp unfilleted root rejected in strict mode
    with pytest.raises(ValueError, match="root_fillet_mm"):
        cable_winding_ear(root_fillet_mm=0.2)

    # Fragile cantilever ear fails 15 N / elevated bending check with actionable error
    with pytest.raises(ValueError, match="cantilever stress check"):
        cable_winding_ear(
            reach_mm=45.0,
            width_mm=6.0,
            thickness_mm=2.5,
            gusset_depth_mm=0.0,
            root_fillet_mm=2.0,
            design_load_n=25.0,
        )

    # Other brackets build clean Z=0 solids
    assert gusset_rib(concave_radius_mm=18.0).is_valid
    assert mounting_ear_tab("M4", 5.0, bore_style="slot").is_valid
    gp3 = gopro_action_flange(prongs=3, include_nut_pocket=True)
    gp2 = gopro_action_flange(prongs=2, include_nut_pocket=False)
    assert gp3.is_valid and gp2.is_valid
    assert abs(gp3.bounding_box().min.Z) < 1e-3

    c_clamp = split_tube_clamp(20.0, 14.0, style="c_clamp", screw_size="M4")
    two_pc = split_tube_clamp(20.0, 14.0, style="two_piece", screw_size="M3")
    assert len(c_clamp.solids()) == 1
    assert len(two_pc.solids()) == 2
    assert strap_slot_loop(25.0, 3.0).is_valid


# ---------------------------------------------------------------------------
# 4. CI Snippet Execution Test — Every Catalog Component Must Build Valid Solid
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("spec", list_cad_components(), ids=lambda s: s.name)
def test_catalog_usage_snippet_builds_valid_solid(spec: LibraryComponentSpec) -> None:
    """Execute every catalog ``usage_snippet`` in real build123d & validate AST + B-Rep."""
    sandbox_script = "import build123d as bd\n" + spec.usage_snippet + "\n"
    violations = validate_cad_script_ast(sandbox_script)
    assert not violations, f"{spec.name} snippet failed CAD sandbox AST check: {violations}"

    namespace: dict[str, Any] = {"bd": bd}
    exec(spec.usage_snippet, namespace)
    assert "result" in namespace, f"{spec.name} usage_snippet must bind `result`"

    result = namespace["result"]
    assert isinstance(result, bd.Shape), (
        f"{spec.name} usage_snippet produced {type(result)!r}, expected build123d.Shape"
    )
    assert result.is_valid, f"{spec.name} usage_snippet produced invalid OCCT shape"

    solids = list(result.solids())
    assert solids, f"{spec.name} usage_snippet produced zero solids"
    total_volume = sum(float(s.volume) for s in solids)
    assert total_volume > 0.0, f"{spec.name} usage_snippet produced non-positive volume"

    bb = result.bounding_box()
    assert bb.size.X > 0.0 and bb.size.Y > 0.0 and bb.size.Z > 0.0, (
        f"{spec.name} usage_snippet produced degenerate bounding box: {bb}"
    )


# ---------------------------------------------------------------------------
# 5. MCP Tool Handlers & CLI Helper Tests
# ---------------------------------------------------------------------------


def test_mcp_library_and_memory_handlers(tmp_path: Path) -> None:
    # Copy workshop/ into tmp_path and scaffold a project so memory search works end-to-end
    ws_dst = tmp_path / "workshop"
    ws_dst.mkdir()
    for md_file in (REPO_ROOT / "workshop").glob("*.md"):
        (ws_dst / md_file.name).write_text(md_file.read_text(encoding="utf-8"), encoding="utf-8")

    create_project(
        slug="helmet-visor-mount",
        goal="Indexed detent visor mount for P2S PLA Basic",
        repo_root=tmp_path,
    )

    server = create_mcp_server(repo_root=tmp_path, allow_missing_studio_html=True)
    try:
        # Library tools are auto-registered by create_mcp_server
        # 1. handle_search_cad_library (EN + RU + error on unknown category)
        res_ru = handle_search_cad_library(server, query="визор", limit=5)
        assert not res_ru.isError
        assert res_ru.structuredContent is not None
        assert res_ru.structuredContent["ok"] is True
        assert res_ru.structuredContent["results"][0]["name"] == "detent_visor_pivot"

        res_bad_cat = handle_search_cad_library(server, query="hinge", category="nonexistent")
        assert res_bad_cat.isError
        assert res_bad_cat.structuredContent is not None
        assert res_bad_cat.structuredContent["error"] == "unknown_category"

        # 2. handle_get_cad_component (valid + unknown with fuzzy suggestions)
        res_comp = handle_get_cad_component(server, name="cable_winding_ear")
        assert not res_comp.isError
        assert res_comp.structuredContent is not None
        comp = res_comp.structuredContent["component"]
        assert comp["name"] == "cable_winding_ear"
        assert "cable_winding_ear" in comp["usage_snippet"]
        assert res_comp.content
        first_block = res_comp.content[0]
        assert isinstance(first_block, types.TextContent)
        assert "Signature:" in first_block.text

        res_missing = handle_get_cad_component(server, name="visor")
        assert res_missing.isError
        assert res_missing.structuredContent is not None
        assert "detent_visor_pivot" in res_missing.structuredContent["suggestions"]

        # 3. handle_search_workshop_memory (workshop + project brief + invalid source error)
        res_mem = handle_search_workshop_memory(server, query="helmet visor", limit=5)
        assert not res_mem.isError
        assert res_mem.structuredContent is not None
        assert res_mem.structuredContent["count"] >= 1
        assert any(
            h["source_type"] == "brief" and "helmet-visor-mount" in (h["project_id"] or "")
            for h in res_mem.structuredContent["hits"]
        )

        res_mem_bad = handle_search_workshop_memory(server, query="P2S", source_types=["bogus"])
        assert res_mem_bad.isError
        assert res_mem_bad.structuredContent is not None
        assert res_mem_bad.structuredContent["error"] == "invalid_source_types"
    finally:
        server.asset_server.stop()


def test_cli_library_search_show_and_list(capsys: pytest.CaptureFixture[str]) -> None:
    # 1. search --json (Russian query)
    rc = cli_library_main(["library", "search", "подшипник", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["count"] >= 1
    assert payload["results"][0]["name"] == "bearing_seat_pocket"

    # 2. search with --category plain text
    rc = cli_library_main(["library", "search", "hinge", "--category", "hinges"])
    assert rc == 0
    out_text = capsys.readouterr().out
    assert "knuckle_pin_hinge" in out_text

    # 3. show --json
    rc = cli_library_main(["library", "show", "detent_visor_pivot", "--json"])
    assert rc == 0
    comp = json.loads(capsys.readouterr().out)
    assert comp["name"] == "detent_visor_pivot"
    assert comp["category"] == "hinges"
    assert "usage_snippet" in comp

    # 4. list --category --json
    rc = cli_library_main(["library", "list", "--category", "brackets", "--json"])
    assert rc == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed["count"] == 6

    # 5. unknown component exits non-zero with helpful stderr suggestion
    rc = cli_library_main(["library", "show", "visor"])
    assert rc == 1
    err_text = capsys.readouterr().err
    assert "detent_visor_pivot" in err_text
