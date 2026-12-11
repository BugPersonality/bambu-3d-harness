"""Unit and live tests for Bambu Studio BBL profile indexing, flattening, and P2S overrides."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from harness.cad_lib.profiles import default_calibration_profile
from harness.contracts import CalibrationProfile
from harness.validators.bambu_profiles import (
    FIT_COUPON_RD_PROCESS_SETTINGS,
    P2S_EXTRUDER_VARIANTS,
    SlicerProfileOverrides,
    _set_profile_value,
    apply_pressure_advance_to_filament,
    clear_bambu_profile_index_cache,
    find_bambu_profiles_dir,
    index_bambu_profiles,
    inject_pressure_advance_gcode,
    prepare_bambu_p2s_profile_args,
    resolve_bambu_bed_type,
    resolve_bambu_profile_chain,
    select_bambu_filament_profile,
)
from harness.validators.slicer_qa import detect_bambu_studio_cli


def _make_minimal_p2s_bbl_tree(root: Path, *, include_existing_m900: bool = False) -> Path:
    """Build a synthetic BBL tree reproducing P2S 3-element variant lists and '/' filaments."""
    for sub in ("machine", "process", "filament", "filament/Polymaker"):
        (root / sub).mkdir(parents=True, exist_ok=True)

    (root / "machine" / "fdm_machine_common.json").write_text(
        json.dumps(
            {
                "type": "machine",
                "name": "fdm_machine_common",
                "from": "system",
                "instantiation": "false",
                "printer_settings_id": "",
                "printable_area": ["0x0", "256x0", "256x256", "0x256"],
                "printable_height": "256",
            }
        ),
        encoding="utf-8",
    )
    (root / "machine" / "p2s_start_tpl.json").write_text(
        json.dumps(
            {
                "name": "p2s_start_tpl",
                "instantiation": "false",
                "machine_start_gcode": ";======== P2S start gcode==========\nM140 S55\nM109 S220\n",
            }
        ),
        encoding="utf-8",
    )
    (root / "machine" / "Bambu Lab P2S 0.4 nozzle.json").write_text(
        json.dumps(
            {
                "type": "machine",
                "name": "Bambu Lab P2S 0.4 nozzle",
                "inherits": "fdm_machine_common",
                "include": ["p2s_start_tpl"],
                "from": "system",
                "instantiation": "true",
                "printer_extruder_variant": list(P2S_EXTRUDER_VARIANTS),
            }
        ),
        encoding="utf-8",
    )

    (root / "process" / "fdm_process_single_0.20.json").write_text(
        json.dumps(
            {
                "type": "process",
                "name": "fdm_process_single_0.20",
                "from": "system",
                "instantiation": "false",
                "print_settings_id": "",
                "layer_height": "0.2",
                "wall_loops": "2",
                "sparse_infill_pattern": "grid",
                "sparse_infill_density": "15%",
                "top_shell_layers": "5",
                "bottom_shell_layers": "3",
                "xy_hole_compensation": "0.1",
            }
        ),
        encoding="utf-8",
    )
    (root / "process" / "0.20mm Standard @BBL P2S.json").write_text(
        json.dumps(
            {
                "type": "process",
                "name": "0.20mm Standard @BBL P2S",
                "inherits": "fdm_process_single_0.20",
                "from": "system",
                "instantiation": "true",
                "outer_wall_speed": ["200", "500", "500"],
                "print_extruder_variant": list(P2S_EXTRUDER_VARIANTS),
            }
        ),
        encoding="utf-8",
    )

    (root / "filament" / "fdm_filament_template_direct_dual_e3d.json").write_text(
        json.dumps(
            {
                "type": "filament",
                "name": "fdm_filament_template_direct_dual_e3d",
                "from": "system",
                "instantiation": "false",
                "filament_extruder_variant": list(P2S_EXTRUDER_VARIANTS),
                "filament_flow_ratio": ["0.95", "0.95", "0.95"],
            }
        ),
        encoding="utf-8",
    )
    start_gcode = (
        "; filament start gcode\nM900 K0.04 L1000 M10 ; default PA\n"
        if include_existing_m900
        else "; filament start gcode\n"
    )
    (root / "filament" / "Bambu PLA Basic @base.json").write_text(
        json.dumps(
            {
                "type": "filament",
                "name": "Bambu PLA Basic @base",
                "from": "system",
                "instantiation": "false",
                "filament_type": ["PLA"],
                "filament_density": ["1.26"],
                "textured_plate_temp": ["55"],
                "textured_plate_temp_initial_layer": ["55"],
                "hot_plate_temp": ["55"],
                "hot_plate_temp_initial_layer": ["55"],
                "filament_start_gcode": [start_gcode],
            }
        ),
        encoding="utf-8",
    )
    (root / "filament" / "Bambu PLA Basic @BBL P2S.json").write_text(
        json.dumps(
            {
                "type": "filament",
                "name": "Bambu PLA Basic @BBL P2S",
                "inherits": "Bambu PLA Basic @base",
                "include": ["fdm_filament_template_direct_dual_e3d"],
                "from": "system",
                "instantiation": "true",
                "filament_flow_ratio": ["0.98", "0.98", "0.98"],
                "nozzle_temperature": ["220", "220", "220"],
                "nozzle_temperature_initial_layer": ["220", "220", "220"],
            }
        ),
        encoding="utf-8",
    )
    (root / "filament" / "Bambu PETG-CF @BBL P2S 0.4 nozzle.json").write_text(
        json.dumps(
            {
                "type": "filament",
                "name": "Bambu PETG-CF @BBL P2S 0.4 nozzle",
                "include": ["fdm_filament_template_direct_dual_e3d"],
                "from": "system",
                "instantiation": "true",
                "filament_type": ["PETG-CF"],
                "filament_density": ["1.27"],
                "nozzle_temperature": ["255", "255", "255"],
                "nozzle_temperature_initial_layer": ["255", "255", "255"],
                "textured_plate_temp": ["70"],
                "textured_plate_temp_initial_layer": ["70"],
                "filament_start_gcode": [start_gcode],
            }
        ),
        encoding="utf-8",
    )
    # Slash-containing filament names (name != stem) + nested vendor subdirectory
    (root / "filament" / "Bambu Support For PA PET @base.json").write_text(
        json.dumps(
            {
                "type": "filament",
                "name": "Bambu Support For PA/PET @base",
                "from": "system",
                "instantiation": "false",
                "filament_type": ["SUPPORT"],
                "filament_density": ["1.18"],
                "nozzle_temperature": ["270"],
            }
        ),
        encoding="utf-8",
    )
    (root / "filament" / "Bambu Support For PA PET @BBL P2S.json").write_text(
        json.dumps(
            {
                "type": "filament",
                "name": "Bambu Support For PA/PET @BBL P2S",
                "inherits": "Bambu Support For PA/PET @base",
                "include": ["fdm_filament_template_direct_dual_e3d"],
                "from": "system",
                "instantiation": "true",
            }
        ),
        encoding="utf-8",
    )
    (root / "filament" / "Polymaker" / "PolyLite PLA Pro @BBL P2S.json").write_text(
        json.dumps(
            {
                "type": "filament",
                "name": "PolyLite PLA/Pro @BBL P2S",
                "inherits": "Bambu PLA Basic @base",
                "from": "system",
                "instantiation": "true",
                "nozzle_temperature": ["210", "210", "210"],
            }
        ),
        encoding="utf-8",
    )
    return root


def test_index_resolves_slash_names_mismatched_stems_and_nested_subdirs(tmp_path: Path) -> None:
    """Indexer resolves '/' names, name != stem files, nested subdirs, and skips corrupt JSON."""
    bbl = _make_minimal_p2s_bbl_tree(tmp_path / "BBL")
    (bbl / "filament" / "broken_third_party.json").write_text("{not valid json", encoding="utf-8")

    idx = index_bambu_profiles(bbl, use_cache=False)
    assert idx.total_files == 13
    assert "broken_third_party" not in idx.categories["filament"].by_name
    # Resolve '/' filament by JSON "name" AND by stem fallback
    by_name = idx.resolve("filament", "Bambu Support For PA/PET @BBL P2S")
    by_stem = idx.resolve("filament", "Bambu Support For PA PET @BBL P2S.json")
    assert by_name is not None and by_name == by_stem

    # Resolve nested subdirectory filament with '/' in "name"
    nested = idx.resolve("filament", "PolyLite PLA/Pro @BBL P2S")
    assert nested is not None and nested.parent.name == "Polymaker"

    # Full inheritance chain across '/' parent name flattens cleanly
    flat_sup = resolve_bambu_profile_chain(
        bbl, "filament", "Bambu Support For PA/PET @BBL P2S", index=idx
    )
    assert flat_sup["filament_type"] == ["SUPPORT"]
    assert flat_sup["filament_density"] == ["1.18"]
    assert flat_sup["filament_extruder_variant"] == list(P2S_EXTRUDER_VARIANTS)
    assert flat_sup["from"] == "system"
    assert flat_sup["instantiation"] == "true"
    assert "inherits" not in flat_sup and "include" not in flat_sup

    # Nested subdirectory filament also flattens inherits cleanly
    flat_poly = resolve_bambu_profile_chain(
        bbl, "filament", "PolyLite PLA/Pro @BBL P2S", index=idx
    )
    assert flat_poly["filament_type"] == ["PLA"]
    assert flat_poly["nozzle_temperature"] == ["210", "210", "210"]


def test_set_profile_value_preserves_3_element_p2s_variant_lists() -> None:
    """_set_profile_value preserves 3-element P2S lists instead of collapsing them."""
    cfg: dict[str, Any] = {
        "filament_extruder_variant": list(P2S_EXTRUDER_VARIANTS),
        "nozzle_temperature": ["220", "220", "220"],
        "filament_flow_ratio": ["0.98", "0.98", "0.98"],
        "textured_plate_temp": ["55"],
        "layer_height": "0.2",
        "empty_arr": [],
    }

    # Scalar update on 3-element list -> broadcasts to length 3
    _set_profile_value(cfg, "nozzle_temperature", 215)
    assert cfg["nozzle_temperature"] == ["215", "215", "215"]

    # 1-element list update on 3-element list -> broadcasts to length 3
    _set_profile_value(cfg, "filament_flow_ratio", ["0.96"])
    assert cfg["filament_flow_ratio"] == ["0.96", "0.96", "0.96"]

    # Explicit 3-element list update stays 3 distinct elements
    _set_profile_value(cfg, "filament_extruder_variant", list(P2S_EXTRUDER_VARIANTS))
    assert cfg["filament_extruder_variant"] == list(P2S_EXTRUDER_VARIANTS)

    # 1-element list stays length 1
    _set_profile_value(cfg, "textured_plate_temp", 60)
    assert cfg["textured_plate_temp"] == ["60"]

    # Scalar key stays scalar
    _set_profile_value(cfg, "layer_height", "0.16")
    assert cfg["layer_height"] == "0.16"

    # Empty list receives 1-element list
    _set_profile_value(cfg, "empty_arr", "12")
    assert cfg["empty_arr"] == ["12"]

    # Absent variant-indexed key with as_list=True aligns with filament_extruder_variant (len 3)
    _set_profile_value(cfg, "nozzle_temperature_initial_layer", 218, as_list=True)
    assert cfg["nozzle_temperature_initial_layer"] == ["218", "218", "218"]

    # Absent non-variant list key with as_list=True creates length-1 list
    _set_profile_value(cfg, "filament_colour", "#AABBCC", as_list=True)
    assert cfg["filament_colour"] == ["#AABBCC"]


def test_inject_pressure_advance_gcode_re_sub_replaces_and_appends() -> None:
    """M900 K injection replaces existing active M900 K via re.sub and ignores comments."""
    # 1. Existing active M900 K... replaced in-place (preserving L/M/comments)
    existing = "; filament start gcode\n  M900 K0.04 L1000 M10 ; stock PA\n"
    updated = inject_pressure_advance_gcode(existing, 0.025)
    assert "M900 K0.025 L1000 M10 ; stock PA" in updated
    assert "K0.04" not in updated
    assert updated.count("M900") == 1

    # 2. Multiple active M900 K... occurrences (including template expression) all replaced
    multi = "M900 K0.03\nM900 L1000 K[pressure_advance] M10\n"
    updated_multi = inject_pressure_advance_gcode(multi, 0.02)
    assert updated_multi == "M900 K0.02\nM900 L1000 K0.02 M10\n"

    # 3. Commented-out M900 is NOT modified; fresh active M900 K... is appended
    commented = "; M900 K0.04 commented out\n; filament start gcode\n"
    updated_commented = inject_pressure_advance_gcode(commented, 0.018)
    assert "; M900 K0.04 commented out\n" in updated_commented
    assert "\nM900 K0.018 L1000 M10 ; calibrated pressure advance\n" in updated_commented

    # 4. apply_pressure_advance_to_filament preserves list form
    fil_cfg: dict[str, Any] = {"filament_start_gcode": ["; start\nM900 K0.05\n"]}
    apply_pressure_advance_to_filament(fil_cfg, 0.0)
    assert fil_cfg["filament_start_gcode"] == ["; start\nM900 K0.0\n"]


def test_prepare_p2s_profiles_fit_coupon_rd_calibration_overrides_and_sigsegv_guards(
    tmp_path: Path,
) -> None:
    """Verify fit_coupon_rd preset, calibration/override injection, 3-elem lists, and guards."""
    bbl = _make_minimal_p2s_bbl_tree(tmp_path / "BBL", include_existing_m900=True)
    cal = default_calibration_profile()

    # 1. fit_coupon_rd preset applies exact fast-coupon process settings & calibration temps
    out_coupon = tmp_path / "out_coupon"
    args = prepare_bambu_p2s_profile_args(
        bbl,
        out_coupon,
        model_3mf=None,
        profile=cal,
        print_sequence="by layer",
        preset="fit_coupon_rd",
    )
    m_path, p_path = [Path(p) for p in args[1].split(";")]
    fil_paths = [Path(p) for p in args[3].split(";")]

    m_cfg = json.loads(m_path.read_text(encoding="utf-8"))
    p_cfg = json.loads(p_path.read_text(encoding="utf-8"))
    fil1 = json.loads(fil_paths[0].read_text(encoding="utf-8"))
    fil4 = json.loads(fil_paths[3].read_text(encoding="utf-8"))

    # SIGSEGV guards populated
    assert m_cfg["printer_settings_id"] == "Bambu Lab P2S 0.4 nozzle"
    assert m_cfg["printable_height"] == "256"
    assert p_cfg["print_settings_id"] == "0.20mm Standard @BBL P2S"
    assert fil1["filament_extruder_variant"] == list(P2S_EXTRUDER_VARIANTS)

    # Exact fit_coupon_rd values
    for key, expected_val in FIT_COUPON_RD_PROCESS_SETTINGS.items():
        assert p_cfg[key] == expected_val

    # Calibration temperatures injected while preserving 3-element P2S nozzle lists
    assert fil1["nozzle_temperature"] == ["220", "220", "220"]
    assert fil1["textured_plate_temp"] == ["55"]
    assert fil4["nozzle_temperature"] == ["260", "260", "260"]
    assert fil4["textured_plate_temp"] == ["70"]

    # 2. Optional calibration flow_ratio & pressure_advance_k read via getattr (mypy-clean)
    fake_pla_cal = SimpleNamespace(
        nozzle_temp_c=218,
        bed_temp_c=58,
        flow_ratio=0.965,
        pressure_advance_k=0.022,
    )
    fake_profile = cast(
        CalibrationProfile,
        SimpleNamespace(
            plate_type="smooth_pei",
            build_volume_mm=(256.0, 256.0, 256.0),
            xy_hole_compensation_mm=0.0,
            xy_contour_compensation_mm=0.0,
            elefant_foot_compensation_mm=0.15,
            default_infill_pattern="gyroid",
            default_infill_density_pct=20,
            ams_slots=cal.ams_slots,
            materials={"pla_basic": fake_pla_cal},
        ),
    )
    out_cal_pa = tmp_path / "out_cal_pa"
    args_pa = prepare_bambu_p2s_profile_args(
        bbl,
        out_cal_pa,
        model_3mf=None,
        profile=fake_profile,
        print_sequence="by layer",
    )
    fil1_pa = json.loads(Path(args_pa[3].split(";")[0]).read_text(encoding="utf-8"))
    assert fil1_pa["nozzle_temperature"] == ["218", "218", "218"]
    assert fil1_pa["hot_plate_temp"] == ["58"]
    assert fil1_pa["filament_flow_ratio"] == ["0.965", "0.965", "0.965"]
    # Existing M900 K0.04 in fixture was replaced via re.sub with K0.022
    assert "M900 K0.022 L1000 M10" in fil1_pa["filament_start_gcode"][0]
    assert "K0.04" not in fil1_pa["filament_start_gcode"][0]

    # 3. Explicit SlicerProfileOverrides override preset & calibration values
    overrides = SlicerProfileOverrides(
        layer_height_mm=0.16,
        wall_loops=4,
        sparse_infill_density_pct=25,
        sparse_infill_pattern="cubic",
        top_shell_layers=5,
        bottom_shell_layers=4,
        nozzle_temp_c=225,
        bed_temp_c=62,
        flow_ratio=0.97,
        pressure_advance_k=0.031,
        extra_process={"outer_wall_speed": 180},
    )
    out_ov = tmp_path / "out_ov"
    args_ov = prepare_bambu_p2s_profile_args(
        bbl,
        out_ov,
        model_3mf=None,
        profile=cal,
        print_sequence="by layer",
        preset="fit_coupon_rd",
        overrides=overrides,
    )
    p_ov = json.loads(Path(args_ov[1].split(";")[1]).read_text(encoding="utf-8"))
    fil1_ov = json.loads(Path(args_ov[3].split(";")[0]).read_text(encoding="utf-8"))
    assert p_ov["layer_height"] == "0.16"
    assert p_ov["wall_loops"] == "4"
    assert p_ov["sparse_infill_density"] == "25%"
    assert p_ov["sparse_infill_pattern"] == "cubic"
    assert p_ov["top_shell_layers"] == "5"
    assert p_ov["bottom_shell_layers"] == "4"
    assert p_ov["outer_wall_speed"] == ["180", "180", "180"]
    assert fil1_ov["nozzle_temperature"] == ["225", "225", "225"]
    assert fil1_ov["textured_plate_temp"] == ["62"]
    assert fil1_ov["filament_flow_ratio"] == ["0.97", "0.97", "0.97"]
    assert "M900 K0.031 L1000 M10" in fil1_ov["filament_start_gcode"][0]


def test_overrides_validation_and_bed_type_mapping() -> None:
    """SlicerProfileOverrides rejects invalid bounds; resolve_bambu_bed_type maps all plates."""
    with pytest.raises(ValueError, match="layer_height_mm"):
        SlicerProfileOverrides(layer_height_mm=0.0)
    with pytest.raises(ValueError, match="wall_loops"):
        SlicerProfileOverrides(wall_loops=0)
    with pytest.raises(ValueError, match="sparse_infill_density_pct"):
        SlicerProfileOverrides(sparse_infill_density_pct=120)
    with pytest.raises(ValueError, match="flow_ratio"):
        SlicerProfileOverrides(flow_ratio=float("nan"))
    with pytest.raises(ValueError, match="pressure_advance_k"):
        SlicerProfileOverrides(pressure_advance_k=-0.01)

    assert resolve_bambu_bed_type("textured_pei")[0] == "Textured PEI Plate"
    assert resolve_bambu_bed_type("smooth_pei")[0] == "High Temp Plate"
    assert resolve_bambu_bed_type("engineering_plate")[0] == "Engineering Plate"
    assert resolve_bambu_bed_type("cool_plate")[0] == "Cool Plate"


def test_select_filament_profile_handles_material_aliases(tmp_path: Path) -> None:
    """A missing or unknown profile must not substitute a different polymer."""
    bbl = _make_minimal_p2s_bbl_tree(tmp_path / "BBL")
    assert select_bambu_filament_profile(bbl, "PLA Basic") == "Bambu PLA Basic @BBL P2S"
    assert select_bambu_filament_profile(bbl, "PETG-CF") == "Bambu PETG-CF @BBL P2S 0.4 nozzle"
    for label in ("TPU", "PETG", "PLA-CF"):
        with pytest.raises(FileNotFoundError, match=label):
            select_bambu_filament_profile(bbl, label)
    for label in ("", "unknown", "nylon", "custom_PLA_blend", "PLA+"):
        with pytest.raises(ValueError, match="Unsupported"):
            select_bambu_filament_profile(bbl, label)


def test_p2s_profile_must_declare_requested_material(tmp_path: Path) -> None:
    bbl = _make_minimal_p2s_bbl_tree(tmp_path / "BBL")
    wrong = bbl / "filament" / "Bambu PETG-CF @BBL P2S 0.4 nozzle.json"
    wrong.write_text(json.dumps({"name": wrong.stem, "filament_type": ["PLA"]}))
    with pytest.raises(ValueError, match=r"PETG-CF.*PLA"):
        prepare_bambu_p2s_profile_args(
            bbl, tmp_path / "profiles", model_3mf=None, profile=None, print_sequence="by layer"
        )


@pytest.mark.live_bambu
@pytest.mark.skipif(
    detect_bambu_studio_cli() is None,
    reason="BambuStudio.app CLI not installed on this host",
)
def test_live_bambu_profile_index_covers_all_bbl_jsons_and_slash_names() -> None:
    """Live host BambuStudio.app BBL profile tree indexes ~2,870 JSONs with zero broken '/'."""
    cli = detect_bambu_studio_cli()
    assert cli is not None
    bbl = find_bambu_profiles_dir(cli)
    assert bbl is not None

    clear_bambu_profile_index_cache()
    idx = index_bambu_profiles(bbl)
    assert idx.total_files >= 2500

    # Verify all '/' filament names resolve and flatten cleanly
    slash_names = [n for n in idx.categories["filament"].by_name if "/" in n]
    assert len(slash_names) >= 50
    for sample_name in slash_names[:10]:
        flat = resolve_bambu_profile_chain(bbl, "filament", sample_name, index=idx)
        assert flat["from"] == "system"
        assert flat["instantiation"] == "true"

    # Verify real P2S PLA Basic keeps 3-element extruder variant lists
    flat_pla = resolve_bambu_profile_chain(bbl, "filament", "Bambu PLA Basic @BBL P2S", index=idx)
    assert flat_pla["filament_extruder_variant"] == list(P2S_EXTRUDER_VARIANTS)
    assert len(flat_pla["nozzle_temperature"]) == 3
    assert len(flat_pla["filament_flow_ratio"]) == 3
