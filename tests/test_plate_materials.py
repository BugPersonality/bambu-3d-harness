"""The material assigned to a body must survive export to Bambu's slot metadata."""

import json
from pathlib import Path
from zipfile import ZipFile

import build123d as bd
import pytest
import trimesh

from harness.cad_lib.export import export_iteration_artifacts
from harness.cad_lib.profiles import default_calibration_profile
from harness.mesh.export import export_mesh_iteration_artifacts
from harness.mesh.threemf import (
    AmsSlotOverride,
    ThreeMFObjectSpec,
    ThreeMFPartSpec,
    ZColorBand,
    safe_xml_fromstring,
    write_bambu_3mf,
)


@pytest.mark.parametrize("kind", ["cad", "mesh", "spec", "band"])
def test_part_material_cannot_disagree_with_pla_slot(tmp_path: Path, kind: str) -> None:
    profile = default_calibration_profile()
    mesh = trimesh.creation.box()
    with pytest.raises(ValueError, match="Slot 1: incompatible materials"):
        if kind == "cad":
            export_iteration_artifacts(
                bd.Box(1, 1, 1),
                tmp_path,
                part_slots=[1],
                part_materials=["petg_cf"],
                profile=profile,
            )
        elif kind == "mesh":
            export_mesh_iteration_artifacts(
                mesh, tmp_path, part_slots=[1], part_materials=["petg_cf"], profile=profile
            )
        else:
            part = ThreeMFPartSpec("body", mesh, material_id="petg_cf" if kind == "spec" else None)
            bands = [ZColorBand(-1, 1, material_id="petg_cf")] if kind == "band" else []
            write_bambu_3mf(
                [ThreeMFObjectSpec("box", [part])],
                tmp_path / "model.3mf",
                z_color_swaps=bands,
                profile=profile,
            )
    assert not (tmp_path / "model.3mf").exists()


@pytest.mark.parametrize("kind", ["cad", "mesh", "spec"])
def test_slot_override_and_part_material_reach_the_same_3mf_entry(
    tmp_path: Path, kind: str
) -> None:
    profile = default_calibration_profile()
    overrides = {2: AmsSlotOverride(material_id="PETG-CF", nozzle_temp_c=258)}
    if kind == "cad":
        export_iteration_artifacts(
            bd.Box(1, 1, 1),
            tmp_path,
            part_slots=[2],
            part_materials=["petg_cf"],
            ams_overrides=overrides,
            profile=profile,
        )
    else:
        mesh = trimesh.creation.box()
        part = ThreeMFPartSpec("body", mesh, extruder=2, material_id="petg_cf")
        export_mesh_iteration_artifacts(
            part if kind == "spec" else mesh,
            tmp_path,
            part_slots=[2],
            part_materials=["petg_cf"],
            ams_overrides=overrides,
            profile=profile,
        )
    with ZipFile(tmp_path / "model.3mf") as archive:
        model = safe_xml_fromstring(archive.read("Metadata/model_settings.config"))
        settings = json.loads(archive.read("Metadata/project_settings.config"))
    assert {m.get("value") for m in model.findall(".//metadata[@key='extruder']")} == {"2"}
    assert settings["filament_type"][:2] == ["PLA", "PETG-CF"]
    assert settings["filament_settings_id"][1] == "Bambu PETG-CF @BBL P2S 0.4 nozzle"
    assert settings["nozzle_temperature"][1] == "258"


def test_unsupported_pla_plus_never_becomes_basic(tmp_path: Path) -> None:
    profile = default_calibration_profile()
    with pytest.raises(ValueError, match="pla_plus"):
        export_iteration_artifacts(bd.Box(1, 1, 1), tmp_path, material="PLA+", profile=profile)
    with pytest.raises(ValueError, match=r"Unsupported.*pla_plus"):
        export_mesh_iteration_artifacts(
            trimesh.creation.box(),
            tmp_path,
            profile=profile,
            ams_overrides={1: AmsSlotOverride(material_id="PLA+")},
        )
    assert not (tmp_path / "model.3mf").exists()


def test_implicit_material_uses_the_configured_slot(tmp_path: Path) -> None:
    profile = default_calibration_profile()
    export_mesh_iteration_artifacts(trimesh.creation.box(), tmp_path, profile=profile)
    with ZipFile(tmp_path / "model.3mf") as archive:
        settings = json.loads(archive.read("Metadata/project_settings.config"))
    assert settings["filament_type"][0] == "PLA"
    assert settings["filament_settings_id"][0] == "Bambu PLA Basic @BBL P2S"


def test_external_spool_cannot_silently_reuse_ams_profile(tmp_path: Path) -> None:
    mesh = trimesh.creation.box()
    with pytest.raises(ValueError, match="External spool"):
        export_mesh_iteration_artifacts(
            [mesh, mesh],
            tmp_path,
            part_slots=[1, 254],
            ams_overrides={254: AmsSlotOverride(material_id="tpu")},
            profile=default_calibration_profile(),
        )
    assert not (tmp_path / "model.3mf").exists()
