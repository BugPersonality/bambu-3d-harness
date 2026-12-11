"""Exercise the local image-to-relief and Blender runner examples."""

import json
import subprocess
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import numpy as np
import pytest
import trimesh
from PIL import Image
from scripts.model_relief_example import build_example
from scripts.render_showcase import main as render_showcase

from harness.config import IterationFiles
from harness.mesh.threemf import safe_xml_fromstring


@pytest.fixture(scope="module")
def relief(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("hybrid") / "relief"
    build_example(directory)
    return directory


def test_synthetic_relief_changes_only_above_the_socket_region(relief: Path) -> None:
    report = json.loads((relief / "measurements.json").read_text(encoding="utf-8"))
    assert report["status"] == "design_preview"
    assert report["mating_region_change_mm3"] == pytest.approx(0, abs=1e-5)
    ring, ridges = [report["variants"][name] for name in ("ring", "ridges")]
    assert abs(ring["cap_volume_mm3"] - ridges["cap_volume_mm3"]) > 10
    for measurement in (ring, ridges):
        assert measurement["correct_orientation_collision_mm3"] == pytest.approx(0, abs=1e-5)
        assert measurement["reversed_orientation_collision_mm3"] > 4
    assert (relief / "ring.png").read_bytes() != (relief / "ridges.png").read_bytes()

    for name in ("ring", "ridges"):
        variant = relief / name
        scene = trimesh.load_scene(variant / "preview.glb", process=False)
        (geometry,) = scene.geometry.values()
        colors = np.rint(geometry.visual.vertex_attributes["color"] * 255).astype(int)
        is_base = geometry.vertices[:, 0] < 0
        assert {tuple(color) for color in colors[is_base]} == {(228, 223, 214, 255)}
        assert {tuple(color) for color in colors[~is_base]} == {(41, 61, 80, 255)}

        with ZipFile(variant / "model.3mf") as archive:
            model = safe_xml_fromstring(archive.read("Metadata/model_settings.config"))
            parts = [
                {m.attrib["key"]: m.attrib["value"] for m in part.findall("metadata")}
                for part in model.findall("./object/part")
            ]
            assert [(part["name"], part["extruder"]) for part in parts] == [
                ("base", "1"),
                ("relief", "2"),
            ]
            settings = json.loads(archive.read("Metadata/project_settings.config"))
            assert settings["filament_colour"][:2] == ["#E4DFD6", "#293D50"]
            assert settings["filament_settings_id"][:2] == ["Bambu PLA Basic @BBL P2S"] * 2
            assert all(not entry.endswith(".gcode") for entry in archive.namelist())
        assert not (variant / IterationFiles.QA_SLICE).exists()
        assert not (variant / IterationFiles.REVIEW_JSON).exists()


def test_local_showcase_cli_reports_fresh_output_and_preserves_old_image_on_no_output(
    relief: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    blender = tmp_path / "fake_blender"
    blender.touch(mode=0o700)
    manifest = relief / "ring" / "showcase.json"
    output = tmp_path / "showcase"
    should_render = True

    def blender_double(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert Path(cmd[0]) == blender
        assert cmd[1:3] == ["--background", "--factory-startup"]
        assert Path(cmd[cmd.index("--python") + 1]).name == "blender_showcase_worker.py"
        config = json.loads(Path(cmd[cmd.index("--config") + 1]).read_text(encoding="utf-8"))
        assert config["device"] == "CPU"
        resolved_paths = [Path(part["mesh_path"]) for part in config["parts"]]
        assert resolved_paths == [manifest.parent / "base.stl", manifest.parent / "relief.stl"]
        assert all(path.is_file() for path in resolved_paths)
        if should_render:
            Image.new("RGB", (4, 4), "navy").save(config["output_image_path"])
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr("harness.render.blender_showcase.subprocess.run", blender_double)
    args = [str(manifest), "--output-dir", str(output), "--blender-bin", str(blender)]
    assert render_showcase(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "rendered"
    assert Path(result["rendered_images"][0]) == output / "showcase.png"
    old_image = (output / "showcase.png").read_bytes()

    should_render = False
    assert render_showcase(args) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "render_failed"
    assert result["rendered_images"] == []
    assert (output / "showcase.png").read_bytes() == old_image
