"""Verify the assembled relief and plate exports from a private local drawing."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw
from scripts.model_relief_example import _read_reference, main

from harness.mesh import load_mesh_cad_mm


def test_reference_relief(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "private-letter.png"
    output = tmp_path / "out"
    # A square F with a half-opacity middle stroke and transparent white background.
    image = Image.new("RGBA", (100, 100), (255, 255, 255, 0))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 19, 99), fill="white")
    draw.rectangle((0, 0, 99, 19), fill="white")
    draw.rectangle((20, 40, 59, 59), fill=(255, 255, 255, 128))
    image.save(source)
    monkeypatch.setattr(sys, "argv", ["relief", str(output), "--reference", str(source)])
    main()
    report = json.loads(capsys.readouterr().out)
    assert report == json.loads((output / "measurements.json").read_text())
    assert report["status"] == "design_preview"
    assert report["mating_region_change_mm3"] == pytest.approx(0, abs=1e-5)
    fit = report["variants"]["reference"]
    assert fit["correct_orientation_collision_mm3"] == pytest.approx(0, abs=1e-5)
    assert fit["reversed_orientation_collision_mm3"] > 4
    assert not list(output.rglob("*.png"))
    assert all(source.name.encode() not in p.read_bytes() for p in output.rglob("*") if p.is_file())

    variant = output / "reference"
    manifest = json.loads((variant / "showcase.json").read_text())
    assert [part["mesh_path"] for part in manifest["parts"]] == ["base.stl", "relief.stl"]
    for name in ("model.stl", "model.3mf", "preview.glb"):
        plate = load_mesh_cad_mm(variant / name)
        assert plate.is_volume and plate.body_count == 2
        np.testing.assert_allclose(plate.bounds, [[-29, -11, 0], [29, 11, 6]], atol=1e-5)

    cap = load_mesh_cad_mm(variant / "relief.stl")
    assert cap.is_volume
    x, y, z = cap.vertices.T
    # Top stroke at +Y, stem at -X, square drawing centered on the wider cap.
    assert z[(x == 7) & (y == 7)].max() == pytest.approx(8.8)
    assert z[(x == -7) & (y == -7)].max() == pytest.approx(8.8)
    assert z[(x == 7) & (y == -7)].max() == pytest.approx(7.2)
    assert z[(x == 0) & (y == 0)].max() == pytest.approx(8.0, abs=0.01)
    assert z[abs(x) > 9].max() == pytest.approx(7.2)


def test_16_bit_png_transparency_before_quantization(tmp_path: Path) -> None:
    source = tmp_path / "gray.png"
    image = Image.new("I;16", (97, 73), 32768)
    image.save(source, transparency=32768)
    assert _read_reference(source).getextrema() == (0, 0)

    # Neighboring samples share the same 8-bit shade but only one is transparent.
    image.putpixel((1, 0), 32769)
    image.putpixel((2, 0), 65535)
    image.save(source, transparency=32768)
    np.testing.assert_array_equal(np.asarray(_read_reference(source))[0, :3], [0, 128, 255])
    image.save(source)
    np.testing.assert_array_equal(np.asarray(_read_reference(source))[0, :3], [128, 128, 255])


def test_jpeg_orientation(tmp_path: Path) -> None:
    image = Image.new("L", (80, 40), 255)
    exif = Image.Exif()
    exif[274] = 6  # Rotate 90 degrees clockwise.
    source = tmp_path / "portrait.jpg"
    image.save(source, exif=exif)
    drawing = _read_reference(source)
    assert drawing.size == (97, 73)
    assert drawing.getpixel((48, 0)) == 255 and drawing.getpixel((0, 36)) == 0


@pytest.mark.parametrize("reason", ["corrupt", "oversize", "wrong_format"])
def test_invalid_reference(
    reason: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    source = tmp_path / "private-corrupt.png"
    if reason == "oversize":
        Image.new("L", (16_001, 1)).save(source)
    elif reason == "wrong_format":
        Image.new("L", (4, 4)).save(source, format="GIF")
    else:
        source.write_bytes(b"corrupt")
    output = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["relief", str(output), "--reference", str(source)])
    with pytest.raises(SystemExit, match="2"):
        main()
    error = capsys.readouterr().err
    assert "PNG or JPEG" in error and source.name not in error
    assert not output.exists()
