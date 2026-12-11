"""Generate decorative caps offline from synthetic patterns or one local image."""

from __future__ import annotations

import argparse
import json
import warnings
from itertools import pairwise
from pathlib import Path

import build123d as bd
import manifold3d as mf
import numpy as np
import trimesh
from PIL import Image, ImageOps

from harness.cad_lib.joints import alignment_pin, alignment_socket
from harness.cad_lib.profiles import default_calibration_profile
from harness.mesh import (
    ThreeMFPartSpec,
    boolean_merge_with_interfaces,
    brep_to_manifold,
    export_mesh_iteration_artifacts,
    manifold_to_trimesh,
)

PLINTH_HEIGHT_MM = 4.0
PIN_LENGTH_MM = 2.0
SOCKET_DEPTH_MM = 2.4
PLAIN_CAP_HEIGHT_MM = 3.2
RELIEF_HEIGHT_MM = 1.6
GRID_MM = 0.25
COLORS = ("#E4DFD6", "#293D50")


def _read_reference(path: Path) -> Image.Image:
    """Fit the visible drawing onto a fixed grid, dropping source metadata."""
    try:
        if not path.is_file() or path.stat().st_size > 32 * 1024**2:
            raise ValueError
        with (
            warnings.catch_warnings(action="error"),
            Image.open(path, formats=("PNG", "JPEG")) as im,
        ):
            if max(im.size) > 16_000 or im.width * im.height > 16_000_000:
                raise ValueError
            if getattr(im, "is_animated", False):
                raise ValueError
            ImageOps.exif_transpose(im, in_place=True)
            canvas = Image.new("L", (round(24 / GRID_MM) + 1, round(18 / GRID_MM) + 1))
            scale = min(canvas.width / im.width, canvas.height / im.height)
            size = max(1, round(im.width * scale)), max(1, round(im.height * scale))
            image: Image.Image = im
            if im.mode == "I;16":
                # Apply the PNG transparency key over black before discarding low bits.
                samples = np.array(im)
                if "transparency" in im.info:
                    samples[samples == im.info["transparency"]] = 0
                image = Image.fromarray((samples >> 8).astype(np.uint8))
            drawing = image.convert("RGBA").resize(size, Image.Resampling.LANCZOS)
            origin = (canvas.width - drawing.width) // 2, (canvas.height - drawing.height) // 2
            canvas.paste(drawing.convert("L"), origin, drawing.getchannel("A"))
            return canvas
    except (OSError, ValueError, SyntaxError, Warning, Image.DecompressionBombError):
        raise ValueError(
            "Expected a readable local still PNG or JPEG up to 16 megapixels, "
            "16000 pixels per side and 32 MiB"
        ) from None


def _write_references(directory: Path) -> dict[str, Image.Image]:
    """Draw two synthetic grayscale references from fixed functions."""
    y, x = np.mgrid[-1:1:24j, -1:1:24j]
    border = (1 - x**2) * (1 - y**2)
    samples = {
        "ring": np.exp(-15 * (np.hypot(x, y) - 0.62) ** 2),
        "ridges": (1 + np.cos(3 * np.pi * (y + 0.35 * x))) / 2,
    }
    refs = {}
    for name, relief in samples.items():
        refs[name] = Image.fromarray(np.rint(255 * border * relief).astype(np.uint8))
        refs[name].save(directory / f"{name}.png")
    return refs


def _relief_mesh(reference: Image.Image) -> trimesh.Trimesh:
    """Map grayscale to the top of a closed slab in millimeters."""
    # Image row zero is the top (+Y) edge when looking down on the cap.
    shades = np.flipud(np.asarray(reference, dtype=float)) / 255
    rows, cols = shades.shape
    count = rows * cols
    x, y = np.meshgrid(np.linspace(-12, 12, cols), np.linspace(-9, 9, rows))
    heights = PLAIN_CAP_HEIGHT_MM + RELIEF_HEIGHT_MM * shades
    top = np.column_stack((x.ravel(), y.ravel(), heights.ravel()))
    bottom = top.copy()
    bottom[:, 2] = 0.0

    faces: list[tuple[int, int, int]] = []
    for row in range(rows - 1):
        for col in range(cols - 1):
            corner = row * cols + col
            a, b, c, d = corner, corner + 1, corner + cols + 1, corner + cols
            faces.extend(((a, b, c), (a, c, d)))
            faces.extend(((a + count, c + count, b + count), (a + count, d + count, c + count)))
    rim = (
        list(range(cols))
        + [row * cols + cols - 1 for row in range(1, rows)]
        + list(range(count - 2, count - cols - 1, -1))
        + [row * cols for row in range(rows - 2, -1, -1)]
    )
    for a, b in pairwise(rim):
        faces.extend(((b, a, a + count), (b, a + count, b + count)))
    return trimesh.Trimesh(vertices=np.vstack((top, bottom)), faces=faces, process=False)


def build_example(output: Path, reference: Path | None = None) -> dict[str, object]:
    """Write separated plate parts and assembled showcase manifests for each variant."""
    image = _read_reference(reference) if reference is not None else None
    output.mkdir(parents=True, exist_ok=False)
    references = {"reference": image} if image is not None else _write_references(output)
    profile = default_calibration_profile()
    plinth = bd.Box(
        28, 22, PLINTH_HEIGHT_MM, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)
    )
    cutters = []
    for x, diameter in ((-6.0, 3.0), (6.0, 4.0)):
        pin = alignment_pin(diameter, PIN_LENGTH_MM + 0.25, bottom_chamfer_mm=0.0)
        plinth = plinth.fuse(pin.translate((x, 0, PLINTH_HEIGHT_MM - 0.25)))
        socket = alignment_socket(diameter, SOCKET_DEPTH_MM, profile=profile)
        cutters.append(brep_to_manifold(socket.rotate(bd.Axis.X, 180).translate((x, 0, 0))))
    base = brep_to_manifold(plinth)
    caps: list[mf.Manifold] = []
    variants: dict[str, object] = {}

    for label, drawing in references.items():
        tile = boolean_merge_with_interfaces(_relief_mesh(drawing), keep_out_meshes=cutters)
        caps.append(tile)
        fitted = tile.translate((0, 0, PLINTH_HEIGHT_MM))
        collision_mm3 = (base ^ fitted).volume()
        # A reversed cap swaps the small and large sockets.
        reversed_collision_mm3 = (base ^ fitted.rotate((0, 0, 180))).volume()
        if collision_mm3 > 1e-5 or reversed_collision_mm3 < 1.0:
            raise ValueError(f"{label}: pin/socket fit check failed")

        variant = output / label
        parts = [
            ThreeMFPartSpec("base", base, extruder=1, color_hex=COLORS[0], material_id="pla_basic"),
            ThreeMFPartSpec("relief", tile.translate((32, 0, 0)), 2, COLORS[1], "pla_basic"),
        ]
        result = export_mesh_iteration_artifacts(
            parts, variant, source_format="hybrid_mesh", profile=profile
        )
        if result.solid_count != 2 or not (result.is_watertight and result.is_manifold):
            raise ValueError(f"{label}: expected two valid solids")

        for name, model in (("base", base), ("relief", fitted)):
            manifold_to_trimesh(model).export(variant / f"{name}.stl")
        manifest = {
            "device": "CPU",
            "parts": [
                {"name": part.name, "mesh_path": f"{part.name}.stl", "color_hex": part.color_hex}
                for part in parts
            ],
        }
        (variant / "showcase.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        variants[label] = {
            "cap_volume_mm3": tile.volume(),
            "correct_orientation_collision_mm3": collision_mm3,
            "reversed_orientation_collision_mm3": reversed_collision_mm3,
        }

    mating_slab = mf.Manifold.cube((26, 20, SOCKET_DEPTH_MM)).translate((-13, -10, 0))
    if image is not None:
        plain = mf.Manifold.cube((24, 18, PLAIN_CAP_HEIGHT_MM)).translate((-12, -9, 0))
        caps.append(boolean_merge_with_interfaces(plain, keep_out_meshes=cutters))
    first, second = caps
    changed = (first - second) + (second - first)
    mating_delta = (changed ^ mating_slab).volume()
    if mating_delta > 1e-5 or (image is None and changed.volume() < 1.0):
        raise ValueError("Expected an identical mating region and distinct synthetic patterns")
    report = {
        "status": "design_preview",
        "provenance": (
            "Local user image, brightness over black mapped to height"
            if image is not None
            else "Local synthetic grayscale patterns mapped to height"
        ),
        "mating_region_change_mm3": mating_delta,
        "variants": variants,
    }
    if image is not None:
        report["limitations"] = (
            f"Height map only, sampled every {GRID_MM} mm, white adds {RELIEF_HEIGHT_MM} mm. "
            "No inferred depth or hidden surfaces. Fine details may be lost. "
            "Compared with a flat cap. No slicing or physical fit test."
        )
    (output / "measurements.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for the models")
    parser.add_argument("--reference", type=Path, help="Local PNG or JPEG, white raises the relief")
    args = parser.parse_args()
    try:
        report = build_example(args.output, args.reference)
    except FileExistsError:
        parser.error("Choose a new output directory")
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
