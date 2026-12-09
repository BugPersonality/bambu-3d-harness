"""Adversarial corrupt, empty, non-finite, and ZIP-bomb input tests for mesh/export/QA."""

from __future__ import annotations

import struct
import zipfile
import zlib
from pathlib import Path

import numpy as np
import pytest
import trimesh

from harness.cad_lib.export import read_glb_json, write_glb_from_cad_arrays
from harness.cad_lib.profiles import default_calibration_profile
from harness.contracts import GlbAssetExtras
from harness.io_atomic import validate_png_bytes
from harness.mesh.io import cad_to_gltf_normals, load_mesh_file
from harness.mesh.slicing import build_manifold_safe, build_manifold_with_repair
from harness.mesh.threemf import (
    inject_bambu_3mf_metadata,
    inject_model_into_template,
    is_safe_zip_member,
    read_zip_member_bounded,
    safe_xml_fromstring,
    stl_to_3mf_model_xml,
)
from harness.validators.geometry_qa import run_geometry_qa
from harness.validators.slicer_qa import _parse_gcode_lines, parse_sliced_3mf


def _write_raw_binary_stl(path: Path, vertices: np.ndarray, faces: np.ndarray) -> Path:
    body = bytearray(b"\x00" * 80 + struct.pack("<I", len(faces)))
    for tri in faces:
        body += struct.pack("<3f", 0.0, 0.0, 0.0)
        for vi in tri:
            x, y, z = vertices[int(vi)]
            body += struct.pack("<3f", float(x), float(y), float(z))
        body += struct.pack("<H", 0)
    path.write_bytes(bytes(body))
    return path


def _make_spoofed_zip_bomb(path: Path, entry_name: str, real_size: int, claimed_size: int) -> Path:
    """Create a ZIP where central/local headers under-report uncompressed ``file_size``."""
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(entry_name, b"A" * real_size)
    raw = bytearray(path.read_bytes())
    # Patch local file header uncompressed size (offset 22) and central directory (cd_pos + 24)
    struct.pack_into("<I", raw, 22, claimed_size)
    cd_pos = raw.find(b"PK\x01\x02")
    assert cd_pos != -1
    struct.pack_into("<I", raw, cd_pos + 24, claimed_size)
    path.write_bytes(bytes(raw))
    return path


def test_inconsistent_winding_and_degenerate_stl_do_not_crash_without_networkx(
    tmp_path: Path,
) -> None:
    """Meshes with 1 flipped triangle or all-degenerate faces never crash on missing networkx."""
    box = trimesh.creation.box(extents=(20.0, 20.0, 10.0))
    box.apply_translation([0.0, 0.0, 5.0])
    flipped_faces = box.faces.copy()
    flipped_faces[0] = flipped_faces[0][::-1]
    flipped_mesh = trimesh.Trimesh(vertices=box.vertices, faces=flipped_faces, process=False)
    flipped_stl = tmp_path / "one_flipped.stl"
    flipped_mesh.export(str(flipped_stl))

    qa_flipped = run_geometry_qa(flipped_stl, material="pla_basic", render_footprint=False)
    assert qa_flipped.ok in {True, False}
    assert qa_flipped.bbox_mm == pytest.approx((20.0, 20.0, 10.0), abs=0.05)

    # All-degenerate collinear triangle STL must fail gracefully instead of crashing
    deg_verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float64)
    deg_faces = np.array([[0, 1, 2]], dtype=np.int64)
    deg_stl = _write_raw_binary_stl(tmp_path / "degenerate.stl", deg_verts, deg_faces)
    qa_deg = run_geometry_qa(deg_stl, material="pla_basic", render_footprint=False)
    assert qa_deg.ok is False
    assert qa_deg.is_manifold is False

    # In-memory non-finite Trimesh passed directly to build_manifold_with_repair fails safely
    nan_mesh = trimesh.Trimesh(
        vertices=np.array([[np.nan, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        faces=np.array([[0, 1, 2]]),
        process=False,
    )
    _, mf, is_wt, is_mf, _ = build_manifold_with_repair(nan_mesh)
    assert mf is None and is_wt is False and is_mf is False
    assert build_manifold_safe(nan_mesh) is None


def test_load_mesh_file_and_normals_reject_nan_inf_and_corrupt_files(tmp_path: Path) -> None:
    """NaN/Inf vertices, empty/truncated STLs, and bad GLB/3MF fail closed cleanly."""
    nan_verts = np.array(
        [[0, 0, 0], [10, 0, 0], [0, 10, 0], [np.nan, 0, 10]], dtype=np.float64
    )
    inf_verts = np.array(
        [[0, 0, 0], [10, 0, 0], [0, 10, 0], [np.inf, 0, 10]], dtype=np.float64
    )
    faces = np.array([[0, 1, 2], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.int64)

    nan_stl = _write_raw_binary_stl(tmp_path / "nan.stl", nan_verts, faces)
    inf_stl = _write_raw_binary_stl(tmp_path / "inf.stl", inf_verts, faces)
    with pytest.raises(ValueError, match="non-finite"):
        load_mesh_file(nan_stl, process=False)
    with pytest.raises(ValueError, match="non-finite"):
        load_mesh_file(inf_stl, process=False)
    with pytest.raises(ValueError, match="non-finite"):
        stl_to_3mf_model_xml(nan_stl)

    empty_stl = tmp_path / "empty.stl"
    empty_stl.write_bytes(b"")
    with pytest.raises(ValueError, match="no valid triangle geometry"):
        load_mesh_file(empty_stl)

    trunc_stl = tmp_path / "trunc.stl"
    trunc_stl.write_bytes(b"\x00" * 80 + struct.pack("<I", 500) + b"\x00" * 16)
    with pytest.raises(ValueError, match="no valid triangle geometry"):
        load_mesh_file(trunc_stl)

    # cad_to_gltf_normals sanitizes NaN, Inf, and zero-length normals to unit +Y
    sanitized = cad_to_gltf_normals(
        np.array([[np.nan, 0.0, 1.0], [np.inf, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64)
    )
    assert np.all(np.isfinite(sanitized))
    assert np.allclose(sanitized, np.array([[0.0, 1.0, 0.0]] * 3))


def test_glb_write_rejects_nan_and_read_rejects_truncated_chunk_len(tmp_path: Path) -> None:
    """GLB serializer rejects NaN/Inf vertices & colors; reader rejects oversized chunk0_len."""
    ex = GlbAssetExtras(
        source_bbox_mm=(10.0, 10.0, 10.0),
        source_min_cad_mm=(0.0, 0.0, 0.0),
        source_max_cad_mm=(10.0, 10.0, 10.0),
        triangle_count=1,
    )
    nan_verts = np.array([[np.nan, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]])
    good_verts = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]])
    tris = np.array([[0, 1, 2]], dtype=np.uint32)

    with pytest.raises(ValueError, match="non-finite"):
        write_glb_from_cad_arrays(nan_verts, tris, None, tmp_path / "bad.glb", ex)

    bad_colors = np.array(
        [[np.nan, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]], dtype=np.float32
    )
    with pytest.raises(ValueError, match="non-finite"):
        write_glb_from_cad_arrays(
            good_verts, tris, None, tmp_path / "bad_col.glb", ex, vertex_colors=bad_colors
        )

    # 24-byte GLB declaring chunk0_len=100 must fail closed instead of slicing silently
    bad_glb = tmp_path / "trunc_chunk.glb"
    bad_glb.write_bytes(
        struct.pack("<4sII", b"glTF", 2, 24) + struct.pack("<I4s", 100, b"JSON") + b"{}  "
    )
    with pytest.raises(ValueError, match="exceeds file size"):
        read_glb_json(bad_glb)


def test_threemf_zip_bomb_utf16_xxe_dot_member_and_template_edge_cases(tmp_path: Path) -> None:
    """3MF hardening catches spoofed ZIP bombs, UTF-16 DOCTYPE, dot paths, and missing models."""
    # 1a. Oversized compressed entry rejected by bounded reader (avoids zip-bomb OOM)
    big_zip = tmp_path / "oversized.3mf"
    with zipfile.ZipFile(big_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("3D/3dmodel.model", b"A" * 200_000)
    with (
        zipfile.ZipFile(big_zip, "r") as zf,
        pytest.raises(ValueError, match="exceeds size cap"),
    ):
        read_zip_member_bounded(zf, "3D/3dmodel.model", max_bytes=1024)

    # 1b. Spoofed ZipInfo.file_size header fails closed (CRC / size mismatch)
    bomb_zip = _make_spoofed_zip_bomb(tmp_path / "bomb.3mf", "3D/3dmodel.model", 200_000, 64)
    with (
        zipfile.ZipFile(bomb_zip, "r") as zf,
        pytest.raises((ValueError, zipfile.BadZipFile)),
    ):
        read_zip_member_bounded(zf, "3D/3dmodel.model", max_bytes=1024)

    # 2. UTF-16 BOM and BOM-less DOCTYPE/ENTITY declarations rejected
    u16_bom = '<?xml version="1.0" encoding="UTF-16"?><!DOCTYPE a [<!ENTITY x "1">]><a/>'.encode(
        "utf-16"
    )
    u16_le = '<?xml version="1.0" encoding="UTF-16LE"?><!DOCTYPE a><a/>'.encode("utf-16-le")
    with pytest.raises(ValueError, match="DOCTYPE/ENTITY"):
        safe_xml_fromstring(u16_bom)
    with pytest.raises(ValueError, match="DOCTYPE/ENTITY"):
        safe_xml_fromstring(u16_le)

    # 3. Dot / empty / NUL / drive-letter ZIP member names rejected
    for unsafe in ("", ".", "./", "a/./b", "a/../b", "/abs.model", "C:drive/a", "a\\b", "a\x00b"):
        assert is_safe_zip_member(unsafe) is False, f"Expected unsafe: {unsafe!r}"
    assert is_safe_zip_member("3D/3dmodel.model") is True

    # 4. inject_model_into_template rejects 3MF missing geometry (never ships stale template mesh)
    tpl = tmp_path / "tpl.3mf"
    with zipfile.ZipFile(tpl, "w") as zf:
        zf.writestr("3D/3dmodel.model", "<model>STALE_TEMPLATE</model>")
        zf.writestr("Metadata/project_settings.config", "{}")

    empty_mod = tmp_path / "no_model.3mf"
    with zipfile.ZipFile(empty_mod, "w") as zf:
        zf.writestr("[Content_Types].xml", "<Types/>")
    with pytest.raises(ValueError, match=r"no 3D/3dmodel\.model geometry"):
        inject_model_into_template(empty_mod, tpl, tmp_path / "out_missing.3mf")

    # 5. Lowercase 3d/3dmodel.model normalizes cleanly without duplicate case-variant entries
    lower_mod = tmp_path / "lower.3mf"
    with zipfile.ZipFile(lower_mod, "w") as zf:
        zf.writestr("3d/3dmodel.model", "<model>NEW_GEOM</model>")
        zf.writestr("metadata/model_settings.config", "<config/>")
    out_lower = inject_model_into_template(lower_mod, tpl, tmp_path / "out_lower.3mf")
    with zipfile.ZipFile(out_lower, "r") as zf:
        names = zf.namelist()
        assert names.count("3D/3dmodel.model") == 1
        assert "3d/3dmodel.model" not in names
        assert zf.read("3D/3dmodel.model") == b"<model>NEW_GEOM</model>"
        assert names.count("Metadata/model_settings.config") == 1
        assert "metadata/model_settings.config" not in names

    # 6. Case-insensitive lookup in inject_bambu_3mf_metadata
    case_3mf = tmp_path / "lower_meta.3mf"
    with zipfile.ZipFile(case_3mf, "w") as zf:
        zf.writestr(
            "3d/3dmodel.model",
            '<model xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">'
            "<resources><object id='1' type='model'><mesh/></object></resources>"
            "<build><item objectid='1'/></build></model>",
        )
    inject_bambu_3mf_metadata(case_3mf, ["body"], [1], default_calibration_profile())
    with zipfile.ZipFile(case_3mf, "r") as zf:
        assert "Metadata/model_settings.config" in zf.namelist()
        assert "Metadata/project_settings.config" in zf.namelist()


def test_validate_png_bytes_rejects_decompression_bomb_and_truncated_idat() -> None:
    """validate_png_bytes turns Pillow DecompressionBombError & truncated PNGs into ValueError."""

    def _chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    ihdr_bomb = struct.pack(">IIBBBBB", 20_000, 20_000, 8, 2, 0, 0, 0)
    bomb_png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr_bomb) + _chunk(b"IEND", b"")
    with pytest.raises(ValueError, match="Corrupt or non-PNG"):
        validate_png_bytes(bomb_png)

    # Truncated PNG with missing IEND/IDAT bytes
    ihdr_small = struct.pack(">IIBBBBB", 8, 8, 8, 2, 0, 0, 0)
    trunc_png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr_small) + b"\x00\x00\x00\x10IDATabc"
    with pytest.raises(ValueError, match="Corrupt or non-PNG"):
        validate_png_bytes(trunc_png)


def test_slicer_qa_corrupt_inputs_encrypted_zip_nan_inf_and_line_cap(tmp_path: Path) -> None:
    """parse_sliced_3mf fails closed on encrypted ZIPs, NaN/Inf, corrupt JSON, and huge lines."""
    # 1. Encrypted ZIP entry fails cleanly without uncaught RuntimeError
    enc_3mf = tmp_path / "encrypted.gcode.3mf"
    with zipfile.ZipFile(enc_3mf, "w") as zf:
        zf.writestr("Metadata/slice_info.config", "<config/>")
    raw = bytearray(enc_3mf.read_bytes())
    raw[6] |= 0x01
    cd_pos = raw.find(b"PK\x01\x02")
    raw[cd_pos + 8] |= 0x01
    enc_3mf.write_bytes(bytes(raw))
    rep_enc = parse_sliced_3mf(enc_3mf)
    assert rep_enc.ok is False and rep_enc.status == "fail"

    # 2. Non-finite XML weight/prediction/used_g never yields inf/nan or crashes
    inf_3mf = tmp_path / "inf_vals.gcode.3mf"
    with zipfile.ZipFile(inf_3mf, "w") as zf:
        zf.writestr(
            "Metadata/slice_info.config",
            '<config><plate><metadata key="prediction" value="inf"/>'
            '<metadata key="weight" value="inf"/>'
            '<filament id="1" type="PLA" used_g="nan" flush_g="5.0"/></plate></config>',
        )
        zf.writestr("Metadata/plate_1.gcode", "; total layer number: 10\nG28\n")
    rep_inf = parse_sliced_3mf(inf_3mf)
    assert np.isfinite(rep_inf.total_weight_g)
    assert np.isfinite(rep_inf.flush_ratio)
    assert rep_inf.estimated_time_s == 0

    # 3. xy_hole_compensation = "nan" hard-fails (never silently treated as 0.0)
    nan_xy = tmp_path / "nan_xy.gcode.3mf"
    with zipfile.ZipFile(nan_xy, "w") as zf:
        zf.writestr("Metadata/slice_info.config", "<config><plate/></config>")
        zf.writestr("Metadata/project_settings.config", '{"xy_hole_compensation": "nan"}')
    rep_nan_xy = parse_sliced_3mf(nan_xy)
    assert rep_nan_xy.ok is False
    assert any(
        w.code == "XY_HOLE_COMPENSATION_INVALID" and w.is_hard_fail for w in rep_nan_xy.warnings
    )

    # 4. Corrupt project_settings.config emits PROJECT_SETTINGS_CORRUPT warning (not silent)
    bad_ps = tmp_path / "bad_ps.gcode.3mf"
    with zipfile.ZipFile(bad_ps, "w") as zf:
        zf.writestr("Metadata/slice_info.config", "<config><plate/></config>")
        zf.writestr("Metadata/project_settings.config", "{not valid json")
    rep_bad_ps = parse_sliced_3mf(bad_ps)
    assert any(w.code == "PROJECT_SETTINGS_CORRUPT" for w in rep_bad_ps.warnings)

    # 5. Single-line G-code bomb rejected by per-line cap
    with pytest.raises(ValueError, match="line exceeds safety limit"):
        _parse_gcode_lines(["G1 " + ("X" * (1024 * 1024 + 32))])
