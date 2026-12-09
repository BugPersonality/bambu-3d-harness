"""Diagnostic render pack generator for Tier 3 VLM critic review."""

from harness.render.render_pack import (
    RENDER_MANIFEST_FILENAME,
    RENDER_SHEET_NAMES,
    SHEET5_TARGETED_SLICES,
    ExtraSliceSpec,
    generate_render_pack,
    generate_render_pack_for_iteration_dir,
)

__all__ = [
    "RENDER_MANIFEST_FILENAME",
    "RENDER_SHEET_NAMES",
    "SHEET5_TARGETED_SLICES",
    "ExtraSliceSpec",
    "generate_render_pack",
    "generate_render_pack_for_iteration_dir",
]
