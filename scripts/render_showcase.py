"""Render a local Blender showcase from a mesh-part manifest."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from harness.render.blender_showcase import (
    load_showcase_manifest,
    render_blender_showcase,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="Local showcase JSON with mesh paths")
    parser.add_argument("--output-dir", type=Path, required=True, help="Where to save the render")
    parser.add_argument("--blender-bin", type=Path, help="Use this specific Blender executable")
    parser.add_argument(
        "--save-scene", action="store_true", help="Also save a new editable showcase.blend"
    )
    args = parser.parse_args(argv)
    if args.blender_bin is not None:
        blender = args.blender_bin.expanduser()
        if not (blender.is_file() and os.access(blender, os.X_OK)):
            parser.error(f"Blender executable not found: {blender}")

    try:
        result = render_blender_showcase(
            manifest=load_showcase_manifest(args.manifest),
            output_dir=args.output_dir,
            blender_bin=args.blender_bin,
            worker_script=Path(__file__).with_name("blender_showcase_worker.py"),
            save_scene=args.save_scene,
        )
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")
    print(result.model_dump_json(indent=2))
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
