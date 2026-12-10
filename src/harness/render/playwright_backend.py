"""Headless Playwright Chromium WebGL capture backend for 3D Studio Render Packs."""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import tempfile
import urllib.parse
from pathlib import Path
from typing import Final

import numpy as np
from PIL import Image

from harness.asset_server import LoopbackAssetServer

logger = logging.getLogger(__name__)

# Relative path inside ``studio/`` to the standalone Playwright capture ESM script
CAPTURE_SCRIPT_REL_PATH: Final[Path] = Path("scripts") / "capture_render_pack.mjs"

# Studio ``computePresetCameraPose`` ("iso" / "overhang") views from CAD (+X, -Y, +Z),
# corresponding to azimuth -45 deg in CAD Z-up spherical coordinates. Shared with the
# pure-NumPy fallback rasterizer so both backends produce the same front-right angle.
STUDIO_FRONT_RIGHT_AZIMUTH_DEG: Final[float] = -45.0
STUDIO_FRONT_RIGHT_ELEVATION_DEG: Final[float] = 35.264
STUDIO_OVERHANG_AZIMUTH_DEG: Final[float] = -45.0
STUDIO_OVERHANG_ELEVATION_DEG: Final[float] = 28.0


def try_playwright_captures(
    *,
    repo_root: Path,
    studio_dir: Path,
    project_id: str,
    iteration: str,
    material: str,
    asset_base_url: str | None,
    studio_html_path: Path,
    viewport_width: int,
    viewport_height: int,
    timeout_s: int,
    show_plate: bool = True,
    scale_prop: str | None = None,
    glb_rel_url: str | None = None,
) -> dict[str, Image.Image] | None:
    """Capture 3D Studio WebGL views via Playwright Chromium if available, else return ``None``."""
    if not studio_html_path.is_file() or studio_html_path.stat().st_size == 0:
        return None
    node_bin = shutil.which("node")
    if node_bin is None:
        return None
    if not (studio_dir / "node_modules" / "playwright").exists():
        return None
    capture_script = (studio_dir / CAPTURE_SCRIPT_REL_PATH).resolve()
    if not capture_script.is_file():
        logger.debug("Playwright capture script missing: %s", capture_script)
        return None

    # Capture Front-Right ISO (with P2S build plate + scale prop), Back-Left ISO, and Overhang
    views = ["iso", "iso_rear_left", "overhang"]
    required_views = {"iso", "overhang"}
    temp_server: LoopbackAssetServer | None = None
    effective_base = asset_base_url
    try:
        if effective_base is None:
            temp_server = LoopbackAssetServer(
                repo_root=repo_root,
                studio_html_path=studio_html_path,
            )
            effective_base = temp_server.start()

        with tempfile.TemporaryDirectory(prefix="harness_pw_render_") as tmp_dir:
            query_params: dict[str, str] = {
                "mode": "render-pack",
                "project": project_id,
                "iteration": iteration,
                "material": material,
            }
            if show_plate:
                query_params["showPlate"] = "1"
            if scale_prop and scale_prop != "none":
                query_params["scaleProp"] = scale_prop
            if glb_rel_url:
                query_params["glb"] = glb_rel_url
            query = urllib.parse.urlencode(query_params)
            url = f"{effective_base.rstrip('/')}/studio?{query}"
            env = dict(os.environ)
            env["HARNESS_RENDER_URL"] = url
            env["HARNESS_RENDER_OUT"] = tmp_dir
            env["HARNESS_RENDER_VIEWS"] = json.dumps(views)
            env["HARNESS_VIEWPORT_W"] = str(max(320, viewport_width))
            env["HARNESS_VIEWPORT_H"] = str(max(240, viewport_height))

            proc = subprocess.run(
                [node_bin, str(capture_script)],
                cwd=str(studio_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            if proc.returncode != 0:
                logger.debug(
                    "Playwright render capture exited %d: %s",
                    proc.returncode,
                    (proc.stderr or proc.stdout).strip()[-400:],
                )
                return None

            captures: dict[str, Image.Image] = {}
            for view in views:
                png_path = Path(tmp_dir) / f"{view}.png"
                if not png_path.is_file() or png_path.stat().st_size == 0:
                    if view in required_views:
                        return None
                    continue
                with Image.open(png_path) as loaded:
                    rgb = loaded.convert("RGB")
                    if float(np.asarray(rgb, dtype=np.float32).std(axis=(0, 1)).max()) < 1.0:
                        if view in required_views:
                            return None
                        continue
                    captures[view] = rgb
            if not required_views.issubset(captures.keys()):
                return None
            return captures
    except (OSError, subprocess.TimeoutExpired, ValueError, Image.DecompressionBombError) as exc:
        logger.debug("Playwright render capture fallback triggered: %s", exc)
        return None
    finally:
        if temp_server is not None:
            temp_server.stop()


__all__ = [
    "CAPTURE_SCRIPT_REL_PATH",
    "STUDIO_FRONT_RIGHT_AZIMUTH_DEG",
    "STUDIO_FRONT_RIGHT_ELEVATION_DEG",
    "STUDIO_OVERHANG_AZIMUTH_DEG",
    "STUDIO_OVERHANG_ELEVATION_DEG",
    "try_playwright_captures",
]
