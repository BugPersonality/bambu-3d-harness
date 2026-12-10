"""Stage-only CLI subcommands for P2S Pressure Advance & Flow Rate calibration.

Provides :func:`register_calibrate_subparsers` and :func:`handle_calibrate_command` for
clean integration into :mod:`harness.cli` (``harness calibrate pa|flow1|flow2|record``),
plus :func:`build_calibrate_parser` and :func:`main` for isolated invocation and testing.

Safety invariants:
- Strictly **STAGE-ONLY** and **RECORD-ONLY**: ZERO ``--start``, ``--execute``,
  ``--upload``, or printer actuation flags anywhere in this module.
- ``harness calibrate record`` writes exclusively to
  ``projects/<id>/prints/<pNNN>/postmortem/calibration.json`` and NEVER mutates
  ``workshop/printer-calibration.json`` directly.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from harness.config import ProjectFiles
from harness.contracts import MaterialId, normalize_material_id
from harness.project import ProjectError, resolve_project_dir
from harness.validators.calibration_cli import (
    CalibrationMode,
    record_calibration_measurement,
    stage_calibration_plate,
)


def _emit(payload: Any, *, as_json: bool, text: str) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False, default=str), flush=True)
    else:
        print(text, flush=True)


def _add_common_stage_args(parser: argparse.ArgumentParser, *, allow_pa_k: bool) -> None:
    """Attach strictly stage-only slicing arguments (ZERO --start / --execute flags!)."""
    parser.add_argument(
        "--material",
        default=MaterialId.PLA_BASIC.value,
        help="Target filament material ID (e.g. pla_basic, petg_cf; default: pla_basic).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help=(
            "Output path for staged .gcode.3mf (required unless --project is provided; "
            "stage-only, never uploaded or started)."
        ),
    )
    parser.add_argument(
        "--project",
        default=None,
        help=(
            "Optional project ID or directory; when --out is omitted, stages to "
            "<project>/prints/calibration/calib_<mode>_<material>.gcode.3mf."
        ),
    )
    parser.add_argument(
        "--base-flow",
        dest="base_flow_ratio",
        type=float,
        default=None,
        help="Optional base filament flow ratio override in [0.5, 1.5].",
    )
    if allow_pa_k:
        parser.add_argument(
            "--pa-k",
            dest="pressure_advance_k",
            type=float,
            default=None,
            help="Optional calibrated Pressure Advance K factor in [0.0, 1.0] to inject via M900.",
        )
    parser.add_argument(
        "--nozzle-temp",
        dest="nozzle_temp_c",
        type=int,
        default=None,
        help="Optional nozzle temperature override in °C (defaults to workshop calibration).",
    )
    parser.add_argument(
        "--bed-temp",
        dest="bed_temp_c",
        type=int,
        default=None,
        help="Optional bed temperature override in °C (defaults to workshop calibration).",
    )
    parser.add_argument(
        "--cli-path",
        dest="cli_path",
        type=Path,
        default=None,
        help="Optional override path to Bambu Studio CLI executable.",
    )
    parser.add_argument(
        "--calib-dir",
        dest="calib_dir",
        type=Path,
        default=None,
        help="Optional override path to Bambu Studio Resources/calib directory.",
    )
    parser.add_argument(
        "--timeout",
        dest="timeout_s",
        type=int,
        default=180,
        help="Headless Bambu Studio CLI timeout in seconds (default: 180).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit structured JSON output.",
    )


def register_calibrate_subparsers(subparsers: Any) -> None:
    """Register strictly stage-only ``harness calibrate pa|flow1|flow2|record`` commands."""
    p_cal = subparsers.add_parser(
        "calibrate",
        help=(
            "Stage-only Bambu P2S Pressure Advance & Flow calibration plates and record "
            "measurements (ZERO print actuation)."
        ),
    )
    p_cal_sub = p_cal.add_subparsers(dest="calibrate_cmd", required=True)

    # NOTE: Strictly ZERO --start / --execute / --upload flags on any subparser!
    p_pa = p_cal_sub.add_parser(
        "pa",
        help="Stage and verify a Pressure Advance (PA) pattern .gcode.3mf for P2S (stage-only).",
    )
    _add_common_stage_args(p_pa, allow_pa_k=False)

    p_flow1 = p_cal_sub.add_parser(
        "flow1",
        help="Stage and verify a 9-tile Flow Rate Pass 1 (-20%%..+20%%) .gcode.3mf (stage-only).",
    )
    _add_common_stage_args(p_flow1, allow_pa_k=True)

    p_flow2 = p_cal_sub.add_parser(
        "flow2",
        help="Stage and verify a 10-tile Flow Rate Pass 2 (-9%%..0%%) .gcode.3mf (stage-only).",
    )
    _add_common_stage_args(p_flow2, allow_pa_k=True)

    p_rec = p_cal_sub.add_parser(
        "record",
        help=(
            "Record physical PA/Flow calibration readings into "
            "prints/<pNNN>/postmortem/calibration.json (never edits workshop/)."
        ),
    )
    p_rec.add_argument("project", help="Project ID or path to project directory.")
    p_rec.add_argument("print_id", help="Calibration print ID (e.g. p001).")
    p_rec.add_argument(
        "--material",
        default=MaterialId.PLA_BASIC.value,
        help="Filament material ID (default: pla_basic).",
    )
    p_rec.add_argument(
        "--pa-k",
        dest="pressure_advance_k",
        type=float,
        default=None,
        help="Measured Pressure Advance K factor in [0.0, 1.0].",
    )
    p_rec.add_argument(
        "--flow-ratio",
        dest="flow_ratio",
        type=float,
        default=None,
        help="Measured final filament flow ratio in [0.5, 1.5].",
    )
    p_rec.add_argument(
        "--base-flow",
        dest="base_flow_ratio",
        type=float,
        default=None,
        help="Base flow ratio used during Pass 1/2 (computes flow_ratio with --pass1/2-pct).",
    )
    p_rec.add_argument(
        "--pass1-pct",
        dest="pass1_selected_pct",
        type=float,
        default=None,
        help="Best Flow Pass 1 tile percentage (e.g. -5, 0, +5).",
    )
    p_rec.add_argument(
        "--pass2-pct",
        dest="pass2_selected_pct",
        type=float,
        default=None,
        help="Best Flow Pass 2 tile percentage (e.g. -2, -1, 0).",
    )
    p_rec.add_argument(
        "--mode",
        choices=["pa", "flow1", "flow2", "combined"],
        default=None,
        help="Optional explicit calibration pass mode tag.",
    )
    p_rec.add_argument(
        "--plate",
        dest="plate_path",
        type=Path,
        default=None,
        help="Optional path to the staged calibration .gcode.3mf for SHA-256 provenance.",
    )
    p_rec.add_argument("--notes", default="", help="Optional observation notes.")
    p_rec.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit structured JSON output.",
    )


def _resolve_stage_output_path(
    args: argparse.Namespace,
    *,
    mode: CalibrationMode,
    repo_root: Path | None,
) -> Path:
    if args.out is not None:
        return Path(args.out).resolve()
    if args.project:
        proj_dir = resolve_project_dir(str(args.project), repo_root=repo_root)
        norm_mat = normalize_material_id(args.material)
        return (
            proj_dir / ProjectFiles.PRINTS_DIR / "calibration"
            / f"calib_{mode}_{norm_mat}.gcode.3mf"
        ).resolve()
    raise ValueError(
        f"'harness calibrate {mode}' requires either --out <path.gcode.3mf> or --project <id>."
    )


def handle_calibrate_command(
    args: argparse.Namespace,
    repo_root: Path | None = None,
) -> int:
    """Execute ``harness calibrate pa|flow1|flow2|record`` and return an integer exit code."""
    eff_repo = repo_root
    if eff_repo is None and getattr(args, "repo_root", None) is not None:
        eff_repo = Path(args.repo_root).resolve()

    cmd = getattr(args, "calibrate_cmd", None)
    try:
        if cmd in {"pa", "flow1", "flow2"}:
            mode: CalibrationMode = cmd
            out_path = _resolve_stage_output_path(args, mode=mode, repo_root=eff_repo)
            result = stage_calibration_plate(
                mode,
                out_plate_path=out_path,
                material_id=args.material,
                repo_root=eff_repo,
                cli_path=args.cli_path,
                calib_dir=args.calib_dir,
                base_flow_ratio=args.base_flow_ratio,
                pressure_advance_k=getattr(args, "pressure_advance_k", None),
                nozzle_temp_c=args.nozzle_temp_c,
                bed_temp_c=args.bed_temp_c,
                timeout_s=int(args.timeout_s),
            )
            if result.ok:
                ver_line = result.verification.summary if result.verification is not None else ""
                text = (
                    f"Staged {mode} calibration plate ({result.material_id}): "
                    f"{result.plate_path}\n"
                    f"  SHA-256: {result.plate_sha256}\n"
                    f"  Est. time: {result.estimated_time_s} s | "
                    f"Weight: {result.total_weight_g:.2f} g\n"
                    f"  Verifier: {ver_line}\n"
                    "  Next step: load in 3D Studio or Bambu Studio to start manually (stage-only)."
                )
            else:
                text = f"Calibration staging failed ({result.status}): {result.message}"
            _emit(result.model_dump(mode="json"), as_json=bool(args.as_json), text=text)
            return 0 if result.ok else 1

        if cmd == "record":
            out_file, record = record_calibration_measurement(
                args.project,
                print_id=args.print_id,
                material_id=args.material,
                pressure_advance_k=args.pressure_advance_k,
                flow_ratio=args.flow_ratio,
                mode=args.mode,
                base_flow_ratio=args.base_flow_ratio,
                pass1_selected_pct=args.pass1_selected_pct,
                pass2_selected_pct=args.pass2_selected_pct,
                plate_path=args.plate_path,
                notes=args.notes,
                repo_root=eff_repo,
            )
            payload = {
                "record_path": str(out_file),
                "record": record.model_dump(mode="json"),
                "workshop_mutated": False,
            }
            parts: list[str] = []
            if record.pressure_advance_k is not None:
                parts.append(f"PA K={record.pressure_advance_k:.4f}")
            if record.flow_ratio is not None:
                parts.append(f"flow_ratio={record.flow_ratio:.4f}")
            text = (
                f"Recorded calibration measurement ({record.material_id}, {', '.join(parts)}) -> "
                f"{out_file}\n"
                "Run `harness memory retro <project>` to generate a human-gated workshop/ proposal."
            )
            _emit(payload, as_json=bool(args.as_json), text=text)
            return 0
    except (FileNotFoundError, ProjectError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"error: unknown calibrate subcommand {cmd!r}", file=sys.stderr)
    return 1


def build_calibrate_parser() -> argparse.ArgumentParser:
    """Build a standalone parser hosting ``calibrate pa|flow1|flow2|record``."""
    parser = argparse.ArgumentParser(
        prog="harness",
        description="3d-harness stage-only P2S PA & Flow calibration CLI.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Optional override for repository root directory.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    register_calibrate_subparsers(sub)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Standalone entrypoint for ``harness calibrate ...`` invocation."""
    parser = build_calibrate_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    repo_root: Path | None = args.repo_root.resolve() if args.repo_root is not None else None
    return handle_calibrate_command(args, repo_root=repo_root)


__all__ = [
    "build_calibrate_parser",
    "handle_calibrate_command",
    "main",
    "register_calibrate_subparsers",
]
