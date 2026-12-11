"""Two synthetic plates, the CLI and the Studio read path. No slicer or network."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from harness.cli import main
from harness.config import IterationFiles as Files
from harness.io_atomic import sha256_file
from harness.printer.spool_inventory import LOCAL_SPOOL_STORE_ENV, LocalJsonSpoolStore
from harness.production import Plan, estimate, record, reserve, studio_costs
from harness.project import create_project, next_iteration
from harness.studio_state import build_studio_state_payload
from tests.factories import populate_valid_iteration


def _fixture(project: Path, folder: Path, white: int, black: int = 0) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    populate_valid_iteration(project, folder)
    path = folder / Files.QA_SLICE
    report = json.loads(path.read_text())
    # Fixture mocks the CLI result. Both plates use 1, but for different colors.
    report.update(
        plate_path=str((folder / Files.PLATE_GCODE_3MF).relative_to(project)),
        total_weight_g=white + black,
        filament_usage=[
            dict(
                slot=2 if black else 1, material="PLA", color_hex="#FFFFFF", used_g=white, flush_g=3
            )
        ],
    )
    if black:
        report["filament_usage"].append(
            dict(slot=1, material="PLA Basic", color_hex="#000000FF", used_g=black, flush_g=1)
        )
    path.write_text(json.dumps(report))


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv(LOCAL_SPOOL_STORE_ENV, str(tmp_path / "local" / "inventory.json"))
    repo = tmp_path / "repo"
    monkeypatch.setenv("HARNESS_REPO_ROOT", str(repo))
    root = create_project(slug="kit", goal="Two plates", repo_root=repo)
    directory = next_iteration(root, repo_root=repo)
    _fixture(root, directory, 800)
    _fixture(root, directory / "plates" / "A", 240)
    _fixture(root, directory / "plates" / "B", 20, 60)
    return root


WHITE = "spool white --material PLA --color #FFFFFF --net-g 1000 --price-rub 1800 --remaining-g 290"
BLACK = (
    "spool black --material PLA --color #000000 --net-g 500 --price-rub 1200 "
    "--remaining-g 40 --upper-g 90 --tare-g 200"
)
OPTIONS = "--units 2 --buffer-pct 10 --due 2026-12-20 --delivery-days 3 --check-days 1"


def _command(command: str, *, ok: bool = True) -> None:
    assert main(["production", *command.split()]) == (0 if ok else 1)


def _json(capsys: pytest.CaptureFixture[str], command: str) -> Any:
    capsys.readouterr()
    _command(command + " --json")
    return json.loads(capsys.readouterr().out)


def test_cli_costs_dates_and_uncertainty(project: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert studio_costs(project, "v001") == {}
    assert not LocalJsonSpoolStore().store_path.parent.exists()
    _command(WHITE)
    _command(BLACK)
    cmd = f"estimate {project} v001 {OPTIONS}"
    uncertain = _json(capsys, cmd)
    black = uncertain["spools"]["black"]
    assert black["status"] == "check" and black["shortage_with_buffer_g"] is None
    assert black["order_by"] == "2026-12-16"
    _command(cmd + " --reserve", ok=False)
    _command("spool black --gross-g 248")
    result = _json(capsys, cmd)
    assert result["material_rub"] == 612 and result["per_unit_rub"] == 306
    assert result["complete_usage"]
    assert studio_costs(project, "v001") == {"plate:A": 432, "plate:B": 180}
    screen = build_studio_state_payload(
        project.parent.parent, "", project_id=project.name, bambu_studio_available=False
    )
    assert screen["artifacts"]["material_cost_rub"] is None
    assert not screen["artifacts"]["slice_verified"]
    assert screen["staged_print"] is None
    views = {v["id"]: v for v in screen["artifacts"]["view_assets"]}
    assert views["plate:A"]["material_cost_rub"] == 432
    assert views["plate:B"]["material_cost_rub"] == 180
    assert views["plate:B"]["qa_slice"]["total_weight_g"] == 80
    assert views["plate:B"]["plate_gcode_3mf_url"].endswith("/plates/B/plate.gcode.3mf")
    assert not any(view["preflight_ready"] for view in views.values())
    black = result["spools"]["black"]
    assert black["status"] == "short" and black["order_by"] == "2026-12-16"
    assert black["available_g"] == 48 and black["required_g"] == 66
    assert black["shortage_g"] == 12 and black["shortage_with_buffer_g"] == 18
    assert black["purchase_rub"] == 1200 and black["cost_rub"] == 144
    white = result["spools"]["white"]
    assert white["required_g"] == 286 and white["order_by"] is None
    assert white["status"] == "enough" and white["cost_rub"] == 468
    _command(cmd)
    output = capsys.readouterr().out
    assert all(s in output for s in ["612 ₽", "306 ₽", "18 г", "2026-12-16"])
    _command("spool black --gross-g 266")
    assert _json(capsys, cmd)["spools"]["black"]["status"] == "enough"


@pytest.mark.parametrize(
    "reason", ["unverified", "changed", "missing", "weight", "color", "slot", "material"]
)
def test_partial_is_not_the_total(project: Path, reason: str) -> None:
    _command(WHITE)
    _command(BLACK)
    folder = project / "iterations/v001/plates/B"
    path = folder / Files.QA_SLICE
    data = json.loads(path.read_text())
    if reason == "changed":
        (folder / Files.MODEL_3MF).write_bytes(b"edited")
    elif reason == "missing":
        (folder / Files.PLATE_GCODE_3MF).unlink()
    elif reason == "unverified":
        data["source"] = "synthetic"
    elif reason == "weight":
        data["total_weight_g"] += 1
    elif reason == "slot":
        data["filament_usage"][0]["slot"] = 1
    elif reason == "material":
        data["filament_usage"][0]["material"] = "PETG-CF"
    else:
        data["filament_usage"][0]["color_hex"] = None
    path.write_text(json.dumps(data))
    result = estimate(project, "v001", Plan(), LocalJsonSpoolStore().snapshot())
    assert result.material_rub is None and not result.complete_usage
    assert studio_costs(project, "v001") == {"plate:A": 432, "plate:B": None}
    with pytest.raises(ValueError):
        reserve(project, "v001", Plan(), LocalJsonSpoolStore())


def test_ambiguous_spools_and_missing_prices(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _command(WHITE)
    _command("spool black --material PLA --color #000000")
    cmd = f"estimate {project} v001"
    partial = _json(capsys, cmd)
    assert partial["material_rub"] is None and partial["complete_usage"]
    assert partial["spools"]["black"]["status"] == "check"
    _command("spool black --price-rub 1200 --remaining-g 90")
    assert _json(capsys, cmd)["material_rub"] is None
    _command("spool black --net-g 500")
    _command(WHITE.replace("white", "white2").replace("1800", "1000"))
    assert studio_costs(project, "v001") == {"plate:A": None, "plate:B": None}
    _command(cmd + " --bind plate:A/1=black", ok=False)
    choice = cmd + " --bind plate:A/1=white2 --bind plate:B/2=white"
    assert _json(capsys, choice + " --reserve")["material_rub"] == 420
    assert studio_costs(project, "v001") == {"plate:A": 240, "plate:B": 180}
    folder = project / "iterations/v001/plates/A"
    with (folder / Files.PLATE_GCODE_3MF).open("ab") as plate:
        plate.write(b"changed")
    path = folder / Files.QA_SLICE
    data = json.loads(path.read_text())
    data["plate_sha256"] = sha256_file(folder / Files.PLATE_GCODE_3MF)
    path.write_text(json.dumps(data))
    assert studio_costs(project, "v001") == {"plate:A": None, "plate:B": 180}
    _command(f"release {project} v001")
    assert studio_costs(project, "v001") == {"plate:A": None, "plate:B": None}


def test_attempt_cancel_measure_repeat_and_history(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _command(WHITE)
    _command(BLACK)
    _command("spool black --remaining-g 100")
    cmd = f"estimate {project} v001 {OPTIONS}"
    _command(cmd + " --reserve")
    _command(cmd + " --reserve")
    store = LocalJsonSpoolStore()
    assert sum(r.required_g for r in store.snapshot()["white"].reservations.values()) == 286
    a = f"record {project} v001 plate:A p1"
    b = f"record {project} v001 plate:B p1"
    _command(a + " white=240")
    assert _json(capsys, a + " white=240")["status"] == "duplicate"
    _command(a + " white=243", ok=False)
    _command(a + " white=243 --correct")
    spool = store.snapshot()["white"]
    assert spool.remaining_weight_g == 47
    assert sum(r.required_g for r in spool.reservations.values()) == 22
    _command(b + " white=5", ok=False)
    assert _json(capsys, b + " white=5 black=?")["status"] == "reconcile"
    assert not store.snapshot()["white"].reservations
    assert _json(capsys, cmd)["spools"]["black"]["available_g"] is None
    history = f"history {project} v001"
    assert _json(capsys, history)["material_rub"] is None
    _command(b + " white=5 black=0 --correct")
    assert store.snapshot()["black"].remaining_weight_g == 100
    _command(f"record {project} v001 plate:B p2 white=20 black=60")
    assert store.snapshot()["black"].remaining_weight_g == 40
    assert _json(capsys, history)["per_unit_rub"] is None
    actual = _json(capsys, history + " --good 2")
    assert actual["material_rub"] == 626.4 and actual["per_unit_rub"] == 313.2
    assert len(actual["events"]) == 5
    _command("spool white --remaining-g 22")
    _command(a + " white=244 --correct")
    assert store.snapshot()["white"].remaining_weight_g == 22


def test_missing_price_is_filled_once_without_another_debit(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _command("spool white --material PLA --color #FFFFFF --remaining-g 290")
    _command(BLACK)
    record_cmd = f"record {project} v001 plate:B p1"
    history = f"history {project} v001"
    _command(record_cmd + " white=240 black=10")
    assert _json(capsys, history)["material_rub"] is None
    _command("spool white --net-g 1000 --price-rub 1800")
    assert _json(capsys, history)["material_rub"] == 456
    assert LocalJsonSpoolStore().snapshot()["white"].remaining_weight_g == 50
    _command("spool white --price-rub 2500")
    _command(record_cmd + " white=240 black=20 --correct")
    assert _json(capsys, history)["material_rub"] == 480
    _command(record_cmd + " white=241 black=20 --correct")
    assert _json(capsys, history)["material_rub"] == 481.8
    assert LocalJsonSpoolStore().snapshot()["white"].remaining_weight_g == 49


def test_correct_consumption_inside_remaining_interval(project: Path) -> None:
    _command(BLACK)
    store = LocalJsonSpoolStore()
    attempt = f"record {project} v001 plate:B p1"
    _command(attempt + " black=?")
    _command(attempt + " black=91 --correct", ok=False)
    _command(attempt + " black=60 --correct")
    black = store.snapshot()["black"]
    assert (black.remaining_weight_g, black.upper_weight_g) == (0, 30)
    assert black.used_weight_g == 60
    _command(attempt + " black=35 --correct")
    black = store.snapshot()["black"]
    assert (black.remaining_weight_g, black.upper_weight_g) == (5, 55)


def test_weighing_restores_stock_without_inventing_usage(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _command(WHITE)
    _command(BLACK)
    _command("spool black --remaining-g 40")
    attempt = f"record {project} v001 plate:B p1"
    _command(attempt + " black=?")
    _command(attempt + " black=60 --correct", ok=False)
    _command("spool black --gross-g 270")
    history = f"history {project} v001"
    assert _json(capsys, history)["events"][0]["grams"] is None
    assert _json(capsys, history)["material_rub"] is None
    stock = _json(capsys, f"estimate {project} v001")["spools"]["black"]
    assert stock["status"] == "enough" and stock["available_g"] == 70
    _command(attempt + " black=60 --correct")
    _command(attempt + " black=60 --correct")
    black = LocalJsonSpoolStore().snapshot()["black"]
    assert black.remaining_weight_g == 70 and black.used_weight_g == 60
    assert _json(capsys, history)["material_rub"] == 144


def test_missing_declared_plate_cannot_reduce_unreserved_estimate(project: Path) -> None:
    directory = project / "iterations/v001"
    params_file = directory / Files.PARAMS_JSON
    data = json.loads(params_file.read_bytes())
    data["plate_ids"] = ["plate:A", "plate:B"]
    params_file.write_text(json.dumps(data))
    _command(WHITE)
    _command(BLACK)
    assert studio_costs(project, "v001") == {"plate:A": 432, "plate:B": 180}
    (directory / "plates/B").rename(directory / "removed")
    with pytest.raises(ValueError, match="Plate list"):
        estimate(project, "v001", Plan(), LocalJsonSpoolStore().snapshot())
    assert studio_costs(project, "v001") == {}


def test_reservations_survive_missing_plate(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _command(WHITE)
    _command(BLACK)
    _command("spool black --remaining-g 90")
    cmd = f"estimate {project} v001 {OPTIONS}"
    _command(cmd + " --reserve")
    store = LocalJsonSpoolStore()
    before = store.snapshot()
    (project / "iterations/v001/plates/B").rename(project / "missing-B")
    result = _json(capsys, cmd)
    assert not result["complete_usage"] and result["material_rub"] is None
    assert result["plates"]["plate:B"]["issues"]
    _command(cmd + " --reserve", ok=False)
    assert store.snapshot() == before


@pytest.mark.parametrize("usage", ["used_m", "flush_g", "inactive"])
def test_active_slots_require_mass(project: Path, usage: str) -> None:
    _command(WHITE)
    _command(BLACK)
    _command("spool black --remaining-g 90")
    path = project / "iterations/v001/plates/A" / Files.QA_SLICE
    data = json.loads(path.read_text())
    row = {"slot": 2, "material": "PLA", "color_hex": "#000000", "used_g": 0}
    data["filament_slots"] = [1]
    if usage != "inactive":
        row[usage] = 15
        data["filament_slots"].append(2)
    data["filament_usage"].append(row)
    path.write_text(json.dumps(data))
    store = LocalJsonSpoolStore()
    result = estimate(project, "v001", Plan(), store.snapshot())
    if usage == "inactive":
        assert result.complete_usage and result.material_rub == 612
        reserve(project, "v001", Plan(), store)
    else:
        assert not result.complete_usage and result.material_rub is None
        with pytest.raises(ValueError):
            reserve(project, "v001", Plan(), store)


def test_legacy_is_not_a_confirmed_kilogram(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = LocalJsonSpoolStore()
    store.store_path.parent.mkdir()
    store.store_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "spools": [
                    {
                        "spool_id": "white",
                        "material_id": "PLA",
                        "color_hex": "#FFFFFF",
                        "initial_weight_g": 1000,
                        "remaining_weight_g": 800,
                    }
                ],
            }
        )
    )
    _command("spool white --price-rub 1800")
    cmd = f"estimate {project} v001"
    white = _json(capsys, cmd)["spools"]["white"]
    assert white["status"] == "check" and white["cost_rub"] is None
    _command("spool white --net-g 1000 --remaining-g 800")
    assert _json(capsys, cmd)["spools"]["white"]["status"] == "enough"


def test_atomic_edits_and_contention(project: Path) -> None:
    _command(WHITE)
    _command(BLACK)
    _command("spool black --remaining-g 100")
    store = LocalJsonSpoolStore()
    _fixture(project, next_iteration(project), 40)
    reserve(project, "v001", Plan(buffer_pct=10), store)
    stock = estimate(project, "v002", Plan(), store.snapshot()).spools["white"]
    assert stock.available_g == 4 and stock.shortage_g == 36
    with pytest.raises(ValueError):
        reserve(project, "v002", Plan(), store)
    _command(f"release {project} v001")
    _command(f"record {project} v001 plate:B p1 white=1 black=101", ok=False)
    assert store.snapshot()["white"].remaining_weight_g == 290

    def worker(_: int) -> str:
        with store.edit() as records:
            return record(project / "iterations/v001", "plate:B", "p1", {"white": 15}, records)

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert sorted(pool.map(worker, range(4))) == ["duplicate"] * 3 + ["recorded"]
    assert store.snapshot()["white"].remaining_weight_g == 275
    _command(f"record {project} v001 plate:B p2 white=nan", ok=False)
    store.store_path.write_text("{bad")
    assert studio_costs(project, "v001") == {}
    _command("spool white --remaining-g 0", ok=False)
    assert store.store_path.read_text() == "{bad"
