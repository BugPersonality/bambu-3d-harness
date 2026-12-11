"""Tests for spool inventory backends, early-stop proration, and multi-AMS 1..16 / vt_tray=254."""

from __future__ import annotations

import json
import shutil
import stat
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

import build123d as bd
import httpx
import pytest
import trimesh

from harness.cad_lib.export import export_iteration_artifacts
from harness.config import resolve_repo_root
from harness.mesh.threemf import (
    MAX_AMS_SLOT,
    VT_TRAY_SLOT,
    AmsSlotOverride,
    ThreeMFObjectSpec,
    ThreeMFPartSpec,
    ZColorBand,
    inject_model_into_template,
    is_valid_ams_slot,
    write_bambu_3mf,
)
from harness.printer.spool_inventory import (
    LOCAL_SPOOL_STORE_ENV,
    SPOOLMAN_URL_ENV,
    LocalJsonSpoolStore,
    SpoolInventoryBackend,
    SpoolmanHttpAdapter,
    SpoolRecord,
    ams_slot_to_unit_and_tray,
    create_default_spool_backend,
    deduct_print_consumption,
    default_local_spool_store_path,
    unit_and_tray_to_ams_slot,
)
from harness.printer.spool_inventory import (
    is_valid_ams_slot as is_valid_spool_ams_slot,
)

FIXTURES_SLICER_DIR = Path(__file__).resolve().parent / "fixtures" / "slicer"


# ---------------------------------------------------------------------------
# 1. Slot Mapping Helpers (1..16 + vt_tray=254)
# ---------------------------------------------------------------------------
def test_multi_ams_slot_bounds_and_mapping() -> None:
    for slot in (*range(1, 17), 254):
        assert is_valid_ams_slot(slot) is True
    for bad in (-1, 0, 17, 100, 253, 255):
        assert is_valid_ams_slot(bad) is False
        assert is_valid_spool_ams_slot(bad) is False
    assert is_valid_ams_slot(True) is False
    assert is_valid_ams_slot(False) is False
    assert is_valid_spool_ams_slot(True) is False
    assert is_valid_spool_ams_slot(False) is False

    assert ams_slot_to_unit_and_tray(1) == (0, 0)
    assert ams_slot_to_unit_and_tray(4) == (0, 3)
    assert ams_slot_to_unit_and_tray(5) == (1, 0)
    assert ams_slot_to_unit_and_tray(16) == (3, 3)
    assert ams_slot_to_unit_and_tray(254) == (255, 254)

    assert unit_and_tray_to_ams_slot(0, 0) == 1
    assert unit_and_tray_to_ams_slot(2, 3) == 12
    assert unit_and_tray_to_ams_slot(3, 3) == 16
    assert unit_and_tray_to_ams_slot(255, 254) == 254

    with pytest.raises(ValueError, match="ams_id"):
        unit_and_tray_to_ams_slot(4, 0)


# ---------------------------------------------------------------------------
# 2. LocalJsonSpoolStore Atomic Persistence Outside Repo
# ---------------------------------------------------------------------------
def test_default_local_spool_store_path_is_outside_git_repo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(LOCAL_SPOOL_STORE_ENV, raising=False)
    default_path = default_local_spool_store_path()
    repo_root = resolve_repo_root().resolve()
    assert default_path.name == "spools.json"
    assert ".local/share/3d-harness" in str(default_path)
    assert repo_root not in default_path.parents
    assert default_path != repo_root


def test_local_json_spool_store_atomic_permissions_and_crud(tmp_path: Path) -> None:
    store_dir = tmp_path / "private_store"
    store_path = store_dir / "spools.json"
    store = LocalJsonSpoolStore(store_path)
    assert isinstance(store, SpoolInventoryBackend)
    assert store.backend_name == "local_json"
    assert store.is_available() is True
    assert store.list_spools() == []

    sp1 = SpoolRecord(
        spool_id="spool-ams1-1",
        material_id="PLA Basic",
        color_name="Yellow",
        color_hex="#F4D03F",
        remaining_weight_g=850.0,
        initial_weight_g=1000.0,
        used_weight_g=150.0,
        ams_slot=1,
        tray_uuid="UUID-SLOT-1",
    )
    sp12 = SpoolRecord(
        spool_id="spool-ams3-4",
        material_id="PETG-CF",
        color_name="Black",
        color_hex="#1F2937",
        remaining_weight_g=600.0,
        initial_weight_g=1000.0,
        ams_slot=12,
    )
    sp_vt = SpoolRecord(
        spool_id="spool-ext-tpu",
        material_id="TPU 95A",
        color_name="Grey",
        color_hex="#6B7280",
        remaining_weight_g=400.0,
        initial_weight_g=500.0,
        ams_slot=VT_TRAY_SLOT,
        tray_uuid="UUID-VT-254",
    )

    store.upsert_spool(sp1)
    store.upsert_spool(sp12)
    store.upsert_spool(sp_vt)

    # Verify strict private permissions (0o700 dir, 0o600 file)
    assert stat.S_IMODE(store_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE(store_path.stat().st_mode) == 0o600

    # Verify reload from disk matches all multi-AMS + external vt_tray records
    reloaded = LocalJsonSpoolStore(store_path)
    assert len(reloaded.list_spools()) == 3
    assert reloaded.find_spool_by_slot(12) is not None
    assert reloaded.find_spool_by_slot(12).spool_id == "spool-ams3-4"  # type: ignore[union-attr]
    assert reloaded.find_spool_by_slot(254) is not None
    assert reloaded.find_spool_by_slot(254).spool_id == "spool-ext-tpu"  # type: ignore[union-attr]
    assert reloaded.find_spool_by_uuid("uuid-vt-254") is not None

    # Consume clamps remaining weight cleanly at 0.0 without going negative
    after = reloaded.consume_spool("spool-ext-tpu", 450.0, note="test over-deduct")
    assert after.remaining_weight_g == 0.0
    assert after.used_weight_g == pytest.approx(450.0)
    assert after.extra["last_consumption_note"] == "test over-deduct"

    with pytest.raises(ValueError, match="non-negative"):
        reloaded.consume_spool("spool-ams1-1", -5.0)
    with pytest.raises(KeyError):
        reloaded.consume_spool("missing-id", 10.0)


# ---------------------------------------------------------------------------
# 3. SpoolmanHttpAdapter (Mocked REST Transport) + Default Factory Fallback
# ---------------------------------------------------------------------------
def _make_mock_spoolman_transport() -> tuple[
    httpx.MockTransport, dict[str, dict[str, Any]], list[tuple[str, str, Any]]
]:
    db: dict[str, dict[str, Any]] = {
        "101": {
            "id": 101,
            "remaining_weight": 720.0,
            "initial_weight": 1000.0,
            "used_weight": 280.0,
            "archived": False,
            "filament": {
                "material": "PLA",
                "name": "PLA Basic Yellow",
                "color_hex": "F4D03F",
                "vendor": {"name": "Bambu Lab"},
            },
            "extra": {
                "ams_slot": "1",
                "tray_uuid": '"RFID-101"',
                "color_name": '"Yellow"',
            },
        },
        "112": {
            "id": 112,
            "remaining_weight": 500.0,
            "initial_weight": 1000.0,
            "used_weight": 500.0,
            "archived": False,
            "filament": {
                "material": "PETG-CF",
                "name": "PETG-CF Black",
                "color_hex": "#1F2937",
                "vendor": {"name": "Bambu Lab"},
            },
            "extra": {"ams_slot": "12"},
        },
        "254": {
            "id": 254,
            "remaining_weight": 350.0,
            "initial_weight": 500.0,
            "used_weight": 150.0,
            "archived": False,
            "filament": {
                "material": "TPU",
                "name": "TPU 95A",
                "color_hex": "6B7280",
                "vendor": {"name": "Bambu Lab"},
            },
            "extra": {"ams_slot": "254", "tray_uuid": '"RFID-VT-254"'},
        },
    }
    calls: list[tuple[str, str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        body: dict[str, Any] = (
            json.loads(request.content.decode("utf-8")) if request.content else {}
        )
        calls.append((request.method, path, body))

        if request.method == "GET" and path == "/api/v1/health":
            return httpx.Response(200, json={"status": "healthy"})
        if request.method == "GET" and path == "/api/v1/spool":
            return httpx.Response(200, json=list(db.values()))
        if request.method == "GET" and path.startswith("/api/v1/spool/"):
            sid = path.rsplit("/", 1)[-1]
            if sid in db:
                return httpx.Response(200, json=db[sid])
            return httpx.Response(404, json={"detail": "Not found"})
        if request.method == "PUT" and path.startswith("/api/v1/spool/") and path.endswith("/use"):
            sid = path.split("/")[-2]
            if sid not in db:
                return httpx.Response(404, json={"detail": "Not found"})
            use_g = float(body["use_weight"])
            db[sid]["used_weight"] = round(db[sid]["used_weight"] + use_g, 4)
            db[sid]["remaining_weight"] = max(0.0, round(db[sid]["remaining_weight"] - use_g, 4))
            return httpx.Response(200, json=db[sid])
        if (
            request.method in {"PATCH", "POST"}
            and {"used_weight", "remaining_weight"} <= body.keys()
        ):
            return httpx.Response(422, json={"detail": "Conflicting weights"})
        if request.method == "POST" and path == "/api/v1/spool":
            if not body.get("filament_id"):
                return httpx.Response(422, json={"detail": "Missing filament_id"})
            db["300"] = {**body, "id": 300, "filament": {"id": body["filament_id"]}}
            return httpx.Response(201, json=db["300"])
        if request.method == "PATCH" and path.startswith("/api/v1/spool/"):
            sid = path.rsplit("/", 1)[-1]
            if sid not in db:
                return httpx.Response(404, json={"detail": "Not found"})
            db[sid].update(body)
            return httpx.Response(200, json=db[sid])
        return httpx.Response(404, json={"detail": f"Unhandled {request.method} {path}"})

    return httpx.MockTransport(handler), db, calls


def test_spoolman_http_adapter_crud_and_consume() -> None:
    transport, _db, calls = _make_mock_spoolman_transport()
    with SpoolmanHttpAdapter("http://spoolman.local:7912", transport=transport) as adapter:
        assert isinstance(adapter, SpoolInventoryBackend)
        assert adapter.backend_name == "spoolman"
        assert adapter.is_available() is True

        spools = adapter.list_spools()
        assert len(spools) == 3
        s1 = adapter.find_spool_by_slot(1)
        assert s1 is not None and s1.spool_id == "101" and s1.tray_uuid == "RFID-101"
        assert s1.color_hex == "#F4D03F"

        s12 = adapter.find_spool_by_slot(12)
        assert s12 is not None and s12.spool_id == "112" and s12.material_id == "petg_cf"

        svt = adapter.find_spool_by_uuid("RFID-VT-254")
        assert svt is not None and svt.ams_slot == 254

        updated = adapter.consume_spool("101", 25.5, note="p001")
        assert updated.remaining_weight_g == pytest.approx(694.5)
        assert updated.used_weight_g == pytest.approx(305.5)

        put_calls = [c for c in calls if c[0] == "PUT"]
        assert len(put_calls) == 1
        assert put_calls[0][1] == "/api/v1/spool/101/use"
        assert put_calls[0][2]["use_weight"] == pytest.approx(25.5)


def test_spoolman_weight_contract_and_unknown_stock() -> None:
    transport, db, calls = _make_mock_spoolman_transport()
    with SpoolmanHttpAdapter("http://mock.invalid", transport=transport) as adapter:
        rec = adapter.get_spool("101")
        assert rec
        rec.remaining_weight_g = 600
        assert adapter.upsert_spool(rec).remaining_weight_g == 600
        assert calls[-1][0] == "PATCH" and "used_weight" not in calls[-1][2]
        with pytest.raises(ValueError, match="filament_id"):
            adapter.upsert_spool(SpoolRecord(spool_id="300"))
        unknown = adapter.upsert_spool(SpoolRecord(spool_id="300", filament_id=20))
        assert calls[-1][0] == "POST" and calls[-1][2]["filament_id"] == 20
        assert unknown.initial_weight_g is None and unknown.remaining_weight_g is None
        db["300"]["used_weight"] = 25
        missing = adapter.get_spool("300")
        assert missing and missing.remaining_weight_g is None


def test_legacy_replay_and_rfid_mismatch(tmp_path: Path) -> None:
    store = LocalJsonSpoolStore(tmp_path / "local" / "spools.json")
    for i in (1, 2):
        store.upsert_spool(
            SpoolRecord(spool_id=f"s{i}", ams_slot=i, tray_uuid=f"rfid-{i}", remaining_weight_g=500)
        )
    for expected in [40, 0]:
        result = deduct_print_consumption(
            store, {1: 80, 2: 20}, progress_pct=50, active_trays=[1], note="demo-project:p001"
        )
        assert result.total_deducted_grams == expected
    assert store.snapshot()["s1"].remaining_weight_g == 460
    stale = deduct_print_consumption(
        store, {1: 10}, slot_to_spool_id={1: "s1"}, slot_to_tray_uuid={1: "rfid-2"}
    )
    assert not stale.ok and stale.total_deducted_grams == 0
    moved = deduct_print_consumption(store, {1: 10}, slot_to_tray_uuid={1: "rfid-2"}, note="p002")
    assert moved.events[0].spool_id == "s2"
    assert store.snapshot()["s2"].remaining_weight_g == 490


def test_create_default_spool_backend_prefers_spoolman_and_falls_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store_path = tmp_path / "fallback_spools.json"
    transport, _db, _calls = _make_mock_spoolman_transport()

    # 1. Reachable Spoolman -> SpoolmanHttpAdapter
    monkeypatch.setenv(SPOOLMAN_URL_ENV, "http://spoolman.local:7912")
    backend_ok = create_default_spool_backend(store_path=store_path, transport=transport)
    assert isinstance(backend_ok, SpoolmanHttpAdapter)
    backend_ok.close()

    # 2. Unreachable Spoolman -> clean LocalJsonSpoolStore fallback without raising
    def failing_handler(_req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    backend_fb = create_default_spool_backend(
        store_path=store_path,
        transport=httpx.MockTransport(failing_handler),
    )
    assert isinstance(backend_fb, LocalJsonSpoolStore)
    assert backend_fb.store_path == store_path.resolve()

    # 3. Unconfigured HARNESS_SPOOLMAN_URL -> LocalJsonSpoolStore
    monkeypatch.delenv(SPOOLMAN_URL_ENV, raising=False)
    backend_local = create_default_spool_backend(store_path=store_path)
    assert isinstance(backend_local, LocalJsonSpoolStore)


# ---------------------------------------------------------------------------
# 4. Early-Stop Deduction Proration Strictly Across Observed-Active Trays
# ---------------------------------------------------------------------------
def test_deduct_print_consumption_early_stop_never_charges_untouched_trays(
    tmp_path: Path,
) -> None:
    store = LocalJsonSpoolStore(tmp_path / "spools.json")
    store.upsert_spool(
        SpoolRecord(spool_id="s1", material_id="pla_basic", remaining_weight_g=800.0, ams_slot=1)
    )
    store.upsert_spool(
        SpoolRecord(spool_id="s2", material_id="pla_basic", remaining_weight_g=700.0, ams_slot=2)
    )
    store.upsert_spool(
        SpoolRecord(spool_id="s12", material_id="pla_basic", remaining_weight_g=600.0, ams_slot=12)
    )
    store.upsert_spool(
        SpoolRecord(spool_id="svt", material_id="tpu", remaining_weight_g=400.0, ams_slot=254)
    )

    # Print stopped at 40%: slots 1, 2, 12, 254 were planned/loaded,
    # but ONLY slots 1 and 254 were actually observed active!
    result = deduct_print_consumption(
        store,
        planned_grams_by_slot={1: 50.0, 2: 30.0, 12: 20.0, 254: 10.0},
        progress_pct=40.0,
        active_trays=[1, 254],
        note="p003 cancelled at 40%",
    )
    assert result.ok is True
    assert result.early_stop is True
    assert result.needs_reconciliation
    assert result.total_planned_grams == pytest.approx(110.0)
    # 40% of 50g = 20g (slot 1) + 40% of 10g = 4g (slot 254) = 24g; slots 2 & 12 strictly 0g!
    assert result.total_deducted_grams == pytest.approx(24.0)

    by_slot = {ev.ams_slot: ev for ev in result.events}
    assert by_slot[1].applied is True and by_slot[1].deducted_grams == pytest.approx(20.0)
    assert by_slot[254].applied is True and by_slot[254].deducted_grams == pytest.approx(4.0)
    assert by_slot[2].applied is False and by_slot[2].deducted_grams == 0.0
    assert by_slot[2].was_active is False and by_slot[2].skipped_reason == "untouched_loaded_tray"
    assert by_slot[12].applied is False and by_slot[12].deducted_grams == 0.0

    # Verify persisted weights: untouched trays s2 and s12 completely unchanged!
    assert store.get_spool("s1").remaining_weight_g == pytest.approx(780.0)  # type: ignore[union-attr]
    assert store.get_spool("s2").remaining_weight_g == pytest.approx(700.0)  # type: ignore[union-attr]
    assert store.get_spool("s12").remaining_weight_g == pytest.approx(600.0)  # type: ignore[union-attr]
    assert store.get_spool("svt").remaining_weight_g == pytest.approx(396.0)  # type: ignore[union-attr]


def test_deduct_print_consumption_early_stop_without_active_trays_is_failsafe(
    tmp_path: Path,
) -> None:
    store = LocalJsonSpoolStore(tmp_path / "spools.json")
    store.upsert_spool(
        SpoolRecord(spool_id="s1", material_id="pla_basic", remaining_weight_g=500.0, ams_slot=1)
    )
    res = deduct_print_consumption(
        store,
        planned_grams_by_slot={1: 40.0},
        progress_pct=35.0,
        active_trays=None,
    )
    assert res.ok is True
    assert res.early_stop is True
    assert res.needs_reconciliation
    assert res.total_deducted_grams == 0.0
    assert any("early_stop_without_active_trays" in w for w in res.warnings)
    assert store.get_spool("s1").remaining_weight_g == pytest.approx(500.0)  # type: ignore[union-attr]


def test_deduct_print_consumption_full_print_across_spoolman() -> None:
    transport, _db, calls = _make_mock_spoolman_transport()
    with SpoolmanHttpAdapter("http://spoolman.local:7912", transport=transport) as adapter:
        res = deduct_print_consumption(
            adapter,
            planned_grams_by_slot={1: 20.0, 12: 15.0, 254: 5.0},
            progress_pct=100.0,
        )
        assert res.ok is True
        assert res.early_stop is False
        assert res.total_deducted_grams == pytest.approx(40.0)
        put_paths = {path for method, path, _ in calls if method == "PUT"}
        assert put_paths == {
            "/api/v1/spool/101/use",
            "/api/v1/spool/112/use",
            "/api/v1/spool/254/use",
        }


# ---------------------------------------------------------------------------
# 5. Multi-AMS 1..16 + vt_tray=254 Relaxation in export.py & threemf.py
# ---------------------------------------------------------------------------
def test_export_and_threemf_multi_ams_1_to_16_and_vt_tray_254(tmp_path: Path) -> None:
    b1 = bd.Box(20.0, 20.0, 6.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    b1.label = "ams1_slot1"
    b2 = bd.Pos(30.0, 0.0, 0.0) * bd.Box(
        20.0, 20.0, 6.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)
    )
    b2.label = "ams3_slot12"

    res = export_iteration_artifacts(
        [b1, b2],
        tmp_path / "multi_ams",
        material="pla_basic",
        part_slots=[1, 12],
        ams_overrides={12: AmsSlotOverride(material_id="pla_basic", color_hex="#2563EB")},
    )
    with zipfile.ZipFile(res.threemf_path, "r") as zf:
        ms_root = ET.fromstring(zf.read("Metadata/model_settings.config"))
        extruders = [
            meta.attrib["value"]
            for obj in ms_root.findall("object")
            for meta in obj.findall("metadata")
            if meta.attrib.get("key") == "extruder"
        ]
        assert extruders == ["1", "12"]
        proj = json.loads(zf.read("Metadata/project_settings.config").decode("utf-8"))
        assert len(proj["filament_type"]) == 12
        assert proj["filament_colour"][11] == "#2563EB"

    # External vt_tray=254 export must NOT blow up project_settings filament arrays to 254!
    res_vt = export_iteration_artifacts(
        b1,
        tmp_path / "vt_tray",
        material="pla_basic",
        part_slots=[VT_TRAY_SLOT],
        ams_overrides={254: AmsSlotOverride(material_id="tpu", color_hex="#6B7280")},
    )
    with zipfile.ZipFile(res_vt.threemf_path, "r") as zf:
        ms_root = ET.fromstring(zf.read("Metadata/model_settings.config"))
        extruders = [
            meta.attrib["value"]
            for obj in ms_root.findall("object")
            for meta in obj.findall("metadata")
            if meta.attrib.get("key") == "extruder"
        ]
        assert extruders == ["254"]
        proj = json.loads(zf.read("Metadata/project_settings.config").decode("utf-8"))
        assert len(proj["filament_type"]) == 1
        assert proj["filament_type"][0] == "TPU"
        assert proj["filament_colour"][0] == "#6B7280"

    # Invalid slot indices still fail closed
    for bad_slot in (0, MAX_AMS_SLOT + 1, 255):
        with pytest.raises(ValueError, match=r"1\.\.16 or 254"):
            export_iteration_artifacts(b1, tmp_path / f"bad_{bad_slot}", part_slots=[bad_slot])
        with pytest.raises(ValueError, match=r"1\.\.16 or 254"):
            ZColorBand(0.0, 2.0, slot=bad_slot)
        with pytest.raises(ValueError, match=r"1\.\.16 or 254"):
            ThreeMFPartSpec(name="bad", mesh=trimesh.creation.box((10, 10, 10)), extruder=bad_slot)


def test_threemf_multi_ams_preserves_monolithic_pla_petg_cf_interlock_and_template_patch(
    tmp_path: Path,
) -> None:
    box_a = trimesh.creation.box((20.0, 20.0, 4.0))
    box_a.apply_translation([0.0, 0.0, 2.0])
    box_b = trimesh.creation.box((12.0, 12.0, 4.0))
    box_b.apply_translation([0.0, 0.0, 6.0])

    # Fail-closed monolithic protection intact across multi-AMS slot 16 and vt_tray=254!
    illegal = ThreeMFObjectSpec(
        name="illegal_multi_ams_mix",
        parts=[
            ThreeMFPartSpec(name="pla_part", mesh=box_a, extruder=5, material_id="pla_basic"),
            ThreeMFPartSpec(name="cf_part", mesh=box_b, extruder=16, material_id="petg_cf"),
        ],
    )
    with pytest.raises(ValueError, match="incompatible materials"):
        write_bambu_3mf([illegal], tmp_path / "illegal_16.3mf")

    illegal_vt = ThreeMFObjectSpec(
        name="illegal_vt_mix",
        parts=[
            ThreeMFPartSpec(name="pla_part", mesh=box_a, extruder=1, material_id="pla_basic"),
            ThreeMFPartSpec(name="cf_vt", mesh=box_b, extruder=254, material_id="petg_cf"),
        ],
    )
    with pytest.raises(ValueError, match="incompatible materials"):
        write_bambu_3mf([illegal_vt], tmp_path / "illegal_vt.3mf")

    # Valid multi-AMS 16-slot composite + template injection expands arrays cleanly to 16
    valid = ThreeMFObjectSpec(
        name="two_ams_pla",
        parts=[
            ThreeMFPartSpec(name="base", mesh=box_a, extruder=1, color_hex="#F8F9FA"),
            ThreeMFPartSpec(name="top", mesh=box_b, extruder=16, color_hex="#10B981"),
        ],
    )
    out_3mf = write_bambu_3mf(
        [valid],
        tmp_path / "valid_16.3mf",
        ams_overrides={16: AmsSlotOverride(material_id="pla_basic", color_hex="#10B981")},
    )
    tpl = tmp_path / "tpl.3mf"
    shutil.copy2(FIXTURES_SLICER_DIR / "normal_pla_p2s.gcode.3mf", tpl)
    work = inject_model_into_template(out_3mf, tpl, tmp_path / "work_16.3mf")
    with zipfile.ZipFile(work, "r") as zw:
        wproj = json.loads(zw.read("Metadata/project_settings.config").decode("utf-8"))
        assert len(wproj["filament_type"]) == 16
        assert wproj["filament_colour"][15] == "#10B981"
