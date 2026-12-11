"""Local material estimates and per-attempt accounting. No printer or remote backend."""

from __future__ import annotations

import math
from collections import defaultdict
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Literal

from pydantic import Field

from harness.contracts import HarnessModel, SlicerQAReport, normalize_material_id, utc_now
from harness.io_atomic import flock_directory
from harness.printer.spool_inventory import (
    Amount,
    Consumption,
    LocalJsonSpoolStore,
    Reservation,
    SpoolRecord,
)
from harness.project import get_iteration_dir, load_project_state
from harness.selection import plate_views, verified_slice


class Plan(HarnessModel):
    units: int = Field(default=1, ge=1)
    buffer_pct: Amount = 0
    due: date | None = None
    delivery_days: int = Field(default=0, ge=0, le=3650)
    check_days: int = Field(default=0, ge=0, le=3650)
    bindings: dict[str, str] = Field(default_factory=dict)


class Plate(HarnessModel):
    sha256: str | None = None
    assignments: dict[int, str] = Field(default_factory=dict)
    grams: dict[str, float] = Field(default_factory=dict)
    cost_rub: float | None = None
    issues: list[str] = Field(default_factory=list)


class Stock(HarnessModel):
    planned_g: float
    required_g: float
    cost_rub: float | None
    other_reserved_g: float
    available_g: float | None
    available_upper_g: float | None
    shortage_g: float | None = None
    shortage_with_buffer_g: float | None = None
    status: Literal["enough", "check", "short"] = "check"
    order_by: date | None = None
    packs: int | None = None
    purchase_rub: float | None = None


class Estimate(HarnessModel):
    plates: dict[str, Plate]
    spools: dict[str, Stock]
    units: int
    material_rub: float | None
    per_unit_rub: float | None
    complete_usage: bool


def _rub(value: Decimal) -> float:
    return float(value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def _cost(spool: SpoolRecord | Consumption, grams: float) -> Decimal | None:
    if grams == 0:
        return Decimal(0)
    if isinstance(spool, Consumption):
        price, net = spool.purchase_rub, spool.purchase_net_g
    else:
        price, net = spool.price_rub, spool.initial_weight_g
    if price is None or net is None:
        return None
    return Decimal(str(grams)) * Decimal(str(price)) / Decimal(str(net))


def price_attempt(spool: SpoolRecord, entry: Consumption) -> None:
    """Freeze the first known purchase terms. Never replace an existing charge."""
    if entry.purchase_rub is None:
        if entry.grams and entry.cost_rub is not None:
            # Old entries have only their settled cost and mass.
            entry.purchase_rub, entry.purchase_net_g = entry.cost_rub, entry.grams
        elif spool.price_rub is not None and spool.initial_weight_g is not None:
            entry.purchase_rub, entry.purchase_net_g = spool.price_rub, spool.initial_weight_g
    if entry.cost_rub is None and entry.grams is not None:
        cost = _cost(entry, entry.grams)
        if cost is not None:
            entry.cost_rub = _rub(cost)


def _rgb(value: str) -> str:
    return value.upper().removesuffix("FF") if len(value) == 9 else value.upper()


def _plate(
    key: str,
    report: SlicerQAReport | None,
    records: dict[str, SpoolRecord],
    plan: Plan,
) -> Plate:
    if not report or not report.plate_sha256:
        return Plate(issues=["Нет проверенной нарезки этой пластины"])
    if any(
        (r := s.reservations.get(key)) and r.plate_sha256 != report.plate_sha256
        for s in records.values()
    ):
        return Plate(issues=["Нарезка изменилась. Снимите прежний резерв и сверьте назначения"])
    usage = report.active_usage
    slots = {u.slot for u in usage}
    total = sum(u.used_g for u in usage)
    # XML and total may each be rounded to hundredths of a gram.
    if (
        not total
        or any(not u.used_g for u in usage)
        or not report.total_weight_g
        or len(slots) != len(usage)
        or (report.filament_slots and set(report.filament_slots) != slots)
        or not math.isclose(
            total, report.total_weight_g, rel_tol=0, abs_tol=0.005 * (len(slots) + 1)
        )
        or not math.isfinite(total)
    ):
        return Plate(issues=["Сверьте массу и разбивку по нитям"])
    plate = Plate(sha256=report.plate_sha256)
    cost = Decimal(0)
    for u in usage:
        label = f"{key.rsplit('/', 1)[1]}/{u.slot}"
        selected = plan.bindings.get(label)
        if selected is None:
            reserved = [
                s.spool_id
                for s in records.values()
                if (r := s.reservations.get(key)) and u.slot in r.slots
            ]
            if len(reserved) == 1:
                selected = reserved[0]
        matches = [
            s
            for s in records.values()
            if not s.archived
            and u.color_hex
            and s.material_id == normalize_material_id(u.material)
            and _rgb(s.color_hex) == _rgb(u.color_hex)
            and (selected is None or s.spool_id == selected)
        ]
        if len(matches) != 1:
            plate.issues.append(f"{label} {u.material} {u.color_hex or '?'} — уточните катушку")
            continue
        spool = matches[0]
        sid = spool.spool_id
        plate.assignments[u.slot] = sid
        plate.grams[sid] = round(plate.grams.get(sid, 0) + u.used_g, 4)
        line = _cost(spool, u.used_g)
        if line is None:
            plate.issues.append(f"{sid} — неизвестна цена или масса нетто")
        else:
            cost += line
    if not plate.issues:
        plate.cost_rub = _rub(cost)
    if len(usage) != len(plate.assignments):
        plate.sha256 = None
    return plate


def _required(grams: float, plan: Plan) -> float:
    return round(grams * (1 + plan.buffer_pct / 100), 4)


def _stock(
    spool: SpoolRecord,
    grams: float,
    prefix: str,
    plan: Plan,
    cost: Decimal | None,
) -> Stock:
    held = sum(r.required_g for k, r in spool.reservations.items() if not k.startswith(prefix))
    low = None if spool.stock_uncertain else spool.remaining_weight_g
    high = spool.upper_weight_g if spool.upper_weight_g is not None else low
    required = _required(grams, plan)
    result = Stock(
        planned_g=grams,
        required_g=required,
        other_reserved_g=round(held, 4),
        cost_rub=_rub(cost) if cost is not None else None,
        available_g=None if low is None else round(max(0, low - held), 4),
        available_upper_g=None if low is None or high is None else round(max(0, high - held), 4),
    )
    if low is not None and high is not None:
        # Even the most optimistic stock can be short. Include outstanding commitments.
        if round(low - held, 4) >= required:
            result.status = "enough"
        elif round(high - held, 4) < required:
            result.status = "short"
        if result.status != "check":
            result.shortage_g = max(0, round(grams + held - high, 4))
            missing = max(0, round(required + held - high, 4))
            result.shortage_with_buffer_g = missing
            if missing and spool.initial_weight_g:
                result.packs = math.ceil(missing / spool.initial_weight_g)
                if spool.price_rub is not None:
                    result.purchase_rub = _rub(Decimal(str(spool.price_rub)) * result.packs)
    if result.status != "enough" and plan.due:
        try:
            result.order_by = plan.due - timedelta(days=plan.delivery_days + plan.check_days)
        except OverflowError as exc:
            raise ValueError("Проверьте срок доставки и дату") from exc
    return result


def estimate(
    project_dir: Path,
    iteration: str,
    plan: Plan,
    records: dict[str, SpoolRecord],
) -> Estimate:
    directory = get_iteration_dir(project_dir, iteration)
    if not any(r.version == iteration for r in load_project_state(project_dir).iterations):
        raise ValueError("Версия не зарегистрирована в проекте")
    prefix = f"{directory}/"
    plates = {
        view: _plate(prefix + view, verified_slice(project_dir, directory, view), records, plan)
        for view in plate_views(directory)
    }
    reserved = {
        key.removeprefix(prefix)
        for s in records.values()
        for key in s.reservations
        if key.startswith(prefix)
    }
    for missing in sorted(reserved - plates.keys()):
        plates[missing] = Plate(issues=["Зарезервированная пластина отсутствует"])
    if not plates:
        raise ValueError("Нет пластин для расчёта")
    assignments = {f"{v}/{slot}" for v, p in plates.items() for slot in p.assignments}
    if unused := plan.bindings.keys() - assignments:
        raise ValueError(f"Проверьте назначение нити и цвет: {sorted(unused)}")
    grams: dict[str, float] = defaultdict(float)
    for plate in plates.values():
        for sid, weight in plate.grams.items():
            grams[sid] += weight
    total = Decimal(0)
    spools = {}
    for sid, weight in grams.items():
        weight = round(weight, 4)
        cost = _cost(records[sid], weight)
        spools[sid] = _stock(records[sid], weight, prefix, plan, cost)
        if cost is not None:
            total += cost
    priced = all(p.cost_rub is not None for p in plates.values())
    return Estimate(
        plates=plates,
        spools=spools,
        units=plan.units,
        material_rub=_rub(total) if priced else None,
        per_unit_rub=_rub(total / plan.units) if priced else None,
        complete_usage=all(p.sha256 for p in plates.values()),
    )


def studio_costs(project_dir: Path, iteration: str) -> dict[str, float | None]:
    """Read only one local snapshot, never connect to Spoolman or create a store."""
    try:
        records = LocalJsonSpoolStore().snapshot()
        if not records:
            return {}
        result = estimate(project_dir, iteration, Plan(), records)
        return {view: p.cost_rub for view, p in result.plates.items()}
    except (OSError, ValueError, ArithmeticError):
        return {}


def release(directory: Path, records: dict[str, SpoolRecord]) -> None:
    for spool in records.values():
        for key in list(spool.reservations):
            if key.startswith(f"{directory}/"):
                del spool.reservations[key]
                spool.updated_at = utc_now()


def reserve(project_dir: Path, iteration: str, plan: Plan, store: LocalJsonSpoolStore) -> Estimate:
    directory = get_iteration_dir(project_dir, iteration)
    with flock_directory(project_dir), store.edit() as records:
        result = estimate(project_dir, iteration, plan, records)
        if not result.complete_usage:
            raise ValueError("Для резерва нужны все проверенные пластины и назначения нитей")
        if any(s.status != "enough" for s in result.spools.values()):
            raise ValueError("Недостаточно подтверждённого остатка. Сначала проверьте смету")
        release(directory, records)
        for view, plate in result.plates.items():
            assert plate.sha256
            for sid, grams in plate.grams.items():
                records[sid].reservations[f"{directory}/{view}"] = Reservation(
                    plate_sha256=plate.sha256,
                    required_g=_required(grams, plan),
                    slots=[slot for slot, s in plate.assignments.items() if s == sid],
                )
                records[sid].updated_at = utc_now()
        return result


def record(
    directory: Path,
    view: str,
    attempt: str,
    used: dict[str, float | None],
    records: dict[str, SpoolRecord],
    *,
    correct: bool = False,
) -> str:
    """Replace one attempt by delta. A cancelled attempt may contain unknown quantities."""
    if "/" in view or not attempt.strip() or "/" in attempt or not used:
        raise ValueError("Укажите попытку и расход")
    key = f"{directory}/{view}"
    event = f"{key}/{attempt}"
    previous = {
        s.spool_id: s.consumption[event].grams for s in records.values() if event in s.consumption
    }
    if previous == used:
        return "duplicate"
    if not previous and (
        not any(
            r.version == directory.name
            for r in load_project_state(directory.parent.parent).iterations
        )
        or view not in plate_views(directory)
    ):
        raise ValueError("Укажите существующую пластину версии")
    if previous and (not correct or previous.keys() != used.keys()):
        raise ValueError("Попытка уже учтена. Для исправления укажите те же катушки и --correct")
    if correct and not previous:
        raise ValueError("Попытка для исправления не найдена")
    reserved = {s.spool_id for s in records.values() if key in s.reservations}
    if not previous and reserved and reserved != used.keys():
        raise ValueError(
            "Укажите все зарезервированные катушки. Для неизвестного расхода введите ?"
        )
    for sid, grams in used.items():
        if sid not in records:
            raise ValueError(f"Неизвестная катушка {sid}")
        if grams is not None and (not math.isfinite(grams) or grams < 0):
            raise ValueError("Расход должен быть неотрицательным числом")
        spool = records[sid]
        if not previous:
            spool.reservations.pop(key, None)
        entry = spool.consumption.get(event) or Consumption(grams=grams)
        if previous:
            if entry.grams == grams:
                continue
            entry = entry.model_copy()
            price_attempt(spool, entry)
            entry.grams, entry.cost_rub = grams, None
        price_attempt(spool, entry)
        delta = (grams or 0) - (previous.get(sid) or 0)
        maximum = (
            spool.upper_weight_g if spool.upper_weight_g is not None else spool.remaining_weight_g
        )
        if spool.stock_at and entry.recorded_at < spool.stock_at:
            # A later measurement already accounts for this attempt.
            spool.used_weight_g = max(0, round(spool.used_weight_g + delta, 4))
            spool.updated_at = utc_now()
        elif maximum is not None and delta > maximum:
            raise ValueError(f"{sid} — расход больше остатка. Сверьте вес")
        else:
            spool.apply_delta(delta)
        spool.consumption[event] = entry
    return "reconcile" if None in used.values() else "recorded"
