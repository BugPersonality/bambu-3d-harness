"""Operator commands for the private local spool ledger."""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path
from typing import Any

from harness.contracts import utc_now
from harness.io_atomic import flock_directory
from harness.printer.spool_inventory import LocalJsonSpoolStore, SpoolRecord
from harness.production import Estimate, Plan, estimate, price_attempt, record, release, reserve
from harness.project import get_iteration_dir, resolve_project_dir


def register_production(sub: Any) -> None:
    commands = sub.add_parser("production", help="Локальный склад и смета пластика").add_subparsers(
        dest="operation", required=True
    )
    listing = commands.add_parser("list", help="Остатки, цены и резервы")
    spool = commands.add_parser("spool", help="Добавить катушку или уточнить данные")
    spool.add_argument("id")
    spool.add_argument("--material", dest="material_id")
    spool.add_argument("--color", dest="color_hex", metavar="#RRGGBB")
    spool.add_argument("--net-g", type=float, dest="initial_weight_g")
    spool.add_argument("--price-rub", type=float, help="Цена всей покупки")
    spool.add_argument("--tare-g", type=float)
    mass = spool.add_mutually_exclusive_group()
    mass.add_argument("--gross-g", type=float, help="Вес с тарой")
    mass.add_argument("--remaining-g", type=float, dest="remaining_weight_g")
    spool.add_argument("--upper-g", type=float, help="Верхняя граница при известном диапазоне")
    quote = commands.add_parser("estimate", help="Посчитать все пластины")
    quote.add_argument("--units", type=int, default=1, help="Сколько изделий на всём комплекте")
    quote.add_argument("--buffer-pct", type=float, default=0)
    quote.add_argument("--due", type=date.fromisoformat, metavar="YYYY-MM-DD")
    quote.add_argument("--delivery-days", type=int, default=0)
    quote.add_argument("--check-days", type=int, default=0)
    quote.add_argument("--bind", action="append", default=[], metavar="VIEW/SLOT=SPOOL")
    quote.add_argument("--reserve", action="store_true", help="Заменить резерв всей версии")
    clear = commands.add_parser("release", help="Снять резерв всей версии без списания")
    log = commands.add_parser("record", help="Записать расход одной попытки, включая брак")
    history = commands.add_parser("history", help="Все попытки и фактическая стоимость")
    history.add_argument("--good", type=int, default=0, help="Число годных изделий")
    for cmd in (listing, spool, quote, clear, log, history):
        if cmd not in (listing, spool):
            cmd.add_argument("project")
            cmd.add_argument("iteration")
        cmd.add_argument("--json", action="store_true", dest="as_json")
    log.add_argument("view", help="default или plate:имя")
    log.add_argument("attempt", help="Уникальная попытка печати этой пластины")
    log.add_argument(
        "usage", nargs="+", metavar="SPOOL=GRAMS", help="После отмены ? требует сверки"
    )
    log.add_argument("--correct", action="store_true", help="Уточнить расход существующей попытки")


def _pairs(values: list[str]) -> dict[str, str]:
    result = {}
    for value in values:
        key, _, item = value.partition("=")
        if not key or not item or key in result:
            raise ValueError(f"Нужно одно значение для каждого ключа: {value}")
        result[key] = item
    return result


def _spool(args: argparse.Namespace, store: LocalJsonSpoolStore) -> SpoolRecord:
    if not args.id.strip() or "=" in args.id:
        raise ValueError("Укажите идентификатор без знака =")
    with store.edit() as records:
        old = records.get(args.id)
        if not old and not (args.material_id and args.color_hex):
            raise ValueError("Для новой катушки нужны --material и --color")
        values = old.model_dump() if old else {"spool_id": args.id}
        for key in ("material_id", "color_hex", "initial_weight_g", "price_rub", "tare_g"):
            if (value := getattr(args, key)) is not None:
                values[key] = value
        remaining = args.remaining_weight_g
        if args.gross_g is not None:
            if values.get("tare_g") is None:
                raise ValueError("Нужна масса пустой катушки --tare-g")
            remaining = round(args.gross_g - values["tare_g"], 4)
        if args.upper_g is not None and args.remaining_weight_g is None:
            raise ValueError("Для диапазона задайте --remaining-g и --upper-g")
        if remaining is not None:
            values.update(
                remaining_weight_g=remaining,
                upper_weight_g=args.upper_g,
                interval_width_g=None,
                stock_source="scale" if args.gross_g is not None else "manual",
                stock_at=utc_now(),
            )
        values["updated_at"] = utc_now()
        spool = SpoolRecord.model_validate(values)
        for entry in spool.consumption.values():
            price_attempt(spool, entry)
        if (
            old
            and (old.reservations or old.consumption)
            and (
                old.material_id != spool.material_id
                or old.color_hex.upper() != spool.color_hex.upper()
            )
        ):
            raise ValueError("У этой катушки есть история или резерв. Укажите другой идентификатор")
        records[args.id] = spool
        return spool


def _show(value: float | None) -> str:
    return "?" if value is None else f"{value:g}"


def _summary(s: SpoolRecord) -> str:
    weight = _show(s.remaining_weight_g)
    if s.upper_weight_g is not None:
        weight += f"–{s.upper_weight_g:g}"
    if s.stock_uncertain:
        weight = "? (сверьте расход)"
    held = sum(r.required_g for r in s.reservations.values())
    return (
        f"{s.spool_id} · {s.material_id} {s.color_hex} · {_show(s.price_rub)} ₽ "
        f"за {_show(s.initial_weight_g)} г · осталось {weight} г · резерв {held:g} г"
        + (" · уточните расход попытки" if s.needs_reconciliation and not s.stock_uncertain else "")
    )


def _display(result: Estimate) -> str:
    lines = []
    for view, plate in result.plates.items():
        usage = ", ".join(f"{sid} {g:g} г" for sid, g in plate.grams.items())
        lines.append(f"{view} · {_show(plate.cost_rub)} ₽ · {usage}")
        lines.extend(plate.issues)
    lines.append(
        f"Пластик на {result.units} шт. · {_show(result.material_rub)} ₽ "
        f"· за штуку {_show(result.per_unit_rub)} ₽"
    )
    if not result.complete_usage:
        lines.append("Смета неполная. Ниже только известная часть потребности.")
    for sid, s in result.spools.items():
        status = {"enough": "хватает", "short": "не хватает", "check": "уточните остаток"}[s.status]
        line = (
            f"{sid} · {s.planned_g:g} г · с запасом {s.required_g:g} г "
            f"· доступно {_show(s.available_g)} г · {status}"
        )
        if s.status == "short":
            line += (
                f" минимум {_show(s.shortage_with_buffer_g)} г · "
                f"докупить {s.packs or '?'} уп. за {_show(s.purchase_rub)} ₽"
            )
        if s.order_by:
            line += f" · {'заказать' if s.status == 'short' else 'проверить'} до {s.order_by}"
        lines.append(line)
    return "\n".join(lines)


def handle_production(args: argparse.Namespace, repo_root: Path | None) -> int:
    store = LocalJsonSpoolStore()
    op = args.operation
    payload: Any
    if op in ("list", "spool"):
        spools = [_spool(args, store)] if op == "spool" else store.list_spools()
        payload = [
            {
                **s.model_dump(mode="json"),
                "needs_reconciliation": s.needs_reconciliation,
                "stock_uncertain": s.stock_uncertain,
            }
            for s in spools
        ]
        text = "\n".join(map(_summary, spools)) or "Локальный склад пуст"
    else:
        project = resolve_project_dir(args.project, repo_root=repo_root)
        directory = get_iteration_dir(project, args.iteration)
        if op == "estimate":
            plan = Plan(
                units=args.units,
                buffer_pct=args.buffer_pct,
                due=args.due,
                delivery_days=args.delivery_days,
                check_days=args.check_days,
                bindings=_pairs(args.bind),
            )
            result = (
                reserve(project, args.iteration, plan, store)
                if args.reserve
                else estimate(project, args.iteration, plan, store.snapshot())
            )
            payload = {**result.model_dump(mode="json"), "reserved": args.reserve}
            text = _display(result) + ("\nРезерв сохранён" if args.reserve else "")
        elif op == "history":
            if args.good < 0:
                raise ValueError("Число годных изделий не может быть отрицательным")
            events = [
                {
                    "attempt": key.removeprefix(f"{directory}/"),
                    "spool": sid,
                    **event.model_dump(mode="json"),
                }
                for sid, s in store.snapshot().items()
                for key, event in s.consumption.items()
                if key.startswith(f"{directory}/")
            ]
            costs = [e["cost_rub"] for e in events]
            total = round(sum(costs), 2) if costs and None not in costs else None
            unit = round(total / args.good, 2) if args.good and total is not None else None
            payload = {"events": events, "material_rub": total, "per_unit_rub": unit}
            text = "\n".join(f"{e['attempt']} · {e['spool']} {_show(e['grams'])} г" for e in events)
            text += f"\nВсе попытки · {_show(total)} ₽ · за годное изделие {_show(unit)} ₽"
        else:
            with flock_directory(project), store.edit() as records:
                if op == "release":
                    release(directory, records)
                    status = "released"
                else:
                    used = {
                        sid: None if g == "?" else float(g) for sid, g in _pairs(args.usage).items()
                    }
                    status = record(
                        directory, args.view, args.attempt, used, records, correct=args.correct
                    )
            payload = {"status": status}
            text = {
                "released": "Резерв снят",
                "duplicate": "Уже учтено",
                "recorded": "Расход учтён",
                "reconcile": "После отмены уточните расход через record --correct",
            }[status]
    print(json.dumps(payload, ensure_ascii=False, indent=2) if args.as_json else text)
    return 0
