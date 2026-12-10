# 3D Harness — Плагин для Antigravity

Персональный бандл для агентского 3D-моделирования, DfAM-контроля, интерактивного **3D Studio** MCP App и безопасной печати на **Bambu Lab P2S Combo (EU) + AMS 2 Pro**.

> [!IMPORTANT]
> **Управление физическим принтером остаётся за человеком.** Инструменты запуска печати и сушки (`app_start_print`, `app_start_ams_drying` и др.) имеют `visibility: ["app"]` и вызываются только из интерфейса **3D Studio** после SHA-256 проверки и ручного чек-листа.

## Состав плагина

- **Постоянное ядро (`rules/AGENTS.md`)** — базовые инварианты проекта, ограничения P2S и воздушной безопасности `15 м²`, маршрутизация скиллов (синхронизировано байт-в-байт с корневым `AGENTS.md`).
- **7 модульных скиллов (`skills/`)** — полный цикл от брифа и параметрического/органического/TopOpt моделирования до DfAM, P5-мониторинга, визуального критика и постобработки ретро:
  - `intake-and-routing` — P0-бриф, аналоги, маршрутизация `Track × Tier`, подтверждение не-PLA цветов.
  - `parametric-cad-build123d` — Track A `build123d`, `harness.cad_lib`, монолитность по умолчанию, одновызовный `run_qa=True`, 10-мин Fit-Test Coupon.
  - `organic-and-hybrid-3d` — EU-совместимые Track B/C скульптуры и гибриды (`FLUX.2/Kontext` → `fal.ai` Rodin v2.5 / TRELLIS.2, без Hunyuan3D в ЕС, `manifold3d` и штифтовое разбиение по цветам).
  - `topology-optimization` — Track C силовая топологическая оптимизация (FP64 SIMP + Langelaar + визуальные ворота `bc_preview.png` + гибридные крепления через `harness.mesh`).
  - `dfam-bambu-p2s` — DfAM под P2S + AMS 2 Pro, `xy_hole_compensation_mm = 0.0`, блокировка сушки `> 48 °C`, безопасность `15 м²`, Pre-Flight и мониторинг P5.
  - `visual-critic-review` — независимый `fresh-context` критик (`Model="inherit"`), проверка `## Original User Request`, быстрые сечения `slices_only=True` и Circuit Breaker.
  - `print-postmortem-retro` — разбор фото, штангенциркуля и телеметрии P5 → `v+1` или подтверждённые человеком обновления `workshop/`.
- **4 канонические роли (`agents/`)** — `research-scout`, `design-architect`, `cad-worker`, `critic-reviewer` с минимально необходимыми правами.
- **MCP-сервер и 3D Studio App (`mcp_config.json` → `3d-harness_harness`)** — `17` модельных инструментов для CAD/QA/TopOpt/рендера/мониторинга и `14` аппаратных `app`-only инструментов (**31 всего**).
- **Защитный хук `PreToolUse` (`hooks.json` + `hooks/pre_tool_guard.py`)** — механически блокирует правки в `LOCKED`-итерациях и `workshop/`, прямой обход по MQTT `:8883` / FTPS `:990` и ручное редактирование `~/.gemini/config/config.json`.

## Синхронизация и установка

Из корня клонированного репозитория `bambu-3d-harness`:

```bash
make sync-adapters
make install-plugin
make check
```

Конфиги в репозитории не содержат персональных путей: `make install-plugin` сам записывает локальный путь к репозиторию в `~/.gemini/config/plugins/3d-harness/.repo_root` (при необходимости его можно переопределить через `HARNESS_REPO_ROOT`).
