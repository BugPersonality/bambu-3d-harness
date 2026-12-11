<h1 align="center">bambu-3d-harness</h1>

<p align="center">
  <strong>Агентский конвейер для 3D-моделирования, автоматического DfAM-контроля и безопасной печати на Bambu Lab с встроенным 3D Studio.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12%20(uv)-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.12 via uv" />
  <img src="https://img.shields.io/badge/Printer-Bambu%20Lab%20P2S%20%2B%20AMS%202%20Pro-00AE42?style=flat-square" alt="Bambu Lab P2S + AMS 2 Pro" />
  <img src="https://img.shields.io/badge/Agents-Antigravity%20%C2%B7%20Codex%20%C2%B7%20Claude%20Code-6366F1?style=flat-square" alt="Antigravity, Codex, Claude Code" />
  <img src="https://img.shields.io/badge/3D%20Studio-MCP%20App%20(React%20%2B%20R3F)-0EA5E9?style=flat-square" alt="3D Studio MCP App" />
  <img src="https://img.shields.io/badge/Skills%20%26%20MCP-7%20%D1%81%D0%BA%D0%B8%D0%BB%D0%BB%D0%BE%D0%B2%20%C2%B7%2036%20%D0%B8%D0%BD%D1%81%D1%82%D1%80%D1%83%D0%BC%D0%B5%D0%BD%D1%82%D0%BE%D0%B2-F59E0B?style=flat-square" alt="7 skills and 36 MCP tools" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2563EB?style=flat-square" alt="MIT License" /></a>
</p>

<p align="center">
  <img src="docs/assets/hero.jpg" alt="Изометрическая мастерская с мини-агентами, которые проектируют, проверяют и печатают деталь в принтере Bambu Lab с катушками AMS" width="440" />
</p>

## Что это такое

`bambu-3d-harness` помогает превратить описание детали в редактируемую модель, проверить геометрию, подготовить пластины и оценить расход. В 3D Studio можно сравнить версии, измерить зазоры и оставить метки на детали. **Печать и сушку запускает только человек.**

Из коробки конвейер откалиброван под **Bambu Lab P2S Combo (EU) + AMS 2 Pro** (`0.4 мм` закалённое сопло, Textured PEI, PLA Basic и PETG-CF) в домашнем кабинете `15 м²` и синхронизирован байт-в-байт между **Antigravity IDE**, **Codex App / Codex CLI** и **Claude Code**.

> [!IMPORTANT]
> **Кросс-клиентская граница «нулевого самоодобрения» (Antigravity + Codex App + Codex CLI + Claude Code).**
> Все `15` инструментов управления железом (`app_start_print`, `app_start_ams_drying`, `app_pause_print`, `app_resume_print`, `app_stop_print`, `app_skip_objects`, `app_waive_tier3_review` и др.) имеют `visibility: ["app"]`:
> - **Non-UI клиенты (Codex CLI, Codex App, Claude Code):** сервер проверяет MCP-capability `io.modelcontextprotocol/ui`, полностью скрывает все `app_*` из `list_tools()` и жёстко отклоняет прямые вызовы (`ui_session_required`).
> - **Antigravity IDE (встроенный 3D Studio):** на каждую UI-сессию выпускается одноразовый 256-битный `ui_session_token`, который встраивается строго в `ui://3d-harness/studio.html` и сверяется через `hmac.compare_digest` (никогда не утекает в ответы LLM или логи).
> - **Автономный 3D Studio и CLI (`harness studio serve`, `harness printer execute`):** локальный loopback-сервер `127.0.0.1` с проверкой `Origin`, `Sec-Fetch-Site: same-origin`, `HttpOnly; SameSite=Strict` cookie и нативным подтверждением **macOS Touch ID / системного пароля (`LocalAuthentication`)** на разблокировку сессии и на каждое физическое действие принтера.

## Как устроен процесс

```mermaid
flowchart LR
    A["1. Бриф и аналоги"] --> B["2. CAD / Гибрид / TopOpt"]
    B --> C["3. 3-уровневый QA и Критик"]
    C -->|"Правки (лимит 3 цикла)"| B
    C -->|"PASS"| D["4. Pre-Flight в 3D Studio"]
    D -->|"Запуск человеком"| E["5. Печать, мониторинг и ретро"]
```

- **1. Бриф без инженерного жаргона** — агент ищет готовые аналоги, уточняет только реально важные компромиссы через понятные вилки `A / B` с бытовыми ориентирами (монета €1, банковская карта, батарейка AA) и фиксирует неизменяемый раздел `## Original User Request` в `projects/`.
- **2. Сборка геометрии в песочнице** — параметрический `build123d` с поисковой библиотекой крепежей, шарниров, рельсов (Picatinny/Arca/DIN/2020) и шестерён (`py_gearworks`), органические гибриды на `manifold3d`, 1-шаговый ортотропный FEA sanity-check (`run_structural_fea`) и FDM-оптимизация (`topology-optimization`) собираются в изолированном подпроцессе с экспортом Z-up `.step`, `.3mf`, `.stl` и `preview.glb`.
- **3. 3-уровневая верификация и Circuit Breaker** — детерминированный Tier 1 Geometry QA (стенки, свесы, островки, хрупкие выступы, узкие flex-слоты, кинематический `escape-sweep`, зона резака, устойчивость по каждому телу), Tier 2 безголовый Bambu Studio CLI (включая опциональную послойную G-code PIP-проверку) и независимый `fresh-context` визуальный критик по диагностическому Render Pack (плюс опциональная пост-QA витрина и взрыв-схемы в **Blender 5.x** Cycles + AgX). Автономные правки останавливаются после 3 попыток, осцилляции или 2 ухудшений подряд.
- **4. Pre-Flight в 3D Studio** — осмотр модели на виртуальном столе P2S с картой свесов, сечениями X/Y/Z, 3D-штангенциркулем, переключателем `Assembly / Plate` и пространственными пинами правок, после чего вы сами запускаете печать или сушку.
- **5. Мониторинг P5, учёт катушек и калибровочное ретро P6** — детерминированный watchdog (`0` LLM-токенов, по умолчанию `advisory-only`), учёт расхода катушек (**Spoolman HTTP** или локальный `~/.local/share/3d-harness/spools.json` для мульти-AMS `1..16` + внешнего держателя `254`), stage-only CLI-калибровка PA/Flow (`harness calibrate pa|flow1|flow2|record`) и разбор после печати в подтверждаемые человеком патчи `workshop/`.

> [!TIP]
> **Быстрые черновики без потери качества:** для простых измеренных деталей выбирается быстрый поток `T1_express`, одновызовная сборка `build_cad_iteration(..., run_qa=True, render_on_pass="python")` пропускает тяжёлый рендер Playwright на черновиках и 10-минутных **Fit-Test Coupon**, а на релизных кандидатах включается полный `render_on_pass="auto"` и сильный `fresh-context` критик.

## Ключевые возможности и контуры безопасности

- **Аппаратные и воздушные блокировки (`15 м²`)** — жёсткий запрет сушки в AMS 2 Pro выше `48 °C` при наличии PLA/TPU (PLA размягчается при `57 °C`), единый источник зазоров в CAD (`xy_hole_compensation_mm = 0.0` в `workshop/printer-calibration.json`), запрет монолитного смешивания `PLA + PETG-CF`, контроль зоны резака, проветривания и запрет сухой шлифовки PETG-CF в помещении.
- **Песочница CAD и неизменяемые итерации `LOCKED`** — CAD-скрипты проходят статический AST-allowlist, runtime `sys.addaudithook` и OS-ограничения. Зафиксированные версии `LOCKED`, папка `workshop/`, прямые LAN-команды MQTT `:8883` / FTPS `:990` и конфиг `~/.gemini/config/config.json` защищены хуком `PreToolUse`. Учётные данные P2S хранятся строго в **macOS Keychain**.
- **Встроенный и автономный 3D Studio (`studio/`)** — собирается в автономный однофайловый HTML без внешних CDN: виртуальный стол P2S, масштабные ориентиры, карта свесов, твёрдотельные сечения, 3D-штангенциркуль, сравнение итераций, скраббер слоёв G-code, переключатель сборок/пластин и 3D-пины обратной связи. Работает и внутри **Antigravity**, и как локальный веб-интерфейс с Touch ID для **Codex App / Codex CLI**.
- **Кросс-агентный паритет без хардкода путей** — единое ядро `AGENTS.md`, `7` модульных скиллов, `4` роли и переносимые шаблоны `.mcp.json` / `.codex/config.toml` / `plugin/` автоматически синхронизируются командой `scripts/sync_adapters.py` без персональных путей в git.

## Как проверить выбранную деталь

В 3D Studio выберите версию и пластину. У сборки можно оставить замечание. Для проверки траекторий откройте нужную пластину в Bambu Studio и сверьте назначения нитей. Старт подтверждает владелец. Если в Bambu Studio изменили раскладку или профиль, сохранённый в Harness расчёт относится к прежнему файлу.

| Что видно в Studio | Что делать дальше |
|---|---|
| CAD-превью или `slicer_unavailable` | Осмотрите форму. Для оценки времени и граммов нужна проверенная нарезка выбранной пластины. |
| Нарезка проверена | Откройте слои. Для комплекта проверяйте каждую пластину отдельно и запускайте вручную в Bambu Studio. |
| Pre-flight подтверждён | Для одиночной пластины сверены геометрия, отчёт Bambu Studio CLI, файл нарезки, диагностические листы и независимый PASS. Подготовка билета блокирует изменение версии. |
| `simulated` | Команду принял локальный двойник. |
| `submitted` | Команда отправлена. Подтверждение запуска требует совпадающего сообщения устройства. |
| `dispatching` или `unknown` | Результат неясен. Не повторяйте команду до личной сверки на устройстве. |

Старые билеты и положительные отчёты без идентификатора просмотренной модели или без источника нарезки не дают права на запуск. Сохраните заблокированную версию, выделите новую и повторите проверки. Если в старом черновике не сохранены номера слотов, задайте их явно перед пересборкой. Параметр `part_slots=[]` выбирайте только при сознательном сбросе назначений. При обнаружении ручных файлов в папках экспорта используйте новую версию, чтобы сохранить правки.

При подготовке сушки для AMS 2 Pro Harness принимает целые значения от 30 до 65 °C и от 1 до 24 часов. При температуре выше 48 °C нужны полные сведения обо всех четырёх лотках выбранного блока и подтверждение удаления чувствительных материалов. Предел конкретной катушки действует и ниже 48 °C. Без внешнего питания 24 В требуется состояние IDLE.

- [Изменить размер зажима, заменить рельеф, открыть сцену Blender](docs/modeling.md)
- [Внести покупку, оценить весь комплект, зарезервировать и сверить расход](docs/production.md)
- [Разобрать остановку и разрешить конкретную правку](docs/resume.md)

## Как выбираются роли Codex

Для точечной правки достаточно исполнителя и измеримого результата. Когда важны нагрузка, стыки или несколько пластин, архитектор помогает согласовать конструкцию. Готовый вариант получает независимую оценку по изображениям и исходному запросу.

Настройки каждой роли находятся в [`.agents/roles/`](.agents/roles/). В них `codex_model` и `codex_reasoning_effort` задаются вместе. Для поиска и реализации по заданным размерам выбрана Sol, для архитектуры и независимой проверки — Astra. Причина выбора указана рядом с настройкой. После правок выполните `make sync-adapters`, затем `make check-adapters`. Файлы в `.codex/generated-agents/` создаются автоматически. Выбор основной модели остаётся за владельцем.

## Границы проверки

`make check` запускает Ruff, mypy, тесты Python в текущем окружении, проверку инструкций, адаптеров и типов, тесты и сборку Studio. CI отдельно проверяет окружения с TopOpt и без него. `make check-e2e` сначала собирает Studio, затем проверяет сквозные сценарии на вымышленных проектах в локальном Chromium. `pnpm --dir studio smoke` проверяет в том числе два окна и выбор пластины. Для браузерных проверок нужен установленный Chromium для Playwright.

Проверки с метками `live_bambu` и `live_blender` вынесены за пределы этих команд. Макеты ответов слайсера, системного подтверждения, принтера и Spoolman проверяют поведение программы. Совместимость с конкретной прошивкой, подачу материала и посадку готовых деталей владелец проверяет отдельно.

## Быстрый старт

### Требования

- **macOS (Apple Silicon)** с **Python 3.12** под управлением [`uv`](https://docs.astral.sh/uv/)
- **Node.js 22+** и **pnpm**
- **`ffmpeg`** (`brew install ffmpeg`) — для захвата кадров с камеры P2S по RTSPS `:322`
- Опционально для локального Tier 2 слайсинга: `brew install --cask bambu-studio`
- Опционально для Track C топологической оптимизации (SIMP + Langelaar) и 1-шагового FEA (`run_structural_fea`): `make sync-topopt` (`uv sync --extra topopt`)
- Опционально для пост-QA витринных рендеров и взрыв-схем (`renders/showcase/`): **Blender 5.x** (при отсутствии мягко деградирует в `blender_unavailable`)

### Установка и полная проверка

```bash
git clone https://github.com/BugPersonality/bambu-3d-harness.git
cd bambu-3d-harness

# 1. Установить Python 3.12 окружение (чистый старт без TopOpt; с TopOpt — `make sync-topopt`)
make sync

# 2. Собрать автономный 3D Studio MCP App
pnpm --dir studio install
pnpm --dir studio build

# 3. Проверить установленное окружение, не меняя его состав
UV_NO_SYNC=1 make check
```

### Запуск в Antigravity, Codex App / CLI и Claude Code

Все конфиги в репозитории (`.mcp.json`, `.codex/config.toml`, `plugin/mcp_config.json`, `plugin/hooks.json`) переносимы и не требуют ручной правки путей:

- **Antigravity IDE (плагин со встроенным 3D Studio):**

  ```bash
  make install-plugin
  ```

  Команда синхронизирует адаптеры, копирует плагин в `~/.gemini/config/plugins/3d-harness/` и локально сохраняет путь к вашему клону в `.repo_root` внутри установленного каталога.

- **Codex App / Codex CLI / Claude Code (MCP-сервер + автономный Touch-ID 3D Studio):**

  ```bash
  # MCP-сервер (автоматически подхватывается через .codex/config.toml или .mcp.json)
  uv run harness-mcp

  # Локальный 3D Studio на 127.0.0.1 с подтверждением физических действий через Touch ID
  uv run harness studio serve
  ```

  MCP-сервер поднимает **21 модельный** и **15 аппаратных (`app`-only)** инструментов (**36 всего**) плюс UI-ресурс **3D Studio** поверх `stdio`. После обновления исходников проверьте перезапуск MCP-сервера через `make restart-mcp`.

### Подключение принтера P2S и основные CLI-утилиты

```bash
# Первичная настройка P2S (LAN Access Code вводится интерактивно в macOS Keychain, никогда через флаги)
uv run harness printer setup
uv run harness printer status
uv run harness printer smoke-test    # read-only проверка MQTT / FTPS / камеры без запуска печати

# Проекты, библиотека CAD, калибровка PA/Flow (stage-only), память и мониторинг P5
uv run harness project --help
uv run harness library search "<запрос>"
uv run harness calibrate pa|flow1|flow2|record --help
uv run harness memory search "<запрос>"
uv run harness print watch --project <project_id>
uv run harness check-lock <путь>
```

## Справочник проекта

<details>
<summary><strong>Структура репозитория</strong></summary>

- `src/harness/` — ядро: Pydantic-контракты, песочница `build123d`, библиотека `cad_lib/`, лёгкий `harness.mesh`, FP64-движок топологической оптимизации `topopt/`, Tier 1/2 QA, параллельный Render Pack, гарды безопасности, 5-слойная память, LAN/mock-адаптеры P2S, `LocalAuthentication` Touch ID, CLI и MCP-сервер.
- `studio/` — встроенный и автономный **3D Studio** на React 19 + React Three Fiber (`vite-plugin-singlefile`).
- `workshop/` — постоянная база знаний мастерской: профиль оператора (`maker.md`), ACE-плейбук (`printer-profile.md`), единый числовой SSOT (`printer-calibration.json`) и лог эволюции (`evolution-log.md`).
- `plugin/` — переносимый плагин Antigravity (`plugin.json`, `mcp_config.json`, `hooks.json`, `PreToolUse`-гард и синхронизированные rules/skills/agents).
- `.agents/`, `.claude/`, `.codex/` — канонические и байт-синхронизированные скиллы, роли и конфиги (`AGENTS.md`, `CLAUDE.md`, `.mcp.json`).
- `library/` — переиспользуемые параметрические примитивы `harness.cad_lib` (зазоры, соединения, резьбовые вставки, магниты, тестовые купоны).
- `docs/` — иллюстрация проекта (`docs/assets/`) и заметки по этапам разработки (`docs/stage-notes/`).
- `.github/workflows/ci.yml` — GitHub Actions CI (`python-full`, `python-clean-no-topopt`, `studio`).
- `tests/` — модульные, security/adversarial, MCP-протокольные, рендерные, TopOpt, instruction-parity и Playwright E2E-тесты.

</details>

<details>
<summary><strong>Скиллы и роли (7 скиллов · 4 роли)</strong></summary>

**7 модульных скиллов (`.agents/skills/`):**
- `intake-and-routing` — первичный бриф P0, поиск аналогов, маршрутизация `Track × Tier` и подтверждение не-PLA материалов.
- `parametric-cad-build123d` — Track A параметрический CAD на `build123d`, `harness.cad_lib`, правило монолитности по умолчанию и 10-минутные Fit-Test Coupon.
- `organic-and-hybrid-3d` — EU-совместимые Track B/C скульптуры и гибриды (`FLUX.2/Kontext` → `fal.ai` Rodin v2.5 / TRELLIS.2, без Hunyuan3D в ЕС, булевы операции `manifold3d` и разбиение по цветам на штифты).
- `topology-optimization` — Track C структурная топологическая оптимизация (FP64 SIMP + Langelaar overhang filter + визуальные ворота `bc_preview.png` + гибридные посадочные узлы через `harness.mesh`).
- `dfam-bambu-p2s` — DfAM под Bambu Lab P2S + AMS 2 Pro, `xy_hole_compensation_mm = 0.0`, блокировка сушки `> 48 °C`, безопасность воздуха `15 м²`, Pre-Flight и мониторинг P5.
- `visual-critic-review` — независимый `fresh-context` Tier 3 критик, фальсифицируемая VQA, проверка полноты по `## Original User Request`, быстрые сечения `slices_only=True` и Circuit Breaker.
- `print-postmortem-retro` — разбор фото, штангенциркуля и P5-телеметрии после печати: правка `v+1` или подтверждённые человеком обновления `workshop/`.

**4 канонические роли (`.agents/roles/`):**
- `research-scout` *(read-only, быстрый `flash`)* — поиск аналогов, точных размеров по даташитам, истории мастерской и телеметрии.
- `design-architect` *(read-only)* — понятный бриф, выбор `Track × Tier`, стратегия DfAM, фиксация `DecisionCard` и открытие `3D Studio`.
- `cad-worker` *(read-write в одной открытой `vNNN`)* — сборка CAD/гибридов/TopOpt, одновызовный QA + Render Pack и соблюдение Circuit Breaker.
- `critic-reviewer` *(read-only, `fresh-context`, сильная модель `inherit`)* — слепое чтение, фальсифицируемая VQA и fail-closed логирование вердикта по живым SHA-256 дайджестам.

</details>

<details>
<summary><strong>MCP-инструменты и безопасность (21 модельный + 15 аппаратных = 36)</strong></summary>

- **21 модельный инструмент** *(видны агентам)*: управление проектами и базой знаний (`list_projects`, `create_project`, `get_project_state`, `log_decision`, `open_studio`, `search_cad_library`, `get_cad_component`, `search_workshop_memory`), моделирование, FEA и QA (`build_cad_iteration`, `run_topology_optimization`, `run_structural_fea`, `run_geometry_qa`, `run_slicer_qa`, `generate_render_pack`, `get_iteration_evidence`, `log_critic_review`), подготовка печати и мониторинг (`stage_print_job`, `stage_ams_dry`, `get_printer_telemetry`, `get_print_monitor_status`, `pause_print` — строго по подтверждённому алерту watchdog).
- **15 аппаратных инструментов** *(`visibility: ["app"]`, доступны только человеку в 3D Studio / под Touch ID)*: запуск и управление печатью/сушкой (`app_start_print`, `app_start_ams_drying`, `app_pause_print`, `app_resume_print`, `app_stop_print`, `app_skip_objects`, `app_set_chamber_light`, `app_capture_bed_snapshot`, `app_acknowledge_watchdog_alert`, `app_waive_tier3_review`) и интерактивные действия Studio (`app_get_studio_state`, `app_get_artifact_b64`, `app_save_feedback_pin`, `app_open_in_bambu_studio`, `app_select_concept`).

</details>

## Лицензия

Проект распространяется под лицензией **MIT** — подробности в [LICENSE](LICENSE).
