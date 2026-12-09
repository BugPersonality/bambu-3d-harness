# Утренний отчёт ночной автономной сборки `3d-harness` (`M0 → M6`)

> **Дата сборки:** 2026-12-09 (ночь, 02:19–04:52 MSK)  
> **Репозиторий:** `/Users/danildubov/Code/3d-harness` (ветка `main`)  
> **Окружение:** Apple M5 Pro, macOS, строго **Python 3.12.12** через `uv` (системный Python 3.15 не использовался), Node `v26.5.0`, `pnpm 10.23.0`.  
> **Общий статус:** **100% GREEN** — все этапы `M0 → M6` завершены в изолированных сессиях с обязательным циклом *ресерч → контракт → реализация + тесты → независимое read-only ревью → фикс-цикл → атомарный коммит*. `~/.gemini/config/config.json` не изменялся, физические подключения к принтеру и платные API-вызовы не выполнялись, `sudo` не запрашивался.

---

## 1. Статус ночной сборки (`M0 → M6`)

| Этап | Статус | Коммит | Ключевой результат | Пройденные проверки |
| :---: | :---: | :---: | :--- | :--- |
| **M0** | **DONE** | `3df18a9` | Каркас репозитория, `uv` Python `3.12.12`, `uv.lock` (105 пакетов), замороженные Pydantic v2 схемы `src/harness/contracts.py` и `config.py`, память мастерской `workshop/`, `Makefile` | `M0_IMPORTS_OK`, `ruff`, `mypy`, `13/13 pytest`, независимый аудит `m0-reviewer` (12/12 фиксов → `APPROVE`) |
| **M1** | **DONE** | `d041144` | Track A `src/harness/cad_lib/` (`profiles`, `joints`, `inserts`, `magnets`, `coupons`, `export`) + `library/`, нативный C++ OCCT→glTF 2.0 (`preview.glb` с `brep_faces`), Tier 1 Z-slice `shapely` QA (`geometry_qa.py`), Tier 2 Bambu CLI + парсер `.gcode.3mf` (`slicer_qa.py`) | `ruff`, `mypy`, `24/24 pytest` (включая 102k-tri бенчмарк `335 мс` и 4 `.gcode.3mf` фикстуры), независимый math/geometry аудит `m1-reviewer` (12/12 фиксов → `APPROVE`) |
| **M2** | **DONE** | `dc6a3c3` | Durable Ledger `project.py` (`fcntl.flock`, иммутабельные `LOCKED` без `--force-unlock`), 5-слойная память (`design_compile` + `FTS5` + `retro_harvest`), fail-closed guards (`lock_guard`, `review_guard`, `circuit_breaker`, `print_guard` с `>48 °C` PLA-melt interlock), `MacOSKeychainStore`, `BambuP2SLanAdapter` + `MockP2SAdapter`, `cli.py` | `ruff`, `mypy`, `20/20 pytest` (adversarial security suite), независимый security-аудит `m2-reviewer` (7 BLOCKER + 5 WARNING + 8 NIT закрыты → `APPROVE`) |
| **M3a** | **DONE** | `d6a2fac` | Встроенный Antigravity MCP App **`3D Studio`** (`studio/`): React 19 + R3F v9 + Drei v10 + Tailwind v4 + `three-mesh-bvh` + `gcode-preview` + `fflate`, single-file `studio/dist/index.html` (**`1.79 MiB` < `8 MiB`**), 10 3D-инструментов и все HITL-панели (Decision Cards, 3D Spatial Pins, Pre-Flight, AMS 2 Pro Dry interlock) | `tsc --noEmit` (0 ошибок), `vite build` (`203 ms`), Playwright Chromium Metal WebGL2 smoke (0 console/page/WebGL/CDN ошибок), независимый аудит `m3-reviewer` → `APPROVE` |
| **M3b** | **DONE** | `523ca27` | Loopback `127.0.0.1` `asset_server.py`, унифицированный `mcp_server.py` (14 model-visible + **8 app-only** инструментов строго `visibility: ["app"]`, ресурс `ui://3d-harness/studio.html` с loopback CSP), 4-листовой диагностический `render_pack.py` (Playwright WebGL + 1:1 калиброванный Python орто-растеризатор) | `ruff`, `mypy`, `68/68 pytest` (wire-level MCP + path traversal + SHA-256 tamper + AMS block + 4-sheet PNG), аудит `m3-reviewer` (все S1–S6 и M1–M8 закрыты → `APPROVE`) |
| **M4** | **DONE** | `ceb72f0` | `AGENTS.md` (55L ≤ 100L), `CLAUDE.md` (`@AGENTS.md`), 4 канонические роли, 6 модульных скиллов (51–69L < 300L) + 6 zero-orphan `references/`, `scripts/sync_adapters.py`, `instruction_qa.py`, `plugin/hooks/pre_tool_guard.py` (camelCase `PreToolUse`), установка `~/.gemini/config/plugins/3d-harness/` | `make check` (`99/99 pytest`, `instruction_qa: OK`), живой `GetAllPlugins` & `RefreshMcpServers` (`MCP_SERVER_STATUS_READY`, 22 tools, 0 errors), аудит `m4-reviewer` (38/38 bypass-проб → `APPROVE`) |
| **M5** | **DONE** | `7e9b785` | Сквозной 11-шаговый E2E-тест `tests/test_e2e_full_lifecycle.py` (реальный держатель кабеля на край стола 25 мм в белом PLA + 10-мин калибровочный купон P2S + Playwright E2E) + чистый read-only 6-осевой аудит всего репо (`independent-reviewer`) + полный фикс-цикл (`bugfix-worker`) | `make check` (`117/117 pytest`), визуальная проверка 9 E2E PNG и 6 обновлённых скриншотов, повторный аудит `independent-reviewer` → `APPROVE` |
| **M6** | **DONE** | *(текущий)* | Финальный контрольный прогон `make sync-adapters && make install-plugin && make check`, `node studio/scripts/smoke.mjs`, проверка живого `3d-harness_harness` и этот отчёт `MORNING_REPORT.md` | `ruff` 0, `mypy` 0 (43 файла), **`117/117 pytest`** (43.28 s), `instruction_qa: OK`, `studio/dist/index.html` = `1,872,199 B` (`1.79 MiB`), `smoke.mjs` PASS, `GetMcpServerStates` READY (`22` tools, `0` errors) |

---

## 2. Находки поэтапного ресерча и инженерные решения

Все живые проверки библиотек, протоколов и форматов зафиксированы в `docs/stage-notes/`:
- [m0-research.md](docs/stage-notes/m0-research.md) — **критичные пины совместимости Python 3.12 (arm64):**
  - `bd-warehouse>=0.3.0,<0.4.0` (`0.3.0`): версия `0.4.0` принудительно откатывает `build123d` до `0.13.0`, тогда как `0.3.0` чисто работает на `build123d==0.14.0` + `cadquery-ocp-novtk==8.0.1.1.0` (99 готовых arm64 wheel, 0 сборок из исходников).
  - `mcp>=1.20.0,<2.0.0` (`1.30.0`): релиз `mcp==2.3.0` удалил `FastMCP` и переименовал `structuredContent`; на `1.30.0` подтверждена полная JSON-RPC поддержка `_meta.ui` (`visibility: ["app"]`, `aux_pane`/`global` entrypoints, `csp`) и `mimeType="text/html;profile=mcp-app"`.
- [m1-research.md](docs/stage-notes/m1-research.md) — нативная C++ OCCT тесселяция (`BRepMesh_IncrementalMesh` + `BRep_Tool.Triangulation_s`) с корректным учётом `TopAbs_REVERSED` и зеркальных трансформаций (`trsf.IsNegative()`), правый поворот `-90°` по X (`CAD Z-up mm → glTF Y-up m`, `det = +1`) и инклюзивный `[first_tri, last_tri]` маппинг `brep_faces`; `shapely` mitre-opening без ложных срабатываний на углах 90° (`466 мс` на 37k-tri калибровочном купоне).
- [m2-research.md](docs/stage-notes/m2-research.md) — `ImplicitFTP_TLS` (`:990`) с однократным TLS-wrap + session reuse на data channel и подавлением `conn.unwrap()` SSL-ошибок для `storbinary`/`retrlines`/`retrbinary`; мердж дельт MQTT с защитой от «залипания» `tray_sub_brands` при смене катушки; 0-токенный `Supersedes`-компилятор `design-log.md → design-active.md` и SQLite `FTS5` с точными весами `bm25`.
- [m3-studio-research.md](docs/stage-notes/m3-studio-research.md) и [m3-mcp-research.md](docs/stage-notes/m3-mcp-research.md) — единый бандл `vite-plugin-singlefile` с дедупликацией `three@0.187.0` (`1.79 MiB`, 0 внешних CDN-запросов, процедурный `<Environment>` на `<Lightformer>`), кастомный 55-LOC two-pass stencil Section Cap (без `@r3f-cutter`), `three-mesh-bvh` (`indirect: true`) для штангенциркуля и подсветки B-Rep граней, и разделение Render Pack: Playwright Metal WebGL для hero/overhang панелей + калиброванный 1:1 ортографический Python-растеризатор для Sheet 2 (исключает перспективное искажение окружностей).
- [m4-research.md](docs/stage-notes/m4-research.md) — строгие схемы Antigravity (`plugin.json` на 10 допустимых полей, camelCase `PreToolUse` stdin/stdout контракт, абсолютные пути к `uv` для GUI-процесса без shell PATH), детерминированный `scripts/sync_adapters.py` для байтового паритета `.agents/` ↔ `.claude/` ↔ `plugin/` ↔ `~/.gemini/config/plugins/3d-harness/`.
- [m5-e2e-notes.md](docs/stage-notes/m5-e2e-notes.md) — результаты 11-шагового E2E прогона держателя кабеля 25 мм + калибровочного купона P2S (`14.09 с`).

---

## 3. Как прямо сейчас попробовать систему в Antigravity (2 минуты)

Плагин уже установлен в `~/.gemini/config/plugins/3d-harness/`, подхвачен Antigravity (`disabled: false`, `isGlobal: true`) и его MCP-сервер `3d-harness_harness` находится в статусе **`MCP_SERVER_STATUS_READY`** (`22` инструмента, `0` ошибок).

1. **Проверить страницу плагина:** открой [3D Harness](customization://3d-harness) — там видны все 6 скиллов, 4 роли-субагента, правила `AGENTS.md`, `PreToolUse` хук и MCP-сервер `3d-harness_harness`.
2. **Открыть встроенную панель `3D Studio`:**
   - **Справа от чата (`aux_pane`):** нажми **`+`** в заголовке боковой панели → выбери **`3D Studio`** (или агент откроет её автоматически вызовом `open_studio`).
   - **На весь экран (`global`):** выбери **`3D Studio`** в левом сайдбаре Antigravity.
   - Внутри сразу доступны: стол Bambu Lab P2S (`256×256×256 мм`, красная зона резака `18×28 мм`), предметы-масштабы (€1 / карта / AA), Bed-Aware Overhang Heatmap, твёрдые разрезы X/Y/Z, 3D-штангенциркуль, подсветка B-Rep граней, Diff `v(n-1) ↔ v(n)`, G-code скраббер (`M620`), Decision Cards, 3D-пины (`Shift+Click`) и вкладка **Pre-Flight + AMS 2 Pro Dry** (с жёсткой блокировкой сушки `> 48 °C` при PLA).
3. **2 готовых промпта для первого теста в чате Antigravity:**
   - *Инженерная деталь (Track A):*
     > `Создай новый проект: держатель кабеля на край стола толщиной 25 мм в белом PLA Basic, прогони QA, сделай рендер-пак и открой в 3D Studio.`
   - *Калибровочный купон Day-1 для P2S:*
     > `Создай проект с 10-минутным калибровочным купоном для Bambu Lab P2S в PLA Basic, проверь геометрию и покажи модель в 3D Studio с теплокартой нависаний.`

---

## 4. Что осталось сделать вручную утром (1–3 короткие команды)

### A. Установить Bambu Studio для локального Tier 2 слайсинга (требует интерактивного `sudo`)
```bash
brew install --cask bambu-studio
```
После установки открой Bambu Studio один раз, выбери профиль **Bambu Lab P2S 0.4 nozzle (Hardened Steel) + Textured PEI Plate + AMS 2 Pro** (3× PLA Basic + 1× PETG-CF), убедись, что `XY hole compensation = 0.0`, `Elephant foot compensation = 0.15`, заполнение `Gyroid`, и сохрани пустой шаблон проекта как:
```text
/Users/danildubov/Code/3d-harness/workshop/p2s_base_template.3mf
```
Как только `BambuStudio.app` и `workshop/p2s_base_template.3mf` появятся, `run_slicer_qa` автоматически переключится с честного `status="slicer_unavailable"` на реальный headless-слайсинг CLI.

### B. Когда приедет Bambu Lab P2S Combo (EU) — 15-минутный Day-1 чеклист
1. Обнови прошивку принтера до **`01.03.00.00+`** (обязательно для стабильного LAN/MQTT и AMS 2 Pro) и откалибруй стол / компенсацию вибраций.
2. Загрузи 3× PLA Basic (слоты 1–3) и 1× PETG-CF (слот 4). **Помни правило AMS 2 Pro:** перед сушкой PETG-CF (`65 °C / 8–12 ч`) физически доставай все катушки PLA из AMS (наш `print_guard` и UI заблокируют запуск автоматически).
3. Распечатай наш 10-минутный калибровочный купон (`build_p2s_calibration_coupon("pla_basic")`), промерь отверстия `4 / 6 / 8 мм` и зазоры штангенциркулем и запусти в чате `P6` postmortem-разбор для обновления [workshop/printer-calibration.json](workshop/printer-calibration.json).
4. **Переход на Phase 1 (прямая LAN-телеметрия и запуск из 3D Studio):** включи на экране P2S **LAN Only Mode + Developer Mode**, запиши IP, Serial и 8-символьный LAN Access Code **строго в macOS Keychain** (сервис `com.3d-harness.bambu-p2s` через `MacOSKeychainStore`, никогда не в файлы проекта).

---

## 5. Что найдено и починено на независимом аудите M5 (и ревью M0–M4)

Сквозной чистый read-only аудит `independent-reviewer` по 6 осям (физическая безопасность, ловушки P2S/AMS, 3D-математика, качество кода/ресурсы, Antigravity-плагин, визуальная UX-инспекция 9 скриншотов) выявил **0 Critical**, **3 High**, **8 Medium** и **8 Low** замечаний — **все High, все Medium и все практичные Low исправлены `bugfix-worker`, перепроверены `independent-reviewer` и закрыты до `APPROVE`:**

- **Безопасность и изоляция (`H1`, `H2`, `L5`, `L6`):**
  - **`H2` (главная находка аудита):** модель-видимый MCP-инструмент `build_cad_iteration` ранее исполнял произвольный `script_code` в подпроцессе без песочницы (мог импортировать `BambuP2SLanAdapter`/`paho`/`keyring`/`shutil.rmtree` в обход `visibility: ["app"]` и хука). Закрыто двойным барьером: fail-closed **AST allowlist** до создания итерации + runtime **`sys.addaudithook`** в подпроцессе (блокирует сеть, `subprocess`/`os.system` и записи вне текущей итерации и приватного tempdir).
  - **`H1`:** закрыты все найденные обходы `plugin/hooks/pre_tool_guard.py` (`$(...)`, обратные кавычки, `( ... )`, `{ ...; }`, heredoc, `sh -c`, `rsync`, `dd of=`, `find -delete/-exec`, `xargs`, `Path.open`, `os.open`, NUL-байты в путях и fail-closed `main()`).
  - **`L5`, `L6`:** добавлена защита от DNS rebinding (валидация loopback `Host` заголовка с `403`), атомарное bounded чтение в `app_get_artifact_b64`, редактирование секретов в ошибках FTPS и `flock`-синхронизация последовательных ID карточек и пинов.
- **3D-математика, P2S QA и 3D Studio UX (`H3`, `M1–M8`, `L1–L4`, `L8`):**
  - **`H3`:** `geometry_qa.py:_load_mesh` теперь конвертирует `.glb`/`.gltf` из glTF Y-up метров в CAD Z-up миллиметры через `gltf_to_cad_points()` (устранён 1000× сдвиг масштаба для `.glb` входов).
  - **`M1`, `L1`:** в `PreFlightTab.tsx` чеклист из 4 галочек сбрасывается при смене тикета/проекта/итерации, добавлена блокировка кнопки сушки AMS при `OFFLINE`/`UNKNOWN` телеметрии, текст кнопки унифицирован (`Open in Bambu Studio`).
  - **`M2`:** `slicer_qa.py:parse_sliced_3mf` проверяет опциональный `Metadata/project_settings.config` (`xy_hole_compensation != 0` → `[CAL-04]` fail, `grid` infill → `[CAL-05]` warn) и монолитное смешивание PLA + PETG-CF (`[CAL-06]` hard-fail).
  - **`M3`, `M4`, `M5`, `M8`, `L2–L4`:** увеличена плоскость Section Cap до `640 мм` с проекцией центра `(0, 128, 0)` (без обрезания высоких моделей >180 мм); починен регистронезависимый `[Focus]` на Overhang; добавлен настоящий CAD Z-up `<CadGizmoViewport>` (синяя ось Z вверх); устранены утечки WebGL `BufferGeometry`/`BoxGeometry` и MQTT-потока в `HarnessFastMCP.close()` (`M6`) и форвардинг `repo_root` в QA-инструментах (`M7`); улучшено кадрирование Diff (`1.75×`), цвет fallback-рендера Sheet 1 и допуск `+0.25°` в overhang-шейдере.

### Остаточные неблокирующие заметки
1. Статический regex-хук `pre_tool_guard.py` принципиально не раскрывает динамическую подстановку shell-переменных вида `CMD=mosquitto_pub; $CMD ...` — этот класс атак перекрыт в глубину отсутствием LAN access code в файлах (только macOS Keychain) и MCP-изоляцией `visibility: ["app"]`.
2. `plugin/hooks.json` и `plugin/mcp_config.json` содержат абсолютные пути `/Users/danildubov/.local/bin/uv` и `/Users/danildubov/Code/3d-harness` — это осознанное решение для стабильного запуска из GUI-процесса Antigravity на этом Mac без зависимости от login-shell `PATH`.
3. `BambuStudio.app` и `workshop/p2s_base_template.3mf` не устанавливались ночью из-за запрета на интерактивный `sudo` (см. §4.A выше — 1 команда утром).
