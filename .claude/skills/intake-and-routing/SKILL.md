---
name: intake-and-routing
description: >-
  P0 intake and Track x Tier routing. Use on new 3D requests for analog search,
  plain-language scoping, and scaffolding.
---

# P0 Intake, Analog Search & Track × Tier Routing

Turn a raw user request, sketch, photo, or measurement into a testable project brief and sticky `Track × Tier` route before modeling.

- Track × Tier matrix, analog search URLs, jargon-free prompts, and scale anchors: read [routing-matrix.md](./references/routing-matrix.md).

## 1. Reusable Analogs & Verified Specs

For solved geometry or mating hardware, check local workshop history first (`uv run harness memory search "<query>"`):

- **Lightweight `research-scout` Policy:** Dispatch read-only `research-scout` on `Model="flash"` (targeting focused parallel search batches) ONLY when external mating specs or reusable analogs are genuinely unknown (not already in `workshop/` or user measurements). Skip web scouting on quick `T1_express` / already-measured parts — local memory search suffices.
- Never guess critical mating dimensions (chargers, USB-C plugs, bearings, magnets, fasteners). When a strong reusable analog exists, offer a concise `A / B` choice: remix/adapt the analog inside the P2S QA pipeline vs build custom parametric geometry from scratch.

## 2. Sticky `Track × Ceremony Tier` Route

Choose one sticky **Track** and one **Ceremony Tier** (details in [routing-matrix.md](./references/routing-matrix.md)):

- `parametric_cad` (Track A): functional engineering parts governed by dimensions, mounts, holes, or enclosures (`parametric-cad-build123d`).
- `organic_sculpt` (Track B): figurines, characters, or decorative art (`organic-and-hybrid-3d`; EU-compliant providers only).
- `hybrid_assembly` (Track C):
  - **Sculpted organic + precision mount:** organic shell fused with `build123d` functional interfaces via `manifold3d` (`organic-and-hybrid-3d`).
  - **Load-bearing structural bracket/arm:** force-driven cantilever or stiffness-to-weight part solved with self-supporting ribs and precision mounts (`topology-optimization`).
- `T1_express` vs `T2_studio`: use `T1_express` for crisp single-body functional parts; use `T2_studio` for decorative, organic, multi-part, tight-mechanism, or visually ambiguous builds (adds `P1` concept review in `3D Studio` and offers a 10-minute Fit-Test Coupon).

## 3. Plain-Language Scoping & Ambiguity Discipline

Read `workshop/maker.md` and `workshop/printer-calibration.json` first.

- Resolve verifiable facts silently (datasheets, calibration JSON) and handle internal printing craft silently (clearances, walls, infill, bottom chamfers) unless the user asks.
- Record reasonable reversible defaults in `brief.md` as labeled assumptions `A1..An` with explicit reopen triggers.
- Ask concise, plain-language questions ONLY for genuine user-owned ambiguities (load, mating feel, mounting method, aesthetic feel, material/color trade-offs), pairing each with anti-yes-bias `A / B` options and familiar scale props from [routing-matrix.md](./references/routing-matrix.md). Convert vague qualifiers (`"strong"`, `"nice"`, `"approx"`) into concrete targets or choices.

## 4. Material Default & Color-to-Non-PLA Confirmation Gate

Read active AMS spool assignments from `workshop/printer-calibration.json` (or live `get_printer_telemetry`).

- Default to **PLA Basic** for lowest emissions in the `15 m²` home office.
- **Color-to-Non-PLA Gate:** Whenever the user requests a color that maps only to a non-PLA AMS spool (for example, Black → `PETG-CF`), surface the material impact BEFORE locking the brief or material: explain mandatory high-temp drying (`> 48 °C` PLA-melt interlock requiring all PLA spools removed), `15 m²` window micro-ventilation + HEPA/carbon filtration, and 2-plate mechanical separation if combined with PLA colors. Obtain an explicit `A / B` confirmation (proceed with that non-PLA filament vs switch to an available PLA color or separate pinned parts).

## 5. Scaffold Durable Project

1. Scaffold via `create_project(slug, goal, track, tier, title, original_request=...)` (preserving the user's raw prompt verbatim in immutable `## Original User Request` inside `brief.md`).
2. Populate `brief.md` with confirmed dimensions tagged `[user-stated]`, `[measured]`, or `[assumed]` (`A1..An`), confirmed material/color decision, and scale reference.
3. Record key trade-offs via `log_decision`, capture durable user preferences in `design-log.md`, compile via `uv run harness memory compile <project_id>`, and open `3D Studio` (`open_studio`) when entering visual review.

## Done when

- **All projects:** `state.json` records sticky `track` and `tier`; `brief.md` preserves immutable `## Original User Request`, contains zero unresolved placeholders, tags every critical dimension with provenance, and passes `uv run harness memory compile <project_id> --verify`.
- **Non-PLA / color-triggered material branch:** User explicitly confirmed drying, `15 m²` ventilation, and multi-plate separation trade-offs in `brief.md` / `decisions.jsonl` before material lock.
- **Reusable analog branch:** User explicitly chose remix vs custom scratch build via an `A / B` decision.
