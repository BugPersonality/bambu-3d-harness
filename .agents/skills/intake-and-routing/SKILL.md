---
name: intake-and-routing
description: >-
  New 3D project intake and Track x Tier routing. Use for analog search,
  plain-language scoping, AMS material/plate planning, and project scaffolding.
---

# P0 Intake, Analog Search & Track × Tier Routing

Turn a raw user request, sketch, photo, or measurement into a testable project brief, plate/AMS plan, and sticky `Track × Tier` route before modeling.

- Track × Tier matrix, analog search URLs, plain-language prompts, and scale anchors: read [routing-matrix.md](./references/routing-matrix.md).

## 1. Reusable Analogs & Verified Specs

For solved geometry or mating hardware, check local workshop history first via the coordinator (`uv run harness memory search "<query>"`):

- **Lightweight `research-scout` Policy:** Dispatch read-only `research-scout` on a **lightweight fast model** (file, MCP, and web tools only — coordinator runs any CLI memory search) ONLY when external mating specs or reusable analogs are genuinely unknown (not already in `workshop/` or user measurements). Skip web scouting on quick `T1_express` or already-measured parts.
- Never guess critical mating dimensions (chargers, USB-C plugs, bearings, magnets, fasteners). When a strong reusable analog exists, offer a concise `A / B` choice: adapt the analog inside the P2S QA pipeline vs build custom parametric geometry from scratch.

## 2. Sticky `Track × Ceremony Tier` Route & Architecture Delegation

Choose one sticky **Track** and one **Ceremony Tier** (details in [routing-matrix.md](./references/routing-matrix.md)):

- `parametric_cad` (Track A): functional engineering parts governed by dimensions, mounts, closures, or enclosures (`parametric-cad-build123d`).
- `organic_sculpt` (Track B): figurines, characters, or decorative art (`organic-and-hybrid-3d`; EU-compliant providers only).
- `hybrid_assembly` (Track C):
  - **Sculpted organic + precision mount:** organic shell fused with `build123d` functional interfaces via `manifold3d` (`organic-and-hybrid-3d`).
  - **Load-bearing structural bracket/arm:** force-driven cantilever or organic bone-like lightweighted part with self-supporting ribs and precision mounts (`topology-optimization`).
- `T1_express` vs `T2_studio`: use `T1_express` for crisp single-body functional parts; use `T2_studio` for decorative, organic, multi-part, tight-mechanism, or visually ambiguous builds (adds `P1` concept review in `3D Studio` and offers a fast Fit-Test Coupon).
- **`design-architect` Dispatch Trigger:** On `T2_studio`, multi-part/multi-color, or TopOpt designs, dispatch read-only `design-architect` to lock DfAM, plate/AMS strategy, and closure mechanics before handing off to `cad-worker` (skip on simple single-body `T1_express`).

## 3. Plain-Language Scoping, Plate/AMS Plan & Closure Ergonomics

Read `workshop/maker.md` and `workshop/printer-calibration.json` first.

- Resolve verifiable specs and internal print craft silently (clearances, walls, infill, bottom chamfers) unless the user asks. Record reversible defaults in `brief.md` as labeled assumptions (`A1..An`) with explicit reopen triggers.
- **Upfront Plate & AMS Plan:** Settle plate count and multicolor strategy before CAD starts per `dfam-bambu-p2s` (minimum-plate default; decide upfront between single-plate Z-band / `Print by Object` vs keyed multi-plate splits and explain any split plainly).
- **Upfront Closure & Ergonomics:** Whenever a design includes a removable lid, cap, latch, hook, or sliding insert, settle the retention mechanism and finger feel upfront (positive mechanical retention — never vague friction).
- Ask concise, plain-language questions ONLY for genuine user-owned ambiguities (load, mating feel, mounting method, closure action, aesthetic feel, material/color or plate trade-offs), pairing each with anti-yes-bias `A / B` options and familiar scale props from [routing-matrix.md](./references/routing-matrix.md). Convert vague qualifiers (`"strong"`, `"nice"`, `"approx"`) into concrete targets or choices.

## 4. Material Default & Color-to-Non-PLA Confirmation Gate

Read active AMS spool assignments from `workshop/printer-calibration.json` (or live `get_printer_telemetry`).

- Default to **PLA Basic** for lowest emissions in the `15 m²` home office (full drying and air safety rules live in `dfam-bambu-p2s`).
- **Color-to-Non-PLA Gate:** Whenever a requested color maps only to a non-PLA AMS spool (for example, Black → `PETG-CF`), surface the material trade-offs BEFORE locking the brief: mandatory high-temp drying with PLA spools removed, `15 m²` window micro-ventilation + HEPA/carbon filtration, and mechanical separation from PLA parts. Obtain an explicit `A / B` confirmation (use that non-PLA spool vs switch to an available PLA color or separate keyed parts).

## 5. Scaffold Durable Project

- Scaffold via `create_project(slug, goal, track, tier, title, original_request=...)` so the user's raw prompt stays verbatim in immutable `## Original User Request` inside `brief.md`.
- Record confirmed dimensions alongside clearly separated reversible assumptions (`A1..An`), plus agreed material/color, plate/AMS strategy, closure mechanics, and scale reference in `brief.md`.
- Log major `A / B` trade-offs via `log_decision`, capture durable user preferences in `design-log.md`, keep `design-active.md` synced via `uv run harness memory compile <project_id>`, and call `open_studio` when entering visual review.

## Done when

- **All projects:** `state.json` records sticky `track` and `tier`; `brief.md` preserves immutable `## Original User Request`, distinguishes confirmed facts from reversible assumptions with zero unresolved placeholders, locks plate/AMS and closure intent, and passes `uv run harness memory compile <project_id> --verify`.
- **Complex / multi-part / TopOpt branch:** `design-architect` locked DfAM, plate/AMS plan, and closure retention before `cad-worker` begins modeling.
- **Non-PLA / color-triggered or analog branch:** User explicitly confirmed the material/ventilation/separation or remix-vs-scratch trade-off via an `A / B` decision in `brief.md` / `decisions.jsonl`.
