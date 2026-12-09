---
name: intake-and-routing
description: >-
  Use at P0 when starting a new 3D modeling or printing request to search for
  reusable model analogs, run jargon-free meaning-only intake grilling with A/B
  trade-offs, route Track x Ceremony Tier, and scaffold the durable project.
---

# P0 Intake, Analog Search & Track × Tier Routing

Turn a raw user idea, photo, sketch, or caliper measurement into a crisp, jargon-free project brief and sticky `Track × Tier` route before writing a single line of CAD code.

## 1. Search Workshop Memory & Reusable Analogs First

Never reinvent solved geometry blindly:

1. Search local memory for prior designs and calibrated quirks:
   `uv run harness memory search "<object or mechanism>"`
2. Dispatch `research-scout` (read-only) to check:
   - Open CAD repos: GitHub (`build123d`, `CadQuery`, `.scad`, `.step`), `PartCAD`, and Thingiverse API.
   - Clickable search links for the user on **MakerWorld** (`https://makerworld.com/en/search/models?keyword=<query>`) and **Printables** (`https://www.printables.com/search/models?q=<query>`).
   - Verified millimeter datasheets for any mating object (chargers, USB-C plugs, bearings, neodymium magnets, ISO M2–M6 fasteners).
3. If a strong reusable analog exists, offer an `A / B` fork:
   - **A:** Remix/adapt the verified analog (`.scad` / `.py` / `.step` / `.stl`) inside our QA & P2S pipeline.
   - **B:** Build clean parametric geometry from scratch for exact custom fit.

## 2. Classify Sticky `Track × Ceremony Tier`

Select one sticky **Track** and one **Ceremony Tier** using [routing-matrix.md](./references/routing-matrix.md):

- **Tracks:**
  - `parametric_cad` — functional/engineering parts with exact dimensions, holes, mounts, brackets, enclosures.
  - `organic_sculpt` — figurines, characters, decorative curves, stylized art (Track B; EU-compliant `FLUX.2` → `fal.ai` only).
  - `hybrid_assembly` — organic shell combined with precise functional mounts, magnets, or inserts (`build123d` + `manifold3d`).
- **Ceremony Tiers:**
  - `T1_express` — simple single-body functional part with clear dimensions; skips 2D concept boards and goes straight from Brief → `P2` CAD/QA/Slice → `3D Studio` review.
  - `T2_studio` — decorative, organic, multi-part, tight-mechanism, or ambiguous aesthetic build; runs `P1` 2D concept selection (`A / B / C`) in `3D Studio` and offers a 10-minute Fit-Test Coupon before full print.

## 3. Jargon-Free Meaning-Only Grilling

Read `workshop/maker.md` first — the user is a software developer starting out in 3D printing. Classify every open question into four buckets (see [routing-matrix.md](./references/routing-matrix.md)):

1. **Verifiable facts** (charger size, M3 clearance, P2S bed size) → resolve silently via `research-scout` or `workshop/printer-calibration.json`.
2. **Internal craft** (B-Rep fillets, wall loops, `xy_hole_compensation_mm = 0.0`, Gyroid infill, elephant-foot relief) → handle internally; never quiz the user unless asked.
3. **Reversible defaults** (chamfer size, wall thickness `≥ 1.2 mm` PLA / `≥ 1.6 mm` PETG-CF) → record explicitly in `brief.md` as labeled assumptions `A1..An` with `Reopen if:` triggers.
4. **User-owned meaning & trade-offs** (load, mating fit, mounting method, look/feel, color/material) → ask at most 3–5 crisp plain-language questions using anti-yes-bias `A / B` forks and familiar scale props (**€1 coin `23.25 mm`**, **credit card `85.6 × 54 mm`**, **AA battery `Ø14.5 × 50.5 mm`**).

## 4. Material & Home-Office Defaulting

- Default to **Bambu PLA Basic** (Yellow / White / Red in AMS slots 1–3) for minimum emissions in the `15 m²` home office.
- Recommend **Bambu PETG-CF** (Black, AMS slot 4) ONLY when stiffness, heat resistance (`> 50 °C`), or matte-carbon aesthetics are genuinely needed — and state upfront that it requires `65 °C` pre-drying (with PLA spools removed) and window micro-ventilation.
- Reject vague qualifiers (`"nice"`, `"strong enough"`, `"approx"`) in `brief.md`; convert them into concrete numbers or explicit `A / B` choices.

## 5. Scaffold Durable Project & Lock Initial Brief

1. Create the durable ledger via MCP `create_project(slug, goal, track, tier, title)` (or `uv run harness project create <slug> --goal "..." --track ... --tier ...`).
2. Populate `projects/<id>/brief.md` with goal, confirmed mating dimensions (mm), material/color choice, scale reference, and labeled assumptions `A1..An`.
3. Record key intake decisions via `log_decision` (`DecisionCard`) and append initial user preferences to `design-log.md` (`## [DL-01] ...`), then compile `uv run harness memory compile <project_id>`.
4. Open `3D Studio` (`open_studio(project_id=...)`) when entering `P1` concept review or `P2` geometry preview.

## Verification Checklist

- [ ] `state.json` has concrete `track` and `tier`, and `brief.md` has zero `TBD`/placeholder dimensions.
- [ ] Every mating dimension is tagged either `user-measured`, `datasheet-cited`, or `assumption A<n>`.
- [ ] `uv run harness memory compile <project_id> --verify` exits `0`.
