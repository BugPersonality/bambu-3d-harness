---
name: intake-and-routing
description: >-
  New 3D project intake and Track x Tier routing. Use for analog search,
  plain-language scoping, AMS material/plate planning, and project scaffolding.
---

# P0 Intake, Analog Search & Track × Tier Routing

Turn a new request into a testable brief or carry a focused change forward in the existing project.

- Track × Tier matrix, analog search URLs, plain-language prompts, and scale anchors: read [routing-matrix.md](./references/routing-matrix.md).

## Existing project

Read `brief.md`, `design-active.md`, `decisions.jsonl` and the selected version's parameters and view. When different versions provide the selected plates, record each explicitly. Preserve the original request, accepted fit, material, route and current scope unless the new request changes them. Record the change with its version, affected plate and acceptance measurement. Reopen only a decision affected by the new request or new evidence. If assigning a specialist, include what must stay fixed and the test for it.

For example, “increase the opening from 25 to 28 mm and keep the mounts” uses the existing brief and route. Hand off that one change with the checks “opening gains 3 mm” and “mounts match the prior geometry.” When the target piece and both constraints are already known, proceed without a new intake or architect review.

## New project

1. Capture the user's goal and dimensions that drive fit. Check local records with `uv run harness memory search "<query>"` and involve `research-scout` only for unknown specs or useful analogs. When a mating dimension still matters and cannot be verified, ask for a single precise measurement and say where to take it.
2. Select a sticky `Track × Tier` from the routing matrix. Use `T1_express` for a simple single body and `T2_studio` for complex, organic or ambiguous designs. See the role triggers in `AGENTS.md`.
3. Use workshop calibration for material and fit. Plan plate count, color and AMS strategy before modeling with `dfam-bambu-p2s`. Agree on positive retention and finger access for removable parts. Resolve print craft internally and label reversible defaults with a trigger for revisiting them. Offer `A / B` when the owner has a real choice, such as closure motion or whether to use the available non-PLA spool with its drying, ventilation and separation requirements.
4. Scaffold via `create_project(slug, goal, track, tier, title, original_request=...)`. Keep the request verbatim under `## Original User Request`. Record measurements, assumptions, material and plate choices, closure intent and scale. The coordinator records consequential choices via `log_decision`, updates workshop memory only under the repository rules and compiles project context via `uv run harness memory compile <project_id>`.

Verify the compiled context with `uv run harness memory compile <project_id> --verify` when creating a project or recording a changed decision. Hand off once the intended part, preserved constraints, and checks are clear. Keep the owner’s approval for consequential material, fit or appearance choices.
