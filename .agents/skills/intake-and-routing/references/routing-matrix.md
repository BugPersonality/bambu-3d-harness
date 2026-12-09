# P0 Routing Matrix & Plain-Language Translation Guide

## 1. Track × Ceremony Tier Matrix

| Request Pattern | Track | Tier | Pipeline Path |
| :--- | :--- | :--- | :--- |
| Cable clip, charger bracket, desk hook, grommet, battery tray | `parametric_cad` | `T1_express` | Brief → `parametric-cad-build123d` → Tier 1/2/3 QA → `3D Studio` → Print |
| Multi-part enclosure, snap-fit case, hinged box, tight custom jig | `parametric_cad` | `T2_studio` | Brief → DfAM/ADR plan → CAD + **10-min Fit-Test Coupon** → Tier 1/2/3 QA → Print |
| Figurine, bust, stylized planter, decorative sculpture | `organic_sculpt` | `T2_studio` | Brief → 2D concepts (`3D Studio` gate) → EU `fal.ai` Rodin/TRELLIS.2 → Cleanup/QA → Print |
| Figurine with magnetic base, sculpted charger dock, artistic threaded cap | `hybrid_assembly` | `T2_studio` | Brief → 2D Concept → `build123d` mount + EU mesh → `manifold3d` merge/pins → QA → Print |
| Load-bearing bracket, wall/desk cantilever, stiff lightweight camera/monitor arm | `hybrid_assembly` | `T2_studio` *(or `T1_express` if crisp)* | Brief → `topology-optimization` Stage 1 `bc_preview.png` Gate → FP64 Solve → `build123d` + `manifold3d` mounts → QA → Print |

## 2. Analog Search URL Templates (`research-scout`)

- **GitHub / PartCAD:** `"<part name>" extension:scad OR extension:step OR "build123d"`
- **MakerWorld:** `https://makerworld.com/en/search/models?keyword=<url-encoded-query>`
- **Printables:** `https://www.printables.com/search/models?q=<url-encoded-query>`
- **Thingiverse:** `https://www.thingiverse.com/search?q=<url-encoded-query>&type=things`

## 3. Plain-Language Translation Prompts

| Internal Concept | Plain-Language `A / B` Question |
| :--- | :--- |
| Calibrated fit class (`press` / `snug` / `sliding` in `printer-calibration.json`) | "Should it press in tightly and stay put (**A**), hold firmly by hand (**B**), or slide freely (**C**)?" |
| Steep overhang (above calibrated material safe angle) | "This ledge sticks out sharply: **A** add a clean 45° bevel so it prints smoothly with no supports, or **B** keep the flat square look with breakaway supports (slight underside roughness)?" |
| Keyed split-by-color vs single-piece AMS multicolor | "**A** Print as separate colored pieces that pin together (minimal wasted plastic, faster), or **B** print as one multicolor piece (extra purge waste during color swaps)?" |
| `Fit-Test Coupon` (`build_fit_test_coupon`) | "Before a multi-hour print, want a quick **10-minute test slice** of just the tight socket to verify fit against your real item?" |
| `elefant_foot_compensation_mm` + 45° bottom chamfer | Handled silently in CAD/slicer unless the user asks about the subtle bottom edge bevel. |

## 4. Familiar Real-World Scale Anchors

- **€1 coin:** `23.25 mm` diameter × `2.33 mm` thick
- **Credit card:** `85.6 × 54.0 × 0.76 mm`
- **AA battery:** `14.5 mm` diameter × `50.5 mm` long
- **USB-C connector overmold:** measure the exact user plug (typical `11.5–12.5 × 6.2–6.8 mm`; add calibrated `sliding` clearance via `harness.cad_lib.profiles`)
