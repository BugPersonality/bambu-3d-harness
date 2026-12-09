# P0 Routing Matrix & Jargon-Free Translation Guide

## 1. Track × Ceremony Tier Decision Matrix

| Request Pattern | Track | Tier | Pipeline Path |
| :--- | :--- | :--- | :--- |
| Cable clip, charger bracket, desk hook, grommet, battery tray | `parametric_cad` | `T1_express` | Brief → CAD (`build123d`) → Tier 1/2/3 QA → `3D Studio` → Print |
| Multi-part enclosure, snap-fit case, hinged box, custom jig with tight clearances | `parametric_cad` | `T2_studio` | Brief → DfAM/ADR plan → CAD + **10-min Fit-Test Coupon** → Tier 1/2/3 QA → `3D Studio` → Print |
| Figurine, bust, stylized planter, decorative sculpture | `organic_sculpt` | `T2_studio` | Brief → `FLUX.2/Kontext` 4-view (`A/B/C`) → Gate 1 → `fal.ai` Rodin/TRELLIS.2 → Cleanup/QA → Print |
| Figurine with magnetic base, sculpted dock for MagSafe/charger, artistic cap on threaded jar | `hybrid_assembly` | `T2_studio` | Brief → 2D Concept → `build123d` mount + `fal.ai` mesh → `manifold3d` boolean + pins → QA → Print |

## 2. Analog Search Templates (`research-scout`)

- **GitHub / PartCAD:** search `"<part name>" extension:scad OR extension:step OR "build123d"`
- **MakerWorld clickable link:** `https://makerworld.com/en/search/models?keyword=<url-encoded-query>`
- **Printables clickable link:** `https://www.printables.com/search/models?q=<url-encoded-query>`
- **Thingiverse clickable link:** `https://www.thingiverse.com/search?q=<url-encoded-query>&type=things`

## 3. Jargon-Free Translation Table (Beginner-Friendly Prompts)

| Internal Engineering Term | Plain-Language Question / Explanation |
| :--- | :--- |
| Per-side clearance (`press 0.12` / `snug 0.18` / `sliding 0.28 mm`) | "Should it press in tightly and stay put (**A**), hold firmly by hand (**B**), or slide freely (**C**)?" |
| Overhang angle (`> 45°` PLA / `> 40°` PETG-CF) | "This ledge sticks out sharply: **A** add a clean 45° bevel so it prints smoothly with zero supports, or **B** keep the flat square look using breakaway supports (slight underside roughness)?" |
| Split-by-color keyed assembly vs AMS multicolor | "**A** Print in 2 separate colored pieces that snap/pin together (almost zero wasted plastic, faster), or **B** print as one multicolor piece (extra filament waste during color swaps)?" |
| `Fit-Test Coupon` (`build_fit_test_coupon`) | "Before a multi-hour print, want a quick **10-minute test slice** of just the tight socket so you can test the fit with your real cable/magnet?" |
| `elefant_foot_compensation_mm` + 45° bottom chamfer | Handled silently in CAD/slicer unless the user asks why the bottom edge has a subtle crisp bevel. |

## 4. Familiar Real-World Scale Anchors

- **€1 coin:** `23.25 mm` diameter × `2.33 mm` thick
- **Credit card:** `85.6 × 54.0 × 0.76 mm`
- **AA battery:** `14.5 mm` diameter × `50.5 mm` long
- **Standard USB-C connector overmold:** measure user's exact plug (typical `11.5–12.5 × 6.2–6.8 mm` + `0.28 mm` sliding clearance per side)
