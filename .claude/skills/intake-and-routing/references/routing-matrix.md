# P0 Routing Matrix & Plain-Language Translation Guide

## 1. Track × Ceremony Tier Matrix

| Request Pattern | Track | Tier | Pipeline Path |
| :--- | :--- | :--- | :--- |
| Cable clip, charger bracket, desk hook, grommet, battery tray | `parametric_cad` | `T1_express` | Brief → `cad-worker` (`parametric-cad-build123d`) → Tier 1/2/3 QA → `3D Studio` → Print |
| Multi-part enclosure, snap-fit case, hinged box, tight custom jig | `parametric_cad` | `T2_studio` | Brief → `design-architect` DfAM/plate plan → `cad-worker` + **10-min Fit-Test Coupon** → QA → Print |
| Figurine, bust, stylized planter, decorative sculpture | `organic_sculpt` | `T2_studio` | Brief → 2D concepts (`3D Studio` gate) → EU `fal.ai` Rodin/TRELLIS.2 → `cad-worker` Cleanup/QA → Print |
| Figurine with magnetic base, sculpted charger dock, artistic threaded cap | `hybrid_assembly` | `T2_studio` | Brief → 2D Concept → `design-architect` → `cad-worker` (`build123d` + EU mesh + `manifold3d`) → QA → Print |
| Load-bearing bracket, wall/desk cantilever, organic bone-like camera/monitor arm | `hybrid_assembly` | `T2_studio` *(or `T1_express` if crisp)* | Brief → `design-architect` → `cad-worker` (`topology-optimization` Stage 1 `bc_preview.png` Gate → FP64 Solve → CAD mounts) → QA → Print |

## 2. Analog Search URL Templates (`research-scout`)

- **GitHub / PartCAD:** `"<part name>" extension:scad OR extension:step OR "build123d"`
- **MakerWorld:** `https://makerworld.com/en/search/models?keyword=<url-encoded-query>`
- **Printables:** `https://www.printables.com/search/models?q=<url-encoded-query>`
- **Thingiverse:** `https://www.thingiverse.com/search?q=<url-encoded-query>&type=things`

## 3. Plain-Language Translation Prompts

| Internal Concept | Plain-Language `A / B` Question |
| :--- | :--- |
| Calibrated fit class (`press` / `snug` / `sliding` in `printer-calibration.json`) | "Should it press in tightly and stay put (**A**), hold firmly by hand (**B**), or slide freely (**C**)?" |
| Removable lid / cap closure (`bayonet_cap` vs `cantilever_snap_fit`) | "How should the cap lock in place: **A** quarter-turn twist lock with a tactile click stop (easy one-hand open, zero wear), or **B** squeeze-tab snap-fit ears (straight pull-off, clicks into a groove)?" |
| Plate consolidation & AMS multicolor (Z-band / `Print by Object` vs keyed plates) | "**A** Print everything together with a single height color swap (1 bed, near-zero wasted plastic), or **B** print colors on separate plates that snap/pin together (zero purge waste, faster swaps)?" |
| Steep overhang (above calibrated material safe angle) | "This ledge sticks out sharply: **A** add a clean 45° bevel so it prints smoothly with no supports, or **B** keep the flat square look with breakaway supports (slight underside roughness)?" |
| Fast `Fit-Test Coupon` (`build_fit_test_coupon`, `~10–15 min`, `<= 15 g`) | "Before a multi-hour print, want a quick **10-minute test slice** of just the tight socket/latch to check the feel against your real item?" |
| `elefant_foot_compensation_mm` + 45° bottom chamfer | Handled silently in CAD/slicer unless the user asks about the subtle bottom edge bevel. |

## 4. Familiar Real-World Scale Anchors

- **€1 coin:** `23.25 mm` diameter × `2.33 mm` thick
- **Credit card:** `85.6 × 54.0 × 0.76 mm`
- **AA battery:** `14.5 mm` diameter × `50.5 mm` long
- **USB-C connector overmold:** measure the exact user plug (typical `11.5–12.5 × 6.2–6.8 mm`; add calibrated `sliding` clearance via `harness.cad_lib.profiles`)
