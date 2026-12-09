# Stage M6 — Topological Optimization (Slice 1 / Track C Sub-Flow) Research & Engineering Decisions

> **Date:** 2026-12-09  
> **Role:** `topopt-scout` (Stage 0 Research — Slice 1: 3D FDM-Aware Topology Optimization)  
> **Host Verified:** macOS `26.6.2` (`arm64`, Apple M5 Pro), Python `3.12.12`, `uv 0.9.13`  
> **Scope:** Read-only research & architecture specification; no source, lockfile, or `workshop/` mutations in Stage 0.

---

## 1. Verified `arm64` macOS Python 3.12 Wheel Matrix & FP64 CPU Solver Confirmation

### 1.1 Prebuilt Binary Wheel Verification (`uv --no-build`)

Verified via isolated `uv run --no-project --no-build --python 3.12 --with "scipy>=1.14.0" --with "pyamg>=5.2.0" --with "PyMCubes>=0.1.6"` (strictly forbidding source builds): all packages resolve to native macOS `arm64` prebuilt wheels and install in `66 ms` with **zero C++ compilation**:

| Package | Spec to Add | Resolved Version | Verified Wheel Tag | Current Repo Status | BLAS / Backend Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `numpy` | already `>=2.0.0` | `2.5.5` | `cp312-cp312-macosx_14_0_arm64` | In `pyproject.toml` & `uv.lock` | **Apple Accelerate** BLAS & LAPACK (`aarch64`, NEON/ASIMD/ASIMDHP/ASIMDDP) |
| `scipy` | `>=1.14.0` (promote to explicit) | `1.18.1` | `cp312-cp312-macosx_14_0_arm64` | Already in `uv.lock` transitively (`ocp_gordon`, `svgpathtools`) | **Apple Accelerate** BLAS & LAPACK (`extraframeworks`, `ilp64: false`) |
| `pyamg` | `>=5.2.0` | `5.4.1` | `cp312-cp312-macosx_11_0_arm64` | New (`2.07 MiB` wheel) | Pure CPU `float64` C++ smoothed-aggregation AMG |
| `PyMCubes` | `>=0.1.6` | `0.1.6` | `cp312-cp312-macosx_11_0_arm64` | New (`50.34 KiB` wheel) | Native C++ Marching Cubes (`float64` vertices) |
| `trimesh` / `manifold3d` | already pinned | `5.2.2` / `3.5.5` | `py3-none-any` / `macosx_10_14_universal2` | In `pyproject.toml` & `uv.lock` | Verified seamless `mcubes` → `trimesh` → `manifold3d.Error.NoError` bridge |

**Key API & Compatibility Findings (verified live):**
1. **`scipy.sparse.linalg.cg` signature in `scipy==1.18.1`:**
   `(A, b, x0=None, *, rtol=1e-05, atol=0.0, maxiter=None, M=None, callback=None)`. Use **`rtol=`** (the legacy `tol=` parameter was removed in modern SciPy).
2. **`pyamg.smoothed_aggregation_solver` in `pyamg==5.4.1`:**
   Accepts `B` (near-nullspace candidate vectors) and uses `presmoother=('block_gauss_seidel', {'sweep': 'symmetric'})` / `postsmoother=('block_gauss_seidel', {'sweep': 'symmetric'})`. Passing `K` as **`scipy.sparse.bsr_matrix(..., blocksize=(3, 3))`** enables native `(3, 3)` nodal block smoothing and nodal aggregation.
3. **`PyMCubes==0.1.6` on `numpy==2.5.5`:**
   Exports `marching_cubes`, `marching_cubes_func`, `smooth`, `smooth_constrained`, `smooth_gaussian`. Emits a benign `DeprecationWarning` (`Setting the shape on a NumPy array has been deprecated in NumPy 2.5`) inside `mcubes`; vertices return as `float64` with outward-facing right-handed winding (verified positive signed volume on a padded solid cube).
4. **`pyproject.toml` mypy overrides (Stage 1):**
   `scipy.*` is already in `[[tool.mypy.overrides]]`; Stage 1 must add `"pyamg.*"` and `"mcubes.*"`.

### 1.2 Live FP64 CPU SA-AMG + 6-RBM 3D Elasticity Benchmarks

Verified strictly on **CPU in `float64`** (zero Metal, zero FP32) on a 3D cantilever with realistic SIMP contrast (`rho ∈ {0.05, 1.0}`, `E_min = 1e-9`), orthotropic H8 stiffness matrix $K_e$, Dirichlet zero-row/col + diagonal elimination preserving `(3, 3)` BSR block structure, **6 centered rigid-body modes** `B` (3 translations + 3 infinitesimal rotations), and V-cycle SA-AMG preconditioned CG (`rtol=1e-6`):

| Grid (`nx×ny×nz`) | Voxels | DOFs | Material & Aspect | Naive COO→BSR Asm | Pre-indexed BSR `bincount` Asm | SA-AMG Setup | PCG Solve | CG Iters | Rel. Residual |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `16 × 8 × 8` | 1,024 | 4,131 | PLA (`dz/dx = 1.000`) | `12.0 ms` | ~`2 ms` | `22.5 ms` | `22.2 ms` | 16 | `3.36e-7` |
| `24 × 12 × 12` | 3,456 | 12,675 | PLA (`dz/dx = 1.000`) | `36.6 ms` | ~`7 ms` | `58.3 ms` | `66.2 ms` | 18 | `9.12e-7` |
| `32 × 16 × 16` | 8,192 | 28,611 | PETG-CF (`dz/dx = 1.192`) | `87.9 ms` | **`16.1 ms`** (`17.8 ms` 1-time setup) | `114.7 ms` | `160.3 ms` | 19 | `7.41e-7` |
| `40 × 20 × 20` | 16,000 | 54,243 | PLA (`dz/dx = 1.000`) | `167.1 ms` | ~`31 ms` | `249.7 ms` | `278.0 ms` | 17 | `7.85e-7` |

**Benchmarks & Takeaways:**
- **Mesh-independent $O(N)$ multigrid convergence:** `16 → 18 → 19 → 17` PCG iterations across a **13× DOF increase**, even under `1e-9` SIMP stiffness contrast, orthotropic PETG-CF anisotropy ($E_{xy}/E_z = 2.5$), and non-cubic voxels ($dz/dx = 1.1918$).
- **Wall-clock budget:** At `8,000–16,000` voxels (`~0.29–0.56 s/iter` with pre-indexed BSR assembly and warm-started CG `x0 = u_prev`), a full `60–80` iteration $\beta$-continuation run completes in **`~18–45 s`**, comfortably inside a `180 s` subprocess timeout.
- **Additional component timings:**
  - Vectorized 3D Langelaar forward + top-to-bottom adjoint on `40×20×20` (16k voxels): **`1.67 ms`**.
  - `mcubes.marching_cubes` on padded `42×22×22`: **`0.25 ms`** (`2,296` verts, `4,588` tris, `float64`).

---

## 2. Exact Mathematical Contract (FDM-Aware 3D SIMP + Langelaar Overhang Filter)

### 2.1 Filter & Physics Pipeline (Forward & Reverse-Mode Chain)

All solver arithmetic executes in IEEE-754 **`float64`**. The density chain maps design variables $\boldsymbol{\rho} \in [0, 1]^N$ to physical printed densities $\boldsymbol{\xi} \in [0, 1]^N$:

$$\boldsymbol{\rho} \;\xrightarrow{\;\text{Cone Filter } \mathbf{W}\;}\; \tilde{\boldsymbol{\rho}} \;\xrightarrow{\;\text{Heaviside } H_{\beta,\eta}\;}\; \hat{\boldsymbol{\xi}} \;\xrightarrow{\;\text{Langelaar 3D } \mathcal{F}_{\text{AM}}\;}\; \boldsymbol{\xi} \;\xrightarrow{\;\text{SIMP } p\;}\; \mathbf{K}(\boldsymbol{\xi})\mathbf{u} = \mathbf{f}$$

1. **Passive Regions (Exact Placement in Chain):**
   - `keep_out` voxels: pinned to `0.0` in $\boldsymbol{\rho}$, $\hat{\boldsymbol{\xi}}$, and $\boldsymbol{\xi}$ (zero stiffness, zero volume contribution).
   - `keep_in` voxels (mounting pads, bolt bosses, load faces): pinned to `1.0` in $\boldsymbol{\rho}$ and blueprint $\hat{\boldsymbol{\xi}}$ **before** Langelaar $\mathcal{F}_{\text{AM}}$. Base-layer `keep_in` stays `1.0` identically; elevated `keep_in` pads naturally force the optimizer to grow self-supporting struts underneath rather than creating floating islands. Post-solve verification warns honestly if any `keep_in` voxel ends with $\xi_e < 0.5$.
2. **Anisotropic-Grid-Safe Spherical Cone Filter ($\mathbf{W}$):**
   - Built once via `scipy.spatial.cKDTree` on physical voxel-center coordinates `(x_c, y_c, z_c)` in **millimeters** (so non-cubic PETG-CF grids still enforce an isotropic spherical minimum feature radius `r_min_mm`):
     $$H_{ij} = \max\!\left(0,\; r_{\min} - \|\mathbf{x}_i - \mathbf{x}_j\|_2\right), \qquad W_{ij} = \frac{H_{ij}}{\sum_k H_{ik}}, \qquad \tilde{\boldsymbol{\rho}} = \mathbf{W}\boldsymbol{\rho}, \qquad \frac{\partial f}{\partial \boldsymbol{\rho}} = \mathbf{W}^T \frac{\partial f}{\partial \tilde{\boldsymbol{\rho}}}$$
   - Default $r_{\min} = \max(1.8\,\Delta x,\; w_{\text{target}})$ (`>= 1.2 mm` PLA, `>= 1.6 mm` PETG-CF) so minimum strut diameters (`~2 r_min`) comfortably clear Tier 1 thin-wall hard-fail (`0.45 mm`) and warn (`0.84 mm`) thresholds.
3. **Volume-Preserving Smooth Heaviside Projection ($\beta$-Continuation, Wang et al. 2011):**
   $$\hat{\xi}_e = \frac{\tanh(\beta \eta) + \tanh(\beta(\tilde{\rho}_e - \eta))}{\tanh(\beta \eta) + \tanh(\beta(1 - \eta))}, \qquad \frac{\partial \hat{\xi}_e}{\partial \tilde{\rho}_e} = \frac{\beta \operatorname{sech}^2(\beta(\tilde{\rho}_e - \eta))}{\tanh(\beta \eta) + \tanh(\beta(1 - \eta))}$$
   with $\eta = 0.5$ and default continuation schedule $\beta \in [1, 2, 4, 8, 16, 32]$ (advancing every `12–15` iterations or on relative compliance convergence `< 1e-3`). Placed **before** Langelaar so $\mathcal{F}_{\text{AM}}$ acts on crisp blueprint densities and the final physical field $\boldsymbol{\xi}$ is strictly overhang-compliant.

### 2.2 3D Langelaar Overhang Filter (`pyMOTO` / Langelaar 2016, 2017) & 45° PLA vs 40° PETG-CF Geometry

Reference: Langelaar (2016) *Additive Manufacturing* 12:60–70; Langelaar (2017) *Struct. Multidisc. Optim.* 55:871–883; `pyMOTO` (`aatmdelissen/pyMOTO`, `pymoto.OverhangFilter`).

#### Critical Angle Convention Reconciliation (Avoiding a 10° PETG-CF Trap)
- `workshop/printer-calibration.json`, `AGENTS.md`, and `src/harness/validators/geometry_checks.py` (`analyze_overhangs`) measure overhang angle $\theta_{\text{vert}}$ **from the vertical $+Z$ axis**: $\theta_{\text{vert}} = \arcsin(\operatorname{clamp}(-n_z, 0, 1))$ (`0°` = vertical wall, `45°` = PLA safe max, `40°` = PETG-CF safe max, `90°` = flat ceiling).
- AM literature often states $\alpha_{\text{horiz}} = 90^\circ - \theta_{\text{vert}}$ **from the horizontal build plate**.
- For a 1-voxel horizontal step $\Delta x$ over a 1-layer vertical rise $\Delta z$ to achieve exact critical overhang angle $\theta_{\text{vert}}$ from vertical:
  $$\tan(\theta_{\text{vert}}) = \frac{\Delta x}{\Delta z} \;\Longleftrightarrow\; \Delta z = \frac{\Delta x}{\tan(\theta_{\text{vert}})} = \Delta x \cdot \cot(\theta_{\text{vert}}) = \Delta x \cdot \tan(\alpha_{\text{horiz}})$$

| Material | `overhang_safe_deg` ($\theta_{\text{vert}}$) | Angle from Plate ($\alpha_{\text{horiz}}$) | Exact Voxel Aspect Ratio $\Delta z / \Delta x$ | Axis-Aligned Overhang | 5-Cross Diagonal Overhang |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **PLA Basic** (`pla_basic`) | `45.0°` | `45.0°` | $\cot(45^\circ) = \mathbf{1.0000}$ (cubic) | `45.00°` | `35.26°` (conservative) |
| **PETG-CF** (`petg_cf`) | `40.0°` | `50.0°` | $\cot(40^\circ) = \mathbf{1.191754}$ | `40.00°` | `30.68°` (conservative) |

> **Pitfall avoided:** Setting $\Delta z = \Delta x \tan(40^\circ) = 0.8391\,\Delta x$ would produce $\theta_{\text{vert}} = \arctan(1/0.8391) = 50.0^\circ$ from vertical — **failing** PETG-CF's `40°` safe / `50°` high-risk Tier 1 overhang check!
>
> **Why 5-Element Cross Stencil (`ns = 5`) — NEVER 9-Element Box (`ns = 9`):**
> The supporting region $S(i, j)$ in layer $k-1$ is strictly the 5-voxel cross $\{(0, 0), (-1, 0), (+1, 0), (0, -1), (0, +1)\}$ (zero-padded outside the domain). A 9-element box stencil includes diagonal corners at horizontal distance $\sqrt{2}\,\Delta x$, producing $\arctan(\sqrt{2}\tan 45^\circ) = 54.74^\circ$ overhangs (violating PLA `45°` safe and touching `55°` high-risk). The 5-element cross stencil bounds worst-case axis-aligned overhangs at $\theta_{\text{vert}}$ and diagonal staircases strictly below $\theta_{\text{vert}}$.

#### Forward Sweep (Bottom-to-Top, $k = 0 \to n_z - 1$, Max-Scaled FP64)
- Base layer on build plate ($k = 0$): $\xi_{i,j,0} = \hat{\xi}_{i,j,0}$.
- Parameters (Langelaar 2016): $P = 40$, $n_s = 5$, $\xi_0 = 0.5$, $\varepsilon = 10^{-4}$, and zero-overshoot midpoint exponent:
  $$Q = P + \frac{\ln n_s}{\ln \xi_0} \approx 40 - 2.321928 = 37.678072 < P$$
- Because $Q < P$, at uniform $\xi_m = \xi_0 = 0.5$, $\Xi = (n_s \xi_0^P)^{1/Q} = \xi_0 = 0.5$ exactly, and $\partial\Xi/\partial s_m \to 0$ continuously as $s_m \to 0^+$.
- **Numerically bulletproof max-scaled `smax`** (zero `float64` underflow at `1e-12` and zero overflow for high $P$):
  For each voxel $(i, j)$ at layer $k \ge 1$, let $s_m = \max(\xi_{i+o_x, j+o_y, k-1}, 0)$ for $(o_x, o_y) \in S$, and $s_{\max} = \max_{m \in S} s_m$. When $s_{\max} > 0$:
  $$R = \sum_{m \in S} \left(\frac{s_m}{s_{\max}}\right)^P \in [1, n_s], \qquad \Xi_{i,j,k} = s_{\max}^{P/Q}\, R^{1/Q}$$
  (and $\Xi_{i,j,k} = 0$ when $s_{\max} = 0$).
- **Diagonal-exact smooth minimum (`smin`):**
  $$\xi_{i,j,k} = \operatorname{smin}(\hat{\xi}_{i,j,k}, \Xi_{i,j,k}) = \frac{1}{2}\!\left(\hat{\xi}_{i,j,k} + \Xi_{i,j,k} - \sqrt{(\hat{\xi}_{i,j,k} - \Xi_{i,j,k})^2 + \varepsilon} + \sqrt{\varepsilon}\right)$$
- **Verified 50-layer fixed-point stability:** A `50`-layer solid column saturates cleanly at `1.004491` by layer 10 with zero divergence (`k=49 -> 1.004491`); an unsupported overhang (`b=1, Xi=0`) collapses to `0.004975` and decays geometrically on upper layers.

#### Exact Top-to-Bottom Adjoint Backpropagation ($k = n_z - 1 \to 0$)
Given upstream sensitivity $\frac{\partial f}{\partial \boldsymbol{\xi}}$, initialize $\boldsymbol{\lambda} = \mathbf{0} \in \mathbb{R}^{n_x \times n_y}$ and sweep $k = n_z - 1, \dots, 1$:
1. Total layer-$k$ sensitivity: $\mathbf{g}_k = \frac{\partial f}{\partial \boldsymbol{\xi}_{:,:,k}} + \boldsymbol{\lambda}$.
2. `smin` partial derivatives ($d = \hat{\xi}_{:,:,k} - \Xi_{:,:,k}$, $r = \sqrt{d^2 + \varepsilon}$):
   $$\frac{\partial \operatorname{smin}}{\partial \hat{\xi}} = \frac{1}{2}\!\left(1 - \frac{d}{r}\right), \qquad \frac{\partial \operatorname{smin}}{\partial \Xi} = \frac{1}{2}\!\left(1 + \frac{d}{r}\right)$$
   $$\frac{\partial f}{\partial \hat{\xi}_{:,:,k}} = \mathbf{g}_k \odot \frac{\partial \operatorname{smin}}{\partial \hat{\xi}}$$
3. Backpropagate through max-scaled `smax` to layer $k-1$:
   $$\mathbf{F}_k = \mathbf{g}_k \odot \frac{\partial \operatorname{smin}}{\partial \Xi} \odot \frac{P}{Q}\, s_{\max}^{\frac{P}{Q} - 1}\, R^{\frac{1}{Q} - 1} \quad (\text{zero where } s_{\max} = 0)$$
   For each stencil offset $(o_x, o_y) \in S$, scatter-add into padded layer-$(k-1)$ adjoint accumulator:
   $$\lambda^{\text{pad}}_{i+o_x, j+o_y} \mathrel{+}= F_{k,i,j} \left(\frac{s_{i+o_x, j+o_y}}{s_{\max, i, j}}\right)^{P - 1}$$
   Strip 1-cell border to obtain next $\boldsymbol{\lambda}$ for layer $k-1$.
4. Base layer ($k = 0$): $\frac{\partial f}{\partial \hat{\xi}_{:,:,0}} = \frac{\partial f}{\partial \boldsymbol{\xi}_{:,:,0}} + \boldsymbol{\lambda}$.
5. **Verified empirically:** Central finite-difference check on a 3D grid containing exact `0.0`, `1e-12`, `1e-9`, and `1.0` entries achieved **`rel_err = 5.72e-10`**, `max_abs = 2.73e-9` in `float64`.

### 2.3 FDM Transversely Isotropic / Orthotropic H8 Stiffness $K_e$ & Optimizer

FDM parts printed on the Bambu P2S exhibit weaker interlayer ($Z$) stiffness than in-plane ($XY$) raster stiffness, especially for chopped-carbon-fiber PETG-CF. We model each voxel as a transversely isotropic orthotropic 8-node hexahedral (H8) element with build axis $+Z$:

$$\mathbf{S} = \begin{bmatrix}
1/E_{xy} & -\nu_{xy}/E_{xy} & -\nu_{xz}/E_{xy} & 0 & 0 & 0 \\
-\nu_{xy}/E_{xy} & 1/E_{xy} & -\nu_{xz}/E_{xy} & 0 & 0 & 0 \\
-\nu_{xz}/E_{xy} & -\nu_{xz}/E_{xy} & 1/E_z & 0 & 0 & 0 \\
0 & 0 & 0 & 1/G_{xz} & 0 & 0 \\
0 & 0 & 0 & 0 & 1/G_{xz} & 0 \\
0 & 0 & 0 & 0 & 0 & 1/G_{xy}
\end{bmatrix}, \quad \mathbf{C} = \mathbf{S}^{-1}, \quad G_{xy} = \frac{E_{xy}}{2(1+\nu_{xy})}$$

| Material Preset | $E_{xy}$ (MPa) | $E_z$ (MPa) | $E_z / E_{xy}$ | $\nu_{xy}$ | $\nu_{xz}$ | $G_{xz}$ (MPa) | SPD Check |
| :--- | ---: | ---: | :---: | :---: | :---: | ---: | :---: |
| **`pla_basic`** (Bambu PLA Basic) | `3200` | `2400` | `0.75` | `0.35` | `0.35` | `950` | Verified SPD ($\lambda_{\min}(\mathbf{C}) > 0$) |
| **`petg_cf`** (Bambu PETG-CF) | `5500` | `2200` | `0.40` | `0.35` | `0.38` | `900` | Verified SPD ($\lambda_{\min}(\mathbf{C}) > 0$) |

- **Physical Element Integration:** $K_e(\Delta x, \Delta y, \Delta z, \mathbf{C}) = \int_0^{\Delta x}\!\int_0^{\Delta y}\!\int_0^{\Delta z} \mathbf{B}^T \mathbf{C} \mathbf{B}\, dV$ via 2×2×2 Gauss quadrature with $\det J = \Delta x \Delta y \Delta z / 8$ (verified 6 zero rigid-body eigenvalues `< 1e-10` and 18 strictly positive eigenvalues for both PLA cubic and PETG-CF aspect-1.192 elements).
- **Modified SIMP & Multi-Load-Case Compliance:**
  $$E_e(\xi_e) = E_{\min} + (1 - E_{\min})\,\xi_e^p \quad (p = 3.0,\; E_{\min} = 10^{-9}), \qquad c(\boldsymbol{\xi}) = \sum_{l=1}^{n_{\text{lc}}} w_l\,\mathbf{f}_l^T \mathbf{u}_l, \qquad \frac{\partial c}{\partial \xi_e} = -p(1 - E_{\min})\xi_e^{p-1} \sum_{l=1}^{n_{\text{lc}}} w_l\,\mathbf{u}_{l,e}^T \mathbf{K}_e \mathbf{u}_{l,e}$$
- **Optimality Criteria (OC) Monotonicity Proof:** Because $\partial c / \partial \xi_e \le 0$ everywhere and every Jacobian in $\boldsymbol{\rho} \to \tilde{\boldsymbol{\rho}} \to \hat{\boldsymbol{\xi}} \to \boldsymbol{\xi}$ (`W`, Heaviside, Langelaar `smin`/`smax`) is elementwise **non-negative**, $\partial c / \partial \rho_e \le 0$ and $\partial V / \partial \rho_e \ge 0$ hold everywhere! Therefore standard damped OC with move limit `m = 0.2`, damping `d = 0.5` (tightened to `0.35` for $\beta \ge 8$), and bisection on the Lagrange multiplier $\lambda$ to hit $V(\boldsymbol{\xi}(\boldsymbol{\rho}_{\text{new}})) = v_f$ is mathematically sound without requiring external NLopt/GCMMA dependencies.

---

## 3. Codebase Integration Audit & Cold-Import Invariants

### 3.1 Existing Pipeline Audit (Mesh-Only / Track C Readiness)

| Component | File | Current Behavior Without `model.step` | Stage 1 Required Action |
| :--- | :--- | :--- | :--- |
| **Mesh I/O & Slicing** | `src/harness/mesh/{__init__,io,threemf,slicing}.py` | PEP 562 lazy exports; strictly zero `OCP`/`build123d`/`PIL`. `threemf.py` handles `stl_to_3mf_model_xml` and `inject_bambu_3mf_metadata`. | Extract pure-NumPy GLB writer from `cad_lib/export.py` into `harness/mesh/glb.py` (re-exported in `cad_lib/export.py`), add `export_mesh_iteration_artifacts(...)` in `harness/mesh/export.py`. |
| **CAD Worker** | `src/harness/cad_subprocess_worker.py` | **GAP 1 (L255):** checks `if not (has_3mf and has_glb and has_step):` — fails when a mesh script intentionally omits `model.step`. **GAP 2 (L266–282):** only recognizes `hasattr(val, "wrapped")` (`bd.Shape`) and calls OCCT `export_iteration_artifacts`. | Accept pre-written mesh iterations when `has_3mf and has_glb and has_stl`. Detect `manifold3d.Manifold`, `trimesh.Trimesh`, or sequences thereof and route to `export_mesh_iteration_artifacts(...)` (emitting `step_sha256: null`). |
| **CAD AST Sandbox** | `src/harness/cad_sandbox.py` | `ALLOWED_HARNESS_CAD_SUBMODULES = {"cad_lib", "config", "contracts"}`; `ALLOWED_CAD_IMPORT_ROOTS` already includes `numpy`, `scipy`, `trimesh`, `manifold3d`, `shapely`. | Add `"mesh"` to `ALLOWED_HARNESS_CAD_SUBMODULES` so Track C scripts can import `harness.mesh` helpers (`export_mesh_iteration_artifacts`, `build_manifold_with_repair`, `load_mesh_cad_mm`). Keep `pyamg`/`mcubes` out of arbitrary CAD scripts (solver runs via dedicated `run_topology_optimization` worker). |
| **Tier 1 Geometry QA** | `src/harness/validators/geometry_qa.py`, `geometry_checks.py` | **Already compatible:** `step_path=None` yields `brep_valid=None`, runs full `lib3mf`/`manifold3d`/overhang/Z-slice/stability QA on `model.3mf`. | None required (verify via unit test on topopt output mesh). |
| **Tier 2 Slicer QA** | `src/harness/validators/slicer_qa.py` | **Already compatible:** slices `model.3mf` or `model.stl` directly (never `.step`). | None required. |
| **4-Sheet Render Pack** | `src/harness/render/render_pack.py` | **Already compatible:** `_resolve_iteration_model` picks `model.3mf` / `model.stl` / `preview.glb`. | None required. |
| **Review & Print Guards** | `src/harness/guards/{review_guard,_artifact_proofs}.py` | **Already compatible:** `verify_geometry_qa_artifact` only verifies `.step` when `step_path` or `step_sha256` is non-`None`. | None required. |
| **3D Studio State** | `src/harness/studio_state.py` | **Already compatible:** exposes `preview_glb_url`, `model_stl_url`, `model_3mf_url`, `renders[]` (including any PNG under `renders/` except `sheet4_footprint.png`, so `topopt_setup.png` renders automatically in the Studio gallery!). | None required. |
| **MCP Server** | `src/harness/mcp/{runtime,tools_cad_qa}.py`, `mcp_server.py` | `MODEL_VISIBLE_TOOL_NAMES` lists 14 tools; asserted exhaustively in `tests/test_mcp_protocol.py:54` & `tests/e2e_helpers.py:86`. `MAX_MODEL_TOOL_RESULT_BYTES = 950_000`. | Add `"run_topology_optimization"` to `MODEL_VISIBLE_TOOL_NAMES` (15 tools), register handler in `tools_topopt.py` wired into `create_mcp_server`, update `mcp_server.py` docstring. |
| **Instruction QA & Sync** | `src/harness/validators/instruction_qa.py`, `adapter_sync.py`, `AGENTS.md` | `AGENTS.md` is **55 lines** (budget `<= 100L`, `<= 24,000 B` — 45 lines headroom). `EXPECTED_SKILLS` is a hardcoded 6-tuple (`L66`). `SKILL.md` must be strictly `< 300L`, valid YAML frontmatter `name == dir`, zero orphan `references/`. `sync_adapters.py` dynamically mirrors `.agents/skills/**` → `.claude/skills/**` & `plugin/skills/**`. | Add `"topology-optimization"` to `EXPECTED_SKILLS`, add 1 routing row + tool name to `AGENTS.md`, run `make sync-adapters` (and `make install-plugin` if `~/.gemini/config/plugins/3d-harness` exists so `test_installed_antigravity_plugin_bundle_is_valid` stays green). |

### 3.2 Cold-Import Invariants (Empirically Verified Baseline)

Verified via fresh Python 3.12 subprocesses checking `sys.modules` against `("OCP", "build123d", "PIL", "pyamg", "mcubes", "scipy", "trimesh", "manifold3d")`:

- `harness.contracts` → `leaked: []`
- `harness.cad_lib.profiles` → `leaked: []`
- `harness.validators.instruction_qa` → `leaked: []`
- `harness.printer.telemetry` → `leaked: []`
- `harness.mesh` → `leaked: []`
- `harness.mesh.threemf` → `leaked: []`
- `harness.config` → `leaked: []`

**Mandatory Stage 1 Cold-Import Rules:**
1. `src/harness/topopt/__init__.py` MUST use PEP 562 lazy exports (`_LAZY_EXPORTS` + `__getattr__`), mirroring `harness.mesh` and `harness.cad_lib`.
2. `src/harness/topopt/spec.py` MUST depend **strictly** on stdlib + `pydantic` + `harness.config` + `harness.contracts` + `harness.cad_lib.profiles` (zero `numpy`, `scipy`, `pyamg`, `mcubes`, `trimesh`, `manifold3d`, `PIL`, `OCP`, `build123d`).
3. `src/harness/topopt/preview.py` imports `PIL` + `numpy` only; zero `pyamg`/`mcubes`/`scipy`/`OCP`/`build123d`.
4. `src/harness/topopt/solver.py` imports `numpy`/`scipy`/`pyamg` only; zero `mcubes`/`PIL`/`OCP`/`build123d`.
5. `src/harness/topopt/postprocess.py` imports `numpy`/`mcubes`/`trimesh`/`manifold3d`/`harness.mesh` only; zero `pyamg`/`OCP`/`build123d`.
6. `src/harness/mcp/tools_topopt.py` MUST NOT eagerly import `scipy`/`pyamg`/`mcubes` at module load; execute heavy solves inside a bounded subprocess (`python -B -m harness.topopt.worker`) so `harness-mcp` memory stays lean and timeouts kill cleanly.
7. Expand `tests/test_foundation_regressions.py::test_lazy_imports_avoid_occt_build123d_trimesh` to enforce zero leakage of `("OCP", "build123d", "PIL", "pyamg", "mcubes", "scipy")` across `harness.contracts`, `harness.cad_lib.profiles`, `harness.validators.instruction_qa`, `harness.printer.telemetry`, and `harness.topopt.spec`.

---

## 4. Concrete Module & API Contracts

### 4.1 `src/harness/mesh/export.py` (+ `src/harness/mesh/glb.py`)

Extract pure-NumPy glTF 2.0 binary serialization (`write_glb_from_cad_arrays`, `normalize_glb`, `read_glb_json`, `read_glb_extras`) from `src/harness/cad_lib/export.py` into `src/harness/mesh/glb.py` (re-exported verbatim in `cad_lib/export.py` for 100% backward compatibility). Define `export_mesh_iteration_artifacts(...)` in `src/harness/mesh/export.py` (lazily exported by `harness.mesh`):

```python
@dataclass(frozen=True)
class MeshExportResult:
    out_dir: Path
    stl_path: Path
    threemf_path: Path
    glb_path: Path
    stl_sha256: str
    threemf_sha256: str
    glb_sha256: str
    bbox_mm: tuple[float, float, float]
    solid_count: int
    triangle_count: int
    is_watertight: bool
    is_manifold: bool
    repairs_applied: list[str]
    glb_extras: GlbAssetExtras
    step_path: Path | None = None
    step_sha256: str | None = None

def export_mesh_iteration_artifacts(
    meshes: trimesh.Trimesh | manifold3d.Manifold | Sequence[trimesh.Trimesh | manifold3d.Manifold],
    out_dir: Path | str,
    material: str | MaterialId = MaterialId.PLA_BASIC,
    *,
    part_names: Sequence[str] | None = None,
    part_slots: Sequence[int] | None = None,
    part_materials: Sequence[str | MaterialId] | None = None,
    seat_on_bed: bool = True,
    center_xy: bool = False,
    source_format: str = "topopt_mesh",
    profile: CalibrationProfile | None = None,
) -> MeshExportResult: ...
```

**Contract:**
- Normalizes `manifold3d.Manifold` / `trimesh.Trimesh` inputs to Z-up mm, runs `build_manifold_with_repair`, shifts uniformly so global `Z_min = 0.0` (when `seat_on_bed=True`), validates all coordinates finite and non-empty.
- Writes binary `model.stl` (Z-up mm), multi-body `model.3mf` (via `lib3mf` or deterministic 3MF XML + `inject_bambu_3mf_metadata` for AMS slot assignments), and glTF 2.0 `preview.glb` (Y-up meters, per-part AMS slot `COLOR_0`, `GlbAssetExtras(brep_faces=[], source_format=source_format)`).
- Strictly **zero** `OCP` / `build123d` / `PIL` imports.

### 4.2 `src/harness/cad_subprocess_worker.py` Hybrid Mesh/Manifold Extension

- **Pre-exported mesh scripts:** treat `(has_3mf and has_glb and (has_step or has_stl))` as complete instead of requiring `model.step`.
- **Return/variable detection:** accept `build_part`/`build`/`create_part` return values or module-level `PART`/`RESULT`/`MODEL`/`part`/`result`/`model` matching either:
  - `build123d.Shape` (`hasattr(val, "wrapped")`) or sequence of `bd.Shape` → `export_iteration_artifacts(...)` (unchanged Track A path), OR
  - `manifold3d.Manifold`, `trimesh.Trimesh`, or non-empty sequence thereof → `export_mesh_iteration_artifacts(..., source_format="hybrid_mesh")` (emits `step_sha256: None` in JSON summary).
- Zero weakening of `sys.addaudithook` write-containment or `validate_cad_script_ast` rules.

### 4.3 `src/harness/topopt/` Package Contracts

| Module | Public API & Models | Responsibility & Invariants |
| :--- | :--- | :--- |
| **`spec.py`** | `MaterialElasticity`, `BoxRegion`, `CylinderRegion`, `RegionSpec`, `SupportBC`, `LoadCase`, `TopOptSpec`, `VoxelGrid`, `TopOptMetrics`, `TopOptReport`, `get_material_elasticity(material, profile)`, `compute_voxel_grid(spec, profile)` | Pure Pydantic v2 (`HarnessModel`, `extra="forbid"`). Validates `domain_mm <= BUILD_VOLUME_MM`, non-empty `supports` and `loads`, non-zero force vectors, `keep_in ∩ keep_out == ∅` check at voxelization, `volume_fraction ∈ (0.05, 0.85]`, `max_voxels <= 45_000`, and computes exact `dz = dx / tan(radians(overhang_angle_deg))` when overhang filter is active. Zero heavy imports. |
| **`preview.py`** | `render_topopt_setup_preview(spec: TopOptSpec, grid: VoxelGrid, out_path: Path, *, profile: CalibrationProfile | None = None) -> Path` | Fast (`< 150 ms`) `1600×1000` Pillow 4-panel sheet (Front XZ, Top XY, Right YZ, Iso wireframe + specs table) showing domain box, fixed supports (emerald), force arrows (red/amber with N labels), `keep_in` (cyan), `keep_out` (magenta), `+Z` build arrow, overhang cone (`45°` PLA / `40°` PETG-CF), and voxel budget. |
| **`solver.py`** | `orthotropic_constitutive_matrix(mat)`, `hex8_element_stiffness(dx, dy, dz, C)`, `build_cone_filter(grid, r_min_mm)`, `heaviside_project(rho_tilde, beta, eta=0.5)`, `langelaar_overhang_forward(xi_hat, ...)`, `langelaar_overhang_adjoint(df_dxi, cache)`, `PreindexedBSRAssembler`, `build_rigid_body_modes(grid)`, `SolverOutput`, `solve_topology_optimization(spec, profile=None)` | Strictly `float64` CPU. Multi-load-case SIMP + cKDTree physical-mm cone filter + Heaviside $\beta$-continuation + max-scaled 5-cross 3D Langelaar overhang filter + `(3,3)` BSR SA-AMG (6 RBM) PCG (`rtol=1e-6`, warm-started `x0=u_prev`) + damped OC update. Enforces exact symmetry planes (`symmetry_x`, `symmetry_y`), checks rigid-body constraint sufficiency before solving, and flags any unsupported `keep_in` voxel ($\xi < 0.5$). |
| **`postprocess.py`** | `extract_isosurface_mesh(xi, grid, iso_level=0.5)`, `taubin_smooth_pinned(mesh, ...)`, `hybrid_boolean_bridge(organic_mesh, keep_in_meshes=(), keep_out_meshes=(), seat_on_bed=True)`, `postprocess_topopt_result(solver_out, spec, out_dir, ...)` | Zero-pads `xi` by 1 voxel (`np.pad(..., 1, constant_values=0.0)`), runs `mcubes.marching_cubes(padded, iso_level)`, maps `(verts - 0.5) * (dx, dy, dz) + origin_mm` (verified exact `0.0..L` bounds, zero half-voxel shift), flips winding defensively if `tm.volume < 0`, prunes disconnected floating dust (`< 1%` volume not touching supports/`keep_in`), runs volume-preserving Taubin smoothing (`λ=0.5, μ=-0.53`, 6 iters) with bed-plane (`z <= 0.1*dz`) & `keep_in` vertices pinned, executes optional `manifold3d` hybrid booleans (`+ keep_in_meshes - keep_out_meshes`), trims cleanly at `Z = 0.0`, and delegates to `export_mesh_iteration_artifacts(..., source_format="topopt_mesh")`. |
| **`worker.py`** | `python -B -m harness.topopt.worker` | Isolated subprocess entrypoint reading `topopt-spec.json` and running `preview` or `solve + postprocess + export` cleanly with bounded memory and timeout isolation. |

### 4.4 `run_topology_optimization` MCP Tool Contract

Registered in `src/harness/mcp/tools_topopt.py` (added to `MODEL_VISIBLE_TOOL_NAMES` in `src/harness/mcp/runtime.py`):

```python
def tool_run_topology_optimization(
    project_id: str,
    spec: dict[str, Any],
    mode: Literal["preview", "solve"] = "preview",
    iteration: str | None = None,
    material: str | None = None,
    summary: str = "",
    timeout_s: int = 180,
) -> types.CallToolResult: ...
```

**Fail-Closed Lifecycle & Parity with `build_cad_iteration`:**
1. Resolve project strictly via `resolve_strict_project_dir`; validate `TopOptSpec.model_validate(spec)` **strictly BEFORE** calling `next_iteration()` (zero orphaned iterations on bad specs!).
2. Enforce `assert_path_unlocked(...)` on explicit `iteration` and every target file (`topopt-spec.json`, `topopt-report.json`, `model.stl`, `model.3mf`, `preview.glb`, `renders/topopt_setup.png`).
3. **`mode="preview"` (fast BC visual gate):** writes `topopt-spec.json` and `renders/topopt_setup.png` (`< 0.3 s`), returns setup summary + grid dimensions + estimated solve time so the user can approve supports/loads in `3D Studio` before running the solver.
4. **`mode="solve"`:** executes `python -B -m harness.topopt.worker` with clamped timeout (`10..300 s`); on failure or timeout, rolls back freshly allocated unlocked iterations via `_rollback_fresh_iteration(...)`. On success, persists `topopt-spec.json`, `topopt-report.json`, `renders/topopt_setup.png`, `model.stl`, `model.3mf`, `preview.glb`, `params.json`; updates `IterationRef.model_sha256` + `ProjectPhase.MODEL`; appends `LedgerEntry(event_type="topopt_solved", ...)`.
5. **Payload Cap Compliance:** Returns strictly scalar convergence metrics (initial/final compliance, achieved volume fraction, grayness index $M_{nd}$, iteration count, elapsed seconds, `keep_in` satisfaction, warnings) and relative artifact paths + SHA-256 digests (`< 10 KB`, far below `950 KB` cap; never returns dense voxel or triangle arrays).

### 4.5 `.agents/skills/topology-optimization/SKILL.md` Contract

- **Location:** `.agents/skills/topology-optimization/SKILL.md` (strictly `< 300` lines, target `~120–150` lines) + optional `.agents/skills/topology-optimization/references/topopt-formulation.md` (explicitly linked via `[topopt-formulation.md](./references/topopt-formulation.md)` so zero orphan references exist).
- **Frontmatter:** `name: topology-optimization` (kebab-case matching dir), concise `description` covering Track C structural optimization, load/support intake, P2S overhang-aware solver, and hybrid `build123d` + `manifold3d` mounting interfaces.
- **Workflow encoded:**
  1. **When to use (Track C optional sub-flow):** load-bearing brackets, cantilevered mounts, stiffness-to-weight arms — skip for simple boxes/clips (use Track A).
  2. **Jargon-free load & support grilling:** translate human loads into Newtons via everyday props (full 1 L bottle ≈ `10 N`, laptop ≈ `15–20 N`, DSLR ≈ `15 N`) with `2–3×` safety factor; confirm mounting bolt locations (`keep_in`) and tool/cable clearances (`keep_out`).
  3. **Mandatory Setup Preview Gate (`mode="preview"`):** generate `renders/topopt_setup.png` and open `3D Studio` (`open_studio`) for user confirmation of supports/loads before running `mode="solve"`.
  4. **Material & P2S Calibration Coupling:** PLA Basic (`45°` Langelaar overhang, `r_min >= 1.2 mm`, low emissions) vs PETG-CF (`40°` Langelaar overhang via `dz/dx = 1.1918`, higher XY stiffness / lower Z ratio `0.40`, mandatory `65 °C / 8–12 h` drying with PLA removed + window + HEPA, never fuse monolithically with PLA).
  5. **Hybrid Precision Finish & Mandatory 3-Tier QA:** union `build123d` functional interfaces (heat-set bosses, bolt countersinks, alignment pins) via `manifold3d`, then run full `run_geometry_qa` → `run_slicer_qa` → `generate_render_pack` → clean read-only `critic-reviewer` (`log_critic_review`).
- **Sync & Validation:** Add `"topology-optimization"` to `EXPECTED_SKILLS` in `src/harness/validators/instruction_qa.py`, add 1 routing row + `run_topology_optimization` mention in `AGENTS.md` (`55 → 56` lines, well within `<= 100L`), run `make sync-adapters`, and verify `make check` green.

---

## 5. Risks & Mitigations

| # | Risk | Impact | Concrete Mitigation |
| :--- | :--- | :--- | :--- |
| 1 | **Overhang angle convention sign flip for PETG-CF** (`tan(40°)` vs `cot(40°)`) | Produces `50°`-from-vertical overhangs instead of `40°`, failing Tier 1 `analyze_overhangs` for PETG-CF. | Freeze `dz = dx / math.tan(math.radians(overhang_angle_deg))` (`1.000` at `45°`, `1.1918` at `40°`) and add a unit test running real `run_geometry_qa` on a solved PETG-CF cantilever verifying `high_risk_area_mm2 == 0`. |
| 2 | **Unconstrained rigid-body modes / under-constrained supports** | Singular $K_{\text{bc}}$ causes SA-AMG / CG failure or `NaN` displacements. | Pre-solve DOF rank / support-span check (require ≥ 3 non-collinear fixed nodes or multi-axis fixed region); verify finite residual `rel_res < 1e-4` after every PCG solve and fail cleanly with actionable BC diagnostics. |
| 3 | **Underflow / overflow in Langelaar `smax` (`P = 40`)** | `0^(1/Q - 1)` `NaN`s on void layers or float64 underflow on tiny `1e-10` densities. | Use the verified **max-scaled `smax`** formulation (`s_max^(P/Q) * R^(1/Q)`) with `np.where(s_max > 0.0, ..., 0.0)` — finite-difference verified to `rel_err = 5.72e-10` including exact `0.0` and `1e-12` entries. |
| 4 | **Thin marching-cubes tendrils or bed-plane curl from smoothing** | Triggers Tier 1 `< 0.45 mm` thin-wall hard-fail, floating islands, or reduced PEI bed footprint (`< 400 mm²`). | Enforce cone radius `r_min_mm >= max(1.8 * dx, min_wall_target_mm)`, prune small disconnected speckles post-`mcubes`, use **volume-preserving Taubin smoothing** (not pure Laplacian) with `z <= 0.1 * dz` and `keep_in` vertices pinned, and clip cleanly at `Z = 0.0` in `manifold3d`. |
| 5 | **Cold-import / MCP memory regression** | Pulling `pyamg`/`scipy`/`mcubes` into lightweight CLI/QA modules or bloating `harness-mcp`. | PEP 562 lazy `harness.topopt`, pure-Pydantic `spec.py`, subprocess `harness.topopt.worker` for `run_topology_optimization`, and strict `sys.modules` regression tests in `test_foundation_regressions.py`. |
| 6 | **`PyMCubes==0.1.6` NumPy 2.5 `DeprecationWarning`** | Noisy test output or failure if `-W error` is enabled. | Documented & scoped: `mcubes.marching_cubes` works cleanly (`float64`, outward winding); filter only `DeprecationWarning` originating from `mcubes` if strict warning mode is ever introduced, and defensively check `tm.volume < 0` on winding. |
| 7 | **Desktop solve latency on oversized grids** | `> 60k` voxels could exceed interactive `180 s` timeout. | Default `target_voxels = 12_000` (`~15–30 s` solve), hard-cap `max_voxels = 45_000` in `TopOptSpec`, use pre-indexed BSR `bincount` assembly (`5.5×` faster) + warm-started CG (`x0 = u_prev`), and run cheap `mode="preview"` before `mode="solve"`. |
| 8 | **Adapter / plugin drift on 7th skill** | `instruction_qa` or `test_installed_antigravity_plugin_bundle_is_valid` fails if `.claude/`, `plugin/`, or `~/.gemini/config/plugins/3d-harness/` drift. | Update `EXPECTED_SKILLS` + `AGENTS.md` + `MODEL_VISIBLE_TOOL_NAMES` atomically in Stage 1, run `make sync-adapters`, `make install-plugin` (if host plugin dir exists), and full `make check`. |

---

## 6. Frozen Naming & Implementation Contract Alignment

To guarantee 1:1 alignment with the task specification:
- **Iteration artifacts written by `run_topology_optimization` into unlocked `iterations/vNNN/`:**
  - `topopt_spec.json`, `bc_preview.png` (and mirrored to `renders/bc_preview.png` for Studio gallery visibility), `density_field.npz`, `topopt_organic.stl`, `topopt_report.json`.
- **`TopOptSpec` fields (`extra="forbid"`):**
  - `domain_mm` / `origin_mm`, `voxel_size_mm` (with protective active-voxel cap), `material_id` (`pla_basic` / `petg_cf`, pulling `overhang_safe_deg` `45°`/`40°`, min rib thickness `>= 2.0 mm`, and FDM orthotropy $E_z / E_{xy}$), `volume_fraction` (`0.20–0.60`), `overhang_filter: bool = True`, `build_direction` (default `"+Z"`), named `fixed_regions`, `load_cases` (with auto-injected `±15%` secondary lateral/torsional perturbation load cases), `passive_solid` / `passive_void` regions, and strict 6-DOF rigid-body constraint rank validator.
- **Solver optimizations:**
  - FP64 CPU vectorized H8 SIMP + `pyamg` SA-AMG (`B` = 6 rigid-body modes), AMG hierarchy reuse across iterations (rebuild periodically or on stagnation), and adaptive PCG tolerance `1e-4 -> 1e-6`.
- **Hybrid mesh export:**
  - `export_mesh_iteration_artifacts(...)` writes Z-up mm `model.stl`, `model.3mf` (Bambu metadata), glTF 2.0 Y-up m `preview.glb`, and optional `non_design.step`.
