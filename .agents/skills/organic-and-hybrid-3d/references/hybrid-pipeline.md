# Hybrid `manifold3d` & Color-Split Pipeline Reference

## 1. EU-Compliant Track B Provider Matrix

| Stage | Approved Tool / Model | EU Status | Notes |
| :--- | :--- | :---: | :--- |
| 2D Concept + 4-View | `FLUX.2` / `FLUX Kontext` | Allowed | Neutral gray background, orthographic front/back/left/right |
| Image-to-3D Primary | `fal.ai` **Rodin v2.5** | Allowed | Clean sculpted silhouette, ~$0.10–$0.40/gen |
| Image-to-3D Open | `fal.ai` **TRELLIS.2** | Allowed (MIT) | Fast open-weights option |
| Optional Repair/Split | **Meshy API v2** | Allowed | Optional print-repair / auto-split |
| Tencent Hunyuan3D 2.0/2.1 | **PROHIBITED** | **FORBIDDEN** | Community License bans EU, UK, and South Korea |

## 2. Coordinate Normalization & Watertight Bridge

```python
import manifold3d
import numpy as np
import trimesh

# 1. Load organic mesh and transform Y-up (glTF/AI default) -> CAD Z-up mm
mesh = trimesh.load("raw_organic.glb", force="mesh")
# Rotate +90 deg around X: (x, y, z)_yup -> (x, -z, y)_zup
rot = trimesh.transformations.rotation_matrix(np.pi / 2.0, [1, 0, 0])
mesh.apply_transform(rot)

# 2. Scale to target height in mm and seat flat at Z_min = 0.0
bounds = mesh.bounds
scale = target_height_mm / max(bounds[1][2] - bounds[0][2], 1e-6)
mesh.apply_scale(scale)
mesh.apply_translation([
    -0.5 * (mesh.bounds[0][0] + mesh.bounds[1][0]),
    -0.5 * (mesh.bounds[0][1] + mesh.bounds[1][1]),
    -mesh.bounds[0][2],
])

# 3. Convert to manifold3d for guaranteed-watertight booleans with build123d parts
m_mesh = manifold3d.Mesh(
    vert_properties=np.asarray(mesh.vertices, dtype=np.float32),
    tri_verts=np.asarray(mesh.faces, dtype=np.uint32),
)
organic_solid = manifold3d.Manifold(m_mesh)
assert organic_solid.status() == manifold3d.Error.NoError
```

## 3. Keyed Color-Split Pin Recipe (AMS Flush Saver)

When splitting an organic/hybrid body across a plane `z = z_split` (or planar cut) to avoid `> 25%` AMS purge waste:

1. Trim upper and lower halves via `organic_solid.split_by_plane((0, 0, 1), z_split)`.
2. Choose 2 asymmetric alignment pin coordinates `(x1, y1)` and `(x2, y2)` inside thick core sections (`>= 3.0 mm` radial wall remaining around each `Ø4.0–6.0 mm` socket) so parts cannot be assembled backward.
3. Build `alignment_pin` and `alignment_socket` (`fit="snug"`, `0.18 mm` PLA / `0.20 mm` PETG-CF) via `harness.cad_lib.joints`, tessellate at `0.015 mm` deflection, and subtract sockets from both halves (with separate printed pins) or union pins onto one half and subtract sockets from the mating half in `manifold3d`.
4. Orient each split half flat on its cut face (`Z_min = 0.0`) so neither half needs underside supports.
5. Export multi-body `model.3mf` with per-part AMS slot assignments and `preview.glb` via `harness.cad_lib.export.write_glb_from_cad_arrays` / `normalize_glb`.
