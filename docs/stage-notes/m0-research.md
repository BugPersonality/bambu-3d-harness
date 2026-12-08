# Stage M0 — Deep Stage Research & Engineering Decisions

> **Date:** 2026-12-09  
> **Host:** macOS 26.6.2, Apple M5 Pro (arm64), 24 GB unified RAM  
> **Tooling:** `uv 0.9.13`, local `cpython-3.12.12-macos-aarch64-none` (avoiding Homebrew Python `3.15.2`)

---

## 1. Live Package & Wheel Resolution (macOS `arm64` / `cp312`)

All dependencies resolved and installed cleanly via `uv sync --python 3.12` (99 packages, 100% prebuilt wheels, zero native C/C++ source builds):

| Package | Spec in `pyproject.toml` | Resolved (`uv.lock`) | Notes |
| :--- | :--- | :--- | :--- |
| Python | `>=3.12,<3.14` (`.python-version = 3.12`) | `3.12.12` | Managed by `uv` (`cpython-3.12.12-macos-aarch64-none`) |
| `build123d` | `>=0.14.0,<0.15.0` | `0.14.0` | Native arm64 via `cadquery-ocp-novtk` (no VTK bloat) |
| `cadquery-ocp-novtk` | *(transitive via build123d)* | `8.0.1.1.0` | Native C++ OpenCASCADE 8.0.1 arm64 wheel |
| `bd-warehouse` | `>=0.3.0,<0.4.0` | `0.3.0` | See §2 below (`0.4.0` downgrades `build123d` to `0.13.0`) |
| `numpy` | `>=2.0.0` | `2.5.5` | Direct numerical dependency for M1/M3 mesh & math ops |
| `trimesh` | `>=4.5.0` | `5.2.2` | GLB/STL/3MF mesh utilities |
| `manifold3d` | `>=3.0.0` | `3.5.5` | Watertight boolean & 2D Z-slice cross-sections |
| `shapely` | `>=2.0.0` | `2.2.0` | Morphological wall-thickness & support-hull analysis |
| `lib3mf` | `>=2.4.0` | `2.5.0` | Native 3MF read/write |
| `pillow` | `>=11.0.0` | `13.0.0` | 2D footprint maps & ortho dimension overlays |
| `pydantic` | `>=2.10.0,<3.0.0` | `2.14.4` | Strict v2 schemas (`pydantic-core==2.50.5`) |
| `mcp` | `>=1.20.0,<2.0.0` | `1.30.0` | See §3 below (pinned `<2` to keep `FastMCP`) |
| `paho-mqtt` | `>=2.1.0,<3.0.0` | `2.2.0` | P2S LAN-Only MQTT TLS `:8883` (`CallbackAPIVersion.VERSION2`) |
| `keyring` | `>=25.0.0` | `25.7.0` | macOS Keychain storage for P2S credentials |
| `starlette` / `uvicorn` | `>=0.45.0` / `>=0.34.0` | `1.10.0` / `0.56.0` | Loopback `127.0.0.1` asset server & MCP HTTP helpers |
| `pyyaml` | `>=6.0.0` | `6.0.4` | YAML frontmatter / config parsing |
| `httpx` | `>=0.28.0` | `0.29.0` | Async HTTP client & Starlette/MCP test helpers |
| `pytest` / `pytest-asyncio` | `>=8.3.0` / `>=0.25.0` | `9.2.0` / `1.5.0` | Unit, integration, and async MCP server tests |
| `ruff` / `mypy` | `>=0.11.0` / `>=1.15.0` | `0.17.6` / `2.4.1` | Linting + strict-ish typing (`pydantic.mypy` plugin) |
| `types-PyYAML` | `>=6.0.12` | `6.0.12.20261206` | Type stubs for `yaml` |

---

## 2. `bd-warehouse` Compatibility Decision

- **Live test finding:** `bd-warehouse==0.4.0` on PyPI explicitly constrains `build123d==0.13.0` (which also pulls in `sympy==1.14.0` and `scikit-learn==1.9.1`).
- Meanwhile, **`bd-warehouse==0.3.0`** declares `build123d>=0.11.1` and resolves cleanly alongside **`build123d==0.14.0`** + **`cadquery-ocp-novtk==8.0.1.1.0`** with zero extra heavy ML/CAS dependencies.
- **Verified live on `build123d==0.14.0`:**
  - `SocketHeadCapScrew(size="M3-0.5", length=10, fastener_type="iso4762", simple=True)` → `vol=116.27 mm³` in `0.03 s` (and threaded `simple=False` also passes).
  - `IsoThread(major_diameter=6, pitch=1.0, length=5, external=True, end_finishes=("fade", "fade"))` → `108` edges, zero warnings/errors.
- **Decision:** Include `bd-warehouse>=0.3.0,<0.4.0` with `build123d>=0.14.0,<0.15.0`. M1 can use `bd_warehouse` for standard fasteners/threads while keeping custom P2S heat-set inserts, joints, magnets, and fit-test coupons in `src/harness/cad_lib/`.

---

## 3. Critical `mcp` Python SDK Investigation (`1.30.0` vs `2.3.0`)

Live testing on PyPI revealed a major breaking release:

- **`mcp==2.3.0` (BREAKING):**
  - **Removed `mcp.server.fastmcp`** (`ModuleNotFoundError`: `FastMCP` renamed to `from mcp.server.mcpserver import MCPServer`).
  - Renamed wire-model attributes (`CallToolResult.structuredContent` → `structured_content`, `isError` → `is_error`, `Resource.mimeType` → `mime_type`).
  - Pulls in `httpx2`, `httpcore2`, `opentelemetry-api`, and removes `_mcp_server` internal attribute.
- **`mcp==1.30.0` (`mcp>=1.20.0,<2.0.0`) — CHOSEN:**
  - Exact API match for Antigravity's `mcp-app-development/SKILL.md` and Stage M3 (`from mcp.server.fastmcp import FastMCP`).
  - **Empirically verified wire JSON-RPC payloads (`tools/list`, `tools/call`, `resources/list`, `resources/read`):**
    1. `FastMCP.tool(name=..., title=..., meta=...)` emits `_meta` directly in `ListToolsResult`:
       - `meta={"ui": {"resourceUri": "ui://3d-harness/studio.html"}, "com.google.antigravity/ui": {"entrypoints": [{"type": "aux_pane", "title": "3D Studio"}, {"type": "global", "title": "3D Studio"}]}}`
       - `meta={"ui": {"visibility": ["app"]}}` (model-invisible app-only tools for `app_start_print` and `app_start_ams_drying`).
    2. `FastMCP.resource("ui://3d-harness/studio.html", name="3D Studio", mime_type="text/html;profile=mcp-app", meta={"ui": {"prefersBorder": False, "csp": {"connectDomains": [...], "resourceDomains": [...]}}})` emits **both** `mimeType: "text/html;profile=mcp-app"` AND `_meta.ui` on **both** `resources/list` AND `resources/read` (`TextResourceContents._meta`).
    3. Returning `mcp.types.CallToolResult(content=[TextContent(...)], structuredContent={...})` passes through verbatim on `tools/call` with both `content` and `structuredContent`. Returning a plain `dict` also automatically populates both JSON `content` and `structuredContent`.

### Verified Reference Pattern for Stage M3 (`mcp-render-worker`)
```python
from mcp import types
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("3d-harness")

@mcp.resource(
    "ui://3d-harness/studio.html",
    name="3D Studio",
    mime_type="text/html;profile=mcp-app",
    meta={"ui": {"prefersBorder": False, "csp": {"connectDomains": [origin], "resourceDomains": [origin]}}},
)
def studio_html() -> str: ...

@mcp.tool(
    name="open_studio",
    title="3D Studio",
    meta={
        "ui": {"resourceUri": "ui://3d-harness/studio.html"},
        "com.google.antigravity/ui": {
            "entrypoints": [
                {"type": "aux_pane", "title": "3D Studio"},
                {"type": "global", "title": "3D Studio"},
            ]
        },
    },
)
def open_studio(project: str | None = None) -> types.CallToolResult: ...

@mcp.tool(meta={"ui": {"visibility": ["app"]}})
def app_start_print(ticket_path: str, checklist_ack: dict[str, bool]) -> dict[str, object]: ...
```

---

## 4. Engineering Decisions Locked in M0

1. **Strict Cross-Stage Schemas (`src/harness/contracts.py`):**
   - Base `HarnessModel` enforces `ConfigDict(extra="forbid", populate_by_name=True)` so typos or field-name drift between parallel workers (M1/M2/M3/M4) fail immediately at validation time.
   - SHA-256 fields (`Sha256Hex`) enforce 64-char hex and normalize to lowercase to prevent false mismatches in `review_guard.py` and `print_guard.py`.
   - Model-level safety invariants enforced directly in Pydantic:
     - `SlicerQAReport`: forbids `ok=True` when `status in {"slicer_unavailable", "fail"}` or `has_floating_region_warning=True`.
     - `GeometryQAReport`: forbids `ok=True` when `status == "fail"`, `mixed_incompatible_materials=True`, or `exceeds_build_volume=True`.
     - `StagedAmsDryTicket`: forbids `temp_c > 48.0` unless `requires_pla_removal=True`.
     - `ClearanceProfile`: enforces `press_mm <= snug_mm <= sliding_mm`.
2. **Scoped `.gitignore`:**
   - Binary CAD/mesh/image ignores (`*.step`, `*.stl`, `*.3mf`, `*.glb`, `*.gcode`, `renders/*.png`, `interventions/*.png`, `postmortem/*.jpg`) are scoped strictly under `projects/**/` so `workshop/p2s_base_template.3mf` and `tests/fixtures/slicer/*.gcode.3mf` remain tracked in Git.
3. **Conditional `Makefile` Gates:**
   - `make check` runs `lint`, `typecheck`, `test`, plus conditional `check-instructions` (activates automatically when Stage M4 adds `src/harness/validators/instruction_qa.py`) and `studio-build` (activates automatically when Stage M3 adds `studio/package.json`).
4. **Static Typing Hygiene:**
   - `mypy` runs with `pydantic.mypy`, `disallow_untyped_defs = true`, `no_implicit_optional = true`, `warn_return_any = true`, while `[[tool.mypy.overrides]]` silences `ignore_missing_imports` solely for untyped 3D/hardware libraries (`OCP`, `build123d`, `bd_warehouse`, `trimesh`, `manifold3d`, `shapely`, `lib3mf`, `paho`, `keyring`, `PIL`, `scipy`).
