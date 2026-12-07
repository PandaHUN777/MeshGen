# MeshGen Implementation Plan for Alfodr / Godot 4.x Readiness

**Target:** `Nyx-Nue/MeshGen` (`main`)
**Worker model:** `opencode-go/deepseek-v4.1-flash` (`acct2`, isolated worktrees)
**Audit reference:** [docs/ALFODR_GODOT_AUDIT.md](ALFODR_GODOT_AUDIT.md)

## Wave 1 — Foundations, Correctness & Offline Hygiene (4 Parallel Lanes)

| Lane | Owned Paths | Scope |
| --- | --- | --- |
| `w1-geom-fixes` | `meshcraft/prims.py`, `meshcraft/scenery.py`, `meshcraft/mesh.py`, `tests/test_geometry_fixes.py` | Fix `sphere()`/`lathe()` pole welding (0 degenerate/non-manifold), `tube()` zero-length segment NaNs, `Island.ground()` center fan winding, `water()` center fan, and `drop_where()`/`layer()` metadata preservation. |
| `w1-offline-pkg` | `meshcraft/viewer.py`, `pyproject.toml`, `tests/test_offline_viewer.py` | Remove `unpkg.com` CDN dependency in `viewer.py` (`offline=True` default using vendored Three.js r170 + inline orbit controller); add `package-data` in `pyproject.toml` for `meshcraft/web`. |
| `w1-cli-check-gates` | `meshcraft/__main__.py`, `meshcraft/check.py`, `tests/test_cli_and_checks.py` | Exit `1` on failed `EXPECT` checks; clean `sys.path` in `load()`; guard empty meshes & unknown `EXPECT` keys; add `ground_contact_ok`, `aspect_ratios`, `center_of_mass`, `symmetry_x_error` to `report()`. |
| `w1-workflow-snapshots` | `meshcraft/workflow.py`, `tests/test_workflow_snapshots.py` | Snapshot local imported modules under `target/sources/` with SHA-256 hashes in `revision.json["imported_sources"]`. |

## Wave 2 — Godot 4.x Export, Animation Tracks, UVs & VM Performance (3 Parallel Lanes)

| Lane | Owned Paths | Scope |
| --- | --- | --- |
| `w2-godot-export-anim` | `meshcraft/assets.py`, `meshcraft/__main__.py`, `tests/test_godot_export.py` | Add `translation` & `scale` animation tracks, `loop` -> `-loop` clip naming, and `--godot` export mode (180° Y rotation to `-Z` forward, `godot_vertex_color_use_as_albedo` extras, embedded `<name>-colonly` collision node). |
| `w2-uv-and-auto-assets` | `meshcraft/mesh.py`, `meshcraft/uv.py`, `meshcraft/auto_assets.py`, `tests/test_uv_and_auto_assets.py` | Add pure-NumPy `box_uv()` + `TEXCOORD_0` in `to_glb()`; add `auto_lod()` and `auto_collision_hull()` helpers. |
| `w2-vm-perf-guards` | `meshcraft/render.py`, `meshcraft/sdf.py`, `tests/test_perf_guards.py` | Remove `MC_DEBUG` print/dead code; add backface/sub-pixel culling & `fast=False` mode to `render()`/`sheet()`; add `max_cells=4_000_000` guard and clear `bounds_of()` error in `sdf.py`. |

## Verification Gates
- **Wave 1 (`b0f15b0`):** `python3 -m unittest discover -s tests -v` → **40 tests, OK**; `python3 -m meshcraft build examples/robot_arm/robot.py` → **OK**.
- **Wave 2 (`c51428e`):** `python3 -m unittest discover -s tests -v` → **83 tests, OK**; `godot --headless --path ... --import` on `--godot` exported `robot.glb` → **`[ DONE ] reimport` (0 import errors)**.

## Remaining Work (Wave 3+)

Tracked as GitHub issues on `Nyx-Nue/MeshGen` (and linked to Alfodr `ADV-09` / `ALFOD-308` in Plane):

1. **`examples/island/island.py` `EXPECT` width mismatch:** `EXPECT["width"]` is `(90, 160)` while the generated terrain is `960` m wide, causing `python -m meshcraft build examples/island/island.py` to exit `1` now that CLI checks fail-closed.
2. **Architecture watertightness (`meshcraft/arch.py`):** `house()`, `pagoda()`, and `wall()` emit decorative triangle soup with hundreds of open/non-manifold edges; needs manifold/watertight cleanup or explicit collision-proxy pairing for game use.
3. **Large-scene rasterizer & check scaling (`meshcraft/render.py`, `meshcraft/scenery.py`):** 922k-tri `island.py` takes ~15.7s to build, ~7.0s to check, ~16.8s for `component_report`, and ~13.8s for a single 105px render. Needs vectorization or resolution presets for large terrain.
4. **Skeletal rigging (`JOINTS_0`, `WEIGHTS_0`) & Godot runtime material verification:** Current exports support rigid pivot `rotation`/`translation`/`scale` tracks only (`meshcraft/assets.py`). Character deformation needs `Skeleton3D` skinning, and `godot --headless` runtime verification should confirm `StandardMaterial3D` vertex-color rendering in a live scene.
5. **Alfodr integration (`ADV-09` / `ALFOD-308`):** Wire an opt-in `godot4-assets` stack profile in Alfodr (keeping `godot-game.v1.json` and `archer3d` untouched) and bake `meshcraft` + `numpy` + `pillow` into the throwaway worker VM image only (never on the host).
