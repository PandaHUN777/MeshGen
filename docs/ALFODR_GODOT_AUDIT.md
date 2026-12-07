# Upstream Evaluation: Nyx-Nue/MeshGen (GeoMeshy) for Alfodr 3D & Godot Workflows

**Date:** 2026-12-07
**Status:** Inspiration & feasibility evaluation (NO CODING; no repository code or runtime changes)
**Subject:** `https://github.com/Nyx-Nue/MeshGen` @ `7934ab706d1f6f9fbc1740a15ad37545ab9567af` (fork of `LucasLuchetta/GeoMeshy`, package `meshcraft`)
**Cross-reference:** Alfodr `feat/boot00-foundation` (`docs/VISION_LOOP_PLAN.md`, `docs/benchmarks/ARCHER_RUN1_REPORT.md`, `projects/archer3d/`, `docs/agent-roles/packs/godot-game.v1.json`, `docs/BACKLOG_ICEBOX.md`)

---

## 1. Executive Summary & Fit Verdicts

| Question | Verdict | Summary |
| --- | --- | --- |
| **Replaces Blender for 3D games?** | **Yellow (Partial)** | Strong for stylized, static, vertex-colored low-poly props and terrain; does **not** replace Blender for UVs/textures, skeletal rigging, character animation, or shaders. |
| **Replaces Blender for animations?** | **Red (Rigid pivots only)** | Exports only rigid `rotation` tracks on `_pivot` wrapper nodes (`meshcraft/assets.py:121-150`, `:145-146`). No `Skeleton3D`, skinning, IK, blendshapes, or translation/scale tracks. |
| **Boosts Alfodr on `archer3d` V2-Core?** | **No (Ineligible & Net Negative)** | `REQUIREMENTS.md:13-15` forbids imported models/assets; V2-Core geometry is trivial (bow, target cylinder, arrow); Run 1 bottlenecks were planning tokens (25%) and serial DAGs, not mesh authoring. |
| **Boosts Alfodr on general Godot 3D?** | **Yes, conditionally** | Real value for asset-bearing stylized 3D games/prototypes behind an opt-in `godot4-assets` stack profile (`ADV-09`), generated in worker VMs and verified offline in `-nic none` check VMs. |
| **Safe on Alfodr host?** | **No (Worker VM only)** | Executes agent-authored Python with full user privileges (`meshcraft/__main__.py:26-31`, `meshcraft/workflow.py:105-107`). Must never run on the trusted host. |

---

## 2. Repository Provenance, Architecture & Security Boundary

- **Provenance & License:** MIT-licensed (`LICENSE:1-3`, `pyproject.toml:6`), forked from `LucasLuchetta/GeoMeshy`. Note naming drift across docs/UI (`GeoMeshy`, `Geoforge`/`GeoForge`, `MeshCraft`, `meshcraft`) and no separate `NOTICE`/`AUTHORS` file.
- **Runtime Stack:** Pure-Python CPU stack (`numpy>=1.24`, `pillow>=10`, optional `mcp>=1.2,<2`, Python `>=3.10`, `pyproject.toml:7-11`), ~3,070 lines across 19 modules in `meshcraft/`.
- **Offline Caveat:** Geometry generation (`meshcraft/mesh.py`, `meshcraft/sdf.py`, `meshcraft/render.py`) and headless Three.js beauty rendering (`meshcraft/web/beauty.html:4` using vendored Three.js r170) are offline, but the orbit viewer (`meshcraft/viewer.py:18`) pulls `three@0.170.0` from `https://unpkg.com` (contradicting `README.md:25`, acknowledged in `meshcraft/studio.py:37` and `docs/agent-pipeline.md:82`).
- **Execution Security Boundary:** `python -m meshcraft build` (`meshcraft/__main__.py:26-31`) and `Run.candidate` (`meshcraft/workflow.py:105-107`) execute arbitrary Python model files with user permissions. `meshcraft/mcp_server.py:1-5` explicitly warns `--allow-build` is **not a sandbox**. In Alfodr, where the host holds provider keys and commits patches (`docs/VISION_LOOP_PLAN.md:30-41`), MeshGen **must** be restricted to throwaway worker VMs, with only the resulting `.glb` crossing into `-nic none` check VMs.

---

## 3. Implemented vs. Roadmap-Only Capabilities

| Capability | Status | Evidence |
| --- | --- | --- |
| Primitives (`box`, `lathe`, `cylinder`, `cone`, `sphere`, `torus`, `tube`) | **Implemented** | `meshcraft/prims.py:12-109` |
| SDF modeling + surface-nets meshing (not marching cubes) | **Implemented** | `meshcraft/sdf.py:26-130`, `:190-259` |
| Scenery & East-Asian architecture kit | **Implemented** | `meshcraft/scenery.py:76-380`, `meshcraft/arch.py:150-627` |
| Deterministic seeded RNG & noise | **Implemented** | `meshcraft/noise.py:1-47` |
| Geometry checks & component regression gates | **Implemented** | `meshcraft/check.py:9-70`, `meshcraft/quality.py:33-133` |
| Persistent plan & candidate/accept/reject workflow | **Implemented** | `meshcraft/plan.py:7-66`, `meshcraft/workflow.py:41-164` |
| PBR GLB factors (scalar per-part only) | **Partial** | `meshcraft/assets.py:53-68` |
| Rigid pivot hierarchy & rotation-only animation | **Partial** | `meshcraft/assets.py:73-107`, `:121-150` (`path: "rotation"`) |
| Authored LOD & collision GLBs (separate files) | **Partial** | `meshcraft/__main__.py:72-85` |
| UVs, textures, normal maps, tangents | **Roadmap-only** | `meshcraft/mesh.py:251-252` (no `TEXCOORD_0`), `ROADMAP.md:10` |
| Skeletal rigging, skinning, IK, blendshapes | **Roadmap-only** | `docs/agent-pipeline.md:57-58`, `ROADMAP.md:10` |
| Automatic LODs, physics sim, engine validation | **Roadmap-only** | `ROADMAP.md:10`, `docs/agent-pipeline.md:81` |

---

## 4. Blender Replacement Matrix

| Domain | Rating | Technical Reason |
| --- | --- | --- |
| **Terrain (stylized)** | **Green** | Seeded heightfield islands, cliffs, water, biome dioramas (`meshcraft/scenery.py:217-380`, `examples/diorama/diorama.py`). No erosion/splat maps, and large scenes (922k tris) are slow to render/check. |
| **Props** | **Yellow** | **Green** for vertex-colored low-poly props; **Red** if UVs, textures, or normal maps are required (`meshcraft/mesh.py:251-258`, `ROADMAP.md:10`). |
| **Architecture** | **Yellow** | Rich East-Asian kit (`meshcraft/arch.py`), but outputs non-watertight triangle soup (e.g., `arch.house(1)` measured 574 open / 82 non-manifold edges) with no UVs. |
| **Games (overall)** | **Yellow** | Good GLB node/PBR/pivot packaging (`meshcraft/__main__.py:42-85`), but lacks UVs, skinning, auto-LODs, and Godot/engine validation. |
| **Characters** | **Red** | Static part assemblies only (`examples/paladin/paladin.py:60-61`); no retopology, skeleton, weights, IK, or blendshapes (`docs/agent-pipeline.md:58`). |
| **Animations** | **Red** | Rigid node `rotation` tracks only (`meshcraft/assets.py:145-146`); no translation/scale, bones, or NLA. |
| **VFX / Shaders** | **Red** | No shader graph, particles, or volumetrics; fixed CPU/Three.js shading only (`meshcraft/render.py:77-151`, `meshcraft/web/beauty.html:42-43`). |

---

## 5. Godot 4.x & Alfodr Performance Analysis

### 5.1 Why It Does NOT Boost `archer3d` V2-Core
1. **Hard constraint violation:** `projects/archer3d/REQUIREMENTS.md:13-15` and `GOAL.txt:11-15` ban imported models/external assets ("Geometry and materials are generated in script/scene files").
2. **Negligible geometry surface:** V2-Core only needs a procedural bow, a target cylinder with rings, and an arrow (`REQUIREMENTS.md:27-40`).
3. **Wrong lever for Run 1 bottlenecks:** In `ARCHER_RUN1_REPORT.md:86-102`, C2's 2× token/time overhead came from planning (567 s / 40% wall, 715k / 25% tokens), a nearly serial DAG (105 s overlap), and per-worker context re-reading—not 3D geometry. Note: V2-Advanced (`REQUIREMENTS.md:49-50`) also adds simulation/gameplay, not imported 3D assets.

### 5.2 Where It Boosts General Godot 3D Tasks
- **Zero-GPU / Zero-Blender VM fit:** Runs pure CPU in Alfodr's 4 GiB / 2 vCPU QEMU worker VMs (`ARCHER_RUN1_REPORT.md:76`). Measured SDF build at `res=0.006` (82,420 tris + 4-view sheet) took 9.3 s and 312 MB peak RSS (`res=0.004` hit 863 MB).
- **Offline `-nic none` check VMs:** Because the `.glb` is a committed artifact, check VMs (`ARCHER_RUN1_REPORT.md:61`, `:76`) only need Godot—no Python/NumPy/Pillow required.
- **Deterministic builds:** Two independent processes produced identical GLB SHA-256 hashes and component reports (`meshcraft/noise.py:1-47`, `meshcraft/quality.py:21-30`).

### 5.3 Godot 4.x Compatibility Friction
- **Coordinate mismatch:** MeshGen models face `+Z` (`SKILL.md:60`, `meshcraft/mesh.py:1-3`), whereas Godot cameras/forward face `-Z` (`REQUIREMENTS.md:81`, `:335-338`). Assets imported at identity face the camera.
- **Vertex colors:** MeshGen writes `COLOR_0` with no textures (`meshcraft/mesh.py:239`, `:251-258`). Its Three.js viewer forces `vertexColors=true` (`meshcraft/viewer.py:36`); Godot requires `vertex_color_use_as_albedo` on `StandardMaterial3D` (unverified in headless import).
- **Collision & LODs:** MeshGen writes separate `{name}_collision.glb` / `{name}_lodN.glb` files (`meshcraft/__main__.py:72-85`), not Godot's `-col` / `-colonly` / `-convcol` node suffixes.
- **Headless `--import`:** Imported GLBs generate `.godot/` and `.import` artifacts that must stay `.gitignore`d (`ARCHER_RUN1_REPORT.md:126`).

### 5.4 Critical Vision-Loop Constraint
MeshGen's workflow is explicitly visual: Step 1 is "**Read** the last `.png` with your image tool" (`SKILL.md:39`, `METHOD.md:3-5`). When routed to a text-only model (like `deepseek-v4.1-flash` in Archer Run 1), the loop degrades to numeric `MEASURE` checks (`meshcraft/check.py`, `meshcraft/quality.py`). Just as Archer Run 1's F8 showed passing physics checks can still ship broken gameplay (`ARCHER_RUN1_REPORT.md:131-144`), passing geometry gates (`SKILL.md:81`, `:87`, `meshcraft/quality.py:3-4`) do not guarantee usable art. Using MeshGen for visual assets requires either a vision-capable reviewer step or scoping the task to budget-correct/placeholder geometry.

### 5.5 Borrowable Inspiration Patterns (Non-3D)
1. **Component-scoped regression gates (`meshcraft/quality.py:65-108`):** Fail closed on `unexpected_removal`, `outside_edit_scope`, and `unexpected_addition` via `--allow-change` flags.
2. **Candidate/accept/reject state with mandatory evidence (`meshcraft/workflow.py:85-164`):** Refuse acceptance if gates failed or if the review evidence string is empty.
3. **Plan completeness gate (`meshcraft/plan.py:40-66`):** Refuse `finish` until every planned component exists within budget.

---

## 6. Concrete Gaps, Risks & Advisory Next Steps

- **Measured code/tooling sharp edges:**
  - `python -m meshcraft build` exits `0` even when `EXPECT` checks fail (`meshcraft/__main__.py:106-112`).
  - Large scenes scale poorly in the Python CPU rasterizer: 922k-tri `island.py` took 15.7 s to build, 7.0 s to check, 16.8 s for `component_report`, and 13.8 s for a single 105 px render (`meshcraft/render.py:36-65`, `:159-187`).
  - `prims.sphere()` emits 48 degenerate tris / 50 non-manifold edges (`meshcraft/prims.py:60-62`); `scenery.py:298` has 40 inverted center faces on island ground; `prims.tube()` produces NaNs on zero-length segments (`meshcraft/prims.py:85-94`).
- **Advisory integration path (no coding in this evaluation):**
  - Do **not** modify `godot-game.v1.json` (which forbids binary blobs at `:107, :116`).
  - If pursued later under `ADV-09` (`docs/BACKLOG_ICEBOX.md:248`), place it in an opt-in `godot4-assets` stack profile (`docs/VISION_LOOP_PLAN.md:72-88`) with `meshcraft`+`numpy`+`pillow` (~42 MB) baked into the worker VM image only.
  - Run a 1-asset `godot --headless --import` spike first to verify default vertex-color rendering, `-Z` rotation, and `.import` hygiene.

---

## 7. Audit Provenance & Worker Yield Ledger

| Lane | Model | Role | Duration | Exit | Output |
| --- | --- | --- | --- | --- | --- |
| `subq-audit` | `opencode/subq-savant-1.4-free` | Read-only repo audit | 1113 s | `0` (`AUDIT_RESULT: DONE`) | `/tmp/opencode/meshgen-eval/subq_audit.md` (225 lines) |
| `ds-godot-fit` | `opencode-go/deepseek-v4.1-flash` | Read-only Godot fit research | 522 s | `0` (`RESEARCH_RESULT: DONE`) | `/tmp/opencode/meshgen-eval/ds_godot_fit.md` (537 lines) |
