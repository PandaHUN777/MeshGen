"""python -m meshcraft build <model.py> [--out DIR]

A model file defines `build() -> Mesh` and may define:
  TITLE   = "Cultivator · iteration 3"
  EXPECT  = {"height": (1.7, 1.85)}      # checked by meshcraft.check
  RULER   = 0.235                         # tick unit on the sheet (e.g. head height)
  NOTES   = ["what changed", ...]         # printed under the sheet
  extra_checks(mesh) -> dict              # model-specific checks (layers, clearances)

Writes <name>.glb/.obj/.stl, <name>.html (viewer), <name>.png (sheet),
<name>.json (checks). The agent looks at the PNG and JSON, then edits.

Pass --godot to export for Godot 4.x: geometry is rotated so the model faces
-Z like Godot cameras, materials use vertex colors as albedo, and a
<name>-colonly collision node is embedded in the GLB.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

from . import check, html, sheet
from .quality import component_report


def load(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    parent = str(path.parent)
    inserted = parent not in sys.path
    if inserted:
        sys.path.insert(0, parent)  # model files import their sibling iterations
    try:
        spec.loader.exec_module(mod)
    finally:
        if inserted:
            try:
                sys.path.remove(parent)
            except ValueError:  # already removed by the model itself
                pass
    return mod


def build(path: Path, out: Path, formats=("glb", "obj", "stl"), *, godot=False):
    mod = load(path)
    t = time.time()
    m = mod.build()
    m.name = m.name or path.stem
    secs = time.time() - t
    out.mkdir(parents=True, exist_ok=True)
    name = path.stem
    materials, rig = getattr(mod, "MATERIALS", None), getattr(mod, "RIG", None)
    collision = mod.build_collision() if hasattr(mod, "build_collision") else None
    glb = None
    if godot or materials or rig:
        from .assets import enrich_glb
        glb = enrich_glb(m, materials, rig, godot=godot,
                         collision=collision if godot else None)
    for f in formats:
        if f == "glb" and glb is not None:
            (out / f"{name}.glb").write_bytes(glb)
        else:
            m.export(out / f"{name}.{f}")
    title = getattr(mod, "TITLE", name)
    html(m, out / f"{name}.html", title, glb=glb)
    sheet(m, title=title, notes=getattr(mod, "NOTES", ()), ruler=getattr(mod, "RULER", None),
          style=getattr(mod, "STYLE", "studio"),
          **({"views": mod.VIEWS} if hasattr(mod, "VIEWS") else {})).save(out / f"{name}.png")
    rep = check.report(m, getattr(mod, "EXPECT", None))
    if hasattr(mod, "extra_checks"):  # e.g. clothing penetration per layer
        rep["extra"] = mod.extra_checks(m)
    rep["quality"] = component_report(m)
    for part, info in rep["quality"]["components"].items():
        if materials and part in materials:
            info["material"] = materials[part]
        if rig:
            if part in rig.get("joints", {}):
                info["joint"] = rig["joints"][part]
            tracks = [{"clip": clip["name"], "track": track}
                      for clip in rig.get("animations", []) for track in clip["tracks"]
                      if track["part"] == part]
            if tracks:
                info["animation_tracks"] = tracks
    rep["asset_exports"] = {}
    if hasattr(mod, "build_lods"):
        for level, lod in mod.build_lods().items():
            level = str(level)
            if not level.isascii() or not level.isdigit():
                raise ValueError("LOD level must be numeric")
            filename = f"{name}_lod{level}.glb"
            lod.export(out / filename)
            rep["asset_exports"]["lod" + level] = {"file": filename, "triangles": len(lod.f)}
    if collision is not None:
        filename = f"{name}_collision.glb"
        collision.export(out / filename)
        rep["asset_exports"]["collision"] = {"file": filename, "triangles": len(collision.f)}
    rep["build_seconds"] = round(secs, 2)
    (out / f"{name}.json").write_text(json.dumps(rep, indent=2))
    return m, rep


def main(argv=None):
    ap = argparse.ArgumentParser(prog="meshcraft")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="build a model file and write renders + exports")
    b.add_argument("model", nargs="+", type=Path)
    b.add_argument("--out", type=Path, default=None)
    b.add_argument("--godot", action="store_true",
                   help="export for Godot 4.x: -Z forward, vertex-color albedo, "
                        "-colonly collision node")
    a = ap.parse_args(argv)
    failed = False
    for p in a.model:
        out = a.out or p.parent / "out"
        _, rep = build(p, out, godot=a.godot)
        ok = all(c["ok"] for c in rep["checks"].values())
        failed = failed or not ok
        print(f"{p.name}: {rep['triangles']:,} tris, {rep['size_m']}, parts={rep['parts']}, "
              f"open_edges={rep['open_edges']}, checks={'OK' if ok else 'FAIL'} -> {out}")
        for k, v in rep.get("extra", {}).items():
            print(f"  {k}: {v}")
        for k, c in rep["checks"].items():
            if not c["ok"]:
                print(f"  FAIL {k}: {c['value']} not in {c['range']}")
    if failed:  # `not ok`: let CI and shells see a failed expectation
        sys.exit(1)


if __name__ == "__main__":
    main()
