import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from meshcraft.__main__ import main
from meshcraft.assets import COMPONENTS, accessor_values, enrich_glb, flip_y, unpack_glb
from meshcraft.prims import box


MODEL = '''from meshcraft.prims import box

MATERIALS = {"body": {"metallic": 0.2, "roughness": 0.6}}

RIG = {"joints": {"body": {"pivot": [0, 0, 0]}},
       "animations": [{"name": "sway", "loop": True, "tracks": [
           {"part": "body", "axis": [1, 0, 0], "keys": [[0, 0], [1, 30]]}]}]}


def build():
    return box(0.4, 0.4, 0.6).move(z=0.5).named("body")


def build_collision():
    return box(0.4, 0.4, 0.6).move(z=0.5).named("collision")
'''


def run_main(argv):
    """Run `meshcraft build ...` and return its exit code (0 on normal return)."""
    try:
        main(["build", *argv])
    except SystemExit as exc:
        return int(exc.code or 0)
    return 0


def mesh_positions(doc, buf, name):
    """World-space POSITION values of the GLB mesh called `name`."""
    chunks = [accessor_values(doc, buf, primitive["attributes"]["POSITION"])
              for definition in doc["meshes"] if definition.get("name") == name
              for primitive in definition["primitives"]]
    if not chunks:
        raise AssertionError("no GLB mesh named " + name)
    return np.vstack(chunks)


def animation_channels(doc, buf):
    """[(clip name, path, input values, output values)] for every channel."""
    found = []
    for animation in doc.get("animations", []):
        for channel in animation["channels"]:
            sampler = animation["samplers"][channel["sampler"]]
            found.append((animation["name"], channel["target"]["path"],
                          accessor_values(doc, buf, sampler["input"]),
                          accessor_values(doc, buf, sampler["output"])))
    return found


def world_positions(doc, buf):
    """Every scene vertex in world space, accumulating node translations."""
    out = []

    def walk(index, offset):
        node = doc["nodes"][index]
        offset = offset + np.asarray(node.get("translation", [0, 0, 0]), float)
        if "mesh" in node:
            for primitive in doc["meshes"][node["mesh"]]["primitives"]:
                out.append(accessor_values(doc, buf, primitive["attributes"]["POSITION"]) + offset)
        for child in node.get("children", []):
            walk(child, offset)

    for root in doc["scenes"][0]["nodes"]:
        walk(root, np.zeros(3))
    return np.vstack(out)


def single_clip_rig(path, keys, *, loop=False, pivot=(0, 0, 0)):
    track = {"part": "arm", "path": path, "keys": keys}
    if path == "rotation":
        track["axis"] = [0, 0, 1]
    return {"joints": {"arm": {"pivot": list(pivot)}},
            "animations": [{"name": "clip", "loop": loop, "tracks": [track]}]}


class GodotExportTests(unittest.TestCase):
    def build_godot(self, folder):
        model = folder / "model.py"
        model.write_text(MODEL, encoding="utf-8")
        out = folder / "out"
        self.assertEqual(run_main([str(model), "--out", str(out), "--godot"]), 0)
        return unpack_glb((out / "model.glb").read_bytes())

    def test_godot_rotates_geometry_tags_materials_embeds_collision_and_loops(self):
        with tempfile.TemporaryDirectory() as folder:
            doc, buf = self.build_godot(Path(folder))

            # +Z geometry (z in [0.2, 0.8]) now faces Godot's -Z.
            body = mesh_positions(doc, buf, "body")
            self.assertAlmostEqual(body[:, 2].max(), -0.2, places=5)
            self.assertAlmostEqual(body[:, 2].min(), -0.8, places=5)
            self.assertAlmostEqual(body[:, 0].min(), -0.2, places=5)
            self.assertAlmostEqual(body[:, 0].max(), 0.2, places=5)

            # The embedded collision hull is rotated with the model, not left behind.
            names = [node["name"] for node in doc["nodes"]]
            self.assertIn("body-colonly", names)
            collision = doc["nodes"][names.index("body-colonly")]
            self.assertIn(names.index("body-colonly"), doc["scenes"][0]["nodes"])
            self.assertIn(collision["mesh"], range(len(doc["meshes"])))
            hull = mesh_positions(doc, buf, "body-colonly")
            self.assertAlmostEqual(hull[:, 2].min(), -0.8, places=5)
            self.assertAlmostEqual(hull[:, 2].max(), -0.2, places=5)

            # Every PBR material tells Godot to read COLOR_0 as albedo.
            pbr = [m for m in doc["materials"] if "pbrMetallicRoughness" in m]
            self.assertTrue(pbr)
            for material in pbr:
                self.assertTrue(material["extras"]["godot_vertex_color_use_as_albedo"])

            # A looping clip is renamed so Godot's importer enables looping.
            self.assertEqual(doc["animations"][0]["name"], "sway-loop")
            channels = animation_channels(doc, buf)
            self.assertEqual([(name, path) for name, path, _, _ in channels],
                             [("sway-loop", "rotation")])
            # axis [1, 0, 0] rotates to [-1, 0, 0]; sin(15 deg) for the 30 deg key
            quat = channels[0][3][-1]
            self.assertAlmostEqual(quat[0], -math.sin(math.radians(15)), places=5)
            self.assertAlmostEqual(quat[3], math.cos(math.radians(15)), places=5)

    def test_every_accessor_stays_inside_the_binary_chunk(self):
        with tempfile.TemporaryDirectory() as folder:
            doc, buf = self.build_godot(Path(folder))
            self.assertEqual(doc["buffers"][0]["byteLength"], len(buf))
            for accessor in doc["accessors"]:
                view = doc["bufferViews"][accessor["bufferView"]]
                need = accessor["count"] * COMPONENTS[accessor["type"]] * 4
                self.assertGreaterEqual(view["byteLength"], need)
                self.assertLessEqual(view["byteOffset"] + view["byteLength"], len(buf))

    def test_translation_and_scale_tracks_export_vec3(self):
        mesh = box(0.2, 0.2, 0.2).named("arm") + box(0.4, 0.1, 0.4).move(x=1).named("base")
        rig = {"joints": {"arm": {"parent": "base", "pivot": [0.1, 0, 0]},
                          "base": {"pivot": [1, 0, 0]}},
               "animations": [{"name": "poke", "tracks": [
                   {"part": "arm", "path": "translation",
                    "keys": [[0, 0, 0, 0], [0.5, 0.1, 0.2, 0.3], [1, 0, 0, 0]]},
                   {"part": "base", "path": "scale",
                    "keys": [[0, 1, 1, 1], [1, 0.5, 1.5, 0.5]]}]}]}
        doc, buf = unpack_glb(enrich_glb(mesh, rig=rig))
        channels = animation_channels(doc, buf)
        self.assertEqual(sorted(path for _, path, _, _ in channels), ["scale", "translation"])
        for name, path, times, values in channels:
            self.assertEqual(name, "poke")
            self.assertEqual(times.shape, (3 if path == "translation" else 2, 1))
            self.assertEqual(values.shape, (times.shape[0], 3))  # VEC3, not quaternions
            self.assertTrue(np.isfinite(values).all())
        translation = next(v for _, path, _, v in channels if path == "translation")
        np.testing.assert_allclose(translation, [[0, 0, 0], [0.1, 0.2, 0.3], [0, 0, 0]], atol=1e-6)
        scale = next(v for _, path, _, v in channels if path == "scale")
        np.testing.assert_allclose(scale, [[1, 1, 1], [0.5, 1.5, 0.5]], atol=1e-6)

    def test_translation_output_accessor_is_a_valid_vec3(self):
        doc, buf = unpack_glb(enrich_glb(
            box().named("arm"), rig=single_clip_rig("translation", [[0, 0, 0, 0], [1, 0, 1, 0]])))
        animation = doc["animations"][0]
        sampler = animation["samplers"][animation["channels"][0]["sampler"]]
        output = doc["accessors"][sampler["output"]]
        self.assertEqual((output["type"], output["componentType"], output["count"]),
                         ("VEC3", 5126, 2))
        view = doc["bufferViews"][output["bufferView"]]
        self.assertEqual(view["byteLength"], 2 * 3 * 4)
        self.assertLessEqual(view["byteOffset"] + view["byteLength"],
                             doc["buffers"][0]["byteLength"])

    def test_godot_flips_translation_but_not_scale(self):
        doc, buf = unpack_glb(enrich_glb(
            box().named("arm"), rig=single_clip_rig("translation", [[0, 0, 0, 0], [1, 1, 2, 3]]),
            godot=True))
        np.testing.assert_allclose(animation_channels(doc, buf)[0][3],
                                   [[0, 0, 0], [-1, 2, -3]], atol=1e-6)

        doc, buf = unpack_glb(enrich_glb(
            box().named("arm"), rig=single_clip_rig("scale", [[0, 1, 1, 1], [1, 2, 3, 4]]),
            godot=True))
        np.testing.assert_allclose(animation_channels(doc, buf)[0][3],
                                   [[1, 1, 1], [2, 3, 4]], atol=1e-6)

    def test_godot_rest_pose_is_exactly_the_rotated_plain_pose(self):
        # Off-axis pivots exercise the wrapper-node translations, not just geometry.
        mesh = box(0.3, 0.4, 0.5).named("arm") + box(0.4, 0.2, 0.4).move(x=0.8).named("base")
        rig = {"joints": {"arm": {"parent": "base", "pivot": [0.3, 0.2, -0.4]},
                          "base": {"pivot": [0.8, 0.1, 0.2]}}}
        plain_doc, plain_buf = unpack_glb(enrich_glb(mesh, rig=rig))
        godot_doc, godot_buf = unpack_glb(enrich_glb(mesh, rig=rig, godot=True))
        np.testing.assert_allclose(world_positions(godot_doc, godot_buf),
                                   flip_y(world_positions(plain_doc, plain_buf)), atol=1e-5)

    def test_godot_without_rig_or_materials_still_rotates(self):
        doc, buf = unpack_glb(enrich_glb(box(0.5, 0.5, 2.0).move(z=1.0).named("beam"),
                                         godot=True))
        beam = mesh_positions(doc, buf, "beam")
        self.assertAlmostEqual(beam[:, 2].max(), 0.0, places=5)
        self.assertAlmostEqual(beam[:, 2].min(), -2.0, places=5)
        self.assertNotIn("animations", doc)

    def test_non_looping_clip_name_is_untouched(self):
        doc, _ = unpack_glb(enrich_glb(
            box().named("arm"), rig=single_clip_rig("rotation", [[0, 0], [1, 10]]),
            godot=True))
        self.assertEqual(doc["animations"][0]["name"], "clip")

    def test_loop_suffix_is_not_duplicated(self):
        doc, _ = unpack_glb(enrich_glb(
            box().named("arm"), rig=single_clip_rig("rotation", [[0, 0], [1, 10]], loop=True),
            godot=True))
        self.assertEqual(doc["animations"][0]["name"], "clip-loop")
        rig = single_clip_rig("rotation", [[0, 0], [1, 10]], loop=True)
        rig["animations"][0]["name"] = "clip-loop"
        doc, _ = unpack_glb(enrich_glb(box().named("arm"), rig=rig, godot=True))
        self.assertEqual(doc["animations"][0]["name"], "clip-loop")

    def test_unknown_animation_path_raises(self):
        with self.assertRaises(ValueError):
            enrich_glb(box().named("arm"),
                       rig=single_clip_rig("shear", [[0, 0, 0, 0], [1, 1, 1, 1]]))


if __name__ == "__main__":
    unittest.main()
