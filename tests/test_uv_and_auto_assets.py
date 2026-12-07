"""Tests for box-projected UVs, auto LOD and collision hulls."""
import unittest

import numpy as np

from meshcraft import check
from meshcraft.assets import unpack_glb
from meshcraft.auto_assets import auto_collision_hull, auto_lod
from meshcraft.mesh import Mesh
from meshcraft.prims import box, sphere
from meshcraft.uv import box_uv


def glb_uv_arrays(mesh):
    """[(accessor, uv array)] for every TEXCOORD_0 in a mesh's GLB."""
    doc, buf = unpack_glb(mesh.to_glb())
    out = []
    for entry in doc["meshes"]:
        for prim in entry["primitives"]:
            acc = doc["accessors"][prim["attributes"]["TEXCOORD_0"]]
            view = doc["bufferViews"][acc["bufferView"]]
            raw = bytes(buf[view["byteOffset"]:view["byteOffset"] + view["byteLength"]])
            out.append((acc, np.frombuffer(raw, dtype="<f4").reshape(-1, 2)))
    return doc, out


class BoxUVTests(unittest.TestCase):
    def test_shape_dtype_and_finite(self):
        m = sphere(0.5, segments=16, rings=8)
        uv = box_uv(m.v, m.f)
        self.assertEqual(uv.shape, (len(m.f) * 3, 2))
        self.assertEqual(uv.dtype, np.float32)
        self.assertTrue(np.isfinite(uv).all())

    def test_empty_faces(self):
        uv = box_uv(np.zeros((3, 3)), np.zeros((0, 3), dtype=int))
        self.assertEqual(uv.shape, (0, 2))
        self.assertEqual(uv.dtype, np.float32)

    def test_z_face_projects_xy(self):
        v = np.array([(0, 0, 0), (2, 0, 0), (0, 3, 0)], float)
        uv = box_uv(v, [[0, 1, 2]])
        np.testing.assert_allclose(uv, [(0, 0), (2, 0), (0, 3)], atol=1e-6)

    def test_x_face_projects_zy_and_flips_backface(self):
        # Normal points to -X, so U is -z and V is y.
        v = np.array([(0, 0, 0), (0, 0, 2), (0, 3, 0)], float)
        uv = box_uv(v, [[0, 1, 2]])
        np.testing.assert_allclose(uv, [(0, 0), (-2, 0), (0, 3)], atol=1e-6)

    def test_scale_multiplies(self):
        m = box(1, 1, 1)
        one = box_uv(m.v, m.f)
        two = box_uv(m.v, m.f, scale=2.0)
        np.testing.assert_allclose(two, one * 2, atol=1e-6)

    def test_degenerate_face_stays_finite(self):
        v = np.array([(0, 0, 0), (1, 1, 1), (2, 2, 2)], float)  # collinear
        uv = box_uv(v, [[0, 1, 2]])
        self.assertTrue(np.isfinite(uv).all())
        self.assertEqual(uv.shape, (3, 2))


class GLBUVTests(unittest.TestCase):
    def test_texcoord0_present_by_default(self):
        m = box().named("crate")
        doc, uvs = glb_uv_arrays(m)
        self.assertTrue(uvs)
        for acc, uv in uvs:
            self.assertEqual(acc["type"], "VEC2")
            self.assertEqual(acc["componentType"], 5126)
            self.assertEqual(acc["count"], len(uv))
            self.assertTrue(np.isfinite(uv).all())
            view = doc["bufferViews"][acc["bufferView"]]
            self.assertEqual(view["byteLength"], acc["count"] * 2 * 4)

    def test_uv_count_matches_position_count(self):
        m = (box().named("body").shade_smooth()
             + box().move(x=2.0).named("lid").metallic())
        doc, uvs = glb_uv_arrays(m)
        self.assertEqual(len(uvs), 2)  # one primitive per named layer
        for entry in doc["meshes"]:
            prim = entry["primitives"][0]
            attrs = prim["attributes"]
            self.assertIn("TEXCOORD_0", attrs)
            self.assertEqual(doc["accessors"][attrs["TEXCOORD_0"]]["count"],
                             doc["accessors"][attrs["POSITION"]]["count"])

    def test_flat_uvs_match_box_uv(self):
        m = box(2, 3, 4).named("crate")
        doc, uvs = glb_uv_arrays(m)
        expected = box_uv(m.v, m.f)
        np.testing.assert_allclose(uvs[0][1], expected, atol=1e-6)

    def test_include_uvs_false_omits_texcoord0(self):
        doc, _ = unpack_glb(box().to_glb(include_uvs=False))
        for entry in doc["meshes"]:
            for prim in entry["primitives"]:
                self.assertNotIn("TEXCOORD_0", prim["attributes"])

    def test_include_uvs_false_keeps_other_attributes(self):
        doc, _ = unpack_glb(box().to_glb(include_uvs=False))
        attrs = doc["meshes"][0]["primitives"][0]["attributes"]
        self.assertEqual(set(attrs), {"POSITION", "NORMAL", "COLOR_0"})


class AutoLODTests(unittest.TestCase):
    def setUp(self):
        self.mesh = sphere(0.5, segments=24, rings=12).named("ball")

    def test_reduces_triangles_near_target(self):
        lod = auto_lod(self.mesh, 0.5)
        self.assertLess(len(lod.f), len(self.mesh.f))
        ratio = len(lod.f) / len(self.mesh.f)
        self.assertLess(abs(ratio - 0.5), 0.2)
        self.assertGreater(len(lod.f), 0)

    def test_colors_and_face_ranges_are_consistent(self):
        lod = auto_lod(self.mesh, 0.5)
        self.assertEqual(len(lod.c), len(lod.f))
        lo, hi = lod.bounds()
        src_lo, src_hi = self.mesh.bounds()
        self.assertTrue((lo >= src_lo - 1e-9).all())
        self.assertTrue((hi <= src_hi + 1e-9).all())

    def test_groups_flags_and_names_survive(self):
        mesh = (sphere(0.5, segments=16, rings=8).named("ball").shade_smooth()
                + box(0.2, 0.2, 0.2).move(x=1.0).named("base").metallic().glowing())
        lod = auto_lod(mesh, 0.5)
        self.assertEqual([g for g, _, _ in lod.groups], ["ball", "base"])
        # Ranges stay ordered, non-empty and inside the face array.
        last = 0
        for _, a, b in lod.groups:
            self.assertLess(a, b)
            self.assertEqual(a, last)
            last = b
        self.assertEqual(last, len(lod.f))
        self.assertEqual(lod.smooth, {"ball"})
        self.assertEqual(lod.metal, {"base"})
        self.assertEqual(lod.glow, {"base"})

    def test_lower_target_keeps_fewer_triangles(self):
        low = auto_lod(self.mesh, 0.25)
        high = auto_lod(self.mesh, 0.75)
        self.assertLessEqual(len(low.f), len(high.f))

    def test_small_group_is_not_silently_erased(self):
        mesh = (box(1, 1, 1).named("body")
                + box(0.1, 0.1, 0.1).move(x=0.9).named("nail"))
        lod = auto_lod(mesh, 0.5)
        self.assertEqual([g for g, _, _ in lod.groups], ["body", "nail"])
        self.assertEqual(lod.groups[-1][2], len(lod.f))

    def test_ratio_one_returns_copy(self):
        lod = auto_lod(self.mesh, 1.0)
        self.assertEqual(len(lod.f), len(self.mesh.f))
        np.testing.assert_allclose(lod.v, self.mesh.v)
        self.assertIsNot(lod.v, self.mesh.v)

    def test_invalid_ratio_rejected(self):
        for bad in (0.0, -0.5, 1.5):
            with self.assertRaises(ValueError):
                auto_lod(self.mesh, bad)

    def test_deterministic(self):
        a = auto_lod(self.mesh, 0.5)
        b = auto_lod(self.mesh, 0.5)
        np.testing.assert_array_equal(a.f, b.f)
        np.testing.assert_allclose(a.v, b.v)


class AutoCollisionHullTests(unittest.TestCase):
    def test_single_mesh_is_one_closed_box(self):
        m = sphere(0.5, segments=16, rings=8).named("ball")
        hull = auto_collision_hull(m)
        report = check.report(hull)
        self.assertEqual(len(hull.f), 12)
        self.assertEqual(report["open_edges"], 0)
        self.assertEqual(report["nonmanifold_edges"], 0)
        self.assertEqual(report["degenerate_tris"], 0)
        self.assertGreater(hull.volume(), 0)
        np.testing.assert_allclose(hull.bounds()[0], m.bounds()[0], atol=1e-6)
        np.testing.assert_allclose(hull.bounds()[1], m.bounds()[1], atol=1e-6)

    def test_per_group_boxes_stay_closed(self):
        m = box(1, 2, 1).named("body") + box(0.5, 0.5, 0.5).move(x=2.0, y=0.5).named("head")
        hull = auto_collision_hull(m)
        report = check.report(hull)
        self.assertEqual(len(hull.f), 24)
        self.assertEqual(report["open_edges"], 0)
        self.assertEqual(report["nonmanifold_edges"], 0)
        self.assertEqual(report["degenerate_tris"], 0)
        self.assertEqual([g for g, _, _ in hull.groups], ["body", "head"])
        # Each group's box encloses its source part.
        body = hull.layer("body")
        np.testing.assert_allclose(body.bounds()[0], m.layer("body").bounds()[0], atol=1e-6)
        np.testing.assert_allclose(body.bounds()[1], m.layer("body").bounds()[1], atol=1e-6)

    def test_flat_group_gets_thin_closed_box(self):
        v = np.array([(0, 0, 0), (2, 0, 0), (0, 3, 0)], float)
        m = Mesh(v, [[0, 1, 2]], name="plane")
        hull = auto_collision_hull(m)
        report = check.report(hull)
        self.assertEqual(report["open_edges"], 0)
        self.assertEqual(report["nonmanifold_edges"], 0)
        self.assertGreater(hull.volume(), 0)

    def test_empty_mesh(self):
        m = Mesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int), name="nothing")
        hull = auto_collision_hull(m)
        self.assertEqual(len(hull.v), 0)
        self.assertEqual(len(hull.f), 0)


if __name__ == "__main__":
    unittest.main()
