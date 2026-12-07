"""Regression tests for pole, tube, ground, water and mesh-metadata fixes."""
import unittest
import warnings

import numpy as np

from meshcraft import check
from meshcraft.mesh import Mesh
from meshcraft.prims import cone, sphere, tube
from meshcraft.scenery import Island


def tetra(name, x=0.0):
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    v[:, 0] += x
    return Mesh(v, [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]], name=name)


class PrimPoleTests(unittest.TestCase):
    def test_sphere_has_shared_poles(self):
        m = sphere(1.0, segments=16, rings=8)
        report = check.report(m)
        # A closed sphere with one vertex per pole: no collapsed triangles and
        # no edge touched by more than two triangles.
        self.assertEqual(report["degenerate_tris"], 0)
        self.assertEqual(report["nonmanifold_edges"], 0)
        self.assertEqual(report["open_edges"], 0)
        # Two shared pole vertices plus (rings - 1) real rings.
        self.assertEqual(len(m.v), 2 + (8 - 1) * 16)
        self.assertEqual(len(m.f), 2 * 16 * (8 - 1))
        # No two distinct vertices occupy the same position.
        self.assertEqual(len(np.unique(np.round(m.v, 12), axis=0)), len(m.v))

    def test_lathe_zero_radius_end_is_one_pole(self):
        m = cone(0.5, 1.0, segments=12)
        report = check.report(m)
        self.assertEqual(report["degenerate_tris"], 0)
        self.assertEqual(report["nonmanifold_edges"], 0)
        self.assertEqual(report["open_edges"], 0)


class TubeTests(unittest.TestCase):
    def test_tube_dedupes_coincident_points(self):
        with warnings.catch_warnings():
            # Before the fix np.gradient divided by zero and emitted a warning.
            warnings.simplefilter("error")
            m = tube([(0, 0, 0), (0, 0, 0), (1, 0, 0), (1, 0, 0)], 0.1, sides=6)
        self.assertFalse(np.isnan(m.v).any())
        report = check.report(m)
        self.assertEqual(report["degenerate_tris"], 0)
        self.assertEqual(report["nonmanifold_edges"], 0)

    def test_tube_rejects_path_without_distinct_points(self):
        with self.assertRaisesRegex(ValueError, "at least 2 distinct points"):
            tube([(0, 0, 0), (0, 0, 0)], 0.1, sides=6)
        with self.assertRaisesRegex(ValueError, "at least 2 distinct points"):
            tube([(0, 0, 0)], 0.1, sides=6)


class SceneryTopologyTests(unittest.TestCase):
    def setUp(self):
        self.island = Island(seed=1, radius=10.0, rings=12, slices=32)

    def test_ground_center_fan_faces_up(self):
        ground = self.island.ground()
        normals = ground.face_normals()
        slices = self.island.slices
        # The first face of every slice belongs to the i == 0 center fan.
        self.assertTrue((normals[:slices, 1] > 0).all(),
                        "center fan triangles must wind upward like the rest")

    def test_water_uses_one_shared_center_vertex(self):
        water = self.island.water()
        report = check.report(water)
        self.assertEqual(report["degenerate_tris"], 0)
        self.assertEqual(report["nonmanifold_edges"], 0)
        sea = water.layer("sea")
        center = np.isclose(sea.v, (0.0, -0.9, 0.0), atol=1e-9).all(axis=1)
        self.assertEqual(int(center.sum()), 1)
        self.assertEqual(sea.smooth, {"sea"})


class MeshMetadataTests(unittest.TestCase):
    def setUp(self):
        self.m = (tetra("body").shade_smooth()
                  + tetra("eye", 10.0).metallic().glowing())

    def test_drop_where_preserves_and_remaps_metadata(self):
        # Keep only the body face whose centroid sits at x == 0; every eye
        # face and the three body faces at x == 1/3 are dropped.
        dropped = self.m.drop_where(lambda c: c[:, 0] > 0.1)
        self.assertEqual(len(dropped.f), 1)
        self.assertEqual(dropped.groups, [("body", 0, 1)])
        self.assertEqual(dropped.smooth, {"body"})
        self.assertEqual(dropped.metal, {"eye"})
        self.assertEqual(dropped.glow, {"eye"})
        # The surviving face is the original body face 3, now at index 0.
        np.testing.assert_allclose(dropped.v[dropped.f[0]], self.m.v[self.m.f[3]])

    def test_drop_where_without_groups_keeps_flags(self):
        m = tetra("body").glowing()
        dropped = m.drop_where(lambda c: c[:, 0] > 5.0)
        self.assertIsNone(dropped.groups)
        self.assertEqual(dropped.glow, {"body"})
        self.assertEqual(len(dropped.f), 4)

    def test_layer_copies_vertices_and_preserves_flags(self):
        m = self.m
        eye = m.layer("eye")
        self.assertEqual(eye.name, "eye")
        self.assertEqual(eye.metal, {"eye"})
        self.assertEqual(eye.glow, {"eye"})
        self.assertEqual(eye.smooth, set())
        # A layer owns its vertices, so editing it cannot mutate the source.
        self.assertIsNot(eye.v, m.v)
        before = m.v.copy()
        eye.v[0, 0] += 100
        np.testing.assert_allclose(m.v, before)
        body = m.layer("body")
        self.assertEqual(body.smooth, {"body"})
        self.assertEqual(body.metal, set())
        self.assertEqual(body.glow, set())


if __name__ == "__main__":
    unittest.main()
