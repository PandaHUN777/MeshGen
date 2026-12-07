"""Performance guards: SDF grid limits, clear failures, fast preview renders."""
import sys
import unittest

import numpy as np
from PIL import Image

from meshcraft import prims, render, sheet
from meshcraft import sdf


class SDFGridGuardTests(unittest.TestCase):
    def test_max_cells_rejects_grid_before_allocating(self):
        with self.assertRaisesRegex(ValueError, "max_cells") as ctx:
            sdf.mesh(sdf.sphere((0, 0, 0), 0.1),
                     lo=(-0.25, -0.25, -0.25), hi=(0.25, 0.25, 0.25),
                     res=0.02, max_cells=10)
        self.assertIn("coarser res", str(ctx.exception))

    def test_default_max_cells_allows_small_mesh(self):
        m = sdf.mesh(sdf.sphere((0, 0, 0), 0.1),
                     lo=(-0.25, -0.25, -0.25), hi=(0.25, 0.25, 0.25),
                     res=0.05)
        self.assertGreater(len(m.f), 0)
        self.assertTrue(np.isfinite(m.v).all())

    def test_empty_sdf_raises_clear_error(self):
        empty = sdf.sphere((0, 0, 0), 0.1)
        with self.assertRaisesRegex(
                ValueError, "SDF field has no negative interior in search bounds"):
            sdf.mesh(empty, lo=(2, 2, 2), hi=(3, 3, 3), res=0.05)

    def test_bounds_of_empty_search_box_raises_clear_error(self):
        with self.assertRaisesRegex(
                ValueError, "SDF field has no negative interior in search bounds"):
            sdf.bounds_of(sdf.sphere((0, 0, 0), 0.1), (2, 2, 2), (3, 3, 3),
                          res=0.05)


class ScreenCullTests(unittest.TestCase):
    def test_cull_drops_backfaces_offscreen_and_between_centres(self):
        R = sys.modules[render.__module__]
        # triangle 0: on screen and covering pixel centres -> keep
        # triangle 1: same, but back-facing -> cull
        # triangle 2: sub-pixel sliver between pixel centres (10.0 .. 10.5) -> cull
        # triangle 3: fully off screen -> cull
        sx = np.array([10.0, 20.0, 10.0,
                       10.0, 20.0, 10.0,
                       10.1, 10.4, 10.2,
                       -20.0, -10.0, -15.0])
        sy = np.array([10.0, 10.0, 20.0,
                       10.0, 10.0, 20.0,
                       10.1, 10.2, 10.3,
                       -20.0, -10.0, -5.0])
        f = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]])
        front = np.array([True, False, True, True])
        keep = R._cull(sx, sy, f, 64, 64, front)
        np.testing.assert_array_equal(keep, [True, False, False, False])


class FastRenderTests(unittest.TestCase):
    def setUp(self):
        self.mesh = prims.box(0.6, 0.4, 0.5).named("block") + prims.sphere(
            0.12, segments=12, rings=8).move(0.25, 0.35, 0).named("ball")
        self.render_mod = sys.modules[render.__module__]

    def _spy_raster(self):
        calls = []
        original = self.render_mod._raster

        def spy(sx, sy, sz, f, Wd, Ht, cull=None):
            calls.append((Wd, Ht))
            if Wd > 512:  # stand in for the 4096x4096 shadow map
                return np.full((Ht, Wd), 1e9), np.full((Ht, Wd), -1, np.int64)
            return original(sx, sy, sz, f, Wd, Ht, cull)

        self.render_mod._raster = spy
        self.addCleanup(setattr, self.render_mod, "_raster", original)
        return calls

    def test_fast_skips_shadow_map_and_supersampling(self):
        calls = self._spy_raster()
        render(self.mesh, "three_quarter", 64, sun=(1, 2, 1))
        self.assertIn((4096, 4096), calls)

        calls.clear()
        im = render(self.mesh, "three_quarter", 64, sun=(1, 2, 1), fast=True)
        self.assertNotIn((4096, 4096), calls)
        self.assertTrue(all(max(w, h) <= 64 for w, h in calls))
        self.assertEqual(im.size, (64, 64))
        self.assertGreater(np.asarray(im).std(), 1.0)

    def test_fast_overrides_explicit_ss(self):
        calls = self._spy_raster()
        im = render(self.mesh, "front", (80, 60), ss=3, fast=True)
        self.assertEqual(im.size, (80, 60))
        self.assertTrue(all(max(w, h) <= 80 for w, h in calls))

    def test_fast_without_sun_matches_normal_render(self):
        # fast is pure preview: with no sun and ss=1 it must not change pixels.
        slow = render(self.mesh, "three_quarter", 96, ss=1, outline=False)
        fast = render(self.mesh, "three_quarter", 96, ss=1, outline=False,
                      fast=True)
        np.testing.assert_array_equal(np.asarray(slow), np.asarray(fast))

    def test_fast_sheet_output(self):
        im = sheet(self.mesh, size=80, fast=True)
        self.assertIsInstance(im, Image.Image)
        self.assertEqual(im.size, (80 * 4, 80 + 46 + 18))
        self.assertGreater(np.asarray(im).std(), 1.0)

    def test_fast_toon_sheet_output(self):
        im = sheet(self.mesh, views=("front", "game"), size=72, style="toon",
                   fast=True)
        self.assertEqual(im.size, (72 * 2, 72 + 46 + 18))


if __name__ == "__main__":
    unittest.main()
