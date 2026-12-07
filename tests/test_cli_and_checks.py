import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

from meshcraft import check
from meshcraft.__main__ import load, main
from meshcraft.mesh import Mesh
from meshcraft.prims import box


MODEL = """from meshcraft.prims import box

def build():
    return box(w=0.5, h=1.0, d=0.5)

EXPECT = {expect}
"""


def write_model(folder: Path, expect: str, name: str = "model") -> Path:
    # distinct stems keep CPython's bytecode cache from reusing a stale copy
    path = folder / f"{name}.py"
    path.write_text(MODEL.format(expect=expect), encoding="utf-8")
    return path


def run_main(argv):
    """Run `meshcraft build ...` and return its exit code (0 on normal return)."""
    try:
        main(["build", *argv])
    except SystemExit as exc:
        return int(exc.code or 0)
    return 0


class CliTests(unittest.TestCase):
    def test_exit_code_follows_expect(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            out = root / "out"
            passing = write_model(root, '{"height": (0.5, 1.5)}', "passing")
            self.assertEqual(run_main([str(passing), "--out", str(out)]), 0)
            failing = write_model(root, '{"height": (2.0, 3.0)}', "failing")
            self.assertEqual(run_main([str(failing), "--out", str(out)]), 1)

    def test_unknown_expect_key_fails_without_error(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model = write_model(root, '{"banana": (0.0, 1.0)}')
            self.assertEqual(run_main([str(model), "--out", str(root / "out")]), 1)
            report = json.loads((root / "out" / "model.json").read_text(encoding="utf-8"))
            self.assertEqual(report["checks"]["banana"]["value"], None)
            self.assertEqual(report["checks"]["banana"]["range"], [0.0, 1.0])
            self.assertFalse(report["checks"]["banana"]["ok"])
            self.assertEqual(report["checks"]["banana"]["error"], "unknown check key")

    def test_load_restores_sys_path(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = write_model(root, "{}")
            before = list(sys.path)
            mod = load(path)
            self.assertEqual(sys.path, before)
            self.assertNotIn(str(path.parent), sys.path)
            self.assertEqual(len(mod.build().f), 12)


class ReportTests(unittest.TestCase):
    def test_empty_mesh_raises(self):
        empty = Mesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int))
        with self.assertRaises(ValueError) as ctx:
            check.report(empty)
        self.assertEqual(str(ctx.exception), "empty mesh")
        vertices_only = Mesh(np.zeros((3, 3)), np.zeros((0, 3), dtype=int))
        with self.assertRaises(ValueError):
            check.report(vertices_only)

    def test_unknown_key_recorded_not_raised(self):
        report = check.report(box(), {"banana": (0.0, 1.0)})
        self.assertEqual(report["checks"]["banana"],
                         {"value": None, "range": [0.0, 1.0], "ok": False,
                          "error": "unknown check key"})

    def test_non_numeric_key_recorded_not_raised(self):
        report = check.report(box(), {"ground_contact_ok": (0.0, 1.0)})
        self.assertFalse(report["checks"]["ground_contact_ok"]["ok"])
        self.assertEqual(report["checks"]["ground_contact_ok"]["error"],
                         "non-numeric check key")

    def test_known_keys_still_pass(self):
        report = check.report(box(w=0.5, h=1.0, d=0.5), {"height": (0.9, 1.1), "width": (0.4, 0.6)})
        self.assertTrue(report["checks"]["height"]["ok"])
        self.assertTrue(report["checks"]["width"]["ok"])
        self.assertEqual(report["checks"]["height"]["value"], 1.0)

    def test_deterministic_diagnostics(self):
        m = box(w=0.5, h=1.0, d=0.5)  # centered at the origin: ground_y = -0.5
        first = check.report(m)
        self.assertEqual(first, check.report(m))  # deterministic
        self.assertFalse(first["ground_contact_ok"])
        self.assertEqual(first["aspect_ratios"], {"w_over_h": 0.5, "d_over_h": 0.5})
        self.assertEqual(first["center_of_mass"], [0.0, 0.0, 0.0])
        self.assertEqual(first["symmetry_x_error"], 0.0)
        grounded = check.report(m.move(y=0.5))
        self.assertTrue(grounded["ground_contact_ok"])

    def test_new_keys_are_present_and_finite(self):
        # an off-center lump shifts the vertex centroid away from the bbox center
        lopsided = box(w=0.4, h=1.2, d=0.3) + box(w=0.1).move(x=0.4)
        report = check.report(lopsided)
        for key in ("ground_contact_ok", "aspect_ratios", "center_of_mass", "symmetry_x_error"):
            self.assertIn(key, report)
        self.assertIsInstance(report["ground_contact_ok"], bool)
        for key in ("w_over_h", "d_over_h"):
            value = report["aspect_ratios"][key]
            self.assertIsInstance(value, float)
            self.assertTrue(math.isfinite(value))
        self.assertEqual(len(report["center_of_mass"]), 3)
        for value in report["center_of_mass"]:
            self.assertTrue(math.isfinite(value))
        self.assertIsInstance(report["symmetry_x_error"], float)
        self.assertTrue(math.isfinite(report["symmetry_x_error"]))
        self.assertGreater(report["symmetry_x_error"], 0.0)
        json.dumps(report)  # the report is written to JSON, so it must serialize

    def test_flat_mesh_uses_zero_aspect(self):
        flat = Mesh(np.array([[0, 0, 0], [1, 0, 0], [1, 0, 1]]), np.array([[0, 1, 2]]))
        report = check.report(flat)
        self.assertEqual(report["aspect_ratios"], {"w_over_h": 0.0, "d_over_h": 0.0})
        self.assertTrue(all(math.isfinite(x) for x in report["center_of_mass"]))


if __name__ == "__main__":
    unittest.main()
