"""A candidate revision must carry the local modules its model imports."""
import hashlib
import importlib.util
import os
from pathlib import Path
import py_compile
import tempfile
import unittest

from meshcraft.workflow import Run


PLAN = {"schema": 1, "parts": [{"id": "base"}, {"id": "arm", "parent": "base"}]}

BASE_PART = """from meshcraft.prims import box


def part():
    return box().named("base")
"""

MODEL = """import base_part


def build():
    return base_part.part() + base_part.part().move(x=1).named("arm")
"""
NESTED_MODEL = """from local_support import base_part


def build():
    return base_part.part() + base_part.part().move(x=1).named("arm")
"""
CYCLE_A = """import cycle_b
from meshcraft.prims import box


def part():
    return box().named("base")
"""
CYCLE_B = """import cycle_a


def offset():
    return 1
"""
CYCLE_MODEL = """import cycle_a


def build():
    return cycle_a.part() + cycle_a.part().move(x=1).named("arm")
"""
SINGLE_MODEL = """from meshcraft.prims import box


def build():
    return box().named("base")
"""


def digest(data):
    return hashlib.sha256(data).hexdigest()


class SnapshotTests(unittest.TestCase):
    def test_two_file_model_snapshots_import(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "base_part.py").write_text(BASE_PART, encoding="utf-8")
            model = root / "iter_02.py"
            model.write_text(MODEL, encoding="utf-8")
            run = Run(root / "run")
            run.init(PLAN)
            meta = run.candidate(model)
            self.assertTrue(meta["ok"])
            revision = run.revision(meta["id"])
            expected = {"path": "base_part.py",
                        "sha256": digest((root / "base_part.py").read_bytes())}
            self.assertEqual(meta["imported_sources"], [expected])
            self.assertEqual(run.metadata(meta["id"])["imported_sources"], [expected])
            self.assertEqual((revision / "sources" / "base_part.py").read_bytes(),
                             (root / "base_part.py").read_bytes())
            self.assertEqual((revision / "source.py.txt").read_bytes(),
                             model.read_bytes())

    def test_import_relative_path_is_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "local_support").mkdir()
            (root / "local_support" / "base_part.py").write_text(BASE_PART, encoding="utf-8")
            model = root / "iter_02.py"
            model.write_text(NESTED_MODEL, encoding="utf-8")
            run = Run(root / "run")
            run.init(PLAN)
            meta = run.candidate(model)
            self.assertTrue(meta["ok"])
            expected = [{"path": "local_support/base_part.py",
                         "sha256": digest((root / "local_support" / "base_part.py").read_bytes())}]
            self.assertEqual(meta["imported_sources"], expected)
            snapshot = run.revision(meta["id"]) / "sources" / "local_support" / "base_part.py"
            self.assertEqual(snapshot.read_bytes(),
                             (root / "local_support" / "base_part.py").read_bytes())

    def test_cyclic_imports_are_snapshotted_once(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "cycle_a.py").write_text(CYCLE_A, encoding="utf-8")
            (root / "cycle_b.py").write_text(CYCLE_B, encoding="utf-8")
            model = root / "iter_02.py"
            model.write_text(CYCLE_MODEL, encoding="utf-8")
            run = Run(root / "run")
            run.init(PLAN)
            meta = run.candidate(model)
            self.assertTrue(meta["ok"])
            self.assertEqual([item["path"] for item in meta["imported_sources"]],
                             ["cycle_a.py", "cycle_b.py"])
            for item in meta["imported_sources"]:
                snapshot = run.revision(meta["id"]) / "sources" / item["path"]
                self.assertEqual(digest(snapshot.read_bytes()), item["sha256"])
                self.assertEqual(snapshot.read_bytes(), (root / item["path"]).read_bytes())

    def test_non_local_imports_are_not_snapshotted(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model = root / "iter_02.py"
            model.write_text(SINGLE_MODEL, encoding="utf-8")
            run = Run(root / "run")
            run.init({"schema": 1, "parts": [{"id": "base"}]})
            meta = run.candidate(model)
            self.assertTrue(meta["ok"])
            self.assertEqual(meta["imported_sources"], [])
            self.assertFalse((run.revision(meta["id"]) / "sources").exists())

    def test_same_size_same_mtime_edit_rebuilds_geometry(self):
        # A stale __pycache__ entry must never stand in for the real source.
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "base_part.py").write_text(BASE_PART, encoding="utf-8")
            model = root / "iter_02.py"
            model.write_text(MODEL, encoding="utf-8")
            run = Run(root / "run")
            run.init(PLAN)
            first = run.candidate(model)
            self.assertTrue(first["ok"])
            run.decide(True, "front: both parts present")
            stat = model.stat()
            py_compile.compile(str(model), cfile=importlib.util.cache_from_source(str(model)),
                               doraise=True)
            model.write_text(MODEL.replace("x=1", "x=2"), encoding="utf-8")
            os.utime(model, ns=(stat.st_atime_ns, stat.st_mtime_ns))
            bad = run.candidate(model, ["base"])
            self.assertFalse(bad["ok"])
            self.assertIn("arm", bad["comparison"]["changed"])
            self.assertIn({"part": "arm", "code": "outside_edit_scope"},
                          bad["comparison"]["errors"])


if __name__ == "__main__":
    unittest.main()
