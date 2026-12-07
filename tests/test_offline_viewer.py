"""Offline HTML viewer: no CDN, vendored Three.js, embedded GLB, and packaged web assets."""
import base64
import json
import re
import tempfile
import unittest
from pathlib import Path

from meshcraft.prims import box
from meshcraft.viewer import html

ROOT = Path(__file__).resolve().parents[1]


class OfflineViewerTests(unittest.TestCase):
    def test_default_html_is_offline_and_embeds_glb(self):
        m = box()
        with tempfile.TemporaryDirectory() as folder:
            out = html(m, Path(folder) / "model.html", "cube")
            text = out.read_text(encoding="utf-8")
        self.assertNotIn("unpkg.com", text)
        self.assertNotIn("http://", text)
        self.assertNotIn("https://", text)
        self.assertIn(base64.b64encode(m.to_glb()).decode(), text)
        self.assertIn('<script type="importmap">', text)
        self.assertIn("from 'three'", text)
        self.assertIn("from 'three/addons/loaders/GLTFLoader.js'", text)

    def test_vendored_three_is_inlined(self):
        with tempfile.TemporaryDirectory() as folder:
            text = html(box(), Path(folder) / "model.html").read_text(encoding="utf-8")
        match = re.search(r'<script type="importmap">(.*?)</script>', text, re.S)
        self.assertIsNotNone(match)
        imports = json.loads(match.group(1))["imports"]
        self.assertEqual(
            set(imports),
            {"three", "three/addons/loaders/GLTFLoader.js", "three/addons/utils/BufferGeometryUtils.js"},
        )
        prefix = "data:text/javascript;base64,"
        for url in imports.values():
            self.assertTrue(url.startswith(prefix))
        three = base64.b64decode(imports["three"][len(prefix):]).decode("utf-8")
        self.assertIn("REVISION", three)
        loader = base64.b64decode(imports["three/addons/loaders/GLTFLoader.js"][len(prefix):]).decode("utf-8")
        self.assertIn("three/addons/utils/BufferGeometryUtils.js", loader)
        self.assertNotIn("../utils/BufferGeometryUtils.js", loader)

    def test_cdn_fallback_still_available(self):
        with tempfile.TemporaryDirectory() as folder:
            text = html(box(), Path(folder) / "model.html", offline=False).read_text(encoding="utf-8")
        self.assertIn("https://unpkg.com/three@0.170.0/build/three.module.js", text)
        self.assertNotIn('<script type="importmap">', text)

    def test_pyproject_packages_web_assets(self):
        text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        try:
            import tomllib
        except ModuleNotFoundError:  # Python 3.10
            tomllib = None
        if tomllib is not None:
            data = tomllib.loads(text)["tool"]["setuptools"]["package-data"]
            self.assertEqual(data["meshcraft"], ["web/*.html", "web/vendor/**/*"])
        else:
            self.assertRegex(text, r'\[tool\.setuptools\.package-data\]')
            self.assertRegex(text, r'meshcraft\s*=\s*\[[^\]]*"web/\*\.html"')
            self.assertRegex(text, r'"web/vendor/\*\*/\*"')

    def test_vendored_files_exist(self):
        vendor = ROOT / "meshcraft" / "web" / "vendor" / "three"
        for rel in ("three.module.js", "addons/loaders/GLTFLoader.js", "addons/utils/BufferGeometryUtils.js"):
            self.assertTrue((vendor / rel).is_file(), rel)


if __name__ == "__main__":
    unittest.main()
