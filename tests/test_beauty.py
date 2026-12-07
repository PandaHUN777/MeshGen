from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from meshcraft import beauty
from meshcraft.prims import box


class BeautyShotTests(unittest.TestCase):
    def test_browser_failure_does_not_return_or_replace_previous_shot(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "shot.png"
            Image.new("RGB", (4, 4), "red").save(out)
            previous = out.read_bytes()
            result = subprocess.CompletedProcess([], 3, b"", b"browser unavailable")
            with patch.object(beauty, "browser", return_value="fake-browser"), patch.object(
                beauty.subprocess, "run", return_value=result
            ):
                with self.assertRaisesRegex(RuntimeError, r"exit 3.*browser unavailable"):
                    beauty.shot(box(), out, size=(2, 2))
            self.assertEqual(out.read_bytes(), previous)
            self.assertEqual(list(Path(folder).iterdir()), [out])

    def test_zero_exit_without_new_screenshot_is_an_error(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "shot.png"
            Image.new("RGB", (4, 4), "red").save(out)
            previous = out.read_bytes()
            result = subprocess.CompletedProcess([], 0, b"", b"")
            with patch.object(beauty, "browser", return_value="fake-browser"), patch.object(
                beauty.subprocess, "run", return_value=result
            ):
                with self.assertRaisesRegex(RuntimeError, "no screenshot written"):
                    beauty.shot(box(), out, size=(2, 2))
            self.assertEqual(out.read_bytes(), previous)

    def test_new_screenshot_is_cropped_before_replacing_previous_shot(self):
        def fake_browser(cmd, **_kwargs):
            screenshot = next(arg.split("=", 1)[1] for arg in cmd if arg.startswith("--screenshot="))
            Image.new("RGB", (4, 4), "green").save(screenshot, format="PNG")
            return subprocess.CompletedProcess(cmd, 0, b"", b"")

        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "shot.png"
            Image.new("RGB", (4, 4), "red").save(out)
            with patch.object(beauty, "browser", return_value="fake-browser"), patch.object(
                beauty.subprocess, "run", side_effect=fake_browser
            ):
                self.assertEqual(beauty.shot(box(), out, size=(2, 2)), out)
            with Image.open(out) as rendered:
                self.assertEqual(rendered.size, (2, 2))
                self.assertEqual(rendered.getpixel((1, 1)), (0, 128, 0))
            self.assertEqual(list(Path(folder).iterdir()), [out])
