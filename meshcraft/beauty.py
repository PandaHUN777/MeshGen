"""Beauty shots with real-time PBR (three.js in headless Edge/Chrome).

The CPU renderer (render.py) is for the critique loop: fast, deterministic,
no dependencies. This one is for presentation: perspective, soft shadows,
ACES tone mapping, sky and fog. It needs Chrome or Edge installed.

    from meshcraft.beauty import shot
    shot(mesh, "island.png", yaw=30, pitch=38, size=(1600, 900))
"""
from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from .mesh import Mesh

WEB = Path(__file__).parent / "web"
CANDIDATES = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "google-chrome", "chromium", "chromium-browser", "microsoft-edge",
]


def browser() -> str:
    env = os.environ.get("MESHCRAFT_BROWSER")
    if env:
        return env
    for c in CANDIDATES:
        if Path(c).exists() or shutil.which(c):
            return c
    raise RuntimeError("Chrome or Edge not found: set MESHCRAFT_BROWSER")


def shot(m: Mesh, out, yaw=35.0, pitch=35.0, size=(1600, 900), dist=None, target=None, fov=30,
         sun=(-0.5, 0.8, 0.45), sky=("#7fb6e0", "#dcecf2"), fog=None, exposure=1.05,
         hemi=None, sun_power=3.0, shadow_radius=None, shadow_center=None, budget_ms=60000) -> Path:
    out = Path(out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    job = dict(width=size[0], height=size[1], yaw=yaw, pitch=pitch, dist=dist, target=target, fov=fov,
               sun=list(sun), sky=list(sky), fog=fog, exposure=exposure, hemi=hemi, sunPower=sun_power, shadowRadius=shadow_radius, shadowCenter=shadow_center,
               glb=base64.b64encode(m.to_glb()).decode())
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        tmp = Path(tmp)
        page = tmp / "viewer"
        screenshot = tmp / "screenshot.png"
        shutil.copytree(WEB, page)
        (page / "job.js").write_text("window.JOB=" + json.dumps({k: v for k, v in job.items() if v is not None}) + ";")
        cmd = [browser(), "--headless=new", "--allow-file-access-from-files", "--use-angle=swiftshader",
               "--enable-unsafe-swiftshader", "--hide-scrollbars", f"--window-size={size[0] + 200},{size[1] + 300}",
               f"--virtual-time-budget={budget_ms}", f"--screenshot={screenshot}",
               (page / "beauty.html").as_uri()]
        result = subprocess.run(cmd, capture_output=True, timeout=budget_ms / 1000 + 120)
        if result.returncode != 0:
            detail = result.stderr.decode("utf-8", errors="replace").strip()
            message = f"beauty render failed (browser exit {result.returncode})"
            raise RuntimeError(f"{message}: {detail[-2000:]}" if detail else message)
        if not screenshot.is_file():
            raise RuntimeError("beauty render failed (no screenshot written)")
        from PIL import Image  # the canvas sits top-left; crop off the rest of the window
        cropped = tmp / f"cropped{out.suffix}"
        with Image.open(screenshot) as image:
            image.convert("RGB").crop((0, 0, size[0], size[1])).save(cropped)
        cropped.replace(out)
    return out
