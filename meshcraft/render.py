"""CPU renderer: the agent's eyes.

Pure numpy + Pillow, no GPU, no Blender. Orthographic views with a key
light, ink outlines from depth/normal breaks and a height ruler, so an
agent can compare proportions between iterations.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter, ImageDraw, ImageFont

from .mesh import Mesh, _rot

VIEWS = {
    "front": (0, 0),
    "side": (90, 0),
    "back": (180, 0),
    "three_quarter": (35, -15),
    "top": (0, -89.9),
    "game": (35, -52),   # RTS / action-RPG camera
}

BG_TOP = np.array([0.93, 0.91, 0.86])
BG_BOT = np.array([0.80, 0.78, 0.73])


def _font(size):
    for name in ("DejaVuSans.ttf", "arial.ttf", "segoeui.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def _raster(sx, sy, sz, f, Wd, Ht, cull=None):
    """Z-buffer rasterizer. Returns (zbuf, face_id). Larger z = closer."""
    zbuf = np.full((Ht, Wd), -np.inf)
    fid = -np.ones((Ht, Wd), np.int64)
    tri_x, tri_y, tri_z = sx[f], sy[f], sz[f]
    order = np.arange(len(f)) if cull is None else np.nonzero(cull)[0]
    for t in order:
        xs, ys, zs = tri_x[t], tri_y[t], tri_z[t]
        x0, x1 = max(int(xs.min()), 0), min(int(xs.max()) + 1, Wd - 1)
        y0, y1 = max(int(ys.min()), 0), min(int(ys.max()) + 1, Ht - 1)
        if x0 > x1 or y0 > y1:
            continue
        (ax, bx, cx), (ay, by, cy) = xs, ys
        den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(den) < 1e-12:
            continue
        px = np.arange(x0, x1 + 1)[None, :] + 0.5
        py = np.arange(y0, y1 + 1)[:, None] + 0.5
        w0 = ((by - cy) * (px - cx) + (cx - bx) * (py - cy)) / den
        w1 = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) / den
        w2 = 1 - w0 - w1
        ins = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not ins.any():
            continue
        z = w0 * zs[0] + w1 * zs[1] + w2 * zs[2]
        zb = zbuf[y0:y1 + 1, x0:x1 + 1]
        win = ins & (z > zb)
        zb[win] = z[win]
        fid[y0:y1 + 1, x0:x1 + 1][win] = t
    return zbuf, fid


def _cull(sx, sy, f, Wd, Ht, front=None):
    """Backface, off-screen and sub-pixel culling for `_raster`.

    A triangle can only write a pixel whose centre (integer + 0.5) lies inside
    its screen bounding box, so faces that fall between pixel centres and
    faces outside the viewport are dropped. Those cases write nothing, so the
    result is pixel-identical; only the Python loop gets shorter (which matters
    for dense meshes at preview sizes and for zoomed-in frames).
    """
    x, y = sx[f], sy[f]
    x0, x1 = x.min(1), x.max(1)
    y0, y1 = y.min(1), y.max(1)
    keep = (x1 >= 0) & (x0 < Wd) & (y1 >= 0) & (y0 < Ht)  # off-screen
    keep &= (np.ceil(x0 - 0.5) <= np.floor(x1 - 0.5))      # no pixel centre
    keep &= (np.ceil(y0 - 0.5) <= np.floor(y1 - 0.5))      # in the bbox
    if front is not None:
        keep &= front
    return keep


def _basis(d):
    """Rotation whose third row is d: looking along -d."""
    d = np.asarray(d, float) / np.linalg.norm(d)
    up = np.array([0, 1, 0]) if abs(d[1]) < 0.95 else np.array([1, 0, 0])
    u = np.cross(up, d)
    u /= np.linalg.norm(u)
    return np.stack([u, np.cross(d, u), d])


def render(m: Mesh, view="three_quarter", size=512, frame=None, outline=True, ss=2,
           sun=None, bg=None, ink=0.75, style="studio", line=1.6,
           fast: bool = False) -> Image.Image:
    """Render one orthographic view.

    view:  name from VIEWS or (yaw, pitch) in degrees.
    size:  int (square) or (width, height).
    frame: (center, half_height) to keep scale fixed between renders.
    sun:   world-space direction TO the sun -> world lighting + cast shadows
           (for scenery). None = studio light attached to the camera (for sheets).
    bg:    rgb for a flat background, or None for the paper gradient.
    style: "studio" (smooth light) or "toon": 3 flat tones, cool hue-shifted
           shadows and a thick ink line around every named part (comic look).
    line:  ink thickness in output pixels for the toon style.
    fast:  preview mode: no 4096x4096 shadow-map pass and ss=1 (overrides ss).
    """
    yaw, pitch = VIEWS[view] if isinstance(view, str) else view
    R = _rot("x", -pitch) @ _rot("y", -yaw)
    V = m.v @ R.T
    Wo, Ho = (size, size) if np.isscalar(size) else size
    if fast:
        ss = 1
    Wd, Ht = Wo * ss, Ho * ss
    if frame is None:
        Vb = V.max(0) - V.min(0)
        half = max(Vb[1] / 2, Vb[0] / 2 * Ht / Wd) * 1.12
        center = (V.max(0) + V.min(0)) / 2 @ R
    else:
        center, half = frame
    cv = np.asarray(center) @ R.T
    scale = (Ht / 2) / half
    sx = (V[:, 0] - cv[0]) * scale + Wd / 2
    sy = Ht / 2 - (V[:, 1] - cv[1]) * scale
    sz = V[:, 2]

    Nw = m.face_normals()
    N = Nw @ R.T
    if sun is None:
        light = np.array([-0.45, 0.65, 0.62])
        light /= np.linalg.norm(light)
        fill = np.array([0.6, 0.1, 0.4]) / np.linalg.norm([0.6, 0.1, 0.4])
        shade = (0.38 + 0.62 * np.clip(N @ light, 0, 1) + 0.12 * np.clip(N @ fill, 0, 1)
                 + 0.08 * np.clip(N[:, 1], 0, 1))
    else:
        L = np.asarray(sun, float) / np.linalg.norm(sun)
        lam = np.clip(Nw @ L, 0, 1)
        shade = 0.42 + 0.68 * lam + 0.10 * np.clip(Nw[:, 1], 0, 1)
    shade_rgb = np.clip(m.c * shade[:, None], 0, 1)
    if style == "toon":
        if sun is None:
            lam = np.clip(N @ (np.array([-0.45, 0.65, 0.62]) / np.linalg.norm([-0.45, 0.65, 0.62])), 0, 1)
        lit = np.clip(m.c * 1.07 + 0.03, 0, 1)
        mid = m.c * 0.84
        cool = np.array([0.22, 0.18, 0.36])
        dark = m.c * 0.55 * 0.75 + cool * 0.25
        shade_rgb = np.where((lam > 0.62)[:, None], lit, np.where((lam > 0.22)[:, None], mid, dark))
        pid = np.zeros(len(m.f), np.int64)
        names = {}
        for g, a, b in m._grp():
            pid[a:b] = names.setdefault(g, len(names) + 1)
        if m.metal:  # hard specular band on metal: half vector toward the camera
            Lv = (np.array([-0.45, 0.65, 0.62]) / np.linalg.norm([-0.45, 0.65, 0.62])) if sun is None else (L @ R.T)
            Hv = Lv + np.array([0, 0, 1.0])
            Hv /= np.linalg.norm(Hv)
            spec = (N @ Hv) > 0.93
            metal = np.zeros(len(m.f), bool)
            for g, a, b in m._grp():
                if g in m.metal:
                    metal[a:b] = True
            shade_rgb = np.where((spec & metal)[:, None], np.clip(m.c * 0.35 + 0.72, 0, 1), shade_rgb)

    glow_f = np.zeros(len(m.f), bool)
    if getattr(m, "glow", None):
        for g, a, b in m._grp():
            if g in m.glow:
                glow_f[a:b] = True
        shade_rgb = np.where(glow_f[:, None], np.clip(m.c * 1.08, 0, 1), shade_rgb)

    front = N[:, 2] > -1e-6
    keep = _cull(sx, sy, m.f, Wd, Ht, front)
    zbuf, fid = _raster(sx, sy, sz, m.f, Wd, Ht, keep)
    cover = fid >= 0
    img = np.zeros((Ht, Wd, 3))
    img[cover] = shade_rgb[fid[cover]]

    if sun is not None and not fast and cover.any():
        # shadow map from the sun, then test every visible pixel against it
        RL = _basis(L)
        yy, xx = np.nonzero(cover)
        vx = (xx + 0.5 - Wd / 2) / scale + cv[0]
        vy = (Ht / 2 - (yy + 0.5)) / scale + cv[1]
        P = np.stack([vx, vy, zbuf[yy, xx]], 1) @ R
        PL = P @ RL.T
        VL = m.v @ RL.T
        # fit the shadow map to what is visible, not to the whole scene
        lo2 = PL.min(0) - 2.0
        hi2 = PL.max(0) + 2.0
        SM = 4096
        k = (SM - 1) / max(hi2[0] - lo2[0], hi2[1] - lo2[1])
        lx = (VL[:, 0] - lo2[0]) * k
        ly = (hi2[1] - VL[:, 1]) * k
        # shadow map: every face can cast (no backface cull) and sub-pixel
        # culling would visibly nibble thin shadow lines at 4096 px
        smap, _ = _raster(lx, ly, VL[:, 2], m.f, SM, SM)
        u = np.clip(((PL[:, 0] - lo2[0]) * k).astype(int), 0, SM - 1)
        v = np.clip(((hi2[1] - PL[:, 1]) * k).astype(int), 0, SM - 1)
        bias = 2.5 / k
        lit_face = (Nw[fid[yy, xx]] @ L) > 0
        shadow = (PL[:, 2] < smap[v, u] - bias) & lit_face
        shadow &= ~glow_f[fid[yy, xx]]
        dim = np.where(shadow, 0.62, 1.0)
        img[yy, xx] *= dim[:, None]
        # cool the shadows slightly
        img[yy[shadow], xx[shadow]] += np.array([0.0, 0.01, 0.04])

    if bg is None:
        t = np.linspace(0, 1, Ht)[:, None, None]
        back = BG_TOP * (1 - t) + BG_BOT * t
    else:
        back = np.broadcast_to(np.asarray(bg, float), (Ht, Wd, 3))
    out = np.where(cover[..., None], img, back)

    if outline and style == "toon":
        # comic convention: thick outer silhouette, thinner lines between parts
        pp = np.where(cover, pid[np.maximum(fid, 0)], 0)
        zs_ = np.where(cover, zbuf, -1e9)
        inner = np.zeros((Ht, Wd), bool)
        outer = np.zeros((Ht, Wd), bool)
        thr = half * 0.03
        for dy, dx in ((0, 1), (1, 0)):
            a, b = pp[: Ht - dy, : Wd - dx], pp[dy:, dx:]
            za, zb2 = zs_[: Ht - dy, : Wd - dx], zs_[dy:, dx:]
            ca, cb = cover[: Ht - dy, : Wd - dx], cover[dy:, dx:]
            sil = (ca != cb) | (np.abs(za - zb2) > thr)
            e = (a != b) & ~sil
            for msk, dst in ((sil, outer), (e, inner)):
                dst[: Ht - dy, : Wd - dx] |= msk
                dst[dy:, dx:] |= msk

        def dilate(mask, r):
            out_ = mask.copy()
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    if dy * dy + dx * dx <= r * r:
                        out_ |= np.roll(np.roll(mask, dy, 0), dx, 1)
            return out_
        thick = dilate(outer, max(int(round(line * ss / 2)), 0)) | dilate(inner, max(int(round(line * ss * 0.28)), 0))
        out[thick] = np.array([0.09, 0.07, 0.08])
    elif outline:
        nb = np.zeros((Ht, Wd, 3))
        nb[cover] = N[fid[cover]]
        zs_ = np.where(cover, zbuf, (zbuf[cover].min() - half) if cover.any() else 0)
        edge = np.zeros((Ht, Wd), bool)
        thr = half * 0.02
        for dy, dx in ((0, 1), (1, 0), (1, 1)):
            a, b = zs_[: Ht - dy, : Wd - dx], zs_[dy:, dx:]
            na, nbb = nb[: Ht - dy, : Wd - dx], nb[dy:, dx:]
            both = cover[: Ht - dy, : Wd - dx] & cover[dy:, dx:]
            e = ((np.abs(a - b) > thr) | (((na * nbb).sum(-1) < 0.55) & both)
                 | (cover[: Ht - dy, : Wd - dx] != cover[dy:, dx:]))
            edge[: Ht - dy, : Wd - dx] |= e
        inkc = np.array([0.16, 0.13, 0.11])
        out[edge] = out[edge] * (1 - ink) + inkc * ink

    if glow_f.any() and cover.any():
        # halo: blur the emissive pixels and add them on top (ink lines included)
        gm = np.zeros((Ht, Wd, 3))
        gpx = cover & glow_f[np.maximum(fid, 0)]
        gm[gpx] = m.c[fid[gpx]]
        halo = Image.fromarray((gm * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(max(Ht, Wd) * 0.012))
        out = out + np.asarray(halo, float) / 255 * 0.9
    im = Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8))
    return im.resize((Wo, Ho), Image.LANCZOS)


def sheet(m: Mesh, views=("front", "side", "back", "three_quarter"), size=420,
          title="", notes=(), ruler=None, style="studio",
          fast: bool = False) -> Image.Image:
    """Contact sheet for critique: several views at the SAME scale + a ruler.

    ruler: unit length in meters to draw tick marks (e.g. head height).
    fast:  preview mode: ss=1 and no cast shadows (see `render`).
    """
    lo, hi = m.bounds()
    center = (lo + hi) / 2
    half = (hi - lo).max() / 2 * 1.12
    tiles = []
    for v in views:
        if v == "game":  # what the player sees: small, then scaled up without smoothing
            small = render(m, v, size // 2, frame=(center, half * 1.15), style=style,
                           line=1.2, ss=3, fast=fast)
            tiles.append(small.resize((size, size), Image.LANCZOS))
        else:
            tiles.append(render(m, v, size, frame=(center, half), style=style, fast=fast))
    head = 46
    foot = 18 + 18 * len(notes)
    S = Image.new("RGB", (size * len(tiles), size + head + foot), (36, 32, 28))
    d = ImageDraw.Draw(S)
    f1, f2 = _font(20), _font(14)
    d.text((12, 12), title or m.name or "MeshCraft", fill=(240, 228, 200), font=f1)
    dims = hi - lo
    d.text((size * len(tiles) - 12, 16), f"{dims[0]:.2f} x {dims[1]:.2f} x {dims[2]:.2f} m · {len(m.f):,} tris",
           fill=(190, 180, 160), font=f2, anchor="ra")
    for i, (v, im) in enumerate(zip(views, tiles)):
        S.paste(im, (i * size, head))
        d.text((i * size + 8, head + 6), v.replace("_", " "), fill=(60, 50, 40), font=f2)
        if ruler and v in ("front", "side", "back"):
            # ticks every `ruler` meters, from the ground (lo.y)
            px_per_m = (size / 2) / half
            y_ground = head + size / 2 + (center[1] - lo[1]) * px_per_m
            n = int(np.ceil(dims[1] / ruler))
            for k in range(n + 1):
                y = y_ground - k * ruler * px_per_m
                d.line([(i * size + size - 26, y), (i * size + size - 12, y)], fill=(120, 40, 30), width=2)
                d.text((i * size + size - 30, y), str(k), fill=(120, 40, 30), font=f2, anchor="rm")
    for j, n in enumerate(notes):
        d.text((12, size + head + 8 + 18 * j), n, fill=(210, 200, 180), font=f2)
    return S


def strip(images, labels, height=420) -> Image.Image:
    """Side-by-side evolution strip (one image per iteration)."""
    ims = [im.resize((int(im.width * height / im.height), height)) for im in images]
    W = sum(i.width for i in ims)
    S = Image.new("RGB", (W, height + 34), (36, 32, 28))
    d = ImageDraw.Draw(S)
    x = 0
    for im, lb in zip(ims, labels):
        S.paste(im, (x, 34))
        d.text((x + im.width // 2, 8), lb, fill=(240, 228, 200), font=_font(16), anchor="ma")
        x += im.width
    return S
