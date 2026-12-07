"""Procedural scenery: islands, vegetation, rocks, villages.

The visual language comes from the RTS "Ascensão das Seitas": low-poly
cushions of foliage, layered stone cliffs, flat painted ground, warm sun.
Everything is seeded: the same seed always gives the same world.
"""
from __future__ import annotations

import numpy as np

from . import prims as P
from .mesh import Mesh
from .noise import Rng, fbm


def hx(c: int):
    """0xRRGGBB -> (r, g, b) in 0..1."""
    return ((c >> 16) & 255) / 255, ((c >> 8) & 255) / 255, (c & 255) / 255


def mix(a, b, t):
    t = np.clip(t, 0, 1)
    return np.asarray(a) * (1 - np.asarray(t)[..., None]) + np.asarray(b) * np.asarray(t)[..., None]


# ------------------------------------------------------------- building blocks
def _ico(sub=1):
    t = (1 + 5 ** 0.5) / 2
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
         (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2),
         (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5),
         (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    v = [np.array(p, float) / np.linalg.norm(p) for p in v]
    for _ in range(sub):
        cache, nf = {}, []

        def mid(a, b):
            k = (min(a, b), max(a, b))
            if k not in cache:
                p = v[a] + v[b]
                v.append(p / np.linalg.norm(p))
                cache[k] = len(v) - 1
            return cache[k]
        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            nf += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        f = nf
    return np.array(v), np.array(f)


_ICO = _ico(1)


def blob(c, r, palette, rng: Rng, speckle=None, jitter=0.18) -> Mesh:
    """Faceted cushion (foliage, rock, cloud). Colors by facing: dark below, light on top."""
    v, f = _ICO
    v = v * (1 + rng.r.uniform(-jitter, jitter, (len(v), 1)))
    m = Mesh(v * np.asarray(r, float) + np.asarray(c, float), f)
    ny = m.face_normals()[:, 1]
    cols = np.where(ny[:, None] > 0.45, palette[2], np.where(ny[:, None] > -0.2, palette[1], palette[0]))
    if speckle is not None:
        col, p = speckle
        cols = np.where((rng.r.random(len(f)) < p)[:, None] & (ny[:, None] > 0), col, cols)
    m.c = np.asarray(cols, float)
    return m


def bezier(ctrl, n=8):
    c = np.asarray(ctrl, float)
    t = np.linspace(0, 1, n + 1)[:, None]
    u = 1 - t
    return c[0] * u ** 3 + 3 * c[1] * u * u * t + 3 * c[2] * u * t * t + c[3] * t ** 3


def tree(seed: int, cherry=False) -> Mesh:
    """Bonsai-like tree: S-curved trunk, roots, 3-4 branches, foliage cushions."""
    r = Rng(seed)
    bark = hx(0x6e4a3a) if cherry else hx(0x7a5232)
    leaf = ([hx(0xb0607e), hx(0xcf8aa2), hx(0xe8b9c6)] if cherry
            else [hx(0x2b4220), hx(0x41592a), hx(0x5f7a35)])
    spk = (hx(0xffffff), 0.12) if cherry else None
    h = r.range(2.4, 3.2)
    s = -1 if r.f() < 0.5 else 1
    ctrl = [(0, 0, 0), (s * r.range(0.3, 0.6), h * 0.35, r.range(-0.3, 0.3)),
            (-s * r.range(0.3, 0.7), h * 0.7, r.range(-0.3, 0.3)), (r.range(-0.3, 0.3), h, r.range(-0.3, 0.3))]
    spine = bezier(ctrl)
    parts = [P.tube(spine, np.linspace(0.32, 0.13, len(spine)), 7, bark)]
    for k in range(3):
        a = k / 3 * 2 * np.pi + r.f()
        d = np.array([np.cos(a), 0, np.sin(a)])
        parts.append(P.tube([(0, 0.35, 0), d * 0.45 + (0, 0.1, 0), d * 0.75 - (0, 0.05, 0)], [0.14, 0.09, 0.05], 5, bark))

    def cushion(c, rx):
        for _ in range(6):
            a, d = r.f() * 2 * np.pi, r.range(0.2, 0.6) * rx
            sz = r.range(0.45, 0.7) * rx
            parts.append(blob(np.asarray(c) + (np.cos(a) * d, r.range(-0.1, 0.2), np.sin(a) * d),
                              (sz, sz * 0.5, sz), leaf, r, spk))
    cushion(spine[-1] + (0, 0.3, 0), 1.6)
    nb = 3 + int(r.f() * 2)
    for g in range(nb):
        t = r.range(0.5, 0.85)
        base = bezier(ctrl, 100)[int(t * 100)]
        a = g / nb * 2 * np.pi + r.f() * 0.8
        tip = base + (np.cos(a) * r.range(1.2, 1.8), r.range(0.2, 0.6), np.sin(a) * r.range(1.2, 1.8))
        parts.append(P.tube([base, (base + tip) / 2 + (0, 0.25, 0), tip], [0.11, 0.08, 0.05], 5, bark))
        cushion(tip + (0, 0.15, 0), r.range(0.9, 1.25))
    return Mesh.join(parts)


def pine(seed: int) -> Mesh:
    """Tall conifer: stacked cones, slightly leaning."""
    r = Rng(seed)
    h = r.range(4.0, 6.0)
    parts = [P.cylinder(0.16, h * 0.4, 6, hx(0x5a3a22))]
    greens = [hx(0x1f3a2a), hx(0x2c4d34), hx(0x3d6340)]
    for i in range(4):
        y = h * (0.22 + 0.19 * i)
        w = (1.5 - 0.3 * i) * r.range(0.9, 1.1)
        parts.append(P.cone(w, h * 0.32, 7, greens[i % 3]).rotate("y", r.range(0, 60)).move(0, y, 0))
    return Mesh.join(parts).rotate("z", r.range(-4, 4))


def bamboo(seed: int) -> Mesh:
    r = Rng(seed)
    parts = []
    for _ in range(9):
        base = np.array([r.range(-1, 1), 0, r.range(-1, 1)])
        h = r.range(4.0, 6.5)
        inc = np.array([r.range(-0.12, 0.12), 1, r.range(-0.12, 0.12)])
        inc = inc / np.linalg.norm(inc) * h
        n = int(h / 0.5)
        for k in range(n):  # alternating node colors
            a, b = base + inc * k / n, base + inc * (k + 1) / n
            parts.append(P.tube([a, b], [0.07 - 0.02 * k / n] * 2, 6, hx(0x93b23c) if k % 2 else hx(0x6f8a2a)))
        for _ in range(10):
            p = base + inc * r.range(0.45, 1.0)
            a = r.f() * 2 * np.pi
            d = np.array([np.cos(a), r.range(-0.5, 0.1), np.sin(a)])
            side = np.cross(d, [0, 1, 0])
            side = side / (np.linalg.norm(side) + 1e-9) * 0.08
            col = hx(0x7aa830) if r.f() < 0.5 else hx(0xa8c94a)
            tip = p + d * r.range(0.5, 0.8)
            parts.append(Mesh([p + side, p - side, tip], [(0, 1, 2), (0, 2, 1)], col))
    return Mesh.join(parts)


def rocks(seed: int, standing=False) -> Mesh:
    r = Rng(seed)
    tones = [hx(0x5f5d52), hx(0x75735f), hx(0x939080)]
    parts = []
    if standing:
        parts.append(blob((0, 0.9, 0), (0.38, 0.95, 0.28), tones, r, jitter=0.12))
    for _ in range(1 if standing else 2 + int(r.f() * 2)):
        s = r.range(0.35, 0.8)
        parts.append(blob((r.range(-0.6, 0.6), s * 0.35, r.range(-0.6, 0.6)), (s, s * 0.7, s * 0.85), tones, r))
    return Mesh.join(parts)


def cloud(seed: int) -> Mesh:
    r = Rng(seed)
    pal = [hx(0xd9dfe6), hx(0xeef2f6), hx(0xffffff)]
    return Mesh.join([blob((r.range(-3, 3), r.range(-0.3, 0.5), r.range(-1.2, 1.2)),
                           (s := r.range(1.2, 2.2), s * 0.6, s), pal, r, jitter=0.1) for _ in range(7)])


def roof(w, d, h, color, segs=4, curve=0.25) -> Mesh:
    """Hip roof with upturned eaves (a 4-sided lathe stretched to w x d)."""
    prof = [(1.0, curve * 0.35), (0.97, 0.0), (0.8, 0.18), (0.5, 0.55), (0.22, 0.85), (0.0, 1.0)]
    return P.lathe(prof, segs, color).rotate("y", 45).scale(w * 0.72, h, d * 0.72)


def house(seed: int) -> Mesh:
    """Village house: stone plinth, red pillars, plaster walls, grey or green tiled roof."""
    r = Rng(seed)
    w, d = r.range(2.6, 3.6), r.range(2.2, 2.8)
    hw = r.range(1.4, 1.8)
    tile = r.pick([hx(0x5a5f63), hx(0x4b5052), hx(0x3f6b45)])
    parts = [P.box(w + 0.5, 0.3, d + 0.5, hx(0x8d8a80)).move(0, 0.15, 0),
             P.box(w, hw, d, hx(0xe3dcc8)).move(0, 0.3 + hw / 2, 0),
             P.box(0.7, 1.1, 0.06, hx(0x5a2a1e)).move(0, 0.85, d / 2 + 0.01)]
    for sx in (-1, 1):
        for sz in (-1, 1):
            parts.append(P.cylinder(0.09, hw, 8, hx(0x9b2a20)).move(sx * w / 2, 0.3, sz * d / 2))
        parts.append(P.box(0.6, 0.5, 0.05, hx(0x6e3b2a)).move(sx * w * 0.28, 0.3 + hw * 0.6, d / 2 + 0.01))
    parts.append(roof(w + 1.1, d + 1.1, r.range(1.1, 1.5), tile).move(0, 0.3 + hw - 0.05, 0))
    return Mesh.join(parts)


def tower(seed: int) -> Mesh:
    r = Rng(seed)
    h = r.range(4.5, 6.0)
    body = P.lathe([(1.0, 0), (0.92, h * 0.5), (0.85, h)], 10, hx(0x8f9089))
    return Mesh.join([body, P.cylinder(1.05, 0.25, 10, hx(0x6e7268)).move(0, h, 0),
                      roof(2.8, 2.8, 1.6, hx(0x3f6b45), segs=8, curve=0.3).move(0, h + 0.2, 0)])


def pagoda(tiers=5, base=4.2, taper=0.82, story=1.55) -> Mesh:
    parts = [P.box(base * 1.35, 0.5, base * 1.35, hx(0x9e9b92)).move(0, 0.25, 0)]
    y, w = 0.5, base
    for _ in range(tiers):
        core = w * 0.7
        parts.append(P.box(core, story * 0.75, core, hx(0xe3dcc8)).move(0, y + story * 0.375, 0))
        for sx in (-1, 1):
            for sz in (-1, 1):
                parts.append(P.cylinder(0.1, story * 0.75, 8, hx(0x9b2a20)).move(sx * core / 2, y, sz * core / 2))
        parts.append(roof(w * 1.15, w * 1.15, 0.75, hx(0x3f6b45)).move(0, y + story * 0.76, 0))
        y += story * 0.95
        w *= taper
    parts.append(P.lathe([(0.1, 0), (0.2, 0.3), (0.05, 0.45), (0.15, 0.6), (0.04, 0.8), (0, 1.4)], 10,
                         hx(0xd8a63c)).move(0, y + 0.1, 0))
    return Mesh.join(parts)


# ------------------------------------------------------------------- island
class Island:
    """A seeded island: border, height, ground colors, paths, ponds, cliffs.

    Units are meters, Y up, sea level y = 0.
    """

    def __init__(self, seed=1, radius=60.0, rings=170, slices=560):
        self.seed, self.R, self.rings, self.slices = seed, radius, rings, slices
        self.rng = Rng(seed)
        self.paths: list[np.ndarray] = []
        self.ponds: list[tuple[np.ndarray, float]] = []
        self.flat: list[tuple[np.ndarray, float]] = []   # building pads

    def border(self, a):
        s = self.seed
        return self.R * (0.9 + 0.22 * (fbm(np.cos(a) * 1.6 + 7 + s, np.sin(a) * 1.6 + 7) - 0.45)
                         + 0.09 * (fbm(np.cos(a) * 5 + 31, np.sin(a) * 5 + 31 + s) - 0.5))

    def inside(self, x, z, margin=0.0):
        return np.hypot(x, z) < self.border(np.arctan2(z, x)) - margin

    def height(self, x, z):
        x, z = np.asarray(x, float), np.asarray(z, float)
        rr = np.hypot(x, z) / np.maximum(self.border(np.arctan2(z, x)), 1e-6)
        h = 0.6 + 2.6 * fbm(x * 0.025, z * 0.025, self.seed + 5, 4) * (1 - np.clip(rr, 0, 1) ** 4)
        for c, rad in self.flat + [(c, r * 1.4) for c, r in self.ponds]:
            d = np.hypot(x - c[0], z - c[1])
            t = np.clip((d - rad) / 4.0, 0, 1)
            target = 0.6 + 2.6 * fbm(c[0] * 0.025, c[1] * 0.025, self.seed + 5, 4) * 0.9
            h = h * t + target * (1 - t)
        for c, rad in self.ponds:
            d = np.hypot(x - c[0], z - c[1])
            h = h - 0.6 * np.clip(1 - d / rad, 0, 1) ** 0.5
        return h

    def path_dist(self, x, z):
        d = np.full(np.shape(x), np.inf)
        for pl in self.paths:
            for a, b in zip(pl[:-1], pl[1:]):
                ab = b - a
                t = np.clip(((x - a[0]) * ab[0] + (z - a[1]) * ab[1]) / (ab @ ab), 0, 1)
                d = np.minimum(d, np.hypot(x - a[0] - t * ab[0], z - a[1] - t * ab[1]))
        return d

    def add_path(self, pts, n=40):
        """Smooth path through control points (x, z) - Catmull-Rom."""
        p = np.asarray(pts, float)
        p = np.vstack([p[0], p, p[-1]])
        out = []
        for i in range(1, len(p) - 2):
            for t in np.linspace(0, 1, n, endpoint=False):
                t2, t3 = t * t, t * t * t
                out.append(0.5 * ((2 * p[i]) + (-p[i - 1] + p[i + 1]) * t
                                  + (2 * p[i - 1] - 5 * p[i] + 4 * p[i + 1] - p[i + 2]) * t2
                                  + (-p[i - 1] + 3 * p[i] - 3 * p[i + 1] + p[i + 2]) * t3))
        out.append(p[-2])
        self.paths.append(np.array(out))

    def occupied(self, x, z, clearance):
        if self.path_dist(np.array([x]), np.array([z]))[0] < clearance + 1.2:
            return True
        for c, r in self.ponds + self.flat:
            if np.hypot(x - c[0], z - c[1]) < r + clearance:
                return True
        return False

    # ------------------------------------------------------------- meshes
    def ground(self) -> Mesh:
        A = np.linspace(0, 2 * np.pi, self.slices, endpoint=False)
        T = np.linspace(0, 1, self.rings + 1) ** 0.85
        rb = self.border(A)
        X = np.outer(T, np.cos(A) * rb)
        Z = np.outer(T, np.sin(A) * rb)
        Y = self.height(X, Z)
        v = np.stack([X, Y, Z], -1).reshape(-1, 3)
        S = self.slices
        f = []
        for i in range(self.rings):
            for j in range(S):
                a, b = i * S + j, i * S + (j + 1) % S
                c, d = b + S, a + S
                f += [(a, c, b), (a, d, c)] if i else [(a, d, c)]
        m = Mesh(v, f).outward()
        cen = m.v[m.f].mean(1)
        m.c = self.ground_color(cen[:, 0], cen[:, 2], cen[:, 1])
        return m.named("ground").shade_smooth()

    def ground_color(self, x, z, y):
        s = self.seed
        greens = np.array([hx(0x55782a), hx(0x6b8c32), hx(0x86a33e), hx(0xa3b452)])
        n = fbm(x * 0.12, z * 0.12, s + 9)
        k = np.clip((n - 0.25) / 0.5, 0, 0.999) * 3
        i = k.astype(int)
        c = mix(greens[i], greens[np.minimum(i + 1, 3)], (k - i) ** 2)
        c = mix(c, hx(0xb2a85a), (fbm(x * 0.05 + 40, z * 0.05, s + 11) - 0.55) * 2)
        # flowers
        fl = (fbm(x * 1.7, z * 1.7, s + 13) > 0.8)
        c = np.where(fl[:, None], mix(c, hx(0xf0e6c8), 0.3), c)
        # paths: packed earth with stones
        pd = self.path_dist(x, z)
        stone = fbm(x * 2.2, z * 2.2, s + 17) > 0.5
        dirt = np.where(stone[:, None], hx(0xb9ab8a), hx(0x9c8a66))
        c = np.where((pd < 1.1)[:, None], dirt, np.where((pd < 1.6)[:, None], mix(c, hx(0xb5a271), 0.6), c))
        # pond rims and beds
        for (pc, pr) in self.ponds:
            d = np.hypot(x - pc[0], z - pc[1])
            c = np.where(((d > pr) & (d < pr + 1.0))[:, None], hx(0xd8cba0), c)
        # beach near the edge
        rr = np.hypot(x, z) / self.border(np.arctan2(z, x))
        c = np.where((rr > 0.965)[:, None], hx(0xd9c99a), c)
        return c

    def cliffs(self) -> Mesh:
        A = np.linspace(0, 2 * np.pi, self.slices + 1)
        rb = self.border(A)
        top = np.stack([np.cos(A) * rb, self.height(np.cos(A) * rb, np.sin(A) * rb), np.sin(A) * rb], 1)
        parts = []
        rng = Rng(self.seed + 3)
        for j in range(self.slices):
            a, b = top[j], top[j + 1]
            ha, hb = 3.0 + rng.f() * 1.5, 3.0 + rng.f() * 1.5
            out = np.array([a[0] + b[0], 0, a[2] + b[2]]) * 0.04
            layers = [(0.0, 0.8, hx(0x5f7d2c)), (0.8, 0.45 * ha, hx(0x9a9d90) if j % 2 else hx(0x8c8f84)),
                      (0.45 * ha, ha + 0.6, hx(0x6e7268))]
            for y0, y1, col in layers:
                o0, o1 = out * (y0 / 4), out * (y1 / 4)
                q = [a - (0, y0, 0) + o0, b - (0, y0, 0) + o0, b - (0, y1, 0) + o1, a - (0, y1, 0) + o1]
                parts.append(Mesh(q, [(0, 1, 2), (0, 2, 3)], col))
        m = Mesh.join(parts)
        # make sure faces look outward
        n, cen = m.face_normals(), m.v[m.f].mean(1)
        bad = (n[:, 0] * cen[:, 0] + n[:, 2] * cen[:, 2]) < 0
        m.f[bad] = m.f[bad][:, ::-1]
        return m

    def water(self) -> Mesh:
        """Sea disc + pond surfaces. Shallow water near the coast is lighter."""
        A = np.linspace(0, 2 * np.pi, 240, endpoint=False)
        rings = np.array([0.85, 0.97, 1.02, 1.12, 1.3, 1.7, 2.6, 4.0, 8.0])
        S = len(A)
        # One shared center vertex instead of a ring of coincident duplicates.
        v = [(0.0, -0.9, 0.0)]
        for rr in rings:
            v.extend(np.stack([rr * np.cos(A) * self.R, np.full(S, -0.9),
                               rr * np.sin(A) * self.R], -1))
        v = np.asarray(v, float)
        f = [(0, 1 + (j + 1) % S, 1 + j) for j in range(S)]
        for i in range(len(rings) - 1):
            for j in range(S):
                a, b = 1 + i * S + j, 1 + i * S + (j + 1) % S
                f += [(a, b + S, b), (a, a + S, b + S)]
        m = Mesh(v, f)
        cen = m.v[m.f].mean(1)
        d = np.hypot(cen[:, 0], cen[:, 2]) / self.border(np.arctan2(cen[:, 2], cen[:, 0]))
        m.c = mix(hx(0x3fa6b5), hx(0x1f5e78), np.clip((d - 1.0) / 0.6, 0, 1))
        far = np.clip((d - 2.0) / 3.0, 0, 1)
        m.c = mix(m.c, hx(0x2f6f8a), far)
        ponds = []
        for c, r in self.ponds:
            disc = P.lathe([(r * 1.02, 0), (0, 0)], 28, hx(0x7cc6d6), cap=False)
            ponds.append(disc.move(c[0], self._pond_level(c, r), c[1]))
        w = Mesh.join([m.named("sea").shade_smooth()] + ponds)
        down = w.face_normals()[:, 1] < 0
        w.f[down] = w.f[down][:, ::-1]
        return w

    def _pond_level(self, c, r):
        return float(self.height(np.array(c[0] + r * 1.05), np.array(c[1]))) - 0.12
