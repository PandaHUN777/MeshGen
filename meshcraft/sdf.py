"""Signed distance fields: the organic side of MeshCraft.

Shapes are plain functions p -> distance, where p has shape (..., 3).
Negative inside, positive outside. Combine them with `union`, `smooth`,
`cut`, then turn them into a Mesh with `mesh()` (surface nets).

    body = scene([
        part(ellipsoid((0, 1.6, 0), (0.1, 0.12, 0.11)), SKIN, name="head"),
        part(capsule((0, 1.0, 0), (0, 1.45, 0), 0.16, 0.13), CLOTH, name="torso"),
    ], k=0.03)
    m = mesh(body, res=0.008)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .mesh import Mesh

SDF = Callable[[np.ndarray], np.ndarray]


# ------------------------------------------------------------- primitives
def sphere(c, r) -> SDF:
    c = np.asarray(c, float)
    return lambda p: np.linalg.norm(p - c, axis=-1) - r


def ellipsoid(c, radii) -> SDF:
    """Good approximation of the ellipsoid distance (Inigo Quilez)."""
    c, r = np.asarray(c, float), np.asarray(radii, float)

    def f(p):
        q = p - c
        k0 = np.linalg.norm(q / r, axis=-1)
        k1 = np.linalg.norm(q / (r * r), axis=-1)
        return k0 * (k0 - 1.0) / np.maximum(k1, 1e-9)
    return f


def capsule(a, b, ra, rb=None) -> SDF:
    """Segment a-b with radius ra at a and rb at b (a tapered limb)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rb = ra if rb is None else rb
    ab = b - a
    L2 = ab @ ab

    def f(p):
        t = np.clip(((p - a) @ ab) / L2, 0, 1)
        return np.linalg.norm(p - (a + t[..., None] * ab), axis=-1) - (ra + (rb - ra) * t)
    return f


def box(c, half, round_=0.0) -> SDF:
    c, h = np.asarray(c, float), np.asarray(half, float) - round_

    def f(p):
        q = np.abs(p - c) - h
        return (np.linalg.norm(np.maximum(q, 0), axis=-1)
                + np.minimum(q.max(-1), 0) - round_)
    return f


def cone_y(base_c, r0, r1, h) -> SDF:
    """Capped cone along +Y from base center: radius r0 at bottom, r1 at top."""
    c = np.asarray(base_c, float)

    def f(p):
        q = p - c
        rr = np.hypot(q[..., 0], q[..., 2])
        y = q[..., 1]
        t = np.clip(y / h, 0, 1)
        side = (rr - (r0 + (r1 - r0) * t)) / np.hypot(1, (r0 - r1) / h)
        return np.maximum(side, np.maximum(-y, y - h))
    return f


# ------------------------------------------------------------ operations
def union(*fs) -> SDF:
    return lambda p: np.min([f(p) for f in fs], axis=0)


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def smooth(*fs, k=0.02) -> SDF:
    def f(p):
        d = fs[0](p)
        for g in fs[1:]:
            d = smin(d, g(p), k)
        return d
    return f


def cut(f, g) -> SDF:
    """f minus g."""
    return lambda p: np.maximum(f(p), -g(p))


def mirror_scene(sc: "Scene") -> "Scene":
    """Mirror every part of a scene across X (keeps colors)."""
    return Scene([Part(mirror_x(p.f), p.color, p.name, p.k) for p in sc.parts], sc.k)


def mirror_x(f) -> SDF:
    """Make f symmetric: model the +X side only."""
    def h(p):
        q = p.copy()
        q[..., 0] = np.abs(q[..., 0])
        return f(q)
    return h


def warp(f, fn) -> SDF:
    """Evaluate f at fn(p): bends, twists, noise."""
    return lambda p: f(fn(p))


def shell(f, gap) -> SDF:
    """Grow f by `gap` meters: the base for clothes that follow the body."""
    return lambda p: f(p) - gap


def slab_y(f, y0=-np.inf, y1=np.inf) -> SDF:
    """Keep only y0 <= y <= y1 (flat cut, e.g. a sleeve or a neckline)."""
    return lambda p: np.maximum(f(p), np.maximum(y0 - p[..., 1], p[..., 1] - y1))


# ----------------------------------------------------------------- scene
@dataclass
class Part:
    f: SDF
    color: tuple
    name: str = ""
    k: float | None = None  # blend radius with what came before


@dataclass
class Scene:
    parts: list = field(default_factory=list)
    k: float = 0.02

    def __call__(self, p):
        d = self.parts[0].f(p)
        for pt in self.parts[1:]:
            k = self.k if pt.k is None else pt.k
            d = smin(d, pt.f(p), k) if k > 0 else np.minimum(d, pt.f(p))
        return d

    def colors(self, p):
        ds = np.stack([pt.f(p) for pt in self.parts])
        idx = ds.argmin(0)
        out = np.array([self.parts[i].color for i in idx], float)
        for i, pt in enumerate(self.parts):  # nested scenes keep their own colors
            if isinstance(pt.f, Scene) and (idx == i).any():
                out[idx == i] = pt.f.colors(p[idx == i])
        return out


def part(f, color, name="", k=None) -> Part:
    return Part(f, tuple(color), name, k)


def scene(parts, k=0.02) -> Scene:
    return Scene(list(parts), k)


# ----------------------------------------------------------- meshing
_EDGES = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7),
          (0, 4), (1, 5), (2, 6), (3, 7)]
_CORNERS = np.array([(i & 1, (i >> 1) & 1, (i >> 2) & 1) for i in range(8)])


def bounds_of(f, lo, hi, res=0.02, pad=0.02):
    """Shrink a search box to where f is negative (coarse scan)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    axes = [np.arange(lo[i], hi[i] + res, res) for i in range(3)]
    P = np.stack(np.meshgrid(*axes, indexing="ij"), -1)
    ins = f(P) < res
    idx = np.argwhere(ins)
    if not len(idx):
        raise ValueError("SDF field has no negative interior in search bounds")
    a = np.array([axes[i][idx[:, i].min()] for i in range(3)]) - pad
    b = np.array([axes[i][idx[:, i].max()] for i in range(3)]) + pad
    return a, b


def mesh(f, lo=(-1, -0.05, -1), hi=(1, 2.1, 1), res=0.01, color=None, smooth_iter=1,
         max_cells: int = 4_000_000) -> Mesh:
    """Polygonize an SDF with surface nets.

    lo/hi: search box (it is tightened automatically).
    res: cell size in meters. 0.01 = 1 cm.
    color: a Scene gives per-part colors automatically; or a fixed rgb tuple.
    max_cells: refuse grids above this many cells so a too-fine `res` fails
    with a clear error instead of exhausting memory.
    """
    lo, hi = bounds_of(f, lo, hi, res=max(res * 3, 0.015), pad=res * 3)
    axes = [np.arange(lo[i], hi[i] + res, res) for i in range(3)]
    nx, ny, nz = (len(a) for a in axes)
    cells = (nx - 1) * (ny - 1) * (nz - 1)
    if cells > max_cells:
        raise ValueError(
            f"SDF grid would be {cells:,} cells ({nx} x {ny} x {nz}) at "
            f"res={res:g} m, above max_cells={max_cells:,}. Use a coarser res "
            f"(about {res * (cells / max_cells) ** (1 / 3):.4g} m or larger) "
            "or a tighter lo/hi box."
        )
    P = np.stack(np.meshgrid(*axes, indexing="ij"), -1)
    d = f(P)
    org = np.array([axes[0][0], axes[1][0], axes[2][0]])

    # corner values per cell: (nx-1, ny-1, nz-1, 8)
    cv = np.stack([d[cx:nx - 1 + cx, cy:ny - 1 + cy, cz:nz - 1 + cz] for cx, cy, cz in _CORNERS], -1)
    acc = np.zeros(cv.shape[:3] + (3,))
    cnt = np.zeros(cv.shape[:3])
    for i, j in _EDGES:
        a, b = cv[..., i], cv[..., j]
        m = (a < 0) != (b < 0)
        t = np.where(m, a / np.where(m, a - b, 1), 0)
        pa, pb = _CORNERS[i], _CORNERS[j]
        acc += m[..., None] * (pa + t[..., None] * (pb - pa))
        cnt += m
    active = cnt > 0
    ids = -np.ones(cnt.shape, np.int64)
    ids[active] = np.arange(active.sum())
    cell = np.argwhere(active)
    verts = org + (cell + acc[active] / cnt[active][:, None]) * res

    quads = []
    ins = d < 0
    # x-edges: cells (i, j-1..j, k-1..k)
    for axis in range(3):
        sl0 = [slice(None)] * 3
        sl1 = [slice(None)] * 3
        sl0[axis] = slice(0, -1)
        sl1[axis] = slice(1, None)
        flip = ins[tuple(sl0)] != ins[tuple(sl1)]
        e = np.argwhere(flip)
        u, w = [a for a in range(3) if a != axis]
        e = e[(e[:, u] > 0) & (e[:, w] > 0) & (e[:, u] < d.shape[u] - 1) & (e[:, w] < d.shape[w] - 1)]
        if not len(e):
            continue
        def c(du, dw):
            q = e.copy()
            q[:, u] -= du
            q[:, w] -= dw
            return ids[q[:, 0], q[:, 1], q[:, 2]]
        quads.append(np.stack([c(1, 1), c(0, 1), c(0, 0), c(1, 0)], 1))
    q = np.vstack(quads)
    q = q[(q >= 0).all(1)]
    tris = np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])

    for _ in range(smooth_iter):
        verts = _relax(verts, tris, f, res)

    # orient outward with the field gradient
    cen = verts[tris].mean(1)
    n = np.cross(verts[tris[:, 1]] - verts[tris[:, 0]], verts[tris[:, 2]] - verts[tris[:, 0]])
    g = gradient(f, cen, res * 0.5)
    bad = (n * g).sum(1) < 0
    tris[bad] = tris[bad][:, ::-1]

    if isinstance(f, Scene) and color is None:
        cols = f.colors(cen)
    else:
        cols = color or (0.8, 0.8, 0.8)
    return Mesh(verts, tris, cols)


def gradient(f, p, h=1e-3):
    e = np.eye(3) * h
    return np.stack([f(p + e[i]) - f(p - e[i]) for i in range(3)], -1) / (2 * h)


def _relax(v, t, f, res):
    """Laplacian smoothing, then project back onto the surface."""
    n = len(v)
    acc = np.zeros_like(v)
    cnt = np.zeros(n)
    for a, b in ((0, 1), (1, 2), (2, 0)):
        np.add.at(acc, t[:, a], v[t[:, b]])
        np.add.at(cnt, t[:, a], 1)
    v = 0.5 * v + 0.5 * acc / np.maximum(cnt, 1)[:, None]
    for _ in range(2):
        d = f(v)
        g = gradient(f, v, res * 0.25)
        gl = np.maximum((g * g).sum(1), 1e-12)
        v = v - (d / gl)[:, None] * g
    return v
