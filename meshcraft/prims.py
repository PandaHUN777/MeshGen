"""Parametric primitives: hard-surface building blocks.

Every function returns a closed Mesh centered as documented, Y up.
"""
from __future__ import annotations

import numpy as np

from .mesh import Mesh


def box(w=1.0, h=1.0, d=1.0, color=(0.8, 0.8, 0.8)) -> Mesh:
    """Axis-aligned box centered at the origin."""
    x, y, z = w / 2, h / 2, d / 2
    v = [(-x, -y, -z), (x, -y, -z), (x, y, -z), (-x, y, -z),
         (-x, -y, z), (x, -y, z), (x, y, z), (-x, y, z)]
    f = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
         (3, 7, 6), (3, 6, 2), (0, 4, 7), (0, 7, 3), (1, 2, 6), (1, 6, 5)]
    return Mesh(v, f, color).outward()


def lathe(profile, segments=32, color=(0.8, 0.8, 0.8), cap=True) -> Mesh:
    """Revolve a profile [(radius, y), ...] (bottom to top) around the Y axis.

    Radius 0 at the ends closes the shape with a single shared pole vertex;
    otherwise `cap` adds flat caps.
    """
    prof = np.asarray(profile, float)
    n, s = len(prof), segments
    ang = np.linspace(0, 2 * np.pi, s, endpoint=False)
    sin, cos = np.sin(ang), np.cos(ang)
    v: list = []
    rows: list[tuple[str, int]] = []
    for rad, yy in prof:
        if rad <= 1e-9:
            # One shared pole vertex instead of `segments` coincident ones.
            rows.append(("pole", len(v)))
            v.append((0.0, float(yy), 0.0))
        else:
            rows.append(("ring", len(v)))
            v.extend(np.stack([rad * sin, np.full(s, yy), rad * cos], -1))
    f = []
    for i in range(n - 1):
        (kind0, r0), (kind1, r1) = rows[i], rows[i + 1]
        if kind0 == "ring" and kind1 == "ring":
            for j in range(s):
                a, b = r0 + j, r0 + (j + 1) % s
                c, d = r1 + j, r1 + (j + 1) % s
                f += [(a, b, d), (a, d, c)]
        elif kind0 == "pole" and kind1 == "ring":
            # Fan from the bottom pole up to the first ring (no zero-area tris).
            f += [(r0, r1 + (j + 1) % s, r1 + j) for j in range(s)]
        elif kind0 == "ring" and kind1 == "pole":
            # Fan from the last real ring up to the top pole.
            f += [(r0 + j, r0 + (j + 1) % s, r1) for j in range(s)]
        # pole-to-pole edges carry no surface: skip them.
    if cap:
        kind, r = rows[0]
        if kind == "ring":
            v.append((0.0, float(prof[0, 1]), 0.0))
            ci = len(v) - 1
            f += [(ci, r + (j + 1) % s, r + j) for j in range(s)]
        kind, r = rows[-1]
        if kind == "ring":
            v.append((0.0, float(prof[-1, 1]), 0.0))
            ci = len(v) - 1
            f += [(ci, r + j, r + (j + 1) % s) for j in range(s)]
    return Mesh(v, f, color).outward()


def cylinder(r=0.5, h=1.0, segments=24, color=(0.8, 0.8, 0.8)) -> Mesh:
    """Cylinder standing on y=0."""
    return lathe([(r, 0), (r, h)], segments, color)


def cone(r=0.5, h=1.0, segments=24, color=(0.8, 0.8, 0.8)) -> Mesh:
    return lathe([(r, 0), (0, h)], segments, color)


def sphere(r=0.5, segments=24, rings=16, color=(0.8, 0.8, 0.8)) -> Mesh:
    t = np.linspace(np.pi, 0, rings + 1)
    return lathe([(r * np.sin(a), r * np.cos(a)) for a in t], segments, color)


def torus(R=0.5, r=0.1, segments=32, sides=12, color=(0.8, 0.8, 0.8)) -> Mesh:
    """Torus lying in the XZ plane."""
    u = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    w = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    U, W = np.meshgrid(u, w, indexing="ij")
    rr = R + r * np.cos(W)
    v = np.stack([rr * np.sin(U), r * np.sin(W), rr * np.cos(U)], -1).reshape(-1, 3)
    f = []
    for i in range(segments):
        for j in range(sides):
            a = i * sides + j
            b = ((i + 1) % segments) * sides + j
            c = ((i + 1) % segments) * sides + (j + 1) % sides
            d = i * sides + (j + 1) % sides
            f += [(a, c, b), (a, d, c)]
    return Mesh(v, f, color).outward()


def tube(path, radius, sides=12, color=(0.8, 0.8, 0.8)) -> Mesh:
    """Sweep a circle along a polyline. `radius` is a float or one value per point."""
    p = np.asarray(path, float).reshape(-1, 3)
    rad = np.broadcast_to(np.asarray(radius, float), (len(p),))
    if len(p) > 1:
        # Coincident consecutive points make np.gradient divide by zero.
        keep = [0]
        for i in range(1, len(p)):
            if np.linalg.norm(p[i] - p[keep[-1]]) >= 1e-12:
                keep.append(i)
        p, rad = p[keep], rad[keep]
    if len(p) < 2:
        raise ValueError("tube path needs at least 2 distinct points")
    t = np.gradient(p, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    ref = np.array([0, 1, 0]) if abs(t[0, 1]) < 0.9 else np.array([1, 0, 0])
    rows, n1 = [], None
    for i in range(len(p)):
        # parallel transport frame (no twisting)
        n1 = np.cross(ref, t[i]) if n1 is None else n1 - t[i] * (n1 @ t[i])
        n1 /= np.linalg.norm(n1)
        n2 = np.cross(t[i], n1)
        a = np.linspace(0, 2 * np.pi, sides, endpoint=False)[:, None]
        rows.append(p[i] + rad[i] * (np.cos(a) * n1 + np.sin(a) * n2))
    v = np.vstack(rows)
    f = []
    for i in range(len(p) - 1):
        for j in range(sides):
            a, b = i * sides + j, i * sides + (j + 1) % sides
            f += [(a, b + sides, b), (a, a + sides, b + sides)]
    v = list(v) + [p[0], p[-1]]
    c0, c1 = len(v) - 2, len(v) - 1
    last = (len(p) - 1) * sides
    f += [(c0, j, (j + 1) % sides) for j in range(sides)]
    f += [(c1, last + (j + 1) % sides, last + j) for j in range(sides)]
    return Mesh(v, f, color).outward()
