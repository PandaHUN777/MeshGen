"""Geometric checks: numbers the agent reads next to the renders."""
from __future__ import annotations

import numpy as np

from .mesh import Mesh


def report(m: Mesh, expect: dict | None = None) -> dict:
    """Facts about a mesh, plus pass/fail for expected ranges.

    expect: {"height": (1.6, 1.9), "width": (0.4, 0.8), ...} in meters.
    Keys resolve against `size_m` first, then the top-level numeric facts.
    An unknown key is reported as a failed check, not raised as an error.
    """
    if len(m.v) == 0 or len(m.f) == 0:
        raise ValueError("empty mesh")
    lo, hi = m.bounds()
    dims = hi - lo
    # weld by position to count open edges and loose parts
    key = np.round(m.v, 5)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    f = inv.reshape(-1)[m.f]
    e = np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
    _, ec = np.unique(e, axis=0, return_counts=True)
    parts = _components(f, inv.max() + 1)
    tri = m.v[m.f]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
    ground_y = _round(lo[1], 3)
    height = float(dims[1])
    r = {
        "triangles": int(len(m.f)),
        "size_m": {"width": _round(dims[0], 3), "height": _round(height, 3),
                   "depth": _round(dims[2], 3)},
        "ground_y": ground_y,
        "open_edges": int((ec == 1).sum()),
        "nonmanifold_edges": int((ec > 2).sum()),
        "parts": int(parts),
        "degenerate_tris": int((area < 1e-10).sum()),
        "colors": int(len(np.unique(np.round(m.c, 3), axis=0))),
        "ground_contact_ok": bool(abs(ground_y) <= 0.005),
        "aspect_ratios": {
            "w_over_h": _round(dims[0] / height, 3) if height > 1e-9 else 0.0,
            "d_over_h": _round(dims[2] / height, 3) if height > 1e-9 else 0.0,
        },
        "center_of_mass": _center_of_mass(tri, area),
        "symmetry_x_error": _symmetry_x_error(m.v, lo, hi),
        "checks": {},
    }
    for k, bounds in (expect or {}).items():
        found, val = _expect_value(r, k)
        if not found or val is None:
            shown = list(bounds) if isinstance(bounds, (tuple, list)) else bounds
            error = "unknown check key" if not found else "non-numeric check key"
            r["checks"][k] = {"value": None, "range": shown, "ok": False,
                              "error": error}
            continue
        try:
            a, b = bounds
        except (TypeError, ValueError):
            r["checks"][k] = {"value": val, "range": bounds, "ok": False,
                              "error": "range must be (low, high)"}
            continue
        r["checks"][k] = {"value": val, "range": [a, b], "ok": bool(a <= val <= b)}
    return r


def _round(value, ndigits: int) -> float:
    """Round a float, normalizing -0.0 to 0.0 so reports compare cleanly."""
    out = round(float(value), ndigits)
    return 0.0 if out == 0 else out


def _center_of_mass(tri: np.ndarray, area: np.ndarray):
    """Area-weighted average of the triangle centroids, rounded to 4 decimals."""
    centroids = tri.mean(1)
    weights = area if float(area.sum()) > 1e-12 else np.ones(len(area))
    com = (centroids * weights[:, None]).sum(0) / float(weights.sum())
    return [_round(x, 4) for x in com]


def _symmetry_x_error(v: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    """How far the vertex centroid sits from the bounding box X center.

    A cheap, deterministic mirror-symmetry proxy: 0.0 means the mass is
    centered in X; a positive value means it leans to one side.
    """
    center_x = (float(lo[0]) + float(hi[0])) / 2
    return _round(abs(float(v[:, 0].mean()) - center_x), 4)


def _expect_value(r: dict, key):
    """(found, numeric value) for an EXPECT key; value is None when non-numeric."""
    if key in r["size_m"]:
        val = r["size_m"][key]
    elif key in r:
        val = r[key]
    else:
        return False, None
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        return True, None
    return True, float(val) if isinstance(val, (float, np.floating)) else int(val)


def _components(f, n):
    parent = np.arange(n)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b, c in f:
        ra, rb, rc = find(a), find(b), find(c)
        parent[rb] = ra
        parent[find(rc)] = ra
    used = np.unique(f)
    return len({find(x) for x in used})


def penetration(outer: Mesh, inner_sdf, tol=0.001) -> dict:
    """Layer check: vertices of an outer layer (clothes) that sit inside an
    inner one (body). Any hit means the body pokes through the cloth."""
    v = outer.v[np.unique(outer.f)]
    d = inner_sdf(v)
    bad = d < -tol
    r = {"vertices": int(len(d)), "inside": int(bad.sum()),
         "worst_mm": round(float(-d.min() * 1000), 1) if bad.any() else 0.0}
    if bad.any():
        lo, hi = v[bad].min(0), v[bad].max(0)
        r["where"] = {"from": np.round(lo, 3).tolist(), "to": np.round(hi, 3).tolist()}
    return r
