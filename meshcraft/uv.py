"""Pure-NumPy UV generation: per-face box (triplanar) projection.

Most game assets here are built from hard-surface primitives, so a box
projection is the cheapest useful UV layout: every triangle is projected on
the plane perpendicular to its dominant normal axis, which gives continuous
UVs across each flat face and readable texel density without any unwrapping.
"""
from __future__ import annotations

import numpy as np

__all__ = ["box_uv"]

# Dominant normal axis -> (u axis, v axis, axis whose sign flips the mapping).
# X faces use (z, y), Y faces use (x, z), Z faces use (x, y). Flipping one
# component for back-facing sides keeps textures unmirrored between the two
# sides of a box.
_PROJECTION = ((2, 1, 0), (0, 2, 1), (0, 1, 2))


def box_uv(v, f, scale: float = 1.0) -> np.ndarray:
    """Per-corner UVs from a box projection.

    Parameters
    ----------
    v : (N, 3) array
        Vertex positions.
    f : (F, 3) array
        Triangle vertex indices.
    scale : float
        World-to-UV multiplier (e.g. ``10.0`` for a 10x tiled texture).

    Returns
    -------
    (F * 3, 2) float32 array
        One (u, v) pair per triangle corner, in face order. The result is
        always finite: degenerate faces fall back to the X plane and
        non-finite inputs are sanitized.

    The dominant axis of each face normal picks the projection plane:
    ``X -> (z, y)``, ``Y -> (x, z)``, ``Z -> (x, y)``. One component is
    negated for back-facing polygons so the two opposite sides of a box do
    not share a mirrored texture.
    """
    v = np.asarray(v, dtype=np.float64).reshape(-1, 3)
    f = np.asarray(f, dtype=np.int64).reshape(-1, 3)
    n_faces = len(f)
    if n_faces == 0:
        return np.zeros((0, 2), dtype=np.float32)

    corners = v[f]  # (F, 3, 3)
    a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
    normals = np.cross(b - a, c - a)

    axis = np.argmax(np.abs(normals), axis=1)
    # argmax returns 0 for a zero normal, which is a safe fallback plane.
    sign = np.sign(normals[np.arange(n_faces), axis])
    sign[sign == 0] = 1.0

    uvs = np.empty((n_faces, 3, 2), dtype=np.float64)
    for dom, (iu, iv, sign_axis) in enumerate(_PROJECTION):
        sel = axis == dom
        if not sel.any():
            continue
        quad = corners[sel]
        u = quad[:, :, iu]
        w = quad[:, :, iv]
        if sign_axis == 0:
            u = u * sign[sel, None]
        else:
            w = w * sign[sel, None]
        uvs[sel, :, 0] = u
        uvs[sel, :, 1] = w

    out = (uvs.reshape(-1, 2) * float(scale)).astype(np.float32)
    # Keep the contract even for degenerate/huge input values.
    return np.nan_to_num(out, nan=0.0,
                         posinf=np.finfo(np.float32).max,
                         neginf=np.finfo(np.float32).min)
