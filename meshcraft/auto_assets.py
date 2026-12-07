"""Pure-NumPy automatic game-asset helpers.

Two production staples built from geometry alone:

* :func:`auto_lod` - grid vertex-clustering decimation. Vertices are snapped
  to a 3D grid, each occupied cell becomes one vertex at the cluster centroid,
  and collapsed/duplicated triangles are dropped. Face colors, group ranges
  and material flags survive.
* :func:`auto_collision_hull` - a closed, low-triangle collision proxy made
  of one axis-aligned box per named group (or one box for an ungrouped mesh).
"""
from __future__ import annotations

import numpy as np

from .mesh import Mesh

__all__ = ["auto_lod", "auto_collision_hull"]

# A box as 8 corners + 12 outward-facing triangles, matching prims.box.
_BOX_FACES = ((0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
              (3, 7, 6), (3, 6, 2), (0, 4, 7), (0, 7, 3), (1, 2, 6), (1, 6, 5))


def _cluster(v, f, cell):
    """Weld vertices to grid-cell centroids and drop collapsed triangles.

    Returns ``(verts, faces, kept_mask)`` where ``kept_mask`` indexes the
    original faces in their original order.
    """
    lo = v.min(0)
    key = np.floor((v - lo) / cell).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    n_clusters = int(inv.max()) + 1

    sums = np.zeros((n_clusters, 3), dtype=np.float64)
    np.add.at(sums, inv, v)
    counts = np.bincount(inv, minlength=n_clusters)
    centroids = sums / np.maximum(counts, 1)[:, None]

    welded = inv[f]
    distinct = ((welded[:, 0] != welded[:, 1]) &
                (welded[:, 1] != welded[:, 2]) &
                (welded[:, 0] != welded[:, 2]))
    # Two original triangles can collapse onto the same cluster triple.
    face_key = np.sort(welded, axis=1)
    _, first = np.unique(face_key, axis=0, return_index=True)
    unique_face = np.zeros(len(f), dtype=bool)
    unique_face[first] = True
    kept = distinct & unique_face
    if not kept.any():
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64), kept

    used = np.unique(welded[kept])
    remap = np.full(n_clusters, -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    return centroids[used], remap[welded[kept]], kept


def auto_lod(mesh: Mesh, target_ratio: float = 0.5) -> Mesh:
    """Decimate ``mesh`` to roughly ``target_ratio`` of its triangles.

    Grid vertex clustering is deterministic and topology-aware: vertices in
    the same cell merge to their centroid, then zero-area and duplicate
    triangles are removed. Colors stay per-face, group ranges are remapped to
    the surviving faces and the smooth/metal/glow flags are copied. Among
    decimation levels near the target, the closest one that keeps every named
    group alive is preferred, so small parts are not silently erased.
    """
    ratio = float(target_ratio)
    if not 0.0 < ratio <= 1.0:
        raise ValueError("target_ratio must be in (0, 1]")
    n_faces = len(mesh.f)
    if n_faces == 0 or ratio >= 1.0 or n_faces < 4:
        return mesh.copy()

    lo, hi = mesh.bounds()
    diag = float(np.linalg.norm(hi - lo))
    if not np.isfinite(diag) or diag <= 1e-12:
        return mesh.copy()

    target = max(1.0, ratio * n_faces)
    group_ranges = [(a, b) for _, a, b in mesh.groups] if mesh.groups else []

    def result(cell):
        nv, nf, kept = _cluster(mesh.v, mesh.f, cell)
        return len(nf), nv, nf, kept

    # Keep the candidate closest to the target overall, and separately the
    # closest one that keeps every named group alive, so decimation cannot
    # silently erase a small part.
    best_any = best_grouped = None

    def consider(r):
        nonlocal best_any, best_grouped
        count = r[0]
        if not 0 < count < n_faces:
            return
        key = (abs(count - target), count)
        if best_any is None or key < best_any[0]:
            best_any = (key, r)
        if all(r[3][a:b].any() for a, b in group_ranges):
            if best_grouped is None or key < best_grouped[0]:
                best_grouped = (key, r)

    # The triangle count falls as cells grow; bisect on cell size across the
    # bounding-box diagonal to bracket the target from both sides.
    low, high = diag / 1024.0, diag * 2.0
    consider(result(low))
    for _ in range(28):
        mid = float(np.sqrt(low * high))
        r = result(mid)
        consider(r)
        if r[0] > target:
            low = mid
        else:
            high = mid

    best = best_grouped or best_any
    if best is None:
        return mesh.copy()
    _, nv, nf, kept = best[1]
    out = Mesh(nv, nf, mesh.c[kept], mesh.name)
    if mesh.groups:
        remap = np.full(n_faces, -1, dtype=np.int64)
        remap[np.nonzero(kept)[0]] = np.arange(int(kept.sum()))
        groups = []
        for name, a, b in mesh.groups:
            idx = remap[a:b]
            idx = idx[idx >= 0]
            if len(idx):
                groups.append((name, int(idx[0]), int(idx[-1]) + 1))
        out.groups = groups or None
    out.smooth = set(mesh.smooth)
    out.metal = set(mesh.metal)
    out.glow = set(mesh.glow)
    return out


def _corners(lo, hi) -> np.ndarray:
    """The 8 corners of an AABB, in prims.box order."""
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    return np.array([(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
                     (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], float)


def auto_collision_hull(mesh: Mesh) -> Mesh:
    """A closed box-hull collision proxy: one AABB per named group.

    Each group contributes 12 triangles (two per box side), so the proxy is
    cheap and watertight. Flat/degenerate groups get a hair-thin third axis
    so they stay closed without changing the AABB on the other axes. Group
    names and material flags are preserved.
    """
    diag = 0.0
    if len(mesh.v):
        lo_all, hi_all = mesh.bounds()
        diag = float(np.linalg.norm(hi_all - lo_all))
    pad = max(diag * 1e-4, 1e-6)

    verts, faces, colors, groups = [], [], [], []
    first_vertex = first_face = 0
    for name, a, b in mesh._grp():
        idx = mesh.f[a:b]
        if len(idx) == 0:
            continue
        pts = mesh.v[np.unique(idx)]
        lo, hi = pts.min(0), pts.max(0)
        extent = hi - lo
        center = (lo + hi) / 2.0
        extent = np.where(extent < pad, pad, extent)
        lo, hi = center - extent / 2.0, center + extent / 2.0

        box = _corners(lo, hi)
        verts.append(box)
        faces.extend((first_vertex + i, first_vertex + j, first_vertex + k)
                     for i, j, k in _BOX_FACES)
        color = np.clip(mesh.c[a:b].mean(0), 0.0, 1.0)
        colors.extend([color] * len(_BOX_FACES))
        groups.append((name, first_face, first_face + len(_BOX_FACES)))
        first_vertex += len(box)
        first_face += len(_BOX_FACES)

    if not verts:
        empty = Mesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64),
                     np.zeros((0, 3)), mesh.name)
        empty.smooth = set(mesh.smooth)
        empty.metal = set(mesh.metal)
        empty.glow = set(mesh.glow)
        return empty

    hull = Mesh(np.vstack(verts), np.array(faces, dtype=np.int64),
                np.vstack(colors), mesh.name)
    if mesh.groups is not None:
        hull.groups = groups
    hull.smooth = set(mesh.smooth)
    hull.metal = set(mesh.metal)
    hull.glow = set(mesh.glow)
    return hull
