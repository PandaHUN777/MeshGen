"""Triangle mesh with per-face colors, transforms and exporters (GLB, OBJ, STL).

Conventions: Y is up, models face +Z, units are meters.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

from .uv import box_uv


def _rot(axis: str, deg: float) -> np.ndarray:
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class Mesh:
    def __init__(self, v, f, color=(0.8, 0.8, 0.8), name: str = ""):
        self.v = np.asarray(v, dtype=float).reshape(-1, 3)
        self.f = np.asarray(f, dtype=np.int64).reshape(-1, 3)
        c = np.asarray(color, dtype=float)
        self.c = np.tile(c[:3], (len(self.f), 1)) if c.ndim == 1 else c.reshape(-1, 3)
        self.name = name
        self.groups = None  # [(name, first_face, end_face)] -> separate GLB nodes
        self.smooth = set()  # layer names exported with smooth normals and blended colors
        self.metal = set()   # layer names that get a specular band in the toon renderer
        self.glow = set()    # layer names that emit light: unshaded, never in shadow, with a halo

    # ---------------------------------------------------------------- basics
    def copy(self) -> "Mesh":
        m = Mesh(self.v.copy(), self.f.copy(), self.c.copy(), self.name)
        m.groups = list(self.groups) if self.groups else None
        m.smooth = set(self.smooth)
        m.metal = set(self.metal)
        m.glow = set(self.glow)
        return m

    def _grp(self):
        return self.groups or [(self.name or "part", 0, len(self.f))]

    def __add__(self, o: "Mesh") -> "Mesh":
        m = Mesh(np.vstack([self.v, o.v]), np.vstack([self.f, o.f + len(self.v)]),
                 np.vstack([self.c, o.c]), self.name)
        n = len(self.f)
        m.groups = self._grp() + [(g, a + n, b + n) for g, a, b in o._grp()]
        m.smooth = self.smooth | o.smooth
        m.metal = self.metal | o.metal
        m.glow = self.glow | o.glow
        return m

    def glowing(self) -> "Mesh":
        """Mark this (named) layer as emissive: eyes, lamps, energy tanks."""
        m = self.copy()
        m.glow.add(m.name or "part")
        return m

    def metallic(self) -> "Mesh":
        """Mark this (named) layer as metal: toon renders add a hard specular band."""
        m = self.copy()
        m.metal.add(m.name or "part")
        return m

    def shade_smooth(self) -> "Mesh":
        """Export this (named) layer with welded vertices, averaged normals and
        colors blended across faces: terrain reads as one continuous surface."""
        m = self.copy()
        m.smooth.add(m.name or "part")
        return m

    def named(self, name: str) -> "Mesh":
        """Name this mesh: it becomes its own node (layer) in the GLB."""
        m = self.copy()
        m.name, m.groups = name, None
        return m

    def layer(self, name: str) -> "Mesh":
        """Faces of one named layer (e.g. 'body', 'robe')."""
        for g, a, b in self._grp():
            if g == name:
                m = Mesh(self.v.copy(), self.f[a:b], self.c[a:b].copy(), g)
                m.smooth = {name} & self.smooth
                m.metal = {name} & self.metal
                m.glow = {name} & self.glow
                return m
        raise KeyError(name)

    @staticmethod
    def join(parts) -> "Mesh":
        parts = [p for p in parts if p is not None and len(p.f)]
        out = parts[0].copy()
        for p in parts[1:]:
            out = out + p
        return out

    def paint(self, color) -> "Mesh":
        m = self.copy()
        m.c[:] = np.asarray(color, float)[:3]
        return m

    def paint_where(self, mask, color) -> "Mesh":
        """Recolor faces whose centroid satisfies mask(points) -> bool array.

        Cheap way to draw collars, trims, eyes, patterns on a single surface."""
        m = self.copy()
        sel = mask(m.v[m.f].mean(1))
        m.c[sel] = np.asarray(color, float)[:3]
        return m

    def pipe(self, fn, *a, **k) -> "Mesh":
        """m.pipe(f, x) == f(m, x): keeps long build chains readable."""
        return fn(self, *a, **k)

    def drop_where(self, mask) -> "Mesh":
        """Remove faces whose centroid satisfies mask (e.g. body hidden under clothes)."""
        keep = ~mask(self.v[self.f].mean(1))
        m = Mesh(self.v, self.f[keep], self.c[keep], self.name)
        if self.groups:
            remap = np.full(len(self.f), -1, dtype=np.int64)
            remap[np.nonzero(keep)[0]] = np.arange(int(keep.sum()))
            groups = []
            for g, a, b in self.groups:
                idx = remap[a:b]
                idx = idx[idx >= 0]
                if len(idx):
                    groups.append((g, int(idx[0]), int(idx[-1]) + 1))
            m.groups = groups or None
        m.smooth = set(self.smooth)
        m.metal = set(self.metal)
        m.glow = set(self.glow)
        return m

    # ------------------------------------------------------------ transforms
    def move(self, x=0.0, y=0.0, z=0.0) -> "Mesh":
        m = self.copy()
        m.v += (x, y, z)
        return m

    def scale(self, sx, sy=None, sz=None) -> "Mesh":
        sy = sx if sy is None else sy
        sz = sx if sz is None else sz
        m = self.copy()
        m.v *= (sx, sy, sz)
        if sx * sy * sz < 0:
            m.f = m.f[:, ::-1]
        return m

    def rotate(self, axis: str, deg: float, about=(0, 0, 0)) -> "Mesh":
        m = self.copy()
        p = np.asarray(about, float)
        m.v = (m.v - p) @ _rot(axis, deg).T + p
        return m

    def mirror_x(self) -> "Mesh":
        return self.scale(-1, 1, 1)

    # ------------------------------------------------------------- queries
    def bounds(self):
        return self.v.min(0), self.v.max(0)

    def face_normals(self) -> np.ndarray:
        a, b, c = (self.v[self.f[:, i]] for i in range(3))
        n = np.cross(b - a, c - a)
        ln = np.linalg.norm(n, axis=1, keepdims=True)
        return n / np.maximum(ln, 1e-12)

    def volume(self) -> float:
        a, b, c = (self.v[self.f[:, i]] for i in range(3))
        return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)

    def outward(self) -> "Mesh":
        """Flip winding if the (closed) mesh is inside-out."""
        if self.volume() < 0:
            self.f = self.f[:, ::-1].copy()
        return self

    # -------------------------------------------------------------- export
    def export(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        ext = path.suffix.lower()
        if ext == ".glb":
            path.write_bytes(self.to_glb())
        elif ext == ".obj":
            self._write_obj(path)
        elif ext == ".stl":
            self._write_stl(path)
        else:
            raise ValueError(f"unknown format {ext}")
        return path

    def _write_obj(self, path: Path):
        # Colors are written per vertex (unwelded) so any viewer shows them.
        tri = self.v[self.f].reshape(-1, 3)
        col = np.repeat(self.c, 3, axis=0)
        lines = [f"# MeshCraft  {len(self.f)} triangles"]
        lines += [f"v {p[0]:.5f} {p[1]:.5f} {p[2]:.5f} {c[0]:.3f} {c[1]:.3f} {c[2]:.3f}"
                  for p, c in zip(tri, col)]
        lines += [f"f {3*i+1} {3*i+2} {3*i+3}" for i in range(len(self.f))]
        path.write_text("\n".join(lines) + "\n")

    def _write_stl(self, path: Path):
        n = self.face_normals().astype("<f4")
        tri = self.v[self.f].astype("<f4")
        rec = np.zeros(len(self.f), dtype=[("n", "<f4", 3), ("t", "<f4", (3, 3)), ("a", "<u2")])
        rec["n"], rec["t"] = n, tri
        path.write_bytes(b"MeshCraft".ljust(80, b" ") + struct.pack("<I", len(rec)) + rec.tobytes())

    def _smooth_arrays(self, idx):
        f = self.f[idx]
        key = np.round(self.v, 5)
        _, inv = np.unique(key, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        wf = inv[f]
        nv = inv.max() + 1
        a, b, c = (self.v[f[:, i]] for i in range(3))
        fn = np.cross(b - a, c - a)  # area-weighted
        area = np.linalg.norm(fn, axis=1)
        N = np.zeros((nv, 3))
        C = np.zeros((nv, 3))
        W = np.zeros(nv)
        for k in range(3):
            np.add.at(N, wf[:, k], fn)
            np.add.at(C, wf[:, k], self.c[idx] * area[:, None])
            np.add.at(W, wf[:, k], area)
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
        C /= np.maximum(W, 1e-12)[:, None]
        P = np.zeros((nv, 3))
        P[inv] = self.v
        flat = wf.reshape(-1)
        return (P[flat].astype("<f4"), N[flat].astype("<f4"),
                (np.clip(C[flat], 0, 1) ** 2.2).astype("<f4"))

    def to_glb(self, *, include_uvs: bool = True) -> bytes:
        """Flat-shaded GLB with vertex colors and box-projected UVs.

        With ``include_uvs=True`` (default) every primitive carries a
        ``TEXCOORD_0`` VEC2 float32 accessor generated by
        :func:`meshcraft.uv.box_uv`; pass ``include_uvs=False`` for the
        pre-UV layout.
        """
        # merge consecutive groups with the same name into one node
        merged = {}
        for g, a, b in self._grp():
            merged.setdefault(g, []).append(np.arange(a, b))
        fn = self.face_normals()
        blobs, views, accs, meshes, nodes, off = [], [], [], [], [], 0
        for gi, (g, idx) in enumerate(merged.items()):
            idx = np.concatenate(idx)
            if g in self.smooth:
                pos, nrm, col = self._smooth_arrays(idx)
            else:
                pos = self.v[self.f[idx]].reshape(-1, 3).astype("<f4")
                nrm = np.repeat(fn[idx], 3, axis=0).astype("<f4")
                # glTF vertex colors are linear; our palette is sRGB.
                col = np.repeat(np.clip(self.c[idx], 0, 1) ** 2.2, 3, axis=0).astype("<f4")
            arrays = [(pos, "VEC3"), (nrm, "VEC3"), (col, "VEC3")]
            if include_uvs:
                arrays.append((box_uv(self.v, self.f[idx]), "VEC2"))
            n = len(pos)
            for k, (arr, kind) in enumerate(arrays):
                b = arr.tobytes()
                views.append({"buffer": 0, "byteOffset": off, "byteLength": len(b)})
                acc = {"bufferView": len(views) - 1, "componentType": 5126,
                       "count": n, "type": kind}
                if k == 0:
                    acc |= {"min": pos.min(0).tolist(), "max": pos.max(0).tolist()}
                accs.append(acc)
                blobs.append(b)
                off += len(b)
            a0 = len(accs) - len(arrays)
            attributes = {"POSITION": a0, "NORMAL": a0 + 1, "COLOR_0": a0 + 2}
            if include_uvs:
                attributes["TEXCOORD_0"] = a0 + 3
            meshes.append({"name": g, "extras": {"smooth": g in self.smooth},
                           "primitives": [{"attributes": attributes, "material": 0}]})
            nodes.append({"mesh": gi, "name": g})
        doc = {
            "asset": {"version": "2.0", "generator": "MeshCraft"},
            "scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}],
            "nodes": nodes, "meshes": meshes,
            "materials": [{"pbrMetallicRoughness": {"metallicFactor": 0.0, "roughnessFactor": 0.85}}],
            "buffers": [{"byteLength": off}],
            "bufferViews": views,
            "accessors": accs,
        }
        js = json.dumps(doc, separators=(",", ":")).encode()
        js += b" " * (-len(js) % 4)
        bin_ = b"".join(blobs)
        bin_ += b"\0" * (-len(bin_) % 4)
        body = (struct.pack("<II", len(js), 0x4E4F534A) + js +
                struct.pack("<II", len(bin_), 0x004E4942) + bin_)
        return struct.pack("<III", 0x46546C67, 2, 12 + len(body)) + body
