"""Optional PBR materials, rigid pivot animation and Godot 4.x export extras for GLB."""
from __future__ import annotations

import json
import struct
import numpy as np


def unpack_glb(raw):
    magic, version, size = struct.unpack_from("<III", raw)
    if magic != 0x46546C67 or version != 2 or size != len(raw):
        raise ValueError("expected GLB 2.0")
    length, kind = struct.unpack_from("<II", raw, 12)
    if kind != 0x4E4F534A:
        raise ValueError("expected JSON chunk")
    doc = json.loads(raw[20:20 + length])
    offset = 20 + length
    binary_length, kind = struct.unpack_from("<II", raw, offset)
    if kind != 0x004E4942 or offset + 8 + binary_length != len(raw):
        raise ValueError("expected one BIN chunk")
    return doc, bytearray(raw[offset + 8:])


def pack_glb(doc, binary):
    doc["buffers"][0]["byteLength"] = len(binary)
    js = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode()
    js += b" " * (-len(js) % 4)
    binary = bytes(binary) + b"\0" * (-len(binary) % 4)
    body = struct.pack("<II", len(js), 0x4E4F534A) + js
    body += struct.pack("<II", len(binary), 0x004E4942) + binary
    return struct.pack("<III", 0x46546C67, 2, 12 + len(body)) + body


def vector(value, n, label):
    a = np.asarray(value, float)
    if a.shape != (n,) or not np.isfinite(a).all():
        raise ValueError("invalid " + label)
    return a


def factor(value, label):
    value = float(value)
    if not 0 <= value <= 1:
        raise ValueError("invalid " + label)
    return value


#: number of float components per glTF accessor type
COMPONENTS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}

#: animation paths whose values are VEC3 offsets/scales rather than quaternions
VEC3_PATHS = {"translation", "scale"}


def accessor_values(doc, binary, index):
    """Read a float accessor back out of the GLB binary chunk."""
    acc = doc["accessors"][index]
    if acc.get("componentType") != 5126:
        raise ValueError("expected float accessor")
    comps = COMPONENTS[acc["type"]]
    view = doc["bufferViews"][acc["bufferView"]]
    base = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
    count = acc["count"]
    stride = view.get("byteStride") or comps * 4
    if stride == comps * 4:
        raw = bytes(binary[base:base + count * comps * 4])
        return np.frombuffer(raw, dtype="<f4").reshape(count, comps).copy()
    rows = [np.frombuffer(bytes(binary[base + i * stride:base + i * stride + comps * 4]),
                          dtype="<f4") for i in range(count)]
    return np.vstack(rows) if rows else np.zeros((0, comps))


def store_accessor(doc, binary, index, values):
    """Write float values back into an existing, contiguous accessor in place."""
    acc = doc["accessors"][index]
    comps = COMPONENTS[acc["type"]]
    view = doc["bufferViews"][acc["bufferView"]]
    if view.get("byteStride") not in (None, comps * 4):
        raise ValueError("cannot rewrite interleaved accessor")
    base = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
    raw = np.ascontiguousarray(values, dtype="<f4").tobytes()
    if len(raw) != acc["count"] * comps * 4:
        raise ValueError("accessor shape mismatch")
    binary[base:base + len(raw)] = raw


def flip_y(values):
    """Rotate vectors 180 degrees around +Y: (x, y, z) -> (-x, y, -z)."""
    out = np.array(values)
    out[..., 0] = -out[..., 0]
    out[..., 2] = -out[..., 2]
    return out


def rotate_geometry_y(doc, binary):
    """Rotate every exported position/normal so +Z forward becomes Godot's -Z."""
    seen = set()
    for definition in doc["meshes"]:
        for primitive in definition["primitives"]:
            for key in ("POSITION", "NORMAL"):
                index = primitive["attributes"].get(key)
                if index is None or index in seen:
                    continue
                seen.add(index)
                acc = doc["accessors"][index]
                values = flip_y(accessor_values(doc, binary, index))
                store_accessor(doc, binary, index, values)
                if "min" in acc or "max" in acc:
                    acc["min"] = values.min(0).astype(float).tolist()
                    acc["max"] = values.max(0).astype(float).tolist()


def merge_glb_meshes(doc, binary, other_doc, other_binary, name):
    """Append another GLB's meshes to `doc` as one multi-surface mesh named `name`.

    The merged mesh reuses `other_doc`'s buffer views and accessors, shifted into
    `doc`'s tables, so the two documents share a single BIN chunk.
    """
    view_base = len(doc["bufferViews"])
    acc_base = len(doc["accessors"])
    byte_base = len(binary)
    for view in other_doc["bufferViews"]:
        view = dict(view)
        view["buffer"] = 0
        view["byteOffset"] = view.get("byteOffset", 0) + byte_base
        doc["bufferViews"].append(view)
    for acc in other_doc["accessors"]:
        acc = dict(acc)
        if "bufferView" in acc:
            acc["bufferView"] += view_base
        doc["accessors"].append(acc)
    primitives = []
    for definition in other_doc["meshes"]:
        for primitive in definition["primitives"]:
            primitive = json.loads(json.dumps(primitive))
            primitive["attributes"] = {k: v + acc_base for k, v in primitive["attributes"].items()}
            primitive.pop("material", None)  # keep the default material of `doc`
            primitives.append(primitive)
    if not primitives:
        raise ValueError("collision mesh has no faces")
    doc["meshes"].append({"name": name, "primitives": primitives})
    binary.extend(other_binary)


def enrich_glb(mesh, materials=None, rig=None, *, godot=False, collision=None):
    doc, binary = unpack_glb(mesh.to_glb())
    nodes = {n["name"]: i for i, n in enumerate(doc["nodes"])}
    if len(nodes) != len(doc["nodes"]):
        raise ValueError("duplicate GLB node names")
    for name, spec in (materials or {}).items():
        if name not in nodes:
            raise ValueError("unknown material part: " + name)
        pbr = {"metallicFactor": factor(spec.get("metallic", 0), "metallic"),
               "roughnessFactor": factor(spec.get("roughness", 0.85), "roughness")}
        color = vector(spec.get("base_color", [1, 1, 1, 1]), 4, "base color")
        emission = vector(spec.get("emissive", [0, 0, 0]), 3, "emissive")
        if not ((0 <= color) & (color <= 1)).all() or not ((0 <= emission) & (emission <= 1)).all():
            raise ValueError("material factors must lie in [0,1]")
        pbr["baseColorFactor"] = color.tolist()
        material = {"name": name, "pbrMetallicRoughness": pbr,
                    "emissiveFactor": emission.tolist()}
        idx = len(doc["materials"])
        doc["materials"].append(material)
        for primitive in doc["meshes"][doc["nodes"][nodes[name]]["mesh"]]["primitives"]:
            primitive["material"] = idx

    if rig:
        joints = rig.get("joints", {})
        if set(joints) - set(nodes):
            raise ValueError("unknown rig component")
        pivots, parents = {}, {}
        for name in nodes:
            spec = joints.get(name, {})
            pivot = vector(spec.get("pivot", [0, 0, 0]), 3, "pivot")
            pivots[name] = flip_y(pivot) if godot else pivot
            parents[name] = spec.get("parent")
            if parents[name] is not None and parents[name] not in nodes:
                raise ValueError("unknown rig parent")
        for name in nodes:
            seen, cur = set(), name
            while cur is not None:
                if cur in seen:
                    raise ValueError("cyclic rig")
                seen.add(cur)
                cur = parents[cur]

        wrappers = {}
        for name, i in nodes.items():
            pivot = pivots[name]
            parent = parents[name]
            origin = pivots[parent] if parent is not None else np.zeros(3)
            doc["nodes"][i]["translation"] = (-pivot).tolist()
            wrappers[name] = len(doc["nodes"])
            doc["nodes"].append({"name": name + "_pivot", "translation": (pivot - origin).tolist(),
                                 "children": [i]})
        roots = []
        for name, i in wrappers.items():
            parent = parents[name]
            if parent is None:
                roots.append(i)
            else:
                doc["nodes"][wrappers[parent]]["children"].append(i)
        doc["scenes"][0]["nodes"] = roots

        def accessor(values, kind):
            arr = np.asarray(values, dtype="<f4")
            off = len(binary)
            binary.extend(arr.tobytes())
            idx = len(doc["bufferViews"])
            doc["bufferViews"].append({"buffer": 0, "byteOffset": off, "byteLength": arr.nbytes})
            a = {"bufferView": idx, "componentType": 5126, "count": len(arr), "type": kind}
            if kind == "SCALAR":
                a.update(min=[float(arr.min())], max=[float(arr.max())])
            doc["accessors"].append(a)
            return len(doc["accessors"]) - 1

        animations = []
        for clip in rig.get("animations", []):
            samplers, channels = [], []
            seen = set()
            clip_name = clip["name"]
            if godot and clip.get("loop") and not clip_name.endswith("-loop"):
                clip_name += "-loop"
            for track in clip["tracks"]:
                part = track["part"]
                if part not in wrappers or part in seen:
                    raise ValueError("unknown or repeated animation part")
                seen.add(part)
                path = track.get("path", "rotation")
                if path not in ("rotation", "translation", "scale"):
                    raise ValueError("unknown animation path: " + str(path))
                keys = np.asarray(track["keys"], dtype=float)
                width = 4 if path in VEC3_PATHS else 2
                if (keys.ndim != 2 or keys.shape[1] != width or not len(keys)
                        or not np.isfinite(keys).all()):
                    raise ValueError("invalid " + path + " keys")
                times = keys[:, 0].astype("<f4")
                if not np.isfinite(times).all() or times[0] < 0 or np.any(np.diff(times) <= 0):
                    raise ValueError("key times must increase")
                if path == "rotation":
                    axis = vector(track["axis"], 3, "rotation axis")
                    norm = np.linalg.norm(axis)
                    if norm == 0:
                        raise ValueError("zero rotation axis")
                    axis /= norm
                    if godot:
                        axis = flip_y(axis)
                    rad = np.radians(keys[:, 1]) / 2
                    values = np.column_stack([np.sin(rad)[:, None] * axis, np.cos(rad)])
                    kind = "VEC4"
                else:
                    values = np.asarray(keys[:, 1:4], dtype=float)
                    if godot and path == "translation":
                        values = flip_y(values)
                    kind = "VEC3"
                samplers.append({"input": accessor(times, "SCALAR"),
                                 "output": accessor(values, kind), "interpolation": "LINEAR"})
                channels.append({"sampler": len(samplers) - 1,
                                 "target": {"node": wrappers[part], "path": path}})
            if channels:
                animations.append({"name": clip_name, "samplers": samplers, "channels": channels})
        if animations:
            doc["animations"] = animations

    if godot:
        collision_node = None
        if collision is not None:
            collision_node = f"{mesh.name or 'model'}-colonly"
            other_doc, other_binary = unpack_glb(collision.to_glb())
            merge_glb_meshes(doc, binary, other_doc, other_binary, collision_node)
        # +Z-forward geometry becomes Godot's -Z forward before anything is written.
        # The collision mesh rides along in the same pass, so it stays aligned.
        rotate_geometry_y(doc, binary)
        for material in doc["materials"]:
            if "pbrMetallicRoughness" in material:
                material.setdefault("extras", {})["godot_vertex_color_use_as_albedo"] = True
        if collision_node is not None:
            doc["nodes"].append({"mesh": len(doc["meshes"]) - 1, "name": collision_node})
            doc["scenes"][0]["nodes"].append(len(doc["nodes"]) - 1)
    return pack_glb(doc, binary)
