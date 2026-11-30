"""CPU-only, static GLB/OBJ position inspection for native authoring evidence.

This is deliberately not a Habitat loader. It decodes actual POSITION vertices
and glTF node transforms. Object-template up/front/COM interpretation, native
collision bounds, receptacle support and reachability require native evidence.
Dense quantized integer positions are decoded with their declared node
transforms; compressed/sparse positions and skinned meshes fail explicitly.
"""
from __future__ import annotations

import json
import math
import struct
from typing import Iterable


def identity() -> list[list[float]]:
    return [[float(i == j) for j in range(4)] for i in range(4)]


def multiply(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    return [[sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def transform(point: Iterable[float], matrix: list[list[float]]) -> list[float]:
    p = list(point) + [1.0]
    return [sum(matrix[i][j] * p[j] for j in range(4)) for i in range(3)]


def trs_matrix(translation=(0, 0, 0), rotation_xyzw=(0, 0, 0, 1), scale=(1, 1, 1)) -> list[list[float]]:
    x, y, z, w = [float(v) for v in rotation_xyzw]
    norm = math.sqrt(x*x+y*y+z*z+w*w)
    if not math.isfinite(norm) or abs(norm-1) > 1e-4:
        raise ValueError("Nonunit/nonfinite quaternion")
    x, y, z, w = x/norm, y/norm, z/norm, w/norm
    r = [[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
         [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
         [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]
    result = identity()
    for i in range(3):
        for j in range(3):
            result[i][j] = r[i][j] * float(scale[j])
        result[i][3] = float(translation[i])
    if not all(math.isfinite(v) for row in result for v in row):
        raise ValueError("Nonfinite transform")
    return result


def bounds(points: Iterable[Iterable[float]]) -> dict:
    low, high, count = [math.inf]*3, [-math.inf]*3, 0
    for point in points:
        point = list(point)
        if len(point) != 3 or not all(math.isfinite(v) for v in point):
            raise ValueError("Position is not a finite xyz vector")
        for axis in range(3):
            low[axis], high[axis] = min(low[axis], point[axis]), max(high[axis], point[axis])
        count += 1
    if not count:
        raise ValueError("No decoded positions")
    return {"bounds_min": low, "bounds_max": high,
            "extents_xyz_m": [high[i]-low[i] for i in range(3)],
            "aabb_center_xyz_m": [(high[i]+low[i])/2 for i in range(3)],
            "decoded_position_instances": count}


def _glb_primitives(data: bytes) -> tuple[list[dict], dict]:
    if len(data) < 20:
        raise ValueError("Truncated GLB")
    magic, version, declared = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF" or version != 2 or declared != len(data):
        raise ValueError("Invalid GLB2 header/length")
    offset, document, binary = 12, None, None
    while offset < len(data):
        if offset + 8 > len(data):
            raise ValueError("Truncated GLB chunk")
        length, kind = struct.unpack_from("<II", data, offset)
        offset += 8
        if offset + length > len(data):
            raise ValueError("GLB chunk extends past payload")
        chunk = data[offset:offset+length]
        offset += length
        if kind == 0x4E4F534A:
            if document is not None:
                raise ValueError("Duplicate JSON chunk")
            document = json.loads(chunk.rstrip(b" \0").decode("utf-8"))
        elif kind == 0x004E4942:
            if binary is not None:
                raise ValueError("Duplicate binary chunk")
            binary = chunk
    if document is None or binary is None:
        raise ValueError("GLB must have JSON and binary chunks")
    if document.get("skins"):
        raise ValueError("Skinned mesh is outside static inspection scope")
    buffers = document.get("buffers", [])
    if len(buffers) != 1 or "uri" in buffers[0] or buffers[0]["byteLength"] > len(binary):
        raise ValueError("Only one self-contained binary buffer is supported")
    accessors, views = document.get("accessors", []), document.get("bufferViews", [])

    def positions(index):
        accessor = accessors[index]
        formats = {5120: ("b", 1, 127), 5121: ("B", 1, 255),
                   5122: ("h", 2, 32767), 5123: ("H", 2, 65535),
                   5125: ("I", 4, 4294967295), 5126: ("f", 4, None)}
        component = accessor.get("componentType")
        if accessor.get("sparse") or component not in formats or accessor.get("type") != "VEC3":
            raise ValueError("Only dense numeric VEC3 positions are supported")
        if component != 5126 and "KHR_mesh_quantization" not in document.get("extensionsUsed", []) + document.get("extensionsRequired", []):
            raise ValueError("Integer POSITION requires declared KHR_mesh_quantization")
        view = views[accessor["bufferView"]]
        if view.get("buffer", 0) != 0 or view.get("extensions"):
            raise ValueError("External or compressed buffer view")
        start = int(view.get("byteOffset", 0)) + int(accessor.get("byteOffset", 0))
        code, width, divisor = formats[component]
        element_bytes = 3*width
        stride, count = int(view.get("byteStride", element_bytes)), int(accessor["count"])
        end = start + (count-1)*stride + element_bytes
        if count < 1 or stride < element_bytes or start < 0 or end > int(view.get("byteOffset", 0))+int(view["byteLength"]) or end > len(binary):
            raise ValueError("Invalid position accessor bounds")
        result = [list(struct.unpack_from("<"+code*3, binary, start+i*stride)) for i in range(count)]
        if accessor.get("normalized"):
            if divisor is None:
                raise ValueError("FLOAT POSITION cannot be normalized")
            result = [[max(-1.0, v/divisor) if code in ("b", "h") else v/divisor for v in p] for p in result]
        return result

    nodes, meshes = document.get("nodes", []), document.get("meshes", [])
    scenes = document.get("scenes", [])
    children = {i for n in nodes for i in n.get("children", [])}
    roots = scenes[int(document.get("scene", 0))].get("nodes", []) if scenes else [i for i in range(len(nodes)) if i not in children]
    result = []

    def visit(index, parent, ancestors):
        if index in ancestors:
            raise ValueError("Cyclic glTF node tree")
        node = nodes[index]
        if "matrix" in node:
            raw = node["matrix"]
            if len(raw) != 16 or not all(math.isfinite(float(v)) for v in raw):
                raise ValueError("Invalid glTF matrix")
            local = [[float(raw[j*4+i]) for j in range(4)] for i in range(4)]
        else:
            local = trs_matrix(node.get("translation", (0, 0, 0)), node.get("rotation", (0, 0, 0, 1)), node.get("scale", (1, 1, 1)))
        total = multiply(parent, local)
        if "mesh" in node:
            mesh = meshes[node["mesh"]]
            for primitive_index, primitive in enumerate(mesh.get("primitives", [])):
                if primitive.get("extensions"):
                    raise ValueError("Compressed/extension primitive is outside inspection scope")
                attribute = primitive.get("attributes", {}).get("POSITION")
                if attribute is None:
                    raise ValueError("Mesh primitive has no POSITION")
                result.append({"node_index": index, "node_name": node.get("name"),
                               "mesh_name": mesh.get("name"), "primitive_index": primitive_index,
                               "points": [transform(v, total) for v in positions(attribute)]})
        for child in node.get("children", []):
            visit(child, total, ancestors | {index})

    for root in roots:
        visit(root, identity(), set())
    return result, {"format": "GLB2", "node_count": len(nodes), "mesh_count": len(meshes),
                    "animation_count": len(document.get("animations", [])),
                    "selected_default_scene": int(document.get("scene", 0)),
                    "quantization_declared": "KHR_mesh_quantization" in document.get("extensionsUsed", []) + document.get("extensionsRequired", []),
                    "gltf_transform_convention": "column-major matrix; TRS quaternion xyzw; parent @ local"}


def inspect_mesh(data: bytes, suffix: str, transform_matrix=None, include_points=False) -> dict:
    """Return actual static vertex bounds, applying optional outer transform.

    GLB node transforms are always applied first. OBJ units/orientation are raw
    source units; no scale, centering, collision approximation or height repair
    is performed. `transform_matrix` must be declared by the caller.
    """
    if suffix.lower() == ".glb":
        primitives, metadata = _glb_primitives(data)
    elif suffix.lower() == ".obj":
        vertices = [list(map(float, line.split()[1:4])) for line in data.decode("utf-8-sig").splitlines() if line.startswith("v ")]
        primitives, metadata = [{"node_name": "OBJ source vertices", "primitive_index": 0, "points": vertices}], {"format": "OBJ"}
    else:
        raise ValueError("Only GLB or OBJ payloads are supported")
    outer = transform_matrix or identity()
    all_points, primitive_bounds = [], []
    for primitive in primitives:
        points = [transform(v, outer) for v in primitive["points"]]
        row = {k: v for k, v in primitive.items() if k != "points"}
        row.update(bounds(points))
        if include_points:
            row["points"] = points
        primitive_bounds.append(row)
        all_points.extend(points)
    return {**metadata, **bounds(all_points), "primitive_bounds": primitive_bounds,
            "actual_positions_decoded": True,
            "native_frame_verified": False,
            "bounds_are_render_positions_not_native_collision_or_support": True}
