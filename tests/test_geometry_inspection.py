import json
import math
import struct
import unittest

from household_state_bench.geometry_inspection import inspect_mesh


def glb(binary, *, component=5126, count=2, stride=12, nodes=None, normalized=False, quantized=False, sparse=False):
    document = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(binary), "byteStride": stride}],
        "accessors": [{"bufferView": 0, "componentType": component, "count": count, "type": "VEC3"}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
        "nodes": nodes or [{"mesh": 0}],
        "scenes": [{"nodes": [0]}], "scene": 0,
    }
    if normalized:
        document["accessors"][0]["normalized"] = True
    if quantized:
        document["extensionsUsed"] = ["KHR_mesh_quantization"]
    if sparse:
        document["accessors"][0]["sparse"] = {"count": 1}
    encoded = json.dumps(document).encode()
    encoded += b" "*((-len(encoded)) % 4)
    binary += b"\0"*((-len(binary)) % 4)
    chunks = struct.pack("<II", len(encoded), 0x4E4F534A)+encoded+struct.pack("<II", len(binary), 0x004E4942)+binary
    return struct.pack("<4sII", b"glTF", 2, 12+len(chunks))+chunks


class GeometryInspectionTests(unittest.TestCase):
    def assertVector(self, actual, expected):
        for a, b in zip(actual, expected):
            self.assertAlmostEqual(a, b, places=7)

    def test_actual_float_vertices_and_node_scale_translation(self):
        payload = glb(struct.pack("<ffffff", -1, 2, 3, 4, 5, -2),
                      nodes=[{"mesh": 0, "translation": [10, 0, -1], "scale": [2, 3, 4]}])
        result = inspect_mesh(payload, ".glb")
        self.assertVector(result["bounds_min"], [8, 6, -9])
        self.assertVector(result["bounds_max"], [18, 15, 11])
        self.assertEqual(result["decoded_position_instances"], 2)
        self.assertFalse(result["native_frame_verified"])

    def test_column_major_matrix_and_parent_child_transform(self):
        matrix = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 2, 3, 1]
        payload = glb(struct.pack("<fff", 4, 5, 6), count=1,
                      nodes=[{"matrix": matrix, "children": [1]}, {"mesh": 0, "translation": [0, 2, 0]}])
        result = inspect_mesh(payload, ".glb")
        self.assertVector(result["bounds_min"], [5, 9, 9])

    def test_quaternion_rotation_xyzw(self):
        angle = math.pi/4
        payload = glb(struct.pack("<fff", 1, 0, 0), count=1,
                      nodes=[{"mesh": 0, "rotation": [0, math.sin(angle), 0, math.cos(angle)]}])
        result = inspect_mesh(payload, ".glb")
        self.assertVector(result["bounds_min"], [0, 0, -1])

    def test_quantized_u16_strided_positions_and_node_scale(self):
        binary = struct.pack("<HHHxxHHHxx", 0, 10, 20, 100, 200, 300)
        payload = glb(binary, component=5123, stride=8, quantized=True,
                      nodes=[{"mesh": 0, "translation": [-1, 2, -3], "scale": [.001, .001, .001]}])
        result = inspect_mesh(payload, ".glb")
        self.assertVector(result["bounds_min"], [-1, 2.01, -2.98])
        self.assertVector(result["bounds_max"], [-.9, 2.2, -2.7])
        self.assertTrue(result["quantization_declared"])

    def test_signed_normalized_quantization_minimum_clamps(self):
        binary = struct.pack("<bbbxbbbx", -128, 0, 127, 127, -127, 0)
        result = inspect_mesh(glb(binary, component=5120, stride=4, normalized=True, quantized=True), ".glb")
        self.assertVector(result["bounds_min"], [-1, -1, 0])
        self.assertVector(result["bounds_max"], [1, 0, 1])

    def test_obj_actual_vertices_and_nonfinite_rejection(self):
        result = inspect_mesh(b"# comment\nv -1 2 3\nv 4 5 -2\nf 1 2 1\n", ".obj")
        self.assertVector(result["extents_xyz_m"], [5, 3, 5])
        with self.assertRaises(ValueError):
            inspect_mesh(b"v nan 0 0\n", ".obj")

    def test_truncated_or_out_of_bounds_accessor_fails(self):
        payload = glb(struct.pack("<fff", 1, 2, 3), count=2)
        with self.assertRaises(ValueError):
            inspect_mesh(payload, ".glb")
        with self.assertRaises(ValueError):
            inspect_mesh(payload[:-1], ".glb")

    def test_undeclared_quantization_sparse_and_cycle_fail(self):
        with self.assertRaises(ValueError):
            inspect_mesh(glb(struct.pack("<HHHxx", 1, 2, 3), component=5123, count=1, stride=8), ".glb")
        with self.assertRaises(ValueError):
            inspect_mesh(glb(struct.pack("<ffffff", 1, 2, 3, 4, 5, 6), sparse=True), ".glb")
        with self.assertRaises(ValueError):
            inspect_mesh(glb(struct.pack("<ffffff", 1, 2, 3, 4, 5, 6), nodes=[{"mesh": 0, "children": [0]}]), ".glb")


if __name__ == "__main__":
    unittest.main()
