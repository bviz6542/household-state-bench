"""New pure reader boundaries; never import Habitat or invoke the CLI."""
import importlib.util
import json
from pathlib import Path
import unittest

SCRIPT = Path(__file__).resolve().parents[1]/'scripts/read_workspace_saved_navmesh_geometry_v1.py'
SPEC = importlib.util.spec_from_file_location('workspace_saved_navmesh_reader_cpu', SCRIPT)
READER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(READER)


class SavedGeometryBoundaries(unittest.TestCase):
    def test_preserves_numeric_geometry_and_triangle_order(self):
        vertices = [(0, 0, 0), (1, 0, 0), (0, 0, 1)]
        row = READER.geometry_packet(vertices, [2, 0, 1])
        self.assertEqual(row['indices'], [2, 0, 1])
        self.assertEqual(row['vertices'], [[0., 0., 0.], [1., 0., 0.], [0., 0., 1.]])
        self.assertFalse(row['geometry_repair_or_resampling'])
        json.dumps(row, allow_nan=False)

    def test_nonfinite_vertices_and_invalid_index_data_fail_without_repair(self):
        vertices = [(0., 0., 0.), (1., 0., 0.), (0., 0., 1.)]
        for indices in ([0, 1, 3], [-1, 1, 2], [True, 1, 2], [0., 1, 2], [0, 1]):
            with self.subTest(indices=indices), self.assertRaises(ValueError):
                READER.geometry_packet(vertices, indices)
        with self.assertRaises(ValueError):
            READER.geometry_packet([(float('nan'), 0, 0)], [0, 0, 0])

    def test_DRAFT_and_any_episode_seed_are_refused(self):
        with self.assertRaises(ValueError):
            READER.require_frozen(dict(kind='workspace_saved_navmesh_geometry_v1', status='DRAFT', seed=None))
        for value in (0, False, 'not-an-episode-seed'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                READER.require_frozen(dict(kind='workspace_saved_navmesh_geometry_v1', status='FROZEN_PROSPECTIVE', seed=value))


if __name__ == '__main__':
    unittest.main()
