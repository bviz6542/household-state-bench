"""CPU fixed-geometry/ray gates only; no native camera/readability evidence."""
from copy import deepcopy
import unittest

from household_state_bench.dinner_work_detail_camera_v6 import audit_points, detail_candidates


class DinnerWorkDetailCameraTests(unittest.TestCase):
    def setUp(self):
        self.stations = {'chopping_board': [0., 1., 0.], 'stove': [1., 1., 0.], 'input_counter': [0., 1., 2.]}
        matrix = [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.], [0., 0., 0., 1.]]
        self.camera = dict(eye=[0., 0., 3.], view=matrix, projection=matrix, width=600, height=400)

    def test_candidates_use_public_anchor_only_and_do_not_mutate_it(self):
        original = deepcopy(self.stations)
        for kind in ('chop', 'stir'):
            candidates = detail_candidates(self.stations, kind)
            self.assertEqual(len(candidates), 9)
            self.assertEqual(candidates, detail_candidates(self.stations, kind))
            anchor = self.stations['chopping_board' if kind == 'chop' else 'stove']
            self.assertTrue(all(row['target'] == [anchor[0], anchor[1]+.18, anchor[2]] for row in candidates))
            self.assertTrue(all(row['eye'][2] > anchor[2] for row in candidates))
        self.assertEqual(self.stations, original)

    def test_offscreen_bounds_fail_even_if_rays_are_clear(self):
        audit = audit_points([[0., 0., 0.], [1.2, 0., 0.]], self.camera, lambda eye, target: [])
        self.assertFalse(audit['all_in_frame'])
        self.assertTrue(audit['all_rays_clear'])
        self.assertFalse(audit['readability_validated'])

    def test_target_surface_can_pass_but_foreground_actor_or_fixture_blocks(self):
        hits = lambda eye, target: [dict(object_id=7, ray_distance=.1)]
        self.assertFalse(audit_points([[0., 0., 0.]], self.camera, hits)['all_rays_clear'])
        self.assertTrue(audit_points([[0., 0., 0.]], self.camera, hits, target_ids=[7])['all_rays_clear'])
        foreground = lambda eye, target: [dict(object_id=7, ray_distance=.1), dict(object_id=-1, ray_distance=.2)]
        self.assertFalse(audit_points([[0., 0., 0.]], self.camera, foreground, target_ids=[7])['all_rays_clear'])

    def test_invalid_or_empty_geometry_does_not_claim_a_pass(self):
        self.assertFalse(audit_points([], self.camera, lambda eye, target: [])['all_in_frame'])
        with self.assertRaises(ValueError):
            detail_candidates(self.stations, 'ready')
        self.stations['input_counter'] = list(self.stations['stove'])
        with self.assertRaises(ValueError):
            detail_candidates(self.stations, 'stir')


if __name__ == '__main__':
    unittest.main()
