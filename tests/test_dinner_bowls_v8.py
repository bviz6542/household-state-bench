"""Original cavity topology, staged fill and source config, without native claims."""
from collections import Counter
import json
from pathlib import Path
import shutil
import unittest
import uuid

from household_state_bench.dinner_bowls_v8 import (
    soup_bowl_geometry, liquid_geometry, inner_radius_at_y, next_fill_fraction,
    write_soup_bowl_assets, OPENING_Y_M, OUTER_RADIUS_M,
)


class DinnerBowlsV8Tests(unittest.TestCase):
    def test_concave_shell_and_outer_collision_are_closed_outward_and_metric(self):
        for collision in (False, True):
            geometry = soup_bowl_geometry(collision=collision)
            edges, volume = Counter(), 0.
            for _, face in geometry['faces']:
                for a, b in zip(face, face[1:]+face[:1]):edges[(a, b)] += 1
                p = geometry['vertices'][face[0]]
                for i in range(1, len(face)-1):
                    q, r = (geometry['vertices'][face[j]] for j in (i, i+1))
                    volume += (p[0]*(q[1]*r[2]-q[2]*r[1])+p[1]*(q[2]*r[0]-q[0]*r[2])+p[2]*(q[0]*r[1]-q[1]*r[0]))/6.
            self.assertTrue(all(n == edges[(b, a)] == 1 for (a, b), n in edges.items()))
            self.assertGreater(volume, 0.)
            self.assertAlmostEqual(geometry['dimensions'][0], OUTER_RADIUS_M*2)
            self.assertAlmostEqual(geometry['dimensions'][1], OPENING_Y_M)
        render = soup_bowl_geometry()
        # A hollow render has its inner floor at 1cm; no centre/lid at opening.
        self.assertIn((0., .010, 0.), render['vertices'])
        self.assertNotIn((0., OPENING_Y_M, 0.), render['vertices'])
        self.assertIn((0., OPENING_Y_M, 0.), soup_bowl_geometry(collision=True)['vertices'])

    def test_half_and_full_liquid_meshes_fit_the_actual_inner_profile(self):
        half, full = liquid_geometry(.5), liquid_geometry(1.)
        self.assertLess(half['center_y_m'], full['center_y_m'])
        self.assertLess(half['radius_m'], full['radius_m'])
        for mesh in (half, full):
            for x, y, z in mesh['vertices']:
                self.assertGreaterEqual(inner_radius_at_y(y+mesh['center_y_m'])-(x*x+z*z)**.5, .001999999)
            self.assertLess(mesh['top_y_m'], OPENING_Y_M)

    def test_each_scoop_advances_one_stage_without_regression_or_skipping(self):
        self.assertEqual(next_fill_fraction(0., .5), .5)
        self.assertEqual(next_fill_fraction(.5, 1.), 1.)
        self.assertEqual(next_fill_fraction(1., 1.), 1.)
        for before, after in ((0., 1.), (1., .5), (.5, 0.), (0., .25), (False, .5)):
            with self.assertRaises(ValueError):next_fill_fraction(before, after)

    def test_original_assets_zero_com_margin_and_honest_collision_provenance(self):
        workspace_temp = Path(__file__).resolve().parents[1]/'build/dinner-bowls-v8-tests'
        workspace_temp.mkdir(parents=True, exist_ok=True)
        root = workspace_temp/uuid.uuid4().hex
        root.mkdir(); self.assertTrue(root.resolve().is_relative_to(workspace_temp.resolve()))
        self.addCleanup(lambda: shutil.rmtree(root))
        receipt = write_soup_bowl_assets(root)
        self.assertTrue(receipt['original_project_geometry'])
        self.assertFalse(receipt['external_meshes_used'])
        self.assertTrue(receipt['render_has_open_concave_interior'])
        self.assertIn('no physical cavity', receipt['collision'])
        for row in receipt['configs'].values():
            self.assertEqual(row['COM'], [0., 0., 0.])
            self.assertFalse(row['compute_COM_from_shape'])
            self.assertEqual(row['margin'], .002)
            self.assertTrue((root/row['render_asset']).is_file())
            self.assertTrue((root/row['collision_asset']).is_file())
        self.assertEqual(receipt, write_soup_bowl_assets(root))
        (root/'soup_bowl.obj').write_text('preserve an unexpected asset')
        with self.assertRaisesRegex(ValueError, 'Preserve existing'):write_soup_bowl_assets(root)


if __name__ == '__main__':unittest.main()
