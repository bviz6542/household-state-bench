"""Original food mesh/topology and v5 definition checks, not native evidence."""
from collections import Counter
import json
import math
from pathlib import Path
import shutil
import unittest
import uuid

from household_state_bench import dinner_recipe_v5 as recipe

ROOT = Path(__file__).resolve().parents[1]


class DinnerRecipeV5Tests(unittest.TestCase):
    def setUp(self):
        self.base = ROOT/'build/dinner-v5-recipe-tests'/uuid.uuid4().hex[:8]
        self.base.mkdir(parents=True)
        self.addCleanup(lambda: shutil.rmtree(self.base))

    def test_metric_render_and_body_meshes_are_closed_and_outward(self):
        for kind in ('carrot', 'onion'):
            for collision in (False, True):
                with self.subTest(kind=kind, collision=collision):
                    geometry = recipe.procedural_food_geometry(kind, collision=collision)
                    vertices, edges, volume = geometry['vertices'], Counter(), 0.
                    for _, face in geometry['faces']:
                        for a, b in zip(face, face[1:]+face[:1]):
                            edges[(a, b)] += 1
                        p = vertices[face[0]]
                        for k in range(1, len(face)-1):
                            q, r = vertices[face[k]], vertices[face[k+1]]
                            volume += (p[0]*(q[1]*r[2]-q[2]*r[1]) +
                                       p[1]*(q[2]*r[0]-q[0]*r[2]) +
                                       p[2]*(q[0]*r[1]-q[1]*r[0])) / 6.
                    self.assertTrue(edges)
                    self.assertTrue(all(count == edges[(b, a)] == 1 for (a, b), count in edges.items()))
                    self.assertGreater(volume, 1e-6)
                    self.assertTrue(all(math.isfinite(v) for p in vertices for v in p))
                    self.assertTrue(all(.002 < v < .20 for v in geometry['dimensions']))

    def test_render_decorations_do_not_enlarge_body_collision(self):
        for kind in ('carrot', 'onion'):
            render = recipe.procedural_food_geometry(kind)
            body = recipe.procedural_food_geometry(kind, collision=True)
            self.assertGreater(len(render['vertices']), len(body['vertices']))
            self.assertTrue(all(a <= b+1e-12 for a, b in zip(body['dimensions'], render['dimensions'])))
        with self.assertRaisesRegex(ValueError, 'declared'):
            recipe.procedural_food_geometry('renamed_potato')

    def test_generated_configs_reference_real_distinct_metric_meshes(self):
        receipt = recipe.write_v5_extra_ingredient_assets(self.base)
        self.assertEqual(set(receipt['objects']), {'carrot', 'onion'})
        self.assertEqual(len(receipt['files']), 10)
        self.assertFalse(receipt['external_meshes_used'])
        self.assertFalse(receipt['native_layout_validated'])
        self.assertEqual(receipt['collision_margin_m'], .002)
        for kind, row in receipt['objects'].items():
            config = json.loads((self.base/row['config']).read_text())
            self.assertNotEqual(config['render_asset'], config['collision_asset'])
            self.assertTrue(config['is_collidable'])
            self.assertGreater(config['mass'], 0)
            self.assertEqual(config['margin'], .002)
            self.assertEqual(row['collision_margin_m'], config['margin'])
            for key in ('render_asset', 'collision_asset'):
                mesh = self.base/config[key]
                self.assertTrue(mesh.is_file())
                lines = mesh.read_text().splitlines()
                material = mesh.parent/next(x.split(' ', 1)[1] for x in lines if x.startswith('mtllib '))
                self.assertTrue(material.is_file())
                self.assertTrue(any(x.startswith('v ') for x in lines))
                self.assertTrue(any(x.startswith('f ') for x in lines))
        self.assertEqual(receipt, recipe.write_v5_extra_ingredient_assets(self.base))
        (self.base/'carrot.obj').write_text('preserve unexpected old asset')
        with self.assertRaisesRegex(ValueError, 'Preserve existing'):
            recipe.write_v5_extra_ingredient_assets(self.base)

    def test_v5_goals_and_timing_do_not_relabel_the_v4_experiment(self):
        folder = ROOT/'benchmark/scenarios/dinner_preparation_v5'
        definition = json.loads((folder/'definition.json').read_text(encoding='utf-8'))
        self.assertEqual(tuple(definition['ingredient_ids']), recipe.INGREDIENT_IDS)
        self.assertEqual(len(definition['task_objects']), definition['task_instance_count'])
        self.assertEqual(definition['task_instance_count'], 13)
        self.assertEqual(len({o['id'] for o in definition['task_objects']}), 13)
        self.assertEqual(tuple(definition['final_dining_object_ids']), recipe.FINAL_DINING_IDS)
        self.assertEqual(definition['authored_processing_times_seconds']['cook_after_all_adds'], 25.)
        self.assertTrue(definition['work_flow']['human_stir_required'])
        self.assertEqual({k: tuple(v) for k, v in definition['initial_setting']['proposed_ingredient_offsets_xz_m'].items()},
                         recipe.INGREDIENT_OFFSETS)
        self.assertIn(definition['status'], ('DEFINITION_ONLY', 'CPU_CONTRACT_TESTED',
            'NATIVE_LAYOUT_VALIDATED', 'NATIVE_REFERENCE_VALIDATED', 'MODEL_EVALUATED'))
        if definition['native_ready']:
            self.assertIn(definition['status'], ('NATIVE_REFERENCE_VALIDATED', 'MODEL_EVALUATED'))
        self.assertEqual(definition['model_evaluation']['expected_static_action_count'], 14)
        self.assertFalse(definition['model_evaluation']['v4_protocol_reusable_without_change'])
        old = json.loads((ROOT/'benchmark/scenarios/dinner_preparation_v4/definition.json').read_text(encoding='utf-8'))
        self.assertEqual(len(old['ingredient_ids']), 3)
        self.assertEqual(old['authored_processing_times_seconds']['cook_after_all_adds'], 8)

    def test_new_food_footprint_proposals_do_not_overlap_each_other(self):
        boxes = []
        for kind in ('carrot', 'onion'):
            bounds = recipe.procedural_food_geometry(kind, collision=True)['bounds']
            offset = recipe.INGREDIENT_OFFSETS[kind]
            margin = recipe.COLLISION_MARGIN_M
            boxes.append(((bounds[0][0]+offset[0]-margin, bounds[0][2]+offset[1]-margin),
                          (bounds[1][0]+offset[0]+margin, bounds[1][2]+offset[1]+margin)))
        (alo, ahi), (blo, bhi) = boxes
        self.assertTrue(any(ahi[i] < blo[i] or bhi[i] < alo[i] for i in (0, 1)))

    def test_versioned_resources_match_without_a_false_model_protocol(self):
        source = ROOT/'benchmark/scenarios/dinner_preparation_v5'
        packaged = ROOT/'src/household_state_bench/data/scenarios/dinner_preparation_v5'
        names = {p.relative_to(source).as_posix() for p in source.rglob('*.json')}
        self.assertEqual(names, {'definition.json', 'motion_bindings.json', 'external_asset_manifest.json',
                                 'checklist.json', 'private/human_variations.json'})
        for name in names:
            self.assertEqual((source/name).read_bytes(), (packaged/name).read_bytes())
        self.assertFalse((source/'inference_protocol.json').exists())
        policies = json.loads((source/'private/human_variations.json').read_text(encoding='utf-8'))
        self.assertTrue(all(set(p['ingredient_tie_break']) == set(recipe.INGREDIENT_IDS) for p in policies['policies']))
        self.assertTrue(all(type(p['executed']) is bool and p['native_reference_runs'] >= int(p['executed'])
                            for p in policies['policies']))


if __name__ == '__main__':
    unittest.main()
