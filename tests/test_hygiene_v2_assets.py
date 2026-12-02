"""New source-geometry boundaries, without Habitat or a model import."""
import json
import math
from pathlib import Path
from contextlib import contextmanager
import unittest
import uuid

from household_state_bench.hygiene_assets import glb
from household_state_bench.hygiene_v2_assets import definitions,read_glb_geometry,build,EXISTING_MOVABLE_IDS,NEW_MOVABLE_IDS


@contextmanager
def workspace_case(root):
    # Windows managed directories reject tempfile's mode0700 descendants.
    # Normal workspace-inherited ACLs work; retain the small QA files in build.
    path=root/('asset_test_'+uuid.uuid4().hex);path.mkdir()
    yield path


class HygieneV2AssetBoundaries(unittest.TestCase):
    def test_garment_parts_have_explicit_proximal_distal_frames(self):
        rows=definitions();garments=[v for v in rows.values() if v['kind']=='visual_context_candidate_not_task_movable']
        self.assertEqual(len(garments),7)
        for row in garments:
            a,b=row['proximal_local_m'],row['distal_local_m']
            self.assertAlmostEqual(math.dist(a,b),row['reference_length_m'])
            self.assertIsNone(row['native_bone_name']);self.assertTrue(row['binding_status'].startswith('PENDING'))
        self.assertEqual(rows['night_clothes_torso_overlay']['length_axis_local'],[0,1,0])
        self.assertEqual(rows['night_clothes_left_upper_arm']['length_axis_local'],[0,0,1])

    def test_declared_storage_supports_are_real_source_geometry(self):
        rows=definitions()
        for key in ('open_linen_shelf','open_laundry_hamper','dry_vanity_table'):
            row=rows[key]
            points=([row['interior_floor_source_m']] if key=='open_laundry_hamper' else [s['point'] for s in row['support_surfaces_source_m']])
            for point in points:
                candidates=[]
                for vertices,_,_ in row['parts']:
                    for i in range(0,len(vertices),3):
                        tri=vertices[i:i+3]
                        if all(abs(v[1]-point[1])<1e-9 for v in tri):candidates+=tri
                self.assertTrue(candidates)
                self.assertLessEqual(min(v[0] for v in candidates),point[0]);self.assertGreaterEqual(max(v[0] for v in candidates),point[0])
                self.assertLessEqual(min(v[2] for v in candidates),point[2]);self.assertGreaterEqual(max(v[2] for v in candidates),point[2])

    def test_nozzle_direction_and_grip_are_unambiguous(self):
        row=definitions()['hairdryer'];a,b=row['air_axis_tail_local_m'],row['tip_local_m']
        vector=[b[i]-a[i] for i in range(3)]
        self.assertEqual(vector[:2],[0,0]);self.assertGreater(vector[2],0)
        self.assertLess(row['grip_local_m'][1],a[1]);self.assertEqual(row['air_axis_local'],[0,0,1])

    def test_metric_glb_roundtrip_and_distinct_silhouettes(self):
        root=Path(__file__).resolve().parents[1]/'build/hygiene-v2'
        root.mkdir(parents=True,exist_ok=True)
        with workspace_case(root) as temp:
            dimensions={}
            for key,spec in definitions().items():
                path=Path(temp)/(key+'.glb');path.write_bytes(glb(spec['parts']))
                doc,parts=read_glb_geometry(path);points=[p for vertices,_ in parts for p in vertices]
                self.assertEqual(doc['nodes'],[{'mesh':0}]);self.assertTrue(all(math.isfinite(x) for p in points for x in p))
                dimensions[key]=[max(p[i] for p in points)-min(p[i] for p in points) for i in range(3)]
            self.assertGreater(dimensions['shampoo'][1],.22)
            self.assertLess(dimensions['shampoo'][0],.09)
            self.assertGreater(dimensions['hairdryer'][2],.25)
            self.assertGreater(dimensions['night_clothes_bundle'][0],.30)
            self.assertLess(dimensions['night_clothes_bundle'][1],.11)

    def test_reuse_rights_and_native_limits_survive_build(self):
        repo=Path(__file__).resolve().parents[1];root=repo/'build/hygiene-v2';root.mkdir(parents=True,exist_ok=True)
        with workspace_case(root) as temp:
            out=Path(temp)/'generated';m=build(repo,out,previews=False)
            self.assertEqual(set(m['movable_ids']),set(EXISTING_MOVABLE_IDS+NEW_MOVABLE_IDS))
            cup=next(x for x in m['reused_assets'] if x['id']=='rinse_cup')
            self.assertNotEqual(cup['license'],'CC0-1.0');self.assertTrue(cup['distribution_rights_status'].startswith('BLOCKED'))
            towel=next(x for x in m['reused_assets'] if x['id']=='face_towel');self.assertEqual(towel['license'],'CC-BY-4.0')
            self.assertEqual(m['logical_movable_count'],9);self.assertFalse(m['native_ready'])
            for row in m['generated_assets']:
                config=json.loads((repo/row['object_config']).read_text())
                self.assertEqual(config['render_asset'],'mesh.glb');self.assertEqual(config['collision_asset'],'mesh.glb')
                self.assertFalse(row['native_grip_validated']);self.assertFalse(row['native_support_validated'])
            with self.assertRaises(FileExistsError):build(repo,out,previews=False)


if __name__=='__main__':unittest.main()
