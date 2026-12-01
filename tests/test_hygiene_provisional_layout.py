"""New CPU geometry/authority boundaries; no SDK or historical test replay."""
import copy
import json
from pathlib import Path
import unittest
import uuid

from household_state_bench import hygiene_provisional_layout as h
from household_state_bench.geometry_inspection import identity, multiply, transform, trs_matrix
from household_state_bench.native_visual_candidate_v1 import LEGACY_EMPTY_ERROR


def candidate(matrix):
    return dict(status='PROVISIONAL_BOUNDS_CONSISTENT_CANDIDATE',
        provisional_body_from_source_rows=matrix, **{k:False for k in (
            'FRAME_BOUND','anchor_ready','native_authority','action_authority','native_ready','semantic_anchor_validated')})


class ProvisionalInitialLayout(unittest.TestCase):
    def test_changed_selected_data_rejected_even_when_file_and_plan_agree(self):
        pins={key:'0'*64 for key in h.PYTHON_CLOSURE | h.DATA_FILES}
        review=dict(status='PASS',scope='hygiene_provisional_layout_source_and_input_gates',
            source_sha256={key:pins[key] for key in h.PYTHON_CLOSURE},
            selected_data_sha256={key:pins[key] for key in h.DATA_FILES})
        h.validate_source_review(review,pins)
        root=Path(__file__).resolve().parents[1]
        folder=root/'build'/('hygiene_data_map_cpu_'+uuid.uuid4().hex);folder.mkdir(parents=True)
        try:
            replacement=folder/'asset_manifest.json'
            replacement.write_text('{"replacement":"synthetic current file"}',encoding='utf-8')
            changed=dict(pins);changed['assets/after_work_hygiene_v1.json']=h.sha(replacement)
            self.assertEqual(changed['assets/after_work_hygiene_v1.json'],h.sha(replacement))
            with self.assertRaises(ValueError):h.validate_source_review(review,changed)
        finally:
            replacement.unlink();folder.rmdir()

    def test_floor_snap_record_preserves_original_request_after_target_mutation(self):
        point=[1.,.4064,2.];snap=[1.,.1775,2.]
        raw=h.floor_snap_record(point,snap)
        point[1]=snap[1]+.002
        snap[0]=99.
        self.assertEqual(raw['requested'],[1.,.4064,2.])
        self.assertEqual(raw['snapped'],[1.,.1775,2.])

    def test_one_authored_source_pose_accounts_for_body_mapping(self):
        A = h.source_pose([[-.0175,0,-.0175],[.1125,.2025,.0175]], [0,1,0,0], [.2225,.002,0])
        self.assertAlmostEqual(A[0][3], .27)
        self.assertEqual(transform([.10,.145,0],A), [.17,.147,0.])
        M = trs_matrix([.3,.1,-.2], [0,1,0,0])
        B = h.initial_body_pose(candidate(M), A)
        combined = multiply(B,M)
        self.assertLess(max(abs(combined[i][j]-A[i][j]) for i in range(4) for j in range(4)),1e-12)
        self.assertEqual(h.parent_origin('faucet_fixture',{}, {'faucet_fixture':A}), [.27,.002,0.])

    def test_authority_or_ambiguous_input_cannot_be_promoted(self):
        c = candidate(identity()); c['anchor_ready'] = True
        with self.assertRaises(ValueError): h.initial_body_pose(c,identity())
        c = candidate(identity()); c['status'] = 'AMBIGUOUS_PROVISIONAL_BOUNDS_CANDIDATES'
        with self.assertRaises(h.Unsupported): h.initial_body_pose(c,identity())

    def test_positive_bounds_keep_point_unresolved_and_reject_partial_capture(self):
        point=dict(min=[0.,0.,0.],max=[0.,0.,0.],available=False,error=LEGACY_EMPTY_ERROR)
        box=dict(min=[0.,0.,0.],max=[1.,1.,1.],available=False,error=LEGACY_EMPTY_ERROR)
        observation=dict(collection_errors=[],native_visual_node_count=2,nodes=[
            dict(index=0,mesh_bb=point,world_rows=identity()),dict(index=1,mesh_bb=box,world_rows=identity())])
        b=h.positive_world_boxes(observation)
        self.assertEqual(b['unresolved_node_indices'],[0]); self.assertEqual(len(b['boxes']),1)
        self.assertFalse(b['live_drawable_membership_verified'])
        observation['collection_errors']=['synthetic partial read']
        with self.assertRaises(h.Unsupported):h.positive_world_boxes(observation)

    def test_overlap_is_raw_separate_from_existing_one_mm_flag(self):
        objects={'a':{'boxes':[dict(node_index=1,min=[0.,0.,0.],max=[1.,1.,1.])]},
                 'b':{'boxes':[dict(node_index=2,min=[.9995,0.,0.],max=[2.,1.,1.])]}}
        rows=h.overlap_rows(objects)
        self.assertEqual(len(rows),1)
        self.assertFalse(rows[0]['reported_positive_box_intersections'][0]['exceeds_existing_1mm_each_axis'])
        objects['b']['boxes'][0]['min'][0]=.998
        self.assertTrue(h.overlap_rows(objects)[0]['reported_positive_box_intersections'][0]['exceeds_existing_1mm_each_axis'])

    def test_draft_seed_none_refuses_and_nonfinite_raw_is_not_zeroed(self):
        root=Path(__file__).resolve().parents[1]
        folder=root/'build'/('hygiene_provisional_cpu_'+uuid.uuid4().hex);folder.mkdir(parents=True)
        try:
            p=folder/'plan.json';h.write(p,dict(kind='hygiene_provisional_initial_layout_v1',mode=h.MODE,status='DRAFT',seed=None))
            with self.assertRaises(ValueError):h.preflight(root,p,h.sha(p))
            h.write(folder/'raw.json',dict(point=[float('nan'),float('inf'),-float('inf')]))
            self.assertEqual(json.loads((folder/'raw.json').read_text())['point'],['NaN','+Infinity','-Infinity'])
        finally:
            for p in folder.iterdir():p.unlink()
            folder.rmdir()


if __name__ == '__main__':unittest.main()
