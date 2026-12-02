"""Producer/reader agreement and rejection of unusable fixed-layout proposals."""
from dataclasses import asdict
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from household_state_bench import dinner_motion_showcase_v9 as producer
from household_state_bench import dinner_wash_approach_v9 as reader


SINK=(-1.,.9,2.)


def proposal(first_eligible=.05):
    fixtures=[]
    for offset in producer.WASH_APPROACH_OFFSETS:
        for index,material in enumerate(producer.WASH_MATERIAL_IDS):
            geometry=producer.wash_material_config(material,.11,SINK,front_offset_world_x_m=offset)
            good=offset>=first_eligible
            fixtures.append(dict(material_id=material,condition_front_offset_world_x_m=offset,
                status='RENDERED_REQUIRES_VISUAL_REVIEW',work_phase_sample_count=11,
                valid_work_sample_count=11 if good else 0,all_work_samples_valid=good,work_phase_native_span_seconds=1.,
                setup_navmesh={'actual_navmesh_setup_valid':True},actual_gm_empty_after_cleanup=True,
                actual_pose_restore_max_error=0.,actual_food_restore_max_error=0.,geometry=geometry,
                actual_before_factory=dict(human_base_position=[-.9,.18,1.4],human_base_yaw=.2,
                    food_native_id=900+index,food_world_aabb_size=[.09,.12,.11],
                    food_transform_columns=[[0.,0.,-1.,0.],[0.,1.,0.,0.],[1.,0.,0.,0.],[*geometry['target_world'],1.]])))
    return producer.wash_approach_calibration_proposal(fixtures)


def load(document,sink=SINK):
    with patch.object(Path,'read_text',return_value=json.dumps(document)):
        return reader.load_wash_approach('operator-proposal.json',sink)


class WashApproachReaderTests(unittest.TestCase):
    def test_real_producer_schema_yields_typed_minimal_proposal_without_historical_ids(self):
        document=proposal();plan=load(document)
        self.assertEqual(plan.chosen_front_offset_world_x_m,.05)
        self.assertEqual(tuple(plan.materials),reader.MATERIAL_IDS)
        for material,selected in plan.materials.items():
            self.assertIsInstance(selected,reader.WashMaterialApproach)
            self.assertEqual(selected.material_id,material)
            self.assertEqual(selected.target_world,(-.95,.88,2.))
            self.assertEqual(selected.stance_world,(-.9,.18,1.4));self.assertEqual(selected.yaw_radians,.2)
            self.assertAlmostEqual(selected.hand_separation_m,.1045)
            self.assertEqual(selected.food_rotation_columns,((0.,0.,-1.),(0.,1.,0.),(1.,0.,0.)))
        self.assertTrue(plan.proposal_only);self.assertFalse(plan.native_ready);self.assertTrue(plan.full_reference_must_walk)
        self.assertNotIn('food_native_id',json.dumps(asdict(plan)))
        self.assertEqual(document,proposal())

    def test_chosen_offset_must_be_smallest_eligible_with_five_unique_materials(self):
        bad=[]
        selected_larger=proposal();selected_larger['chosen_front_offset_world_x_m']=.1;bad.append(selected_larger)
        duplicate=proposal();duplicate['conditions'][0]['material_ids'][1]='tomato_a';bad.append(duplicate)
        false_count=proposal();false_count['conditions'][1]['qualified_fixture_count']=4;bad.append(false_count)
        incomplete=proposal();incomplete['conditions'].pop();bad.append(incomplete)
        for document in bad:
            with self.subTest(document=document):
                with self.assertRaises(ValueError):load(document)
        self.assertEqual(load(proposal(first_eligible=0.)).chosen_front_offset_world_x_m,0.)
        self.assertEqual(load(proposal(first_eligible=.1)).chosen_front_offset_world_x_m,.1)

    def test_current_sink_target_condition_width_and_hand_formula_must_match(self):
        for change in ('target','condition','width','separation','selected_ids','label'):
            document=proposal();geometry=document['selected_material_targets']['potato']
            if change=='target':geometry['target_world'][0]+=.001
            elif change=='condition':geometry['front_offset_world_x_m']=.1
            elif change=='width':geometry['actual_world_aabb_width_m']=.15
            elif change=='separation':geometry['hand_separation_m']=.12
            elif change=='selected_ids':document['selected_material_stances']['unknown']=document['selected_material_stances'].pop('potato')
            else:geometry['material_id']='carrot'
            with self.subTest(change=change):
                with self.assertRaises(ValueError):load(document)
        with self.assertRaises(ValueError):load(proposal(),sink=(-.8,.9,2.))

    def test_affine_rotation_and_all_used_native_values_must_be_finite_and_proper(self):
        for change in ('reflection','scale','affine','nan_translation','nan_stance','nan_yaw','nan_box','nan_matrix'):
            document=proposal();snapshot=document['selected_material_stances']['onion'];matrix=snapshot['food_transform_columns']
            if change=='reflection':matrix[0][2]=1.
            elif change=='scale':matrix[0][2]=-1.01
            elif change=='affine':matrix[2][3]=.02
            elif change=='nan_translation':matrix[3][1]=float('nan')
            elif change=='nan_stance':snapshot['human_base_position'][0]=float('nan')
            elif change=='nan_yaw':snapshot['human_base_yaw']=float('inf')
            elif change=='nan_box':snapshot['food_world_aabb_size'][0]=float('nan')
            else:matrix[0][0]=float('nan')
            with self.subTest(change=change):
                with self.assertRaises(ValueError):load(document)
        document=proposal();document['selected_material_stances']['onion']['food_transform_columns'][0][2]-=1e-6
        self.assertEqual(load(document).materials['onion'].food_rotation_columns[0][2],-1.000001)

    def test_pre_entry_grasp_snapshot_can_differ_from_the_qualified_work_target(self):
        document=proposal()
        document['selected_material_stances']['potato']['food_transform_columns'][3][:3]=[1.,1.1,-3.]
        material=load(document).materials['potato']
        self.assertEqual(material.target_world,tuple(document['selected_material_targets']['potato']['target_world']))
        self.assertFalse(hasattr(material,'food_source_position'))

    def test_proposal_scope_cannot_be_relabelled_as_native_or_task_model_success(self):
        for field,value in (('native_ready',True),('proposal_only',False),('full_reference_must_walk',False),
                            ('full_task_success',True),('model_requests',1),('task_trials',1),
                            ('workflow_work_credit',1),('required_valid_work_samples_per_material',10)):
            document=proposal();document[field]=value
            with self.subTest(field=field):
                with self.assertRaises(ValueError):load(document)


if __name__=='__main__':unittest.main()
