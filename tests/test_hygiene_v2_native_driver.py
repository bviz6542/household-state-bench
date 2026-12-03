"""New V2 integration boundaries only; no SDK/Env/model execution."""
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

from household_state_bench.hygiene_v2_native_driver import (
    PROFILE, DriverBlocked, EveningCareNativeDriver, _PrimitiveWorldView,
    validate_driver_plan, validate_phase_ack, acknowledge_use_grasp,
    acknowledge_use_release, require_special_work)
from household_state_bench.hygiene_v2_workflow import ITEMS, PHASES, EveningCareWorkflow
from household_state_bench.hygiene_v2_workflow import WORKS


def plan():
    return dict(mode='reference',native_driver_profile=PROFILE,private_policy='face_hair_teeth',
        control_budget=5000,phase_sample_counts={p:16 for phases in PHASES.values() for p in phases},
        spatial_standby_floor_world_m={'bathroom_1':{'0':[0.,0.,0.],'1':[1.,0.,0.]},
                                      'bedroom_1':{'0':[10.,0.,0.],'1':[11.,0.,0.]}})


def flow():
    return EveningCareWorkflow(dict(zip(ITEMS,range(100,109))))


def phase():
    rows=[dict(native_time_seconds=.1*(i+1),target=[.01*i,0.,0.],actual=[.01*i,0.,0.],
               hands_world=[[.01*i,0.,0.],[0.,0.,0.]],native_id=104) for i in range(3)]
    return dict(phase='towel_face_dry',measurement_source='native_adapter',trajectory_complete=True,
                work_pose_valid=True,samples=3,rows=rows)


class DriverBoundaryTests(unittest.TestCase):
    def test_import_has_no_native_or_model_side_effect(self):
        self.assertFalse(any(x in sys.modules for x in ('magnum','habitat','habitat_sim','torch','transformers')))

    def test_explicit_new_plan_has_no_model_or_boolean_sample_fallback(self):
        self.assertEqual(len(validate_driver_plan(plan())),15)
        for modify in ('model','bool_count','missing_phase'):
            p=plan()
            if modify=='model':p['mode']='qwen'
            if modify=='bool_count':p['phase_sample_counts']['sleep']=True
            if modify=='missing_phase':del p['phase_sample_counts']['shampoo_dispense']
            with self.assertRaises((DriverBlocked,ValueError)):validate_driver_plan(p)

    def test_geometry_world_is_rejected_before_native_helper_import(self):
        w=SimpleNamespace(plan=plan(),geometry_survey_mode=True)
        with self.assertRaisesRegex(DriverBlocked,'geometry-only'):EveningCareNativeDriver(w)
        self.assertNotIn('habitat_sim',sys.modules)

    def test_resident_tool_cannot_generate_artificial_supply(self):
        d=EveningCareNativeDriver.__new__(EveningCareNativeDriver);d.flow=flow()
        before=copy.deepcopy(d.flow.__dict__)
        with self.assertRaisesRegex(DriverBlocked,'Resident'):d.start_transport(0,'SUPPLY_ITEM','shampoo')
        self.assertEqual(d.flow.__dict__,before)

    def test_actual_use_same_id_and_release_cannot_be_timer_only(self):
        f=flow();f.begin_work('BrushTeeth','basin')
        with self.assertRaises(DriverBlocked):acknowledge_use_grasp(f,'toothbrush',999)
        acknowledge_use_grasp(f,'toothbrush',100)
        self.assertIsNone(f.support['toothbrush']);self.assertEqual(f.hands['human'],'toothbrush')
        with self.assertRaises(DriverBlocked):
            acknowledge_use_release(f,'toothbrush',100,'brush_rest_home',hand_empty=True,supported=False)
        self.assertEqual(f.hands['human'],'toothbrush')
        acknowledge_use_release(f,'toothbrush',100,'brush_rest_home',hand_empty=True,supported=True)
        self.assertEqual(f.support['toothbrush'],'brush_rest_home');self.assertIsNone(f.hands['human'])
        self.assertNotIn('BrushTeeth',f.completed)

    def test_phase_requires_nonstatic_raw_path_correct_ids_and_actual_clock(self):
        evidence=phase()
        self.assertTrue(validate_phase_ack(evidence,'towel_face_dry',3,0.,.31,104)['measured_motion_verified'])
        wrong=copy.deepcopy(evidence);wrong['rows'][1]['native_id']=105
        with self.assertRaises(DriverBlocked):validate_phase_ack(wrong,'towel_face_dry',3,0.,.31,104)
        stale=copy.deepcopy(evidence);stale['rows'][1]['native_time_seconds']=.1
        with self.assertRaises(DriverBlocked):validate_phase_ack(stale,'towel_face_dry',3,0.,.31,104)
        static=copy.deepcopy(evidence)
        for row in static['rows']:row.update(target=[0.,0.,0.],actual=[0.,0.,0.],hands_world=[[0.,0.,0.],[0.,0.,0.]])
        with self.assertRaisesRegex(ValueError,'static'):validate_phase_ack(static,'towel_face_dry',3,0.,.31,104)

    def test_dressing_and_sleep_block_without_actual_render_and_reviewed_bed(self):
        w=SimpleNamespace(resolved_layout={})
        for work in ('ChangeClothes','Sleep'):
            with self.assertRaisesRegex(DriverBlocked,'render-evidence'):require_special_work(work,w,None)
        require_special_work('WashFace',w,None)

    def test_nav_view_uses_explicit_resolved_station_and_preserves_world_layout(self):
        layout=dict(region_approach_offsets_world_m={})
        resolved=dict(region_approach_offsets_world_m={'brush_rest_home':{'1':[0.,0.,.5]}},
            stations={'vanity':dict(facing_target_world_m=[1.,1.,2.],approaches={
                '0':None,'1':dict(floor_request_world_m=[1.,0.,3.])})})
        w=SimpleNamespace(plan=plan(),layout=layout,resolved_layout=resolved,work_center=[0.,1.,0.],
                          actor=lambda uid:SimpleNamespace(base_pos=[2.,0.,2.],base_rot=.5))
        view=_PrimitiveWorldView(w)
        self.assertEqual(view.layout['approach_offsets_m']['station:vanity'],{'1':[0.,-1.,1.]})
        self.assertNotIn('approach_offsets_m',layout)
        self.assertEqual(view.layout['robot_initial_offset_m'],[2.,-1.,2.])

    def test_bed_transition_waits_for_current_partner_cleanup_without_claiming_sleep(self):
        f=flow();f.completed=set(WORKS)-{'Sleep'};f.worn_representation_verified=True
        f.support['night_clothes_bundle']='human_worn_semantic';f.used=set(ITEMS)
        f.begin_transport('robot','RETURN_ITEM','face_towel')
        d=EveningCareNativeDriver.__new__(EveningCareNativeDriver)
        d.flow=f;d.policy='face_hair_teeth';d.w=SimpleNamespace(tick=5)
        d.jobs={0:object()};d.actions={0:'RETURN_ITEM face_towel',1:'WAIT'};d.private_decisions=[]
        d.spatial=SimpleNamespace(clear_jobs={})
        d.schedule()
        self.assertNotIn(1,d.jobs);self.assertIsNone(f.active_work)
        self.assertIn('current partner transport',d.actions[1])

    def test_scripted_return_preference_uses_human_without_removing_robot_capability(self):
        f=flow();f.completed=set(WORKS)-{'Sleep'};f.worn_representation_verified=True
        f.support['night_clothes_bundle']='human_worn_semantic';f.used=set(ITEMS)
        f.support['face_towel']='basin_towel_stage'
        d=EveningCareNativeDriver.__new__(EveningCareNativeDriver)
        d.flow=f;d.policy='face_hair_teeth';d.w=SimpleNamespace(tick=5)
        d.jobs={};d.actions={0:'WAIT',1:'WAIT'};d.private_decisions=[]
        d.spatial=SimpleNamespace(clear_jobs={})
        attempted=[];d.start_transport=lambda uid,action,item:attempted.append((uid,action,item))
        d.schedule()
        self.assertEqual(attempted,[(1,'RETURN_ITEM','face_towel')])
        self.assertIn(('RETURN_ITEM','face_towel'),f.helpful_transports())
        # Both actors still pass the identical public current transport guards.
        self.assertEqual(f.begin_transport('robot','RETURN_ITEM','face_towel'),'used_towel_receiver')

    def test_robot_wait_does_not_artificially_delay_ready_bed_transition(self):
        for action in ('WAIT','WAIT after rejected model command','WAIT after invalid model output'):
            f=flow();f.completed=set(WORKS)-{'Sleep'};f.worn_representation_verified=True
            f.support['night_clothes_bundle']='human_worn_semantic';f.used=set(ITEMS)
            f.support['face_towel']='used_towel_receiver'
            d=EveningCareNativeDriver.__new__(EveningCareNativeDriver)
            d.flow=f;d.policy='face_hair_teeth';d.w=SimpleNamespace(tick=5)
            d.jobs={0:iter(())};d.access={0:dict(operation='WAIT')}
            d.actions={0:action,1:'WAIT'};d.private_decisions=[]
            d.spatial=SimpleNamespace(clear_jobs={},queue_work=lambda work:iter(()))
            d.all_grasps=lambda:[]
            d.schedule_human()
            self.assertIn(1,d.jobs)
            self.assertEqual(d.access[1]['work'],'Sleep')

    def test_wait_does_not_override_physical_clearance_or_held_object_guards(self):
        for obstacle in ('clearance','held'):
            f=flow();f.completed=set(WORKS)-{'Sleep'};f.worn_representation_verified=True
            f.support['night_clothes_bundle']='human_worn_semantic';f.used=set(ITEMS)
            f.support['face_towel']='used_towel_receiver'
            d=EveningCareNativeDriver.__new__(EveningCareNativeDriver)
            d.flow=f;d.policy='face_hair_teeth';d.w=SimpleNamespace(tick=5)
            d.jobs={0:iter(())};d.access={0:dict(operation='WAIT')}
            d.actions={0:'WAIT',1:'WAIT'};d.private_decisions=[]
            d.spatial=SimpleNamespace(clear_jobs={0:iter(())} if obstacle=='clearance' else {})
            d.all_grasps=lambda:[(0,0,SimpleNamespace(is_grasped=obstacle=='held'))]
            d.schedule_human()
            self.assertNotIn(1,d.jobs)

    def test_change_clothes_count_three_and_missing_local_standby_are_rejected(self):
        p=plan();p['phase_sample_counts']['change_clothes']=3
        with self.assertRaisesRegex(ValueError,'four'):validate_driver_plan(p)
        p=plan();del p['spatial_standby_floor_world_m']['bedroom_1']
        layout={'regions':{},'stations':{'vanity':{'room':'bedroom_1'}}}
        with self.assertRaisesRegex(ValueError,'actual layout room'):validate_driver_plan(p,layout)

    def test_room_standbys_follow_actual_three_room_layout_instead_of_fixed_two(self):
        layout=json.loads((Path(__file__).resolve().parents[1]/
            'benchmark/scenarios/after_work_hygiene_v2/layout_candidate.json').read_text(encoding='utf-8'))
        p=plan()
        with self.assertRaisesRegex(ValueError,'laundry'):validate_driver_plan(p,layout)
        p['spatial_standby_floor_world_m']['laundryroom_1']={'0':[20.,0.,0.],'1':[21.,0.,0.]}
        self.assertEqual(validate_driver_plan(p,layout),p['phase_sample_counts'])


if __name__=='__main__':unittest.main()
