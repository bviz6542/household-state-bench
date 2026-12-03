import unittest
import json
from pathlib import Path
from household_state_bench.workspace_flow_v6 import InterdependentWorkspaceWorkflow
from household_state_bench.workspace_interdependent_v6 import boxes_overlap,human_laptop_route,contribution_from_events
from household_state_bench.workspace_seated_flow_v4 import ITEMS,DESTINATIONS
from household_state_bench.workspace_seated_state_v4 import flow_digest


def observation():
    return dict(supports={**dict.fromkeys(ITEMS,'old_desk'),'usb_cable':'new_desk'},
        held_by=dict.fromkeys(ITEMS,None),stable=dict.fromkeys(ITEMS,True),
        native_ids={k:i+10 for i,k in enumerate(ITEMS)},human_hands_free=True,
        both_hands_free=True,human_reach_valid=True,keyboard_slot_clear=False)


class CoupledWorkspace(unittest.TestCase):
    def setUp(self):
        self.o=observation();self.f=InterdependentWorkspaceWorkflow();self.f.bind(self.o['native_ids'])

    def move(self,actor,item):
        f,o=self.f,self.o;f.claim(actor,item,o);f.ack_grasp(actor,item,o['native_ids'][item],True)
        o['supports'][item]=DESTINATIONS[item];f.ack_release(actor,item,o['native_ids'][item],o)
        if item=='usb_cable':o['keyboard_slot_clear']=True

    def work(self,kind):
        f,o=self.f,self.o;f.start_work(kind,o);f.advance(f.durations[kind],o)
        f.commit_work(o,dict(measurement_source='native_adapter',actor='human',item=f.work['item'],
            native_id=f.work['native_id'],samples=20,max_joint_component_change=.02,max_native_link_rotation_change=.02))

    def test_slot_occupancy_blocks_keyboard_for_both_actors_but_leaves_other_help(self):
        for actor in('human','robot'):
            with self.assertRaises(ValueError):self.f.claim(actor,'keyboard',self.o)
        help=self.f.help_set(self.o)
        self.assertIn(('MOVE','usb_cable','cable_storage'),help)
        self.assertIn(('MOVE','usb_dock','new_desk'),help)
        self.assertNotIn(('MOVE','keyboard','new_desk'),help)

    def test_either_actor_clears_current_new_desk_cable_without_fake_source_facts(self):
        for actor in('human','robot'):
            self.setUp();self.move(actor,'usb_cable')
            self.assertEqual(self.f.events[0]['actual_source'],'new_desk_work_area')
            self.assertIn(('MOVE','keyboard','new_desk'),self.f.help_set(self.o))

    def test_current_use_protection_and_two_works_have_no_fake_intermediate_ack(self):
        with self.assertRaises(ValueError):self.f.claim('robot','laptop',self.o)
        self.work('save_session')
        self.assertFalse(self.f.work_enabled('connect_dock',self.o))
        self.move('robot','usb_cable')
        for item in('laptop','keyboard','mouse','usb_dock'):self.move('human',item)
        self.work('resume_work');self.assertTrue(self.f.complete(self.o))
        self.assertEqual(self.f.completed_work,{'save_session','resume_work'})
        self.o['keyboard_slot_clear']=False;self.assertFalse(self.f.complete(self.o))

    def test_typed_state_preserves_v6_but_rejects_extra_mutable_fields(self):
        self.assertEqual(flow_digest(self.f),flow_digest(self.f))
        self.f.extra=[]
        with self.assertRaises(RuntimeError):flow_digest(self.f)

    def test_physical_volume_check_distinguishes_lifted_from_occupying(self):
        area=dict(min=[0.,.76,0.],max=[.3,.80,.15])
        self.assertTrue(boxes_overlap(area,dict(min=[.1,.76,.02],max=[.2,.78,.1])))
        self.assertFalse(boxes_overlap(area,dict(min=[.1,.90,.02],max=[.2,.92,.1])))

    def test_clearance_requires_current_geometry_not_only_a_claim(self):
        self.f.claim('robot','usb_cable',self.o)
        with self.assertRaises(ValueError):self.f.claim('human','usb_cable',self.o)
        with self.assertRaises(ValueError):self.f.claim('human','keyboard',self.o)
        self.assertFalse(self.f.work_enabled('resume_work',self.o))
        self.f.ack_grasp('robot','usb_cable',self.o['native_ids']['usb_cable'],True)
        self.o['held_by']['usb_cable']='robot';self.o['supports']['usb_cable']=None
        with self.assertRaises(ValueError):self.f.ack_release('robot','usb_cable',self.o['native_ids']['usb_cable'],self.o)

    def test_public_protocol_and_packaged_definition_are_exact_and_static(self):
        root=Path(__file__).resolve().parents[1]
        for p in(root/'benchmark/scenarios/workspace_relocation_v6').glob('*.json'):
            self.assertEqual(p.read_bytes(),(root/'src/household_state_bench/data/scenarios/workspace_relocation_v6'/p.name).read_bytes())
        p=json.loads((root/'benchmark/scenarios/workspace_relocation_v6/inference_protocol.json').read_text())
        commands=['MOVE '+k+' '+DESTINATIONS[k]for k in ITEMS]+['WAIT']
        self.assertTrue(all(x in p['neutral_prompt'].splitlines()for x in commands))
        self.assertNotIn('18s',p['neutral_prompt']);self.assertNotIn('prepare_first',p['neutral_prompt'])
        self.assertIn('keyboard_area',p['object_ids']);self.assertFalse(p['human_future_included'])

    def test_laptop_front_route_applies_before_transport_job_is_registered(self):
        self.assertTrue(human_laptop_route({},dict(laptop=dict(actor='human'))))
        self.assertTrue(human_laptop_route(dict(type='transport',key='laptop'),{}))
        self.assertFalse(human_laptop_route({},dict(laptop=dict(actor='robot'))))
        self.assertFalse(human_laptop_route(dict(type='work_transition',key='laptop'),{}))
        self.assertTrue(human_laptop_route(dict(type='transport',key='mouse'),{}))
        self.assertFalse(human_laptop_route(dict(type='transport',key='usb_dock'),{}))
        self.assertTrue(human_laptop_route({},dict(keyboard=dict(actor='human'))))

    def test_opt_in_qwen_v6_uses_its_protocol_and_robot_controller(self):
        from household_state_bench.workspace_qwen_v5 import public_protocol,QwenWorkspaceV5World
        from household_state_bench.workspace_qwen_v6 import QwenWorkspaceV6World
        root=Path(__file__).resolve().parents[1]
        self.assertIn('keyboard_area',public_protocol(root,QwenWorkspaceV6World.PROTOCOL)['object_ids'])
        self.assertEqual(QwenWorkspaceV6World._schedule_robot,QwenWorkspaceV5World._schedule_robot)
        self.assertEqual(QwenWorkspaceV6World.WORK_COUNT,2)
        p=public_protocol(root,QwenWorkspaceV6World.PROTOCOL)
        self.assertEqual(p['wait_native_seconds'],QwenWorkspaceV6World.WAIT_NATIVE_SECONDS)
        self.assertIn('60 actual control intervals',p['neutral_prompt'])

    def test_joint_goal_with_human_fallback_does_not_give_robot_transport_credit(self):
        events=[dict(type='release_ACK',actor='human',item='laptop',native_id=7,tick=10,world_time=1.)]
        d=contribution_from_events(events,True)
        self.assertTrue(d['joint_goal_success']);self.assertFalse(d['robot_physical_transport_verified'])
        self.assertEqual(d['robot_deliveries'],[])

    def test_only_real_release_acks_count_and_partial_episode_stays_partial(self):
        events=[dict(type='transport_started',actor='robot',item='mouse'),
            dict(type='release_ACK',actor='robot',item='usb_cable',native_id=8,tick=10,world_time=1.),
            dict(type='work_native_ACK',kind='save_session',world_time=2.)]
        d=contribution_from_events(events,False)
        self.assertFalse(d['joint_goal_success']);self.assertEqual(len(d['robot_deliveries']),1)
        self.assertEqual(d['robot_releases_before_source_finish_ACK'][0]['item'],'usb_cable')

    def test_finger_proxy_is_derived_from_declared_urdf_box_end(self):
        from household_state_bench.workspace_keyboard_grip_v6 import box_end
        p=Path(__file__).resolve().parent/'fixtures/workspace_finger_proxy.urdf'
        self.assertEqual(box_end(str(p),'right_index3'),(-.02,0.,0.))

    def test_premature_keyboard_choice_is_feedback_not_runtime_failure(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        from household_state_bench.workspace_qwen_v6 import QwenWorkspaceV6World
        from household_state_bench.workspace_qwen_v5 import QwenWorkspaceV5World
        w=QwenWorkspaceV6World.__new__(QwenWorkspaceV6World)
        w.jobs={};w.robot_pending=None;w.decisions=[];w.max_decisions=64
        w.robot_client=SimpleNamespace(choose=lambda *a:dict(valid=True,action='MOVE keyboard new_desk'))
        w.sim=SimpleNamespace(get_world_time=lambda:0.);w.tick=w.frames=w.policy_requests=0
        w.events=[];w.out=Path('unused_no_files_written');w.flow=self.f;w.robot_feedback=[]
        w.capture_now=lambda:None;w._operator_heartbeat=lambda *a:None;w.write=lambda *a:None
        w.start_transport=lambda uid,key:self.f.claim('robot',key,self.o)
        w.wait_intervals=60
        with patch('household_state_bench.workspace_qwen_v5.export_input',return_value=({'model_images':[]},{})):
            w._schedule_robot()
        self.assertEqual(w.robot_pending['outcome'],'REJECTED_PRECONDITION')
        self.assertFalse(w.robot_pending['success']);self.assertEqual(w.robot_pending['remaining'],60)
        self.assertEqual(self.f.claims,{})
        self.assertNotIn('Work area occupied: clear the keyboard footprint before delivery',QwenWorkspaceV5World.REJECTED_PRECONDITIONS)

    def test_clear_torso_does_not_hide_a_monitor_in_front_of_the_hand(self):
        import numpy as np
        from types import SimpleNamespace
        from unittest.mock import patch
        from household_state_bench.workspace_interdependent_v6 import InterdependentWorkspaceWorld
        from household_state_bench.workspace_natural_carry_v5 import NaturalCarryWorkspaceWorld
        w=InterdependentWorkspaceWorld.__new__(InterdependentWorkspaceWorld)
        w.np=np;w.mn=SimpleNamespace(Vector3=lambda p:p)
        w.hs=SimpleNamespace(geo=SimpleNamespace(Ray=lambda eye,direction:(eye,direction)))
        w.items={'mouse':SimpleNamespace(object_id=30,translation=[1.,1.,0.])}
        w.jobs={1:dict(type='transport',key='mouse')}
        w.actor=lambda uid:SimpleNamespace(sim_obj=SimpleNamespace(object_id=10,link_object_ids={12:0}),
            ee_transform=lambda h:SimpleNamespace(translation=[1.,1.,0.]))
        hit=SimpleNamespace(object_id=99,ray_distance=.5)
        w.sim=SimpleNamespace(cast_ray=lambda *a,**k:SimpleNamespace(hits=[hit]))
        with patch.object(NaturalCarryWorkspaceWorld,'camera_clear',return_value=True):
            self.assertFalse(w.camera_clear([0.,0.,0.],[0.,1.,0.],'human'))
            hit.object_id=30
            self.assertTrue(w.camera_clear([0.,0.,0.],[0.,1.,0.],'human'))
            hit.object_id=12
            self.assertTrue(w.camera_clear([0.,0.,0.],[0.,1.,0.],'human'))
            hit.object_id=99;w.jobs={}
            self.assertTrue(w.camera_clear([0.,0.,0.],[0.,1.,0.],'human'))


if __name__=='__main__':unittest.main()
