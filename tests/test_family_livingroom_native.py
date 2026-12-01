"""Task adapter boundaries with explicit fakes, never a native run."""
import ast
from contextlib import contextmanager
import json
from pathlib import Path
import shutil
from types import SimpleNamespace as NS
import unittest
import uuid

import numpy as np

from household_state_bench.native_family_livingroom import FamilyLivingroomWorld,LivingroomReference,actual_elapsed,recordable,native_pose_snapshot
from household_state_bench.family_qwen_policy import feedback_prompt
from household_state_bench.family_workflow import BAG_MEMBERS
from household_state_bench.family_livingroom_workflow import LivingRoomFamilyWorkflow

ROOT=Path(__file__).resolve().parents[1]


@contextmanager
def fixture():
    root=ROOT/'build/test_livingroom_native';root.mkdir(parents=True,exist_ok=True)
    path=root/uuid.uuid4().hex;path.mkdir()
    try:yield path
    finally:shutil.rmtree(path)


class LivingroomAdapterBoundaries(unittest.TestCase):
    def seated_pack_context(self):
        ref,unused,human,unused_gm,clock=self.fake_hold();clock[0]=0.;trace=[]
        class Vector:
            def __new__(cls,*v):return np.asarray(v[0] if len(v)==1 else v,dtype=float)
            @staticmethod
            def y_axis():return np.asarray([0.,1.,0.])
        class Quaternion:
            def __init__(self,*args):self.vector=np.zeros(3);self.scalar=1.
            @staticmethod
            def rotation(*args):return Quaternion()
            def __mul__(self,other):return self
            def transform_vector(self,v):return v
        class Grasp:
            is_grasped=False;snap_idx=None;wrong=False
            def snap_to_obj(self,native_id,force):
                trace.append('native_snap');self.is_grasped=True;self.snap_idx=999 if self.wrong else native_id
            def desnap(self,force):self.is_grasped=False;self.snap_idx=None
        gm=Grasp();robot_gm=NS(is_grasped=False,snap_idx=None)
        keys=list(BAG_MEMBERS)+[i for values in BAG_MEMBERS.values() for i in values]
        ref.initial_ids={key:i for i,key in enumerate(keys)}
        items={key:NS(object_id=i,translation=np.asarray([.5,.4,1.]),rotation=Quaternion()) for key,i in ref.initial_ids.items()}
        for obj in items.values():obj.transformation=NS(transform_point=lambda p,obj=obj:obj.rotation.transform_vector(p)+obj.translation)
        # Bag transform storage uses one explicit numeric fake Matrix4.
        for bag in BAG_MEMBERS:items[bag].transformation=np.eye(4)
        ref.w.items=items;ref.w.mn=NS(Vector3=Vector,Quaternion=Quaternion,Rad=float,Matrix4=lambda m:np.asarray(m).copy())
        ref.w.bounds=lambda obj:(np.asarray([-.1,0.,-.1]),np.asarray([.1,.1,.1]))
        ref.w.seat_world=np.asarray([0.,0.,0.]);human.base_pos=np.asarray([4.,0.,4.]);human.base_rot=0.
        ref.w.grasp=lambda uid:robot_gm if uid==0 else gm
        ref.flow=LivingRoomFamilyWorkflow();ref.flow.bind_native_ids(ref.initial_ids)
        def stage(key,kind):
            c=ref.flow.claim_transport(key,kind,'robot');ref.flow.ack_grasp(key,'robot',ref.evidence(key,'robot',grasp_verified=True))
            ref.flow.ack_release(key,'robot',c['destination'],ref.evidence(key,'robot',zone=c['destination'],released=True,hand_empty=True,support_verified=True,support_id=142))
        stage('backpack','SupplyBag');stage('reading_book','SupplyItem')
        ref.jobs={};ref.idle_seated_pose=None;ref.current_seated_cache=None;ref.pose_records=[];ref.packed=set();ref.finished=set();ref.member_ids={b:[] for b in BAG_MEMBERS};ref.work_target=None
        ref.event=lambda *a,**kw:None;ref.reach=lambda *a:self.fail('Seated work must not call standing pickup reach')
        ref.route=lambda uid,target:trace.append(('route',human.base_pos.tolist(),list(target))) or [np.asarray(target)]
        def move(uid,points):trace.append('navigate_seat');human.base_pos=ref.w.seat_world.copy();points.clear();return True
        ref.move=move
        def restore():trace.append('restore');human.base_pos=np.asarray([4.,0.,4.])
        pose=NS(joints=[0.,0.,0.,1.],offset=np.eye(4),base=np.eye(4),original=([0.,0.,0.,1.],np.eye(4),np.eye(4)),audit=lambda:dict(packing_work_pose_fit=True),restore=restore)
        ref.seated_pose=lambda bag:(trace.append('seated_fit') or pose,np.zeros(3))
        ref.standing_reset=lambda:trace.append('standing_reset')
        return ref,human,gm,clock,trace,pose

    def test_same_bag_reuses_actual_pose_without_second_FK_or_apply(self):
        ref,human,gm,clock,trace,pose=self.seated_pack_context()
        ref.start_pack_job('reading_book','backpack');ref.advance_human_work(ref.jobs[1])
        clock[0]=30.;ref.w.tick=300;self.assertTrue(ref.after_native_interval(ref.jobs[1]))
        baseline=ref.current_seated_cache['native_readback']
        ref.seated_pose=lambda bag:self.fail('Same bag must not refit')
        pose.apply=lambda:self.fail('Same bag must not reapply or correct drift')
        reused,target=ref.seated_work_pose('backpack')
        self.assertIs(reused,pose);self.assertIs(ref.current_seated_cache['native_readback'],baseline)
        self.assertEqual(trace.count('seated_fit'),1)
        row=ref.evidence_rows[-1];self.assertTrue(row['accepted']);self.assertFalse(row['did_run_FK']);self.assertFalse(row['did_apply_pose'])

    def test_new_bag_or_real_transport_gets_one_new_fit_and_clears_cache(self):
        ref,human,gm,clock,trace,pose=self.seated_pack_context()
        ref.start_pack_job('reading_book','backpack');ref.advance_human_work(ref.jobs[1])
        ref.seated_work_pose('suitcase');self.assertEqual(trace.count('seated_fit'),2)
        self.assertIs(ref.idle_seated_pose,pose);self.assertEqual(ref.current_seated_cache['bag'],'suitcase')
        ref.leave_seat_for_transport();self.assertIsNone(ref.current_seated_cache);self.assertIsNone(ref.idle_seated_pose)
        ref.seated_work_pose('backpack');self.assertEqual(trace.count('seated_fit'),3)
        self.assertEqual(ref.current_seated_cache['bag'],'backpack')

    def test_same_bag_pose_target_or_transform_drift_rejects_without_refit(self):
        for failure,gate in [('joint','current_native_pose'),('bag','bag_unchanged'),('target','target_unchanged'),('fit','current_pose_fit')]:
            with self.subTest(failure=failure):
                ref,human,gm,clock,trace,pose=self.seated_pack_context()
                ref.start_pack_job('reading_book','backpack');ref.advance_human_work(ref.jobs[1])
                ref.seated_pose=lambda bag:self.fail('Invalid same-bag cache must not trigger a fallback refit')
                if failure=='joint':human.sim_obj.joint_positions[:]=[np.sin(.001),0.,0.,np.cos(.001)]
                elif failure=='bag':ref.w.items['backpack'].transformation[0,3]+=.001
                elif failure=='target':ref.w.packing_target=lambda bag:np.asarray([0.,.001,0.])
                else:pose.audit=lambda:dict(packing_work_pose_fit=False)
                with self.assertRaisesRegex(RuntimeError,'no refit or drift correction'):ref.seated_work_pose('backpack')
                row=ref.evidence_rows[-1];self.assertFalse(row['accepted']);self.assertFalse(row['subpredicates'][gate]);self.assertFalse(row['did_run_FK'])

    def test_seated_pack_claim_navigation_same_id_attach_then_clock_start(self):
        ref,human,gm,clock,trace,pose=self.seated_pack_context()
        ref.start_pack_job('reading_book','backpack');job=ref.jobs[1]
        self.assertFalse(gm.is_grasped);self.assertEqual(job['phase'],'to_seat')
        self.assertEqual(trace[0][2],ref.w.seat_world.tolist())
        self.assertEqual(ref.flow.current_progress()['slots']['input_slot_0'],'reading_book')
        ref.advance_human_work(job)
        self.assertLess(trace.index('seated_fit'),trace.index('native_snap'))
        self.assertEqual(gm.snap_idx,ref.initial_ids['reading_book']);self.assertEqual(job['phase'],'static_hold')
        self.assertEqual(job['hold_started'],clock[0]);self.assertEqual(ref.flow.current_progress()['committed_counts']['backpack'],0)
        self.assertEqual(ref.flow.current_progress()['slots']['input_slot_0'],'reading_book')
        attached=next(r for r in ref.evidence_rows if r.get('stage')=='ACTUAL_SAME_ID_ATTACH_ACK')
        self.assertGreater(attached['table_origin_to_hand_distance_m'],0.)
        self.assertFalse(attached['standing_pick_reach_claimed']);self.assertFalse(attached['physical_contact_validated'])

    def test_failed_native_seated_attach_cannot_start_work_free_slot_or_hide(self):
        ref,human,gm,clock,trace,pose=self.seated_pack_context();gm.wrong=True
        ref.start_pack_job('reading_book','backpack')
        with self.assertRaisesRegex(RuntimeError,'same-ID grasp'):ref.advance_human_work(ref.jobs[1])
        self.assertEqual(ref.jobs[1]['phase'],'to_seat');self.assertFalse(ref.jobs[1]['held'])
        self.assertEqual(ref.flow.current_progress()['slots']['input_slot_0'],'reading_book')
        self.assertEqual(ref.flow.current_progress()['committed_counts']['backpack'],0);self.assertEqual(ref.packed,set())
        self.assertEqual(ref.evidence_rows[-1]['stage'],'ATTACH_FAILED');self.assertEqual(ref.evidence_rows[-1]['actual_grasp_native_id'],999)

    def test_idle_seated_work_does_not_restore_and_transport_restores_once_before_route(self):
        ref,human,gm,clock,trace,pose=self.seated_pack_context()
        ref.idle_seated_pose=pose;human.base_pos=ref.w.seat_world.copy()
        ref.start_pack_job('reading_book','backpack');job=ref.jobs[1]
        self.assertEqual(job['points'],[]);self.assertEqual(trace,[])
        ref.advance_human_work(job);clock[0]=30.;ref.w.tick=300
        self.assertTrue(ref.after_native_interval(job));del ref.jobs[1]
        self.assertNotIn('restore',trace);self.assertIs(ref.idle_seated_pose,pose)
        ref.jobs[0]=dict(kind='Wait');ref.flow.private_next_step=lambda:dict(kind='SupplyItem',object_id='crayons')
        ref.schedule()
        self.assertLess(trace.index('restore'),trace.index('standing_reset'))
        transport_route=next(r for r in trace if isinstance(r,tuple) and r[0]=='route')
        self.assertEqual(transport_route[1],[4.,0.,4.]);self.assertIsNone(ref.idle_seated_pose)
        ref.leave_seat_for_transport();self.assertEqual(trace.count('restore'),1)

    def test_props_top_bags_seventy_and_inherited_carry_use_identical_anchor(self):
        class Vec:
            def __new__(cls,value):return np.asarray(value,dtype=float)
            @staticmethod
            def y_axis():return np.asarray([0.,1.,0.])
        class Quaternion:
            def __init__(self,matrix=None):self.matrix=np.eye(3) if matrix is None else matrix
            @staticmethod
            def rotation(yaw,axis):
                c,s=np.cos(yaw),np.sin(yaw)
                return Quaternion(np.asarray([[c,0.,s],[0.,1.,0.],[-s,0.,c]]))
            def __mul__(self,other):return Quaternion(self.matrix@other.matrix)
            def transform_vector(self,p):return self.matrix@p
        ref=LivingroomReference.__new__(LivingroomReference)
        lo,hi=np.asarray([-.4,-.25,-.1]),np.asarray([.3,.2,.5])
        keys=list(BAG_MEMBERS)+[key for values in BAG_MEMBERS.values() for key in values]
        items={key:NS(object_id=i,translation=np.asarray([-2.,.5,3.]),rotation=Quaternion()) for i,key in enumerate(keys)}
        ee=np.asarray([1.2,1.4,-.7]);actor=NS(base_rot=.6,ee_transform=lambda hand:NS(translation=ee))
        ref.w=NS(np=np,items=items,bounds=lambda obj:(lo.copy(),hi.copy()),actor=lambda uid:actor,
            mn=NS(Quaternion=Quaternion,Vector3=Vec,Rad=float))
        for key,obj in items.items():
            expected=(lo+hi)*.5;expected[1]=lo[1]+.7*(hi[1]-lo[1]) if key in BAG_MEMBERS else hi[1]
            np.testing.assert_allclose(ref.local_grip(key),expected)
            ref.w.grasp=lambda uid: NS(is_grasped=True,snap_idx=obj.object_id)
            obj.transformation=NS(transform_point=lambda p,obj=obj:obj.rotation.transform_vector(p)+obj.translation)
            # Both actors' inherited attachment path must place exactly this
            # same local objective at the actual EE, including a carried yaw.
            for uid in (0,1):
                ref.update_held(uid,dict(key=key,held=True,carry_yaw=0.,carry_rotation=Quaternion()))
                np.testing.assert_allclose(ref.grip_world(key),ee,atol=1e-12)
        self.assertNotEqual(ref.local_grip('backpack')[1],ref.local_grip('snack_cup')[1])

    def test_common_visual_top_goal_all_bags_and_no_alternate_rule_fallback(self):
        rule=json.loads((ROOT/'benchmark/scenarios/family_travel_livingroom_v3/layout.json').read_text(encoding='utf-8'))['slots']['bag_work']['packing_target_rule']
        world=FamilyLivingroomWorld.__new__(FamilyLivingroomWorld);world.np=np
        world.layout=dict(slots=dict(bag_work=dict(packing_target_rule=rule)))
        bags=['backpack','suitcase','lunch_cooler','toiletry_bag']
        world.items={bag:NS(translation=np.asarray([i,.3+i,-i]),lo=np.asarray([-.3,-.02*(i+1),-.2]),hi=np.asarray([.3,.10+.12*i,.2])) for i,bag in enumerate(bags)}
        world.rotated_bounds=lambda obj:(obj.lo,obj.hi)
        for bag in bags:
            obj=world.items[bag];target=world.packing_target(bag);lo,hi=obj.lo+obj.translation,obj.hi+obj.translation
            np.testing.assert_allclose(target,[hi[0]-.025,hi[1]+.02,(lo[2]+hi[2])/2])
            self.assertGreater(target[1],hi[1]);self.assertNotAlmostEqual(target[1],lo[1]+min(.18,(hi[1]-lo[1])/2))
        # Missing legacy/unknown/altered rules must not silently choose a new
        # angle, bottom-relative height, per-bag target, or alternate threshold.
        for altered in ({},dict(rule,y_from_visual_bottom='min(.18,visual_height/2)'),dict(rule,y_from_visual_top_m=.03),dict(rule,edge='world_x_min')):
            world.layout['slots']['bag_work']['packing_target_rule']=altered
            with self.assertRaises(ValueError):world.packing_target('lunch_cooler')
        world.layout['slots']['bag_work']['packing_target_rule']=rule
        world.items['backpack'].hi[0]=float('nan')
        with self.assertRaises(ValueError):world.packing_target('backpack')
        ref,job,human,gm,clock=self.fake_hold();evidence=ref.hold_evidence(job)
        self.assertEqual(evidence['goal_semantics'],'VISUAL_TOP_PACKING_PROXY_NOT_PHYSICAL_INSIDE')
        self.assertEqual(ref.evidence_rows[-1]['goal_semantics'],evidence['goal_semantics'])

    def test_failure_result_preserves_primary_error_with_numpy_job_target(self):
        with fixture() as path:
            world=FamilyLivingroomWorld.__new__(FamilyLivingroomWorld);world.out=path;world.tick=4;world.sim=NS(get_world_time=lambda:.4)
            ref=LivingroomReference.__new__(LivingroomReference);ref.w=world;ref.error='original native fit failure';ref.terminal_native=None;ref.robot_client=None;ref.model_requests=0
            ref.frame_records=[];ref.flow=NS(current_progress=lambda:dict(complete=False));ref.jobs={1:dict(kind='PackItem',key='item',phase='static_hold',target=np.asarray([1,2,3]),pose=object())}
            ref.write_result();row=json.loads((path/'result.json').read_text(encoding='utf-8'))
            self.assertEqual(row['error'],'original native fit failure');self.assertEqual(row['status'],'ERROR');self.assertNotIn('target',row['pending_jobs']['1'])

    def fake_hold(self):
        ref=LivingroomReference.__new__(LivingroomReference)
        human=NS(sim_obj=NS(object_id=77,joint_positions=np.asarray([0.,0.,0.,1.]),get_link_ids=lambda:[0],get_link_num_joint_pos=lambda link:4,
            get_link_joint_pos_offset=lambda link:0,get_link_name=lambda link:'left_wrist'),offset_transform=np.eye(4),base_transformation=np.eye(4),ee_transform=lambda i:NS(translation=np.zeros(3)))
        gm=NS(is_grasped=True,snap_idx=41)
        pose=NS(joints=[0.,0.,0.,1.],offset=np.eye(4),base=np.eye(4),audit=lambda:dict(packing_work_pose_fit=True))
        clock=[29.9];items={'item':NS(object_id=41),'bag':NS(object_id=42,transformation=np.eye(4))}
        ref.evidence_rows=[];ref.static_references=[]
        ref.w=NS(np=np,actor=lambda uid:human,grasp=lambda uid:gm,items=items,surfaces={'work':NS(object_id=142)},supported=lambda *args:True,packing_target=lambda bag:np.zeros(3),
            sim=NS(get_world_time=lambda:clock[0]),dt=30.,write=lambda *args:None,append_evidence=lambda name,row:ref.evidence_rows.append(row),tick=299)
        ref.initial_ids={'item':41,'bag':42}
        job=dict(kind='PackItem',key='item',bag='bag',phase='static_hold',pose=pose,hold_started=0.,bag_transform=np.eye(4),static_reference=native_pose_snapshot(human),static_reference_id=0)
        return ref,job,human,gm,clock

    def test_native_antipodal_readback_preserves_actual_reference_not_controls(self):
        ref,job,human,gm,clock=self.fake_hold()
        job['pose'].joints=[0.,0.,0.,-1.]
        ref.snapshot_static_reference(job)
        self.assertEqual(job['static_reference']['joints'],[0.,0.,0.,1.])
        self.assertEqual(ref.static_references[0]['control_arguments']['joints'],[0.,0.,0.,-1.])
        human.sim_obj.joint_positions[:]*=-1
        self.assertTrue(ref.hold_evidence(job)['static_hold_verified'])
        row=ref.evidence_rows[-1]
        self.assertTrue(row['accepted']);self.assertEqual(row['static_comparison']['joint_error'],0.)
        self.assertEqual(row['actual_hand_native_id'],41);self.assertFalse(row['drift_correction_applied'])

    def test_actual_unit_orientation_drift_rejected_after_measurements_persist(self):
        ref,job,human,gm,clock=self.fake_hold()
        human.sim_obj.joint_positions[:]=[np.sin(.001),0.,0.,np.cos(.001)]
        with self.assertRaisesRegex(RuntimeError,'persisted subpredicates'):ref.hold_evidence(job)
        row=ref.evidence_rows[-1]
        self.assertFalse(row['accepted']);self.assertFalse(row['subpredicates']['static_pose'])
        self.assertGreater(row['static_comparison']['joint_error'],1e-5)
        self.assertTrue(row['subpredicates']['pose_fit']);self.assertTrue(row['subpredicates']['bag_support'])
        self.assertEqual(row['actual_ee_world'],[[0.,0.,0.],[0.,0.,0.]])
        self.assertEqual(row['work_support_native_id'],142);self.assertEqual(row['measurement_errors'],{})

    def test_prephysics_failure_captures_paused_raw_without_duplicate_video_tick(self):
        ref=LivingroomReference.__new__(LivingroomReference);seen=[]
        ref.w=NS(tick=0,sim=NS(get_world_time=lambda:0.));ref.native_start=0.;ref.max_seconds=1.;ref.jobs={};ref.error=None
        ref.flow=NS(current_progress=lambda:dict(complete=False));ref._last_captured_tick=-1;ref.write_result=lambda:None
        def capture(snapshot=None,record=True):
            seen.append((snapshot,record,ref.w.tick))
            if record:ref._last_captured_tick=ref.w.tick
        def fail():raise RuntimeError('Paused static gate failed')
        ref.capture=capture;ref.schedule=fail
        with self.assertRaisesRegex(RuntimeError,'Paused static gate failed'):ref.run()
        self.assertEqual(seen,[('initial',True,0),('failure_current',False,0)])
        self.assertIn('Paused static gate failed',ref.error)

    def test_static_hold_needs_current_same_id_and_unchanged_native_pose(self):
        ref,job,human,gm,clock=self.fake_hold()
        self.assertTrue(ref.hold_evidence(job)['static_hold_verified'])
        gm.snap_idx=99
        with self.assertRaises(RuntimeError):ref.hold_evidence(job)
        gm.snap_idx=41;human.sim_obj.joint_positions[0]=.1
        with self.assertRaises(RuntimeError):ref.hold_evidence(job)

    def test_requested_dt_or_early_clock_cannot_finish_thirty_second_hold(self):
        ref,job,human,gm,clock=self.fake_hold();seen=[]
        ref.update_held=lambda *args:None
        ref.flow=NS(advance_native_time=lambda now,e:seen.append(now),commit_pack=lambda *args:self.fail('Early commit'))
        self.assertFalse(ref.after_native_interval(job));self.assertEqual(seen,[29.9])
        self.assertEqual(actual_elapsed(1.,1.096),.09600000000000009)
        for bad in (1.,.9,float('nan')):
            with self.assertRaises(RuntimeError):actual_elapsed(1.,bad)

    def test_robot_dispatch_precedes_adaptive_human_claims(self):
        ref=LivingroomReference.__new__(LivingroomReference);order=[];ref.jobs={};ref.w=NS(tick=0)
        ref.event=lambda *args,**kwargs:None;ref.robot_client=None
        ref._robot_choice=lambda:order.append('robot') or dict(kind='SupplyBag',object_id='backpack')
        ref.start_transport_for=lambda uid,kind,key:ref.jobs.update({uid:dict(kind=kind,key=key)})
        ref.flow=NS(private_audit_log=lambda:{},private_next_step=lambda:order.append('human') or dict(kind='Wait'))
        ref.schedule();self.assertEqual(order,['robot','human'])

    def test_actual_feedback_schema_and_explicit_budget_failure(self):
        ref=LivingroomReference.__new__(LivingroomReference);ref.robot_feedback=[];ref.w=NS(tick=10,write=lambda *args:None)
        ref.feedback('WAIT','WAIT_COMPLETED',True,0,'Actual wait')
        self.assertIn('WAIT_COMPLETED',feedback_prompt(ref.robot_feedback))
        self.assertEqual(set(ref.robot_feedback[-1]),{'action','outcome','success','tick_start','tick_end','detail'})
        ref.robot_client=object();ref.model_requests=128
        with self.assertRaisesRegex(RuntimeError,'MODEL_DECISION_BUDGET_EXHAUSTED'):ref._robot_choice()

    def test_invalid_literal_is_a_negative_wait_not_a_successful_wait(self):
        from PIL import Image
        with fixture() as path:
            ref=LivingroomReference.__new__(LivingroomReference)
            ref.w=NS(tick=0,out=path,font=None,sim=NS(get_world_time=lambda:0.),capture_now=lambda target:dict(frames={k:Image.new('RGB',(16,16)) for k in ('bird','human','robot')},cameras={},projected_labels=[]),write=lambda *args:None)
            ref.work_target=None;ref.robot_feedback=[];ref.decisions=[];ref.jobs={};ref.model_requests=0
            ref.protocol=dict(object_ids=[],public_region_ids=[],neutral_prompt='Static public task',complete_static_grammar=['WAIT'])
            ref.robot_client=NS(choose=lambda *args:dict(action=None,raw_text='unknown action',parse_error='invalid'))
            self.assertIsNone(ref._robot_choice());self.assertEqual(ref.jobs[0]['wait_outcome'],'INVALID_OUTPUT');self.assertFalse(ref.jobs[0]['wait_success'])

    def test_native39_grammar_and_new_world_does_not_run_old_constructor(self):
        path=ROOT/'src/household_state_bench/native_family_livingroom.py';tree=ast.parse(path.read_text(encoding='utf-8'),feature_version=(3,9))
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='FamilyLivingroomWorld')
        init=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='__init__')
        self.assertNotIn('super().__init__',ast.unparse(init))
        ref=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='LivingroomReference')
        names=[n.func.attr for n in ast.walk(ref) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)]
        self.assertNotIn('interpolate_pack',names);self.assertNotIn('advance_pack',names)
        self.assertEqual(json.loads(json.dumps(recordable(np.asarray([np.float32(.25)])))) ,[.25])


if __name__=='__main__':unittest.main()
