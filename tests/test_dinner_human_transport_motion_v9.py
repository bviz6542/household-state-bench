"""Timing/native-authority checks; fake endpoints are not native visual proof."""
import ast
from copy import deepcopy
import importlib
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from household_state_bench import dinner_human_transport_motion_v9 as motion


class Matrix:
    def __init__(self,translation=(0.,0.,0.)):self.translation=tuple(translation)
    def __getitem__(self,c):return tuple(float(i==c)for i in range(3))+(0.,)if c<3 else self.translation+(1.,)
    def transform_point(self,p):return tuple(a+b for a,b in zip(self.translation,p))


class HumanTransportTests(unittest.TestCase):
    def setUp(self):
        native=patch.dict('sys.modules',{'magnum':SimpleNamespace(Vector3=lambda p:tuple(p))})
        native.start();self.addCleanup(native.stop)

    def make_motion(self,kind):
        sim=SimpleNamespace(now=0.);sim.get_world_time=lambda:sim.now
        target=(.2,1.,0.);start=(0.,1.,0.)if kind=='pickup'else(.2,1.1,0.)
        end=(.2,1.1,0.)if kind=='pickup'else(0.,1.,0.)
        base=motion._matrix_snapshot(Matrix())
        states=tuple(motion.NativePoseState(tuple(p),base,base)for p in(start,target,end))
        human=SimpleNamespace(base_pos=(0.,0.,0.),base_transformation=Matrix(),hand=start)
        human.ee_transform=lambda hand:Matrix(human.hand)
        obj=SimpleNamespace(object_id=5,transformation=Matrix(target if kind=='pickup'else start))
        gm=SimpleNamespace(ee_index=0,is_grasped=kind=='place',snap_idx=5 if kind=='place'else None)
        objmotion=motion.HumanTransportMotion(SimpleNamespace(sim=sim),human,obj,gm,kind,1,0,0.,1.2,
            states,(),target,(0.,0.,0.),Matrix(),(),(0.,0.,0.))
        def blend(a,b,alpha,unused):
            return motion.NativePoseState(tuple(x*(1-alpha)+y*alpha for x,y in zip(a.joints,b.joints)),a.offset,a.base)
        def apply(actor,state):actor.hand=tuple(state.joints)
        helper=SimpleNamespace(_sim=lambda env:env.sim)
        for patcher in(patch.object(motion,'_legacy',return_value=helper),patch.object(motion,'_blend_states',side_effect=blend),patch.object(motion,'_apply_state',side_effect=apply)):
            patcher.start();self.addCleanup(patcher.stop)
        return objmotion,sim

    def advance(self,obj,sim,first,last,held_update=False):
        for n in range(first,last+1):
            sim.now=n/10.;obj.apply()
            if held_update:obj.obj.transformation=Matrix(obj.human.hand)

    def test_waiting_for_real_grasp_cannot_finish_by_timer(self):
        obj,sim=self.make_motion('pickup');original=deepcopy(obj.obj.transformation.translation)
        obj.apply();self.advance(obj,sim,1,20)
        audit=obj.audit()
        self.assertEqual(audit['stage'],'awaiting_grasp');self.assertFalse(audit['completed'])
        self.assertTrue(audit['ready_to_grasp'])
        self.assertEqual(obj.obj.transformation.translation,original)
        with self.assertRaises(RuntimeError):obj.acknowledge_grasp()

    def test_actual_same_id_grasp_then_lift_completes_and_keeps_carry_pose(self):
        obj,sim=self.make_motion('pickup');obj.apply();self.advance(obj,sim,1,6)
        obj.grasp_manager.is_grasped=True;obj.grasp_manager.snap_idx=99
        with self.assertRaises(RuntimeError):obj.acknowledge_grasp()
        obj.grasp_manager.snap_idx=5;obj.acknowledge_grasp()
        self.advance(obj,sim,7,12,held_update=True)
        self.assertTrue(obj.audit()['completed']);self.assertEqual(obj.human.hand,(.2,1.1,0.))
        with self.assertRaises(RuntimeError):obj.acknowledge_grasp()

    def test_actual_hand_proximity_is_required_even_when_time_and_owner_match(self):
        obj,sim=self.make_motion('pickup');obj.apply();self.advance(obj,sim,1,6)
        obj.human.hand=(.8,1.,0.)
        self.assertFalse(obj.audit()['ready_to_grasp'])
        obj.grasp_manager.is_grasped=True;obj.grasp_manager.snap_idx=5
        with self.assertRaises(RuntimeError):obj.acknowledge_grasp()

    def test_place_requires_actual_release_then_retracts_without_moving_object(self):
        obj,sim=self.make_motion('place');obj.apply();self.advance(obj,sim,1,6,held_update=True)
        self.assertTrue(obj.audit()['ready_to_release'])
        with self.assertRaises(RuntimeError):obj.acknowledge_release()
        obj.grasp_manager.is_grasped=False;obj.grasp_manager.snap_idx=None;obj.acknowledge_release()
        release_position=obj.obj.transformation.translation
        self.advance(obj,sim,7,12)
        self.assertTrue(obj.audit()['completed']);self.assertEqual(obj.human.hand,(0.,1.,0.))
        self.assertEqual(obj.obj.transformation.translation,release_position)
        self.assertFalse(obj.audit()['native_grasp_updated_by_helper'])

    def test_release_gate_reads_actual_object_grip_not_only_requested_target(self):
        obj,sim=self.make_motion('place');obj.apply();self.advance(obj,sim,1,6,held_update=True)
        obj.obj.transformation=Matrix((3.,1.,0.))
        self.assertFalse(obj.audit()['ready_to_release'])
        obj.grasp_manager.is_grasped=False
        with self.assertRaises(RuntimeError):obj.acknowledge_release()

    def test_delayed_ack_preserves_full_post_grasp_lift_time(self):
        phase=motion.transport_phase('pickup',2.,None,duration_seconds=1.2)
        self.assertFalse(phase['complete']);self.assertEqual(phase['fraction'],1.)
        phase=motion.transport_phase('pickup',2.3,2.,duration_seconds=1.2)
        self.assertAlmostEqual(phase['fraction'],.5);self.assertFalse(phase['complete'])
        self.assertTrue(motion.transport_phase('pickup',2.6,2.,duration_seconds=1.2)['complete'])

    def test_clock_gap_root_change_and_wrong_ee_cannot_authorize_handoff(self):
        obj,sim=self.make_motion('pickup');obj.apply();sim.now=1.
        with self.assertRaises(RuntimeError):obj.apply()
        sim.now=.1;obj.grasp_manager.ee_index=1
        with self.assertRaises(RuntimeError):obj.apply()
        obj.grasp_manager.ee_index=0;obj.apply();self.advance(obj,sim,2,6)
        obj.human.base_transformation=Matrix((1.,0.,0.))
        self.assertFalse(obj.audit()['handoff_pose_valid'])

    def test_native_imports_are_lazy_and_solver_is_reused(self):
        source=Path(importlib.import_module(motion.__name__).__file__).read_text(encoding='utf-8')
        tree=ast.parse(source,feature_version=(3,9))
        imports='\n'.join(ast.get_source_segment(source,n)for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom)))
        self.assertNotIn('import magnum',imports);self.assertNotIn('import habitat',imports)
        self.assertIn('refine_standing_reach(env,target',source)
        self.assertIn('_prepare(env,target,human_uid,face_target=False)',source)
        self.assertIn('calculate_reach_pose(mn.Vector3(requested)',source)

    def test_actual_fk_forecast_slows_long_motion_without_advancing_clock_or_object(self):
        obj,sim=self.make_motion('pickup');base=obj.states[0].base
        states=tuple(motion.NativePoseState(p,base,base)for p in((0.,0.,0.),(.7,0.,0.),(.7,.1,0.)))
        original_hand=obj.human.hand;original_object=obj.obj.transformation.translation
        def state(human):return motion.NativePoseState(tuple(human.hand),base,base)
        with patch.object(motion,'_state',side_effect=state):
            chosen,receipt=motion._choose_native_duration(obj.env,obj.human,obj.obj,states,0,(),1.2)
        self.assertEqual(chosen,2.4)
        self.assertFalse(receipt['candidates'][0]['passes'])
        self.assertGreater(receipt['candidates'][0]['maximum_actual_hand_step_m'],.12)
        self.assertLessEqual(receipt['candidates'][-1]['maximum_actual_hand_step_m'],.10)
        self.assertEqual(sim.now,0.);self.assertEqual(obj.human.hand,original_hand)
        self.assertEqual(obj.obj.transformation.translation,original_object)
        self.assertEqual(receipt['runtime_step_guard_m'],.12)
        self.assertTrue(receipt['both_hands_checked'])

    def test_forecast_respects_requested_minimum_and_fails_closed_above_six_seconds(self):
        obj,sim=self.make_motion('pickup');base=obj.states[0].base;original=obj.human.hand
        def state(human):return motion.NativePoseState(tuple(human.hand),base,base)
        short=tuple(motion.NativePoseState(p,base,base)for p in((0.,0.,0.),(.1,0.,0.),(.1,.05,0.)))
        long=tuple(motion.NativePoseState(p,base,base)for p in((0.,0.,0.),(4.,0.,0.),(4.,.05,0.)))
        with patch.object(motion,'_state',side_effect=state):
            chosen,_=motion._choose_native_duration(obj.env,obj.human,obj.obj,short,0,(),2.)
            self.assertEqual(chosen,2.)
            with self.assertRaisesRegex(RuntimeError,'<=6 seconds'):
                motion._choose_native_duration(obj.env,obj.human,obj.obj,long,0,(),1.2)
        self.assertEqual(obj.human.hand,original);self.assertEqual(sim.now,0.)

    def test_six_second_authored_pick_retains_actual_speed_and_runtime_guards(self):
        obj,sim=self.make_motion('pickup');base=obj.states[0].base
        states=tuple(motion.NativePoseState(p,base,base)for p in((0.,0.,0.),(1.8,0.,0.),(1.8,.1,0.)))
        original=obj.human.hand
        with patch.object(motion,'_state',side_effect=lambda h:motion.NativePoseState(tuple(h.hand),base,base)):
            chosen,receipt=motion._choose_native_duration(obj.env,obj.human,obj.obj,states,0,(),1.2)
        self.assertEqual(chosen,6.);self.assertEqual(receipt['runtime_step_guard_m'],.12)
        self.assertLessEqual(receipt['candidates'][-1]['maximum_actual_hand_step_m'],.10)
        self.assertTrue(all(not row['passes']for row in receipt['candidates'][:-1]))
        self.assertEqual(obj.human.hand,original);self.assertEqual(sim.now,0.)

    def test_forecast_records_measured_start_end_hands_and_worst_step_location(self):
        obj,sim=self.make_motion('pickup');base=obj.states[0].base
        states=tuple(motion.NativePoseState(p,base,base)for p in((0.,0.,0.),(1.8,0.,0.),(1.8,.1,0.)))
        with patch.object(motion,'_state',side_effect=lambda h:motion.NativePoseState(tuple(h.hand),base,base)):
            _,receipt=motion._choose_native_duration(obj.env,obj.human,obj.obj,states,0,(),1.2)
        row=receipt['candidates'][-1];endpoints=row['segment_endpoint_hands'];worst=row['worst_step']
        self.assertEqual(endpoints[0]['start_hand_world'][0],[0.,0.,0.])
        self.assertEqual(endpoints[0]['end_hand_world'][0],[1.8,0.,0.])
        self.assertEqual(endpoints[1]['end_hand_world'][1],[1.8,.1,0.])
        self.assertIn(worst['hand'],(0,1));self.assertEqual(worst['segment'],0)
        self.assertAlmostEqual(worst['end_time_seconds']-worst['start_time_seconds'],.1)
        self.assertAlmostEqual(motion._norm(motion._sub(worst['to_hand_world'],worst['from_hand_world'])),worst['distance_m'])
        self.assertAlmostEqual(worst['distance_m'],row['maximum_actual_hand_step_m'])

    def test_sdk_request_compensation_preserves_actual_target_root_tolerance_and_original_pose(self):
        base=motion._matrix_snapshot(Matrix());human=SimpleNamespace(hand=(0.,1.,0.),other=(.7,.8,.9))
        human.ee_transform=lambda hand:Matrix(human.hand)
        target=(.2,1.,0.);requests=[];fits=[]
        def state(actor):
            observed=[list(c)for c in base];observed[3][0]+=getattr(actor,'roundtrip_delta',0.)
            return motion.NativePoseState(tuple(actor.hand)+tuple(actor.other),base,tuple(tuple(c)for c in observed))
        def apply(actor,pose):actor.hand=pose.joints[:3];actor.other=pose.joints[3:]
        controller=SimpleNamespace(reset=lambda base:None,calculate_stop_pose=lambda:None)
        def sdk_reach(requested,index_hand):
            requests.append(tuple(requested));controller.joint_pose=(requested[0]-.1,requested[1],requested[2],99.,99.,99.)
        controller.calculate_reach_pose=sdk_reach
        def prepare(env,requested,uid,**kwargs):
            self.assertIs(kwargs['face_target'],False)
            human.other=(.1,.2,.3)
            human.roundtrip_delta=1e-6
            return SimpleNamespace(method='actual_sdk_reach',restore=lambda:None,controller=controller,
                _v9_indices=((0,1,2),()),details={'seed_source':'SDK_bilateral_body_blend'})
        def refine(env,actual_target,**kwargs):
            fits.append((tuple(actual_target),kwargs));self.assertLessEqual(abs(human.hand[0]-target[0]),.025)
            self.assertEqual(human.other,(.1,.2,.3))
            human.hand=tuple(actual_target)
            return SimpleNamespace(audit=lambda:{'reach_fit':True},restore=lambda:None)
        legacy=SimpleNamespace(_sim=lambda env:SimpleNamespace(get_world_time=lambda:0.))
        with patch.object(motion,'_legacy',return_value=legacy),patch.object(motion,'_state',side_effect=state),patch.object(motion,'_apply_state',side_effect=apply),patch.object(motion,'_matrix_from_snapshot',return_value=Matrix()),patch('household_state_bench.dinner_work_motion_v9._prepare',side_effect=prepare),patch('household_state_bench.native_family_pose.refine_standing_reach',side_effect=refine):
            fitted,receipt=motion._fit_existing_reach(object(),human,target,human_uid=1,hand=0,base=base)
        self.assertGreater(len(requests),1);self.assertLessEqual(len(requests),5)
        self.assertTrue(all(abs(p[0]-target[0])<=.20 for p in requests))
        self.assertEqual(fits[0][0],target);self.assertEqual(fits[0][1]['tolerance'],.025)
        self.assertTrue(fits[0][1]['strict']);self.assertEqual(fitted.base,base)
        self.assertEqual(human.hand,(0.,1.,0.));self.assertEqual(receipt['actual_endpoint_tolerance_m'],.025)
        self.assertEqual(human.other,(.7,.8,.9));self.assertEqual(fitted.joints[3:],(.1,.2,.3))
        self.assertEqual(receipt['balanced_sdk_body_seed']['body_blend_weight'],.5)
        self.assertIs(receipt['balanced_sdk_body_seed']['face_target'],False)
        self.assertAlmostEqual(receipt['balanced_sdk_body_seed']['measured_root_roundtrip']['maximum_base_matrix_delta'],1e-6)
        self.assertTrue(receipt['final_root_roundtrip']['canonicalized_to_authoritative'])

    def test_small_native_root_roundtrip_is_measured_and_canonicalized_without_changing_authority(self):
        base=motion._matrix_snapshot(Matrix());observed=[list(c)for c in base];observed[3][0]=1e-6
        raw=motion.NativePoseState((1.,2.,3.),base,tuple(tuple(c)for c in observed))
        canonical,receipt=motion._canonical_root_state(raw,base,'fake_float32_roundtrip')
        self.assertEqual(canonical.base,base);self.assertEqual(canonical.joints,raw.joints);self.assertEqual(canonical.offset,raw.offset)
        self.assertEqual(raw.base[3][0],1e-6)
        self.assertAlmostEqual(receipt['maximum_base_matrix_delta'],1e-6)
        self.assertTrue(receipt['canonicalized_to_authoritative'])
        self.assertIn('NOT_CLASSIFIED_AS_FLOAT_ERROR',receipt['cause'])

    def test_real_root_shift_over_existing_two_mm_rejects_with_raw_measured_receipt(self):
        base=motion._matrix_snapshot(Matrix());observed=[list(c)for c in base];observed[3][0]=.003
        raw=motion.NativePoseState((1.,2.,3.),base,tuple(tuple(c)for c in observed))
        with self.assertRaisesRegex(RuntimeError,'existing2mm')as raised:
            motion._canonical_root_state(raw,base,'actual_excess_shift')
        receipt=raised.exception.root_receipt
        self.assertAlmostEqual(receipt['translation_delta_m'],.003)
        self.assertEqual(receipt['actual_base_columns'][3][0],.003)
        self.assertFalse(receipt['within_existing_root_envelope']);self.assertFalse(receipt['canonicalized_to_authoritative'])
        # Combined displacement also obeys the2mm norm, not just per-axis limits.
        observed[3][0]=.0019;observed[3][2]=.0019
        with self.assertRaises(RuntimeError):
            motion._canonical_root_state(motion.NativePoseState(raw.joints,base,tuple(tuple(c)for c in observed)),base,'diagonal_excess')

    def test_early_balanced_seed_failure_still_exposes_actual_root_diagnostic(self):
        base=motion._matrix_snapshot(Matrix());observed=[list(c)for c in base];observed[3][0]=.003
        altered=tuple(tuple(c)for c in observed);human=SimpleNamespace(changed=False)
        def state(actor):return motion.NativePoseState((0.,1.,0.),base,altered if actor.changed else base)
        def prepare(*args,**kwargs):
            human.changed=True
            return SimpleNamespace(details={'seed_source':'SDK_bilateral_body_blend'},restore=lambda:None)
        def apply(actor,pose):actor.changed=False
        helper=SimpleNamespace(_sim=lambda env:SimpleNamespace(get_world_time=lambda:0.))
        with patch.object(motion,'_legacy',return_value=helper),patch.object(motion,'_state',side_effect=state),patch.object(motion,'_apply_state',side_effect=apply),patch('household_state_bench.dinner_work_motion_v9._prepare',side_effect=prepare):
            with self.assertRaises(RuntimeError)as raised:
                motion._fit_existing_reach(object(),human,(.2,1.,0.),human_uid=1,hand=0,base=base)
        receipt=raised.exception.balanced_sdk_body_seed
        self.assertIsNotNone(receipt);self.assertAlmostEqual(receipt['measured_root_roundtrip']['translation_delta_m'],.003)
        self.assertEqual(raised.exception.native_mocap_seed_samples,[]);self.assertFalse(human.changed)

    def arm_lift_case(self,*,miss=False):
        base=motion._matrix_snapshot(Matrix());handoff=motion.NativePoseState((.2,1.,0.,.7,.8,.9),base,base)
        human=SimpleNamespace(sim_obj=SimpleNamespace(joint_positions=list(handoff.joints)),
            offset_transform=Matrix(),base_transformation=Matrix())
        human.ee_transform=lambda hand:Matrix(tuple(human.sim_obj.joint_positions[:3]))
        calls=[]
        def apply(actor,state):actor.sim_obj.joint_positions=list(state.joints)
        def refine(env,target,**kwargs):
            calls.append(kwargs);human.sim_obj.joint_positions=list(target)+[99.,99.,99.]
            if miss:human.sim_obj.joint_positions[1]+=.1
            return SimpleNamespace(audit=lambda:{'reach_fit':not miss},restore=lambda:None)
        patches=(patch.object(motion,'_legacy',return_value=SimpleNamespace(_sim=lambda env:SimpleNamespace(get_world_time=lambda:0.))),
            patch.object(motion,'_apply_state',side_effect=apply),
            patch.object(motion,'_lift_invariant_links',side_effect=lambda h,hand:{'spine1':tuple(h.sim_obj.joint_positions[3:]),'right_wrist':tuple(h.sim_obj.joint_positions[3:]),'left_foot':(0.,0.,0.)}),
            patch('household_state_bench.native_family_pose._named_links',return_value={}),
            patch('household_state_bench.native_family_pose._arm_groups',return_value=[dict(name='left_arm',start=0,count=3)]),
            patch('household_state_bench.native_family_pose.refine_standing_reach',side_effect=refine))
        for p in patches:p.start();self.addCleanup(p.stop)
        return human,handoff,calls

    def test_lift_reuses_arm_only_fit_and_keeps_exact_handoff_body_other_arm_and_feet(self):
        human,handoff,calls=self.arm_lift_case()
        after,receipt=motion._fit_active_arm_lift(object(),human,(.2,1.1,0.),human_uid=1,hand=0,handoff=handoff)
        self.assertEqual(len(calls),1);self.assertIs(calls[0]['allow_spine'],False)
        self.assertEqual(calls[0]['tolerance'],.025);self.assertIs(calls[0]['strict'],True)
        self.assertEqual(after.joints[:3],(.2,1.1,0.));self.assertEqual(after.joints[3:],handoff.joints[3:])
        self.assertEqual(after.base,handoff.base);self.assertEqual(after.offset,handoff.offset)
        self.assertEqual(receipt['maximum_nonactive_joint_change'],0.)
        self.assertEqual(receipt['maximum_spine_feet_opposite_arm_displacement_m'],0.)
        self.assertIs(receipt['second_SDK_body_sample'],False)
        self.assertEqual(tuple(human.sim_obj.joint_positions),handoff.joints)

    def test_unreachable_arm_only_lift_keeps_strict_endpoint_gate_and_restores_handoff(self):
        human,handoff,calls=self.arm_lift_case(miss=True)
        with self.assertRaisesRegex(RuntimeError,'unchanged25mm'):
            motion._fit_active_arm_lift(object(),human,(.2,1.1,0.),human_uid=1,hand=0,handoff=handoff)
        self.assertEqual(calls[0]['tolerance'],.025)
        self.assertEqual(tuple(human.sim_obj.joint_positions),handoff.joints)


if __name__=='__main__':unittest.main()
