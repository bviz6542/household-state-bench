"""Clock/ownership/transition contracts with real transport state machines.

The rigid transforms/FK are CPU doubles; these tests do not prove native reach
or visual grip quality. Real helpers and geometry must pass separate probes.
"""
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from household_state_bench import dinner_tool_transition_v9 as toolwork
from household_state_bench import dinner_human_transport_motion_v9 as transport


class Matrix:
    def __init__(self,value=(0.,0.,0.)):
        self.translation=tuple(value.translation if isinstance(value,Matrix)else value)
    def __getitem__(self,c):return tuple(float(i==c)for i in range(3))+(0.,)if c<3 else self.translation+(1.,)
    def __matmul__(self,other):return Matrix(tuple(a+b for a,b in zip(self.translation,other.translation)))
    def inverted(self):return Matrix(tuple(-v for v in self.translation))
    def transform_point(self,p):return tuple(a+b for a,b in zip(self.translation,p))


class Object:
    object_id=5
    def __init__(self):self.transformation=Matrix((.2,1.,0.))
    @property
    def translation(self):return self.transformation.translation


class ToolTransitionTests(unittest.TestCase):
    def setUp(self):
        self.sim=SimpleNamespace(now=0.);self.sim.get_world_time=lambda:self.sim.now
        self.human=SimpleNamespace(hand=(0.,1.,0.),base_pos=(0.,0.,0.),base_transformation=Matrix())
        self.human.ee_transform=lambda hand:Matrix(self.human.hand)
        self.obj=Object();self.snap_times=[];self.release_times=[]
        gm=SimpleNamespace(ee_index=1,is_grasped=False,snap_idx=None,_kinematic_mode=True,_keep_T=Matrix())
        def snap(native_id,**kwargs):
            gm.is_grasped=True;gm.snap_idx=native_id;self.snap_times.append(self.sim.now)
            # Model the actual SDK branch that ignores the supplied keep_T.
        def update():self.obj.transformation=self.human.ee_transform(1)@gm._keep_T
        def release(**kwargs):
            gm.is_grasped=False;gm.snap_idx=None;self.release_times.append(self.sim.now)
        gm.snap_to_obj=snap;gm.update_object_to_grasp=update;gm.desnap=release;self.gm=gm
        self.env=SimpleNamespace(sim=self.sim)
        legacy=SimpleNamespace(_sim=lambda env:env.sim,_human=lambda sim,uid:self.human,_object=lambda env,obj:obj)
        root=transport._matrix_snapshot(Matrix())
        def state(human):return transport.NativePoseState(tuple(human.hand),root,transport._matrix_snapshot(human.base_transformation))
        def apply(human,current):
            human.hand=tuple(current.joints);human.base_transformation=Matrix(current.base[3][:3])
        def blend(a,b,alpha,unused):
            self.assertEqual(a.base,b.base)
            return transport.NativePoseState(tuple(x*(1-alpha)+y*alpha for x,y in zip(a.joints,b.joints)),a.offset,a.base)
        def motion(kind,obj,target,now,gm,**kwargs):
            original=state(self.human);target=tuple(target)
            after=tuple(target[i]+(.1 if i==1 else 0.)for i in range(3))if kind=='pickup'else(0.,1.,0.)
            states=(original,transport.NativePoseState(target,root,original.base),transport.NativePoseState(after,root,original.base))
            grip=obj.transformation.inverted().transform_point(target if kind=='pickup'else self.human.hand)
            return transport.HumanTransportMotion(self.env,self.human,obj,gm,kind,1,1,now,1.2,states,(),
                target,grip,self.human.ee_transform(1).inverted()@obj.transformation,(),(0.,0.,0.))
        def pickup(env,obj,now,gm,**kwargs):return motion('pickup',obj,kwargs['grip_world'],now,gm)
        def place(env,obj,target,now,gm,**kwargs):return motion('place',obj,target,now,gm)
        patchers=[patch.dict('sys.modules',{'magnum':SimpleNamespace(Matrix4=Matrix,Vector3=lambda p:tuple(p))}),
            patch.object(toolwork,'_legacy',return_value=legacy),patch.object(transport,'_legacy',return_value=legacy),
            patch.object(toolwork,'_state',side_effect=state),patch.object(toolwork,'_apply_state',side_effect=apply),
            patch.object(transport,'_apply_state',side_effect=apply),patch.object(toolwork,'_blend_states',side_effect=blend),
            patch.object(transport,'_blend_states',side_effect=blend),
            patch.object(toolwork,'_blend_keep',side_effect=lambda a,b,f:Matrix(tuple(x*(1-f)+y*f for x,y in zip(a.translation,b.translation)))),
            patch.object(toolwork,'set_human_pickup_motion',side_effect=pickup),patch.object(toolwork,'set_human_place_motion',side_effect=place)]
        for patcher in patchers:patcher.start();self.addCleanup(patcher.stop)

    def make(self,change_root=False,work_hand=(.4,1.1,0.)):
        owner=self
        class Work:
            spherical_starts=()
            keep_transform=Matrix((.05,0.,0.))
            def __init__(self):
                self.pose=SimpleNamespace(human=owner.human);self.start_time=0.;self._sample={}
            def apply(self,now):
                owner.human.hand=tuple(work_hand);owner.gm.update_object_to_grasp()
                self._sample=dict(native_time_seconds=now,native_clock_matches_sample=True,
                    chop_motion_valid=now-self.start_time>1e-6)
            def audit(self):return deepcopy(self._sample)
        def factory():
            self.human.hand=tuple(work_hand)
            if change_root:self.human.base_transformation=Matrix((1.,0.,0.))
            self.obj.transformation=Matrix((9.,9.,9.))  # Unrecorded planning side effect must be restored.
            return Work()
        return toolwork.set_tool_work_transition(self.env,self.obj,factory,0.,self.gm,Matrix((.2,1.,0.)))

    def advance(self,motion,start,finish):
        for step in range(start,finish+1):
            self.sim.now=step/10.;motion.apply(self.sim.now)

    def test_planning_and_reach_preserve_actual_source_until_native_grasp(self):
        motion=self.make();self.assertEqual(self.obj.translation,(.2,1.,0.));self.assertEqual(self.human.hand,(0.,1.,0.))
        motion.apply(0.);self.advance(motion,1,5)
        self.assertFalse(self.gm.is_grasped);self.assertEqual(self.obj.translation,(.2,1.,0.));self.assertEqual(self.snap_times,[])
        self.advance(motion,6,6)
        self.assertEqual(self.snap_times,[.6]);self.assertEqual(self.gm.snap_idx,5)
        self.assertEqual(self.obj.translation,(.2,1.,0.));self.assertFalse(motion.work_active)

    def test_lift_and_blend_earn_no_work_time_and_start_actual_work_clock(self):
        motion=self.make();motion.apply(0.);self.advance(motion,1,17)
        self.assertFalse(motion.work_active);self.assertFalse(motion.audit()['chop_motion_valid'])
        self.assertIsNone(motion.last_valid_work_audit)
        self.advance(motion,18,18)
        self.assertTrue(motion.work_active);self.assertEqual(motion.work.start_time,1.8)
        self.assertFalse(motion.audit()['chop_motion_valid'])
        self.advance(motion,19,20)
        self.assertTrue(motion.audit()['chop_motion_valid']);self.assertEqual(motion.last_valid_work_audit['native_time_seconds'],2.)

    def test_return_uses_actual_release_retract_and_keeps_old_work_measurement_timestamp(self):
        motion=self.make();motion.apply(0.);self.advance(motion,1,20)
        motion.begin_return(2.);self.advance(motion,21,26)
        self.assertEqual(self.release_times,[2.6]);self.assertFalse(self.gm.is_grasped)
        self.assertEqual(self.obj.translation,(.2,1.,0.));self.assertFalse(motion.return_complete)
        self.assertFalse(motion.audit()['chop_motion_valid']);self.assertEqual(motion.last_valid_work_audit['native_time_seconds'],2.)
        self.advance(motion,27,32)
        self.assertTrue(motion.return_complete);self.assertEqual(self.human.hand,(0.,1.,0.))
        before=self.obj.translation;motion.restore();self.assertEqual(self.obj.translation,before)
        self.assertEqual(motion.audit()['actual_release_audit']['actual_release_native_time_seconds'],2.6)
        self.assertFalse(motion.audit()['support_verified_by_helper'])

    def test_clock_gaps_wrong_owner_and_premature_return_fail_instead_of_snapping(self):
        motion=self.make();motion.apply(0.)
        with self.assertRaises(RuntimeError):motion.begin_return(0.)
        self.sim.now=.5
        with self.assertRaises(RuntimeError):motion.apply(.5)
        self.assertEqual(self.snap_times,[])
        self.sim.now=0.;self.advance(motion,1,6);self.gm.snap_idx=99
        self.sim.now=.7
        with self.assertRaises(RuntimeError):motion.apply(.7)

    def test_planning_rejects_moved_root_and_restores_native_planning_state(self):
        with self.assertRaisesRegex(RuntimeError,'authoritative root'):self.make(change_root=True)
        self.assertEqual(self.obj.translation,(.2,1.,0.));self.assertEqual(self.human.hand,(0.,1.,0.))
        self.assertEqual(self.human.base_transformation.translation,(0.,0.,0.));self.assertFalse(self.gm.is_grasped)

    def test_geometry_only_or_stationary_sample_cannot_replace_last_valid_work(self):
        motion=self.make()
        motion.work._sample=dict(native_time_seconds=0.,native_clock_matches_sample=True,
            geometry_and_grasp_valid=True,portion_motion_valid=False)
        motion._remember_work();self.assertIsNone(motion.last_valid_work_audit)
        motion.work._sample.update(native_time_seconds=1.,portion_motion_valid=True)
        motion._remember_work();self.assertEqual(motion.last_valid_work_audit['native_time_seconds'],1.)
        motion.work._sample.update(native_time_seconds=2.,portion_motion_valid=False)
        motion._remember_work();self.assertEqual(motion.last_valid_work_audit['native_time_seconds'],1.)

    def test_actual_both_hand_forecast_slows_entry_without_changing_pose_object_gm_or_clock(self):
        self.human.ee_transform=lambda hand:Matrix((2*self.human.hand[0],self.human.hand[1],self.human.hand[2]))if hand==0 else Matrix(self.human.hand)
        original_hand=self.human.hand;original_tool=self.obj.translation;original_keep=self.gm._keep_T.translation
        motion=self.make(work_hand=(1.2,1.1,0.))
        forecast=motion.entry_forecast
        self.assertEqual(forecast['selected_duration_seconds'],4.)
        self.assertTrue(all(not row['accepted'] for row in forecast['candidates'][:-1]))
        self.assertLessEqual(forecast['candidates'][-1]['maximum_step_m'],.10)
        self.assertGreater(forecast['candidates'][-1]['maximum_steps_m']['left_hand'],
                           forecast['candidates'][-1]['maximum_steps_m']['right_hand'])
        self.assertEqual(self.human.hand,original_hand);self.assertEqual(self.obj.translation,original_tool)
        self.assertFalse(self.gm.is_grasped);self.assertEqual(self.gm._keep_T.translation,original_keep)
        self.assertEqual(self.sim.now,0.);self.assertEqual(motion.audit()['entry_forecast'],forecast)
        with self.assertRaisesRegex(RuntimeError,'No bounded native work-entry blend'):
            self.make(work_hand=(2.2,1.1,0.))
        self.assertEqual(self.human.hand,original_hand);self.assertEqual(self.obj.translation,original_tool)

    def test_unchanged_twelve_cm_guard_preserves_actual_failed_step_context(self):
        motion=self.make();self.sim.now=.1;self.obj.transformation=Matrix((.6,1.,0.))
        with self.assertRaisesRegex(RuntimeError,'phase=work_blend'):
            motion._tool_step(.1,phase='work_blend')
        failed=motion.failed_step_receipt
        self.assertEqual(failed['phase'],'work_blend')
        self.assertEqual((failed['previous_native_time_seconds'],failed['native_time_seconds']),(0.,.1))
        self.assertEqual(failed['from_world'],[.2,1.,0.]);self.assertEqual(failed['to_world'],[.6,1.,0.])
        self.assertAlmostEqual(failed['delta_m'],.4);self.assertEqual(failed['limit_m'],.12)
        self.assertEqual(self.obj.translation,(.6,1.,0.))
        self.assertEqual(motion.audit()['actual_failed_step'],failed)
        self.assertEqual(motion.records[-1]['boundary'],'actual_tool_step_guard_failure')


if __name__=='__main__':unittest.main()
