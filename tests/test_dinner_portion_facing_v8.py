"""The original two-facing plan restores native state and never solves37 IKs."""
from contextlib import ExitStack
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock,patch

from household_state_bench import dinner_portion_motion_v8 as motion


class Matrix:
    def __init__(self,translation=(0.,0.,0.)):self.translation=tuple(translation)
    def __getitem__(self,i):
        return ((1.,0.,0.,0.),(0.,1.,0.,0.),(0.,0.,1.,0.),(*self.translation,1.))[i]
    def __matmul__(self,other):return Matrix(motion._add(self.translation,other.translation))


class LegacyPortionFacingTests(unittest.TestCase):
    def fixture(self,mutation=None,axis_error=False):
        root=Matrix((.1,.18,-.7));offset=Matrix();original_joints=[0.,0.,0.,1.]
        human=NS(base_transformation=root,offset_transform=offset,sim_obj=NS(joint_positions=list(original_joints)),faced=False)
        gm=NS(is_grasped=False,snap_idx=None,ee_index=1)
        sim=NS(now=12.,agents_mgr={1:NS(grasp_mgrs=[gm])});sim.get_world_time=lambda:sim.now
        objects=[NS(object_id=i,transformation=Matrix(p))for i,p in enumerate(((0.,1.,0.),(-.64,.9,0.),(0.,1.1,0.)))]
        pot,bowl,soup=objects;restore_calls=[]
        def restore():
            restore_calls.append(True)
            if mutation!='root':human.base_transformation=root
            human.offset_transform=offset;human.sim_obj.joint_positions=list(original_joints);human.faced=False
        def provisional(env,target,**kwargs):
            self.assertEqual(kwargs,dict(human_uid=1,face_target=True,allow_manual_fallback=False))
            human.base_transformation=Matrix((1.,.18,-.7));human.offset_transform=Matrix((.01,0.,0.))
            human.sim_obj.joint_positions=[.1,0.,0.,.99];human.faced=True
            if mutation=='clock':sim.now+=.1
            if mutation=='object':pot.transformation=Matrix((.1,1.,0.))
            if mutation=='grasp':gm.is_grasped=True;gm.snap_idx=99
            return NS(restore=restore)
        def axis(human):
            if axis_error:raise LookupError('actual axis unavailable')
            self.assertTrue(human.faced);return (0.,0.,1.)
        forbidden=Mock(side_effect=AssertionError('37-frame legacy IK must not execute'))
        legacy=NS(_sim=lambda _:sim,_human=lambda *args:human,_object=lambda env,obj:obj,
            set_human_work_pose=provisional,_right_axis=axis,_merge_pose=forbidden)
        return human,sim,objects,restore_calls,forbidden,legacy

    def run_plan(self,fixture):
        human,sim,(pot,bowl,soup),_,forbidden,legacy=fixture
        with ExitStack()as stack:
            stack.enter_context(patch.object(motion,'_legacy',return_value=legacy))
            stack.enter_context(patch.object(motion,'bind_native_drawable_frame',side_effect=lambda obj:(Matrix(),{'native_object_id':obj.object_id})))
            stack.enter_context(patch.object(motion,'_native_bowl_opening',return_value=((- .64,.978,0.),{'bounds':True})))
            stack.enter_context(patch.object(motion,'_point',side_effect=lambda transform,p:motion._add(transform.translation,p)))
            stack.enter_context(patch.object(motion,'set_ladle_portion_pose',forbidden))
            return motion.plan_legacy_portion_facing(None,pot,bowl,soup_object=soup)

    def test_original_provisional_axis_target_and_restoration_without_legacy_IK(self):
        fixture=self.fixture();human,sim,objects,restored,forbidden,_=fixture
        result=self.run_plan(fixture);receipt=result['receipt']
        self.assertEqual(result['actor_right_world'],[0.,0.,1.])
        self.assertEqual(result['reach_facing_target_world'],result['reach_center_world'])
        expected=motion._mul(motion._add(result['left_target_world'],result['initial_right_wrist_target_world']),.5)
        self.assertEqual(result['reach_facing_target_world'],list(expected))
        self.assertEqual(restored,[True]);self.assertFalse(human.faced);self.assertEqual(sim.now,12.)
        self.assertEqual(receipt['native_clock_delta_seconds'],0.)
        self.assertEqual(receipt['root_restoration_max_matrix_error'],0.)
        self.assertTrue(receipt['grasp_state_unchanged']);forbidden.assert_not_called()

    def test_root_clock_object_or_grasp_not_restored_must_fail(self):
        for mutation in ('root','clock','object','grasp'):
            with self.subTest(mutation=mutation):
                fixture=self.fixture(mutation)
                with self.assertRaisesRegex(RuntimeError,'did not restore native root/pose/objects/clock/grasp'):
                    self.run_plan(fixture)
                self.assertEqual(fixture[3],[True]);fixture[4].assert_not_called()

    def test_axis_exception_still_restores_temporary_pose(self):
        fixture=self.fixture(axis_error=True)
        with self.assertRaises(LookupError):self.run_plan(fixture)
        self.assertEqual(fixture[3],[True]);self.assertFalse(fixture[0].faced)
        self.assertEqual(fixture[0].base_transformation.translation,(.1,.18,-.7))


if __name__=='__main__':unittest.main()
