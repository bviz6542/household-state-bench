"""Paused facing plans retain bounded roots and strict non-root state."""
from contextlib import ExitStack
import math
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock,patch

from household_state_bench import dinner_portion_motion_v8 as motion


class Matrix:
    def __init__(self,translation=(0.,0.,0.),rotation=None):
        self.translation=tuple(translation);self.rotation=rotation or((1.,0.,0.),(0.,1.,0.),(0.,0.,1.))
    def __getitem__(self,i):
        return tuple(self.rotation[r][i]for r in range(3))+(0.,)if i<3 else(*self.translation,1.)
    def __matmul__(self,other):return Matrix(motion._add(self.translation,other.translation))


def matrix_columns(*columns):
    return Matrix(tuple(columns[3][:3]),tuple(tuple(columns[c][r]for c in range(3))for r in range(3)))


def yaw_rotation(angle):
    return ((math.cos(angle),0.,math.sin(angle)),(0.,1.,0.),(-math.sin(angle),0.,math.cos(angle)))


class LegacyPortionFacingTests(unittest.TestCase):
    def fixture(self,mutation=None,axis_error=False):
        root=Matrix((.1,.18,-.7));offset=Matrix();original_joints=[0.,0.,0.,1.]
        raw_writes=[]
        class NativeObject:
            def __init__(self):self._native=root;self.joint_positions=list(original_joints)
            @property
            def transformation(self):return self._native
            @transformation.setter
            def transformation(self,value):
                raw_writes.append(motion._matrix_snapshot(value));self._native=value
                if mutation=='native_residual':self._native=Matrix((value.translation[0]+2e-6,*value.translation[1:]))
        human=NS(base_transformation=root,offset_transform=offset,sim_obj=NativeObject(),faced=False,raw_writes=raw_writes)
        def update():
            human.base_transformation=human.sim_obj.transformation
            if mutation=='derived_residual':human.base_transformation=Matrix(root.translation,rotation=yaw_rotation(2e-6))
            if mutation=='native_residual':human.base_transformation=root
            if mutation=='post_joint':human.sim_obj.joint_positions[0]=2e-6
            if mutation=='post_object':objects[0].transformation=Matrix((2e-6,1.,0.))
            if mutation=='post_clock':sim.now+=.01
            if mutation=='post_grasp':gm.is_grasped=True;gm.snap_idx=99
            if mutation=='derived_large_after_update':human.base_transformation=Matrix((root.translation[0]+.002001,*root.translation[1:]))
            if mutation=='native_large_after_update':
                human.sim_obj._native=Matrix((root.translation[0]+.002001,*root.translation[1:]));human.base_transformation=root
            if mutation=='derived_nan_after_update':human.base_transformation=Matrix((float('nan'),.18,-.7))
            if mutation=='native_nan_after_update':human.sim_obj._native=Matrix((float('nan'),.18,-.7));human.base_transformation=root
        human.update=update
        gm=NS(is_grasped=False,snap_idx=None,ee_index=1)
        sim=NS(now=12.,agents_mgr={1:NS(grasp_mgrs=[gm])});sim.get_world_time=lambda:sim.now
        objects=[NS(object_id=i,transformation=Matrix(p))for i,p in enumerate(((0.,1.,0.),(-.64,.9,0.),(0.,1.1,0.)))]
        pot,bowl,soup=objects;restore_calls=[]
        def restore():
            restore_calls.append(True)
            if mutation!='root':human.base_transformation=root
            if mutation in('small_root','derived_residual','native_residual'):
                human.base_transformation=Matrix((root.translation[0]+.000187583,*root.translation[1:]))
            elif mutation=='small_root108':human.base_transformation=Matrix((root.translation[0]+.000169725,*root.translation[1:]))
            elif mutation=='large_root':human.base_transformation=Matrix((root.translation[0]+.002001,*root.translation[1:]))
            elif mutation=='translation_norm':human.base_transformation=Matrix((root.translation[0]+.0015,root.translation[1],root.translation[2]+.0015))
            elif mutation in('rotation','small_rotation'):
                human.base_transformation=Matrix(root.translation,rotation=yaw_rotation(.003 if mutation=='rotation'else .001))
            elif mutation=='nan_root':human.base_transformation=Matrix((float('nan'),.18,-.7))
            human.sim_obj._native=human.base_transformation
            human.offset_transform=offset if mutation!='offset'else Matrix((2e-6,0.,0.))
            if mutation=='nan_offset':human.offset_transform=Matrix((0.,float('nan'),0.))
            human.sim_obj.joint_positions=list(original_joints)
            if mutation=='joint':human.sim_obj.joint_positions[0]=2e-6
            if mutation=='nan_joint':human.sim_obj.joint_positions[2]=float('nan')
            human.faced=False
        def provisional(env,target,**kwargs):
            self.assertEqual(kwargs,dict(human_uid=1,face_target=True,allow_manual_fallback=False))
            human.base_transformation=Matrix((1.,.18,-.7));human.offset_transform=Matrix((.01,0.,0.))
            human.sim_obj._native=human.base_transformation
            human.sim_obj.joint_positions=[.1,0.,0.,.99];human.faced=True
            if mutation=='clock':sim.now+=.1
            if mutation=='object':pot.transformation=Matrix((2e-6,1.,0.))
            if mutation=='nan_object':pot.transformation=Matrix((0.,1.,float('nan')))
            if mutation=='identity':pot.object_id=99
            if mutation=='nan_clock':sim.now=float('nan')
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
            stack.enter_context(patch.dict('sys.modules',{'magnum':NS(Vector4=lambda p:tuple(p),Matrix4=matrix_columns)}))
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
        for mutation in ('root','large_root','translation_norm','rotation','offset','joint','clock','object','grasp','identity',
                         'nan_root','nan_offset','nan_joint','nan_object','nan_clock'):
            with self.subTest(mutation=mutation):
                fixture=self.fixture(mutation)
                with self.assertRaisesRegex(RuntimeError,'did not restore native root/pose/objects/clock/grasp'):
                    self.run_plan(fixture)
                self.assertEqual(fixture[3],[True]);fixture[4].assert_not_called()
                self.assertEqual(fixture[0].raw_writes,[],'Invalid paused state must not be masked by a raw-root correction')

    def test_small_measured_raw_and_derived_residuals_are_retained_within_existing_budget_without_writes(self):
        for mutation in ('small_root','small_root108','small_rotation','derived_residual','native_residual'):
            with self.subTest(mutation=mutation):
                fixture=self.fixture(mutation);human,sim,objects,restored,forbidden,_=fixture
                result=self.run_plan(fixture);receipt=result['receipt']
                self.assertTrue(receipt['root_consistency']['within_existing_root_envelope'])
                self.assertTrue(receipt['native_root_consistency']['within_existing_root_envelope'])
                self.assertEqual(receipt['root_matrix_element_tolerance'],.002)
                self.assertEqual(receipt['root_translation_tolerance_m'],.002)
                self.assertFalse(receipt['exact_native_root_restored'])
                self.assertTrue(receipt['temporary_pose_restored_within_declared_budget'])
                if mutation in('small_root','small_root108'):
                    expected=.000187583 if mutation=='small_root'else .000169725
                    self.assertAlmostEqual(receipt['root_consistency']['translation_delta_m'],expected,places=12)
                    self.assertAlmostEqual(receipt['native_root_consistency']['translation_delta_m'],expected,places=12)
                    self.assertAlmostEqual(human.base_transformation.translation[0]-.1,expected,places=12)
                elif mutation=='small_rotation':self.assertGreater(receipt['root_restoration_max_matrix_error'],.0009)
                elif mutation=='derived_residual':
                    self.assertGreater(receipt['root_restoration_max_matrix_error'],1e-6)
                    self.assertGreater(receipt['native_root_restoration_max_matrix_error'],1e-6)
                else:
                    self.assertEqual(receipt['root_restoration_max_matrix_error'],0.)
                    self.assertGreater(receipt['native_root_restoration_max_matrix_error'],1e-6)
                self.assertEqual(human.raw_writes,[]);self.assertEqual(restored,[True]);self.assertEqual(sim.now,12.)
                self.assertEqual(human.sim_obj.joint_positions,[0.,0.,0.,1.]);forbidden.assert_not_called()

    def test_post_update_root_outside_budget_or_callback_nonroot_state_loss_still_fails(self):
        for mutation in ('derived_large_after_update','native_large_after_update','derived_nan_after_update','native_nan_after_update',
                         'post_joint','post_object','post_clock','post_grasp'):
            with self.subTest(mutation=mutation):
                fixture=self.fixture(mutation)
                with self.assertRaisesRegex(RuntimeError,'did not restore native root/pose/objects/clock/grasp'):
                    self.run_plan(fixture)
                self.assertEqual(fixture[0].raw_writes,[])
                fixture[4].assert_not_called()

    def test_axis_exception_still_restores_temporary_pose(self):
        fixture=self.fixture(axis_error=True)
        with self.assertRaises(LookupError):self.run_plan(fixture)
        self.assertEqual(fixture[3],[True]);self.assertFalse(fixture[0].faced)
        self.assertEqual(fixture[0].base_transformation.translation,(.1,.18,-.7))
        self.assertEqual(fixture[0].raw_writes,[])


if __name__=='__main__':unittest.main()
