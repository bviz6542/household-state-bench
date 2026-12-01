"""CPU geometry/FK doubles; these tests are not native rendering evidence."""
from copy import deepcopy
import math
from pathlib import Path
import shutil
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid

from household_state_bench import dinner_cooking_motion as motion


def close_vector(test,a,b,tolerance=1e-9):
    test.assertLessEqual(math.dist(a,b),tolerance)


class Matrix:
    def __init__(self,rotation=None,translation=(0.,0.,0.)):
        self.rotation=rotation or((1.,0.,0.),(0.,1.,0.),(0.,0.,1.));self.translation=tuple(translation)
    def transform_point(self,value):return motion._add(motion._matvec(self.rotation,value),self.translation)
    def inverted(self):
        rotation=tuple(tuple(self.rotation[j][i]for j in range(3))for i in range(3))
        return Matrix(rotation,motion._mul(motion._matvec(rotation,self.translation),-1))


class MotionMathTests(unittest.TestCase):
    def test_raised_chop_preserves_food_hand_and_lifts_knife_eight_centimetres(self):
        left,right=motion.raised_chop_targets((1,2,3),(1,0,0))
        close_vector(self,left,(1,2.018,3));close_vector(self,right,(1.1,2.165,3))
        self.assertAlmostEqual(right[1]-left[1],.147)
        for bad in(-.1,0,.2,float('nan')):
            with self.assertRaises(ValueError):motion.raised_chop_targets((0,0,0),(1,0,0),right_lift=bad)

    def test_knife_blade_has_true_downward_direction_and_orthonormal_frame(self):
        direction=(-.10,-.165,.03);rotation=motion.knife_rotation(direction)
        close_vector(self,motion._matvec(rotation,(1,0,0)),motion._unit(direction))
        for i in range(3):
            for j in range(3):self.assertAlmostEqual(motion._dot(rotation[i],rotation[j]),float(i==j))
        self.assertLess(motion._matvec(rotation,(1,0,0))[1],-.5)

    def test_alignment_preserves_rigid_ladle_length_even_for_opposite_vector(self):
        source=motion.BOWL_CENTER_LOCAL
        for target in((.02,-.3,.05),motion._mul(source,-1),source):
            rotation=motion.alignment_rotation(source,target);placed=motion._matvec(rotation,source)
            close_vector(self,motion._unit(placed),motion._unit(target));self.assertAlmostEqual(motion._norm(placed),motion._norm(source))
            self.assertAlmostEqual(motion._dot(rotation[0],motion._cross(rotation[1],rotation[2])),1.)

    def test_quaternion_lerp_takes_short_hemisphere_without_shrinking_joints(self):
        before=(0,0,0,1,2);after=(0,0,0,-1,4)
        result=motion.interpolate_joints(before,after,.5,(0,))
        close_vector(self,result[:3],(0,0,0));self.assertAlmostEqual(result[3],1);self.assertEqual(result[4],3)
        q=motion.interpolate_joints((0,0,0,1),(0,math.sin(.4),0,math.cos(.4)),.5,(0,))
        self.assertAlmostEqual(sum(v*v for v in q),1.)
        with self.assertRaises(ValueError):motion.interpolate_joints(before,after,.5,(0,1))
        with self.assertRaises(ValueError):motion.interpolate_joints(before,after,float('nan'),(0,))

    def test_stir_circle_is_small_and_stays_below_surface(self):
        points=[motion.stir_bowl_local(i/32)for i in range(33)]
        for p in points:
            self.assertAlmostEqual(math.hypot(p[0],p[2]),.032);self.assertAlmostEqual(p[1],.083)
            self.assertLess(math.hypot(p[0],p[2])+motion.BOWL_RADIUS_M,.15-.015)
        close_vector(self,points[0],points[-1]);self.assertGreater(math.dist(points[0],points[8]),.04)

    def test_stir_evidence_cannot_be_timer_only_or_without_actual_tool_owner(self):
        valid=dict(grasped=True,bowl_inside=True,at_stove=True,hand_delta=.004,delta_seconds=.1)
        self.assertTrue(motion.stir_work_valid((.01,.02),**valid))
        for field,value in [('grasped',False),('bowl_inside',False),('at_stove',False),('hand_delta',0.),('delta_seconds',0.),('delta_seconds',2.)]:
            with self.subTest(field=field,value=value):self.assertFalse(motion.stir_work_valid((.01,.02),**dict(valid,**{field:value})))
        self.assertFalse(motion.stir_work_valid((.01,.081),**valid))


class LadleAssetTests(unittest.TestCase):
    def test_mesh_has_steel_open_bowl_geometry_and_original_source_receipt(self):
        root=Path(__file__).resolve().parents[1]/'build'/'ladle-mesh-tests'/uuid.uuid4().hex
        root.mkdir(parents=True);self.addCleanup(lambda:shutil.rmtree(root))
        path=motion.write_ladle_mesh(root/'ladle.obj');lines=path.read_text().splitlines()
        vertices=[tuple(float(v)for v in line.split()[1:])for line in lines if line.startswith('v ')]
        faces=[tuple(int(v)for v in line.split()[1:])for line in lines if line.startswith('f ')]
        self.assertGreater(len(vertices),400);self.assertGreater(len(faces),400)
        self.assertTrue(all(1<=v<=len(vertices)for face in faces for v in face))
        self.assertLess(min(v[1]for v in vertices),-.30);self.assertGreater(max(v[1]for v in vertices),.03)
        self.assertIn('usemtl steel',lines);self.assertIn('usemtl grip',lines)
        self.assertTrue(path.with_suffix('.geometry.json').is_file())
        import json
        receipt=json.loads(path.with_suffix('.geometry.json').read_text())
        self.assertTrue(receipt['open_bowl']);self.assertTrue(receipt['original_project_geometry'])
        self.assertFalse(receipt['contact_or_fluid_simulation'])


class NativeObservationDoubleTests(unittest.TestCase):
    def make_pose(self):
        bowl=motion.stir_bowl_local(0);right=motion._add(bowl,motion._hand_offset((1,0,0)));left=(-.15,.13,0.)
        transform=Matrix(motion.alignment_rotation(motion.BOWL_CENTER_LOCAL,motion._sub(bowl,right)),right)
        ladle=SimpleNamespace(object_id=42,handle='actual_ladle_double',translation=right,transformation=transform)
        human=SimpleNamespace(base_pos=(.55,0.,0.),hands=(left,right))
        pose=SimpleNamespace(human=human,uid=1,apply=lambda:(_ for _ in()).throw(AssertionError('Audit must not apply pose')))
        sim=SimpleNamespace(agents_mgr={1:SimpleNamespace(grasp_mgr=SimpleNamespace(is_grasped=True,snap_idx=42))},get_world_time=lambda:2.)
        obj=motion.LadleStirPose(SimpleNamespace(sim=sim),pose,SimpleNamespace(translation=(0,0,0),transformation=Matrix()),
            ladle,(),(),left,(1,0,0),1.)
        obj._sample=dict(native_time_seconds=2.,target_hand_world=[left,right],right_hand_delta_m=.005,motion_sample_dt_seconds=.1)
        helper=SimpleNamespace(_sim=lambda env:env.sim,_measure_hands=lambda h:h.hands)
        return obj,sim,helper

    def test_audit_reads_actual_native_grasp_pose_and_tool_without_mutation(self):
        obj,sim,helper=self.make_pose();original=deepcopy(obj._sample)
        with patch.object(motion,'_legacy',return_value=helper),patch.dict('sys.modules',{'magnum':SimpleNamespace(Vector3=lambda x:tuple(x))}):
            result=obj.audit()
            self.assertTrue(result['stir_motion_valid']);self.assertTrue(result['ladle_grasped']);self.assertTrue(result['bowl_inside_pot'])
            self.assertLess(result['right_hand_grip_distance_m'],1e-9)
            sim.agents_mgr[1].grasp_mgr.snap_idx=999
            self.assertFalse(obj.audit()['stir_motion_valid'])
            sim.agents_mgr[1].grasp_mgr.snap_idx=42;sim.get_world_time=lambda:2.1
            self.assertFalse(obj.audit()['native_clock_matches_sample'])
        self.assertEqual(obj._sample,original)

    def test_optional_explicit_grasp_manager_preserves_old_default(self):
        obj,sim,helper=self.make_pose()
        sim.agents_mgr[1].grasp_mgr.snap_idx=999
        with patch.object(motion,'_legacy',return_value=helper),patch.dict('sys.modules',{'magnum':SimpleNamespace(Vector3=lambda x:tuple(x))}):
            self.assertFalse(obj.audit()['ladle_grasped'])
            obj.grasp_manager=SimpleNamespace(is_grasped=True,snap_idx=42,ee_index=1)
            self.assertTrue(obj.audit()['ladle_grasped'])
            obj.grasp_manager=None
            self.assertFalse(obj.audit()['ladle_grasped'])


if __name__=='__main__':unittest.main()
