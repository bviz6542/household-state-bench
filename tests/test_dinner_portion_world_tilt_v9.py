"""Portion-only world angles and conservative native reach prerequisites."""
import math
from contextlib import ExitStack
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

from household_state_bench import dinner_work_motion_v9 as work


class PortionWorldTiltTests(unittest.TestCase):
    def test_probe12_neutral_maps_to_world65_without_moving_ladle_centre(self):
        rotation=((.0528207719,-.7792617083,.6244688034),
                  (.3173853159,.6060171127,.7293901443),
                  (-.9468245506,.1596702039,.2793364525))
        right=(-.9985366703,0.,-.0540788130);bowl=(-12.,1.05,-.5)
        neutral=work.natural_ladle_geometry(bowl,right,rotation)
        base=math.acos(work._matvec(neutral['ladle_rotation'],(0.,1.,0.))[1])
        angles=[]
        for old_degrees in (0.,5.,25.,40.,60.,70.):
            desired=work.portion_world_tilt_radians(base,math.radians(old_degrees))
            geometry=work.natural_ladle_geometry(bowl,right,rotation,world_tilt_radians=desired,constrain_up=True)
            actual=math.acos(max(-1.,min(1.,work._matvec(geometry['ladle_rotation'],(0.,1.,0.))[1])))
            self.assertAlmostEqual(actual,desired,places=8)
            self.assertLessEqual(math.degrees(actual),65.+1e-7)
            centre=work._add(geometry['grip'],work._matvec(geometry['ladle_rotation'],work.BOWL_CENTER_LOCAL))
            self.assertLess(math.dist(centre,bowl),1e-10)
            angles.append(actual)
            if old_degrees==0.:
                self.assertEqual(geometry['ladle_rotation'],neutral['ladle_rotation'])
        self.assertEqual(angles,sorted(angles))
        self.assertAlmostEqual(math.degrees(angles[-1]),65.,places=8)
        self.assertLess(abs(geometry['absolute_world_tilt']['resolved_relative_tilt_radians']),math.radians(70.))

    def test_default_stir_geometry_retains_original_near_person_grip(self):
        identity=((1.,0.,0.),(0.,1.,0.),(0.,0.,1.));bowl=(.2,.95,-.1)
        geometry=work.natural_ladle_geometry(bowl,(1.,0.,0.),identity)
        expected=(.26,.95+math.sqrt(work._norm(work.BOWL_CENTER_LOCAL)**2-.06**2-.1**2),0.)
        self.assertLess(math.dist(geometry['grip'],expected),1e-12)
        self.assertNotIn('absolute_world_tilt',geometry)
        tilted=work.natural_ladle_geometry(bowl,(1.,0.,0.),identity,tilt_radians=.4)
        expected_rotation=work._matmul(work._axis_rotation((1.,0.,0.),.4),geometry['ladle_rotation'])
        self.assertEqual(tilted['ladle_rotation'],expected_rotation)
        self.assertNotIn('absolute_world_tilt',tilted)

    def test_invalid_neutral_or_unsolvable_axis_fails_without_angle_relaxation(self):
        with self.assertRaises(ValueError):work.portion_world_tilt_radians(math.radians(66.),0.)
        with self.assertRaises(ValueError):work.portion_world_tilt_radians(.2,math.radians(71.))
        identity=((1.,0.,0.),(0.,1.,0.),(0.,0.,1.))
        with self.assertRaises(ValueError):work._absolute_ladle_rotation(identity,(0.,1.,0.),math.radians(65.))


class PortionReachPrerequisiteTests(unittest.TestCase):
    def human(self):
        names=('left_shoulder','left_elbow','left_wrist','right_shoulder','right_elbow','right_wrist','left_index1')
        points=((0.,1.,0.),(.25,1.,0.),(.5,1.,0.),(0.,1.,1.),(.25,1.,1.),(.5,1.,1.),(.6,1.,0.))
        nodes=[SimpleNamespace(absolute_transformation=SimpleNamespace(translation=p))for p in points]
        obj=SimpleNamespace(get_link_ids=lambda:range(len(names)),get_link_name=lambda i:names[i],get_link_scene_node=lambda i:nodes[i])
        return SimpleNamespace(sim_obj=obj,params=SimpleNamespace(ee_links=[6,5]),
            ee_transform=lambda hand:SimpleNamespace(translation=points[6 if hand==0 else 5]))

    def test_targets_outside_bones_but_inside_existing_tolerance_are_not_rejected(self):
        geometries=[dict(left=(.64,1.,0.),right=(.54,1.,1.))for _ in range(73)]
        result=work.portion_reachability_precheck(self.human(),geometries)
        self.assertTrue(result['all_targets_pass'])
        self.assertEqual(result['keyframe_count'],73)
        self.assertAlmostEqual(result['sides'][0]['actual_wrist_to_active_EE_m'],.1)
        self.assertAlmostEqual(result['sides'][1]['necessary_reach_limit_m'],.556)
        self.assertTrue(result['necessary_condition_only'])

    def test_one_of73_outside_bones_ee_tolerance_and_one_mm_fails_with_receipt(self):
        geometries=[dict(left=(.64,1.,0.),right=(.54,1.,1.))for _ in range(73)]
        geometries[36]=dict(geometries[36],right=(.557,1.,1.))
        with self.assertRaisesRegex(RuntimeError,'Natural portion reachability precheck failed')as caught:
            work.portion_reachability_precheck(self.human(),geometries)
        receipt=caught.exception.reachability_receipt
        self.assertFalse(receipt['all_targets_pass'])
        self.assertEqual(receipt['sides'][1]['worst']['index'],36)
        self.assertAlmostEqual(receipt['sides'][1]['worst']['margin_m'],-.001)


class PortionGeometryOnlyTemplateTests(unittest.TestCase):
    def test_no_legacy_IK_or_hidden_facing_and_direct73_frame_construction(self):
        from household_state_bench import dinner_arm_pose_v9 as arms,dinner_portion_motion_v8 as archived
        class Matrix:
            def __init__(self,translation=(0.,0.,0.)):self.translation=tuple(translation)
            def __getitem__(self,index):
                return ((1.,0.,0.,0.),(0.,1.,0.,0.),(0.,0.,1.,0.),(*self.translation,1.))[index]
            def __matmul__(self,other):return Matrix(work._add(self.translation,other.translation))
            def inverted(self):return Matrix(work._mul(self.translation,-1.))
        human=SimpleNamespace(base_pos=(.1,.18,-.7),base_transformation=Matrix((.1,.18,-.7)),
            params=SimpleNamespace(ee_links=[0,1]),sim_obj=SimpleNamespace(get_link_name=lambda i:'right_wrist'if i==1 else'left_index1'),
            ee_transform=lambda _:Matrix())
        sim=SimpleNamespace(get_world_time=lambda:13.)
        forbidden=Mock(side_effect=AssertionError('Legacy IK/hidden facing must not execute'))
        legacy=SimpleNamespace(_sim=lambda _:sim,_human=lambda *args:human,_object=lambda env,obj:obj,
            _right_axis=lambda _: (1.,0.,0.),_measure_hands=lambda _:((.1,1.,0.),(.2,1.,0.)),
            set_human_work_pose=forbidden,_merge_pose=forbidden)
        objects=[SimpleNamespace(object_id=i+10,transformation=Matrix(p))for i,p in enumerate(((0.,1.,0.),(.2,1.2,0.),(.5,.9,0.),(0.,1.,0.)))]
        pot,ladle,bowl,soup=objects;gm=SimpleNamespace(ee_index=1,is_grasped=False)
        root_before=work._matrix_snapshot(human.base_transformation)
        objects_before=[work._matrix_snapshot(obj.transformation)for obj in objects]
        identity=((1.,0.,0.),(0.,1.,0.),(0.,0.,1.))
        def prepare(*args,**kwargs):
            self.assertFalse(kwargs['face_target'])
            return SimpleNamespace(human=human,base=Matrix(),offset=Matrix(),details={},_v9_urdf='native.urdf',
                _v9_sim=sim,restore=lambda:None)
        def seed(pose,targets):
            pose.details['SDK_shared_root_seed_correction']={'source':'original_SDK_only'}
            return [0.,0.,0.,1.]
        def frames(pose,geometries,**kwargs):
            self.assertEqual(len(geometries),73)
            self.assertEqual(kwargs['frozen_seed'],[0.,0.,0.,1.])
            return tuple((float(i),)for i in range(73)),(),tuple({}for _ in geometries),[{}for _ in geometries]
        with ExitStack()as stack:
            for name,value in dict(_legacy=lambda:legacy,_point=lambda transform,p:work._add(transform.translation,p),
                bind_native_drawable_frame=lambda obj:(Matrix(),{'native_object_id':obj.object_id}),
                _native_bowl_opening=lambda *args:((.5,.978,0.),{'actual_bounds':True}),
                _prepare=prepare,_raw_seed=seed,_frames=frames,_rotation_of=lambda _:identity,
                _native_transform=lambda *args:Matrix(),portion_reachability_precheck=lambda *args:{'all_targets_pass':True}).items():
                stack.enter_context(patch.object(work,name,value))
            oldsetter=stack.enter_context(patch.object(archived,'set_ladle_portion_pose',forbidden))
            stack.enter_context(patch.object(arms,'natural_palm_frame',return_value={'grip_wrist_local':(-.08,-.02,0.)}))
            template=work._portion_geometry_template(None,pot,ladle,bowl,13.,gm,soup_object=soup,human_uid=1,cycle_seconds=8.,cycles=2)
            self.assertEqual(len(template['targets']),37)
            self.assertEqual(template['actor_right'],(1.,0.,0.))
            result=work.set_natural_portion_pose(None,pot,ladle,bowl,13.,gm,soup_object=soup)
        forbidden.assert_not_called();oldsetter.assert_not_called()
        self.assertEqual(work._matrix_snapshot(human.base_transformation),root_before)
        self.assertEqual([work._matrix_snapshot(obj.transformation)for obj in objects],objects_before)
        self.assertEqual(sim.get_world_time(),13.);self.assertFalse(gm.is_grasped)
        self.assertIs(result.pot,pot);self.assertIs(result.ladle,ladle);self.assertIs(result.bowl,bowl);self.assertIs(result.soup,soup)
        self.assertEqual(len(result.keyframes),73);self.assertEqual(result.cycle_seconds,8.);self.assertEqual(result.cycles,2)
        self.assertFalse(result.frame_receipts['preparation']['hidden_facing_applied'])
        self.assertAlmostEqual(max(t['computed_target_world_degrees']for t in result.portion_world_tilt_authoring['targets']),65.,places=8)


if __name__=='__main__':unittest.main()
