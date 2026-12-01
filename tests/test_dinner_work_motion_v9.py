"""V9 target/guard contracts; native anatomy and RGB quality need real probes."""
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from household_state_bench import dinner_work_motion_v9 as work


class NaturalWorkGeometryTests(unittest.TestCase):
    def test_raised_handle_preserves_actual_low_downstroke_and_lifted_upstroke(self):
        food = (0.,1.,0.)
        low = work.natural_chop_geometry(food,(1.,0.,0.),0.)
        high = work.natural_chop_geometry(food,(1.,0.,0.),.5)
        self.assertAlmostEqual(low['edge'][1],1.006)
        self.assertAlmostEqual(high['edge'][1],1.076)
        self.assertGreater(low['grip'][1],1.12)
        self.assertGreater(high['grip'][1],1.19)
        self.assertGreater(low['grip'][1]-low['left'][1],.09)
        self.assertGreater(math.dist(low['grip'],low['left']),.15)

    def test_new_chop_targets_are_the_rigid_native_knife_not_floating_grip(self):
        for phase in (0.,.125,.25,.5,.75):
            geometry = work.natural_chop_geometry((.1,.8,-.2),(0.,0.,1.),phase)
            keep = work.knife_keep_translation()
            for local, expected in ((work.KNIFE_GRIP_LOCAL,geometry['grip']),
                                    (work.KNIFE_EDGE_LOCAL,geometry['edge'])):
                actual = work._add(geometry['right'],work._matvec(geometry['wrist_rotation'],
                    work._add(keep,work._matvec(work.KNIFE_IN_WRIST_ROTATION,local))))
                self.assertLess(math.dist(actual,expected),1e-10)

    def test_forward_near_body_ladle_grip_preserves_actual_bowl_at_all_pour_angles(self):
        identity = ((1.,0.,0.),(0.,1.,0.),(0.,0.,1.))
        bowl = (.2,.95,-.1); right = (1.,0.,0.)
        for tilt in (0.,math.radians(30),math.radians(70)):
            geometry = work.natural_ladle_geometry(bowl,right,identity,tilt_radians=tilt)
            actual = work._add(geometry['grip'],work._matvec(geometry['ladle_rotation'],work.BOWL_CENTER_LOCAL))
            self.assertLess(math.dist(actual,bowl),1e-10)
        initial = work.natural_ladle_geometry(bowl,right,identity)
        # For right=+X, forward=-Z, so +Z is toward the person.
        self.assertGreater(initial['grip'][2]-bowl[2],.09)
        self.assertLess(initial['grip'][0]-bowl[0],.07)
        with self.assertRaises(ValueError):work.natural_ladle_geometry(bowl,right,identity,tilt_radians=math.pi)

    def test_washing_contacts_grip_the_food_sides_instead_of_under_support(self):
        hands = work.supported_wash_targets((0.,.8,0.),(1.,0.,0.),food_half_height=.035,hand_separation=.12)
        self.assertTrue(all(.8-.035<p[1]<.8 for p in hands))
        self.assertLess(hands[0][0],-.06);self.assertGreater(hands[1][0],.06)
        with self.assertRaises(ValueError):work.supported_wash_targets((0.,.8,0.),(1.,0.,0.),hand_separation=.4)


class NaturalWorkGuardTests(unittest.TestCase):
    def test_invalid_anatomy_cannot_keep_any_physical_work_guard_true(self):
        result = dict(chop_motion_valid=True,stir_motion_valid=True,portion_motion_valid=True,
                      geometry_and_grasp_valid=True,hand_target_distances_m=[.01,.02],target_hand_world=[[0,0,0],[1,0,0]])
        with patch('household_state_bench.dinner_arm_pose_v9.audit_natural_arms',return_value={'natural_arm_pose_valid':False}):
            output = work._anatomy(SimpleNamespace(pose=object()),result)
        for key in ('chop_motion_valid','stir_motion_valid','portion_motion_valid','geometry_and_grasp_valid'):
            self.assertFalse(output[key])
        self.assertEqual(output['hand_target_distances_m'],[.01,.02])

    def test_all_keyframes_keep_one_original_sdk_seed_reference(self):
        pose = SimpleNamespace(joints=[0.,0.,0.,1.],apply=lambda:None,
            human=SimpleNamespace(sim_obj=SimpleNamespace(get_link_ids=lambda:[])),
            _v9_sim=SimpleNamespace(get_world_time=lambda:2.),_v9_urdf='actual.urdf')
        calls=[]
        def refine(actual,targets,**kwargs):
            calls.append(list(kwargs['seed_joints']))
            actual._v9_arm_reference={'seed':list(kwargs['seed_joints'])}
            return {'natural_arm_pose_valid':True}
        geometries=[dict(left=(0.,0.,0.),right=(1.,0.,0.),wrist_rotation=None),
                    dict(left=(0.,.01,0.),right=(1.,.01,0.),wrist_rotation=None)]
        with patch.object(work,'_raw_seed',return_value=[0.,0.,0.,1.]) as seed:
            with patch('household_state_bench.dinner_arm_pose_v9.refine_natural_arms',side_effect=refine):
                _,_,_,references=work._frames(pose,geometries,fingers={1:'tool_grip'})
        self.assertEqual(seed.call_count,1)
        self.assertEqual(calls,[[0.,0.,0.,1.]]*2)
        self.assertEqual(references[0]['seed'],references[1]['seed'])

    def test_tool_adapter_requires_actual_wrist_remap_and_empty_native_grasp(self):
        human=SimpleNamespace(params=SimpleNamespace(ee_links=[38,39]),
            sim_obj=SimpleNamespace(get_link_name=lambda link:'right_wrist' if link==38 else 'right_index1'))
        gm=SimpleNamespace(is_grasped=False,ee_index=1)
        with self.assertRaises(RuntimeError):work._tool_required(human,gm)
        human.params.ee_links[1]=38
        work._tool_required(human,gm)
        gm.is_grasped=True
        with self.assertRaises(RuntimeError):work._tool_required(human,gm)

    def test_preparation_requires_actual_clock_without_fabricating_elapsed_time(self):
        sim=SimpleNamespace(get_world_time=lambda:3.)
        self.assertEqual(work._clock_required(sim,3.),3.)
        for value in (-1.,2.,float('nan')):
            with self.assertRaises(ValueError):work._clock_required(sim,value)


if __name__=='__main__':unittest.main()
