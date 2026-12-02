"""Anatomical/FK helper tests on a synthetic named rig, not native visual QA."""
from copy import deepcopy
from types import SimpleNamespace
import unittest
import xml.etree.ElementTree as ET

import numpy as np
from household_state_bench import dinner_arm_pose_v9 as arm


class Matrix:
    def __init__(self,rotation=None,translation=(0.,0.,0.)):
        self.rotation=np.eye(3) if rotation is None else np.asarray(rotation);self.translation=np.asarray(translation)
    def transform_vector(self,v): return self.rotation@np.asarray(v)
    def transform_point(self,v): return self.translation+self.rotation@np.asarray(v)


def rotation(q):
    x,y,z,w=arm._q(q)
    return np.array(((1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)),
                     (2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)),
                     (2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y))))


class Rig:
    def __init__(self):
        self.spec=[]
        def add(name,parent,offset):
            self.spec.append((name,parent,np.asarray(offset)));return len(self.spec)-1
        for side,sign in (('left',1.),('right',-1.)):
            shoulder=add(side+'_shoulder',None,(sign*.2,1.4,0.))
            elbow=add(side+'_elbow',shoulder,(sign*.3,0.,0.));wrist=add(side+'_wrist',elbow,(sign*.25,0.,0.))
            for finger,offset in (('index',(.09,-.01,.02)),('middle',(.10,-.01,0.)),('ring',(.09,-.012,-.018)),('pinky',(.075,-.015,-.035)),('thumb',(.04,-.025,.025))):
                parent=add(side+'_'+finger+'1',wrist,(sign*offset[0],offset[1],offset[2]))
                parent=add(side+'_'+finger+'2',parent,(sign*.025,0.,.002))
                add(side+'_'+finger+'3',parent,(sign*.018,0.,.001))
        add('left_ankle',None,(.1,0.,0.));add('right_ankle',None,(-.1,0.,0.))
        self.names={row[0]:i for i,row in enumerate(self.spec)}
        self.joint_positions=[0.,0.,0.,1.]*len(self.spec)
        for side,sign in (('left',-1.),('right',1.)):
            i=self.names[side+'_elbow']*4;self.joint_positions[i:i+4]=arm._axis_q((0,0,1),sign*np.pi/3)
        self.params=SimpleNamespace(ee_links=[self.names['left_index1'],self.names['right_wrist']])
        self.sim_obj=self;self.update()
    def get_link_ids(self): return range(len(self.spec))
    def get_link_name(self,i): return self.spec[i][0]
    def get_link_num_joint_pos(self,i): return 4
    def get_link_joint_pos_offset(self,i): return 4*i
    def get_link_scene_node(self,i): return SimpleNamespace(absolute_transformation=self.world[i])
    def ee_transform(self,i): return self.world[self.params.ee_links[i]]
    def update(self):
        self.world=[]
        for i,(_,parent,offset) in enumerate(self.spec):
            p=Matrix() if parent is None else self.world[parent]
            self.world.append(Matrix(p.rotation@rotation(self.joint_positions[4*i:4*i+4]),p.translation+p.rotation@offset))
    def set_joint_transform(self,joints,offset,base): self.joint_positions=list(joints)
    def urdf(self):
        root=ET.Element('robot')
        for name,_,offset in self.spec:
            joint=ET.SubElement(root,'joint',name=name,type='spherical')
            ET.SubElement(joint,'origin',xyz=' '.join(str(v) for v in offset),rpy='0 0 0')
        return root


class Pose:
    def __init__(self):
        self.human=Rig();self.joints=list(self.human.joint_positions);self.offset=self.base=Matrix();self.apply_count=0
    def apply(self):
        self.apply_count+=1;self.human.set_joint_transform(self.joints,self.offset,self.base);self.human.update()


class NaturalArmsV9(unittest.TestCase):
    def targets(self,pose): return [list(pose.human.ee_transform(i).translation) for i in (0,1)]
    def test_quaternion_sign_and_seed_relative_swing_twist(self):
        q=arm._axis_q((0.,1.,0.),.6)
        self.assertLess(arm._norm(arm.quaternion_delta(q,tuple(-v for v in q))),1e-8)
        swing,twist=arm.swing_twist_degrees((0,0,0,1),q,(0,1,0))
        self.assertLess(swing,1e-6);self.assertAlmostEqual(twist,np.degrees(.6))
    def test_elbow_mirror_changes_anatomical_pole_without_changing_endpoint(self):
        first=arm.arm_geometry((0,0,0),(.3,.2,0),(.6,0,0),(0,1,0))
        reversed_=arm.arm_geometry((0,0,0),(.3,-.2,0),(.6,0,0),(0,1,0))
        self.assertEqual(first['wrist_world'],reversed_['wrist_world'])
        self.assertGreater(first['seed_pole_cosine'],.99);self.assertLess(reversed_['seed_pole_cosine'],-.99)
    def test_mixed_active_ee_and_anatomical_wrist_are_not_silently_interchanged(self):
        pose=Pose();targets=self.targets(pose);audit=arm.refine_natural_arms(pose,targets,iterations=2)
        self.assertTrue(audit['natural_arm_pose_valid']);self.assertEqual(audit['sides'][0]['active_ee_name'],'left_index1')
        wrong=arm.audit_natural_arms(pose,hand_targets=targets,target_kind='anatomical_wrist')
        self.assertFalse(wrong['hand_target_fit']);self.assertGreater(wrong['sides'][0]['hand_target_error_m'],.08)
    def test_readonly_interpolated_audit_rejects_wrist_twist_with_exact_endpoint(self):
        pose=Pose();targets=self.targets(pose);arm.refine_natural_arms(pose,targets,iterations=2)
        ref=pose._v9_arm_reference['sides']['right'];start=ref['groups']['wrist']['start']
        pose.joints[start:start+4]=arm._qm(pose.joints[start:start+4],arm._axis_q(ref['wrist_axis_local'],np.pi/2));pose.apply()
        before=(list(pose.joints),pose.apply_count);row=arm.audit_natural_arms(pose,hand_targets=targets)
        self.assertEqual(before,(pose.joints,pose.apply_count));self.assertFalse(row['natural_arm_pose_valid'])
        self.assertLess(row['sides'][1]['hand_target_error_m'],1e-8);self.assertGreater(row['sides'][1]['wrist_seed_twist_degrees'],89.)
    def test_elbow_off_hinge_and_changed_frozen_seed_fail(self):
        pose=Pose();seed=list(pose.joints);arm.refine_natural_arms(pose,self.targets(pose),seed_joints=seed,iterations=2)
        start=pose._v9_arm_reference['sides']['right']['groups']['elbow']['start']
        pose.joints[start:start+4]=arm._qm(pose.joints[start:start+4],arm._axis_q((0,1,0),.4));pose.apply()
        self.assertFalse(arm.audit_natural_arms(pose)['anatomy_valid'])
        changed=list(seed);changed[0]+=.01
        self.assertEqual(arm.audit_natural_arms(pose,seed_joints=changed)['reason'],'seed_differs_from_frozen_natural_reference')
    def test_urdf_axes_mirror_and_absolute_preset_is_idempotent_with_active_ee_frozen(self):
        pose=Pose();seed=list(pose.joints);targets=self.targets(pose)
        path=pose.human.urdf()
        self.assertLess(arm.urdf_hand_axes(path,'left')['flexion_axes']['left_index1'][2],0.)
        self.assertGreater(arm.urdf_hand_axes(path,'right')['flexion_axes']['right_index1'][2],0.)
        row=arm.refine_natural_arms(pose,targets,seed_joints=seed,finger_modes={0:'tool_grip',1:'tool_grip'},urdf_path=path,iterations=2)
        first=list(pose.joints);active=pose.human.params.ee_links[0]*4
        self.assertEqual(first[active:active+4],seed[active:active+4]);self.assertTrue(row['natural_arm_pose_valid'])
        self.assertTrue(row['finger_channels']);self.assertLessEqual(max(c['absolute_angle_radians'] for c in row['finger_channels']),1.)
        arm.refine_natural_arms(pose,targets,seed_joints=seed,finger_modes={0:'tool_grip',1:'tool_grip'},urdf_path=path,iterations=2)
        np.testing.assert_allclose(first,pose.joints,atol=1e-10)
    def test_unreachable_target_reports_failure_without_moving_feet_or_relaxing_caps(self):
        pose=Pose();targets=self.targets(pose);targets[1][0]-=10.
        row=arm.refine_natural_arms(pose,targets,iterations=4)
        self.assertFalse(row['natural_arm_pose_valid']);self.assertTrue(row['anatomy_valid'])
        self.assertEqual(row['foot_anchor_max_drift_m'],0.);self.assertLessEqual(row['sides'][1]['wrist_seed_twist_degrees'],45.)
    def test_palm_and_keep_transform_use_measured_mcp_and_actual_active_ee(self):
        pose=Pose();palm=arm.natural_palm_frame(pose.human,'right')
        keep=arm.tool_keep_from_palm(pose.human,'right',np.eye(3),(0,0,0))
        ee=pose.human.ee_transform(1);world=ee.translation+ee.rotation@np.asarray(keep['translation'])
        np.testing.assert_allclose(world,palm['grip_world'],atol=1e-10)
        self.assertEqual(keep['active_ee_link_id'],pose.human.names['right_wrist'])
    def test_uncalibrated_audit_does_not_apply_or_guess_reference(self):
        pose=Pose();row=arm.audit_natural_arms(pose)
        self.assertFalse(row['natural_arm_pose_valid']);self.assertEqual(pose.apply_count,0)
    def test_distal_right_grip_and_target_derived_thumb_reduce_open_hand_gap(self):
        pose=Pose();spec=arm.urdf_hand_axes(pose.human.urdf(),'right')
        right=arm.natural_palm_frame(pose.human,'right',urdf_path=pose.human.urdf())
        left=arm.natural_palm_frame(pose.human,'left',urdf_path=pose.human.urdf())
        self.assertEqual(right['grip_middle_MCP_fraction'],.9);self.assertEqual(left['grip_middle_MCP_fraction'],.55)
        thumb=arm.bounded_thumb_opposition(spec,right['grip_wrist_local'])
        offsets=np.asarray(spec['thumb_rest_offsets']);rest_tip=offsets.sum(axis=0)+offsets[-1]
        before=np.linalg.norm(rest_tip-np.asarray(right['grip_wrist_local']))
        self.assertLess(thumb['estimated_tip_to_grip_m'],before)
        self.assertFalse(thumb['physical_finger_contact_validated'])
        self.assertEqual([v['maximum_angle_radians'] for v in thumb['channels']],[.6,.45,.25])
        self.assertTrue(all(0<=v['absolute_angle_radians']<=v['maximum_angle_radians'] for v in thumb['channels']))
    def test_stronger_grip_changes_no_wrist_or_arm_to_fit_handle(self):
        pose=Pose();seed=list(pose.joints)
        row=arm.refine_natural_arms(pose,self.targets(pose),seed_joints=seed,finger_modes={1:'tool_grip'},urdf_path=pose.human.urdf(),iterations=2)
        self.assertTrue(row['natural_arm_pose_valid'])
        for side in ('left','right'):
            for part in ('shoulder','elbow','wrist'):
                start=pose.human.names[side+'_'+part]*4
                self.assertEqual(pose.joints[start:start+4],seed[start:start+4])
        thumb=[v for v in row['finger_channels'] if 'thumb' in v['name']]
        self.assertEqual(len(thumb),3)
        index=[v['absolute_angle_radians'] for v in row['finger_channels'] if 'right_index' in v['name']]
        np.testing.assert_allclose(index,[.8,1.,.5])
    def test_attachment_landmarks_fit_real_fk_without_full_wrist_rotation_goal(self):
        pose=Pose();seed=list(pose.joints);targets=self.targets(pose)
        start=pose.human.names['right_wrist']*4
        pose.joints[start:start+4]=arm._qm(seed[start:start+4],arm._axis_q((1,0,0),.25));pose.apply()
        local=((0.,-.28,0.),(.03,-.28,0.))
        specs={1:[dict(local_point=p,target_world=pose.human.ee_transform(1).transform_point(p),weight=1.5,tolerance_m=.005) for p in local]}
        pose.joints=seed;pose.apply()
        before=[np.linalg.norm(pose.human.ee_transform(1).transform_point(p)-s['target_world'])for p,s in zip(local,specs[1])]
        row=arm.refine_natural_arms(pose,targets,seed_joints=seed,attachment_targets=specs,iterations=48,tolerance=.01)
        self.assertTrue(row['natural_arm_pose_valid']);self.assertTrue(row['attachment_target_fit'])
        self.assertLess(max(row['attachment_target_errors_m']),.005)
        self.assertGreater(max(before),.06)
        self.assertEqual(row['attachment_target_frame'],'actual_active_EE_local')
        self.assertLessEqual(row['sides'][1]['wrist_seed_swing_degrees'],40.)
        self.assertLessEqual(row['sides'][1]['wrist_seed_twist_degrees'],45.)
        self.assertEqual(row['foot_anchor_max_drift_m'],0.)
        for spec,measured in zip(specs[1],row['attachment_targets']):
            np.testing.assert_allclose(measured['actual_world'],pose.human.ee_transform(1).transform_point(spec['local_point']),atol=1e-10)
    def test_attachment_drift_is_separate_from_exact_wrist_fit_and_audit_is_readonly(self):
        pose=Pose();targets=self.targets(pose);arm.refine_natural_arms(pose,targets,iterations=2)
        point=(0.,-.28,0.);target=pose.human.ee_transform(1).transform_point(point)
        specs={1:[dict(local_point=point,target_world=target,tolerance_m=.005)]}
        ref=pose._v9_arm_reference['sides']['right'];start=ref['groups']['wrist']['start']
        pose.joints[start:start+4]=arm._qm(pose.joints[start:start+4],arm._axis_q((1,0,0),.25));pose.apply()
        before=(list(pose.joints),pose.apply_count);row=arm.audit_natural_arms(pose,hand_targets=targets,attachment_targets=specs)
        self.assertEqual(before,(pose.joints,pose.apply_count));self.assertTrue(row['anatomy_valid'])
        self.assertTrue(row['hand_target_fit']);self.assertFalse(row['attachment_target_fit']);self.assertFalse(row['natural_arm_pose_valid'])
        self.assertGreater(row['attachment_target_errors_m'][0],.06)
    def test_unreachable_attachment_reports_failure_with_anatomical_caps_preserved(self):
        pose=Pose();targets=self.targets(pose)
        specs={1:[dict(local_point=(0.,-.28,0.),target_world=(9.,9.,9.),weight=1.5)]}
        row=arm.refine_natural_arms(pose,targets,attachment_targets=specs,iterations=4)
        self.assertFalse(row['natural_arm_pose_valid']);self.assertFalse(row['attachment_target_fit']);self.assertTrue(row['anatomy_valid'])
        self.assertEqual(row['foot_anchor_max_drift_m'],0.)
        self.assertLessEqual(row['sides'][1]['seed_joint_delta_degrees']['shoulder'],70.)
        self.assertLessEqual(row['sides'][1]['elbow_off_hinge_degrees'],5.)
        self.assertLessEqual(row['sides'][1]['wrist_seed_twist_degrees'],45.)
    def test_attachment_input_requires_explicit_finite_ee_local_geometry(self):
        pose=Pose();targets=self.targets(pose)
        for value in ({True:[]},{1:[dict(local_point=(0,0,0))]},
                      {1:[dict(local_point=(0,0,0),target_world=(0,0,float('nan')))]},
                      {1:[dict(local_point=(0,0,0),target_world=(0,0,0),weight=0)]}):
            with self.assertRaises(ValueError):arm.refine_natural_arms(pose,targets,attachment_targets=value,iterations=2)
    def test_forearm_pronation_preserves_native_bone_positions_and_rejects_lateral_elbow_swing(self):
        pose=Pose();seed=list(pose.joints);targets=self.targets(pose)
        arm.refine_natural_arms(pose,targets,iterations=2)
        ref=pose._v9_arm_reference['sides']['right'];start=ref['groups']['elbow']['start']
        before=[arm._position(pose.human,ref['links'][name]) for name in ('shoulder','elbow','wrist')]
        pose.joints[start:start+4]=arm._qm(seed[start:start+4],arm._axis_q(ref['forearm_axis_local'],1.));pose.apply()
        row=arm.audit_natural_arms(pose,hand_targets=targets);right=row['sides'][1]
        self.assertTrue(row['natural_arm_pose_valid']);self.assertAlmostEqual(right['forearm_axial_twist_degrees'],np.degrees(1.))
        np.testing.assert_allclose(before,[arm._position(pose.human,ref['links'][n]) for n in ('shoulder','elbow','wrist')],atol=1e-10)
        self.assertAlmostEqual(right['seed_pole_cosine'],1.);self.assertLess(right['elbow_off_hinge_degrees'],1e-6)
        self.assertEqual(right['wrist_seed_twist_degrees'],0.)
        landmarks={1:[dict(local_point=p,target_world=pose.human.ee_transform(1).transform_point(p),weight=1.5,tolerance_m=.005)
                      for p in ((0.,-.28,0.),(0.,-.28,.05))]}
        pose.joints=seed;pose.apply()
        fitted=arm.refine_natural_arms(pose,targets,seed_joints=seed,attachment_targets=landmarks,iterations=48,tolerance=.01)
        self.assertTrue(fitted['natural_arm_pose_valid']);self.assertGreater(fitted['sides'][1]['forearm_axial_twist_degrees'],10.)
        self.assertLessEqual(fitted['sides'][1]['wrist_seed_twist_degrees'],45.)
        pose.joints=list(seed)
        pose.joints[start:start+4]=arm._qm(seed[start:start+4],arm._axis_q(ref['forearm_axis_local'],np.radians(71)));pose.apply()
        self.assertFalse(arm.audit_natural_arms(pose)['anatomy_valid'])
        lateral=arm._unit(arm._cross(ref['forearm_axis_local'],ref['hinge_local']))
        pose.joints=list(seed)
        pose.joints[start:start+4]=arm._qm(seed[start:start+4],arm._axis_q(lateral,.25));pose.apply()
        row=arm.audit_natural_arms(pose);self.assertFalse(row['anatomy_valid']);self.assertGreater(row['sides'][1]['elbow_off_hinge_degrees'],5.)
    def test_independent_left_fit_continues_when_right_arm_cannot_reach_target(self):
        pose=Pose();seed=list(pose.joints);start=pose.human.names['left_shoulder']*4
        pose.joints[start:start+4]=arm._qm(seed[start:start+4],arm._axis_q((0,1,0),.4));pose.apply()
        targets=self.targets(pose);targets[1]=[10.,10.,10.]
        pose.joints=seed;pose.apply();before=np.linalg.norm(pose.human.ee_transform(0).translation-targets[0])
        row=arm.refine_natural_arms(pose,targets,seed_joints=seed,iterations=48,tolerance=.01)
        self.assertGreater(before,.15);self.assertLess(row['sides'][0]['hand_target_error_m'],.005)
        self.assertFalse(row['natural_arm_pose_valid']);self.assertTrue(row['anatomy_valid'])
        self.assertGreater(row['sides'][1]['hand_target_error_m'],1.)
        self.assertEqual(row['optimizer_block_sizes'],[8,8]);self.assertEqual(row['forearm_axial_twist_limit_degrees'],70.)
        self.assertEqual(row['foot_anchor_max_drift_m'],0.)
    def test_coordinate_fallback_uses_forearm_when_coupled_step_hits_wrist_cap(self):
        pose=Pose();seed=list(pose.joints);targets=self.targets(pose)
        arm.refine_natural_arms(pose,targets,iterations=1)
        ref=pose._v9_arm_reference['sides']['right'];w=ref['groups']['wrist']['start'];e=ref['groups']['elbow']['start']
        pose.joints[w:w+4]=arm._qm(seed[w:w+4],arm._axis_q((0,1,0),np.radians(40)));pose.apply();initial=list(pose.joints)
        pose.joints[e:e+4]=arm._qm(seed[e:e+4],arm._axis_q(ref['forearm_axis_local'],.7));pose.apply()
        targets=self.targets(pose);point=(0.,-.28,0.)
        landmarks={1:[dict(local_point=point,target_world=pose.human.ee_transform(1).transform_point(point),weight=1.5,tolerance_m=.005)]}
        soft_rotation=pose.human.ee_transform(1).rotation@rotation(arm._axis_q((0,1,0),1.))
        pose.joints=list(initial);pose.apply()
        before=np.linalg.norm(pose.human.ee_transform(1).transform_point(point)-landmarks[1][0]['target_world'])
        row=arm.refine_natural_arms(pose,targets,seed_joints=seed,initial_joints=initial,
            wrist_rotations={1:soft_rotation},attachment_targets=landmarks,iterations=48,tolerance=.01)
        self.assertGreater(before,.15);self.assertTrue(row['natural_arm_pose_valid'])
        self.assertGreater(row['coordinate_fallback_updates'],0);self.assertLess(row['attachment_target_errors_m'][0],.005)
        right=row['sides'][1];self.assertGreater(right['forearm_axial_twist_degrees'],10.)
        self.assertLessEqual(right['wrist_seed_swing_degrees'],40.);self.assertLessEqual(right['elbow_off_hinge_degrees'],5.)
    def test_warm_start_keeps_original_reference_and_rejects_invalid_initial_anatomy(self):
        pose=Pose();seed=list(pose.joints);arm.refine_natural_arms(pose,self.targets(pose),iterations=1)
        frozen=deepcopy(pose._v9_arm_reference);ref=frozen['sides']['right'];w=ref['groups']['wrist']['start'];s=ref['groups']['shoulder']['start']
        pose.joints[s:s+4]=arm._qm(seed[s:s+4],arm._axis_q((0,1,0),.3))
        pose.joints[w:w+4]=arm._qm(seed[w:w+4],arm._axis_q((0,1,0),.3));pose.apply()
        initial=list(pose.joints);targets=self.targets(pose);ankle=pose.human.names['right_ankle']*4
        initial[ankle:ankle+4]=arm._axis_q((1,0,0),.4)
        row=arm.refine_natural_arms(pose,targets,seed_joints=seed,initial_joints=initial,iterations=2)
        self.assertTrue(row['warm_start_used']);self.assertTrue(row['original_SDK_reference_preserved'])
        self.assertEqual(pose._v9_arm_reference['seed'],seed);self.assertEqual(pose._v9_arm_reference['sides'],frozen['sides'])
        self.assertEqual(pose.joints[ankle:ankle+4],seed[ankle:ankle+4])
        self.assertGreater(row['sides'][1]['seed_joint_delta_degrees']['shoulder'],10.)
        invalid=list(seed);invalid[w:w+4]=arm._qm(seed[w:w+4],arm._axis_q((0,1,0),np.pi/2))
        pose.joints=list(seed);pose.apply()
        fallback=arm.refine_natural_arms(pose,self.targets(pose),seed_joints=seed,initial_joints=invalid,iterations=1)
        self.assertFalse(fallback['warm_start_used']);self.assertTrue(fallback['anatomy_valid'])
        self.assertEqual(fallback['warm_start_fallback_reason'],'initial_arm_pose_fails_original_anatomical_envelope')
        self.assertEqual(pose._v9_arm_reference['seed'],seed);self.assertEqual(pose._v9_arm_reference['sides'],frozen['sides'])
    def test_food_grip_is_wider_absolute_idempotent_and_leaves_arm_and_active_finger_root_unchanged(self):
        pose=Pose();seed=list(pose.joints);targets=self.targets(pose);urdf=pose.human.urdf()
        row=arm.refine_natural_arms(pose,targets,seed_joints=seed,finger_modes={0:'food_grip',1:'food_grip'},urdf_path=urdf,iterations=2)
        self.assertTrue(row['natural_arm_pose_valid']);first=list(pose.joints)
        for side in ('left','right'):
            palm=arm.natural_palm_frame(pose.human,side,urdf_path=urdf,grip_fraction=.8)
            self.assertEqual(palm['grip_middle_MCP_fraction'],.8)
            for part in ('shoulder','elbow','wrist'):
                start=pose.human.names[side+'_'+part]*4
                self.assertEqual(first[start:start+4],seed[start:start+4])
        active=pose.human.params.ee_links[0]*4;self.assertEqual(first[active:active+4],seed[active:active+4])
        angles=[v['absolute_angle_radians']for v in row['finger_channels']if 'right_index' in v['name']]
        np.testing.assert_allclose(angles,[.45,.65,.35])
        self.assertEqual(len([v for v in row['finger_channels']if 'thumb'in v['name']]),6)
        arm.refine_natural_arms(pose,targets,seed_joints=seed,finger_modes={0:'food_grip',1:'food_grip'},urdf_path=urdf,iterations=2)
        np.testing.assert_allclose(first,pose.joints,atol=1e-10)
        for bad in (-.1,1.11,float('nan')):
            with self.assertRaises(ValueError):arm.natural_palm_frame(pose.human,grip_fraction=bad)
    def test_explicit_cylinder_grip_is_absolute_bounded_and_preserves_default_food_and_arms(self):
        pose=Pose();seed=list(pose.joints);urdf=pose.human.urdf();targets=self.targets(pose)
        default=arm.natural_palm_frame(pose.human,'right',urdf_path=urdf)
        food=arm.natural_palm_frame(pose.human,'right',urdf_path=urdf,grip_fraction=.8)
        cylinder=arm.natural_palm_frame(pose.human,'right',urdf_path=urdf,grip_mode='tool_cylinder')
        self.assertEqual((default['grip_middle_MCP_fraction'],default['grip_palmar_offset_m']),(.9,.012))
        self.assertEqual((food['grip_middle_MCP_fraction'],food['grip_palmar_offset_m']),(.8,.012))
        self.assertEqual((cylinder['grip_middle_MCP_fraction'],cylinder['grip_palmar_offset_m']),(1.02,.023))
        self.assertFalse(cylinder['physical_finger_contact_validated'])
        row=arm.refine_natural_arms(pose,targets,seed_joints=seed,finger_modes={0:'food_grip',1:'tool_cylinder'},urdf_path=urdf,iterations=2)
        first=list(pose.joints);self.assertTrue(row['natural_arm_pose_valid'])
        np.testing.assert_allclose([v['absolute_angle_radians']for v in row['finger_channels']if 'right_index'in v['name']],[.95,1.30,.75])
        for side,caps in (('left',[.60,.45,.25]),('right',[.90,.55,.35])):
            thumb=[v for v in row['finger_channels']if side+'_thumb'in v['name']]
            self.assertEqual([v['maximum_angle_radians']for v in thumb],caps)
            self.assertTrue(all(0<=v['absolute_angle_radians']<=v['maximum_angle_radians']for v in thumb))
            for part in ('shoulder','elbow','wrist'):
                start=pose.human.names[side+'_'+part]*4
                self.assertEqual(first[start:start+4],seed[start:start+4])
        arm.refine_natural_arms(pose,targets,seed_joints=seed,finger_modes={0:'food_grip',1:'tool_cylinder'},urdf_path=urdf,iterations=2)
        np.testing.assert_allclose(first,pose.joints,atol=1e-10)
        self.assertEqual(pose._v9_arm_reference['limits'],arm.ArmLimits())
        for kwargs in ({'grip_fraction':1.11},{'palmar_offset_m':.036},{'grip_mode':'tool_cylinder','side':'left'}):
            with self.assertRaises(ValueError):arm.natural_palm_frame(pose.human,**kwargs)


if __name__=='__main__': unittest.main()
