"""R9 analytic/phase boundaries; synthetic matrices are not native evidence."""
import ast
import math
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from household_state_bench.native_family_livingroom_putdown import (
    HumanHeldTablePutdown,endpoint_measurement,facing_delta,yaw_about_fixed_base,root_preserving_joint_seed,authored_walk_controls,proper_transform_metrics,face_path_foot_envelope,rotation_log,held_rigid_error,solve_held_rigid_fk,
    minimal_forward_shift,plan_full_body_lean,body_root_metrics,declared_body_reach,BODY_LEAN_SPEC,foot_centers,signed_heading_measurement)
from household_state_bench.native_family_livingroom import FamilyLivingroomWorld,LivingroomReference,native_pose_snapshot


def transform(axis,angle,translation):
    axis=np.asarray(axis,dtype=float);axis/=np.linalg.norm(axis);x,y,z=axis;c,s=math.cos(angle),math.sin(angle)
    cross=np.asarray([[0,-z,y],[z,0,-x],[-y,x,0]])
    out=np.eye(4);out[:3,:3]=c*np.eye(3)+(1-c)*np.outer(axis,axis)+s*cross;out[:3,3]=translation;return out


class PutdownBoundaries(unittest.TestCase):
    def test_r17_signed_heading_wrap_and_degeneracy_never_flip_or_repair_forward(self):
        angle=math.pi-.001;forward=np.asarray([math.sin(angle),0,math.cos(angle)]);saved=forward.copy()
        a=signed_heading_measurement(np,forward,[0,0,1]);self.assertAlmostEqual(a['angle'],angle)
        b=signed_heading_measurement(np,[-math.sin(angle),0,math.cos(angle)],[0,0,1]);delta=b['angle']-a['angle']
        self.assertAlmostEqual(math.atan2(math.sin(delta),math.cos(delta)),.002)
        np.testing.assert_array_equal(forward,saved)
        for bad in ([0,1,0],[float('nan'),0,1],[float('inf'),0,1]):
            with self.assertRaises(ValueError):signed_heading_measurement(np,bad,[0,0,1])

    def test_r17_one_7d_fit_preserves_hand_units_and_matches_current_heading_near_pi(self):
        from household_state_bench.family_livingroom_motion import _quaternion_matrix
        history=[];pose=NS(joints=[0,0,0,1]+[0,0,0,1]+[0,math.sin((math.pi-.02)/2),0,math.cos((math.pi-.02)/2)]+[0,0,0,1],apply=lambda:None,
            w=NS(np=np,tick=0,sim=NS(get_world_time=lambda:0.),append_evidence=lambda name,row:history.append(row)))
        target=transform([0,1,0],.3,[.03,-.02,.01])
        def actual():
            result=np.asarray(_quaternion_matrix(pose.joints[4:8]));result[:3,3]=pose.joints[:3];return result
        def heading():return signed_heading_measurement(np,np.asarray(_quaternion_matrix(pose.joints[8:12]))[:3,:3]@np.asarray([0,0,1]),[0,0,1])
        groups=[dict(name=n,start=s,count=4) for n,s in [('translation',0),('orientation',4),('body_yaw',8)]]
        fit=solve_held_rigid_fk(pose,groups,actual,target,iterations=80,heading_measure=heading)
        self.assertEqual(fit['stop_reason'],'HAND_AND_HEADING_ACCEPTED');self.assertTrue(fit['final_metrics']['held_endpoint_verified']);self.assertTrue(fit['final_metrics']['planning_heading_verified'])
        self.assertGreaterEqual(heading()['cosine'],.95);self.assertEqual(pose.joints[12:],[0,0,0,1]);self.assertEqual(fit['heading_scale_radians'],.2)
        self.assertEqual((fit['translation_scale_m'],fit['rotation_scale_radians']),(.008,math.radians(2.)))

    def test_r17_degenerate_line_candidate_is_rejected_and_applied_state_restored(self):
        from household_state_bench.family_livingroom_motion import _quaternion_matrix
        applied=[];pose=NS(joints=[0,math.sin(.4/2),0,math.cos(.4/2)]+[0,0,0,1],w=NS(np=np,tick=0,sim=NS(get_world_time=lambda:0.),append_evidence=lambda *a:None))
        pose.apply=lambda:applied.append(list(pose.joints))
        def heading():
            forward=np.asarray(_quaternion_matrix(pose.joints[:4]))[:3,:3]@np.asarray([0,0,1]);angle=math.atan2(forward[0],forward[2])
            return signed_heading_measurement(np,[0,0,0] if angle<.2 else forward,[0,0,1])
        fit=solve_held_rigid_fk(pose,[dict(name='body_yaw',start=0,count=4)],lambda:np.eye(4),np.eye(4),iterations=3,heading_measure=heading)
        self.assertGreater(fit['degenerate_line_candidates_rejected'],0);self.assertTrue(fit['final_metrics']['planning_heading_verified']);self.assertEqual(pose.joints[4:],[0,0,0,1])
        np.testing.assert_array_equal(applied[-1],pose.joints);self.assertGreaterEqual(heading()['cosine'],.95)

    def test_r16_single_forward_quadratic_uses_wrist_rigid_target_without_mutating_inputs(self):
        faced=np.eye(4);faced[1,3]=1.;sdk=faced.copy();sdk[2,3]=.08
        wrist_target=transform([0,1,0],.3,[0.,1.1,1.]);wrist_to_EE=transform([1,0,0],.1,[.095,-.015,.019])
        target=wrist_target@wrist_to_EE;direction=np.asarray([0.,0.,2.]);saved=[v.copy() for v in (faced,sdk,target,wrist_to_EE,direction)]
        model=dict(spine1_origin=[0.,.1,0.],chain_radius_m=.99,wrist_chain_radius_m=.885)
        planned,audit=plan_full_body_lean(np,faced,sdk,0.,direction,target,wrist_to_EE,model)
        self.assertTrue(audit['accepted']);self.assertAlmostEqual(audit['one_forward_shift_m'],.05,places=12)
        np.testing.assert_allclose(audit['target_wrist'],wrist_target,atol=1e-12);self.assertAlmostEqual(planned[2,3],.13,places=12)
        for current,original in zip((faced,sdk,target,wrist_to_EE,direction),saved):np.testing.assert_array_equal(current,original)
        # Exactly one quadratic root, with no alternative direction/height.
        self.assertAlmostEqual(minimal_forward_shift(np,[0,0,0],[.3,0,1.],[0,0,1],.9),1.-math.sqrt(.9**2-.3**2))
        with self.assertRaises(RuntimeError):minimal_forward_shift(np,[0,0,0],[1.,0,1.],[0,0,1],.9)
        with self.assertRaises(ValueError):minimal_forward_shift(np,[0,0,0],[0,0,1.],[0,float('nan'),1],.9)
        moved=wrist_target.copy();moved[2,3]=1.33
        _,rejected=plan_full_body_lean(np,faced,sdk,0.,direction,moved@wrist_to_EE,wrist_to_EE,model)
        self.assertFalse(rejected['accepted']);self.assertGreater(rejected['root_metrics']['root_xz_displacement_m'],BODY_LEAN_SPEC['root_xz_max_m'])

    def test_r16_body_cylinder_is_only_necessary_and_all_root_caps_remain_hard(self):
        model=dict(spine1_origin=[-.004639,.094661,-.021864],chain_radius_m=.966498626020863,base_offset_y=-.9)
        old_stand=[-2.7499632835388184,.1775885820388794,-2.8622281551361084];hand=[-2.7309884130954742,.920006251335144,-1.812209814786911]
        self.assertTrue(declared_body_reach(model,old_stand,hand)['accepted'])
        self.assertFalse(declared_body_reach(model,[old_stand[0],old_stand[1],-3.7],hand)['accepted'])
        original=np.eye(4);original[1,3]=1.
        for name,value in (('xz',BODY_LEAN_SPEC['root_xz_max_m']+.00002),('high',.05002),('low',BODY_LEAN_SPEC['root_y_min_m']-.00002),('tilt',math.radians(BODY_LEAN_SPEC['root_tilt_max_degrees']+.01))):
            current=original.copy()
            if name=='xz':current[0,3]=value
            elif name=='tilt':current[:3,:3]=transform([1,0,0],value,[0,0,0])[:3,:3]
            else:current[1,3]+=value
            with self.subTest(name=name):self.assertFalse(body_root_metrics(np,current,original)['accepted'])
        bad=original.copy();bad[0,0]=float('nan')
        with self.assertRaises(ValueError):body_root_metrics(np,bad,original)

    def test_r16_measured_foot_step_and_unchanged_absolute_floor_reject_without_repair(self):
        def feet(x=0.,y=.01):return [dict(link=side+'_foot',min_world=[x,y,0.],max_world=[x+.1,y+.05,.1]) for side in ('left','right')]
        motion=HumanHeldTablePutdown.__new__(HumanHeldTablePutdown);root=np.eye(4)
        motion.w=NS(np=np);motion.human=NS(sim_obj=NS(transformation=root));motion.body_reference_root=root.copy();motion.body_reference_feet=foot_centers(feet())
        rows=[];motion._row=lambda stage,**kw:rows.append(dict(stage=stage,**kw))
        motion._verify_body_and_step(feet(BODY_LEAN_SPEC['foot_xz_step_max_m']));self.assertTrue(rows[-1]['foot_step_verified'])
        with self.assertRaisesRegex(RuntimeError,'small foot-step'):motion._verify_body_and_step(feet(BODY_LEAN_SPEC['foot_xz_step_max_m']+.00002))
        motion.full_body_motion=True;motion.floor_y=0.;motion.lean_path_foot_bounds=face_path_foot_envelope([feet()]*9)
        with self.assertRaises(RuntimeError):motion._verify_feet(feet(y=-.006))
        self.assertFalse(rows[-1]['predicates']['left']['absolute_floor'])

    def test_r14_rotation_log_identity_small_and_pi_are_finite_signed_and_proper_only(self):
        axis=np.asarray([1.,-2.,3.]);axis/=np.linalg.norm(axis)
        for angle in (0.,1e-9,.4,math.pi-1e-8,math.pi):
            matrix=transform(axis,angle,[0,0,0])[:3,:3];value=rotation_log(np,matrix)
            self.assertTrue(np.isfinite(value).all());self.assertAlmostEqual(np.linalg.norm(value),angle,places=7)
            if 1e-8<angle<math.pi-1e-10:np.testing.assert_allclose(value,axis*angle,atol=1e-7)
        for invalid in (np.eye(3)*1.01,np.full((3,3),float('nan')),np.diag([-1.,1.,1.])):
            with self.assertRaises(ValueError):rotation_log(np,invalid)

    def test_r14_single_fixed_spatial_solver_converges_coupled_pose_near_pi_without_touching_other_joint(self):
        from household_state_bench.family_livingroom_motion import _quaternion_matrix
        axis=np.asarray([1.,2.,-1.]);axis/=np.linalg.norm(axis);angle=math.pi-1e-7
        groups=[dict(name='translation_coupled_joint',start=0,count=4),dict(name='orientation_joint',start=4,count=4)]
        for sign in (1.,-1.):
            q=np.r_[axis*math.sin(angle/2),math.cos(angle/2)]*sign;rows=[]
            pose=NS(joints=[0.,0.,0.,1.]+q.tolist()+[0.,0.,0.,1.],apply=lambda:None,
                w=NS(np=np,tick=0,sim=NS(get_world_time=lambda:0.),append_evidence=lambda name,row:rows.append(row)))
            def measure():
                matrix=np.eye(4);matrix[:3,:3]=np.asarray(_quaternion_matrix(pose.joints[:4]))[:3,:3]@np.asarray(_quaternion_matrix(pose.joints[4:8]))[:3,:3]
                matrix[:3,3]=np.asarray([.1,.6,-.2])+.3*np.asarray(pose.joints[:3]);return matrix
            target=transform([0,1,0],0.,[.145,.57,-.14]);fit=solve_held_rigid_fk(pose,groups,measure,target,iterations=80)
            self.assertTrue(fit['final_metrics']['held_endpoint_verified']);self.assertLessEqual(fit['iterations'],80)
            self.assertEqual(pose.joints[8:],[0.,0.,0.,1.]);self.assertGreater(fit['initial_metrics']['rotation_error_radians'],3.14)
            self.assertTrue(endpoint_measurement(np,measure(),target,.15,0.)['accepted']);self.assertTrue(rows)

    def test_r14_singular_pose_stops_without_descent_and_nonfinite_readback_cannot_pass(self):
        rows=[];pose=NS(joints=[0.,0.,0.,1.],apply=lambda:None,w=NS(np=np,tick=0,sim=NS(get_world_time=lambda:0.),append_evidence=lambda name,row:rows.append(row)))
        groups=[dict(name='singular_joint',start=0,count=4)];target=transform([0,1,0],math.pi,[.1,0,0])
        fit=solve_held_rigid_fk(pose,groups,lambda:np.eye(4),target,iterations=80)
        self.assertEqual(fit['stop_reason'],'NO_DESCENT_FIXED_LINE_FRACTIONS');self.assertEqual(fit['iterations'],1);self.assertFalse(fit['final_metrics']['held_endpoint_verified'])
        invalid=np.eye(4);invalid[0,0]=float('nan')
        with self.assertRaises(ValueError):solve_held_rigid_fk(pose,groups,lambda:invalid,target,iterations=80)

    def test_r13_nonlinear_face_path_envelope_keeps_floor_and_relative_margins_and_logs_branch(self):
        def feet(left,right):return [dict(link=side+'_foot',min_world=[0.,y,0.]) for side,y in (('left',left),('right',right))]
        samples=[feet(.20+.07*math.sin(math.pi*i/8),.18+.05*math.sin(math.pi*i/8)) for i in range(9)]
        motion=HumanHeldTablePutdown.__new__(HumanHeldTablePutdown);motion.floor_y=.17;motion.feet_start=motion.feet_face=feet(.20,.18);motion.feet_bend=feet(.21,.19)
        motion.face_path_foot_bounds=face_path_foot_envelope(samples);rows=[];motion._row=lambda stage,**fields:rows.append(dict(stage=stage,**fields))
        self.assertGreater(.27,.20+.04) # Endpoint-only assumption rejects a legitimate authored midpath peak.
        motion._verify_feet(feet(.27,.23),face=True);self.assertTrue(rows[-1]['accepted'])
        self.assertEqual(rows[-1]['relative_lower_margin_m'],.02);self.assertEqual(rows[-1]['relative_upper_margin_m'],.04);self.assertEqual(rows[-1]['absolute_floor_margin_m'],.005)
        with self.assertRaises(RuntimeError):motion._verify_feet(feet(.311,.23),face=True)
        self.assertFalse(rows[-1]['predicates']['left']['relative_upper']);self.assertTrue(rows[-1]['predicates']['left']['absolute_floor'])
        with self.assertRaises(RuntimeError):motion._verify_feet(feet(.16,.18),face=True)
        self.assertFalse(rows[-1]['predicates']['left']['absolute_floor'])
        with self.assertRaises(RuntimeError):motion._verify_feet(feet(.26,.19),face=False)
        self.assertEqual(rows[-1]['scope'],'UNCHANGED_BEND_RETRACT_ENDPOINTS');self.assertEqual(rows[-1]['reference_y_bounds']['left'],[.20,.21])
        for bad in (samples[:8],samples[:8]+[feet(float('nan'),.18)]):
            with self.assertRaises(ValueError):face_path_foot_envelope(bad)

    def test_r13_face_planning_is_nine_fixed_native_fk_samples_and_stops_on_floor_failure(self):
        motion=HumanHeldTablePutdown.__new__(HumanHeldTablePutdown);motion.start={'start':True};face={'end':True};state=[0.];rows=[];fractions=[];following=[]
        motion.w=NS(sim=NS(get_world_time=lambda:0.));motion.human=object();motion.names={};motion.floor_geometry={};motion.floor_y=.17
        motion.feet_start=motion.feet_face=[dict(link=side+'_foot',min_world=[0.,.20,0.]) for side in ('left','right')]
        def interpolate(a,b,elapsed,duration):
            self.assertIs(a,motion.start);self.assertIs(b,face);self.assertEqual(duration,1.);fractions.append(elapsed);return elapsed
        motion._interpolate=interpolate;motion._apply=lambda value:state.__setitem__(0,value);motion.follow_held=lambda:following.append(state[0]);motion._row=lambda stage,**fields:rows.append(dict(stage=stage,**fields))
        def measure(*args):return [dict(link=side+'_foot',min_world=[0.,.20+.07*math.sin(math.pi*state[0]),0.]) for side in ('left','right')]
        with patch('household_state_bench.native_family_pose._feet_geometry',side_effect=measure):motion._plan_face_foot_envelope(face)
        self.assertEqual(fractions,[i/8 for i in range(9)]);self.assertEqual(following,fractions);self.assertEqual(rows[-1]['sample_count'],9)
        self.assertAlmostEqual(motion.face_path_foot_bounds['left'][1],.27);self.assertTrue(all(r['accepted'] for r in rows[:-1]))
        fractions.clear();rows.clear()
        def invalid(*args):return [dict(link=side+'_foot',min_world=[0.,.16 if state[0]==.5 else .20,0.]) for side in ('left','right')]
        with patch('household_state_bench.native_family_pose._feet_geometry',side_effect=invalid):
            with self.assertRaisesRegex(RuntimeError,'unchanged absolute floor'):motion._plan_face_foot_envelope(face)
        self.assertEqual(fractions,[i/8 for i in range(5)]);self.assertFalse(rows[-1]['accepted']);self.assertEqual(rows[-1]['fraction'],.5)

    def test_r12_new_authored_controls_match_sdk_formula_without_normalizing_measurements(self):
        yaw=.73;ground=np.asarray([-2.7,.177,-2.86]);raw=transform([1.,2.,3.],.18,[.023,.011,0.]);raw[0,0]+=1e-7
        q,offset,base,audit=authored_walk_controls(np,[0.,0.,0.,1.+2e-7],raw.tolist(),yaw,ground)
        C=transform([0,0,1],-math.pi/2,[0,0,0])@transform([0,1,0],-math.pi/2,[0,0,0]);B=np.asarray(base);O=np.asarray(offset)
        np.testing.assert_allclose(B[:3,:3],(transform([0,1,0],yaw+math.pi/2,[0,0,0])@C)[:3,:3],atol=1e-12)
        np.testing.assert_allclose(B[:3,3]+np.asarray([0.,-.9,0.]),ground,atol=1e-12)
        F=B@np.linalg.inv(C)@O;back=F@np.linalg.inv(O)@C;np.testing.assert_allclose(back,B,atol=1e-12)
        self.assertEqual(q,[0.,0.,0.,1.]);self.assertTrue(audit['new_control_only']);self.assertFalse(audit['actual_measurement_normalized'])
        np.testing.assert_array_equal(O[:3,3],raw[:3,3]);self.assertTrue(proper_transform_metrics(np,O)['accepted'])
        bad=B.copy();bad[0,0]*=1.0001;original=bad.copy()
        self.assertFalse(proper_transform_metrics(np,bad)['accepted']);np.testing.assert_array_equal(bad,original)

    def test_r12_invalid_new_mocap_controls_reject_before_normalization_or_apply(self):
        for bad in ('qscale','qzero','qnan','offsetscale','offsetreflection','groundnan'):
            joints=[0.,0.,0.,1.];offset=np.eye(4);ground=[0.,0.,0.]
            if bad=='qscale':joints[3]=1.01
            elif bad=='qzero':joints[3]=0.
            elif bad=='qnan':joints[0]=float('nan')
            elif bad=='offsetscale':offset[0,0]=1.01
            elif bad=='offsetreflection':offset[0,0]=-1.
            else:ground[0]=float('nan')
            with self.subTest(bad=bad),self.assertRaises(ValueError):authored_walk_controls(np,joints,offset.tolist(),.3,ground)

    def test_r12_move_keeps_route_budget_gait_schedule_and_rejects_actual_bad_readback(self):
        C=np.asarray([[0.,1.,0.,0.],[0.,0.,1.,0.],[1.,0.,0.,0.],[0.,0.,0.,1.]])
        class Human:
            offset_rot=-math.pi/2;offset_transform_base=C;params=NS(base_offset=np.asarray([0.,-.9,0.]));corrupt=False
            def __init__(self):
                self.offset_transform=np.eye(4);self.sim_obj=NS(object_id=317,joint_positions=np.asarray([0.,0.,0.,1.]),transformation=transform([0,1,0],math.pi/2,[0.,.9,0.]),get_link_ids=lambda:[0],get_link_num_joint_pos=lambda _:4,get_link_joint_pos_offset=lambda _:0,get_link_name=lambda _:'left_wrist')
            @property
            def base_rot(self):raise AssertionError('No measured scalar-angle cycling')
            @property
            def base_transformation(self):return self.sim_obj.transformation@np.linalg.inv(self.offset_transform)@C
            @property
            def base_pos(self):return self.base_transformation[:3,3]+self.params.base_offset
            def set_joint_transform(self,joints,offset,base):
                self.sim_obj.joint_positions=np.asarray(joints);self.offset_transform=np.asarray(offset);self.sim_obj.transformation=np.asarray(base)@np.linalg.inv(C)@self.offset_transform
                if self.corrupt:self.sim_obj.transformation[0,0]+=1e-4
            def update(self):pass
        def context():
            human=Human();rows=[];calls=[];ref=LivingroomReference.__new__(LivingroomReference);ref._human_route_yaw=0.;ref.walk_samples=[]
            walk=NS(walk_mocap_frame=0)
            walk.reset=lambda base:calls.append(('reset',np.asarray(base)))
            def gait(distance,turn):
                calls.append(('gait',distance,turn));walk.walk_mocap_frame+=1;walk.joint_pose=[0.,0.,0.,1.+2e-7];walk.obj_transform_offset=transform([1,0,0],.12,[.02,.01,0.])
            walk.translate_and_rotate_with_gait=gait
            ref.w=NS(np=np,dt=.1,tick=0,sim=NS(get_world_time=lambda:0.),actor=lambda uid:human,walk=walk,append_evidence=lambda name,row:rows.append(row),
                mn=NS(Matrix4=lambda *cols:np.asarray(cols[0]) if len(cols)==1 else np.column_stack(cols),Vector4=lambda *vals:np.asarray(vals)))
            return ref,human,walk,rows,calls
        ref,human,walk,rows,calls=context();points=[np.asarray([.05,0.,0.]),np.asarray([.3,0.,0.])]
        self.assertFalse(ref.move(1,points));np.testing.assert_allclose(human.base_pos,[.11,0,0],atol=1e-12);self.assertEqual(len(points),1)
        self.assertAlmostEqual(calls[-1][1],.11);self.assertEqual(calls[-1][2],0.);self.assertEqual(walk.walk_mocap_frame,1)
        self.assertTrue(rows[-1]['control_readback_comparison']['static_hold_verified']);self.assertTrue(all(v['accepted'] for v in rows[-1]['actual_proper_metrics'].values()))
        count=len(calls);self.assertTrue(ref.move(1,[]));self.assertEqual(len(calls),count)
        with patch('household_state_bench.native_family_reference.FamilyReference.move',return_value='robot_delegate') as delegated:
            self.assertEqual(ref.move(0,points),'robot_delegate');delegated.assert_called_once_with(0,points)
        ref,human,walk,rows,calls=context();human.corrupt=True
        with self.assertRaisesRegex(RuntimeError,'actual native readback/proper-frame'):ref.move(1,[np.asarray([.3,0.,0.])])
        self.assertEqual(walk.walk_mocap_frame,1);self.assertFalse(rows[-1]['control_readback_comparison']['static_hold_verified'])

    def test_current_rigid_solver_uses_exact_held_transform_without_neck_and_keeps_marker_gate(self):
        source=Path(__file__).resolve().parents[1]/'src/household_state_bench/native_family_livingroom_putdown.py'
        tree=ast.parse(source.read_text(encoding='utf-8'),feature_version=(3,9));plan=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='_plan_lower')
        solver=next(n for n in ast.walk(plan) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='solve_held_rigid_fk')
        env=dict(np=np)
        current=[transform([0,1,0],.4,[.2,.5,-.1])];attachment=transform([1,0,0],.2,[0.,-.03,.04]);target=current[0]@attachment
        obj=NS(human=NS(ee_transform=lambda index:current[0]),attachment=attachment,target=target);env['self']=obj
        measure=eval(compile(ast.Expression(solver.args[2]),'<actual source solver lambda>','eval'),env)
        desired=eval(compile(ast.Expression(solver.args[3]),'<actual source target>','eval'),env)
        self.assertEqual(measure().shape,(4,4));np.testing.assert_allclose(measure(),desired)
        self.assertNotIn('neck',ast.unparse(solver.args[2]));self.assertEqual(ast.unparse(solver.args[3]),'self.target')
        current[0]=transform([0,1,0],.4+math.radians(3),[.211,.5,-.1])
        self.assertGreater(np.linalg.norm(measure()-desired),.008)
        actual=current[0]@attachment;gate=endpoint_measurement(np,actual,target,.15,0.)
        self.assertFalse(gate['accepted']);self.assertGreater(gate['marker_error_m'],.008);self.assertGreater(gate['orientation_error_radians'],math.radians(2))
        self.assertEqual(next(k.value.value for k in solver.keywords if k.arg=='iterations'),80)

    def test_r10_native_root_and_nonallowed_joint_seed_cannot_escape_fixed_faced_pose(self):
        original=dict(joints=np.tile([0.,0.,0.,1.],4).tolist(),offset=transform([1,0,0],.08,[0,.01,0]).tolist(),base=transform([0,1,0],.7,[-3.,1.,-2.]).tolist())
        q=[math.sin(.2),0.,0.,math.cos(.2)]
        sdk=dict(joints=np.tile(q,4).tolist(),offset=transform([1,2,3],.8,[.02,-.07,.07]).tolist(),base=transform([0,1,0],1.2,[1.,2.,3.]).tolist())
        groups=[dict(name='spine1',start=0,count=4),dict(name='left_shoulder',start=4,count=4)]
        result,audit=root_preserving_joint_seed(np,original,sdk,groups)
        self.assertEqual(result['joints'][:8],sdk['joints'][:8]);self.assertEqual(result['joints'][8:],original['joints'][8:])
        self.assertEqual(result['base'],original['base']);self.assertEqual(result['offset'],original['offset']);self.assertEqual(audit['nonallowed_joint_error'],0.)
        self.assertFalse(audit['discarded_root_motion_applied']);self.assertEqual(audit['sdk_seed_call_count'],1)
        C=transform([1,2,3],1.3,[0,0,0]);root=lambda state:np.asarray(state['base'])@np.linalg.inv(C)@np.asarray(state['offset'])
        np.testing.assert_array_equal(root(result),root(original));self.assertGreater(np.max(np.abs(root(sdk)-root(original))),1.)
        self.assertEqual(original['joints'],np.tile([0.,0.,0.,1.],4).tolist())

    def test_r10_joint_seed_rejects_nonfinite_length_or_invalid_slice_before_apply(self):
        original=dict(joints=[0.,0.,0.,1.]*2,offset=np.eye(4).tolist(),base=np.eye(4).tolist());groups=[dict(name='spine1',start=0,count=4)]
        for bad in ('nonfinite','length','nonunit','root_nonfinite','slice','overlap'):
            sdk=dict(joints=list(original['joints']),offset=np.eye(4).tolist(),base=np.eye(4).tolist());allowed=groups
            if bad=='nonfinite':sdk['joints'][-1]=float('nan')
            elif bad=='length':sdk['joints'].pop()
            elif bad=='nonunit':sdk['joints'][3]=2.
            elif bad=='root_nonfinite':sdk['offset'][0][3]=float('nan')
            elif bad=='slice':allowed=[dict(name='spine1',start=2,count=4)]
            else:allowed=groups+groups
            with self.subTest(bad=bad),self.assertRaises(ValueError):root_preserving_joint_seed(np,original,sdk,allowed)

    def test_human_camera_uses_measured_frontal_proxy_and_head_height_without_scalar_getter(self):
        class Human:
            base_pos=np.asarray([1.,.2,-3.])
            @property
            def base_rot(self):raise AssertionError('Scalar root angle is not anatomical yaw')
        w=FamilyLivingroomWorld.__new__(FamilyLivingroomWorld);w.np=np;w.actor=lambda uid:Human()
        body=dict(forward_world=[0.,0.,1.],pelvis_world=[1.,1.,-3.],neck_world=[1.,1.6,-3.])
        with patch('household_state_bench.native_family_pose._named_links',return_value={'head':12}),patch('household_state_bench.native_family_pose._link_position',return_value=np.asarray([1.,1.7,-3.])),patch('household_state_bench.native_family_livingroom_putdown.body_forward_measurement',return_value=body):
            packet=w.actor_packet(1)
        self.assertEqual(packet['forward'],[0.,0.,1.]);self.assertAlmostEqual(packet['body_height'],1.68)
        self.assertFalse(packet['current_geometry_provenance']['pose_or_clock_modified'])

    def test_world_y_facing_composes_full_nontrivial_sdk_mapping_and_fixed_anchor(self):
        B=transform([0,1,0],.8,[1.,.2,-2.]);C=transform([1,2,3],1.4,[0,0,0]);O=transform([1,1,.2],.3,[.1,.8,.2])
        state=dict(joints=[0,0,0,1],base=B.tolist(),offset=O.tolist());forward=np.asarray([.8,0.,.6]);target=np.asarray([-.5,0.,.7]);target/=np.linalg.norm(target)
        delta=facing_delta(forward,target);changed=yaw_about_fixed_base(np,state,delta);newB=np.asarray(changed['base']);Y=transform([0,1,0],delta,[0,0,0])
        np.testing.assert_allclose(Y[:3,:3]@forward,target,atol=1e-12)
        pivot=np.eye(4);pivot[:3,3]=B[:3,3];expected=pivot@Y@np.linalg.inv(pivot)@(B@np.linalg.inv(C)@O)
        np.testing.assert_allclose(newB@np.linalg.inv(C)@O,expected,atol=1e-12)
        np.testing.assert_array_equal(newB[:3,3],B[:3,3]);self.assertEqual(changed['offset'],state['offset']);self.assertEqual(state['base'],B.tolist())
        for v in ([0,0,0],[float('nan'),0,1]):
            with self.assertRaises(ValueError):facing_delta(v,target)

    def test_current_endpoint_rejects_nonrigid_nonfinite_bad_reach_or_missing_bend(self):
        target=np.eye(4);target[:3,3]=[.2,.4,-.3]
        self.assertTrue(endpoint_measurement(np,target,target,.15,.01)['accepted'])
        for kind in ('reach','rotation','bend','nan','scale'):
            actual=target.copy();lean=.15
            if kind=='reach':actual[0,3]+=.009
            elif kind=='rotation':actual[:3,:3]=transform([0,1,0],math.radians(3),[0,0,0])[:3,:3]
            elif kind=='bend':lean=.04
            elif kind=='nan':actual[0,0]=float('nan')
            elif kind=='scale':actual[0,0]=2.
            if kind in ('nan','scale'):
                with self.assertRaises((ValueError,RuntimeError)):endpoint_measurement(np,actual,target,lean,0.)
            else:self.assertFalse(endpoint_measurement(np,actual,target,lean,0.)['accepted'])

    def motion_fixture(self):
        motion=HumanHeldTablePutdown.__new__(HumanHeldTablePutdown);clock=[0.];rows=[]
        obj=NS(object_id=42,transformation=np.eye(4));gm=NS(is_grasped=True,snap_idx=42)
        human=NS(base_pos=np.zeros(3));motion.w=NS(np=np,sim=NS(get_world_time=lambda:clock[0]),items={'item':obj},grasp=lambda uid:gm,tick=0)
        motion.human=human;motion.key='item';motion.native_id=42;motion.names={};motion.anchor=np.zeros(3);motion.target=np.eye(4);motion.target[0,3]=1.
        motion.start=motion.face=motion.bend=dict(joints=[0,0,0,1],offset=np.eye(4).tolist(),base=np.eye(4).tolist())
        motion.stage='FACE_TABLE';motion.started=motion.stage_started=0.;motion.released=False;motion.lower_started=motion.lower_finished=None
        motion.floor_geometry={};motion.face_lean=0.;motion.last_actual={};motion._verify_previous=lambda:None;motion._verify_feet=lambda *a,**kw:None
        motion._interpolate=lambda *a:motion.face;motion._apply=lambda state:None;motion._row=lambda stage,**kw:rows.append(dict(stage=stage,**kw))
        motion.follow_held=lambda:setattr(obj,'transformation',motion.target.copy());motion._plan_lower=lambda:None
        return motion,clock,obj,gm,rows

    def test_actual_phase_order_native_release_then_empty_retract_and_current_endpoint_recheck(self):
        motion,clock,obj,gm,rows=self.motion_fixture();body=dict(forward_world=[1.,0.,0.],torso_up_world=[math.sin(.15),math.cos(.15),0.])
        with patch('household_state_bench.native_family_livingroom.native_pose_snapshot',return_value={}),patch('household_state_bench.native_family_livingroom_putdown.body_forward_measurement',return_value=body),patch('household_state_bench.native_family_pose._feet_geometry',return_value=[]):
            clock[0]=.399;self.assertEqual(motion.advance(),'PENDING');self.assertEqual(motion.stage,'FACE_TABLE')
            clock[0]=.4;self.assertEqual(motion.advance(),'PENDING');self.assertEqual(motion.stage,'HELD_BEND_LOWER')
            clock[0]=.99;self.assertEqual(motion.advance(),'PENDING');self.assertTrue(gm.is_grasped)
            clock[0]=1.;self.assertEqual(motion.advance(),'RELEASE_AND_CHECK_SUPPORT');self.assertTrue(gm.is_grasped)
            with self.assertRaises(RuntimeError):motion.begin_empty_retract()
            gm.is_grasped=False;gm.snap_idx=None;motion.begin_empty_retract();clock[0]=1.39;self.assertEqual(motion.advance(),'PENDING')
            clock[0]=1.4;self.assertEqual(motion.advance(),'DONE');self.assertFalse(gm.is_grasped)
            self.assertTrue(any(r['stage']=='ACTUAL_PRE_RELEASE_ENDPOINT_GATE' and r['endpoint_metrics']['accepted'] for r in rows))
            obj.transformation[0,0]=float('nan')
            with self.assertRaises(ValueError):motion.advance()
            obj.transformation=motion.released_transform.copy();obj.object_id=43
            with self.assertRaisesRegex(RuntimeError,'changed ID'):motion.advance()
        failed,clock,obj,gm,rows=self.motion_fixture();failed.stage='HELD_BEND_LOWER';failed.stage_started=.4;clock[0]=1.
        failed.follow_held=lambda:setattr(obj,'transformation',failed.target+np.diag([0,0,0,0]))
        badbody=dict(body,torso_up_world=[0.,1.,0.])
        with patch('household_state_bench.native_family_livingroom.native_pose_snapshot',return_value={}),patch('household_state_bench.native_family_livingroom_putdown.body_forward_measurement',return_value=badbody),patch('household_state_bench.native_family_pose._feet_geometry',return_value=[]):
            with self.assertRaisesRegex(RuntimeError,'Actual held release endpoint'):failed.advance()
        self.assertTrue(gm.is_grasped);self.assertFalse(rows[-1]['endpoint_metrics']['accepted'])

    def test_same_id_rigid_attachment_and_paused_restore_require_actual_readback(self):
        motion=HumanHeldTablePutdown.__new__(HumanHeldTablePutdown);obj=NS(object_id=42,transformation=np.eye(4));gm=NS(is_grasped=True,snap_idx=42)
        ee=transform([0,1,0],.6,[.2,.8,.1]);motion.attachment=transform([1,0,0],.3,[.1,-.05,0.]);motion.native_id=42;motion.key='item'
        motion.human=NS(ee_transform=lambda hand:ee);motion.w=NS(np=np,items={'item':obj},grasp=lambda uid:gm,mn=NS(Matrix4=lambda *cols:np.column_stack(cols),Vector4=lambda *vals:np.asarray(vals)))
        motion.follow_held();np.testing.assert_allclose(obj.transformation,ee@motion.attachment)
        gm.snap_idx=43
        with self.assertRaisesRegex(RuntimeError,'same-ID'):motion.follow_held()
        self.assertEqual(obj.object_id,42)
        rows=[];human=NS(sim_obj=NS(object_id=77,joint_positions=np.asarray([0.,0.,0.,1.]),get_link_ids=lambda:[0],get_link_num_joint_pos=lambda _:4,
            get_link_joint_pos_offset=lambda _:0,get_link_name=lambda _:'left_wrist'),offset_transform=np.eye(4),base_transformation=np.eye(4))
        motion.human=human;motion.w.walk=NS();motion._row=lambda stage,**fields:rows.append(dict(stage=stage,**fields))
        baseline=native_pose_snapshot(human);saved=dict(obj_transform_offset=np.eye(4),obj_transform_base=np.eye(4),joint_pose=[0,0,0,1],prev_orientation=[1,0,0])
        def apply(state):
            human.sim_obj.joint_positions=np.asarray(state['joints']);human.offset_transform=np.asarray(state['offset']);human.base_transformation=np.asarray(state['base'])
        motion._apply=apply;human.base_transformation[0,3]=.1;motion._restore_planning(baseline,saved,'RESTORE')
        self.assertTrue(rows[-1]['accepted']);self.assertEqual(rows[-1]['actual_restored']['native_actor_id'],77)
        motion._apply=lambda state:None;human.base_transformation[0,3]=.1
        with self.assertRaisesRegex(RuntimeError,'actual pose/controller restoration'):motion._restore_planning(baseline,saved,'FAILED_RESTORE')
        self.assertFalse(rows[-1]['accepted'])

    def test_actual_foot_envelope_rejects_penetration_nonfinite_and_unplanned_lift(self):
        motion=HumanHeldTablePutdown.__new__(HumanHeldTablePutdown);motion.floor_y=0.;motion._row=lambda *args,**fields:None
        def feet(y):return [dict(link=side+'_foot',min_world=[0.,y,0.]) for side in ('left','right')]
        motion.feet_start=feet(.01);motion.feet_face=feet(.01);motion.feet_bend=feet(.02)
        motion.face_path_foot_bounds=face_path_foot_envelope([feet(.01)]*9)
        motion._verify_feet(feet(.015));motion._verify_feet(feet(.01),face=True)
        for y in (-.006,.061,float('nan')):
            with self.assertRaises(RuntimeError):motion._verify_feet(feet(y))

    def test_controller_releases_and_captures_before_retract_but_ack_waits_for_retraction(self):
        ref=LivingroomReference.__new__(LivingroomReference);clock=[1.];trace=[];gm=NS(is_grasped=True,snap_idx=42)
        ref.w=NS(tick=10,np=np,items={'item':NS(object_id=42)},sim=NS(get_world_time=lambda:clock[0]),grasp=lambda uid:gm,supported=lambda *a:True)
        ref.probe_mode=False;ref.event=lambda name,**fields:trace.append(name);ref.capture=lambda *a,**kw:trace.append('current_release_capture')
        ref.desnap=lambda uid,key:(setattr(gm,'is_grasped',False),setattr(gm,'snap_idx',None));ref.release_transport=lambda *a:trace.append('pure_release_ACK')
        signals=iter(['RELEASE_AND_CHECK_SUPPORT','DONE']);motion=NS(advance=lambda:next(signals),started=0.,lower_started=.4,lower_finished=1.,stage_started=None)
        motion.begin_empty_retract=lambda:(setattr(motion,'stage_started',clock[0]),trace.append('begin_empty_retract'))
        job=dict(key='item',phase='human_table_putdown',held=True,origin_cleared=True,human_table_motion=motion)
        self.assertFalse(ref.advance_transport(1,job));self.assertFalse(job['held']);self.assertFalse(gm.is_grasped)
        self.assertLess(trace.index('current_release_capture'),trace.index('begin_empty_retract'));self.assertNotIn('pure_release_ACK',trace)
        clock[0]=1.4;self.assertTrue(ref.advance_transport(1,job));self.assertEqual(trace[-1],'pure_release_ACK')
        self.assertAlmostEqual(job['measured_retract_seconds'],.4);self.assertAlmostEqual(job['measured_face_seconds'],.4)

    def test_source_single_seed_solver_and_native39_no_sdk_import_at_module_load(self):
        path=Path(__file__).resolve().parents[1]/'src/household_state_bench/native_family_livingroom_putdown.py';tree=ast.parse(path.read_text(encoding='utf-8'),feature_version=(3,9))
        plan=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='_plan_lower')
        calls=[n.func.attr if isinstance(n.func,ast.Attribute) else n.func.id if isinstance(n.func,ast.Name) else '' for n in ast.walk(plan) if isinstance(n,ast.Call)]
        self.assertEqual(calls.count('calculate_reach_pose'),1);self.assertEqual(calls.count('solve_held_rigid_fk'),1);self.assertNotIn('_solve_fk',calls)
        self.assertNotIn('base_rot',ast.unparse(next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='_plan_face')))
        self.assertFalse(any(isinstance(n,(ast.Import,ast.ImportFrom)) and any(x.name.split('.')[0] in ('habitat_sim','habitat','magnum') for x in n.names) for n in tree.body))


if __name__=='__main__':unittest.main()
