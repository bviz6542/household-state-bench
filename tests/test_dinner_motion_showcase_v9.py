"""Operator wash-material diagnostic contracts, not native geometry proof."""
import ast
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest

from household_state_bench import dinner_motion_showcase_v9 as showcase


class WashMaterialsDiagnosticTests(unittest.TestCase):
    def test_diagnostic_is_opt_in_and_existing_stage_defaults_are_unchanged(self):
        old=('pickup_place','wash','chop','stir','portion')
        self.assertEqual(showcase.motion_stages('all'),old)
        self.assertEqual(showcase.motion_stages('preparation'),old[:-1])
        self.assertEqual(showcase.motion_stages('wash'),('wash',))
        self.assertEqual(showcase.motion_stages('wash_materials'),('wash_materials',))
        self.assertEqual(showcase.motion_stages('wash_approach_calibration'),('wash_approach_calibration',))
        self.assertEqual(showcase.WASH_MATERIAL_IDS,('tomato_a','tomato_b','potato','carrot','onion'))
        with self.assertRaises(ValueError):showcase.motion_stages('wash_future_food')

    def test_geometry_matches_full_size_formula_and_shallow_sink_target(self):
        for material in showcase.WASH_MATERIAL_IDS:
            small=showcase.wash_material_config(material,.04,(-1.,.9,2.))
            normal=showcase.wash_material_config(material,.14,(-1.,.9,2.))
            wide=showcase.wash_material_config(material,.30,(-1.,.9,2.))
            self.assertEqual(small['hand_separation_m'],.075)
            self.assertAlmostEqual(normal['hand_separation_m'],.133)
            self.assertEqual(wide['hand_separation_m'],.15)
            self.assertAlmostEqual(wide['target_world'][1],.88)
            self.assertNotEqual(normal['hand_separation_m'],.12)
        with self.assertRaises(ValueError):showcase.wash_material_config('potato',float('nan'),(0.,.9,0.))
        shifted=showcase.wash_material_config('potato',.14,(-1.,.9,2.),front_offset_world_x_m=.05)
        self.assertAlmostEqual(shifted['target_world'][0],-.95)
        self.assertAlmostEqual(shifted['target_world'][1],.88)
        self.assertAlmostEqual(shifted['hand_separation_m'],.133)

    def test_yaw_drift_is_measured_then_reanchored_to_actual_navmesh(self):
        class NativeYawActor:
            def __init__(self):self.base_pos=(1.,.18,2.);self.yaw=0.;self.updates=0
            @property
            def base_rot(self):return self.yaw
            @base_rot.setter
            def base_rot(self,value):
                self.yaw=value;self.base_pos=(self.base_pos[0]+.063,self.base_pos[1],self.base_pos[2]+.15)
            def update(self):self.updates+=1
        actor=NativeYawActor();pathfinder=SimpleNamespace(snap_point=lambda p:p)
        result=showcase._anchor_showcase_setup(actor,pathfinder,(1.,.18,2.),(0.,.88,2.),tuple)
        self.assertEqual(actor.base_pos,(1.,.18,2.));self.assertEqual(actor.updates,1)
        self.assertAlmostEqual(result['base_after_yaw_before_anchor_world'][0],1.063)
        self.assertTrue(result['actual_navmesh_setup_valid']);self.assertTrue(result['yaw_then_ground_anchor'])
        self.assertEqual(result['planned_to_actual_distance_m'],0.)
        self.assertFalse(showcase.navmesh_setup_receipt((0.,0.,0.),(.0021,0.,0.),(.0021,0.,0.))['actual_navmesh_setup_valid'])
        self.assertFalse(showcase.navmesh_setup_receipt((0.,0.,0.),(0.,0.,0.),(.0021,0.,0.))['actual_navmesh_setup_valid'])

    def calibration_fixture(self,offset,material,valid=True):
        return dict(condition_front_offset_world_x_m=offset,material_id=material,status='RENDERED_REQUIRES_VISUAL_REVIEW',
            work_phase_sample_count=11,valid_work_sample_count=11 if valid else 0,all_work_samples_valid=valid,
            work_phase_native_span_seconds=1.,setup_navmesh=dict(actual_navmesh_setup_valid=True),
            actual_gm_empty_after_cleanup=True,actual_pose_restore_max_error=1e-7,actual_food_restore_max_error=0.,
            actual_before_factory=dict(human_base_position=[1.,.18,2.],human_base_yaw=0.),geometry=dict(target_world=[0.,.88,0.]))

    def test_calibration_requires_all_five_all11valid_and_selects_smallest_qualified_offset(self):
        fixtures=[self.calibration_fixture(offset,material,valid=offset>0)for offset in showcase.WASH_APPROACH_OFFSETS for material in showcase.WASH_MATERIAL_IDS]
        result=showcase.wash_approach_calibration_proposal(fixtures)
        self.assertEqual(len(result['conditions']),3);self.assertEqual(result['chosen_front_offset_world_x_m'],.05)
        self.assertEqual(result['conditions'][1]['qualified_fixture_count'],5)
        self.assertEqual(set(result['selected_material_stances']),set(showcase.WASH_MATERIAL_IDS))
        self.assertFalse(result['native_ready']);self.assertFalse(result['full_task_success']);self.assertEqual(result['task_trials'],0)
        fixtures[7]['valid_work_sample_count']=10
        self.assertEqual(showcase.wash_approach_calibration_proposal(fixtures)['chosen_front_offset_world_x_m'],.1)
        fixtures[12]['setup_navmesh']['actual_navmesh_setup_valid']=False
        self.assertIsNone(showcase.wash_approach_calibration_proposal(fixtures)['chosen_front_offset_world_x_m'])

    def test_duplicate_material_or_short_span_cannot_qualify_a_condition(self):
        fixtures=[self.calibration_fixture(0.,material)for material in showcase.WASH_MATERIAL_IDS]
        fixtures[-1]['material_id']='potato'
        self.assertIsNone(showcase.wash_approach_calibration_proposal(fixtures)['chosen_front_offset_world_x_m'])
        fixtures[-1]['material_id']='onion';fixtures[-1]['work_phase_native_span_seconds']=.9
        self.assertIsNone(showcase.wash_approach_calibration_proposal(fixtures)['chosen_front_offset_world_x_m'])

    def sample(self,valid=False,never_work=False):
        sim=SimpleNamespace(now=0.);sim.get_world_time=lambda:sim.now
        sim.step_physics=lambda dt:setattr(sim,'now',round(sim.now+dt,10))
        state=SimpleNamespace(phase='entry',apply_count=0)
        original=dict(natural_arm_pose_valid=valid,attachment_target_fit=valid,
            attachment_targets=[dict(side='left',actual_world=[1.,.8,2.],position_error_m=.021)],
            sides=[dict(side='left',elbow_world=[1.,.89,2.],wrist_world=[1.,.88,2.])])
        def apply(now):
            self.assertEqual(now,sim.get_world_time());state.apply_count+=1
            state.phase='work'if now>=.6 and not never_work else'entry'
        def audit():
            return dict(phase=state.phase,work_active=state.phase=='work',native_time_seconds=sim.now,
                work_motion_valid=bool(valid and state.phase=='work'),natural_arm_pose_valid=valid,
                elbows_and_wrists_above_counter_rim=False,
                actual_elbow_wrist_rim_clearance=[dict(side='left',part='wrist',clearance_m=-.02,clear=False)],
                natural_arms=deepcopy(original))
        motion=SimpleNamespace(apply=apply,audit=audit)
        captured=[];updates=[]
        audits=showcase._sample_wash_material(sim,motion,captured.append,lambda:updates.append(sim.now))
        return sim,state,audits,captured,updates

    def test_invalid_work_is_sampled_for_one_second_and_retains_full_original_audits(self):
        sim,state,audits,captured,updates=self.sample(valid=False)
        summary=showcase.wash_material_sample_summary(audits)
        self.assertEqual(summary['work_phase_sample_count'],11)
        self.assertAlmostEqual(summary['work_phase_native_span_seconds'],1.)
        self.assertEqual(summary['valid_work_sample_count'],0)
        self.assertFalse(summary['any_valid_work']);self.assertFalse(summary['all_work_samples_valid'])
        self.assertEqual(sim.now,1.6);self.assertEqual(len(updates),16)
        self.assertEqual(audits,captured)
        self.assertEqual(audits[-1]['natural_arms']['attachment_targets'][0]['position_error_m'],.021)
        self.assertEqual(audits[-1]['actual_elbow_wrist_rim_clearance'][0]['clearance_m'],-.02)
        self.assertEqual(state.apply_count,16)

    def test_never_entering_work_still_stops_after18_actual_steps(self):
        sim,state,audits,_,_=self.sample(never_work=True)
        summary=showcase.wash_material_sample_summary(audits)
        self.assertEqual(sim.now,1.8);self.assertEqual(state.apply_count,18)
        self.assertEqual(summary['sample_count'],19);self.assertEqual(summary['work_phase_sample_count'],0)
        self.assertFalse(summary['all_work_samples_valid'])
        self.assertIsNone(summary['work_phase_native_span_seconds'])

    def test_summary_separates_anatomy_attachments_rim_and_work_validity(self):
        _,_,audits,_,_=self.sample(valid=True)
        summary=showcase.wash_material_sample_summary(audits)
        self.assertEqual(summary['valid_work_sample_count'],11)
        self.assertEqual(summary['natural_arm_valid_work_sample_count'],11)
        self.assertEqual(summary['attachment_fit_work_sample_count'],11)
        self.assertEqual(summary['rim_clear_work_sample_count'],0)

    def test_source_remains3_9_parseable_and_diagnostic_has_no_return_or_work_credit(self):
        source=Path(showcase.__file__).read_text(encoding='utf-8');tree=ast.parse(source,feature_version=(3,9))
        branch=next(node for node in ast.walk(tree)if isinstance(node,ast.If)and ast.get_source_segment(source,node.test)=="kind in('wash_materials','wash_approach_calibration')")
        branch_source='\n'.join(ast.get_source_segment(source,node)for node in branch.body)
        self.assertIn("width=max(float(food.aabb.size()[0]),float(food.aabb.size()[2]))",branch_source)
        self.assertIn("hand_separation=config['hand_separation_m']",branch_source)
        self.assertIn("deepcopy(active.receipt)",branch_source)
        self.assertIn('gm.desnap(force=True)',branch_source)
        self.assertIn('_apply_state(human,fixture_pose)',branch_source)
        self.assertNotIn('begin_return(',branch_source)
        self.assertIn('workflow_work_credit=0',branch_source)


if __name__=='__main__':unittest.main()
