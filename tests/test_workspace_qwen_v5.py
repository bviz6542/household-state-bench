import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from household_state_bench.workspace_qwen_v5 import GRAMMAR, public_protocol, QwenWorkspaceV5World
from household_state_bench.workspace_natural_carry_v5 import NaturalCarryWorkspaceWorld

ROOT = Path(__file__).resolve().parents[1]


class WorkspaceQwenV5Boundaries(unittest.TestCase):
    def test_static_catalog_includes_dock_and_unchanged_V5_mission(self):
        protocol = public_protocol(ROOT)
        saved = json.loads((ROOT/NaturalCarryWorkspaceWorld.PROTOCOL).read_text(encoding='utf-8'))
        self.assertEqual(protocol['neutral_prompt'], saved['neutral_prompt'])
        self.assertEqual(len(GRAMMAR), 6)
        self.assertIn('MOVE usb_dock new_desk', GRAMMAR)
        self.assertEqual(protocol['complete_static_grammar'], list(GRAMMAR))

    def test_motion_and_human_scheduler_are_inherited(self):
        for method in ('advance_job', 'after_interval', 'schedule', 'plan_low_carry',
                       'make_pose', '_run_intervals', 'runtime_terminal'):
            self.assertIs(getattr(QwenWorkspaceV5World,method), getattr(NaturalCarryWorkspaceWorld,method))

    def fake(self, decisions=()):
        world = QwenWorkspaceV5World.__new__(QwenWorkspaceV5World)
        world.jobs = {};world.robot_pending = None;world.decisions = list(decisions)
        world.max_decisions = 64;world.wait_intervals = 10;world.tick = 4
        return world

    def test_cap_is_literal_no_generation(self):
        world = self.fake([{}]*64)
        world._schedule_robot()
        self.assertEqual(world.robot_pending['action'], 'LITERAL_PASSIVE_WAIT_AFTER_CAP')
        self.assertEqual(world.robot_pending['remaining'],10)
        self.assertEqual(len(world.decisions),64)

    def test_active_transport_blocks_new_policy_query(self):
        world = self.fake();world.jobs={0:dict(type='transport')}
        world._schedule_robot()
        self.assertIsNone(world.robot_pending)
        self.assertEqual(world.decisions,[])

    def test_main_binding_rejects_dirty_or_wrong_head(self):
        spec = importlib.util.spec_from_file_location('workspace_v5_worker',ROOT/'scripts/run_workspace_qwen_v5.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        good='a'*40
        with patch.object(module.subprocess,'check_output',side_effect=[good,good,' M source.py']):
            with self.assertRaisesRegex(ValueError,'dirty'):module.check_main(ROOT,good)
        with patch.object(module.subprocess,'check_output',return_value='b'*40):
            with self.assertRaisesRegex(ValueError,'synchronized'):module.check_main(ROOT,good)
        with patch.object(module.subprocess,'check_output',side_effect=[good,good,'']):
            module.check_main(ROOT,good)

    def test_reservation_requires_our_actual_native_pid(self):
        spec=importlib.util.spec_from_file_location('workspace_v5_worker2',ROOT/'scripts/run_workspace_qwen_v5.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        plan=dict(seed=123,main_commit='a'*40)
        row=dict(seed=123,main_commit='a'*40,task='workspace',parent_pid=module.os.getppid(),
            native_pid=module.os.getpid()+1,group_plan_sha256='b'*64)
        with patch.object(module.Path,'exists',return_value=True),patch.object(module.Path,'read_text',return_value=json.dumps(row)):
            with self.assertRaisesRegex(RuntimeError,'binding differs'):module.seed_binding(plan)
        row['native_pid']=module.os.getpid()
        with patch.object(module.Path,'exists',return_value=True),patch.object(module.Path,'read_text',return_value=json.dumps(row)),patch.object(module,'sha',return_value='c'*64):
            self.assertEqual(module.seed_binding(plan)['native_pid'],module.os.getpid())
        # Parent's fresh file can become visible before its JSON is complete.
        with patch.object(module.Path,'exists',return_value=True),patch.object(module.Path,'read_text',side_effect=['{',json.dumps(row)]),patch.object(module,'sha',return_value='c'*64),patch.object(module.time,'sleep') as pause:
            self.assertEqual(module.seed_binding(plan)['native_pid'],module.os.getpid())
            pause.assert_called_once_with(.02)

    def sampled(self, reply):
        world=self.fake();world.sim=SimpleNamespace(get_world_time=lambda:2.)
        world.frames=3;world.events=[];world.out=Path('/unused')
        world.flow=SimpleNamespace(claims={})
        world.robot_feedback=[{'action':'WAIT','outcome':str(i)} for i in range(12)]
        world.policy_requests=0
        world.capture_now=lambda:{};world._operator_heartbeat=lambda _:None
        world.write=lambda *args:None
        world.robot_client=SimpleNamespace(choose=lambda directory,feedback,protocol:self.choose(world,reply,feedback))
        return world

    def choose(self,world,reply,feedback):
        self.assertEqual(feedback,world.robot_feedback[-8:])
        return reply

    def test_dock_dispatches_literal_command_without_oracle_candidate_list(self):
        world=self.sampled(dict(valid=True,action='MOVE usb_dock new_desk',raw_text='MOVE usb_dock new_desk'))
        world.start_transport=lambda uid,key:world.jobs.update({uid:dict(key=key)})
        with patch('household_state_bench.workspace_qwen_v5.export_input',return_value=({'model_images':[]},{})):
            world._schedule_robot()
        self.assertEqual(world.jobs[0]['key'],'usb_dock')
        self.assertEqual(world.jobs[0]['public_action'],'MOVE usb_dock new_desk')
        self.assertEqual(world.policy_requests,1)

    def test_invalid_output_is_not_repaired_or_substituted(self):
        world=self.sampled(dict(valid=False,action=None,raw_text='I should WAIT now'))
        with patch('household_state_bench.workspace_qwen_v5.export_input',return_value=({'model_images':[]},{})):
            world._schedule_robot()
        self.assertEqual(world.robot_pending['outcome'],'INVALID_OUTPUT')
        self.assertEqual(world.robot_pending['action'],'I should WAIT now')
        self.assertEqual(world.robot_pending['remaining'],10)
        self.assertEqual(len(world.decisions),1)

    def test_unknown_native_fault_is_not_policy_rejection(self):
        world=self.sampled(dict(valid=True,action='MOVE mouse new_desk',raw_text='MOVE mouse new_desk'))
        def broken(*args):raise RuntimeError('SDK geometry fault')
        world.start_transport=broken
        with patch('household_state_bench.workspace_qwen_v5.export_input',return_value=({'model_images':[]},{})):
            with self.assertRaisesRegex(RuntimeError,'SDK geometry fault'):world._schedule_robot()
        self.assertIsNone(world.robot_pending)

    def test_known_current_precondition_becomes_actual_wait_feedback(self):
        world=self.sampled(dict(valid=True,action='MOVE laptop new_desk',raw_text='MOVE laptop new_desk'))
        def unavailable(*args):raise ValueError('Transport precondition not met')
        world.start_transport=unavailable
        with patch('household_state_bench.workspace_qwen_v5.export_input',return_value=({'model_images':[]},{})):
            world._schedule_robot()
        self.assertEqual(world.robot_pending['outcome'],'REJECTED_PRECONDITION')
        self.assertEqual(world.robot_pending['remaining'],10)


if __name__=='__main__':unittest.main()
