"""New evaluation boundaries only; no repeat of the completed motion tests."""
import importlib.util
import json
from pathlib import Path
import types
import unittest
import uuid
from unittest.mock import patch

from household_state_bench.family_livingroom_qwen_evaluation import (
    EvaluationMixin, RecordedLivingroomQwen, PASSIVE_ACTION, evaluation_protocol, validate_limits)
from household_state_bench.family_livingroom_inputs import load_protocol, export_input
from household_state_bench.family_qwen_policy import IMAGE_TOKEN

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('family_qwen_worker', ROOT/'scripts/run_family_livingroom_qwen.py')
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)


class Sim:
    clock = 0.0
    def get_world_time(self):
        return self.clock
    def step_physics(self, dt):
        self.clock += dt


class World:
    def __init__(self):
        self.sim, self.tick, self.dt, self.data = Sim(), 0, .1, {}
    def write(self, name, value):
        self.data[name] = value


class Base:
    def __init__(self, world, policy, seconds):
        self.w, self.max_seconds, self.native_start = world, seconds, 0.
        self.jobs, self.decisions, self.robot_feedback, self.frame_records = {}, [], [], []
        self.model_requests, self.error, self.terminal_native = 0, None, None
        self._last_captured_tick = -1
        self.flow = types.SimpleNamespace(current_progress=lambda: {'complete':self.w.sim.clock >= .2})
    def _robot_choice(self):
        self.model_requests += 1
        self.decisions.append({'reply':{'wall_seconds':.2}})
        self.jobs[0] = dict(kind='Wait', key='', remaining=10, start_tick=self.w.tick,
            start_native_time=self.w.sim.clock, public_action='WAIT',
            wait_outcome='WAIT_COMPLETED', wait_success=True, wait_detail='real model WAIT')
    def feedback(self, action, outcome, success, start, detail):
        self.robot_feedback.append({'action':action,'outcome':outcome,'start':start})
    def schedule(self):
        if 0 not in self.jobs:
            self._robot_choice()
    def event(self, *args, **kwargs):
        pass
    def capture(self, name=None, record=True):
        if record:
            self.frame_records.append(self.w.tick)
            self._last_captured_tick = self.w.tick
    def native_final(self):
        return {'native_hands_empty':True,'source_object_ids_preserved':True,
            'bags':{'one':{'floor_supported':True}},'exact_semantic_membership':{'one':True},
            'bag_pair_overlaps':[]}
    def require(self, value, message):
        if not value:
            raise RuntimeError(message)
    def write_result(self):
        self.w.write('result.json', {'error':self.error})


class Driver(EvaluationMixin, Base):
    pass


class EvaluationBoundaries(unittest.TestCase):
    def driver(self):
        return Driver(World(), 'private_priority_05', 1200.,
            types.SimpleNamespace(completed_generation_http_responses=0))

    def test_public_protocol_adds_only_frozen_limits_not_private_state_or_action_mask(self):
        original, public = load_protocol(), evaluation_protocol(64,1200.)
        self.assertEqual(public['complete_static_grammar'],original['complete_static_grammar'])
        self.assertEqual(len(public['complete_static_grammar']),33)
        self.assertTrue(public['neutral_prompt'].startswith(original['neutral_prompt']))
        self.assertIn('1200 native simulation seconds',public['neutral_prompt'])
        self.assertNotIn('private_priority_05',json.dumps(public))
        self.assertFalse(public['staging_contract']['static_action_mask'])

    def test_budget_and_private_condition_fail_before_opening_driver(self):
        for value in [0,63,128,True]:
            with self.assertRaises(ValueError):validate_limits(value,1200.,True)
        for value in [float('nan'),float('inf'),True,0,1501]:
            with self.assertRaises(ValueError):validate_limits(64,value,True)
        with self.assertRaises(ValueError):validate_limits(64,1200.,False)
        with self.assertRaises(ValueError):Driver(World(),'private_priority_01',1200.,object())

    def test_budget_tail_never_calls_model_or_adds_fake_model_feedback(self):
        driver=self.driver();driver.model_requests=64
        with patch.object(Base,'_robot_choice',side_effect=AssertionError('extra model query')):
            self.assertIsNone(driver._robot_choice())
        self.assertEqual(driver.jobs[0]['public_action'],PASSIVE_ACTION)
        self.assertEqual(driver.jobs[0]['remaining'],10)
        driver.w.tick=10
        driver.feedback(PASSIVE_ACTION,'WAIT_COMPLETED',True,0,'tail')
        self.assertEqual(driver.robot_feedback,[])
        self.assertEqual(len(driver.passive_tail_completed),1)
        self.assertFalse(driver.passive_tail_completed[0]['model_sample'])

    def test_success_uses_precleanup_current_native_and_every_control_tick(self):
        driver=self.driver();driver.run()
        self.assertTrue(driver.evaluation_goal_before_cleanup)
        self.assertEqual(driver.evaluation_stop_reason,'CURRENT_TERMINAL')
        self.assertEqual(driver.frame_records,list(range(driver.w.tick+1)))
        self.assertEqual(driver.robot_feedback[0]['action'],'WAIT')
        self.assertFalse(driver.w.data['evaluation_result.json']['completion_after_model_budget'])
        self.assertEqual(driver.w.data['evaluation_result.json']['classification'],'TASK_COMPLETE')

    def test_native_horizon_incomplete_is_not_a_motion_error(self):
        driver=self.driver();driver.max_seconds=.3
        driver.flow.current_progress=lambda:{'complete':False}
        driver.run()
        result=driver.w.data['evaluation_result.json']
        self.assertEqual(result['classification'],'TASK_INCOMPLETE')
        self.assertEqual(result['stop_reason'],'NATIVE_DEADLINE')
        self.assertIsNone(result['error'])
        self.assertFalse(result['success'])

    def test_primitive_failure_stays_unscored_not_policy_failure(self):
        driver=self.driver()
        driver.schedule=lambda:(_ for _ in ()).throw(RuntimeError('Human native reach unsupported'))
        with self.assertRaisesRegex(RuntimeError,'unsupported'):driver.run()
        result=driver.w.data['evaluation_result.json']
        self.assertEqual(result['classification'],'UNSCORED_RUNTIME_INTERRUPTION')
        self.assertFalse(result['success'])
        self.assertEqual(driver.w.tick,0)

    def test_timeout_remains_uncertain_inflight_and_cannot_retry(self):
        client=RecordedLivingroomQwen.__new__(RecordedLivingroomQwen)
        client.http_inflight=False;client.http_error=False;client.completed_generation_http_responses=0
        client.transport=lambda *args:(_ for _ in ()).throw(TimeoutError('socket timeout'))
        with self.assertRaises(TimeoutError):client.request('/v1/chat/completions',{})
        self.assertTrue(client.http_inflight);self.assertTrue(client.http_error)
        with self.assertRaisesRegex(RuntimeError,'No retry'):client.request('/v1/chat/completions',{})
        self.assertEqual(client.completed_generation_http_responses,0)

    def test_actual_mock_suffix_is_saved_without_repair_and_public_last8_only(self):
        from PIL import Image
        folder=ROOT/'build/family_livingroom_qwen_tests'/uuid.uuid4().hex/'sample'
        capture={'frames':{v:Image.new('RGB',(64,64))for v in ('bird','human','robot')},'projected_labels':[]}
        protocol=evaluation_protocol(64,1200.)
        export_input(folder,capture,{'tick':0,'native_time_seconds':0.,'private':'SECRET'},protocol)
        client=RecordedLivingroomQwen.__new__(RecordedLivingroomQwen)
        client.served_model='qwen3.8-27b';captured=[]
        def request(route,payload):
            captured.append(payload)
            server_spec=importlib.util.spec_from_file_location('family_frozen_server',ROOT/'scripts/serve_family_qwen.py')
            server=importlib.util.module_from_spec(server_spec);server_spec.loader.exec_module(server)
            messages,images=server.decode_messages(payload,client.served_model)
            self.assertEqual(len(images),3)
            self.assertEqual(len(messages[0]['content']),4)
            return {'model':client.served_model,'prompt_token_ids':[IMAGE_TOKEN,1,IMAGE_TOKEN,1,IMAGE_TOKEN],
                'choices':[{'message':{'content':'WAIT'},'token_ids':[68620,248046],'finish_reason':'stop'}]}
        client.request=request
        rows=[{'action':'WAIT','outcome':'WAIT_COMPLETED','success':True,
               'tick_start':i,'tick_end':i+1,'detail':'elapsed'}for i in range(10)]
        result=client.choose(folder,rows,protocol)
        payload=captured[0];text=payload['messages'][0]['content'][-1]['text']
        self.assertNotIn('SECRET',json.dumps(payload))
        self.assertNotIn('"tick_start": 0',text)
        self.assertIn('"tick_start": 2',text)
        self.assertEqual(payload['chat_template_kwargs'],{'enable_thinking':False})
        self.assertEqual(payload['max_tokens'],192)
        self.assertEqual(json.loads((folder/'suffix_receipt.json').read_text())['token_ids'],[68620,248046])
        self.assertEqual(result['raw_text'],'WAIT')

    def test_source_inventory_rejects_alias_and_parent_traversal(self):
        for path in ['/foreign.py','../escape.py','scripts/../escape.py','./a.py']:
            with self.assertRaises(ValueError):worker.source_map([{'path':path,'sha256':'a'*64}])
        with self.assertRaises(ValueError):worker.source_map([{'path':'a.py','sha256':'a'*64}]*2)

    def test_only_new_task_source_and_its_own_outputs_are_allowed(self):
        shared=ROOT/'build/family_livingroom_qwen_tests'/uuid.uuid4().hex
        repo=shared/'task_worktrees/family-dinner-qwen27b-v1'
        with patch.object(worker,'SHARED',shared):
            actual=worker.output_namespace(repo,repo/'outputs/family_latest_qwen27b_v1')
            self.assertEqual(actual[0],repo.resolve())
            for root,out in ((repo,shared/'outputs/family_livingroom_v3/new'),
                             (repo,shared/'task_worktrees/other/outputs/new'),
                             (shared,shared/'outputs/new')):
                with self.assertRaises(ValueError):worker.output_namespace(root,out)


if __name__=='__main__':unittest.main()
