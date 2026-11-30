"""Focused regressions for the new benchmark's information and scoring contract."""
from copy import deepcopy
from contextlib import contextmanager
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from state_benchmark_contract import complete, complementary_gt, reference_choice, transport_lower_bound
from state_observation_image import factual_state, factual_caption_lines

ROOT = Path(__file__).resolve().parents[1]


def fixture():
    task = dict(objects=[dict(id="cup", name_en="cup"), dict(id="plate", name_en="plate"),
                         dict(id="bin", name_en="open bin")], containers=[dict(id="bin")],
                goals=[dict(id="a",relation="inside",object_id="cup",target_id="bin"),
                       dict(id="b",relation="inside",object_id="plate",target_id="bin"),
                       dict(id="c",relation="on",object_id="bin",target_id="table"),
                       dict(id="d",relation="contents_exact",object_id="bin",target_id="bin",member_ids=["cup","plate"])],
                human_plan=[dict(action="PACK cup bin")])
    state = dict(t=0, objects=[dict(id=k, position=[0,0,0], support_ids=["counter"],
                held_by=None, container_id=None) for k in ("cup","plate","bin")],
                agents=[dict(uid=i,base_position=[0,0,0],held_object_id=None) for i in (0,1)],
                containers=[dict(id="bin",contents=[],support_ids=["counter"])],
                goal_flags=[False]*4, claims_for_audit_only={})
    options=["PACK cup bin","PACK plate bin","MOVE bin table","MOVE cup counter","WAIT","FINISH"]
    return task,state,options


class ContractTests(unittest.TestCase):
    def test_multiple_complementary_choices(self):
        task,state,options=fixture()
        self.assertEqual(complementary_gt(task,state,options)["complementary_actions"],
                         ["MOVE bin table","PACK cup bin","PACK plate bin"])

    def test_no_hidden_future_assignment(self):
        task,state,options=fixture()
        before=complementary_gt(task,state,options)
        task["human_plan"]=[dict(action="PACK plate bin")]
        self.assertEqual(before,complementary_gt(task,state,options))

    def test_current_claim_prevents_interference(self):
        task,state,options=fixture()
        state["claims_for_audit_only"]={"1":["cup"]}
        self.assertEqual(complementary_gt(task,state,options)["complementary_actions"],
                         ["MOVE bin table","PACK plate bin"])

    def test_busy_carrier_blocks_pack_and_move(self):
        task,state,options=fixture()
        state["claims_for_audit_only"]={"1":["bin","cup"]}
        state["objects"][2]["held_by"]=1
        self.assertEqual(complementary_gt(task,state,options)["complementary_actions"],[])

    def test_stationary_shared_bin_allows_complementary_packing(self):
        task,state,options=fixture()
        state["claims_for_audit_only"]={"1":["bin","cup"]}
        self.assertEqual(complementary_gt(task,state,options)["complementary_actions"],["PACK plate bin"])

    def test_gripper_recovery_keeps_held_goal_action(self):
        task,state,options=fixture()
        state["agents"][0]["held_object_id"]="cup"
        state["objects"][0]["held_by"]=0
        self.assertEqual(complementary_gt(task,state,options)["complementary_actions"],["PACK cup bin"])

    def test_finish_requires_all_relations_and_release(self):
        task,state,options=fixture()
        state["goal_flags"]=[True]*4
        self.assertTrue(complete(state))
        self.assertEqual(complementary_gt(task,state,options)["complementary_actions"],["FINISH"])
        state["agents"][0]["held_object_id"]="cup"
        self.assertFalse(complete(state))
        state["agents"][0]["held_object_id"]=None
        state["goal_flags"][-1]=False
        self.assertFalse(complete(state))

    def test_move_before_packing_not_disallowed(self):
        task,state,options=fixture()
        self.assertIn("MOVE bin table",complementary_gt(task,state,options)["complementary_actions"])

    def test_unit_transfer_bound_does_not_double_count_exact_contents(self):
        task,state,_=fixture()
        self.assertEqual(transport_lower_bound(task,state)["lower_bound"],3)

    def test_caption_ignores_goals_and_future_actions(self):
        task,state,_=fixture()
        before=(factual_state(state,task),factual_caption_lines(state,task))
        state["goals"]="SECRET_ORACLE"
        state["goal_flags"]=[True]*4
        task["human_plan"]=["SECRET_FUTURE"]
        task["goals"]=["SECRET_ANSWER"]
        self.assertEqual(before,(factual_state(state,task),factual_caption_lines(state,task)))

    def test_five_public_contracts(self):
        source=ROOT/"scenarios/household-state"
        tasks=json.loads((source/"manifest.json").read_text())["scenarios"]
        public=json.loads((source/"public.json").read_text())["scenarios"]
        self.assertEqual(len(tasks),5)
        self.assertEqual(len(public),5)
        for task,pub in zip(tasks,public):
            self.assertEqual(len(task["objects"]),12)
            self.assertEqual(len(task["goals"]),15)
            self.assertEqual(len(task["human_plan"]),4)
            self.assertEqual(len(set(pub["options"])),len(pub["options"]))
            self.assertNotIn("human_plan",pub)
            self.assertNotIn("complementary_gt",pub)

    def test_inference_failure_preserves_native_finish_without_fake_action(self):
        import run_household_state as runner
        from probe_household_state_qwen import InferenceUnavailable
        task,state,options=fixture()
        task.update(episode_id="test",seed=1)
        calls=[]
        @contextmanager
        def fake_worker(*args,**kwargs):
            def rpc(message=None):
                if message is None:
                    return dict(state=state,done=False)
                calls.append(message)
                self.assertEqual(message["cmd"],"finish")
                return dict(result=dict(initial=state,final=state,trace=[state],
                    stop_reason=message["reason"],actions=[],human_events=[]),bird_frame_count=1)
            yield rpc
        def fake_observation(folder,*args):
            rd=folder/"round-01";rd.mkdir()
            obs=dict(goal="Goal",options=options,frames=[],previous=[])
            runner.save(rd/"observation.json",obs)
            return rd,obs,[],[0]
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)
            with patch.object(runner,"worker",fake_worker),patch.object(runner,"source_hashes",return_value={}),\
                 patch.object(runner,"make_observation",fake_observation),\
                 patch.object(runner,"infer",side_effect=InferenceUnavailable([dict(server="test",status="request_failed")])):
                runner.rollout(folder,task,dict(goal="Goal",options=options),"test","qwen",0,models=[])
            result=json.loads((folder/"native-result.json").read_text())
            self.assertEqual(result["disposition"],"infrastructure_error")
            self.assertEqual(result["decisions"],[])
            self.assertEqual(calls,[dict(cmd="finish",reason="inference_infrastructure_error")])
            self.assertTrue((folder/"unexecuted/round-01/observation.json").is_file())
            self.assertTrue((folder/"native-physics.json.gz").is_file())


if __name__=="__main__":
    unittest.main()
