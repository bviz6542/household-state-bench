"""Prospective input/budget boundaries. No simulator or actual model calls."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
import uuid

from household_state_bench.dinner_v9_qwen import (
    MISSION, CATALOG, REGIONS, PROTOCOL_ID as OLD_ID, protocol as select_protocol,
    DinnerV9ModelLoop, build_request, export_sample,
)
from household_state_bench.dinner_v11_protocol import PROTOCOL_ID, protocol, validate_args
from test_dinner_v9_qwen import packet


class DinnerV11ProtocolTests(unittest.TestCase):
    def folder(self):
        p=Path(__file__).parents[1]/'build/unit-fixtures/dinner-v11'/uuid.uuid4().hex
        p.mkdir(parents=True)
        return p

    def test_legacy_mission_and_budget_remain_exact(self):
        old=select_protocol()
        self.assertEqual(old['neutral_prompt'],MISSION)
        self.assertEqual(old['max_decisions'],64)
        self.assertEqual(old['public_protocol_version'],OLD_ID)
        new=protocol()
        self.assertEqual(new['max_decisions'],1024)
        self.assertEqual(new['max_native_seconds'],900.)
        self.assertEqual(tuple(new['static_action_catalog']),CATALOG)
        self.assertIn('at most1024',new['neutral_prompt'])
        self.assertNotIn('at most64',new['neutral_prompt'])
        with self.assertRaises(ValueError):select_protocol('private_future_variant')

    def test_full_horizon_request_uses_its_own_frozen_public_mission(self):
        p=self.folder()/'sample'
        export_sample(p,packet(),[],{k:[0.,0.,0.]for k in REGIONS},0,protocol_version=PROTOCOL_ID)
        request=build_request(p,[])
        text=request['messages'][0]['content'][-1]['text']
        self.assertIn('at most1024',text)
        self.assertEqual(request['max_tokens'],192)
        self.assertEqual(request['chat_template_kwargs'],{'enable_thinking':False})
        (p/'prompt.txt').write_text(MISSION,encoding='utf-8')
        with self.assertRaises(ValueError):build_request(p,[])

    def test_fresh_65th_decision_is_possible_only_under_new_budget(self):
        class Model:
            calls=0
            def choose(self,*args):
                self.calls+=1
                return dict(status='RESPONSE_RECEIVED',model_request_sent=True,image_groups=3,
                            raw_text='WAIT',parse_error=None,suffix_token_ids=[1],wall_seconds=0.)
        dispatcher=NS(pending=None,feedback=[],dispatch=lambda *a,**k:{'accepted':True})
        model=Model()
        loop=DinnerV9ModelLoop(self.folder(),port=1,model_root='CPU_FIXTURE_ONLY',
            region_anchors={k:[0.,0.,0.]for k in REGIONS},native_clock=lambda:0.,
            max_decisions=1024,protocol_version=PROTOCOL_ID,model=model)
        loop.decisions=[{'CPU_FIXTURE_ONLY':True}for _ in range(64)]
        self.assertFalse(loop.exhausted)
        loop.choose(tick=0,recorder=NS(capture_for_model=lambda tick:packet()),dispatcher=dispatcher,
                    event_prefix_length=0,dispatch_kwargs={})
        self.assertEqual(model.calls,1);self.assertEqual(len(loop.decisions),65)
        legacy=DinnerV9ModelLoop(self.folder(),port=1,model_root='CPU_FIXTURE_ONLY',
            region_anchors={},native_clock=lambda:0.,model=model)
        legacy.decisions=[{}for _ in range(64)]
        self.assertTrue(legacy.exhausted)
        with self.assertRaises(RuntimeError):legacy.choose(tick=0,recorder=None,dispatcher=dispatcher,
            event_prefix_length=0,dispatch_kwargs={})

    def test_mixing_old_budget_or_task_with_new_condition_is_rejected(self):
        args=NS(scenario_version='v8',human_motion_profile='natural_v9',portion_motion_profile='legacy',
                private_policy='private_dinner_priority_03',wash_seconds=5.,chop_seconds=4.,cook_seconds=25.,
                seconds=900.,max_decisions=1024,protocol_version=PROTOCOL_ID,robot_controller='frozen_qwen27b',
                setup_only=False,bird_camera='original',stove_closeup_qa=True,coordinate_binding_version=2,
                dining_layout_profile='inset_columns_v11',wash_stance_plan='preserved',portion_stance_plan='preserved')
        validate_args(args)
        for key,value in [('max_decisions',64),('dining_layout_profile','original_v9'),
                          ('coordinate_binding_version',1),('cleanup_readiness_profile','after_all_prep_v10')]:
            changed=deepcopy(args);setattr(changed,key,value)
            with self.assertRaises(ValueError):validate_args(changed)


if __name__=='__main__':unittest.main()
