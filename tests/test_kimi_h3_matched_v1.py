"""H3 model-arm contract tests. No Native, model, network or GPU execution."""
import copy
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import sys
import unittest
import uuid

from household_state_bench.kimi_h3_matched_v1 import (
    H3_PROFILE,BED_PROFILE,EXECUTION_KEYS,require_h3_controls,runtime_plan,require_closed_baseline)


def original():
    return dict(kind='HYGIENE_V3_QWEN27B_EPISODE',mode='qwen',wearing_state_profile=H3_PROFILE,
        bed_rest_profile=BED_PROFILE,model_driver_profile='hygiene_evening_v2_qwen27b_v1',
        training=False,physical_gpu=0,output_repair=False,hardmask=False,model_choice_budget=64,
        max_suffix_tokens=192,model_wait_ticks=12,seed=117050000,main_commit='a'*40,
        reference_qualification=dict(path='/reference/result.json',sha256='b'*64),
        reference_task_plan=dict(path='/reference/plan.json',sha256='c'*64),
        reference_visual_review=dict(path='/review.json',sha256='d'*64),
        wearing_state_contract=dict(path='/contract.json',sha256='e'*64),
        source_sha256={'h3_source.py':'f'*64},repo='/frozen/main_h3',output='/frozen/main_h3/outputs/qwen',
        records='/qwen/records',group_plan_path='/qwen/group.json',model_endpoint='http://127.0.0.1:19145',
        private_policy='PRIVATE_CURRENT_REACTIVE_POLICY',control_budget=6000,
        observation_condition='identity_captioned',phase_sample_counts=dict(care=12))


class H3ArmContract(unittest.TestCase):
    def test_rebinding_changes_only_execution_metadata_and_keeps_same_world(self):
        old=original();snapshot=copy.deepcopy(old)
        arm=dict(task_id='hygiene',seed=old['seed'],baseline_main_commit=old['main_commit'],
            output='/frozen/main_h3/outputs/kimi',records='/kimi/records',endpoint='http://127.0.0.1:19271',
            group_plan_path='/kimi/group.json')
        new=runtime_plan(old,arm)
        self.assertEqual(old,snapshot)
        self.assertEqual({k for k in new if new[k]!=old[k]},EXECUTION_KEYS)
        for k in ('source_sha256','reference_qualification','wearing_state_contract','private_policy',
                  'bed_rest_profile','seed','observation_condition','phase_sample_counts','control_budget'):
            self.assertEqual(new[k],old[k])
        with self.assertRaises(ValueError):runtime_plan(old,dict(arm,seed=old['seed']+1))

    def test_h2_missing_qualification_prompt_repair_and_budget_drift_rejected(self):
        for k,v in [('kind','HYGIENE_V2_QWEN27B_EPISODE'),('bed_rest_profile','legacy_lying_bed_v1'),
                    ('wearing_state_profile','H2'),('reference_visual_review',None),('output_repair',True),
                    ('hardmask',True),('model_choice_budget',1024),('max_suffix_tokens',256),
                    ('model_wait_ticks',1),('training',True),('physical_gpu',2)]:
            with self.subTest(key=k):
                p=original();p[k]=v
                with self.assertRaises(ValueError):require_h3_controls(p)

    def test_no_baseline_admission_before_actual_scored_Qwen_owned_closure(self):
        old=original();group=dict(task_id='hygiene',with_model=True,
            worker='/frozen/main_h3/scripts/run_hygiene_v3_qwen.py',seed=old['seed'],
            main_commit=old['main_commit'],repo=old['repo'],output=old['output'])
        result=dict(status='H3_QWEN_TASK_INCOMPLETE',task_success=False,seed=old['seed'],
            main_commit=old['main_commit'],owned_environment_closed=True,cleanup=dict(errors=[]),additional_cleanup_errors=[])
        closed=dict(status='OWNED_TASK_CLOSED',native_pid_absent=True,server_pid_absent=True,cleanup_errors=[],error=None)
        require_closed_baseline(group,old,result,closed)  # A real model task failure is a valid baseline.
        for change in [dict(status='UNSCORED_RUNTIME_INTERRUPTION'),dict(owned_environment_closed=False),dict(task_success=None),dict(task_success=0)]:
            with self.assertRaises(ValueError):require_closed_baseline(group,old,dict(result,**change),closed)
        with self.assertRaises(ValueError):require_closed_baseline(group,old,result,dict(closed,native_pid_absent=False))
        with self.assertRaises(ValueError):require_closed_baseline(dict(group,worker='run_hygiene_v2_qwen.py'),old,result,closed)

    def test_actual_H3_public_builder_keeps_three_inputs_and_own8_without_future(self):
        from household_state_bench import public_scene_qwen as scene
        from household_state_bench.hygiene_v2_protocol import prompt,GRAMMAR
        folder=Path.cwd()/('.kimi_h3_fixture_'+uuid.uuid4().hex);folder.mkdir()
        rows=[]
        try:
            for view in ('bird','human','robot'):
                raw=b'\x89PNG\r\n\x1a\n'+view.encode();(folder/(view+'.png')).write_bytes(raw)
                rows.append(dict(view=view,path=view+'.png',sha256=hashlib.sha256(raw).hexdigest()))
            (folder/'metadata.json').write_text(json.dumps(dict(model_images=rows)))
            feedback=[dict(action='WAIT',outcome='WAIT_COMPLETED',success=True,start_tick=i,end_tick=i+1,
                detail='Actual own action',private_human_future='DO_NOT_EXPORT')for i in range(10)]
            protocol=dict(neutral_prompt=prompt(bed_rest_profile=BED_PROFILE),complete_static_grammar=list(GRAMMAR))
            before,_=scene.public_request(folder,feedback,protocol,max_tokens=192)
            previous=scene.SERVED_MODEL
            try:
                scene.SERVED_MODEL='kimi-vl-a3b-instruct'
                after,_=scene.public_request(folder,feedback,protocol,max_tokens=192)
            finally:scene.SERVED_MODEL=previous
            self.assertNotEqual(before.pop('model'),after.pop('model'))
            self.assertEqual(before,after)
            text=after['messages'][0]['content'][-1]['text']
            self.assertIn('sit at the bed edge',text)
            self.assertNotIn('DO_NOT_EXPORT',text)
            self.assertEqual(text.count('Actual own action'),8)
            self.assertEqual(after['max_tokens'],192)
            self.assertEqual(after['temperature'],0)
            self.assertEqual([x['type']for x in after['messages'][0]['content']],['image_url']*3+['text'])
            self.assertTrue(all(x not in sys.modules for x in ('torch','habitat','habitat_sim')))
        finally:
            self.assertEqual(folder.resolve().parent,Path.cwd().resolve())
            shutil.rmtree(folder)


if __name__=='__main__':unittest.main()
