"""Model-interface tests; no simulator, network, model or CUDA context."""
import copy
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import unittest
import uuid

from household_state_bench import family_qwen_policy as family
from household_state_bench import family_livingroom_inputs as living
from household_state_bench import public_scene_qwen as scene
from household_state_bench.kimi_comparison_transport_v1 import bind_transport,MODEL,REVISION,SERVED


class ModelArmTests(unittest.TestCase):
    def setUp(self):
        # Ordinary inherited-ACL workspace fixture: Windows sandbox identities
        # cannot reopen tempfile's owner-only directory in this environment.
        self.root=Path.cwd()/('.kimi_test_'+uuid.uuid4().hex);self.root.mkdir()
        self.model=self.root/'model';self.model.mkdir()
        (self.model/'config.json').write_text(json.dumps(dict(model_type='kimi_vl',media_placeholder_token_id=163605)))
        self.receipt=self.root/'verification.json'
        self.receipt.write_text(json.dumps(dict(status='DOWNLOAD_VERIFIED',revision=REVISION,target=str(self.model.resolve()))))
        self.old_constructor=family.LocalFamilyQwen.__init__
        self.saved={}
        for name in ('family_qwen_policy','family_livingroom_inputs','dinner_qwen_policy','dinner_v9_qwen','public_scene_qwen'):
            module=importlib.import_module('household_state_bench.'+name)
            self.saved[name]=(module,{k:getattr(module,k)for k in ('MODEL_ID','MODEL_REVISION','SERVED_MODEL','IMAGE_TOKEN')if hasattr(module,k)})

    def tearDown(self):
        family.LocalFamilyQwen.__init__=self.old_constructor
        for module,values in self.saved.values():
            for k,v in values.items():setattr(module,k,v)
        assert self.root.resolve().parent==Path.cwd().resolve()
        assert self.root.name.startswith('.kimi_test_')
        shutil.rmtree(self.root)

    def bind(self):return bind_transport(self.model,receipt=self.receipt,expected_port=19271)

    def sample(self):
        sample=self.root/'sample';sample.mkdir();rows=[]
        for view in ('bird','human','robot'):
            raw=b'\x89PNG\r\n\x1a\n'+view.encode();p=sample/(view+'.png');p.write_bytes(raw)
            rows.append(dict(view=view,path=p.name,sha256=hashlib.sha256(raw).hexdigest()))
        (sample/'metadata.json').write_text(json.dumps(dict(model_images=rows)))
        return sample

    def test_only_wire_model_changes_for_scene_clients(self):
        sample=self.sample();protocol=dict(neutral_prompt='Help the partner.',complete_static_grammar=['WAIT','MOVE mouse new_desk'])
        history=[dict(action='WAIT',outcome='WAIT_COMPLETED',success=True,start_tick=1,end_tick=11,
                      detail='Elapsed one second',secret_human_future='MUST NOT ENTER')]
        before,proof1=scene.public_request(sample,history,protocol)
        self.bind();after,proof2=scene.public_request(sample,history,protocol)
        self.assertEqual(after['model'],SERVED)
        after.pop('model');before.pop('model')
        self.assertEqual(before,after)
        self.assertEqual(proof1,proof2)
        self.assertNotIn('MUST NOT ENTER',json.dumps(after))
        self.assertEqual(after['temperature'],0)
        self.assertEqual(after['max_tokens'],192)

    def test_constructor_reports_real_model_and_rejects_qwen_alias(self):
        self.bind()
        def response(route,payload=None):
            if route=='/v1/models':return dict(data=[dict(id=SERVED,root=str(self.model.resolve()))])
            return dict(model=MODEL,revision=REVISION,physical_gpu=0,training=False)
        client=family.LocalFamilyQwen(19271,model_root=self.model,transport=response)
        self.assertEqual(client.provenance['repo_id'],MODEL)
        self.assertEqual(client.served_model,SERVED)
        with self.assertRaises(ValueError):
            family.LocalFamilyQwen(19271,served_model='qwen3.8-27b',transport=response)
        with self.assertRaises(ValueError):
            family.LocalFamilyQwen(19272,transport=response)

    def test_request_builders_parsers_and_native_selection_are_not_replaced(self):
        from household_state_bench import dinner_v9_qwen as dinner
        original=(living.LocalLivingroomQwen.choose,living.parse_action,
                  dinner.build_request,dinner.LocalDinnerV9Qwen.choose,scene.public_request)
        proof=self.bind()
        self.assertEqual(original,(living.LocalLivingroomQwen.choose,living.parse_action,
                  dinner.build_request,dinner.LocalDinnerV9Qwen.choose,scene.public_request))
        self.assertFalse(proof['public_request_builders_or_parsers_modified'])
        self.assertFalse(proof['native_skills_or_human_policy_modified'])
        with self.assertRaises(ValueError):living.parse_action('I would WAIT',dict(complete_static_grammar=['WAIT']))


if __name__=='__main__':unittest.main()
