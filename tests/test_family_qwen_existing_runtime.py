"""Existing-runtime CPU contract gates; no SSH, GPU, model or process launch."""
from copy import deepcopy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch
import uuid

ROOT=Path(__file__).resolve().parents[1]
SPEC=importlib.util.spec_from_file_location('family_pilot_existing_runtime',ROOT/'scripts/run_family_qwen_pilot.py')
PILOT=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(PILOT)


class ExistingRuntimeGateTests(unittest.TestCase):
    def setUp(self):
        self.out=ROOT/'build/existing-runtime-tests'/uuid.uuid4().hex;self.out.mkdir(parents=True)
        self.model=self.out/'model';self.model.mkdir();(self.model/'config.json').write_text('{"model_type":"qwen3_5"}')
        self.original=self.out/'original.json';self.original.write_text('{"status":"PASS"}')
        py=PILOT.EXISTING_PYTHON
        self.runtime=dict(schema='qwen27b_existing_runtime_cpu_contract_v1',status='PASS',CUDA_VISIBLE_DEVICES='',
            interpreter=py,model_root=str(self.model),model_weights_loaded=False,gpu_context_requested=False,
            cuda_initialized_after=False,installation_changes=0,network_downloads=0,previous_environments_changed=False,
            interpreter_identity=dict(sys_executable=py,launch_python_abspath=py,sys_prefix=py.rsplit('/bin/python',1)[0],CUDA_VISIBLE_DEVICES=''),
            original_cpu_probe=dict(path=str(self.original),sha256=PILOT.sha(self.original)),stages=[
                dict(name='CPU_IMPORTS_PASS',cuda_initialized=False,torch='2.7.1+cu128',transformers='5.5.4',torch_cuda_build='12.8'),
                dict(name='LOCAL_CONFIG_PASS',model_type='qwen3_5',architectures=['Qwen3_5ForConditionalGeneration'],config_sha256=PILOT.sha(self.model/'config.json')),
                dict(name='THREE_IMAGE_PREPROCESS_PASS',image_groups=3,image_token_id=248056,image_grid_thw=[[1,16,16]]*3,tensor_devices={'input_ids':'cpu','pixel_values':'cpu'}),
                dict(name='META_MODEL_CONSTRUCTION_PASS',model_class='Qwen3_5ForConditionalGeneration',parameter_devices=['meta'],buffer_devices=['meta'],parameters=27356728560)])
        self.path=self.out/'verification.json'
        self.config=dict(runtime_mode='existing_cpu_verified',runtime_verification=str(self.path),model_root=str(self.model))
        original_is_file=Path.is_file;original_abspath=os.path.abspath
        def exists(path):
            return True if str(path).replace('\\','/')==PILOT.EXISTING_PYTHON else original_is_file(path)
        def abspath(path):
            return PILOT.EXISTING_PYTHON if path==PILOT.EXISTING_PYTHON else original_abspath(path)
        self.addCleanup(patch.stopall)
        patch.object(Path,'is_file',exists).start();patch.object(PILOT.os.path,'abspath',abspath).start()

    def gate(self,record=None):
        record=self.runtime if record is None else record
        self.path.write_text(json.dumps(record),encoding='utf-8');self.config['runtime_verification_sha256']=PILOT.sha(self.path)
        return PILOT.existing_runtime_gate(self.config,record)

    def test_exact_cpu_contract_preserves_venv_launch_path(self):
        self.assertEqual(self.gate(),PILOT.EXISTING_PYTHON)

    def test_wrong_prefix_gpu_touch_or_missing_image_contract_rejected(self):
        variants=[]
        row=deepcopy(self.runtime);row['interpreter_identity']['sys_prefix']='/base/conda';variants.append(row)
        row=deepcopy(self.runtime);row['CUDA_VISIBLE_DEVICES']='0';variants.append(row)
        row=deepcopy(self.runtime);row['stages'][2]['image_groups']=2;variants.append(row)
        row=deepcopy(self.runtime);row['stages'][3]['parameter_devices']=['cpu'];variants.append(row)
        row=deepcopy(self.runtime);row['previous_environments_changed']=True;variants.append(row)
        for row in variants:
            with self.subTest(row=row):
                with self.assertRaises(RuntimeError):self.gate(row)

    def test_receipt_hash_and_original_model_config_are_pinned(self):
        self.gate();self.config['runtime_verification_sha256']='0'*64
        with self.assertRaisesRegex(RuntimeError,'SHA'):PILOT.existing_runtime_gate(self.config,self.runtime)
        self.config['runtime_verification_sha256']=PILOT.sha(self.path)
        (self.model/'config.json').write_text('{"changed":true}')
        with self.assertRaisesRegex(RuntimeError,'config'):PILOT.existing_runtime_gate(self.config,self.runtime)


if __name__=='__main__':unittest.main()
