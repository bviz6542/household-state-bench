"""GPU routing boundaries only: fake GPU/proof values; no process/runtime launch."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid

from household_state_bench import pro6000_gpu_profile_v1 as profile

ROOT = Path(__file__).resolve().parents[1]


def script(name):
    spec = importlib.util.spec_from_file_location('gpu2_test_'+name, ROOT/'scripts'/name)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


group = script('run_main_qwen_task_group_v1.py')
server = script('serve_family_qwen.py')
worker = script('run_exercise_session_native_v5.py')


def proof():
    return dict(status=profile.MAPPING_STATUS, physical_gpu=2, gpu_uuid=profile.GPU2_UUID,
                cuda_visible_devices=profile.GPU2_UUID, torch_logical_device=0,
                habitat_gpu_device_id=0, egl_cuda_device_nv=0,
                egl_matched_physical_gpu2=True, context_or_simulator_created=False)


class Response:
    def __init__(self, payload): self.payload = payload
    def __enter__(self):
        from io import BytesIO
        return BytesIO(json.dumps(self.payload).encode())
    def __exit__(self, *unused): pass


class ExplicitExerciseGPU2(unittest.TestCase):
    def setUp(self): self.route = profile.selected_profile(profile.GPU2_PROFILE)

    def test_absent_profile_preserves_default_GPU0_environment_and_locks(self):
        self.assertIsNone(profile.selected_profile())
        self.assertIsNone(group.gpu_profile())
        self.assertIsNone(worker.gpu_profile_for_plan({}))
        with patch.dict(os.environ, {'PYTHONPATH':'bad', 'LD_LIBRARY_PATH':'bad',
                                     profile.PROFILE_ENV:profile.GPU2_PROFILE}):
            model, native = group.model_environment(), group.model_environment(native=True)
        self.assertEqual(model['CUDA_VISIBLE_DEVICES'], '0')
        self.assertEqual(native['CUDA_VISIBLE_DEVICES'], '0')
        self.assertNotIn(profile.PROFILE_ENV, model)
        self.assertNotIn('PYTHONPATH', native)
        self.assertNotIn('LD_LIBRARY_PATH', model)
        self.assertEqual(native['LD_LIBRARY_PATH'], group.NATIVE_LIB)
        self.assertTrue(str(group.LOCK).endswith('pro6000_gpu0.lock'))
        self.assertTrue(str(group.OWNER).endswith('gpu0_current_owner.json'))

    def test_only_explicit_fixed_GPU2_profile_is_supported(self):
        self.assertEqual(self.route['physical_gpu'], 2)
        self.assertEqual(self.route['cuda_visible_devices'], profile.GPU2_UUID)
        self.assertTrue(self.route['lock'].endswith('pro6000_gpu2.lock'))
        self.assertTrue(self.route['owner'].endswith('gpu2_current_owner.json'))
        for bad in ('gpu1', 'gpu2', 'pro6000_exercise_gpu0_v1', 2, ''):
            with self.subTest(bad=bad), self.assertRaises(ValueError): profile.selected_profile(bad)

    def test_UUID_visibility_and_separate_native_proof_environment(self):
        frozen = dict(path='/frozen/proof.json', sha256='a'*64)
        model = group.model_environment(route=self.route)
        native = group.model_environment(native=True, route=self.route, mapping_proof=frozen)
        self.assertEqual(model['CUDA_VISIBLE_DEVICES'], profile.GPU2_UUID)
        self.assertEqual(model[profile.PROFILE_ENV], profile.GPU2_PROFILE)
        self.assertNotIn(profile.MAPPING_PATH_ENV, model)
        self.assertEqual(native[profile.MAPPING_PATH_ENV], frozen['path'])
        self.assertEqual(native[profile.MAPPING_SHA_ENV], frozen['sha256'])
        with self.assertRaises(RuntimeError): group.model_environment(native=True, route=self.route)
        with self.assertRaises(ValueError): profile.profile_from_environment(
            {profile.PROFILE_ENV:profile.GPU2_PROFILE, 'CUDA_VISIBLE_DEVICES':'2'})

    def test_admission_queries_physical2_not_logical0_or_GPU0(self):
        with patch.object(group.subprocess, 'check_output', return_value=profile.GPU2_UUID+', 97000') as query:
            result = group.gpu_gate(60000, self.route)
        self.assertEqual(query.call_args.args[0][1:3], ['-i', '2'])
        self.assertEqual(result['uuid'], profile.GPU2_UUID)
        for wrong in (group.GPU+', 97000', profile.GPU2_UUID+', 59999'):
            with patch.object(group.subprocess, 'check_output', return_value=wrong), self.assertRaises(RuntimeError):
                group.gpu_gate(60000, self.route)
        with patch.object(group.subprocess, 'check_output', return_value=group.GPU+', 97000') as query:
            group.gpu_gate(60000)
        self.assertEqual(query.call_args.args[0][1:3], ['-i', '0'])

    def test_parent_child_scope_lock_UUID_and_proof_must_match(self):
        helper = str(ROOT/'src/household_state_bench/pro6000_gpu_profile_v1.py')
        frozen = dict(path='/frozen/proof.json', sha256='a'*64)
        p = dict(gpu_profile=profile.GPU2_PROFILE, task_id='exercise', gpu_uuid=profile.GPU2_UUID,
                 repo=str(ROOT), pinned_files={helper:'h', frozen['path']:'a'*64}, gpu2_mapping_proof=frozen)
        child = dict(gpu_profile=profile.GPU2_PROFILE, schema='exercise_session_native_v5',
                     gpu_uuid=profile.GPU2_UUID, shared_lock=self.route['lock'], gpu2_mapping_proof=frozen)
        with patch.object(group, 'gpu_profile_module', return_value=profile), \
                patch.object(profile, 'verified_mapping_proof', return_value=proof()):
            self.assertEqual(group.validate_gpu_route(p, child), self.route)
            for change in ({'gpu_profile':None}, {'gpu_uuid':group.GPU}, {'shared_lock':str(group.LOCK)},
                           {'gpu2_mapping_proof':dict(path='/other', sha256='a'*64)}):
                with self.subTest(change=change), self.assertRaises(RuntimeError):
                    group.validate_gpu_route(p, dict(child, **change))
            with self.assertRaises(RuntimeError): group.validate_gpu_route(dict(p,task_id='family'),child)
        with self.assertRaises(RuntimeError): group.validate_gpu_route({}, {'gpu_profile':profile.GPU2_PROFILE})

    def test_worker_checks_same_profile_source_and_lock(self):
        helper = 'src/household_state_bench/pro6000_gpu_profile_v1.py'
        p = dict(gpu_profile=profile.GPU2_PROFILE, gpu_uuid=profile.GPU2_UUID,
                 shared_lock=self.route['lock'], repo=str(ROOT),
                 source_files=[dict(path=helper, sha256=worker.sha(ROOT/helper))],
                 gpu2_mapping_proof=dict(path='/proof',sha256='a'*64))
        with patch.object(worker, 'gpu_profile_module', return_value=profile), \
                patch.object(profile, 'verified_mapping_proof', return_value=proof()):
            self.assertEqual(worker.gpu_profile_for_plan(p), self.route)
            for change in ({'gpu_uuid':group.GPU}, {'shared_lock':str(group.LOCK)}, {'source_files':[]}):
                with self.subTest(change=change), self.assertRaises(AssertionError):
                    worker.gpu_profile_for_plan(dict(p, **change))

    def test_profileless_GPU2_UUID_is_rejected_before_default_GPU0_fallback(self):
        self.assertIsNone(group.validate_gpu_route({}, {}))
        self.assertIsNone(group.validate_gpu_route({'gpu_uuid':group.GPU}, {'gpu_uuid':group.GPU}))
        for parent, child in (({'gpu_uuid':profile.GPU2_UUID}, {}),
                              ({}, {'gpu_uuid':profile.GPU2_UUID}),
                              ({'gpu_uuid':profile.GPU2_UUID}, {'gpu_uuid':profile.GPU2_UUID})):
            with self.subTest(parent=parent, child=child), self.assertRaisesRegex(RuntimeError,'no GPU0 fallback'):
                group.validate_gpu_route(parent, child)

    def test_model_server_requires_both_cli_and_exact_parent_UUID_profile(self):
        env = {profile.PROFILE_ENV:profile.GPU2_PROFILE, 'CUDA_VISIBLE_DEVICES':profile.GPU2_UUID}
        with patch.dict(os.environ, env), patch.object(server.subprocess,'check_output',return_value=profile.GPU2_UUID+', 97000') as q:
            self.assertEqual(server.server_gpu_gate(profile.GPU2_PROFILE), (self.route, profile.GPU2_UUID))
        self.assertEqual(q.call_args.args[0][1:3], ['-i','2'])
        for bad in ({'CUDA_VISIBLE_DEVICES':'2'}, {profile.PROFILE_ENV:'other'}):
            with patch.dict(os.environ, dict(env,**bad)), self.assertRaises(RuntimeError):
                server.server_gpu_gate(profile.GPU2_PROFILE)

    def test_health_does_not_adopt_GPU0_or_missing_actual_Torch_identity(self):
        h = dict(status='MODEL_READY',pid=123,gpu_uuid=profile.GPU2_UUID,physical_gpu=2,
                 model=group.MODEL,revision=group.REVISION,model_root=str(group.MODEL_ROOT),
                 training=False,optimizer_steps=0,trainable_parameters=0,
                 gpu_profile=profile.GPU2_PROFILE,cuda_visible_devices=profile.GPU2_UUID,
                 actual_torch_gpu=dict(gpu_uuid=profile.GPU2_UUID,torch_logical_device=0))
        with patch.object(group,'urlopen',return_value=Response(h)):
            self.assertEqual(group.health_check(19000,dict(pid=123),self.route),h)
        for bad in ({'physical_gpu':0}, {'gpu_uuid':group.GPU},
                    {'actual_torch_gpu':dict(gpu_uuid=group.GPU,torch_logical_device=0)}):
            with patch.object(group,'urlopen',return_value=Response(dict(h,**bad))), self.assertRaises(RuntimeError):
                group.health_check(19000,dict(pid=123),self.route)

    def test_Torch_UUID_uses_exact_text_or_explicit_uint8_not_repr_search(self):
        expected = uuid.UUID(profile.GPU2_UUID[4:])
        for value in (profile.GPU2_UUID, str(expected), expected.bytes,
                      SimpleNamespace(bytes=list(expected.bytes))):
            self.assertEqual(profile.normalized_uuid(value), profile.GPU2_UUID)
        for bad in (None, 'props('+profile.GPU2_UUID+')', b'x', SimpleNamespace(bytes=[False]*16),
                    SimpleNamespace(bytes=[256]*16)):
            with self.subTest(bad=bad), self.assertRaises(RuntimeError): profile.normalized_uuid(bad)

    def test_actual_logical0_Torch_UUID_must_match_without_inferred_fallback(self):
        cuda=SimpleNamespace(is_available=lambda:True,device_count=lambda:1,
                             get_device_properties=lambda index:SimpleNamespace(uuid=SimpleNamespace(bytes=list(uuid.UUID(profile.GPU2_UUID[4:]).bytes))))
        result=profile.torch_visible_uuid(SimpleNamespace(cuda=cuda),self.route)
        self.assertEqual(result['gpu_uuid'],profile.GPU2_UUID)
        cuda.get_device_properties=lambda index:SimpleNamespace(uuid=group.GPU)
        with self.assertRaises(RuntimeError):profile.torch_visible_uuid(SimpleNamespace(cuda=cuda),self.route)
        cuda.get_device_properties=lambda index:SimpleNamespace()
        with self.assertRaises(RuntimeError):profile.torch_visible_uuid(SimpleNamespace(cuda=cuda),self.route)

    def test_driver_mapping_proof_is_pinned_and_qualified_not_assumed(self):
        for change in ({}, {'habitat_gpu_device_id':2}, {'egl_matched_physical_gpu2':False},
                       {'context_or_simulator_created':True}, {'gpu_uuid':group.GPU},
                       {'physical_gpu':True}, {'status':'PENDING'}):
            data=json.dumps(dict(proof(),**change)).encode(); digest=hashlib.sha256(data).hexdigest()
            with patch.object(profile.Path,'read_bytes',return_value=data):
                if change:
                    with self.subTest(change=change),self.assertRaises(RuntimeError):profile.verified_mapping_proof('/fake',digest)
                else:self.assertEqual(profile.verified_mapping_proof('/fake',digest)['habitat_gpu_device_id'],0)
                with self.assertRaises(RuntimeError):profile.verified_mapping_proof('/fake','0'*64)


if __name__=='__main__':unittest.main()
