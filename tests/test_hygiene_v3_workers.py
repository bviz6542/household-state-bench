"""CPU boundaries for explicit H3 workers, not native/reference evidence."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import unittest
from unittest.mock import patch
import uuid

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]
import run_hygiene_v2_reference as legacy
import run_hygiene_v2_qwen as legacy_qwen
import run_hygiene_v3_reference as reference
import run_hygiene_v3_qwen as qwen


def write_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')
    return dict(path=str(path.resolve()),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


class WorkerBoundaries(unittest.TestCase):
    def setUp(self):
        self.fixture_root=(ROOT/'build/h3_worker_cpu_fixtures').resolve()
        self.fixture_root.mkdir(parents=True,exist_ok=True)
        # Windows sandbox rejects mkdtemp's restrictive ACL; ordinary workspace
        # directory creation keeps the existing inherited access policy.
        self.repo=(self.fixture_root/('hw3_'+uuid.uuid4().hex)).resolve()
        self.repo.mkdir()

    def tearDown(self):
        if self.fixture_root not in self.repo.parents:
            raise AssertionError('Refuse cleanup outside the owned fixture root')
        shutil.rmtree(self.repo)

    def plan(self,kind='HYGIENE_V3_FULL_SCRIPTED_REFERENCE'):
        return dict(kind=kind,mode='reference',geometry_survey_mode=False,training=False,
                    physical_gpu=0,gpu_uuid=reference.UUID,output=str(self.repo/'outputs/new'),
                    seed=1,wearing_state_profile=reference.H3_PROFILE,source_sha256={})

    def validate(self,p,worker=reference):
        pin=write_json(self.repo/'plan.json',p)
        return worker.validate_files(self.repo,pin['path'],pin['sha256'])

    def qualification(self):
        contract=write_json(self.repo/'contract.json',{'fixture_only':True})
        sources={path:'a'*64 for path in reference.H3_SOURCE_PATHS}
        p=dict(wearing_state_profile=reference.H3_PROFILE,wearing_state_contract=contract,
               source_sha256=sources)
        task=dict(p,kind='HYGIENE_V3_FULL_SCRIPTED_REFERENCE',mode='reference',
                  output=str(self.repo/'outputs/closed_reference'))
        result=dict(full_reference_completed=True,model_calls=0,
                    status='H3_CURRENT_TERMINAL_AND_OWNED_ENV_CLOSE_VERIFIED',
                    wearing_state_profile=reference.H3_PROFILE,wearing_state_contract=contract,
                    source_sha256=sources,cleanup={'owned_environment_closed':True,'errors':[]},
                    owned_environment_closed=True,
                    additional_cleanup_errors=[],current_terminal={
                        'current_terminal_verified':True,'measurement_variant':reference.H3_PROFILE,
                        'h3_activation_verified':True,'current_modeled_wearing':{'status':'PASS'},
                        'current_observability':{'status':'UNKNOWN'},
                        'current_worn_visual_verified':None})
        self.freeze_qualification(p,task,result)
        p['reference_visual_review']=write_json(self.repo/'visual_review.json',dict(
            schema='hygiene_h3_reference_visual_review_v1',
            status='APPROVED_WITH_KINEMATIC_SEGMENT_LIMITS',
            reference_result_sha256=p['reference_qualification']['sha256'],
            reviewed_stages=['ChangeClothes','Sleep'],
            known_graphics_corruption=False,natural_cloth_fit_claim=False))
        return p,task,result

    def freeze_qualification(self,p,task,result):
        p['reference_qualification']=write_json(self.repo/'outputs/closed_reference/result.json',result)
        p['reference_task_plan']=write_json(self.repo/'reference_plan.json',task)

    def test_old_kind_rejected_before_any_runtime_import(self):
        p=self.plan('HYGIENE_V2_FULL_SCRIPTED_REFERENCE')
        original=__import__
        def no_runtime(name,*args,**kwargs):
            if name.startswith(('habitat','torch','household_state_bench.hygiene_v3')):
                raise AssertionError('Wrong kind reached a runtime import')
            return original(name,*args,**kwargs)
        with patch('builtins.__import__',side_effect=no_runtime):
            with self.assertRaisesRegex(ValueError,'H3 reference/model scope'):self.validate(p)

    def test_legacy_worker_does_not_accept_new_H3_kind(self):
        with self.assertRaisesRegex(ValueError,'V2 reference/model scope'):
            self.validate(self.plan(),legacy)

    def test_explicit_profile_is_not_optional(self):
        p=self.plan();p.pop('wearing_state_profile')
        with self.assertRaisesRegex(ValueError,'Explicit H3'):self.validate(p)

    def test_missing_measurement_source_closure_stops_before_world(self):
        with self.assertRaisesRegex(ValueError,'H2 mechanics plus explicit H3'):
            self.validate(self.plan())

    def test_common_parent_guard_is_reused_without_replacement(self):
        self.assertIs(reference.main_parent_guard,legacy_qwen.main_parent_guard)
        self.assertIs(qwen.main_parent_guard,legacy_qwen.main_parent_guard)

    def test_complete_H3_reference_can_have_unknown_current_observability(self):
        p,task,result=self.qualification()
        reference.validate_reference_qualification(p)

    def test_renamed_H2_result_is_not_H3_reference(self):
        p,task,result=self.qualification();task['kind']='HYGIENE_V2_FULL_SCRIPTED_REFERENCE'
        self.freeze_qualification(p,task,result)
        with self.assertRaisesRegex(ValueError,'actual H3 reference result'):
            reference.validate_reference_qualification(p)

    def test_nested_cleanup_only_cannot_replace_actual_worker_closure(self):
        p,task,result=self.qualification();result['owned_environment_closed']=False
        self.freeze_qualification(p,task,result)
        with self.assertRaisesRegex(ValueError,'activation/current-state'):
            reference.validate_reference_qualification(p)

    def test_activation_and_current_wearing_are_separate_required_gates(self):
        for key,value in (('h3_activation_verified',False),('measurement_variant','old_H2'),
                          ('current_modeled_wearing',{'status':'UNVERIFIED'})):
            with self.subTest(key=key):
                p,task,result=self.qualification();result['current_terminal'][key]=value
                self.freeze_qualification(p,task,result)
                with self.assertRaisesRegex(ValueError,'activation/current-state'):
                    reference.validate_reference_qualification(p)

    def test_model_cannot_use_different_wearing_contract(self):
        p,task,result=self.qualification();p['wearing_state_contract']=dict(p['wearing_state_contract'],sha256='b'*64)
        with self.assertRaisesRegex(ValueError,'activation/current-state'):
            reference.validate_reference_qualification(p)

    def test_reference_source_map_must_include_new_contract_and_worker(self):
        p,task,result=self.qualification()
        sources=dict(task['source_sha256']);sources.pop(reference.H3_SOURCE_PATHS[-1])
        task['source_sha256']=sources;result['source_sha256']=sources
        self.freeze_qualification(p,task,result)
        with self.assertRaisesRegex(ValueError,'Complete H3 reference source'):
            reference.validate_reference_qualification(p)

    def test_model_source_mismatch_is_not_a_matched_reference(self):
        p,task,result=self.qualification();p['source_sha256']=dict(p['source_sha256'])
        p['source_sha256'][reference.H3_SOURCE_PATHS[0]]='b'*64
        with self.assertRaisesRegex(ValueError,'mechanics/measurement differ'):
            reference.validate_reference_qualification(p)

    def test_new_all_work_unknown_state_is_unscored_but_early_incomplete_is_failure(self):
        from household_state_bench.hygiene_v2_workflow import WORKS
        unknown=dict(completed_works=list(WORKS),current_terminal_verified=False,
                     current_modeled_wearing={'status':'UNVERIFIED'},h3_activation_verified=True)
        self.assertEqual(qwen.terminal_outcome(unknown),dict(
            status='UNSCORED_CURRENT_NATIVE_STATE_UNVERIFIED',task_success=None))
        early=dict(unknown,completed_works=list(WORKS[:-2]),h3_activation_verified=False)
        self.assertEqual(qwen.terminal_outcome(early),dict(
            status='H3_QWEN_TASK_INCOMPLETE',task_success=False))
        failed=dict(unknown,current_modeled_wearing={'status':'FAIL'})
        self.assertIs(qwen.terminal_outcome(failed)['task_success'],False)
        success=dict(unknown,current_modeled_wearing={'status':'PASS'},current_terminal_verified=True)
        self.assertIs(qwen.terminal_outcome(success)['task_success'],True)

    def test_new_visual_review_missing_pending_corrupt_or_different_reference_rejected(self):
        p,task,result=self.qualification()
        review=reference.read(p['reference_visual_review']['path'])
        for delta in ({'status':'PENDING_ACTUAL_VIDEO_REVIEW'},
                      {'known_graphics_corruption':True},
                      {'natural_cloth_fit_claim':True},
                      {'reference_result_sha256':'f'*64},
                      {'reviewed_stages':['ChangeClothes']}):
            with self.subTest(delta=delta):
                p['reference_visual_review']=write_json(self.repo/'changed_review.json',dict(review,**delta))
                with self.assertRaisesRegex(ValueError,'ChangeClothes/Sleep review'):
                    reference.validate_reference_visual_review(p)
        p.pop('reference_visual_review')
        with self.assertRaisesRegex(ValueError,'Pinned actual H3 reference visual review'):
            reference.validate_reference_visual_review(p)

    def test_new_approved_separate_review_admits_exact_closed_H3_reference(self):
        p,task,result=self.qualification()
        result['reference_visual_review']={'status':'PENDING_ACTUAL_VIDEO_REVIEW'}
        self.freeze_qualification(p,task,result)
        review=reference.read(p['reference_visual_review']['path'])
        review['reference_result_sha256']=p['reference_qualification']['sha256']
        p['reference_visual_review']=write_json(self.repo/'approved_review.json',review)
        reference.validate_reference_qualification(p)
        self.assertEqual(result['reference_visual_review']['status'],'PENDING_ACTUAL_VIDEO_REVIEW')
        self.assertIsNone(result['current_terminal']['current_worn_visual_verified'])


if __name__=='__main__':unittest.main()
