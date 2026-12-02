import importlib.util
from pathlib import Path
import unittest

class SingleModelSchema(unittest.TestCase):
    def setUp(self):
        p=Path(__file__).resolve().parents[1]/'scripts/run_workspace_model_group_v14.py'
        s=importlib.util.spec_from_file_location('single_parent',p);self.m=importlib.util.module_from_spec(s);s.loader.exec_module(self.m)
        self.data=dict(single_model_only=True,task_count=1,case_count=1,cases=[dict(task='workspace',mode='qwen')],require_root_reference_visual_QA=False,pinned_files={})
        for key in ('reference_reuse_proof','reference_visual_QA','human_path_result','human_path_plan'):
            self.data[key]=dict(path=key,sha256='a'*64);self.data['pinned_files'][key]='a'*64
    def test_single_case_requires_all_pinned_reuse_and_safety_evidence(self):
        self.m.model_only_schema(self.data)
        self.data['pinned_files']['human_path_result']='b'*64
        with self.assertRaises(AssertionError):self.m.model_only_schema(self.data)
    def test_paired_or_unproved_single_case_is_not_silently_adopted(self):
        self.data['cases'].append(dict(task='workspace',mode='reference'))
        with self.assertRaises(AssertionError):self.m.model_only_schema(self.data)
        self.data['cases'].pop();self.data['single_model_only']=False
        with self.assertRaises(AssertionError):self.m.model_only_schema(self.data)

if __name__=='__main__':unittest.main()
