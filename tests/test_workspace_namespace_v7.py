import importlib.util
from pathlib import Path
import unittest

class Namespace(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=Path(__file__).resolve().parents[1]/'scripts/run_workspace_useframe_v3_r7.py'
        s=importlib.util.spec_from_file_location('worker7',p);cls.m=importlib.util.module_from_spec(s);s.loader.exec_module(cls.m)
    def test_actual_version_namespace(self):
        self.assertTrue(self.m.valid_task_directory(self.m.TASK))
        self.assertTrue(self.m.valid_task_directory(self.m.TASK.with_name(self.m.TASK.name+'-copy')))
    def test_old_and_sibling_names_rejected(self):
        for name in ('workspace-useframe-v3-r5','workspace-useframe-v3-r7b','exercise-reference'):
            self.assertFalse(self.m.valid_task_directory(self.m.TASK.with_name(name)))
    def test_nested_directory_is_not_task_root(self):
        self.assertFalse(self.m.valid_task_directory(self.m.TASK/'outputs'))

if __name__=='__main__':unittest.main()
