import hashlib
import importlib.util
import json
from pathlib import Path
import uuid
import unittest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('exercise_root_v5',ROOT/'scripts/run_exercise_reference_v5.py')
launcher=importlib.util.module_from_spec(spec);spec.loader.exec_module(launcher)

class RootExerciseV5(unittest.TestCase):
    def test_one_shot_lease_modes_have_no_retry_or_hidden_polling(self):
        from types import SimpleNamespace
        calls=[]
        f=SimpleNamespace(LOCK_EX=1,LOCK_NB=4,flock=lambda lock,flags:calls.append((lock,flags)))
        launcher.acquire_one_gpu_lease('fixture','BLOCKING_KERNEL_ONCE',f)
        self.assertEqual(calls,[('fixture',1)])
        calls.clear()
        def busy(lock,flags):calls.append((lock,flags));raise BlockingIOError('busy')
        f.flock=busy
        with self.assertRaises(BlockingIOError):launcher.acquire_one_gpu_lease('fixture','NONBLOCK',f)
        self.assertEqual(calls,[('fixture',5)])
        calls.clear()
        with self.assertRaises(ValueError):launcher.acquire_one_gpu_lease('fixture','RETRY_UNTIL_SUCCESS',f)
        self.assertEqual(calls,[])

    def test_layout_changes_only_the_two_reviewed_towel_locations(self):
        from household_state_bench.exercise_world_v2 import validate_layout_v2
        folder=ROOT/'benchmark/scenarios/home_exercise_v1'
        old=json.loads((folder/'layout_candidate_v2.json').read_text());new=json.loads((folder/'layout_v5.json').read_text())
        validate_layout_v2(new)
        self.assertEqual(new['robot_approaches']['used_towel_home'],old['robot_approaches']['linen_home'])
        self.assertEqual(new['destinations']['used_towel_home']['hand_towel']['position'],[-5.6,0.,-2.7])
        new['robot_approaches']['used_towel_home']=old['robot_approaches']['used_towel_home']
        new['destinations']['used_towel_home']=old['destinations']['used_towel_home']
        self.assertEqual(old,new)

    def test_native_imports_remain_below_explicit_execution(self):
        import ast
        module=ast.parse((ROOT/'scripts/run_exercise_reference_v5.py').read_text())
        for node in module.body:
            if isinstance(node,(ast.Import,ast.ImportFrom)):
                names=[a.name for a in node.names] if isinstance(node,ast.Import) else [node.module]
                self.assertFalse(any(x.startswith(('habitat','torch','magnum')) for x in names))

    def test_untrusted_plan_tamper_rejected_before_native(self):
        (ROOT/'build').mkdir(exist_ok=True)
        p=ROOT/'build'/('tamper_'+uuid.uuid4().hex+'.json')
        try:
            p.write_text('{}')
            with self.assertRaisesRegex(ValueError,'Exact frozen'):
                launcher.validate(p,'0'*64)
        finally:
            if p.exists():p.unlink()

    def test_actual_failure_evidence_is_persisted_before_pose_rejection(self):
        source=(ROOT/'src/household_state_bench/exercise_reference_v2.py').read_text()
        self.assertLess(source.index("w.write('prerequisite_samples.json'"),source.index("'Authored exercise prerequisite failed frame '"))
        self.assertLess(source.index("w.out/'actual_pose_measurements.jsonl'"),source.index("'Authored exercise sample failed frame '"))

if __name__=='__main__':unittest.main()
