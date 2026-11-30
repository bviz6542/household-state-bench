"""CPU boundaries for the explicit native adapter; no native/model imports."""
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("hsb_native_runtime_adapter", ROOT / "src/household_state_bench/native_runtime_adapter.py")
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)


class NativeRuntimeAdapterCPU(unittest.TestCase):
    def fixture(self):
        episode = json.loads((ROOT / "vendor/household_state/HRI_worker_Qwen_reproduction_source/configs/simulation/tasks/task_545.json").read_bytes())
        return {"config": {"source": "fixture"}, "episodes": [episode]}

    def test_survey_clears_source_objects_goals_and_hidden_old_states_without_mutation(self):
        source = self.fixture()
        source["episodes"][0]["object_states"] = {"is_clean": {"SECRET_OLD_OBJECT": True}}
        original = deepcopy(source)
        built = adapter.build_scene_survey_dataset(source, "545", "survey_9502_geometry_v1")
        self.assertEqual(source, original)
        self.assertEqual(built["config"], source["config"])
        episode = built["episodes"][0]
        self.assertEqual(episode["scene_id"], "102817140")
        self.assertEqual(episode["start_position"], source["episodes"][0]["start_position"])
        for key in ("rigid_objs", "markers", "target_receptacles", "goal_receptacles", "evaluation_propositions", "evaluation_proposition_dependencies", "evaluation_constraints", "additional_obj_config_paths"):
            self.assertEqual(episode[key], [])
        for key in ("targets", "name_to_receptacle", "object_states"):
            self.assertEqual(episode[key], {})
        self.assertNotIn("SECRET_OLD_OBJECT", json.dumps(built))

    def test_survey_requires_distinct_identity_exact_house_and_one_source(self):
        source = self.fixture()
        for survey in ("545", "9502", "../survey", ""):
            with self.assertRaises(ValueError):
                adapter.build_scene_survey_dataset(source, "545", survey)
        source["episodes"][0]["scene_id"] = "another_house"
        with self.assertRaises(ValueError):
            adapter.build_scene_survey_dataset(source, "545", "survey_geometry")

    def test_explicit_native_paths_and_no_automatic_root_guess(self):
        runtime = {key: "/explicit/" + key for key in adapter.RUNTIME_KEYS}
        self.assertEqual(adapter.validate_runtime_paths(runtime), runtime)
        for key in runtime:
            changed = deepcopy(runtime)
            changed.pop(key)
            with self.assertRaises(ValueError):
                adapter.validate_runtime_paths(changed)
        with self.assertRaises(ValueError):
            adapter.validate_runtime_paths({**runtime, "model": "not_allowed"})

    def test_asset_reference_path_and_hash_boundary(self):
        relative = "README.md"
        reference = {"root_namespace": "repository", "path": relative,
                     "sha256": hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()}
        self.assertEqual(adapter.resolve_asset_reference(reference, ROOT, ROOT), ROOT / relative)
        for path in ("../README.md", "/etc/passwd", "C:/x", "a\\b", "a//b"):
            with self.assertRaises(ValueError):
                adapter.resolve_asset_reference({**reference, "path": path}, ROOT, ROOT)
        with self.assertRaises(ValueError):
            adapter.resolve_asset_reference({**reference, "sha256": "0" * 64}, ROOT, ROOT)

    def test_import_and_pre_native_path_failure_never_load_native_libraries(self):
        with self.assertRaises(ValueError):
            adapter.initialize_native_scene({}, "missing.gz", "survey_case", 1, "newoutput")
        self.assertNotIn("habitat_sim", sys.modules)
        self.assertNotIn("habitat", sys.modules)
        self.assertNotIn("torch", sys.modules)


if __name__ == "__main__":
    unittest.main()
