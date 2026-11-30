import importlib.util
from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("survey_launcher", ROOT / "scripts/launch_native_survey.py")
LAUNCHER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(LAUNCHER)


class SurveyLaunchGuards(unittest.TestCase):
    def test_seed_inventory_requires_exact_seed_exclusions_and_remote_evidence(self):
        inventory = {"kind": "household_state_bench.seed_inventory", "status": "UNUSED_SEED_CONFIRMED",
            "candidate_seed": 101, "consumed_seeds": [99], "protected_seeds": [100],
            "inventory_scope": "local_and_remote_owned_project_records", "remote_inventory_completed": True,
            "evidence": {side: {"path": "outputs/test-only-" + side + ".json", "sha256": "a"*64}
                for side in ("local", "remote")}}
        self.assertEqual(set(LAUNCHER.validate_seed_inventory_content(inventory, 101)), {"local", "remote"})
        for change in (lambda p: p.update(candidate_seed=102), lambda p: p.update(candidate_seed=True),
                       lambda p: p.update(consumed_seeds=[101]), lambda p: p.update(protected_seeds=[101]),
                       lambda p: p.update(remote_inventory_completed=False),
                       lambda p: p["evidence"].pop("remote"),
                       lambda p: p["evidence"]["remote"].update(path="../outside.json")):
            changed = deepcopy(inventory)
            change(changed)
            with self.assertRaises(ValueError):
                LAUNCHER.validate_seed_inventory_content(changed, 101)

    def test_only_exact_physical_zero_uuid_and_admission_pass(self):
        result = LAUNCHER.check_gpu_row("0, GPU-declared, 4096\n", "GPU-declared")
        self.assertEqual(result["free_mib"], 4096)
        for row in ("1, GPU-declared, 9000", "0, GPU-other, 9000", "0, GPU-declared, 4095",
                    "0, GPU-declared, 9000\n1, GPU-other, 9000", "garbage"):
            with self.assertRaises(ValueError):
                LAUNCHER.check_gpu_row(row, "GPU-declared")

    def test_native_environment_removes_overlay_and_exposes_only_declared_uuid(self):
        parent = {"PYTHONPATH": "/system/runtime_overrides", "PYTHONHOME": "/system/python",
                  "PYTHONUSERBASE": "/system/user", "LD_LIBRARY_PATH": "/system/overlay"}
        result = LAUNCHER.child_environment(Path("/work/.habitat/bin/python"), "GPU-declared", parent)
        for key in ("PYTHONPATH", "PYTHONHOME", "PYTHONUSERBASE"):
            self.assertNotIn(key, result)
        self.assertEqual(result["CUDA_VISIBLE_DEVICES"], "GPU-declared")
        self.assertEqual(result["LD_LIBRARY_PATH"], str(Path("/work/.habitat/lib")))
        self.assertEqual(parent["PYTHONPATH"], "/system/runtime_overrides")

    def test_marker_scan_skips_self_other_uid_and_unrelated_service_without_cwd(self):
        def process(pid, uid, command):
            folder = Mock()
            folder.name = str(pid)
            files = {
                "status": Mock(read_text=Mock(return_value="Uid:\t" + str(uid) + "\t0\t0\t0\n")),
                "cmdline": Mock(read_bytes=Mock(return_value=command)),
            }
            folder.__truediv__ = Mock(side_effect=lambda name: files[name])
            return folder
        own = process(10, 123, b"python\0native_scene_survey.py")
        service = process(11, 123, b"protected-service")
        other = process(12, 999, b"python\0native_scene_survey.py")
        self_process = process(13, 123, b"python\0native_scene_survey.py")
        root = Mock()
        root.iterdir.return_value = [own, service, other, self_process]
        with patch.object(LAUNCHER, "Path", return_value=root):
            jobs = LAUNCHER.owned_compute_jobs("/synthetic-proc", uid=123, excluded_pid=13)
        self.assertEqual(jobs, [{"pid": 10, "compute_markers": ["native_scene_survey.py"]}])
        other.__truediv__.assert_called_once_with("status")
        self_process.__truediv__.assert_not_called()

    def test_record_and_worker_output_cannot_collide_or_repeat(self):
        with patch.object(Path, "exists", return_value=False):
            LAUNCHER.check_record_paths(ROOT / "outputs/new", ROOT / "outputs/new.launch.json", ROOT / "outputs/new.log")
            with self.assertRaises(ValueError):
                LAUNCHER.check_record_paths(ROOT / "outputs/new", ROOT / "outputs/new/launch.json", ROOT / "outputs/new.log")
            with self.assertRaises(ValueError):
                LAUNCHER.check_record_paths(ROOT / "outputs/new", ROOT / "outputs/same", ROOT / "outputs/same")
        with patch.object(Path, "exists", return_value=True):
            with self.assertRaises(ValueError):
                LAUNCHER.check_record_paths(ROOT / "outputs/new", ROOT / "outputs/new.launch.json", ROOT / "outputs/new.log")

    def test_nonlinux_launch_fails_before_hardware_or_popen(self):
        args = ["--plan", "not-read.json", "--plan-sha256", "0"*64,
                "--paths", "not-read.json", "--record", "not-created.json", "--log", "not-created.log"]
        with patch.object(LAUNCHER.sys, "platform", "win32"), patch.object(LAUNCHER.subprocess, "run") as run, \
                patch.object(LAUNCHER.subprocess, "Popen") as popen:
            with self.assertRaises(SystemExit):
                LAUNCHER.main(args)
        run.assert_not_called()
        popen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
