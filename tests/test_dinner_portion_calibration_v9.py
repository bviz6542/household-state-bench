"""Pure qualification contracts; no native simulator or calibration is run."""
import ast
from copy import deepcopy
import importlib
from pathlib import Path
import unittest

from household_state_bench.dinner_portion_calibration_v9 import qualify_natural_keyframes,qualify_natural_portion_trial


def receipts():
    row=dict(natural_arm_pose_valid=True,hand_target_fit=True,attachment_target_fit=True,
        attachment_targets_provided=True,hand_target_tolerance_m=.055,
        sides=[dict(hand_target_error_m=.02),dict(hand_target_error_m=.025)],
        attachment_targets=[dict(error_m=.015,tolerance_m=.035,fit=True)])
    return [deepcopy(row)for _ in range(73)]


def samples():
    return [dict(native_time_seconds=index*.1,audit=dict(native_time_seconds=index*.1,
        portion_motion_valid=index>=2,natural_arm_pose_valid=True,native_clock_matches_sample=True,
        scoop_count=min(2,index//80),pour_count=min(2,index//80)))for index in range(162)]


class NaturalPortionCalibrationContracts(unittest.TestCase):
    def test_all73_native_hand_and_attachment_receipts_are_required_before_time(self):
        valid=receipts();original=deepcopy(valid)
        result=qualify_natural_keyframes(valid)
        self.assertEqual(result['keyframes'],73);self.assertEqual(valid,original)
        with self.assertRaises(ValueError):qualify_natural_keyframes(valid[:-1])
        for flag in('natural_arm_pose_valid','hand_target_fit','attachment_target_fit'):
            bad=deepcopy(valid);bad[12][flag]=False
            with self.subTest(flag=flag),self.assertRaises(ValueError):qualify_natural_keyframes(bad)
        bad=deepcopy(valid);bad[20]['attachment_targets'][0]['error_m']=.036
        with self.assertRaises(ValueError):qualify_natural_keyframes(bad)
        bad=deepcopy(valid);bad[20]['sides'][0]['hand_target_error_m']=.056
        with self.assertRaises(ValueError):qualify_natural_keyframes(bad)

    def test_final160_valid_samples_and_actual16seconds_qualify_without_fixing_initial_rest(self):
        data=samples();original=deepcopy(data)
        result=qualify_natural_portion_trial(data)
        self.assertEqual(result['qualified_samples'],160)
        self.assertAlmostEqual(result['actual_window_elapsed_seconds'],16.)
        self.assertEqual((result['final_scoops'],result['final_pours']),(2,2))
        self.assertTrue(result['visual_review_required']);self.assertEqual(data,original)
        self.assertFalse(data[1]['audit']['portion_motion_valid'])

    def test_any_invalid_late_natural_work_or_clock_sample_rejects_whole_trial(self):
        for flag in('portion_motion_valid','natural_arm_pose_valid','native_clock_matches_sample'):
            data=samples();data[60]['audit'][flag]=False
            with self.subTest(flag=flag),self.assertRaises(ValueError):qualify_natural_portion_trial(data)
        data=samples();data[60]['audit']['native_time_seconds']+=.01
        with self.assertRaises(ValueError):qualify_natural_portion_trial(data)

    def test_short_wrong_time_or_missing_actual_two_crossings_cannot_publish_plan(self):
        with self.assertRaises(ValueError):qualify_natural_portion_trial(samples()[-160:])
        data=samples();data[-1]['native_time_seconds']+=.001;data[-1]['audit']['native_time_seconds']+=.001
        with self.assertRaises(ValueError):qualify_natural_portion_trial(data)
        for key in('scoop_count','pour_count'):
            for value in(1,True,3):
                data=samples();data[-1]['audit'][key]=value
                with self.subTest(key=key,value=value),self.assertRaises(ValueError):qualify_natural_portion_trial(data)

    def test_module_import_is_native_free_and_python39_compatible(self):
        module=importlib.import_module('household_state_bench.dinner_portion_calibration_v9')
        source=Path(module.__file__).read_text(encoding='utf-8');tree=ast.parse(source,feature_version=(3,9))
        imports='\n'.join(ast.get_source_segment(source,node)for node in tree.body if isinstance(node,(ast.Import,ast.ImportFrom)))
        self.assertNotIn('habitat',imports);self.assertNotIn('magnum',imports);self.assertNotIn('torch',imports)

    def test_evidence_keeps_structured_anatomical_limits_and_explicit_nonfinite_failures(self):
        from household_state_bench.dinner_arm_pose_v9 import ArmLimits
        from household_state_bench.dinner_portion_calibration_v9 import _plain
        result=_plain(dict(reference=dict(limits=ArmLimits()),failed_error=float('nan')))
        self.assertEqual(result['reference']['limits']['maximum_wrist_twist_deg'],45.)
        self.assertEqual(result['failed_error'],{'nonfinite_float':'nan'})


if __name__=='__main__':unittest.main()
