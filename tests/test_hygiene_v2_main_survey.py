"""Main identity and survey-only result boundaries; no native/GPU operation."""
import copy
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

R=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('main_hygiene_survey_parent',R/'scripts/launch_hygiene_v2_reference.py')
parent=importlib.util.module_from_spec(spec);spec.loader.exec_module(parent)


class MainSurveyBoundaries(unittest.TestCase):
    def test_closed_geometry_is_not_model_or_task_success(self):
        result=dict(status='SCENE_SURVEY_RECORDED_BED_REVIEW_REQUIRED',
            cleanup=dict(owned_environment_closed=True,errors=[]),care_commands=0,
            transport_commands=0,model_calls=0,actual_tick=0)
        parent.validate_survey_result(result)
        for key,value in (('actual_tick',1),('model_calls',1),('transport_commands',1),('care_commands',False)):
            bad=copy.deepcopy(result);bad[key]=value
            with self.assertRaises(ValueError):parent.validate_survey_result(bad)
        bad=copy.deepcopy(result);bad['cleanup']['owned_environment_closed']=False
        with self.assertRaises(ValueError):parent.validate_survey_result(bad)

    def test_actual_main_ref_and_clean_tree_are_both_required(self):
        commit='a'*40
        with patch.object(parent.subprocess,'check_output',side_effect=[commit,commit,commit,'main','']):
            parent.require_main(R,commit)
        for values in ([commit,'b'*40], [commit,commit,commit,'codex/unmerged'],
                       [commit,commit,commit,'main',' M src/changed.py']):
            with patch.object(parent.subprocess,'check_output',side_effect=values):
                with self.assertRaises(ValueError):parent.require_main(R,commit)


if __name__=='__main__':unittest.main()
