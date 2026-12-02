import unittest
from household_state_bench.hygiene_v2_workflow import EveningCareWorkflow,ITEMS,WORKS,MAP
from household_state_bench.hygiene_v2_private_policy import choose_human,validate_preferences

class PreferencesTests(unittest.TestCase):
    def flow(self):return EveningCareWorkflow(dict(zip(ITEMS,range(9))))
    def test_blocked_preferred_tool_uses_another_ready_work(self):
        f=self.flow();f.claims['face_cleanser']='robot'
        self.assertEqual(choose_human(f,'face_hair_teeth'),('HUMAN_WORK','ShampooHair'))
        self.assertFalse(f.events)
    def test_missing_towel_self_fetch_after_basin_work(self):
        f=self.flow();f.completed.update(('WashFace','ShampooHair','BrushTeeth'))
        self.assertEqual(choose_human(f,'face_hair_teeth'),('SUPPLY_ITEM','face_towel'))
        self.assertNotIn('face_towel',f.claims)
    def test_clean_before_rest_and_same_public_prerequisites(self):
        self.assertTrue(validate_preferences())
        f=self.flow();f.completed.update(set(WORKS)-{'Sleep'});f.used.add('face_towel');f.support['face_towel']='basin_towel_stage'
        self.assertEqual(choose_human(f,'teeth_face_hair'),('RETURN_ITEM','face_towel'))
        f.support['face_towel']=MAP['face_towel'][2]
        self.assertEqual(choose_human(f,'teeth_face_hair'),('HUMAN_WORK','Sleep'))

if __name__=='__main__':unittest.main()
