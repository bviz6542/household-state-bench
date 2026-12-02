import unittest
from household_state_bench.workspace_camera_v10 import candidates
from household_state_bench.family_visualization import camera_candidates

class WorkspaceCamera(unittest.TestCase):
    def test_work_camera_uses_only_current_measured_head_and_keeps_original_fallbacks(self):
        a=dict(position=[1,.18,2],forward=[0,0,1],current_native_head=[1,1.6,2])
        rows=candidates(a,kind='human',work_target=[1,.76,2.5])
        self.assertAlmostEqual(rows[0]['eye'][1],1.68)
        self.assertEqual(rows[0]['target'],[1.,1.1800000000000002,2.25])
        self.assertEqual(rows[-1]['mode'],'actor_overhead_fallback')
        self.assertEqual([r['candidate'] for r in rows],list(range(len(rows))))
    def test_robot_and_nonworking_camera_are_unchanged_and_missing_head_refuses(self):
        a=dict(position=[1,.18,2],forward=[0,0,1])
        for kind in ('robot','human'):self.assertEqual(candidates(a,kind=kind),camera_candidates(a,kind=kind))
        with self.assertRaises(ValueError):candidates(a,kind='human',work_target=[1,.76,2.5])

if __name__=='__main__':unittest.main()
