import json
from pathlib import Path
import unittest
import numpy as np
from household_state_bench.workspace_natural_carry_v5 import carry_target, NaturalCarryWorkspaceWorld
from household_state_bench.workspace_seated_v4 import SeatedWorkspaceWorld


class NaturalCarryBoundaries(unittest.TestCase):
    def test_target_tracks_heading_and_preserves_source_array(self):
        forward = np.array([1., .3, 0.])
        np.testing.assert_allclose(carry_target([2., .1, 3.], forward), [2.38,1.1,3.24])
        np.testing.assert_allclose(forward, [1.,.3,0.])
        np.testing.assert_allclose(carry_target([2.,.1,3.], [0.,0.,-1.]), [2.24,1.1,2.62])

    def test_invalid_pose_cannot_silently_fall_back(self):
        for base, direction in (([0.,0.,0.],[0.,1.,0.]),([0.,float('nan'),0.],[1.,0.,0.]),([0.,0.],[1.,0.,0.])):
            with self.assertRaises(ValueError):carry_target(base,direction)

    def test_historical_version_and_new_scope_remain_separate(self):
        self.assertEqual(SeatedWorkspaceWorld.VERSION,'workspace_seated_save_dock_resume_v4')
        self.assertNotEqual(NaturalCarryWorkspaceWorld.PROFILE,SeatedWorkspaceWorld.PROFILE)
        root=Path(__file__).resolve().parents[1]
        old=json.loads((root/SeatedWorkspaceWorld.PROFILE).read_text())
        new=json.loads((root/NaturalCarryWorkspaceWorld.PROFILE).read_text())
        for key in ('human_work_seconds','anchors_world_xz_offsets','chair_offsets_world_xz','public_mechanics'):
            self.assertEqual(old[key],new[key])
        for name in ('definition.json','inference_protocol.json','private/human_policies.json'):
            a=root/'benchmark/scenarios/workspace_relocation_v5'/name
            b=root/'src/household_state_bench/data/scenarios/workspace_relocation_v5'/name
            self.assertEqual(a.read_bytes(),b.read_bytes())

    def test_work_phase_display_does_not_invent_transport_work(self):
        world=NaturalCarryWorkspaceWorld.__new__(NaturalCarryWorkspaceWorld)
        world.jobs={1:dict(type='work_transition',work_kind='connect_dock',phase='WORK')}
        self.assertIn('CONNECT',world.current_action(1))
        self.assertNotIn('RESUME',world.current_action(1))


if __name__=='__main__':unittest.main()
