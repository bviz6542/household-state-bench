"""One event discriminator/work-kind regression; no Habitat or prior suite."""
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import numpy as np

from household_state_bench.workspace_native import WorkspaceWorld


class EventPayloadBoundary(unittest.TestCase):
    def test_work_measurement_and_ACK_keep_event_type_and_work_kind_distinct(self):
        w=WorkspaceWorld.__new__(WorkspaceWorld)
        w.np=np;w.tick=80;w.events=[]
        w.sim=SimpleNamespace(get_world_time=lambda:8.0)
        human=SimpleNamespace(sim_obj=SimpleNamespace(joint_positions=np.array([0.,0.,0.,1.]),
                              get_link_scene_node=lambda index:('actual-link-fixture',index)))
        w.actor=lambda uid:human
        w.work_motion_links=[7]
        w.flow=SimpleNamespace(work={'item':'laptop','native_id':375})
        with patch('household_state_bench.native_family_pose._world_transform',return_value=np.eye(4)):
            w.start_work_measurement('prepare_laptop')
        baseline=w.events[-1]
        self.assertEqual((baseline['type'],baseline['kind']),('work_motion_baseline','prepare_laptop'))
        self.assertEqual((baseline['tick'],baseline['world_time'],baseline['native_id']),(80,8.,375))
        self.assertEqual(baseline['native_link_world_transforms'],{'7':np.eye(4).tolist()})
        w.event('work_native_ACK',kind='prepare_laptop',item='laptop',native_id=375)
        self.assertEqual((w.events[-1]['type'],w.events[-1]['kind']),('work_native_ACK','prepare_laptop'))
        w.event('transport_started',actor='robot',item='keyboard')
        self.assertEqual(w.events[-1]['type'],'transport_started');self.assertNotIn('kind',w.events[-1])
        # Existing measurement admission still rejects no actual link inventory.
        before=len(w.events);w.work_motion_links=[]
        with self.assertRaises(RuntimeError):w.start_work_measurement('prepare_laptop')
        self.assertEqual(len(w.events),before)


if __name__=='__main__':unittest.main()
