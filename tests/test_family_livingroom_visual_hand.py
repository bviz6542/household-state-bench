"""Native readback boundaries for the authored finger hook; no SDK import."""
from copy import deepcopy
from types import SimpleNamespace
import math
import unittest
from unittest.mock import patch

import numpy as np
from household_state_bench.family_livingroom_hand import LEFT_FINGER_NAMES
from household_state_bench.native_family_livingroom_visual import apply_left_mild_curl
import household_state_bench.native_family_livingroom as driver


class HandIntegration(unittest.TestCase):
    def pose(self,nonfinger_drift=False,ee_drift=False):
        groups=[dict(name=n,start=i*4,count=4,link_id=i) for i,n in enumerate(('body',)+LEFT_FINGER_NAMES)]
        human=SimpleNamespace(joints=[0.,0.,0.,1.]*len(groups),applied=False)
        human.ee_transform=lambda i:SimpleNamespace(translation=[.02 if human.applied and ee_drift and i==0 else 0.,0.,0.])
        rows=[];world=SimpleNamespace(np=np,tick=0,sim=SimpleNamespace(get_world_time=lambda:0.),append_evidence=lambda name,row:rows.append(row))
        pose=SimpleNamespace(world=world,human=human,bag='fixture',joints=list(human.joints))
        def apply():
            human.joints=list(pose.joints);human.applied=True
            if nonfinger_drift:human.joints[:4]=[math.sin(.02),0.,0.,math.cos(.02)]
        pose.apply=apply
        def snapshot(_):return dict(native_actor_id=1,joint_groups=deepcopy(groups),joints=list(human.joints),offset=np.eye(4).tolist(),base=np.eye(4).tolist())
        return pose,rows,snapshot

    def test_native_curl_readback_and_nonfinger_preservation(self):
        pose,rows,snapshot=self.pose()
        with patch.object(driver,'native_pose_snapshot',snapshot):row=apply_left_mild_curl(pose)
        self.assertTrue(row['accepted']);self.assertTrue(pose.left_curl_required)
        self.assertEqual(len(row['curl_audit']['fingers']),15)
        self.assertEqual(row['EE_origin_errors_m'],[0.,0.])
        self.assertEqual(len(rows),1)

    def test_changed_nonfinger_readback_rejects_and_persists(self):
        pose,rows,snapshot=self.pose(nonfinger_drift=True)
        with patch.object(driver,'native_pose_snapshot',snapshot):
            with self.assertRaises(RuntimeError):apply_left_mild_curl(pose)
        self.assertFalse(rows[-1]['accepted']);self.assertFalse(getattr(pose,'left_curl_required',False))

    def test_changed_ee_origin_rejects_even_when_finger_values_match(self):
        pose,rows,snapshot=self.pose(ee_drift=True)
        with patch.object(driver,'native_pose_snapshot',snapshot):
            with self.assertRaises(RuntimeError):apply_left_mild_curl(pose)
        self.assertTrue(rows[-1]['curl_audit']['accepted'])
        self.assertFalse(rows[-1]['accepted'])

    def test_nonfinite_right_ee_cannot_hide_behind_zero_left_error(self):
        pose,rows,snapshot=self.pose()
        pose.human.ee_transform=lambda i:SimpleNamespace(translation=[float('nan') if pose.human.applied and i==1 else 0.,0.,0.])
        with patch.object(driver,'native_pose_snapshot',snapshot):
            with self.assertRaises(RuntimeError):apply_left_mild_curl(pose)
        self.assertTrue(rows[-1]['curl_audit']['accepted'])
        self.assertFalse(rows[-1]['EE_origins_valid']);self.assertFalse(rows[-1]['accepted'])


if __name__=='__main__':unittest.main()
