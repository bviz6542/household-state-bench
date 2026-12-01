"""Release authority/order regression, without Habitat or a model."""
from copy import deepcopy
from types import SimpleNamespace as NS
from unittest import TestCase,main
from unittest.mock import patch
import numpy as np
from household_state_bench import workspace_release_after_retract_v5 as mod


class ReleaseOrder(TestCase):
    def fixture(self):
        gm=NS(is_grasped=False)
        clock=[3.]
        flow=NS(claims={'keyboard':dict(actor='robot',native_id=7,grasped=True)})
        calls=[]
        flow.ack_release=lambda *a:calls.append(a)
        w=NS(items={'keyboard':NS(object_id=7,translation=np.zeros(3),rotation=NS(vector=[0.,0.,0.],scalar=1.))},np=np,tick=30,
             sim=NS(get_world_time=lambda:clock[0]),flow=flow,
             grasp=lambda uid:gm,holder=lambda key:None,
             destination_root=lambda key:np.zeros(3),supported=lambda obj,zone:True,
             observation=lambda:{'supports':{'keyboard':'new_desk'}},
             release_support_records=[],write=lambda *a:None,event=lambda *a,**k:None,
             last_placed={})
        pending=dict(native_id=7,last_retract_command_tick=29,
                     last_retract_command_native_time=2.9,grip_error_m=.01,
                     desnap_delta_m=0.,retract_steps=8)
        job=dict(phase='retract',held=False,support_due_after_interval=True,pending_release=pending)
        return w,job,calls,clock

    def test_no_ack_before_actual_final_retract_interval(self):
        w,j,c,_=self.fixture();w.tick=29
        with self.assertRaises(RuntimeError):mod.commit_release_after_actual_retract(w,0,'keyboard',j)
        self.assertFalse(c);self.assertIn('keyboard',w.flow.claims)

    def test_failed_current_support_preserves_raw_and_claim(self):
        w,j,c,_=self.fixture()
        with patch.object(mod,'support_rays_after_retract',return_value={'all_nine_verified':False}):
            with self.assertRaises(RuntimeError):mod.commit_release_after_actual_retract(w,0,'keyboard',j)
        self.assertFalse(c);self.assertEqual(len(w.release_support_records),1)
        self.assertFalse(w.release_support_records[0]['release_ACK'])
        self.assertIn('keyboard',w.flow.claims);self.assertNotIn('done_after_interval',j)

    def test_valid_same_id_support_commits_only_after_retract(self):
        w,j,c,_=self.fixture()
        with patch.object(mod,'support_rays_after_retract',return_value={'all_nine_verified':True}):
            mod.commit_release_after_actual_retract(w,0,'keyboard',j)
        self.assertEqual(len(c),1);self.assertEqual(c[0][:3],('robot','keyboard',7))
        self.assertTrue(j['done_after_interval']);self.assertTrue(w.release_support_records[0]['release_ACK'])
        self.assertNotIn('support_due_after_interval',j)

    def test_changed_id_or_live_grasp_never_acks(self):
        for changed in ('id','grasp'):
            w,j,c,_=self.fixture()
            if changed=='id':w.items['keyboard'].object_id=8
            else:w.grasp(0).is_grasped=True
            with self.assertRaises(RuntimeError):mod.commit_release_after_actual_retract(w,0,'keyboard',j)
            self.assertFalse(c)

if __name__=='__main__':main()
