import unittest
from copy import deepcopy
import math
import numpy as np
from household_state_bench.workspace_carry_gait_v15 import single_carry_path,verify_readback
from household_state_bench.workspace_transitions import deltas,LIMITS


class NonlinearFK:
    np=np
    def __init__(self):self.samples=[];self.events=[]
    def event(self,*args,**kw):self.events.append(kw)
    def _apply_state(self,state):
        x=deepcopy(state);theta=2*math.atan2(x['q'][1],x['q'][3])
        x['hands']={'0':[math.sin(4*theta),0,0],'1':[0,0,0]}
        x['feet']={'0':[0,0,0],'1':[0,0,0]};x['groups']=[dict(count=4,offset=0),dict(count=4,offset=4)]
        self.samples.append(x);return x


class CarryCurve(unittest.TestCase):
    def test_interior_FK_peak_and_held_arm_are_checked_together(self):
        w=NonlinearFK();eye=np.eye(4).tolist()
        a=dict(F=eye,B=eye,O=eye,C=eye,q=[0,0,0,1,0,0,0,1])
        start=w._apply_state(a)
        b=deepcopy(a);theta=math.pi/4;b['q']=[0,math.sin(theta/2),0,math.cos(theta/2),1,0,0,0]
        goal=w._apply_state(b);carry={4:0.,5:0.,6:0.,7:1.}
        n,controls,states=single_carry_path(w,start,goal,carry)
        self.assertGreater(n,2) # End-point hand displacement is ~0, interior is large.
        for row in controls:self.assertEqual(row['q'][4:],[0,0,0,1])
        for x,y in zip(states,states[1:]):
            self.assertTrue(all(v<=LIMITS[k]+1e-5 for k,v in deltas(x,y,start['groups']).items()))
        self.assertEqual(controls[0]['q'],a['q'])
        np.testing.assert_allclose(controls[-1]['q'][:4],b['q'][:4],atol=1e-14)
        self.assertTrue(w.events[-1]['no_path_retry'])

    def test_unexpected_executed_hand_change_is_rejected(self):
        w=NonlinearFK();eye=np.eye(4).tolist()
        x=w._apply_state(dict(F=eye,B=eye,O=eye,C=eye,q=[0,0,0,1,0,0,0,1]));y=deepcopy(x)
        y['hands']['0'][0]=.02
        with self.assertRaises(RuntimeError):verify_readback(w,x,y)


if __name__=='__main__':unittest.main()
