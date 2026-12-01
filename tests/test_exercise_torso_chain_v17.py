"""Native-anatomy torso target contract; synthetic CPU geometry only."""
import unittest
import numpy as np
from household_state_bench.exercise_motion import native_torso_chain_targets

class TorsoChainContract(unittest.TestCase):
    def test_bent_source_preserves_adjacent_native_lengths_and_directions(self):
        initial=dict(pelvis=[0,0,0],spine3=[0,.3,0],neck=[0,.5,0],head=[0,.65,0])
        source=dict(pelvis=[0,1,0],chest=[.3,1.2,0],neck=[.5,1.3,0],head=[.6,1.5,0])
        root=np.array([2.,3.,4.]);rot=np.array([[0,0,1],[0,1,0],[-1,0,0.]])
        out=native_torso_chain_targets(initial,source,root,rot)
        prev=root;old='pelvis';old_source='pelvis'
        for name,key in (('spine3','chest'),('neck','neck'),('head','head')):
            length=np.linalg.norm(np.asarray(initial[name])-initial[old])
            actual=out[name]-prev;wanted=rot@(np.asarray(source[key])-source[old_source])
            self.assertAlmostEqual(np.linalg.norm(actual),length)
            np.testing.assert_allclose(actual/length,wanted/np.linalg.norm(wanted))
            prev=out[name];old=name;old_source=key
    def test_degenerate_source_is_refused_without_target_repair(self):
        initial=dict(pelvis=[0,0,0],spine3=[0,.3,0],neck=[0,.5,0],head=[0,.65,0])
        source=dict(pelvis=[0,0,0],chest=[0,0,0],neck=[0,.5,0],head=[0,.65,0])
        with self.assertRaises(ValueError):native_torso_chain_targets(initial,source,[0,0,0],np.eye(3))

class TorsoDirectionContract(unittest.TestCase):
    def test_length_changes_preserve_direction_and_reversed_pose_is_rejected(self):
        from household_state_bench.exercise_motion import torso_segment_alignment
        a=dict(pelvis=[0,0,0],spine3=[.3,.3,0],neck=[.4,.4,0],head=[.5,.5,0])
        b={k:(np.asarray(v)*.75+[2,3,4]).tolist()for k,v in a.items()}
        self.assertTrue(all(v>=np.cos(np.pi/4)for v in torso_segment_alignment(a,b).values()))
        b['head']=(np.asarray(b['neck'])-[.1,.1,0]).tolist()
        self.assertLess(torso_segment_alignment(a,b)['neck->head'],np.cos(np.pi/4))

if __name__=='__main__':unittest.main()
