"""Basin ordering and unchanged rejection boundaries; no native execution."""
from types import SimpleNamespace as S
from unittest.mock import patch
import unittest

import numpy as np

from household_state_bench.hygiene_v2_native_driver import EveningCareNativeDriver
from household_state_bench.hygiene_v2_motions import (
    CareContext, UnsupportedMotion, enter_basin_bend, _require_current_care_gate,
)


def feet(left=.003,right=.011):
    return [dict(link=side+'_foot',min_world=[0,y,0],max_world=[.1,y+.02,.1])
            for side,y in (('left',left),('right',right))]


class BasinAnchorTests(unittest.TestCase):
    def test_bend_targets_are_declared_after_measured_anchor_interval(self):
        # A shortened driver coroutine stops at the real bend entry boundary.
        # The anchor changes the measured head/torso, so stale pre-anchor target
        # construction or skipped generator execution is detected.
        d=EveningCareNativeDriver.__new__(EveningCareNativeDriver)
        d.w=S();state={'head':1.60,'torso':1.30};events=[]
        def nav(station):events.append('nav');yield 'NAV'
        def anchor(driver):
            events.append('anchor_start');yield 'ACTUAL_ANCHOR_INTERVAL'
            state.update(head=1.55,torso=1.25);events.append('anchor_complete')
        def markers(world):
            return (np.array([0,state['head'],0]),np.array([0,state['head'],.1]),
                    np.array([0,state['torso'],0]))
        class StopAtBend(Exception):pass
        def bend(driver,targets):
            self.assertEqual(events,['nav','anchor_start','anchor_complete'])
            self.assertAlmostEqual(targets['head_world'][1],1.55-.22)
            self.assertAlmostEqual(targets['upper_torso_world'][1],1.25-.06)
            raise StopAtBend
            yield
        d._station_nav=nav
        d._context=lambda phase,item:CareContext((0,state['head'],0),(0,0,1),(0,.8,.4))
        with patch('household_state_bench.hygiene_v2_native_driver.PHASES',{'WashFace':('face_wash_bent',)}), \
             patch('household_state_bench.hygiene_standing_care.prepare_standing_care',anchor), \
             patch('household_state_bench.hygiene_v2_motions._head_markers',markers), \
             patch('household_state_bench.hygiene_v2_native_driver.enter_basin_bend',bend):
            run=d._care('WashFace')
            self.assertEqual(next(run),'NAV')
            self.assertEqual(next(run),'ACTUAL_ANCHOR_INTERVAL')
            with self.assertRaises(StopAtBend):next(run)

    def test_floating_basin_start_rejects_before_any_fit_or_reset(self):
        records=[];human=S(base_pos=[0,0,0])
        world=S(np=np,actor=lambda uid:human,floor_at=lambda point:0.,runtime={'humanoid_urdf':'unused'})
        d=S(w=world,_reach_record=records.append,
            return_to_standing=lambda: self.fail('Bend must not undo measured anchor'))
        with patch('household_state_bench.native_family_pose._named_links',return_value={}), \
             patch('household_state_bench.native_family_pose._urdf_visual_boxes',return_value={}), \
             patch('household_state_bench.native_family_pose._feet_geometry',return_value=feet(.0587,.0509)), \
             patch('household_state_bench.native_family_pose._solve_fk') as fit:
            with self.assertRaisesRegex(UnsupportedMotion,'standing foot gate'):next(enter_basin_bend(d,{}))
            fit.assert_not_called()
        self.assertFalse(records[-1]['static_standing_gate'])

    def driver(self):
        records=[]
        w=S(np=np,tick=64,sim=S(get_world_time=lambda:6.4),events=[])
        return S(w=w,_reach_record=records.append,
                 _human_pose_measurement=lambda target:{'actual_joint_readback':[1,0,0,0]}),records

    def test_current_failure_distinguishes_target_from_feet_and_saves_raw_before_raise(self):
        for actual,current_feet,target_gate,foot_gate in (
                ([0,0,0],feet(.0587,.0509),True,False),
                ([.025001,0,0],feet(),False,True)):
            d,records=self.driver()
            with self.assertRaisesRegex(UnsupportedMotion,'original target/foot gate'):
                _require_current_care_gate(d,'face_wash_bent',0,np.zeros(3),np.array(actual),
                    current_feet,0.,stage='V2_PHASE_GATE_FAILED_BEFORE_YIELD',fit={'iterations':7})
            row=records[-1]
            self.assertEqual((row['target_gate'],row['standing_foot_gate']),(target_gate,foot_gate))
            self.assertEqual(row['actual'],actual);self.assertEqual(row['feet'],current_feet)
            self.assertEqual(row['standing_foot_limits_world_y'],[-.005,.04])
            self.assertEqual(row['actual_human_pose']['actual_joint_readback'],[1,0,0,0])
            self.assertFalse(row['workflow_committed'])

    def test_original_boundary_pass_and_postinterval_rejection_are_retained(self):
        d,records=self.driver()
        self.assertAlmostEqual(_require_current_care_gate(d,'face_wash_bent',0,np.zeros(3),
            np.array([.025,0,0]),feet(-.005,.04),0.,
            stage='V2_PHASE_GATE_FAILED_BEFORE_YIELD',fit={}),.025)
        self.assertEqual(records,[])
        with self.assertRaisesRegex(UnsupportedMotion,'Post-step'):
            _require_current_care_gate(d,'face_wash_bent',0,np.zeros(3),np.zeros(3),feet(0,.040001),0.,
                stage='V2_PHASE_GATE_FAILED_AFTER_INTERVAL',fit={})
        self.assertEqual(records[-1]['stage'],'V2_PHASE_GATE_FAILED_AFTER_INTERVAL')


if __name__=='__main__':unittest.main()
