"""Recipient-specific care routing; CPU coroutine boundaries, no native proof."""
from types import SimpleNamespace as S
from unittest.mock import patch
import unittest

from household_state_bench.hygiene_v2_native_driver import EveningCareNativeDriver
from household_state_bench.hygiene_v2_workflow import MAP,STATION


class StopBeforePhase(Exception):pass


def routed_phase(work,phase,item):
    d=EveningCareNativeDriver.__new__(EveningCareNativeDriver);events=[]
    anchor=[9.,8.,7.];grip=[1.,2.,3.]
    d.w=S(region={'brush_rest_home':{'anchor':anchor}},sim=S(get_world_time=lambda:0.))
    d.actions={};d.grip=lambda current:grip
    def nav(uid,target,region):
        events.append(('nav',uid,list(target),region));yield 'ACTUAL_NAV_INTERVAL'
    def reach(uid,target):events.append(('reach',uid,list(target)));yield 'ACTUAL_REACH_INTERVAL'
    def station(name):events.append(('station',name));yield 'ACTUAL_STATION_INTERVAL'
    d.nav=nav;d.reach=reach;d._station_nav=station
    d.acquire=lambda uid,current,operation:events.append(('acquire',uid,current,operation))
    d._context=lambda current,current_item:('actual_context',current,current_item)
    def care(driver,current,context,*,item,sample_count):
        events.append(('phase',current,item,context));raise StopBeforePhase
        yield
    d.counts={phase:12}
    with patch('household_state_bench.hygiene_v2_native_driver.PHASES',{work:(phase,)}), \
         patch('household_state_bench.hygiene_v2_native_driver.execute_care_phase',care):
        with unittest.TestCase().assertRaises(StopBeforePhase):list(d._care(work))
    return events,anchor,grip


class DispensingApproachTests(unittest.TestCase):
    def test_paste_dispensing_retains_actual_acquisition_approach_without_basin_return(self):
        events,anchor,grip=routed_phase('BrushTeeth','toothpaste_dispense','toothpaste')
        self.assertEqual(events[0],('nav',1,grip,MAP['toothpaste'][1]))
        self.assertEqual(events[2],('acquire',1,'toothpaste','human_tool_use'))
        self.assertEqual([e for e in events if e[0]=='nav'],[('nav',1,grip,MAP['toothpaste'][1])])
        self.assertFalse(any(e[0]=='station' for e in events))
        self.assertEqual(events[-1],('phase','toothpaste_dispense','toothpaste',
                                   ('actual_context','toothpaste_dispense','toothpaste')))

    def test_body_relative_held_phases_keep_their_existing_station_route(self):
        for work,phase,item in (
                ('BrushTeeth','brush_strokes','toothbrush'),('BrushTeeth','rinse','rinse_cup'),
                ('ShampooHair','shampoo_dispense','shampoo'),
                ('TowelDry','towel_face_dry','face_towel'),('TowelDry','towel_hair_dry','face_towel'),
                ('BlowDryHair','hair_dry_sweep','hairdryer')):
            with self.subTest(phase=phase):
                events,anchor,grip=routed_phase(work,phase,item)
                self.assertEqual(events[0],('nav',1,grip,MAP[item][1]))
                self.assertEqual(events[2],('acquire',1,item,'human_tool_use'))
                self.assertEqual(events[3],('station',STATION[work]))
                self.assertFalse(any(e[0]=='nav' and e[2]==anchor for e in events))
                self.assertEqual(events[-1][1:3],(phase,item))


if __name__=='__main__':unittest.main()
