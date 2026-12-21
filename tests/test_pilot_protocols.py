"""CPU tests for the two opt-in pilot protocols."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "benchmark/evaluation/pilot_20261221/operators"))
from kimi_guard_v2 import ask, inspect_public
from family_takeover import install, install_reach_margin
del sys.path[:2]


class GuardTest(unittest.TestCase):
    base = 'Complete static action catalog:\nSUPPLY_ITEM barbell\nRETURN_ITEM barbell\nWAIT\n'

    def check(self, outputs, expected, why, history=''):
        calls = []

        def gen(s, i):
            calls.append(s)
            return outputs[i]
        a = ask(self.base + history, gen)
        self.assertEqual(len(a), len(outputs))
        self.assertEqual(len(a), len(calls))
        self.assertEqual(a[0]['reason'], why)
        self.assertEqual(a[-1]['raw_text'], expected)
        self.assertTrue(all((s.startswith(self.base + history) for s in calls)))

    def test_invalid_recovers(self):
        for x in ('', '   ', 'WAIT\nWAIT', 'SUPPLY_ITEM cup', '["WAIT"]', 'WAIT\nI think...', '{"action":"WAIT"}', 'SUPPLY_ITEM barbell\nRETURN_ITEM barbell'):
            self.check([x, 'WAIT'], 'WAIT', 'INVALID_OUTPUT')

    def test_invalid_twice_is_never_forged_wait(self):
        self.check(['a', 'b'], 'b', 'INVALID_OUTPUT')

    def test_valid(self):
        for reply in ('WAIT', 'SUPPLY_ITEM barbell', '  WAIT\n'):
            self.check([reply], reply, None)

    def test_double_rejection_is_bounded(self):
        x = 'SUPPLY_ITEM barbell'
        hist = json.dumps([dict(action=x, success=False, outcome='PRECONDITION_REJECTED')])
        self.check([x, x], x, 'REPEAT_AFTER_REJECTION', hist)
        self.check([x, 'WAIT'], 'WAIT', 'REPEAT_AFTER_REJECTION', hist)
        self.check([x], x, None, json.dumps([dict(action=x, success=True, outcome='SUCCESS')]))

    def test_unrecognized_menu_is_infrastructure(self):
        with self.assertRaises(ValueError):
            inspect_public('missing')

class TransferTest(unittest.TestCase):

    def test_no_interference_or_implicit_movement(self):
        from types import SimpleNamespace as S
        choices = [dict(kind='SupplyBag', object_id='suitcase', destination='active_bag_slot')]
        slots = dict(active_bag_slot=None, bag_waiting_slot='suitcase')
        active = False
        f = S(private_next_step=lambda: dict(kind='Wait'), _slots=slots, _activity=None, _active_bag=None, _busy=lambda actor: active, enabled_human_choices=lambda: choices, current_progress=lambda: dict(slots=slots.copy()))
        tr = S(flow=f, model_requests=64, max_decisions=64, robot_feedback=[None] * 64, passive_tail_started_tick=None, w=S(tick=1234, write=lambda *args: None))
        install(tr)

        def expect_wait():
            self.assertEqual(f.private_next_step()['kind'], 'Wait')
        expect_wait()
        tr.passive_tail_started_tick = 1220
        active = True
        expect_wait()
        active = False
        f._activity = {'kind': 'FinishBag'}
        expect_wait()
        f._activity = None
        slots['active_bag_slot'] = 'backpack'
        expect_wait()
        slots['active_bag_slot'] = None
        slots['bag_waiting_slot'] = 'toiletry_bag'
        expect_wait()
        slots['bag_waiting_slot'] = 'suitcase'
        choice = choices.pop()
        expect_wait()
        choices.append(choice)
        self.assertEqual(f.private_next_step(), choice)
        self.assertEqual(f.private_next_step(), choice)
        self.assertEqual(len(tr.bag_takeovers), 1)
        self.assertIsNone(slots['active_bag_slot'])
        self.assertEqual(slots['bag_waiting_slot'], 'suitcase')
        with self.assertRaises(ValueError):
            install(tr)

    def test_reach_margin_scoped_to_tail(self):
        space = {'optimistic_human_table_reach': lambda d, **kw: dict(accepted=d < 1, optimistic_required_m=d)}
        exec('def candidate(self,d):return optimistic_human_table_reach(d,body_motion=True)', space)

        class T:
            bag_takeovers = []
            passive_tail_started_tick = None
            route_transport_destination = begin_transport_putdown = space['candidate']
        t = install_reach_margin(T())
        self.assertTrue(t.route_transport_destination(0.92)['accepted'])
        t.passive_tail_started_tick = 1033
        self.assertFalse(t.route_transport_destination(0.92)['accepted'])
        self.assertTrue(t.route_transport_destination(0.6)['accepted'])
        self.assertFalse(t.begin_transport_putdown(1.1)['accepted'])
        self.assertTrue(T().route_transport_destination(0.92)['accepted'])
