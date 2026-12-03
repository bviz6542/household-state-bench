"""Current work must preempt idle travel without serializing the partner."""
from types import SimpleNamespace as NS
import unittest

import numpy as np

from household_state_bench.native_family_livingroom import LivingroomReference


class IdleTravelTests(unittest.TestCase):
    def reference(self, human_choice=None, complete=False):
        ref=LivingroomReference.__new__(LivingroomReference)
        ref.jobs={};ref.human_standby_settled=False;ref.robot_client=None;ref.idle_seated_pose=None
        ref.records=[];ref.started=[]
        ref.event=lambda kind,**row:ref.records.append((kind,row))
        ref.require=lambda condition,message:None if condition else (_ for _ in ()).throw(RuntimeError(message))
        ref.flow=NS(private_next_step=lambda:human_choice or {'kind':'Wait'},
                    current_progress=lambda:{'complete':complete},private_audit_log=lambda:[])
        human=NS(base_pos=np.asarray([0.,0.,0.]))
        gm=NS(is_grasped=False)
        ref.w=NS(np=np,tick=10,seat_world=np.asarray([2.,0.,0.]),
                 actor=lambda uid:human,grasp=lambda uid:gm)
        ref.route=lambda uid,target:[human.base_pos.copy(),np.asarray(target).copy()]
        ref._robot_choice=lambda:None
        ref.leave_seat_for_transport=lambda:None
        ref.standing_reset=lambda:ref.started.append('standing')
        def start(uid,kind,key):
            ref.started.append((uid,kind,key))
            ref.jobs[uid]={'kind':kind,'key':key,'phase':'approach','held':False}
        ref.start_transport_for=start
        return ref

    def test_idle_return_is_real_travel_without_a_task_claim(self):
        ref=self.reference()
        self.assertTrue(ref.start_human_work_standby())
        self.assertEqual(ref.jobs[1]['kind'],'ReturnToWork')
        np.testing.assert_array_equal(ref.jobs[1]['points'][-1],[2.,0.,0.])
        self.assertEqual(ref.started,[])
        self.assertFalse(ref.records[-1][1]['task_claim'])

    def test_current_terminal_does_not_start_an_extra_return(self):
        ref=self.reference(complete=True)
        self.assertFalse(ref.start_human_work_standby())
        self.assertEqual(ref.jobs,{})

    def test_seated_wait_does_not_make_the_human_stand_and_walk_again(self):
        ref=self.reference();ref.idle_seated_pose=object()
        ref.route=lambda *args:(_ for _ in ()).throw(AssertionError('Already seated'))
        self.assertFalse(ref.start_human_work_standby())
        self.assertEqual(ref.jobs,{})

    def test_new_useful_work_interrupts_idle_return_from_actual_position(self):
        ref=self.reference({'kind':'SupplyItem','object_id':'reading_book'})
        ref.jobs[1]={'kind':'ReturnToWork','phase':'walk_to_work_standby','held':False}
        ref.schedule()
        self.assertEqual(ref.started,[(1,'SupplyItem','reading_book')])
        self.assertEqual(ref.jobs[1]['kind'],'SupplyItem')

    def test_robot_dispatch_does_not_wait_for_human_return_or_seating(self):
        ref=self.reference()
        ref.jobs[1]={'kind':'ReturnToWork','phase':'walk_to_work_standby','held':False}
        ref._robot_choice=lambda:{'kind':'SupplyItem','object_id':'reading_book'}
        ref.schedule()
        self.assertEqual(ref.started,[(0,'SupplyItem','reading_book')])
        self.assertEqual(ref.jobs[1]['kind'],'ReturnToWork')

    def test_return_remains_active_until_actual_route_completion(self):
        ref=self.reference();ref.start_human_work_standby()
        results=iter([False,True])
        ref.move=lambda uid,points:next(results)
        self.assertFalse(ref.advance_human_work_standby(ref.jobs[1]))
        self.assertFalse(ref.human_standby_settled)
        self.assertTrue(ref.advance_human_work_standby(ref.jobs[1]))
        self.assertTrue(ref.human_standby_settled)
        self.assertEqual(ref.started,['standing'])

    def test_held_object_is_not_silently_taken_into_idle_return(self):
        ref=self.reference();ref.w.grasp(1).is_grasped=True
        with self.assertRaisesRegex(RuntimeError,'empty human hand'):
            ref.start_human_work_standby()
        self.assertEqual(ref.jobs,{})


if __name__=='__main__':unittest.main()
