"""Only new access-queue boundaries, using no simulator or native FK."""
from pathlib import Path
from types import SimpleNamespace
import unittest
import uuid
from household_state_bench.hygiene_spatial_access_v1 import SpatialAccess
from household_state_bench.hygiene_workflow import HygieneWorkflow,ITEMS,MAP,ContractError

E=[0.,0.,0.];P=[2.,0.,0.];H=[.4,0.,0.];Y=[0.,0.,2.]

class Actor:
    def __init__(self,p):self.base_pos=list(p);self.params=SimpleNamespace(ee_links=[0])
    def ee_transform(self,index):return SimpleNamespace(translation=list(self.base_pos))

class Driver:
    def __init__(self):
        out=Path('build/access_repair_unit')/uuid.uuid4().hex;out.mkdir(parents=True)
        self.actors={0:Actor(P),1:Actor(Y)}
        self.w=SimpleNamespace(out=out,tick=0,actor=lambda u:self.actors[u],sim=SimpleNamespace(get_world_time=lambda:0.),region={k:{'anchor':E} for row in MAP.values() for k in row})
        self.flow=HygieneWorkflow(dict(zip(ITEMS,range(6))));self.events=[];self.jobs={};self.actions={0:'WAIT',1:'WAIT'};self.access={0:None,1:None}
        self.robot_job=('SUPPLY_ITEM toothpaste',0);self.feedbacks=[];self.motor_calls=0
    def event(self,kind,**data):self.events.append(dict(kind=kind,**data))
    def grip(self,item):return [10.,0.,0.] if item=='face_towel' else E
    def all_grasps(self):return [(u,0,SimpleNamespace(is_grasped=False)) for u in (0,1)]
    def feedback(self,*args):self.feedbacks.append(args)
    def transport(self,*args):self.motor_calls+=1;yield

class Access(SpatialAccess):
    def goal(self,uid,target,region):return list(target)
    def region_points(self,region,target):return [list(target),list(target)]
    def route_clear(self,recipient,other):return True
    def clear(self,uid,points,recipient=None,purpose='post_release_clear'):
        self.d.actors[uid].base_pos=list(P if uid==0 else Y)
        self.event('TEST_CLEAR_LOGIC_ONLY',uid=uid)
        if False:yield

class AccessBoundaries(unittest.TestCase):
    def setUp(self):self.d=Driver();self.s=Access(self.d)
    def test_pure_precondition_does_not_create_item_or_work_claim(self):
        before=(dict(self.d.flow.claims),dict(self.d.flow.transports),list(self.d.flow.events))
        self.assertEqual(self.d.flow.check_transport('robot','SUPPLY_ITEM','toothpaste'),'oral_prep_stage')
        self.assertEqual(before,(self.d.flow.claims,self.d.flow.transports,self.d.flow.events))
        self.d.flow.begin_transport('robot','SUPPLY_ITEM','toothpaste')
        with self.assertRaises(ContractError):self.d.flow.check_transport('human','SUPPLY_ITEM','toothpaste')
    def test_waiting_current_request_has_no_tool_claim_and_idle_occupant_is_cleared(self):
        self.d.actors[1].base_pos=list(H)
        job=self.s.queue_transport(0,'SUPPLY_ITEM','toothpaste')
        self.assertEqual(self.d.flow.claims,{})
        self.s.pump();self.assertIn(1,self.s.clear_jobs);self.assertEqual(self.s.owners,{})
        self.assertEqual(self.d.flow.claims,{})
        try:next(self.s.clear_jobs[1])
        except StopIteration:del self.s.clear_jobs[1]
        self.s.pump();self.assertIn(0,self.s.owners)
    def test_different_current_station_names_follow_fifo_for_physical_alias(self):
        first=self.s.request(0,[E],E,'oral_prep_stage');second=self.s.request(1,[E],E,'brush_rest_home')
        self.s.pump();self.assertTrue(first.granted);self.assertFalse(second.granted)
    def test_stale_queued_transport_returns_rejection_without_env_error_or_motor_call(self):
        self.d.jobs[0]=self.s.queue_transport(0,'SUPPLY_ITEM','toothpaste')
        self.d.flow.support['toothpaste']='oral_prep_stage'
        self.s.step_jobs()
        self.assertEqual(self.d.motor_calls,0);self.assertEqual(len(self.d.feedbacks),1)
        self.assertIs(self.d.feedbacks[0][1],False);self.assertIsNone(self.d.robot_job)
        self.assertTrue(self.s.idle());self.assertEqual(self.d.flow.claims,{})
    def test_reentrant_scope_does_not_release_outer_work_owner(self):
        outer=self.s.request(1,[E],E,'current_work');self.s.pump()
        inner=self.s.request(1,[E],E,'transport');self.assertTrue(inner.granted);self.assertEqual(outer.depth,2)
        list(self.s.release(inner));self.assertIs(self.s.owners[1],outer);self.assertEqual(outer.depth,1)
    def test_busy_owner_is_not_preempted(self):
        outer=self.s.request(1,[E],E,'current_work');self.s.pump();self.d.flow.human_work='BrushTeeth'
        other=self.s.request(0,[E],E,'transport');self.s.pump()
        self.assertFalse(other.granted);self.assertNotIn(1,self.s.clear_jobs);self.assertIs(self.s.owners[1],outer)
    def test_far_source_fetch_does_not_take_destination_lease_during_human_work(self):
        work=self.s.request(1,[E],E,'current_work');self.s.pump();self.d.flow.human_work='BrushTeeth'
        job=self.s.queue_transport(0,'SUPPLY_ITEM','face_towel');pending=self.s.queue[0]
        self.assertTrue(all(p[0]==10. for p in pending.points));self.s.pump()
        self.assertTrue(pending.granted);self.assertIn(0,self.s.owners);self.assertIn(1,self.s.owners)
    def test_terminal_idle_is_false_with_queue_owner_or_clear_job(self):
        self.assertTrue(self.s.idle());ticket=self.s.request(0,[E],E,'transport');self.assertFalse(self.s.idle())
        self.s.pump();self.assertFalse(self.s.idle());list(self.s.release(ticket));self.assertTrue(self.s.idle())
        self.s.clear_jobs[1]=iter(());self.assertFalse(self.s.idle())

if __name__=='__main__':unittest.main()
