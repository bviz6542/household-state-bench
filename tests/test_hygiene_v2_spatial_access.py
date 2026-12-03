"""New V2 physical-authority counterexamples; CPU doubles, not native proof."""
from types import SimpleNamespace
from pathlib import Path
import json
import unittest

from household_state_bench.hygiene_v2_spatial_access import EveningCareSpatialAccess, region_room
from household_state_bench.hygiene_v2_workflow import EveningCareWorkflow, ITEMS


def setup():
    f=EveningCareWorkflow(dict(zip(ITEMS,range(100,109))))
    actors={0:SimpleNamespace(base_pos=[-5.,0.,0.]),1:SimpleNamespace(base_pos=[5.,0.,0.])}
    clocks={'time':0.};events=[];managers={u:SimpleNamespace(is_grasped=False,snap_idx=None) for u in (0,1)}
    w=SimpleNamespace(tick=0,actor=lambda uid:actors[uid],np=SimpleNamespace(asarray=lambda x:x),
        sim=SimpleNamespace(get_world_time=lambda:clocks['time']),
        plan={'spatial_standby_floor_world_m':{'bathroom_1':{'0':[-3.,0.,0.],'1':[3.,0.,0.]},
                                               'bedroom_1':{'0':[13.,0.,0.],'1':[16.,0.,0.]}}})
    d=SimpleNamespace(w=w,flow=f,access={0:None,1:None},jobs={},actions={0:'WAIT',1:'WAIT'},
        event=lambda kind,**fields:events.append(dict(kind=kind,**fields)),
        all_grasps=lambda:[(u,0,managers[u]) for u in (0,1)])
    w.layout={'regions':{'linen_storage':{'parent_id':'shelf'},'basin_towel_stage':{'parent_id':'counter'}},
              'added_context_candidates':{'shelf':{'room':'bedroom_1'}},
              'existing_context':{'counter':{'room':'bathroom_1'}}}
    def nav(uid,target,region):
        actors[uid].base_pos=list(target);yield
    d.nav=nav
    s=EveningCareSpatialAccess(d);s.route_assessment=lambda ticket,other:dict(status='CLEAR');d.spatial=s
    def advance():w.tick+=1;clocks['time']+=.1
    return d,s,actors,managers,events,advance


class SpatialBoundaryTests(unittest.TestCase):
    def test_idle_basin_human_really_yields_for_current_towel_handoff(self):
        d,s,actors,managers,events,advance=setup()
        d.flow.begin_transport('robot','SUPPLY_ITEM','face_towel')
        d.flow.acknowledge_grasp('robot','face_towel',104,actual_grasp_id=104,grip_motion_verified=True)
        managers[0].is_grasped=True;managers[0].snap_idx=104
        actors[1].base_pos=[.1,0.,0.]
        t=s.request(0,[[0.,0.,0.]],[0.,0.,0.],'transport','bathroom_1',item='face_towel')
        s.pump();self.assertFalse(t.granted);self.assertIn(1,s.clear_jobs)
        s.step_jobs();advance()  # actual nav is a CPU double with one control interval
        self.assertEqual(actors[1].base_pos,[3.,0.,0.]);self.assertFalse(t.granted)
        s.step_jobs();s.pump()
        self.assertTrue(t.granted);self.assertEqual(managers[0].snap_idx,104)
        self.assertEqual(d.flow.hands['robot'],'face_towel');self.assertIsNone(d.flow.active_work)
        self.assertTrue(any(r['kind']=='v2_spatial_real_clear_ack' for r in events))

    def test_active_personal_care_is_never_preempted(self):
        d,s,actors,managers,events,advance=setup();actors[1].base_pos=[0.,0.,0.]
        d.flow.begin_work('WashFace','basin')
        t=s.request(0,[[0.,0.,0.]],[0.,0.,0.],'transport','bathroom_1',item='face_towel')
        s.pump();self.assertFalse(t.granted);self.assertFalse(s.clear_jobs)
        with self.assertRaisesRegex(RuntimeError,'preempt'):
            next(s.clear(1,[[0.,0.,0.]],'bathroom_1'))
        self.assertEqual(actors[1].base_pos,[0.,0.,0.])

    def test_disjoint_bedroom_fetch_is_not_global_serialized_by_basin_owner(self):
        d,s,actors,managers,events,advance=setup()
        basin=s.request(1,[[0.,0.,0.]],[0.,0.,0.],'work','bathroom_1',work='WashFace')
        basin.granted=True;s.queue.remove(basin);s.owners[1]=basin;d.flow.begin_work('WashFace','basin')
        actors[1].base_pos=[0.,0.,0.]
        fetch=s.request(0,[[10.,0.,0.]],[10.,0.,0.],'transport','bedroom_1',item='face_towel')
        s.route_assessment=lambda ticket,other:dict(status='OTHER_ACTOR_BLOCKED')  # existing dynamic motor handles it
        s.pump();self.assertTrue(fetch.granted);self.assertIs(s.owners[1],basin)
        self.assertFalse(s.clear_jobs)

    def test_overlapping_queued_requests_are_fifo_without_work_or_item_claims(self):
        d,s,actors,managers,events,advance=setup()
        first=s.request(0,[[0.,0.,0.]],[0.,0.,0.],'transport','bathroom_1',item='face_towel')
        second=s.request(1,[[.2,0.,0.]],[.2,0.,0.],'work','bathroom_1',work='WashFace')
        self.assertFalse(d.flow.claims);self.assertIsNone(d.flow.active_work)
        s.pump();self.assertTrue(first.granted);self.assertFalse(second.granted)
        with self.assertRaises(StopIteration):next(s.release(first))
        s.pump();self.assertTrue(second.granted);self.assertFalse(d.flow.claims)

    def test_new_transport_claim_occurs_only_after_current_physical_grant(self):
        d,s,actors,managers,events,advance=setup()
        d.grip=lambda item:[0.,0.,0.];d.w.region={'basin_towel_stage':{'anchor':[10.,0.,0.]}}
        s.points=lambda region,target:[list(target)];s.goal=lambda uid,target,region:list(target)
        observed=[]
        def primitive(uid,action,item,target):
            observed.append(dict(claim=d.flow.claims[item],has_source_owner=uid in s.owners));yield
        d.transport=primitive
        job=s.queue_transport(0,'SUPPLY_ITEM','face_towel')
        self.assertFalse(d.flow.claims)
        next(job);self.assertFalse(d.flow.claims)
        s.pump();self.assertFalse(d.flow.claims)
        next(job)
        self.assertEqual(observed,[dict(claim='robot',has_source_owner=True)])
        self.assertEqual(d.flow.claims,{'face_towel':'robot'})
        job.close()

    def test_far_source_with_current_waiter_releases_after_real_clear_before_destination_wait(self):
        d,s,actors,managers,events,advance=setup();actors[0].base_pos=[0.,0.,0.]
        d.flow.begin_transport('robot','SUPPLY_ITEM','face_towel')
        d.flow.acknowledge_grasp('robot','face_towel',104,actual_grasp_id=104,grip_motion_verified=True)
        managers[0].is_grasped=True;managers[0].snap_idx=104
        t=s.request(0,[[0.,0.,0.]],[0.,0.,0.],'transport','bedroom_1',item='face_towel',action='SUPPLY_ITEM')
        t.granted=True;s.queue.remove(t);s.owners[0]=t
        waiter=s.request(1,[[0.,0.,0.]],[0.,0.,0.],'work','bedroom_1',work='ChangeClothes')
        context=dict(ticket=t,target='basin_towel_stage',separate=True,phase='source',
            destination_points=[[20.,0.,0.]],destination_goal=[20.,0.,0.])
        s.transfers[0]=context
        transition=s.before_nav(0,'basin_towel_stage');next(transition)
        self.assertIs(s.owners[0],t);self.assertEqual(actors[0].base_pos,[13.,0.,0.])
        advance();next(transition)
        self.assertNotIn(0,s.owners);self.assertEqual(context['phase'],'destination')
        self.assertEqual(len(s.queue),2);self.assertEqual(s.queue[-1].points,[[20.,0.,0.]])
        self.assertEqual(managers[0].snap_idx,104);self.assertEqual(d.flow.claims['face_towel'],'robot')
        transition.close()

    def test_clear_fails_if_native_held_id_changes(self):
        d,s,actors,managers,events,advance=setup();actors[1].base_pos=[0.,0.,0.]
        managers[1].is_grasped=True;managers[1].snap_idx=104
        gen=s.clear(1,[[0.,0.,0.]],'bathroom_1');next(gen);advance();managers[1].snap_idx=105
        with self.assertRaisesRegex(RuntimeError,'same-ID'):next(gen)

    def test_human_work_claim_waits_for_its_physical_workstation_grant(self):
        d,s,actors,managers,events,advance=setup()
        d.w.layout={'stations':{'basin':{'room':'bathroom_1'}}}
        d.w.resolved_layout={'stations':{'basin':{'facing_target_world_m':[0.,0.,0.]}}}
        d.grip=lambda item:[0.,0.,0.]
        s.points=lambda region,target:[list(target)];s.goal=lambda uid,target,region:list(target)
        observed=[]
        def actual_work(work):
            observed.append(s.owns_work(work));d.flow.begin_work(work,'basin');yield
        d.human_work=actual_work
        job=s.queue_work('WashFace');self.assertFalse(d.flow.claims)
        next(job);self.assertFalse(d.flow.claims);self.assertIsNone(d.flow.active_work)
        s.pump();self.assertFalse(d.flow.claims)
        next(job);self.assertEqual(observed,[True]);self.assertEqual(d.flow.active_work,'WashFace')
        self.assertEqual(d.flow.claims,{'face_cleanser':'human_work'})
        job.close()

    def test_no_waiter_keeps_basin_pose_and_next_same_actor_work_has_no_standby_walk(self):
        d,s,actors,managers,events,advance=setup();actors[1].base_pos=[0.,0.,0.]
        current=s.request(1,[[0.,0.,0.]],[0.,0.,0.],'work','bathroom_1',work='WashFace')
        current.granted=True;s.queue.remove(current);s.owners[1]=current
        with self.assertRaises(StopIteration):next(s.release(current))
        self.assertEqual(actors[1].base_pos,[0.,0.,0.]);self.assertEqual(d.w.tick,0)
        self.assertFalse(s.clear_jobs)
        ended=[r for r in events if r['kind']=='v2_spatial_physical_zone_released'][-1]
        self.assertFalse(ended['physical_zone_free']);self.assertTrue(ended['lease_ended_not_occupancy_free_claim'])
        nextwork=s.request(1,[[0.,0.,0.]],[0.,0.,0.],'work','bathroom_1',work='ShampooHair')
        s.pump();self.assertTrue(nextwork.granted);self.assertFalse(s.clear_jobs)
        self.assertEqual(actors[1].base_pos,[0.,0.,0.]);self.assertEqual(d.w.tick,0)

    def test_later_actual_conflicting_request_yields_the_physically_present_idle_person(self):
        d,s,actors,managers,events,advance=setup();actors[1].base_pos=[0.,0.,0.]
        current=s.request(1,[[0.,0.,0.]],[0.,0.,0.],'work','bathroom_1',work='BrushTeeth')
        current.granted=True;s.queue.remove(current);s.owners[1]=current
        with self.assertRaises(StopIteration):next(s.release(current))
        request=s.request(0,[[0.,0.,0.]],[0.,0.,0.],'transport','bathroom_1',item='face_towel')
        s.pump();self.assertFalse(request.granted);self.assertIn(1,s.clear_jobs)
        s.step_jobs();advance();s.step_jobs();s.pump()
        self.assertTrue(request.granted);self.assertEqual(actors[1].base_pos,[3.,0.,0.])

    def test_source_exit_without_current_waiter_uses_natural_departure_not_standby(self):
        d,s,actors,managers,events,advance=setup();actors[0].base_pos=[0.,0.,0.]
        d.flow.begin_transport('robot','SUPPLY_ITEM','face_towel')
        d.flow.acknowledge_grasp('robot','face_towel',104,actual_grasp_id=104,grip_motion_verified=True)
        managers[0].is_grasped=True;managers[0].snap_idx=104
        source=s.request(0,[[0.,0.,0.]],[0.,0.,0.],'transport','bedroom_1',item='face_towel',action='SUPPLY_ITEM')
        source.granted=True;s.queue.remove(source);s.owners[0]=source
        context=dict(ticket=source,target='basin_towel_stage',separate=True,phase='source',
            destination_points=[[20.,0.,0.]],destination_goal=[20.,0.,0.])
        s.transfers[0]=context
        transition=s.before_nav(0,'basin_towel_stage');next(transition)
        self.assertEqual(actors[0].base_pos,[0.,0.,0.]);self.assertEqual(d.w.tick,0)
        self.assertEqual(context['phase'],'destination');self.assertNotIn(0,s.owners)
        self.assertEqual(managers[0].snap_idx,104);self.assertEqual(d.flow.hands['robot'],'face_towel')
        self.assertFalse(any(r['kind']=='v2_spatial_real_clear_started' for r in events))
        ended=[r for r in events if r['kind']=='v2_spatial_lease_ended_without_unrequested_standby_walk'][-1]
        self.assertTrue(ended['natural_destination_departure_pending']);self.assertFalse(ended['physical_zone_free'])
        transition.close()

    def test_actual_layout_room_binds_hamper_to_laundry_not_bathroom(self):
        path=Path(__file__).resolve().parents[1]/'benchmark/scenarios/after_work_hygiene_v2/layout_candidate.json'
        layout=json.loads(path.read_text(encoding='utf-8'))
        self.assertEqual(region_room(layout,'used_towel_receiver'),'laundryroom_1')
        self.assertEqual(region_room(layout,'brush_rest_home'),'bathroom_1')
        self.assertEqual(region_room(layout,'linen_storage'),'bedroom_1')


if __name__=='__main__':unittest.main()
