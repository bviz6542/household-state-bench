"""V2 current-intent FIFO leases; imports execute no SDK, Env or model.

Physical access is granted before the new workflow's object/work claim. Only
overlapping measured approach footprints serialize. No old workflow aliases,
private future order, object teleport, forced work interruption or global room
mutex is used. Actual navigation and same-ID native evidence remain mandatory.
"""
import copy
from dataclasses import dataclass
import math

from .hygiene_v2_workflow import ContractError, NEEDS, MAP, STATION


def distance(a,b):
    return math.hypot(float(a[0])-float(b[0]),float(a[2])-float(b[2]))


def overlaps(a,b,radius=.45):
    return any(distance(p,q)<2*radius for p in a for q in b)


def outside(position,points,radius=.45):
    return all(distance(position,p)>=radius for p in points)


def region_room(layout,region):
    """Resolve the declared parent chain, never guess room from item/use role."""
    current=layout['regions'][region]['parent_id'];seen=set()
    while current not in seen:
        seen.add(current)
        rooms={table[current]['room'] for name in
               ('existing_context','added_context_candidates','retained_fixture_candidates')
               for table in (layout.get(name,{}),) if current in table and table[current].get('room')}
        if len(rooms)>1:raise ValueError('Conflicting declared parent rooms: '+current)
        if rooms:return rooms.pop()
        row=layout.get('fixture_declarations',{}).get(current,{})
        if row.get('room'):return row['room']
        if 'parent_id' not in row:break
        current=row['parent_id']
    raise ValueError('No declared current parent room for region: '+region)


def layout_rooms(layout):
    physical=(region_room(layout,r) for r in layout['regions'] if r!='human_worn_semantic')
    return set(physical)|{row['room'] for row in layout['stations'].values()}


def transport_intent(flow,uid,action,item):
    """Run the exact new public guard on a pure copy; create no actual claim."""
    target=copy.deepcopy(flow).begin_transport('human' if uid else 'robot',action,item)
    return dict(source=flow.support[item],target=target)


@dataclass
class Ticket:
    seq:int
    uid:int
    points:list
    goal:list
    kind:str
    room:str
    item:object=None
    action:object=None
    work:object=None
    granted:bool=False


class EveningCareSpatialAccess:
    def __init__(self,driver):
        self.d=driver;self.w=driver.w;self.queue=[];self.owners={};self.clear_jobs={}
        self.transfers={};self.clearing=set();self.sequence=0;self.radius=.45

    def event(self,kind,**fields):
        self.d.event('v2_spatial_'+kind,not_model_input=True,**fields)

    def goal(self,uid,target,region):
        from .hygiene_actor_routes import connected_floor_approach
        w,np=self.w,self.w.np
        end=np.asarray(target)+np.asarray(w.layout['approach_offsets_m'][region][str(uid)])
        request,snap,island=connected_floor_approach(w.sim.pathfinder,w.mn.Vector3,end,np.asarray(w.actor(uid).base_pos))
        result=[float(v) for v in snap]
        self.event('current_approach_read',uid=uid,region=region,requested_world=list(request),
            actual_goal=result,current_island=island,read_only_navmesh_projection=True)
        return result

    def points(self,region,target):
        return [self.goal(int(uid),target,region) for uid in self.w.layout['approach_offsets_m'][region]]

    def request(self,uid,points,goal,kind,room,**fields):
        if uid in self.owners or any(t.uid==uid for t in self.queue):
            raise RuntimeError('One active/queued physical zone per actor; no undeclared nested access')
        if not points:raise RuntimeError('Nonempty measured physical approach footprint required')
        t=Ticket(self.sequence,uid,copy.deepcopy(points),list(goal),kind,room,**fields);self.sequence+=1
        self.queue.append(t)
        self.event('intent_queued_before_item_or_work_claim',uid=uid,ticket=t.seq,lease_kind=kind,
            item=t.item,work=t.work,points=t.points,current_claims=dict(self.d.flow.claims))
        return t

    def acquire(self,t):
        while not t.granted:
            self.d.actions[t.uid]='WAIT current physical zone access'
            yield

    def held(self):
        return [dict(uid=u,index=i,native_id=int(g.snap_idx) if g.is_grasped else None)
                for u,i,g in self.d.all_grasps()]

    def route_assessment(self,t,other):
        from .hygiene_actor_routes import plan_static_nav_route,route_geometry
        from .hygiene_reference import CONTROLS
        w=self.w;added=self.d.added_fixture_boxes()
        static=plan_static_nav_route(self.d,w.actor(t.uid).base_pos,t.goal,added)
        other_base=[float(v) for v in w.actor(other).base_pos]
        status=static['status'];geometry=None
        if status=='PASS_STATIC_ROUTE':
            geometry=route_geometry(static['path'],other_base,added,actor_radius=self.radius,
                fixture_radius=CONTROLS['added_fixture_clearance_m'])
            status=('CLEAR' if geometry['actor_clear'] else 'OTHER_ACTOR_BLOCKED') if geometry['fixture_clear'] else 'STATIC_FIXTURE_UNSUPPORTED'
        row=dict(status=status,static_route=static,geometry=geometry,other_uid=other,other_base=other_base)
        self.event('current_route_assessment',uid=t.uid,ticket=t.seq,**row)
        return row

    def route_clear(self,t,other):
        return self.route_assessment(t,other)['status']=='CLEAR'

    def require_static_route(self,assessment):
        if assessment['status'] not in ('CLEAR','OTHER_ACTOR_BLOCKED'):
            raise RuntimeError('Current static route unavailable; not an actor-yield cause: '+assessment['status'])

    def pump(self):
        for t in list(sorted(self.queue,key=lambda x:x.seq)):
            if t.uid in self.clear_jobs:continue
            if any(overlaps(o.points,t.points,self.radius) for o in self.owners.values()):continue
            if any(q.seq<t.seq and overlaps(q.points,t.points,self.radius) for q in self.queue):continue
            other=1-t.uid
            if other in self.clear_jobs:continue
            inside=not outside(self.w.actor(other).base_pos,t.points,self.radius)
            assessment=self.route_assessment(t,other);self.require_static_route(assessment)
            route_blocked=assessment['status']=='OTHER_ACTOR_BLOCKED'
            active_other=other in self.owners or (other==1 and self.d.flow.active_work is not None)
            if inside or (route_blocked and not active_other):
                # A measured ongoing work/transport owner cannot be displaced.
                if active_other:continue
                self.clear_jobs[other]=self.clear(other,t.points,t.room,recipient=t,purpose='idle_occupant_yield')
                continue
            t.granted=True;self.queue.remove(t);self.owners[t.uid]=t
            if self.d.access.get(t.uid) is not None:
                self.d.access[t.uid].update(physical_grant_pending=False,actual_physical_ticket=t.seq)
            self.event('physical_zone_granted',uid=t.uid,ticket=t.seq,lease_kind=t.kind,points=t.points,
                       current_claims=dict(self.d.flow.claims),held=self.held(),
                       disjoint_owner_route_conflict_delegated_to_safe_native_navigation=bool(route_blocked and active_other))

    def clear(self,uid,points,room,recipient=None,purpose='post_release_clear'):
        if uid==1 and self.d.flow.active_work is not None:
            raise RuntimeError('Cannot preempt current personal care for a yield')
        before=self.held();start=self.w.tick;clock=float(self.w.sim.get_world_time());self.clearing.add(uid)
        self.event('real_clear_started',uid=uid,purpose=purpose,room=room,held=before)
        moved=False
        try:
            before_route=self.route_assessment(recipient,uid) if recipient is not None else None
            if before_route is not None:self.require_static_route(before_route)
            route_blocked=before_route is not None and before_route['status']=='OTHER_ACTOR_BLOCKED'
            if not outside(self.w.actor(uid).base_pos,points,self.radius) or route_blocked:
                target=self.w.np.asarray(self.w.plan['spatial_standby_floor_world_m'][room][str(uid)])
                if route_blocked and [float(v) for v in self.w.actor(uid).base_pos]==[float(v) for v in target]:
                    self.event('already_at_declared_standby_route_blocked',uid=uid,recipient_ticket=recipient.seq,
                        actual_base=list(self.w.actor(uid).base_pos),declared_standby=list(target),task_credit=False)
                    raise RuntimeError('Declared standby still blocks actual current route: OTHER_ACTOR_BLOCKED_AT_DECLARED_STANDBY')
                yield from self.d.nav(uid,target,'spatial_standby:'+room);moved=True
            if not outside(self.w.actor(uid).base_pos,points,self.radius):
                raise RuntimeError('Declared actual standby did not clear the current physical zone')
            after_route=self.route_assessment(recipient,uid) if recipient is not None else None
            if after_route is not None:
                self.require_static_route(after_route)
                if after_route['status']=='OTHER_ACTOR_BLOCKED':
                    raise RuntimeError('Declared standby still blocks actual current route: OTHER_ACTOR_BLOCKED')
            if [r for r in self.held() if r['uid']==uid] != [r for r in before if r['uid']==uid]:
                raise RuntimeError('Physical yield changed same-ID native ownership')
            after=float(self.w.sim.get_world_time())
            if moved and (self.w.tick<=start or after<=clock):
                raise RuntimeError('Actual clear navigation must include measured native intervals')
            self.event('real_clear_ack',uid=uid,purpose=purpose,start_tick=start,end_tick=self.w.tick,
                       native_before=clock,native_after=after,actual_base=list(self.w.actor(uid).base_pos),
                       native_held_ids_preserved=True,task_credit=False)
        finally:self.clearing.discard(uid)

    def release(self,t,*,source_exit=False,persistent_bed_rest=False):
        if self.owners.get(t.uid) is not t:raise RuntimeError('Actual physical-zone owner differs')
        if persistent_bed_rest:
            if t.kind!='work' or t.work!='Sleep' or not self.d.flow.resting_in_bed_verified:
                raise RuntimeError('Only verified final bed rest may retain its actual terminal pose')
            self.event('terminal_bed_rest_kept_in_place',uid=t.uid,ticket=t.seq,
                physical_bed_occupied=True,terminal_pose_not_displaced=True)
        else:
            waiter=next((q for q in sorted(self.queue,key=lambda x:x.seq) if overlaps(q.points,t.points,self.radius)),None)
            if waiter is not None:
                yield from self.clear(t.uid,t.points,t.room,recipient=waiter,
                    purpose='source_exit_for_current_waiter_while_same_ID_held' if source_exit else 'current_waiter_handoff_clear')
            else:
                # Ending an action's lease is not evidence that its floor area
                # became empty. Keep the person at the basin for another work;
                # a later real requester can trigger pump's idle-occupant yield.
                self.event('lease_ended_without_unrequested_standby_walk',uid=t.uid,ticket=t.seq,
                    actor_pose_unchanged_here=True,physical_zone_free=outside(self.w.actor(t.uid).base_pos,t.points,self.radius),
                    natural_destination_departure_pending=source_exit,
                    current_conflicting_request=False,task_credit=False)
        del self.owners[t.uid]
        self.event('physical_zone_released',uid=t.uid,ticket=t.seq,source_exit=source_exit,
                   actual_base=list(self.w.actor(t.uid).base_pos),held=self.held(),
                   lease_ended_not_occupancy_free_claim=True,
                   physical_zone_free=outside(self.w.actor(t.uid).base_pos,t.points,self.radius))

    def queue_transport(self,uid,action,item):
        intent=transport_intent(self.d.flow,uid,action,item)
        source,target=intent['source'],intent['target']
        source_points=self.points(source,self.d.grip(item));dest_points=self.points(target,self.w.region[target]['anchor'])
        separate=not overlaps(source_points,dest_points,self.radius)
        t=self.request(uid,source_points if separate else source_points+dest_points,
            self.goal(uid,self.d.grip(item),source),'transport',region_room(self.w.layout,source),item=item,action=action)
        context=dict(ticket=t,source=source,target=target,separate=separate,phase='source',
            destination_points=dest_points,destination_goal=self.goal(uid,self.w.region[target]['anchor'],target))
        return self.transport(uid,action,item,context)

    def transport(self,uid,action,item,context):
        t=context['ticket'];yield from self.acquire(t)
        try:
            now=transport_intent(self.d.flow,uid,action,item)
            if now!={'source':context['source'],'target':context['target']}:
                raise ContractError('Current transport source/target changed while physically queued')
            target=self.d.flow.begin_transport('human' if uid else 'robot',action,item)
        except ContractError as error:
            self.event('stale_current_transport_rejected',uid=uid,item=item,detail=str(error))
            yield from self.release(t);return
        self.transfers[uid]=context
        self.event('item_claim_after_physical_grant',uid=uid,item=item,ticket=t.seq,current_claim=self.d.flow.claims[item])
        try:
            yield from self.d.transport(uid,action,item,target)
            yield from self.release(context['ticket'])
        finally:self.transfers.pop(uid,None)

    def before_nav(self,uid,region):
        context=self.transfers.get(uid)
        if (uid in self.clearing or context is None or region!=context['target']
                or not context['separate'] or context['phase']!='source'):return
        yield from self.release(context['ticket'],source_exit=True)
        t=self.request(uid,context['destination_points'],context['destination_goal'],'transport',
            region_room(self.w.layout,context['target']),item=context['ticket'].item,action=context['ticket'].action)
        if self.d.access.get(uid) is not None:
            self.d.access[uid].update(physical_grant_pending=True,actual_physical_ticket=None)
        context.update(ticket=t,phase='destination');yield from self.acquire(t)

    def queue_work(self,work):
        if work not in self.d.flow.ready_works():raise ContractError('Work is not currently ready')
        station=STATION[work];name='station:'+station;row=self.w.resolved_layout['stations'][station]
        target=row['facing_target_world_m'];points=self.points(name,target)
        for item in NEEDS[work]:points+=self.points(MAP[item][1],self.d.grip(item))
        t=self.request(1,points,self.goal(1,target,name),'work',self.w.layout['stations'][station]['room'],work=work)
        return self.work(work,t)

    def work(self,work,t):
        yield from self.acquire(t)
        if work not in self.d.flow.ready_works():
            self.event('stale_current_work_rejected',uid=1,work=work);yield from self.release(t);return
        self.event('work_access_before_claim',uid=1,work=work,ticket=t.seq,current_claims=dict(self.d.flow.claims))
        yield from self.d.human_work(work)
        yield from self.release(t,persistent_bed_rest=work=='Sleep')

    def owns_work(self,work):
        t=self.owners.get(1)
        return t is not None and t.granted and t.kind=='work' and t.work==work

    def step_jobs(self):
        self.pump()
        for uid in (0,1):
            source=self.clear_jobs if uid in self.clear_jobs else self.d.jobs
            if uid not in source:continue
            try:next(source[uid])
            except StopIteration:
                del source[uid]
                if uid not in self.d.jobs:self.d.actions[uid]='WAIT';self.d.access[uid]=None

    def idle(self):
        return not self.queue and not self.owners and not self.clear_jobs and not self.transfers

    def snapshot(self):
        return dict(owners={str(u):dict(ticket=t.seq,points=t.points,kind=t.kind,item=t.item,work=t.work) for u,t in self.owners.items()},
            queue=[dict(ticket=t.seq,uid=t.uid,points=t.points,kind=t.kind,item=t.item,work=t.work) for t in self.queue],
            clear_jobs=list(self.clear_jobs),active_work=self.d.flow.active_work,current_claims=dict(self.d.flow.claims),
            same_ID_held=self.held(),authority_idle_is_not_physical_empty_claim=True,private_not_model_input=True)

    def record_step(self):
        import json
        row=dict(tick=self.w.tick,native_time_seconds=float(self.w.sim.get_world_time()),
                 actual_bases={str(u):list(self.w.actor(u).base_pos) for u in (0,1)},**self.snapshot())
        with (self.w.out/'private/native_v2_spatial_steps.jsonl').open('a',encoding='utf-8') as stream:
            stream.write(json.dumps(row,allow_nan=False)+'\n')
