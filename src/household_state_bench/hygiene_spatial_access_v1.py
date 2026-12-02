"""Current-request spatial access; never supplies model actions or human futures."""
from dataclasses import dataclass
import json
import math


def xz(a,b):return math.hypot(float(a[0])-float(b[0]),float(a[2])-float(b[2]))


def overlaps(a,b,r=.45):
    # Overlapping reservation footprints are conservative resource aliases.
    # The executed-navigation guard itself remains the original .45m.
    return any(xz(p,q)<2*r for p in a for q in b)


def outside(position,points,r=.45):return all(xz(position,p)>=r for p in points)


@dataclass
class Ticket:
    seq:int
    uid:int
    points:list
    goal:list
    kind:str
    item:object=None
    operation:object=None
    granted:bool=False
    parent:object=None
    depth:int=1


class SpatialAccess:
    def __init__(self,driver):
        self.d=driver;self.w=driver.w;self.queue=[];self.owners={};self.clear_jobs={}
        self.transfers={};self.clearing=set();self.sequence=0;self.completed=[]
        self.radius=.45
        (self.w.out/'private').mkdir(exist_ok=True)

    def event(self,kind,**fields):self.d.event('spatial_'+kind,not_model_input=True,**fields)

    def goal(self,uid,target,region):
        from .hygiene_actor_routes import connected_floor_approach
        w,np=self.w,self.w.np
        if region=='internal_robot_initial_park':end=np.asarray(w.work_center)+np.asarray(w.layout['robot_initial_offset_m'])
        elif region=='internal_after_care_standby':end=np.asarray(w.work_center)+np.asarray(w.layout['human_initial_offset_m'])+np.asarray([0.,0.,1.])
        else:end=np.asarray(target)+np.asarray(w.layout['approach_offsets_m'][region][str(uid)])
        unused,snap,island=connected_floor_approach(w.sim.pathfinder,w.mn.Vector3,end,np.asarray(w.actor(uid).base_pos))
        return [float(v) for v in snap]

    def region_points(self,region,target):return [self.goal(u,target,region) for u in (0,1)]

    def request(self,uid,points,goal,kind,item=None,operation=None):
        t=Ticket(self.sequence,uid,points,goal,kind,item,operation);self.sequence+=1
        owner=self.owners.get(uid)
        if owner is not None:
            if not overlaps(owner.points,points,self.radius):raise RuntimeError('Unsupported cross-zone nested work access')
            owner.depth+=1;t.parent=owner;t.granted=True
            self.event('reentrant',uid=uid,ticket=t.seq,owner=owner.seq,depth=owner.depth)
        else:self.queue.append(t);self.event('requested',uid=uid,ticket=t.seq,request_kind=kind,item=item,operation=operation,points=points)
        return t

    def acquire(self,t):
        from .hygiene_actor_routes import actor_motion_state
        previous=None;stationary=0
        while not t.granted:
            state=actor_motion_state(self.w.actor(0))+actor_motion_state(self.w.actor(1))+[len(self.d.flow.phases),len(self.d.flow.completed)]
            stationary=stationary+1 if previous is not None and max(abs(a-b) for a,b in zip(state,previous))<=1e-5 else 0
            previous=state
            if stationary>=120 and all(self.d.actions.get(u,'WAIT').startswith('WAIT') for u in (0,1)):
                self.event('static_queue_deadlock',uid=t.uid,ticket=t.seq,stationary_ticks=stationary,actual_motion_state=state)
                raise RuntimeError('Observed static spatial queue deadlock; preserve current-state evidence')
            self.d.actions[t.uid]='WAIT current spatial access';yield

    def held(self):
        return [dict(uid=u,index=i,held_id=int(g.snap_idx) if g.is_grasped else None) for u,i,g in self.d.all_grasps()]

    def route_clear(self,recipient,other):
        from .hygiene_actor_routes import segment_clear
        from .family_navigation import path_clear
        w,np=self.w,self.w.np;p=w.hs.ShortestPath();start=w.actor(recipient.uid).base_pos
        p.requested_start=start;p.requested_end=w.mn.Vector3(recipient.goal)
        if not w.sim.pathfinder.find_path(p):return False
        points=[np.asarray(v,dtype=float) for v in p.points]
        if len(points)<2:return outside(w.actor(other).base_pos,[recipient.goal],self.radius)
        return (all(segment_clear(a,b,w.actor(other).base_pos,self.radius) for a,b in zip(points,points[1:]))
                and path_clear(points,self.d.added_fixture_boxes(),radius=.25))

    def pump(self):
        for t in list(sorted(self.queue,key=lambda x:x.seq)):
            if t.uid in self.clear_jobs:continue
            if any(overlaps(o.points,t.points,self.radius) for o in self.owners.values()):continue
            if any(q.seq<t.seq and overlaps(q.points,t.points,self.radius) for q in self.queue):continue
            other=1-t.uid
            if other in self.clear_jobs:continue
            blocked=(not outside(self.w.actor(other).base_pos,t.points,self.radius) or not self.route_clear(t,other))
            if blocked:
                # A current atomic work/transport owner may not be displaced.
                if other in self.owners or (other==1 and self.d.flow.human_work is not None):continue
                if other not in self.clear_jobs:
                    self.clear_jobs[other]=self.clear(other,t.points,recipient=t,purpose='idle_occupant_yield')
                continue
            t.granted=True;self.queue.remove(t);self.owners[t.uid]=t
            self.event('granted',uid=t.uid,ticket=t.seq,points=t.points,held=self.held())

    def clear(self,uid,points,recipient=None,purpose='post_release_clear'):
        if uid==1 and self.d.flow.human_work is not None:
            raise RuntimeError('Never preempt current human work for a spatial yield')
        before=self.held();start=self.w.tick;clock=float(self.w.sim.get_world_time())
        self.clearing.add(uid)
        self.event('clear_started',uid=uid,purpose=purpose,held=before,active_human_work=self.d.flow.human_work)
        try:
            if not outside(self.w.actor(uid).base_pos,points,self.radius) or (recipient and not self.route_clear(recipient,uid)):
                region='internal_robot_initial_park' if uid==0 else 'internal_after_care_standby'
                yield from self.d.nav(uid,self.w.work_center,region)
            if not outside(self.w.actor(uid).base_pos,points,self.radius):
                raise RuntimeError('Existing clear destination does not clear the actual resource footprint')
            if recipient is not None and not self.route_clear(recipient,uid):
                raise RuntimeError('Existing clear destination still blocks the current recipient route')
            if [x for x in self.held() if x['uid']==uid]!=[x for x in before if x['uid']==uid]:
                raise RuntimeError('Spatial yield changed the yielding actor native grasp IDs')
            self.event('clear_ack',uid=uid,purpose=purpose,start_tick=start,end_tick=self.w.tick,
                native_before=clock,native_after=float(self.w.sim.get_world_time()),
                actual_base=list(self.w.actor(uid).base_pos),held=self.held(),task_credit=False,
                aftercare_flag_changed=False)
        finally:self.clearing.discard(uid)

    def release(self,t,*,source_exit=False):
        if t.parent is not None:
            t.parent.depth-=1
            self.event('inner_released',uid=t.uid,ticket=t.seq,owner=t.parent.seq,depth=t.parent.depth)
            return
        if self.owners.get(t.uid) is not t or t.depth!=1:raise RuntimeError('Spatial outer owner/depth mismatch')
        waiting=next((q for q in sorted(self.queue,key=lambda q:q.seq) if overlaps(q.points,t.points,self.radius)),None)
        yield from self.clear(t.uid,t.points,recipient=waiting,
            purpose='source_exit_while_held' if source_exit else 'post_release_clear')
        del self.owners[t.uid]
        self.event('owner_released',uid=t.uid,ticket=t.seq,operation=t.operation,item=t.item,
            source_exit_only=source_exit,actual_base=list(self.w.actor(t.uid).base_pos),held=self.held())

    def queue_transport(self,uid,action,item):
        d=self.d;actor='robot' if uid==0 else 'human'
        target=d.flow.check_transport(actor,action,item)
        source=d.flow.support[item]
        source_points=self.region_points(source,d.grip(item))
        dest_points=self.region_points(target,self.w.region[target]['anchor'])
        together=overlaps(source_points,dest_points,self.radius)
        points=source_points+dest_points if together else source_points
        t=self.request(uid,points,self.goal(uid,d.grip(item),source),'transport',item,action)
        context=dict(ticket=t,target=target,destination_points=dest_points,
                     destination_goal=self.goal(uid,self.w.region[target]['anchor'],target),separate=not together,phase='source')
        return self.transport(uid,action,item,context)

    def transport(self,uid,action,item,context):
        from .hygiene_workflow import ContractError
        t=context['ticket'];d=self.d;previous=self.transfers.get(uid)
        try:
            yield from self.acquire(t)
            try:target=d.flow.begin_transport('robot' if uid==0 else 'human',action,item)
            except ContractError as error:
                self.event('stale_transport_rejected',uid=uid,operation=action,item=item,detail=str(error))
                if uid==0:
                    text,start=d.robot_job if d.robot_job else (action+' '+item,self.w.tick)
                    d.feedback(text,False,str(error),start);d.robot_job=None
                yield from self.release(t);return
            self.transfers[uid]=context
            self.event('item_claim_after_grant',uid=uid,ticket=t.seq,item=item,claim=d.flow.claims.get(item))
            yield from d.transport(uid,action,item,target)
            t=context['ticket'];yield from self.release(t)
            self.completed.append(dict(uid=uid,operation=action,item=item,tick=self.w.tick))
        finally:
            if previous is None:self.transfers.pop(uid,None)
            else:self.transfers[uid]=previous

    def before_nav(self,uid,region):
        ctx=self.transfers.get(uid)
        if uid in self.clearing or ctx is None or region!=ctx['target'] or not ctx['separate'] or ctx['phase']!='source':return
        if ctx['ticket'].parent is not None:raise RuntimeError('Unsupported cross-zone nested transport')
        yield from self.release(ctx['ticket'],source_exit=True)
        t=self.request(uid,ctx['destination_points'],ctx['destination_goal'],'transport',ctx['ticket'].item,ctx['ticket'].operation)
        ctx.update(ticket=t,phase='destination');yield from self.acquire(t)

    def queue_work(self,work):
        from .hygiene_workflow import NEEDS,MAP
        points=[]
        for item in NEEDS[work]:points+=self.region_points(MAP[item][1],self.d.grip(item))
        t=self.request(1,points,points[1],'current_work',work)
        return self.work(work,t)

    def work(self,work,t):
        from .hygiene_workflow import ContractError
        yield from self.acquire(t)
        # Check immediately before begin_work; no future policy/order lookup.
        ready=self.d.flow.ready_work(self.d.policy)
        if ready!=work:
            self.event('stale_work_rejected',uid=1,work=work)
            yield from self.release(t);return
        yield from self.d.human_work(work)
        yield from self.release(t)

    def step_jobs(self):
        d=self.d;self.pump()
        for uid in (0,1):
            if uid in self.clear_jobs:
                try:next(self.clear_jobs[uid])
                except StopIteration:
                    del self.clear_jobs[uid]
                    if uid not in d.jobs:d.access[uid]=None
                continue
            if uid not in d.jobs:d.actions[uid]='WAIT';continue
            try:next(d.jobs[uid])
            except StopIteration:
                del d.jobs[uid];d.actions[uid]='WAIT';d.access[uid]=None
                if uid==0 and d.robot_job:
                    text,start=d.robot_job;d.feedback(text,True,
                        'Native same-ID transport/support and actual clear completed' if text!='WAIT' else 'Actual passive wait completed',start)
                    d.robot_job=None

    def idle(self):return not self.queue and not self.owners and not self.clear_jobs

    def record_step(self):
        from .native_mesh_frames import native_rows
        held=self.held();held_ids={x['held_id'] for x in held if x['held_id'] is not None}
        tools={item:dict(native_id=int(obj.object_id),world_rows=native_rows(obj.transformation))
               for item,obj in self.w.items.items() if int(obj.object_id) in held_ids}
        row=dict(tick=self.w.tick,native_time_seconds=float(self.w.sim.get_world_time()),
            owners={str(u):dict(ticket=t.seq,depth=t.depth,points=t.points) for u,t in self.owners.items()},
            queued=[dict(uid=t.uid,ticket=t.seq,kind=t.kind,item=t.item) for t in self.queue],
            actual_bases={str(u):list(self.w.actor(u).base_pos) for u in (0,1)},held=held,held_tools=tools,
            actual_EEs={str(u):[native_rows(self.w.actor(u).ee_transform(i)) for i in range(len(self.w.actor(u).params.ee_links))] for u in (0,1)},
            actions=dict(self.d.actions),
            clear_jobs=list(self.clear_jobs),claims=dict(self.d.flow.claims),
            active_human_work=self.d.flow.human_work,not_model_input=True)
        with (self.w.out/'private/spatial_access_steps.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
