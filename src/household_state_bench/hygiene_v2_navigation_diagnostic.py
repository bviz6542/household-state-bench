"""Read-only declared endpoint evidence, never a task initializer or repair.

The static-survey World owns the sole environment. This module only enumerates
the existing authoring formulas and reads its pathfinder. An off-point snap is
recorded, never installed as an actor/fixture pose or accepted task destination.
"""
import copy
import math

from .hygiene_v2_layout import STATIONS


def declared_floor_requests(layout, regions, fixture_plan, furniture, bed, standbys):
    """Same station formulas as resolve_layout, plus transport/standby requests.

    regions are current named support anchors, not revised authoring choices.
    The caller must supply bed evidence from reviewed_bed_evidence(current raw).
    """
    regions=copy.deepcopy(regions)
    regions['bedroom_bed_surface']=dict(anchor_world_m=list(bed['mattress_support_world_m']))
    poses=fixture_plan['fixtures'];rows=[]
    def add(purpose,point,uid,kind):
        if len(point)!=3 or any(not math.isfinite(float(v)) for v in point):
            raise ValueError('Finite declared floor request required')
        rows.append(dict(purpose=purpose,declared_world_m=[float(v) for v in point],uid=uid,kind=kind,
                         authored_request_not_validated=True))
    for station in STATIONS:
        parent=layout['stations'][station]['parent_id']
        if station=='bedroom_bed':target=regions['bedroom_bed_surface']['anchor_world_m']
        elif station=='basin':
            base=poses['basin_fixture']['visual_bottom_center_world_m'];target=[base[0],base[1]+.055,base[2]]
        elif station=='vanity':
            base=poses[parent]['visual_bottom_center_world_m']
            target=[base[0],regions['vanity_lotion_home']['anchor_world_m'][1]+.15,base[2]]
        elif station=='bedroom_change':target=regions['bedroom_change_stage']['anchor_world_m']
        elif parent in poses:target=poses[parent]['visual_bottom_center_world_m']
        else:target=furniture[parent]['translation_world_m']
        for uid,offset in layout['station_approach_offsets_world_m'][station].items():
            if station=='bedroom_bed':
                if uid=='0':continue
                x,z=bed['human_entry_floor_xz_m']
            else:x,z=target[0]+offset[0],target[2]+offset[2]
            # The full resolver's exact floor_callback query uses Y=0.
            add('station:'+station+':'+uid,[x,0.,z],int(uid),'FULL_LAYOUT_FLOOR_REQUEST')
    for region,offsets in layout['region_approach_offsets_world_m'].items():
        anchor=regions[region]['anchor_world_m']
        for uid,offset in offsets.items():
            if offset is not None:
                add('region:'+region+':'+uid,[anchor[i]+offset[i] for i in range(3)],int(uid),
                    'TRANSPORT_NOMINAL_BEFORE_CURRENT_ISLAND_PROJECTION')
    for room,actors in standbys.items():
        for uid,point in actors.items():add('standby:'+room+':'+uid,point,int(uid),'DECLARED_STANDBY')
    if len({r['purpose'] for r in rows})!=len(rows):raise ValueError('Duplicate diagnostic purpose')
    return rows


def query_declared_floor_requests(sim,vector,requests,actor_positions,*,tick):
    """One global snap and one actor-island snap per fixed request; no search.

    The actor-island query follows connected_floor_approach's input-height rule.
    No route, collision clearance, human work, transport, frame or task success
    is inferred from these endpoint measurements.
    """
    if type(tick) is not int or tick!=0:raise ValueError('Zero-tick static diagnostic only')
    clock=float(sim.get_world_time());pf=sim.pathfinder;records=[]
    def point(p):return [float(v) if math.isfinite(float(v)) else None for v in p]
    def snap_record(request,island=None):
        result=pf.snap_point(vector(request)) if island is None else pf.snap_point(vector(request),island)
        p=point(result);finite=all(v is not None for v in p)
        distance=math.hypot(p[0]-request[0],p[2]-request[2]) if finite else None
        return dict(request_world_m=list(request),actual_snap_world_m=p,finite=finite,
                    xz_distance_m=distance,island=int(pf.get_island(result)) if finite else None,
                    within_unchanged_floor_gate=finite and distance<=.04)
    for request in requests:
        uid=request['uid'];start=[float(v) for v in actor_positions[uid]]
        island=int(pf.get_island(vector(start)))
        # Full floor_callback intentionally uses zero Y, even for metadata from
        # region or standby whose transport projection uses actual actor Y.
        nominal=request['declared_world_m'];global_request=[nominal[0],0.,nominal[2]]
        row=dict(request,global_floor_query=snap_record(global_request),actual_actor_start_world_m=start,
                 actor_current_island=island,current_native_time_seconds=float(sim.get_world_time()))
        if island>=0:
            row['current_actor_island_query']=snap_record([nominal[0],start[1],nominal[2]],island)
        else:row['current_actor_island_query']=None
        records.append(row)
        if float(sim.get_world_time())!=clock:raise RuntimeError('Read-only endpoint query advanced native time')
    return dict(status='READ_ONLY_DECLARED_ENDPOINTS_ACCOUNTED_NOT_ROUTE_OR_TASK_PASS',tick=tick,
        native_time_before_seconds=clock,native_time_after_seconds=float(sim.get_world_time()),
        request_count=len(records),requests=records,pose_assignments=0,native_step_calls=0,
        model_calls=0,transport_commands=0,care_commands=0,task_success=False,
        snap_results_reused_as_authoring_or_actions=False)
