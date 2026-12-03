"""Bounded current-actor avoidance for the shared care motor interface."""
import math


def actor_motion_state(actor):
    """Read only the actor's actual native effector inventory (Spot1/human2)."""
    count=len(actor.params.ee_links)
    if count<1:raise ValueError('Actual actor effector inventory required')
    points=[list(actor.base_pos)]+[list(actor.ee_transform(i).translation) for i in range(count)]
    if any(len(p)!=3 or not all(math.isfinite(float(v)) for v in p) for p in points):
        raise ValueError('Finite observed actor base and actual effectors required')
    return [float(v) for p in points for v in p]


def connected_floor_approach(pathfinder,vector,nominal,start):
    """One nearest point on the actor's current connected walking island."""
    island=int(pathfinder.get_island(vector(start)))
    if island<0:raise ValueError('Current actor has no walking island')
    requested=[float(nominal[0]),float(start[1]),float(nominal[2])]
    snapped=pathfinder.snap_point(vector(requested),island)
    if any(not math.isfinite(float(v)) for v in snapped) or int(pathfinder.get_island(snapped))!=island:
        raise ValueError('No finite point on the current connected walking island')
    return requested,snapped,island


def native_visibility_route(w,nodes,accept):
    """Shortest joining of actual native segments satisfying one clearance gate."""
    import heapq
    np=w.np;edges={i:[] for i in range(len(nodes))}
    for i,a in enumerate(nodes):
        for j,b in enumerate(nodes):
            if i==j:continue
            path=w.hs.ShortestPath();path.requested_start=w.mn.Vector3(a);path.requested_end=w.mn.Vector3(b)
            if not w.sim.pathfinder.find_path(path):continue
            points=[np.asarray(p,dtype=float) for p in path.points]
            if len(points)<2 or not all(np.isfinite(p).all() for p in points) or not accept(points):continue
            length=sum(float(np.linalg.norm(b-a)) for a,b in zip(points,points[1:]))
            edges[i].append((j,length,points[1:]))
    queue=[(0.,0)];cost={0:0.};routes={0:[]}
    while queue:
        distance,i=heapq.heappop(queue)
        if distance>cost[i]+1e-8:continue
        for j,length,points in edges[i]:
            if distance+length<cost.get(j,float('inf')):
                cost[j]=distance+length;routes[j]=routes[i]+points;heapq.heappush(queue,(cost[j],j))
    return routes.get(1)


def static_fixture_route(driver,start,goal,added):
    """Join native paths around the existing inflated fixed AABB corners."""
    from .family_navigation import path_clear,obstacle_waypoints
    from .hygiene_reference import CONTROLS
    w,np=driver.w,driver.w.np;r=CONTROLS['added_fixture_clearance_m'];clock=float(w.sim.get_world_time())
    start,goal=np.asarray(start,dtype=float),np.asarray(goal,dtype=float)
    if not path_clear([start],added,r) or not path_clear([goal],added,r):
        return dict(points=None,reason='Fixed start or named goal inside added-fixture clearance',trials=[])
    nodes=[start,goal];trials=[];island=int(w.sim.pathfinder.get_island(w.mn.Vector3(start)))
    for x,z in obstacle_waypoints(added,radius=r,margin=.06):
        nominal=np.asarray([x,start[1],z]);p=np.asarray(w.sim.pathfinder.snap_point(w.mn.Vector3(nominal),island),dtype=float)
        accepted=bool(np.isfinite(p).all() and np.linalg.norm((p-nominal)[[0,2]])<=.04 and path_clear([p],added,r))
        trials.append(dict(requested=nominal.tolist(),snapped=p.tolist(),accepted=accepted))
        if accepted:nodes.append(p)
    if len(nodes)>34:raise RuntimeError('Fixed fixture waypoint cap exceeded')
    route=native_visibility_route(w,nodes,lambda points:path_clear(points,added,r))
    if float(w.sim.get_world_time())!=clock:raise RuntimeError('Static route planning advanced native time')
    return dict(points=[p.tolist() for p in route] if route is not None else None,
                trials=trials,reason=None if route is not None else 'No native path around fixed fixture corners',
                fixed_final_destination=goal.tolist(),actual_native_seconds=clock)

def segment_clear(a,b,center,radius):
    ax,az=float(a[0]),float(a[2]);dx,dz=float(b[0])-ax,float(b[2])-az
    u=max(0.,min(1.,((float(center[0])-ax)*dx+(float(center[2])-az)*dz)/max(dx*dx+dz*dz,1e-12)))
    return math.hypot(ax+u*dx-float(center[0]),az+u*dz-float(center[2]))+1e-8>=radius


def route_geometry(points,other,added,*,actor_radius=.45,fixture_radius=.25):
    """Pure current-polyline AND check; empty paths never pass vacuously.

    Uses the original predicates, including their boundary conventions. Names
    are not inferred for unnamed fixture boxes; their stable input index is
    recorded instead. No body, goal, input list or geometry is changed.
    """
    from .family_navigation import path_clear
    path=[[float(v) for v in p] for p in points]
    center=[float(v) for v in other]
    if (not path or any(len(p)!=3 or not all(math.isfinite(v) for v in p) for p in path)
            or len(center)!=3 or not all(math.isfinite(v) for v in center)):
        raise ValueError('Nonempty finite current route and other-actor position required')
    if any(not math.isfinite(r) or r<=0 for r in (actor_radius,fixture_radius)):
        raise ValueError('Original positive finite route clearances required')
    segments=list(zip(path,path[1:])) or [(path[0],path[0])]
    blocked=[];distances=[]
    for i,(a,b) in enumerate(segments):
        if not segment_clear(a,b,center,actor_radius):blocked.append(i)
        dx,dz=b[0]-a[0],b[2]-a[2]
        u=max(0.,min(1.,((center[0]-a[0])*dx+(center[2]-a[2])*dz)/max(dx*dx+dz*dz,1e-12)))
        distances.append(math.hypot(a[0]+u*dx-center[0],a[2]+u*dz-center[2]))
    fixtures=[dict(index=i,fixture_id=box.get('fixture_id')) for i,box in enumerate(added)
              if not path_clear(path,[box],radius=fixture_radius)]
    return dict(actor_clear=not blocked,fixture_clear=path_clear(path,added,radius=fixture_radius),
        actor_blocked_segments=blocked,fixture_intersections=fixtures,
        minimum_actor_XZ_distance_m=min(distances),actor_radius_m=actor_radius,
        fixture_radius_m=fixture_radius)


def plan_static_nav_route(driver,start,goal,added):
    """Shared read-only STATIC branch of the existing motor, not actor planning.

    One read-only current-island floor query distinguishes the actual body
    start from the native floor representation. XZ and the canonical goal
    remain exact; no body/goal move, new waypoint or tolerance is introduced.
    """
    from .family_navigation import path_clear
    from .hygiene_reference import CONTROLS
    w=driver.w;clock=float(w.sim.get_world_time())
    begin=[float(v) for v in w.mn.Vector3(start)];end=[float(v) for v in w.mn.Vector3(goal)]
    if any(len(p)!=3 or not all(math.isfinite(v) for v in p) for p in (begin,end)):
        raise ValueError('Finite native start and canonical goal required')
    result=dict(status=None,reason=None,raw_find_path=None,raw_points=None,path=None,points=None,
        start=begin,requested_body_start=begin,canonical_floor_start=None,current_walking_island=None,
        raw_start_representation=None,
        canonical_goal=end,direct_fixture_clear=None,fixed_fixture_route=None,
        fixture_radius_m=CONTROLS['added_fixture_clearance_m'],actual_native_seconds=clock)
    def finish(status,reason=None):
        if float(w.sim.get_world_time())!=clock:
            raise RuntimeError('Read-only static route planning advanced native time')
        result.update(status=status,reason=reason)
        return result
    def finite_path(values):
        try:rows=[[float(v) for v in p] for p in values]
        except (TypeError,ValueError):return None
        return rows if rows and all(len(p)==3 and all(math.isfinite(v) for v in p) for p in rows) else None
    try:
        _,floor,island=connected_floor_approach(w.sim.pathfinder,w.mn.Vector3,begin,begin)
    except ValueError as error:
        return finish('BAD_CURRENT_FLOOR_START',str(error))
    floor=[float(v) for v in floor]
    result.update(canonical_floor_start=floor,current_walking_island=island)
    if len(floor)!=3 or floor[0]!=begin[0] or floor[2]!=begin[2]:
        return finish('BAD_CURRENT_FLOOR_START','Current-island floor projection changes exact body XZ')
    native=w.hs.ShortestPath();native.requested_start=w.mn.Vector3(begin);native.requested_end=w.mn.Vector3(end)
    result['raw_find_path']=bool(w.sim.pathfinder.find_path(native))
    if not result['raw_find_path']:
        return finish('NO_NAVMESH_PATH','Native find_path returned False; any stale points are not a route')
    raw=finite_path(native.points)
    if raw is None:return finish('BAD_NATIVE_ROUTE','Empty, malformed or nonfinite native polyline')
    result['raw_points']=raw
    result['raw_start_representation']=('BODY_AND_FLOOR' if raw[0]==begin==floor else
        'BODY' if raw[0]==begin else 'CURRENT_ISLAND_FLOOR' if raw[0]==floor else 'UNSUPPORTED')
    if result['raw_start_representation']=='UNSUPPORTED' or raw[-1]!=end:
        return finish('BAD_NATIVE_ROUTE','Native polyline endpoints differ from exact body/current floor start or canonical goal')
    selected=[begin]+raw[1:]
    result['direct_fixture_clear']=path_clear(selected,added,radius=CONTROLS['added_fixture_clearance_m'])
    if not result['direct_fixture_clear']:
        fixed=static_fixture_route(driver,begin,end,added);result['fixed_fixture_route']=fixed
        if fixed['points'] is None:
            return finish('STATIC_FIXTURE_UNSUPPORTED',fixed.get('reason'))
        selected=finite_path([begin]+fixed['points'])
        if selected is None or selected[-1]!=end:
            return finish('BAD_NATIVE_ROUTE','Existing fixed-fixture route is malformed or changes the canonical goal')
        if not path_clear(selected,added,radius=CONTROLS['added_fixture_clearance_m']):
            return finish('STATIC_FIXTURE_UNSUPPORTED','Existing fixed route still intersects added fixture clearance')
    result.update(path=selected,points=selected[1:])
    return finish('PASS_STATIC_ROUTE')


def detour_vertices(start,goal,other,clearance,side):
    if side not in (-1,1) or not math.isfinite(clearance) or clearance<=0:
        raise ValueError('Positive fixed clearance and one declared side required')
    if any(len(p)!=3 or not all(math.isfinite(float(v)) for v in p) for p in (start,goal,other)):
        raise ValueError('Finite current native positions required')
    dx,dz=goal[0]-start[0],goal[2]-start[2];length=math.hypot(dx,dz)
    if length<1e-8:raise ValueError('Nonzero declared route direction required')
    dx,dz=dx/length,dz/length;nx,nz=-dz*side,dx*side;r=clearance+.15
    return [[other[0]+r*(-dx+nx),start[1],other[2]+r*(-dz+nz)],
            [other[0]+r*( dx+nx),start[1],other[2]+r*( dz+nz)]]

def plan_actor_detour(driver,start,goal,other,added):
    from .family_navigation import path_clear
    from .hygiene_reference import CONTROLS
    w,np=driver.w,driver.w.np;clock=float(w.sim.get_world_time());r=CONTROLS['actor_clearance_m'];trials=[];accepted=[]
    for side in (1,-1):
        row=dict(side=side,requested_waypoints=detour_vertices(start,goal,other,r,side),accepted=False)
        points=[];position=np.asarray(start,dtype=float);failure=None
        island=int(w.sim.pathfinder.get_island(w.mn.Vector3(start)))
        if island<0:raise RuntimeError('Current actor walking island unavailable')
        snaps=[np.asarray(w.sim.pathfinder.snap_point(w.mn.Vector3(p),island),dtype=float) for p in row['requested_waypoints']]
        row['actual_snapped_waypoints']=[p.tolist() for p in snaps]
        if any(not np.isfinite(p).all() or np.linalg.norm((p-np.asarray(q))[[0,2]])>.04 for p,q in zip(snaps,row['requested_waypoints'])):failure='Fixed detour vertex is outside nearby navmesh'
        if failure is None:
            for endpoint in snaps+[np.asarray(goal,dtype=float)]:
                path=w.hs.ShortestPath();path.requested_start=w.mn.Vector3(position);path.requested_end=w.mn.Vector3(endpoint)
                if not w.sim.pathfinder.find_path(path):failure='No static navmesh route';break
                segment=[np.asarray(p,dtype=float) for p in path.points[1:]]
                if any(not np.isfinite(p).all() for p in segment):failure='Nonfinite native path';break
                points.extend(segment);position=endpoint
        route=[np.asarray(start)]+points
        if failure is None and not all(segment_clear(a,b,other,r) for a,b in zip(route,route[1:])):failure='Native route intersects actual other-actor clearance'
        if failure is None and not path_clear(route,added,radius=CONTROLS['added_fixture_clearance_m']):failure='Native route intersects added fixture'
        if failure is None:
            length=sum(float(np.linalg.norm(b-a)) for a,b in zip(route,route[1:]));row.update(accepted=True,length_m=length,points=[p.tolist() for p in points]);accepted.append((length,len(trials),points))
        row['rejection']=failure;trials.append(row)
    selected=min(accepted,key=lambda x:(x[0],x[1])) if accepted else None
    graph=None;vertices=[]
    if selected is None:
        # A wall may invalidate a rear rectangular vertex even while the open
        # side is passable. Connect eight declared radial points independently.
        nodes=[np.asarray(start,dtype=float),np.asarray(goal,dtype=float)]
        for i in range(8):
            angle=i*math.pi/4;nominal=np.asarray([other[0]+(r+.15)*math.cos(angle),start[1],other[2]+(r+.15)*math.sin(angle)])
            p=np.asarray(w.sim.pathfinder.snap_point(w.mn.Vector3(nominal),island),dtype=float)
            valid=bool(np.isfinite(p).all() and np.linalg.norm((p-nominal)[[0,2]])<=.04 and
                segment_clear(p,p,other,r) and path_clear([p],added,CONTROLS['added_fixture_clearance_m']))
            vertices.append(dict(index=i,requested=nominal.tolist(),snapped=p.tolist(),accepted=valid))
            if valid:nodes.append(p)
        graph=native_visibility_route(w,nodes,lambda points:all(segment_clear(a,b,other,r) for a,b in zip(points,points[1:])) and path_clear(points,added,CONTROLS['added_fixture_clearance_m']))
    if float(w.sim.get_world_time())!=clock:raise RuntimeError('Read-only route planning advanced native time')
    return dict(trials=trials,selected_index=selected[1] if selected else None,
        selected_method='rectangle' if selected else ('eight_radial_native_graph' if graph is not None else None),
        radial_candidates=vertices,points=[p.tolist() for p in selected[2]] if selected else ([p.tolist() for p in graph] if graph is not None else None),
        observed_other_actor_position=list(other),clearance_m=r,pose_changed=False,
        fixed_final_destination=list(goal),candidate_sides=2,actual_native_seconds=clock)
