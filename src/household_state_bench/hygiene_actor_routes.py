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
