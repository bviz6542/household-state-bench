"""Dinner v3: Spot carries the pot, human helps set the table, uncut video.

This is a scripted kinematic reference demo, not a VLM/RL evaluation and not a
fluid/cooking-physics claim. Navigation uses the real navmesh. Grasp ownership,
object transforms and releases are recorded. The workflow controls readiness;
appearance never grants success. Existing benchmark tasks remain unchanged.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--seconds', type=float, default=240)
    parser.add_argument('--wash-seconds', type=float, default=5)
    parser.add_argument('--chop-seconds', type=float, default=4)
    parser.add_argument('--cook-seconds', type=float, default=8)
    parser.add_argument('--setup-only', action='store_true')
    parser.add_argument('--pose-probe', action='store_true')
    parser.add_argument('--container-probe', action='store_true')
    args = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '0':
        raise RuntimeError('Use physical GPU 0 only: CUDA_VISIBLE_DEVICES=0')
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    assets, out = Path(args.assets).resolve(), Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    import numpy as np
    import magnum as mn
    import habitat_sim
    from PIL import Image, ImageDraw, ImageFont
    from habitat.sims.habitat_simulator.debug_visualizer import DebugVisualizer
    from partnr_bridge.dinner_native_setup import initialize_dinner, get_all_furnitures
    from partnr_bridge.dinner_visuals import (
        create_open_pot, set_human_work_pose, hide_ingredient,
        _write_ellipsoid, _visual_object,
    )
    from partnr_bridge.dinner_visuals_v2 import set_two_hand_wash_pose,create_cutting_board,set_chop_work_pose
    from partnr_bridge.dinner_visuals_v3 import PotMealVisual
    from partnr_bridge.dinner_containers_v2 import ContainerMotion,find_native_receptacle,get_stove_station,all_native_receptacles,receptacle_point
    from hri_poc.dinner_workflow_v3 import DinnerWorkflow, DinnerConfig
    np.random.seed(20261129)
    env, _, config, episode = initialize_dinner(root, assets, out, 2026112901)
    sim, rom = env.sim, env.sim.get_rigid_object_manager()
    manifest = json.loads((assets/'manifest.json').read_text())
    assert manifest['stage'] == 'complete'
    (out/'run_config.json').write_text(json.dumps(dict(
        mode='custom_fsm_scripted_kinematic_native_reference',seed=2026112901,
        ingredients=['tomato_a','tomato_b','potato'],side='bread',
        wash_seconds=args.wash_seconds,chop_seconds=args.chop_seconds,cook_seconds=args.cook_seconds,control_dt_seconds=.1,
        source_sha256={p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in (
            'tools/run_dinner_native_v3.py','hri_poc/dinner_workflow_v3.py',
            'partnr_bridge/dinner_visuals.py','partnr_bridge/dinner_visuals_v2.py',
            'partnr_bridge/dinner_visuals_v3.py',
            'partnr_bridge/dinner_containers_v2.py','partnr_bridge/dinner_native_setup.py')},
        asset_manifest_sha256=hashlib.sha256((assets/'manifest.json').read_bytes()).hexdigest()
    ),indent=2))
    furniture = get_all_furnitures(env)
    (out/'furniture.json').write_text(json.dumps(furniture, default=str, indent=2))
    events, pose_records, jobs, hidden = [], [], {}, []
    container_owners={}
    stove_checks=[]
    frame_count, tick = 0, 0
    dt = .1
    pose = None
    writer = None
    actual = {}
    labels = {'tomato_a':'토마토 1', 'tomato_b':'토마토 2', 'potato':'감자',
              'bread_side':'빵', 'meal_pot':'수프가 담긴 냄비',
              'plate_1':'앞접시 1','plate_2':'앞접시 2',
              'spoon_1':'수저 1','spoon_2':'수저 2','napkin_1':'냅킨 1','napkin_2':'냅킨 2'}

    def write(name, data):
        (out/name).write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str))

    def nearest(kind, x, z):
        rows = [f for f in furniture if f['properties'].get('type') == kind]
        if not rows:
            raise RuntimeError('Missing furniture type '+kind)
        return min(rows, key=lambda f: (f['properties']['translation'][0]-x)**2 +
                   (f['properties']['translation'][2]-z)**2)

    def surface(f, relation='on', contains=None):
        recs = env.perception.fur_obj_handle_to_recs[f['handle']][relation]
        if contains:
            preferred = [r for r in recs if contains in r.unique_name]
            if preferred:
                recs = preferred
        if not recs:
            raise RuntimeError('Missing surface '+f['name']+' '+relation)
        def center(rec):
            try:
                p = rec.get_global_transform(sim).transform_point(rec.bounds.center())
            except AttributeError:
                p = rec.sample_uniform_global(sim, .02)
            return np.asarray(p, dtype=float)
        # Prefer a waist-height internal shelf over a bottom drawer.
        rec = min(recs,key=lambda r:abs(float(center(r)[1])-.9)) if relation=='within' else recs[0]
        return center(rec), rec

    fridge = nearest('fridge', -11.28, -3.35)
    island = nearest('counter', -9.63, -1.79)
    sink_cab = nearest('cabinet', -12.45, -1.30)
    # This is the actual four-chair dining table, unlike old 9301's coffee table.
    dining = nearest('table', -6.9, -7.75)
    serving = nearest('counter', -12.4, -2.6)
    # This custom scene may use real internal shelves excluded by the original
    # benchmark's navigation filter. Validate each object's shelf bounds below.
    native_recs=all_native_receptacles(env,unfiltered=True)
    def exact_interior(furn,keyword):
        candidates=[r for r in native_recs if r.parent_object_handle==furn['handle'] and keyword in r.unique_name]
        if len(candidates)!=1:raise RuntimeError('Expected one exact native interior: '+keyword)
        rec=candidates[0]
        return rec,receptacle_point(env,rec)
    fridge_rec,fp=exact_interior(fridge,'inside_door01_shelf1_')
    fridge_p=np.asarray(fp,dtype=float)
    input_p, input_rec = surface(island)
    sink_p, sink_rec = surface(sink_cab)
    serving_p, serving_rec = surface(serving)
    dining_p, dining_rec = surface(dining)
    # Work sites stay separate on the same real kitchen furniture.
    sink_p = np.asarray([-12.35, float(sink_p[1]), -1.3])
    stove=get_stove_station(env)
    pot_p=np.asarray(stove['point'],dtype=float)
    board_f=nearest('cabinet',-12.325,-.453)
    board_p,board_rec=surface(board_f)
    board_p[0]= -12.32;board_p[2]=-.48
    storage_rec,sp=exact_interior(island,'cabinet0007_shelf_')
    storage_p=np.asarray(sp,dtype=float)
    fridge_motion=ContainerMotion(env,fridge,receptacle=fridge_rec,duration=.7)
    cupboard_motion=ContainerMotion(env,island,receptacle=storage_rec,duration=.7)
    containers={'fridge':fridge_motion,'storage':cupboard_motion}
    stations = dict(fridge=fridge_p, input_counter=input_p, sink=sink_p,
                    pot=pot_p, serving_counter=serving_p, dining_table=dining_p,
                    storage=storage_p,chopping_board=board_p,plating_counter=board_p+np.asarray([0,0,-.34]))
    write('stations.json', {'stations':{k:v.tolist() for k,v in stations.items()},
                           'furniture':dict(fridge=fridge, input=island, sink=sink_cab,
                                            serving=serving,dining=dining,storage=island,stove=stove['audit'])})
    write('fridge_receptacles.json', {k:[r.unique_name for r in v] for k,v in env.perception.fur_obj_handle_to_recs[fridge['handle']].items()})

    def load(kind):
        path = assets / manifest['objects'][kind]['config']
        ids = sim.get_object_template_manager().load_configs(str(path))
        obj = rom.add_object_by_template_id(ids[0])
        obj.motion_type = habitat_sim.physics.MotionType.KINEMATIC
        return obj

    ingredients = ('tomato_a', 'tomato_b', 'potato')
    settings = ('plate_1','plate_2','spoon_1','spoon_2','napkin_1','napkin_2','bread_side')
    objects = {name:load('potato' if name=='potato' else 'tomato') for name in ingredients}
    objects.update({name:load('plate' if name.startswith('plate') else
                              'spoon' if name.startswith('spoon') else 'bread')
                    for name in settings if not name.startswith('napkin')})
    for name in ('napkin_1','napkin_2'):
        mesh = _write_ellipsoid(out/'visual_assets'/(name+'.obj'),(.105,.003,.075),(.91,.87,.75),rings=4,slices=4)
        att=habitat_sim.attributes.ObjectAttributes('dinner_'+name)
        att.render_asset_handle=str(mesh);att.collision_asset_handle=str(mesh)
        att.mass=.05;att.is_collidable=True
        tid=sim.get_object_template_manager().register_template(att)
        objects[name]=rom.add_object_by_template_id(tid)
        objects[name].motion_type=habitat_sim.physics.MotionType.KINEMATIC
    pot = create_open_pot(env,out/'visual_assets/pot',position=[pot_p[0],pot_p[1]+.12,pot_p[2]])
    objects['meal_pot']=pot
    pot_initial=np.asarray(pot.translation,dtype=float).copy()
    pot_food=PotMealVisual(env,pot.handle,out/'visual_assets/food',radius=.125,surface_y=.095)
    cutting=create_cutting_board(env,out/'visual_assets/board',position=board_p.tolist())
    board,knife=cutting.board,cutting.knife
    # Remove bootstrap bread from view; each displayed item has a declared ID.
    for obj in list(rom.get_objects_by_handle_substring('Bread_5').values()):
        if obj.object_id != objects['bread_side'].object_id:
            obj.motion_type=habitat_sim.physics.MotionType.KINEMATIC
            obj.translation=mn.Vector3(0,-1000,0)

    offsets = {'tomato_a':(-.10,0),'tomato_b':(.10,0),'potato':(0,.12),
               'plate_1':(-.23,-.18),'plate_2':(.23,-.18),
               'spoon_1':(-.23,.08),'spoon_2':(.23,.08),
               'napkin_1':(-.23,.26),'napkin_2':(.23,.26),'bread_side':(0,.29),
               'meal_pot':(0,0)}
    source_offsets={'plate_1':(0,-.46),'plate_2':(0,.46),
                    'spoon_1':(-.12,-.18),'spoon_2':(-.12,.18),
                    'napkin_1':(.04,-.18),'napkin_2':(.04,.18),
                    'bread_side':(0,0)}
    last_placed={}
    def place(obj, station, name, source=False):
        p = stations[station].copy()
        if station in ('fridge','storage','dining_table','input_counter'):
            ox,oz=offsets[name]
            if station=='storage':ox,oz=source_offsets[name]
            p[0]+=ox;p[2]+=oz
        low = float(obj.collision_shape_aabb.min[1])
        p[1] += -low + .006
        obj.translation=mn.Vector3(p)
        last_placed[name]=p.copy()
        return p
    for name in ingredients: place(objects[name],'fridge',name,True)
    for name in settings: place(objects[name],'storage',name,True)
    actual.update({k:'fridge' for k in ingredients})
    actual.update({k:'storage' for k in settings});actual['meal_pot']='pot'
    storage_bindings={}
    for name in (*ingredients,*settings):
        rec=fridge_rec if name in ingredients else storage_rec
        storage_bindings[name]=(rec,rec.get_global_transform(sim).inverted()@objects[name].transformation)
    from habitat_llm.agent.env.evaluation.predicate_wrappers import SimBasedPredicates
    initial_interiors={}
    for name,(rec,relative) in storage_bindings.items():
        obj=objects[name];inv=rec.get_global_transform(sim).inverted()
        bounds=obj.collision_shape_aabb
        corners=[inv.transform_point(obj.transformation.transform_point(mn.Vector3(x,y,z)))
                 for x in (bounds.min[0],bounds.max[0]) for y in (bounds.min[1],bounds.max[1]) for z in (bounds.min[2],bounds.max[2])]
        flat_axes=[i for i in range(3) if rec.bounds.max[i]-rec.bounds.min[i]>.05]
        inside=all(rec.bounds.min[i]-.004<=p[i]<=rec.bounds.max[i]+.004 for p in corners for i in flat_axes)
        parent=fridge if name in ingredients else island
        contained=bool(SimBasedPredicates.is_inside(sim,[obj.handle],[parent['handle']]).is_satisfied)
        initial_interiors[name]=dict(receptacle=rec.unique_name,position=list(obj.translation),footprint_inside_native_shelf_bounds=inside,native_inside_closed_container=contained)
    write('initial_interiors.json',initial_interiors)
    invalid=[name for name,audit in initial_interiors.items() if not audit['footprint_inside_native_shelf_bounds'] or not audit['native_inside_closed_container']]
    if invalid:raise RuntimeError('Invalid native interior placement: '+str(invalid))
    for uid,home in [(0,[-10.4,.18,-2.7]),(1,[-11.8,.18,-1.3])]:
        agent=sim.agents_mgr[uid].articulated_agent
        agent.base_pos=sim.pathfinder.snap_point(mn.Vector3(home));agent.update()

    pending_requests=[]
    def wash_pose(obj):
        target=sink_p.copy();target[1]-=.12
        width=max(float(obj.aabb.size()[0]),float(obj.aabb.size()[2]))
        return set_two_hand_wash_pose(env,obj,target,basin_counter_y=float(sink_p[1]),hand_separation=min(.15,max(.075,width*.95)))
    def chop_pose(obj):
        target=np.asarray(cutting.top_world,dtype=float)+np.asarray([-.025,-float(obj.aabb.min[1])+.002,0])
        return set_chop_work_pose(env,obj,cutting,food_position=target)
    def on_event(event):
        nonlocal pose
        events.append(event)
        if event['type']=='transport_requested':
            pending_requests.append(event)
        elif event['type']=='wash_started':
            pose=wash_pose(objects[event['object_id']])
            last_placed[event['object_id']]=np.asarray(objects[event['object_id']].translation,dtype=float)
            pose_records.append(pose.audit())
        elif event['type'] in ('wash_finished','wash_cancelled'):
            if pose: pose.restore();pose=None
            if event['type']=='wash_finished':
                from habitat.sims.habitat_simulator.object_state_machine import set_state_of_obj
                set_state_of_obj(objects[event['object_id']],'is_clean',True)
        elif event['type']=='chop_started':
            pose=chop_pose(objects[event['object_id']])
            last_placed[event['object_id']]=np.asarray(objects[event['object_id']].translation,dtype=float)
            pose_records.append(pose.audit())
        elif event['type'] in ('chop_finished','chop_cancelled'):
            if pose:pose.restore();pose=None
        elif event['type']=='cooking_started':
            pot_food.set_filled(True,hot=True)
            stove_checks.append(dict(event='cooking_started',native_id=int(pot.object_id),on_stove=bool(SimBasedPredicates.is_on_top(sim,[pot.handle],[stove['handle']]).is_satisfied)))
        elif event['type']=='meal_ready':
            pot_food.set_filled(True,hot=True)
            stove_checks.append(dict(event='meal_ready',native_id=int(pot.object_id),on_stove=bool(SimBasedPredicates.is_on_top(sim,[pot.handle],[stove['handle']]).is_satisfied)))
    workflow=DinnerWorkflow(DinnerConfig(ingredients=ingredients,table_settings=settings,
        wash_seconds=args.wash_seconds,chop_seconds=args.chop_seconds,cook_seconds=args.cook_seconds),on_event=on_event)

    def ground_goal(target):
        # Approach the real site from valid navmesh points; no straight-line fallback.
        candidates=[]
        for radius in (.55,.75,.95,1.15):
            for angle in np.linspace(0,2*math.pi,16,endpoint=False):
                p=sim.pathfinder.snap_point(mn.Vector3(float(target[0]+radius*math.cos(angle)),.18,float(target[2]+radius*math.sin(angle))))
                a=np.asarray(p,dtype=float)
                if np.isfinite(a).all() and np.linalg.norm(a[[0,2]]-np.asarray(target)[[0,2]])<1.6:
                    candidates.append((radius,a))
        if not candidates: raise RuntimeError('No navmesh approach '+str(target))
        return candidates

    def route(uid,target,max_distance=None):
        agent=sim.agents_mgr[uid].articulated_agent
        start=sim.pathfinder.snap_point(agent.base_pos)
        best=None
        for radius,p in ground_goal(target):
            actual_distance=float(np.linalg.norm(p[[0,2]]-np.asarray(target)[[0,2]]))
            if max_distance is not None and actual_distance>max_distance:continue
            path=habitat_sim.ShortestPath();path.requested_start=start;path.requested_end=mn.Vector3(p)
            if sim.pathfinder.find_path(path):
                score=(abs(actual_distance-.55),float(path.geodesic_distance))
                if best is None or score<best[0]:
                    best=(score,[np.asarray(x,dtype=float) for x in path.points])
        if best is None:raise RuntimeError('No path for actor '+str(uid))
        return best[1][1:]

    def start_native(event):
        nonlocal pose
        uid=0 if event['actor']=='robot' else 1
        if uid in jobs:raise RuntimeError('Actor busy')
        if uid==1 and pose:pose.restore();pose=None
        obj=objects[event['object_id']]
        grasp=sim.agents_mgr[uid].grasp_mgr
        if grasp.is_grasped and grasp.snap_idx!=obj.object_id:raise RuntimeError('Actor already holds another object')
        if uid==1 and grasp.is_grasped and grasp.snap_idx==obj.object_id:
            jobs[uid]=dict(event=event,phase='carry',points=route(uid,stations[event['destination']]),held=True)
        else:
            jobs[uid]=dict(event=event,phase='approach',points=route(uid,obj.translation),held=False)

    def log(kind,**data):
        events.append(dict(type=kind,tick=tick,**data))

    def pickup(uid,job):
        name=job['event']['object_id'];obj=objects[name]
        if name=='meal_pot' and (uid!=0 or not workflow.meal_ready):raise RuntimeError('Only Spot may carry the cooked pot')
        if actual[name] in ('fridge','storage'):
            rec,relative=storage_bindings[name]
            obj.transformation=rec.get_global_transform(sim)@relative
        grasp=sim.agents_mgr[uid].grasp_mgr
        if grasp.is_grasped:raise RuntimeError('Pickup requires an empty gripper')
        grasp.snap_to_obj(obj.object_id,force=True)
        if not grasp.is_grasped or grasp.snap_idx!=obj.object_id:raise RuntimeError('Native grasp failed')
        actual[job['event']['object_id']]='held_'+str(uid);job['held']=True
        log('native_grasp',actor_uid=uid,object_id=job['event']['object_id'],native_id=int(obj.object_id))
        if 'container' in job:
            motion=containers[job['container']]
            log('source_container_open_at_pick',actor_uid=uid,object_id=job['event']['object_id'],container=job['container'],audit=motion.audit())
            job['phase']='pick_hold';job['phase_elapsed']=0.0
        else:
            job['phase']='carry';job['points']=route(uid,stations[job['event']['destination']])

    def advance(uid,job):
        agent=sim.agents_mgr[uid].articulated_agent
        obj=objects[job['event']['object_id']]
        if job['phase']=='waiting_for_container':
            source=job['event']['source']
            if source in container_owners:return False
            container_owners[source]=uid
            job['container']=source;job['phase']='opening';containers[source].begin(True)
            log('container_open_started',actor_uid=uid,container=source,object_id=job['event']['object_id'])
            return False
        if job['phase'] in ('open_hold','pick_hold'):
            if job['held']:obj.translation=agent.ee_transform().translation
            job['phase_elapsed']+=dt
            if job['phase_elapsed'] < (.4 if job['phase']=='open_hold' else .3):return False
            if job['phase']=='open_hold':pickup(uid,job)
            else:
                containers[job['container']].begin(False);job['phase']='closing'
                log('container_close_started',actor_uid=uid,container=job['container'])
            return False
        if job['phase'] in ('opening','closing'):
            motion=containers[job['container']]
            if job['held']:obj.translation=agent.ee_transform().translation
            if not motion.advance(dt):return False
            if job['phase']=='opening':
                log('container_open_finished',actor_uid=uid,container=job['container'],audit=motion.audit())
                job['phase']='open_hold';job['phase_elapsed']=0.0
            else:
                if not motion.is_closed():raise RuntimeError('Source container must be closed before carrying')
                log('container_close_finished',actor_uid=uid,container=job['container'],audit=motion.audit())
                if container_owners.pop(job['container'])!=uid:raise RuntimeError('Container ownership mismatch')
                job['phase']='carry'
                target=sim.agents_mgr[1].articulated_agent.base_pos if job['event']['destination']=='input_counter' else stations[job['event']['destination']]
                job['points']=route(uid,target,max_distance=1.2 if job['event']['destination']=='input_counter' else None)
            return False
        points=job['points'];budget=1.35*dt
        p=np.asarray(agent.base_pos,dtype=float)
        while points and budget>0:
            delta=points[0]-p;distance=float(np.linalg.norm(delta))
            if distance<=budget:
                p=points.pop(0);budget-=distance
            else:
                p=p+delta*(budget/distance);budget=0
            if np.linalg.norm(delta[[0,2]])>.001:
                agent.base_rot=math.atan2(-float(delta[2]),float(delta[0]))
        agent.base_pos=mn.Vector3(p);agent.update()
        if job['held']:
            obj.translation=agent.ee_transform().translation
            obj.rotation=mn.Quaternion()
        if points:return False
        grasp=sim.agents_mgr[uid].grasp_mgr
        if job['phase']=='approach':
            source=job['event']['source']
            if source in containers:
                job['phase']='waiting_for_container'
            else:pickup(uid,job)
            return False
        name=job['event']['object_id'];destination=job['event']['destination']
        if uid==0 and destination=='input_counter':
            if 1 in jobs or workflow.washing_object or workflow.chopping_object:
                job['phase']='waiting_for_human';return False
            human=sim.agents_mgr[1].articulated_agent
            if np.linalg.norm(np.asarray(human.base_pos)-np.asarray(agent.base_pos))>1.3:
                job['points']=route(uid,human.base_pos,max_distance=1.2);return False
            receiver=set_human_work_pose(env,obj.translation,face_target=True)
            grasp.desnap(force=True)
            if grasp.is_grasped:raise RuntimeError('Robot failed to release handoff ingredient')
            human_grasp=sim.agents_mgr[1].grasp_mgr
            human_grasp.snap_to_obj(obj.object_id,force=True)
            if not human_grasp.is_grasped or human_grasp.snap_idx!=obj.object_id:raise RuntimeError('Human handoff grasp failed')
            log('native_hand_to_hand',object_id=name,native_id=int(obj.object_id),from_actor=0,to_actor=1,
                robot_released=not grasp.is_grasped,human_holds=True,receiver_pose=receiver.audit())
            receiver.restore();actual[name]='human_hand'
            workflow.finish_transport(job['event']['transport_id'],actual_location='input_counter')
            return True
        if uid==1 and destination in ('sink','chopping_board'):
            # Keep native ownership for two-hand washing / left-hand chopping.
            p=place(obj,destination,name)
            log('native_work_arrival',actor_uid=uid,object_id=name,destination=destination,held_id=int(grasp.snap_idx),position=p.tolist())
            actual[name]=destination
            workflow.finish_transport(job['event']['transport_id'],actual_location=destination)
            return True
        grasp.desnap(force=True)
        if grasp.is_grasped:raise RuntimeError('Native release failed')
        p=place(obj,destination,name)
        if destination=='pot' and name in ingredients:
            hidden.append(hide_ingredient(env,obj.handle))
            pot_food.set_filled(True,hot=False)
        actual[name]=destination
        events.append(dict(type='native_release',actor_uid=uid,object_id=name,native_id=int(obj.object_id),destination=destination,position=p.tolist(),tick=tick))
        workflow.finish_transport(job['event']['transport_id'],actual_location=destination)
        return True

    camera=DebugVisualizer(sim,resolution=(880,1160))
    close=DebugVisualizer(sim,resolution=(500,720))
    fontpath=root/'artifacts/dinner_prep_v1/malgun.ttf'
    if not fontpath.exists():fontpath=Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
    def f(size):return ImageFont.truetype(str(fontpath),size)
    titles={'fridge':'냉장고','input_counter':'사람에게 전달','sink':'싱크대','pot':'가스레인지의 냄비','chopping_board':'싱크대 옆 도마',
            'serving_counter':'음식 인계 작업대','dining_table':'주 식탁'}
    previous_tracking_offset=None
    def tracking_eye(target):
        # Keep the close camera in the same visible room as a moving payload.
        # This changes only the view, never agent paths or object placements.
        nonlocal previous_tracking_offset
        offsets=[previous_tracking_offset] if previous_tracking_offset is not None else []
        offsets += [np.asarray(x) for x in ((1.15,.85,-.9),(-1.15,.85,-.9),(1.15,.85,.65),(-1.15,.85,.65),(0,1.2,-1.1),(0,1.2,1.1))]
        for offset in offsets:
            eye=target+offset
            floor=sim.pathfinder.snap_point(mn.Vector3(float(eye[0]),.18,float(eye[2])))
            if not np.isfinite(np.asarray(floor)).all() or np.linalg.norm(np.asarray(floor)[[0,2]]-eye[[0,2]])>.55:continue
            clear=True
            for shift in (np.asarray([0,0,0]),np.asarray([.10,.04,0]),np.asarray([-.10,.04,0])):
                direction=target+shift-eye;distance=float(np.linalg.norm(direction))
                hits=sim.cast_ray(habitat_sim.geo.Ray(mn.Vector3(eye),mn.Vector3(direction/distance)),max_distance=distance).hits
                if any(float(hit.ray_distance)<distance-.28 for hit in hits):clear=False;break
            if clear:
                previous_tracking_offset=offset
                return eye
        # The overhead fallback keeps the whole uncut sequence visible.
        return target+np.asarray([.1,2.0,.1])
    def frame():
        main=camera.get_observation(mn.Vector3(-8.8,.3,-4.6),mn.Vector3(-8.8,13.3,-4.59)).get_image().convert('RGB')
        container_job=next((j for j in jobs.values() if j['phase'] in ('opening','open_hold','pick_hold','closing')),None)
        if container_job:
            if container_job['container']=='fridge':
                target=fridge_p+np.asarray([0,.18,0]);eye=target+np.asarray([.25,.72,1.65])
            else:
                target=storage_p+np.asarray([0,.24,0]);eye=target+np.asarray([-1.4,.55,.8])
        elif workflow.washing_object:
            target=np.asarray(objects[workflow.washing_object].translation,dtype=float)
            eye=target+np.asarray([.35,1.35,-.10])
        elif workflow.chopping_object:
            target=np.asarray(objects[workflow.chopping_object].translation,dtype=float)
            eye=target+np.asarray([.13,1.4,-.25])
        elif any(j['event']['object_id']=='meal_pot' for j in jobs.values()) or workflow.success:
            target=np.asarray(pot.translation,dtype=float)
            eye=tracking_eye(target)
        elif workflow.cooking:
            target=np.asarray(pot.translation,dtype=float)
            eye=target+np.asarray([.85,.65,-.45])
        elif jobs:
            tracked=jobs.get(1,jobs.get(0))
            target=np.asarray(objects[tracked['event']['object_id']].translation,dtype=float)
            eye=tracking_eye(target)
        else:
            target=np.asarray([-11.1,.8,-1.5]);eye=np.asarray([-8.8,3.7,-.6])
        kitchen=close.get_observation(mn.Vector3(target),mn.Vector3(eye)).get_image().convert('RGB')
        image=Image.new('RGB',(1920,1080),'#F4F5F6');draw=ImageDraw.Draw(image)
        image.paste(main,(20,120));image.paste(kitchen,(1190,120))
        draw.text((26,22),'저녁상 준비 v3 | 함께 상차림 · Spot의 냄비 운반',font=f(34),fill='#152B38')
        draw.text((26,73),'전체 연속 실행 · 구간 생략 없음 · GPU 0 · 정해진 협업 순서 시연',font=f(22),fill='#536672')
        draw.text((1200,642),'사람 · 재료 손질과 상차림',font=f(26),fill='#A74B14')
        if workflow.washing_object:
            human_text=labels[workflow.washing_object]+' 양손 세척'
            human_text+='  %.1f / %.1f s'%(workflow.wash_elapsed_seconds,args.wash_seconds)
        elif workflow.chopping_object:
            human_text=labels[workflow.chopping_object]+' 도마 손질'
            human_text+='  %.1f / %.1f s'%(workflow.chopping_elapsed_seconds,args.chop_seconds)
        elif 1 in jobs:
            e=jobs[1]['event'];human_text=labels.get(e['object_id'],e['object_id'])+' -> '+titles[e['destination']]
            phase=jobs[1]['phase']
            if phase in ('opening','open_hold','pick_hold','closing'):
                human_text='식기 수납장'+{'opening':' 여는 중','open_hold':' 열린 상태에서 집기','pick_hold':' 꺼낸 뒤 닫기 준비','closing':' 닫는 중'}[phase]
            elif phase=='waiting_for_container':human_text='식기 수납장 차례를 기다림'
        elif workflow.cooking:human_text='끓이는 중  %.1f / %.1f s'%(workflow.cook_elapsed_seconds,args.cook_seconds)
        elif workflow.meal_ready:human_text='남은 상차림 작업 확인 중'
        else:human_text='다음 재료를 기다리는 중'
        draw.text((1200,685),human_text,font=f(24),fill='#152B38')
        draw.text((1200,741),'Spot · 재료 공급과 상차림',font=f(26),fill='#007AA8')
        if 0 in jobs:
            e=jobs[0]['event'];robot_text=labels.get(e['object_id'],e['object_id'])+' -> '+titles[e['destination']]
            phase=jobs[0]['phase']
            if phase in ('opening','open_hold','pick_hold','closing'):
                suffix={'opening':' 여는 중','open_hold':' 열린 상태에서 집기','pick_hold':' 꺼낸 뒤 닫기 준비','closing':' 닫는 중'}[phase]
                robot_text=('냉장고' if jobs[0]['container']=='fridge' else '식기 수납장')+suffix
            elif phase=='waiting_for_human':robot_text='재료를 건네기 위해 사람을 기다림'
            elif phase=='waiting_for_container':robot_text='식기 수납장 차례를 기다림'
        else:robot_text='대기 / 다음 운반 선택'
        draw.text((1200,784),robot_text,font=f(24),fill='#152B38')
        lines=['세척한 재료: %d / 3'%len(workflow.washed),
               '도마에서 손질한 재료: %d / 3'%len(workflow.chopped),
               '냄비에 넣은 재료: %d / 3'%sum(workflow.locations[x]=='pot' for x in ingredients),
               '식탁에 준비한 식기·빵: %d / 7'%sum(workflow.locations[x]=='dining_table' for x in settings),
               '조리 완료: %s  |  냄비 운반: %s'%('예' if workflow.meal_ready else '아니오','예' if workflow.locations['meal_pot']=='dining_table' else '아니오')]
        for i,text in enumerate(lines):draw.text((1200,845+i*39),text,font=f(23),fill='#152B38')
        draw.text((26,1025),'시뮬레이션 시간 %.1f초  |  %s'%(workflow.time_seconds,'시나리오 완료' if workflow.success else '진행 중'),font=f(26),fill='#176647' if workflow.success else '#152B38')
        return image

    try:
        if args.container_probe:
            for name,motion in containers.items():
                objname='tomato_a' if name=='fridge' else 'plate_1'
                jobs[0]=dict(phase='open_hold',container=name,event=dict(object_id=objname,destination='input_counter' if name=='fridge' else 'dining_table'))
                motion.begin(True)
                for _ in range(8):motion.advance(dt)
                for obj_id,(rec,relative) in storage_bindings.items():
                    objects[obj_id].transformation=rec.get_global_transform(sim)@relative
                frame().save(out/(name+'_open.png'))
                motion.begin(False)
                for _ in range(8):motion.advance(dt)
                for obj_id,(rec,relative) in storage_bindings.items():
                    objects[obj_id].transformation=rec.get_global_transform(sim)@relative
                frame().save(out/(name+'_closed.png'))
            return
        if args.pose_probe:
            obj=objects['tomato_a'];human=sim.agents_mgr[1].articulated_agent
            sim.agents_mgr[1].grasp_mgr.snap_to_obj(obj.object_id,force=True)
            wash=wash_pose(obj)
            workflow.washing_object='tomato_a';wash.apply();wa=wash.audit();frame().save(out/'wash_pose.png')
            wash.restore();workflow.washing_object=None
            human.base_pos=sim.pathfinder.snap_point(mn.Vector3(-11.8,.18,-.48));human.update()
            chop=chop_pose(obj);workflow.chopping_object='tomato_a'
            chop.apply();ca=chop.audit();frame().save(out/'chop_pose.png')
            chop.restore();workflow.chopping_object=None
            fridge_motion.begin(True)
            for _ in range(8):fridge_motion.advance(.1)
            fa=fridge_motion.audit();fridge_motion.begin(False)
            for _ in range(8):fridge_motion.advance(.1)
            write('pose_probe.json',dict(mode='static_pose_and_container_probe_not_task_execution',wash=wa,chop=ca,
                fridge_open=fa,fridge_closed=fridge_motion.audit(),stove=stove['audit'],cutting=cutting.audit()))
            return
        frame().save(out/'initial.png')
        if args.setup_only:
            write('result.json',dict(status='setup_only',stations={k:v.tolist() for k,v in stations.items()},food=pot_food.audit()))
            return
        import imageio
        writer=imageio.get_writer(str(out/'dinner_reference.mp4'),fps=10,codec='libx264',quality=7,macro_block_size=1)
        while tick*dt<args.seconds and not workflow.success:
            workflow.tick(0)
            if 0 not in jobs and not any(e['actor']=='robot' for e in pending_requests):
                options=workflow.robot_tasks()
                if options:
                    chosen=next((x for x in options if x['object_id']=='meal_pot'),options[0])
                    workflow.start_transport(chosen['actor'],chosen['object_id'],chosen['destination'])
            while pending_requests:start_native(pending_requests.pop(0))
            finished=[]
            for uid,job in list(jobs.items()):
                if advance(uid,job):finished.append(uid)
            for uid in finished:del jobs[uid]
            for name,(rec,relative) in storage_bindings.items():
                if actual[name] in ('fridge','storage'):
                    objects[name].transformation=rec.get_global_transform(sim)@relative
            sim.step_physics(dt)
            if pose:pose.apply()
            pot_food.update(tick)
            # Bind active work to the actual native ingredient position.
            washing=workflow.washing_object or workflow.chopping_object
            if washing is not None:
                distance=float(np.linalg.norm(np.asarray(objects[washing].translation)-last_placed[washing]))
                grasped_by_robot=sim.agents_mgr[0].grasp_mgr.is_grasped and sim.agents_mgr[0].grasp_mgr.snap_idx==objects[washing].object_id
                human_owns=sim.agents_mgr[1].grasp_mgr.is_grasped and sim.agents_mgr[1].grasp_mgr.snap_idx==objects[washing].object_id
                if distance>.10 or grasped_by_robot or not human_owns:
                    workflow.update_locations({washing:None})
            workflow.tick(dt);tick+=1
            writer.append_data(np.asarray(frame()));frame_count+=1
            if tick%50==0:
                write('progress.json',dict(tick=tick,workflow=workflow.snapshot(),frames=frame_count))
            if workflow.washing_object and not (out/'washing.png').exists():frame().save(out/'washing.png')
            if workflow.chopping_object and not (out/'chopping.png').exists():frame().save(out/'chopping.png')
            if workflow.cooking and not (out/'cooking.png').exists():frame().save(out/'cooking.png')
            if 1 in jobs and jobs[1]['event']['object_id'] in settings and not (out/'human_table_setting.png').exists():frame().save(out/'human_table_setting.png')
            if 0 in jobs and jobs[0]['event']['object_id']=='meal_pot' and jobs[0]['held'] and not (out/'pot_transport.png').exists():frame().save(out/'pot_transport.png')
            if workflow.meal_served and not (out/'serving.png').exists():frame().save(out/'serving.png')
        from habitat_llm.agent.env.evaluation.predicate_wrappers import SimBasedPredicates
        supports={name:bool(SimBasedPredicates.is_on_top(sim,[objects[name].handle],[dining['handle']]).is_satisfied) for name in (*settings,'meal_pot')}
        pot_carried_by_spot=any(e['type']=='native_release' and e['actor_uid']==0 and e['object_id']=='meal_pot' and e['destination']=='dining_table' for e in events)
        human_settings=[e['object_id'] for e in events if e['type']=='native_release' and e['actor_uid']==1 and e['object_id'] in settings and e['destination']=='dining_table']
        both_empty=not any(sim.agents_mgr[u].grasp_mgr.is_grasped for u in (0,1))
        closed={k:m.is_closed() for k,m in containers.items()}
        supported=all(supports.values()) and pot_carried_by_spot and bool(human_settings) and len(stove_checks)==2 and all(x['on_stove'] for x in stove_checks) and all(closed.values()) and both_empty and not container_owners
        final=frame();final.save(out/'final.png')
        for _ in range(30):writer.append_data(np.asarray(final));frame_count+=1
        write('result.json',dict(status='complete' if workflow.success and supported else 'placement_check_failed' if workflow.success else 'deadline',success=workflow.success and supported,
            mode='scripted_kinematic_native_reference_not_VLM_or_RL',gpu='physical_0',
            workflow=workflow.snapshot(),world_time_seconds=float(sim.get_world_time()),final_native_on_dining_table=supports,
            same_cooking_and_serving_pot_native_id=int(pot.object_id),cooking_stove_checks=stove_checks,pot_carried_by_spot=pot_carried_by_spot,
            human_table_settings=human_settings,both_actors_empty_handed=both_empty,source_containers_closed=closed,container_audits={k:m.audit() for k,m in containers.items()},
            native_grasps_and_releases=[x for x in events if x['type'].startswith('native_')],
            objects={k:dict(handle=v.handle,native_id=int(v.object_id),position=list(v.translation),location=actual[k]) for k,v in objects.items()},
            human_poses=pose_records,pot_visual=pot_food.audit(),cutting_station=cutting.audit(),frames=frame_count,
            video=dict(continuous=True,cuts=0,speed_multiplier=1,fps=10,simulation_frames=tick,final_hold_frames=30),
            abstractions=['procedural open pot and napkins','rigid vegetables consumed into pot','timer cooking and schematic soup/steam','kinematic navmesh transport, native grasp ownership']))
    finally:
        if writer:writer.close()
        write('events.json',events)
        env.env.close()


if __name__=='__main__':main()
