"""Versioned Dinner v4/v5 native reference adapted from the archived v3 runner.

Provenance: vendor/prototypes/dinner_preparation_v3/SOURCE_MANIFEST.json.
New adaptive human policies, physical ACK gates, independent seed/source freeze,
shared GPU0 ownership and three-view recording are not historical v3 results.
This adapter uses kinematic navigation/forced grasp and semantic food processing.
"""
import argparse
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import sys


def _execute(args):
    """Execute a separately frozen version; archived v3 sources stay immutable."""
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '0':
        raise RuntimeError('Use physical GPU 0 only: CUDA_VISIBLE_DEVICES=0')
    from .dinner_cleanup_v10 import workflow_class_for_profile
    workflow_type = workflow_class_for_profile(args)
    cleanup_v10 = getattr(args,'cleanup_readiness_profile','after_cooking_v8')=='after_all_prep_v10'
    root = Path(args.repo).resolve()
    scenario_version=getattr(args,'scenario_version','v4')
    if scenario_version not in('v4','v5','v6','v7','v8'):
        raise ValueError('Explicit versioned Dinner scenario required')
    soups=scenario_version=='v8'
    natural_motion=getattr(args,'human_motion_profile','legacy')=='natural_v9'
    natural_portion=natural_motion and getattr(args,'portion_motion_profile','match_human')!='legacy'
    portion_cycle_seconds=8. if natural_portion else 6.
    grounded=scenario_version in('v7','v8')
    interleaved=scenario_version in('v6','v7','v8')
    expanded=scenario_version in('v5','v6','v7','v8')
    robot_controller=getattr(args,'robot_controller','scripted_reference')
    if robot_controller not in ('scripted_reference','frozen_qwen27b','scripted_teacher','frozen_mlp_head'):
        raise ValueError('Explicit supported Dinner robot controller required')
    latest_v11=(robot_controller=='frozen_qwen27b'and getattr(args,'protocol_version',None)=='dinner_v11_full_horizon_qwen27b_v1')
    latest_v9=(robot_controller=='frozen_qwen27b'and getattr(args,'protocol_version',None)in('dinner_full112_qwen27b_v1','dinner_v11_full_horizon_qwen27b_v1'))
    if latest_v9:
        if latest_v11:
            from .dinner_v11_protocol import validate_args
            validate_args(args)
        else:
            from .dinner_v9_qwen import validate_full112_args
            validate_full112_args(args)
        if getattr(args,'coordinate_binding_version',1)not in(1,2):raise ValueError('Known Dinner input numeric binding required')
    if expanded and robot_controller!='scripted_reference'and not latest_v9:
        raise ValueError('Expanded Dinner model input/action protocol is not yet validated; use a scripted native reference')
    qwen_mode=robot_controller=='frozen_qwen27b'
    head_mode=robot_controller=='frozen_mlp_head'
    neural_mode=qwen_mode or head_mode
    teacher_mode=robot_controller=='scripted_teacher'
    teacher_perturbation=getattr(args,'teacher_perturbation','none')
    if teacher_perturbation not in('none','duplicate_first_supply_once'):
        raise ValueError('Unknown teacher perturbation')
    if teacher_perturbation!='none'and(not teacher_mode or args.private_policy not in('private_dinner_priority_01','private_dinner_priority_02')):
        raise ValueError('Recovery perturbation requires teacher training policy01/02')
    decision_mode=neural_mode or teacher_mode
    if(teacher_mode or head_mode)and(getattr(args,'protocol_version',None)!='v3'or args.max_decisions!=64 or args.seconds!=500
            or args.setup_only or args.bird_camera!='original'or not args.stove_closeup_qa
            or(args.wash_seconds,args.chop_seconds,args.cook_seconds)!=(5.,4.,8.)):
        raise ValueError('Teacher/head mode keeps v3,64choices,500native seconds and the unchanged cameras/timings')
    from .dinner_native_bootstrap import prepare_archive_runtime
    bootstrap_root = prepare_archive_runtime(root, args.runtime, args.out)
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
    from .dinner_meal_visual import create_dinner_meal_visual as PotMealVisual
    from partnr_bridge.dinner_containers_v2 import ContainerMotion,find_native_receptacle,get_stove_station,all_native_receptacles,receptacle_point
    from .dinner_workflow import DinnerWorkflow, DinnerConfig
    np.random.seed(args.seed % (2**32))
    env, _, config, episode = initialize_dinner(bootstrap_root, assets, out, args.seed)
    args._owned_environment=env
    sim, rom = env.sim, env.sim.get_rigid_object_manager()
    manifest = json.loads((assets/'manifest.json').read_text())
    assert manifest['stage'] == 'complete'
    furniture = get_all_furnitures(env)
    (out/'furniture.json').write_text(json.dumps(furniture, default=str, indent=2))
    events, pose_records, jobs, hidden = [], [], {}, []
    container_owners={}
    stove_checks=[]
    frame_count, tick = 0, 0
    dt = .1
    pose = None
    stir_pose = None
    stir_context=None
    stir_records = []
    chop_motion_records=[]
    human_activity_records=[]
    locomotion=None
    locomotion_records=[]
    handoff_records=[]
    portion_pose=None
    portion_approach_points=None
    portion_facing_plans={}
    portion_facing_controls={}
    dining_positions={}
    dining_position_audits=[]
    portion_records=[]
    tool_transition_records=[]
    natural_return_pause={}
    bowl_visual=None
    writer = None
    decision_loop = None
    decision_limit_reached = False
    actual = {}
    labels = {'tomato_a':'토마토 1', 'tomato_b':'토마토 2', 'potato':'감자',
              'bread_side':'빵', 'meal_pot':'수프가 담긴 냄비',
              'plate_1':'앞접시 1','plate_2':'앞접시 2',
              'spoon_1':'수저 1','spoon_2':'수저 2','napkin_1':'냅킨 1','napkin_2':'냅킨 2'}
    if expanded:
        from .dinner_recipe_v5 import LABELS as extra_labels
        labels.update(extra_labels)

    def write(name, data):
        (out/name).write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str))

    tool_grasp=sim.agents_mgr[1].grasp_mgr
    default_human_ee=int(tool_grasp.ee_index)
    original_tool_ee_link=None
    right_wrist_link=None
    if interleaved:
        human=sim.agents_mgr[1].articulated_agent
        ee_names=[human.sim_obj.get_link_name(link)for link in human.params.ee_links]
        if len(ee_names)!=2 or 'right'not in ee_names[1].lower():
            raise RuntimeError('V6 requires an actual native right-hand end effector at index1')
        wrists=[link for link in human.sim_obj.get_link_ids()if human.sim_obj.get_link_name(link).lower()=='right_wrist']
        if len(wrists)!=1:raise RuntimeError('Expected exactly one anatomical native right wrist')
        right_wrist_link=int(wrists[0]);original_tool_ee_link=int(human.params.ee_links[1])
        write('human_tool_mapping.json',dict(native_ee_links=list(human.params.ee_links),
            native_ee_link_names=ee_names,default_transport_ee=default_human_ee,tool_ee=1,
            tool_wrist_link=right_wrist_link,tool_wrist_name=human.sim_obj.get_link_name(right_wrist_link),
            original_tool_ee_link_restored_after_release=True,
            grasp_manager_count=len(sim.agents_mgr[1].grasp_mgrs),
            finger_links=[dict(link=int(link),name=human.sim_obj.get_link_name(link),
                joint_positions=int(human.sim_obj.get_link_num_joint_pos(link)))
                for link in human.sim_obj.get_link_ids()
                if any(k in human.sim_obj.get_link_name(link).lower()for k in('index','thumb','middle','ring','pinky'))]))

    def select_tool_hand():
        if tool_grasp.is_grasped:
            raise RuntimeError('Release food before selecting the right tool hand')
        if interleaved:
            sim.agents_mgr[1].articulated_agent.params.ee_links[1]=right_wrist_link
            tool_grasp.ee_index=1

    def restore_transport_hand():
        if tool_grasp.is_grasped:
            raise RuntimeError('Release the native tool before restoring the transport hand')
        if interleaved:
            tool_grasp.ee_index=default_human_ee
            sim.agents_mgr[1].articulated_agent.params.ee_links[1]=original_tool_ee_link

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
    if soups:
        # Public, fixed counter next to the stove: no completion-dependent move.
        # The two initially empty bowls are placed here, not fetched implicitly.
        serving_p=np.asarray([pot_p[0]-.64,float(board_p[1]),pot_p[2]])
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

    wash_approach=None
    if natural_motion and not args.setup_only:
        from .dinner_wash_approach_v9 import load_wash_approach
        if not getattr(args,'wash_stance_plan',None):raise RuntimeError('Full natural washing requires a measured approach proposal')
        wash_approach=load_wash_approach(args.wash_stance_plan,sink_p)
        bound={}
        for key,spec in wash_approach.materials.items():
            snapped=np.asarray(sim.pathfinder.snap_point(mn.Vector3(spec.stance_world)),dtype=float)
            error=float(np.linalg.norm(snapped-np.asarray(spec.stance_world)))
            if not np.isfinite(snapped).all()or error>.002:raise RuntimeError('Qualified wash stance is not on the current native navmesh: '+key)
            bound[key]=dict(target=list(spec.target_world),stance=list(spec.stance_world),yaw=spec.yaw_radians,
                hand_separation_m=spec.hand_separation_m,current_navmesh_error_m=error)
        write('wash_approach_binding_v9.json',dict(scope='PUBLIC_PHYSICAL_WORKSITE_PARAMETERS_NOT_ACTION_ADVICE',
            model_input=False,chosen_front_offset_world_x_m=wash_approach.chosen_front_offset_world_x_m,
            materials=bound,full_reference_must_walk=True,proposal_does_not_certify_task_success=True))

    def load(kind):
        path = assets / manifest['objects'][kind]['config']
        manager=sim.get_object_template_manager()
        ids = manager.load_configs(str(path))
        template_id=ids[0]
        if expanded and kind in ('tomato','potato'):
            # Keep the original mesh size and v4 templates. The default 4 cm
            # Bullet margin doubles small foods' footprint on this shelf.
            from .dinner_recipe_v5 import COLLISION_MARGIN_M
            attributes=manager.get_template_by_id(template_id)
            attributes.margin=COLLISION_MARGIN_M
            template_id=manager.register_template(attributes,'dinner_v5_'+kind+'_2mm')
        obj = rom.add_object_by_template_id(template_id)
        obj.motion_type = habitat_sim.physics.MotionType.KINEMATIC
        return obj

    def canonical_work_prop(obj,label):
        attributes=obj.creation_attributes
        attributes.compute_COM_from_shape=False
        attributes.com=mn.Vector3.zero_init()
        attributes.margin=.002
        template=sim.get_object_template_manager().register_template(attributes,'dinner_v7_canonical_'+label)
        replacement=rom.add_object_by_template_id(template)
        replacement.motion_type=habitat_sim.physics.MotionType.KINEMATIC
        replacement.transformation=mn.Matrix4(obj.transformation)
        rom.remove_object_by_id(obj.object_id)
        return replacement

    ingredients = ('tomato_a', 'tomato_b', 'potato')
    settings = ('plate_1','plate_2','spoon_1','spoon_2','napkin_1','napkin_2','bread_side')
    objects = {name:load('potato' if name=='potato' else 'tomato') for name in ingredients}
    if expanded:
        from .dinner_recipe_v5 import INGREDIENT_IDS,create_v5_extra_ingredients
        ingredients=INGREDIENT_IDS
        objects.update(create_v5_extra_ingredients(env,out/'visual_assets/extra_ingredients'))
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
    if grounded:pot=canonical_work_prop(pot,'pot')
    objects['meal_pot']=pot
    pot_initial=np.asarray(pot.translation,dtype=float).copy()
    pot_food=PotMealVisual(env,pot.handle,out/'visual_assets/food',radius=.125,surface_y=.095)
    cutting=create_cutting_board(env,out/'visual_assets/board',position=board_p.tolist())
    board,knife=cutting.board,cutting.knife
    stations['chopping_board']=np.asarray(cutting.top_world,dtype=float)
    knife_rest=mn.Matrix4(knife.transformation)
    ladle=None
    ladle_rest=None
    if expanded:
        from .dinner_cooking_motion import create_ladle
        ladle=create_ladle(env,out/'visual_assets/ladle',position=(pot_p+np.asarray([.23,.045,-.16])).tolist())
        ladle.rotation=mn.Quaternion.rotation(mn.Rad(-math.pi/2),mn.Vector3.x_axis())
        ladle_rest=mn.Matrix4(ladle.transformation)
    if grounded:
        board=canonical_work_prop(board,'board');knife=canonical_work_prop(knife,'knife')
        ladle=canonical_work_prop(ladle,'ladle')
        cutting.board=board;cutting.knife=knife
        stations['chopping_board']=np.asarray(cutting.top_world,dtype=float)
        knife_rest=mn.Matrix4(knife.transformation);ladle_rest=mn.Matrix4(ladle.transformation)
    soup_bowls=('soup_bowl_1','soup_bowl_2') if soups else ()
    if soups:
        from .dinner_bowls_v8 import SoupBowlVisuals
        bowl_visual=SoupBowlVisuals(env,out/'visual_assets/soup_bowls',
            initial_positions={key:(serving_p+np.asarray([0,.012,z])).tolist()
                for key,z in zip(soup_bowls,(-.17,.17))})
        objects.update(bowl_visual.bowls)
        labels.update(soup_bowl_1='국그릇 1',soup_bowl_2='국그릇 2')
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
    if soups:offsets.update(soup_bowl_1=(-.23,-.47),soup_bowl_2=(.23,-.47))
    if expanded:
        from .dinner_recipe_v5 import INGREDIENT_OFFSETS
        offsets.update(INGREDIENT_OFFSETS)
    from .dinner_dining_layout_v11 import dining_offset, ORIGINAL as ORIGINAL_DINING_LAYOUT
    dining_profile=getattr(args,'dining_layout_profile',ORIGINAL_DINING_LAYOUT)
    dining_offsets={name:dining_offset(name,value,dining_profile)for name,value in offsets.items()}
    if dining_profile!=ORIGINAL_DINING_LAYOUT:
        write('dining_layout_profile_v11.json',dict(profile=dining_profile,
            original_offsets={name:list(value)for name,value in offsets.items()},
            dining_offsets={name:list(value)for name,value in dining_offsets.items()},
            applied_only_to='prospective_dining_table_transport_targets',
            source_positions_changed=False,object_sizes_changed=False,planning_margin_m=.04,
            reservation_padding_m=.025,release_margin_m=.012,
            semantic_task_changed=False,new_post_release_position_correction_added=False,
            inherited_robot_endpoint_actuation='kinematic_endpoint_assignment_after_desnap_or_place_apply',
            shared_human_robot_physical_release_validated=False))
    source_offsets={'plate_1':(0,-.46),'plate_2':(0,.46),
                    'spoon_1':(-.12,-.18),'spoon_2':(-.12,.18),
                    'napkin_1':(.04,-.18),'napkin_2':(.04,.18),
                    'bread_side':(0,0)}
    last_placed={}
    def place(obj, station, name, source=False, *, apply=True):
        p = stations[station].copy()
        if natural_motion and station=='pot'and name in ingredients:
            # Release over the open rim before the same semantic consumption;
            # do not lower a held hand through the wall to the stove origin.
            p[1]=float(pot.translation[1])+.15
        if grounded and station=='sink'and name in('kitchen_knife','cutting_board'):
            p[0]-=.10;p[2]+=-.28 if name=='kitchen_knife'else .25
        elif soups and station=='serving_counter'and name in soup_bowls:
            p[2]+=-.17 if name==soup_bowls[0] else .17
        elif station in ('fridge','storage','dining_table','input_counter','sink'):
            ox,oz=(dining_offsets if station=='dining_table'else offsets)[name]
            if station=='sink': ox,oz=(.20, offsets[name][0])
            if station=='storage':ox,oz=source_offsets[name]
            p[0]+=ox;p[2]+=oz
        low = float(obj.collision_shape_aabb.min[1])
        if natural_motion:
            # Native grasp transport rotates the payload with the hand. Use
            # its rotated collision bounds when returning it to a surface.
            box=obj.collision_shape_aabb;rotation=obj.rotation.to_matrix()
            low=min(sum(float(rotation[c][1])*float(point[c])for c in range(3))
                for point in((x,y,z)for x in(box.min[0],box.max[0])
                    for y in(box.min[1],box.max[1])for z in(box.min[2],box.max[2])))
        p[1] += -low + .006
        if apply:
            obj.translation=mn.Vector3(p)
            last_placed[name]=p.copy()
        return p
    for name in ingredients: place(objects[name],'fridge',name,True)
    for name in settings: place(objects[name],'storage',name,True)
    for name in soup_bowls:place(objects[name],'serving_counter',name)
    actual.update({k:'fridge' for k in ingredients})
    actual.update({k:'storage' for k in settings});actual['meal_pot']='pot'
    if grounded:
        objects.update(kitchen_knife=knife,cutting_board=board)
        actual.update(kitchen_knife='chopping_board',cutting_board='chopping_board')
    if soups:
        actual.update({key:'serving_counter' for key in soup_bowls})
        bowl_visual.update()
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
    if expanded:
        world_boxes={}
        for name in ingredients:
            obj=objects[name];bounds=obj.collision_shape_aabb
            points=np.asarray([list(obj.transformation.transform_point(mn.Vector3(x,y,z)))
                for x in(bounds.min[0],bounds.max[0])for y in(bounds.min[1],bounds.max[1])for z in(bounds.min[2],bounds.max[2])])
            world_boxes[name]=(points.min(axis=0),points.max(axis=0))
        clearances=[]
        for i,left in enumerate(ingredients):
            for right in ingredients[i+1:]:
                alo,ahi=world_boxes[left];blo,bhi=world_boxes[right]
                gap=float(max((blo-ahi).max(),(alo-bhi).max()))
                clearances.append(dict(left=left,right=right,axis_aligned_gap_m=gap,separated=gap>=.003))
        write('initial_ingredient_clearance.json',dict(pairs=clearances,conservative_world_aabb=True))
        if not all(x['separated']for x in clearances):
            raise RuntimeError('V5 ingredient source placements overlap: '+str([x for x in clearances if not x['separated']]))
    def portion_stance_candidates(name):
        a=np.asarray(pot.translation,dtype=float);b=np.asarray(objects[name].translation,dtype=float)
        center=(a+b)*.5;direction=b-a
        normal=np.asarray([-direction[2],0.,direction[0]])
        normal/=np.linalg.norm(normal[[0,2]])
        if np.dot(normal[[0,2]],(input_p-center)[[0,2]])<0:normal=-normal
        candidates={}
        for radius in((.25,.35,.45,.6,.8,1.)if natural_motion else(.45,.6,.8,1.)):
            for angle in np.linspace(0.,2*math.pi,16,endpoint=False):
                desired=center+np.asarray([radius*math.cos(angle),0.,radius*math.sin(angle)]);desired[1]=.18
                point=np.asarray(sim.pathfinder.snap_point(mn.Vector3(desired)),dtype=float)
                if not np.isfinite(point).all():continue
                worst=max(np.linalg.norm((point-a)[[0,2]]),np.linalg.norm((point-b)[[0,2]]))
                if worst>1.15:continue
                key=tuple(round(float(v),3)for v in point)
                score=(float(worst),-float(np.dot((point-center)[[0,2]],normal[[0,2]])))
                candidates[key]=(score,point)
        if not candidates:raise RuntimeError('No public serving stance candidates on actual native navmesh')
        return [p for _,p in sorted(candidates.values(),key=lambda x:x[0])][:(12 if natural_motion else 8)]

    stance_calibration=None
    if soups and getattr(args,'portion_stance_plan',None):
        stance_calibration=json.loads(Path(args.portion_stance_plan).read_text())
        if stance_calibration.get('schema')!='dinner_v8_native_portion_stance_calibration_v1'or set(stance_calibration['stances'])!=set(soup_bowls):
            raise RuntimeError('Invalid native serving stance calibration')
        if natural_portion and not args.setup_only and stance_calibration.get('human_motion_profile')!='natural_v9':
            raise RuntimeError('Natural serving needs its own validated stance; a legacy reach plan is insufficient')
        if np.linalg.norm(np.asarray(stance_calibration['pot_world_position'])-np.asarray(pot.translation))>1e-4:
            raise RuntimeError('Serving calibration pot geometry differs from this actual layout')
        for key in soup_bowls:
            if np.linalg.norm(np.asarray(stance_calibration['bowl_world_positions'][key])-np.asarray(objects[key].translation))>1e-4:
                raise RuntimeError('Serving calibration bowl geometry differs from this actual layout')

    def portion_stance(name):
        if stance_calibration is None:return portion_stance_candidates(name)[0]
        target=np.asarray(stance_calibration['stances'][name],dtype=float)
        point=np.asarray(sim.pathfinder.snap_point(mn.Vector3(target)),dtype=float)
        if not np.isfinite(point).all()or np.linalg.norm(point-target)>.01:
            raise RuntimeError('Calibrated serving stance is not valid on this actual native navmesh')
        return point

    for uid,home in [(0,[-10.4,.18,-2.7]),(1,[-11.8,.18,-1.3])]:
        agent=sim.agents_mgr[uid].articulated_agent
        agent.base_pos=sim.pathfinder.snap_point(mn.Vector3(home));agent.update()

    if getattr(args,'tool_geometry_qa',False):
        pot_food.set_filled(True,hot=False)
        def matrix(value):
            value=value()if callable(value)else value
            return np.asarray(value,dtype=float).tolist()
        receipt={}
        for key,obj in [('pot',pot),('knife',knife),('ladle',ladle)]+[
                ('meal_prop_'+str(i),entry[0])for i,entry in enumerate(pot_food.props)]:
            if obj is None:continue
            attributes=obj.creation_attributes
            nodes=[]
            for node in obj.visual_scene_nodes:
                box=node.cumulative_bb
                nodes.append(dict(absolute=matrix(node.absolute_transformation),local=matrix(node.transformation),
                    bounds_min=list(box.min),bounds_max=list(box.max)))
            attrs={}
            for name in('COM','com','compute_COM_from_shape','scale','margin','render_asset_handle'):
                if hasattr(attributes,name):
                    value=getattr(attributes,name)
                    try:value=list(value)
                    except TypeError:pass
                    attrs[name]=value
            receipt[key]=dict(native_id=int(obj.object_id),handle=obj.handle,body=matrix(obj.transformation),
                creation_attributes=attrs,visual_nodes=nodes)
        skeletons={}
        for uid in(0,1):
            agent=sim.agents_mgr[uid].articulated_agent
            skeletons[str(uid)]=dict(base_pos=list(agent.base_pos),base_offset=list(agent.params.base_offset),
                leg_joints=list(agent.params.leg_joints or[]),leg_init_params=list(agent.params.leg_init_params or[]),
                joint_positions=list(agent.sim_obj.joint_positions),
                links=[dict(link=int(link),name=agent.sim_obj.get_link_name(link),
                    joint_offset=int(agent.sim_obj.get_link_joint_pos_offset(link)),joint_positions=int(agent.sim_obj.get_link_num_joint_pos(link)),
                    absolute=matrix(agent.sim_obj.get_link_scene_node(link).absolute_transformation))for link in agent.sim_obj.get_link_ids()])
        write('tool_geometry_qa.json',dict(objects=receipt,skeletons=skeletons,native_time_seconds=float(sim.get_world_time()),
            visual_stage='filled_engineering_geometry_only_no_semantic_progress',model_requests=0))
        if soups:
            from .dinner_portion_motion_v8 import set_ladle_portion_pose,qualify_native_probe
            transform=board_rec.get_global_transform(sim)
            corners=[list(transform.transform_point(mn.Vector3(x,y,z)))for x in(board_rec.bounds.min[0],board_rec.bounds.max[0])
                for y in(board_rec.bounds.min[1],board_rec.bounds.max[1])for z in(board_rec.bounds.min[2],board_rec.bounds.max[2])]
            placements={key:dict(position=list(objects[key].translation),
                supported=bool(SimBasedPredicates.is_on_top(sim,[objects[key].handle],[board_f['handle']]).is_satisfied),
                public_stance=list(portion_stance(key)))for key in soup_bowls}
            write('initial_soup_bowl_placement.json',dict(bowls=placements,serving_receptacle=board_rec.unique_name,
                serving_receptacle_world_corners=corners,serving_native_handle=board_f['handle']))
            if not all(x['supported']for x in placements.values()):raise RuntimeError('Initial soup bowls lack actual counter support')
            probes={};fit_attempts={};chosen_stances={};physics_steps=0
            for key in soup_bowls:
                # Authoring-only initial placement. Full runs walk this same
                # public navmesh stance; they never teleport at portion start.
                human=sim.agents_mgr[1].articulated_agent
                fit_attempts[key]=[];probe=None;accepted=False
                origin=sim.pathfinder.snap_point(human.base_pos)
                for stance in portion_stance_candidates(key):
                    path=habitat_sim.ShortestPath();path.requested_start=origin;path.requested_end=mn.Vector3(stance)
                    if not sim.pathfinder.find_path(path):
                        fit_attempts[key].append(dict(stance=stance.tolist(),accepted=False,reason='no_actual_navmesh_route'));continue
                    human.base_pos=mn.Vector3(stance);human.update();select_tool_hand()
                    try:
                        probe=set_ladle_portion_pose(env,pot,ladle,objects[key],float(sim.get_world_time()),tool_grasp,
                            soup_object=pot_food.props[0][0],cycle_seconds=6.,cycles=2)
                    except RuntimeError as error:
                        fit_attempts[key].append(dict(stance=stance.tolist(),accepted=False,error=repr(error)))
                        write('portion_stance_fit_attempts.json',fit_attempts)
                        continue
                    tool_grasp.snap_to_obj(ladle.object_id,force=True,keep_T=probe.keep_transform)
                    probe.apply(float(sim.get_world_time()));samples=[probe.audit()]
                    for _ in range(121):
                        sim.step_physics(dt);physics_steps+=1;probe.apply(float(sim.get_world_time()));samples.append(probe.audit())
                    trial=dict(samples=samples,final=probe.audit(),positive_samples_all_valid=all(a['portion_motion_valid']for a in samples[1:]))
                    try:
                        trial.update(qualify_native_probe(samples))
                        accepted=trial['final']['scoop_count']==2 and trial['final']['pour_count']==2
                    except ValueError as error:
                        trial.update(qualified_final_12_seconds=False,qualification_error=str(error));accepted=False
                    fit_attempts[key].append(dict(stance=stance.tolist(),accepted=accepted,scope='actual_wrist_and_two_native_cycles',probe=trial))
                    write('portion_stance_fit_attempts.json',fit_attempts)
                    tool_grasp.desnap(force=True);probe.restore();ladle.transformation=ladle_rest;restore_transport_hand()
                    if accepted:
                        chosen_stances[key]=stance.tolist();probes[key]=trial;break
                    probe=None
                if not accepted:raise RuntimeError('No bounded native serving stance passed strict wrist and actual two-cycle motion')
            write('portion_setup_geometry.json',dict(scope='SETUP_NATIVE_MOTION_PROBE_NOT_TASK_OR_MODEL',
                model_requests=0,physics_steps=physics_steps,probes=probes,
                setup_initial_pose_placement=True,full_reference_uses_actual_navmesh_walk=True,
                initial_bowl_support={key:bool(SimBasedPredicates.is_on_top(sim,[objects[key].handle],[board_f['handle']]).is_satisfied)for key in soup_bowls}))
            if not all(x['qualified_final_12_seconds']and x['final']['scoop_count']==2 and x['final']['pour_count']==2 for x in probes.values()):
                raise RuntimeError('Bounded native portion probe failed actual trajectory or two dip/pour crossings')
            write('portion_stance_calibration.json',dict(schema='dinner_v8_native_portion_stance_calibration_v1',
                stances=chosen_stances,pot_world_position=list(pot.translation),
                bowl_world_positions={key:list(objects[key].translation)for key in soup_bowls},
                source='bounded actual native stance/wrist/trajectory probe',full_reference_must_walk=True))

    pending_requests=[]
    def wash_pose(obj):
        target=sink_p.copy();target[1]-=.02 if natural_motion else .12
        width=max(float(obj.aabb.size()[0]),float(obj.aabb.size()[2]))
        if natural_motion:
            from .dinner_work_motion_v9 import set_supported_wash_pose
            name=next(key for key,value in objects.items()if value.object_id==obj.object_id)
            spec=wash_approach.materials[name]
            target=np.asarray(spec.target_world,dtype=float)
            return set_supported_wash_pose(env,obj,target,grasp_manager=tool_grasp,
                basin_counter_y=float(sink_p[1]),hand_separation=spec.hand_separation_m)
        return set_two_hand_wash_pose(env,obj,target,basin_counter_y=float(sink_p[1]),hand_separation=min(.15,max(.075,width*.95)))
    def chop_pose(obj):
        target=np.asarray(cutting.top_world,dtype=float)+np.asarray([-.025,-float(obj.aabb.min[1])+.002,0])
        if interleaved:
            if natural_motion:
                from .dinner_work_motion_v9 import set_natural_chop_pose as set_gripped_chop_pose
                from .dinner_tool_transition_v9 import set_tool_work_transition
                target=np.asarray(obj.translation,dtype=float).copy()
                return set_tool_work_transition(env,knife,lambda:set_gripped_chop_pose(env,obj,cutting,
                    food_position=target,native_time_seconds=float(sim.get_world_time()),grasp_manager=tool_grasp),
                    float(sim.get_world_time()),tool_grasp,knife_rest)
            else:
                from .dinner_cooking_motion_v6 import set_gripped_chop_pose
            target=np.asarray(obj.translation,dtype=float).copy()
            return set_gripped_chop_pose(env,obj,cutting,food_position=target,
                native_time_seconds=float(sim.get_world_time()),grasp_manager=tool_grasp)
        if expanded:
            from .dinner_cooking_motion import set_raised_chop_pose
            return set_raised_chop_pose(env,obj,cutting,food_position=target)
        return set_chop_work_pose(env,obj,cutting,food_position=target)

    def acknowledge_natural_chop(name):
        if not pose.work_active or getattr(pose,'native_chop_acknowledged',False):return
        workflow.ack_chop_tool_grasp(dict(object_id=name,native_object_id=int(objects[name].object_id),
            actor='human',station='chopping_board',same_id_verified=True,
            tool_native_object_id=int(knife.object_id),food_released=True,
            food_supported=native_support(name,'chopping_board'),at_station=actual[name]=='chopping_board',
            tool_grasp_verified=bool(tool_grasp.is_grasped and tool_grasp.snap_idx==knife.object_id),
            human_holds_tool=bool(tool_grasp.is_grasped and tool_grasp.snap_idx==knife.object_id)))
        pose.native_chop_acknowledged=True
        chop_motion_records.append(dict(boundary='started',object_id=name,native_object_id=int(objects[name].object_id),
            native_time_seconds=float(sim.get_world_time()),food_released=True,
            food_supported=native_support(name,'chopping_board'),audit=pose.audit()))
    def on_event(event):
        nonlocal pose,stir_pose,portion_pose,portion_approach_points
        events.append(event)
        if event['type']=='transport_requested':
            pending_requests.append(event)
        elif event['type']=='wash_started':
            ensure_work_grasp(event['object_id'])
            pose=wash_pose(objects[event['object_id']])
            last_placed[event['object_id']]=np.asarray(objects[event['object_id']].translation,dtype=float)
            pose_records.append(pose.audit())
        elif event['type'] in ('wash_finished','wash_cancelled'):
            if pose: pose.restore();pose=None
            if event['type']=='wash_finished':
                from habitat.sims.habitat_simulator.object_state_machine import set_state_of_obj
                set_state_of_obj(objects[event['object_id']],'is_clean',True)
        elif event['type']=='chop_started':
            ensure_work_grasp(event['object_id'])
            if interleaved:
                tool_grasp.desnap(force=True)
                place(objects[event['object_id']],'chopping_board',event['object_id'])
                select_tool_hand()
            pose=chop_pose(objects[event['object_id']])
            if interleaved and not natural_motion:
                tool_grasp.snap_to_obj(knife.object_id,force=True,keep_T=pose.keep_transform)
                pose.apply(float(sim.get_world_time()))
                name=event['object_id']
                workflow.ack_chop_tool_grasp(dict(object_id=name,native_object_id=int(objects[name].object_id),
                    actor='human',station='chopping_board',same_id_verified=True,
                    tool_native_object_id=int(knife.object_id),food_released=True,
                    food_supported=native_support(name,'chopping_board'),at_station=actual[name]=='chopping_board',
                    tool_grasp_verified=bool(tool_grasp.is_grasped and tool_grasp.snap_idx==knife.object_id),
                    human_holds_tool=bool(tool_grasp.is_grasped and tool_grasp.snap_idx==knife.object_id)))
                chop_motion_records.append(dict(boundary='started',object_id=name,native_object_id=int(objects[name].object_id),
                    native_time_seconds=float(sim.get_world_time()),food_released=tool_grasp.snap_idx!=objects[name].object_id,
                    food_supported=native_support(name,'chopping_board'),audit=pose.audit()))
            last_placed[event['object_id']]=np.asarray(objects[event['object_id']].translation,dtype=float)
            pose_records.append(pose.audit())
        elif event['type'] in ('chop_finished','chop_cancelled'):
            if natural_motion and interleaved:
                if pose is not None:
                    raise RuntimeError('Natural chop ended before actual animated tool return; preserve the failed run')
                restore_transport_hand()
                return
            if interleaved and tool_grasp.is_grasped and tool_grasp.snap_idx==knife.object_id:
                tool_grasp.desnap(force=True)
            if pose:pose.restore();pose=None
            if interleaved:
                knife.transformation=knife_rest
                restore_transport_hand()
        elif event['type']=='stir_finished'and interleaved:
            release_stir_pose('finished',event.get('object_id'))
        elif event['type']=='stir_cancelled'and interleaved:
            release_stir_pose('cancelled',event.get('object_id'))
        elif event['type']=='cooking_started':
            pot_food.set_stage('cooking')
            stove_checks.append(dict(event='cooking_started',native_id=int(pot.object_id),on_stove=bool(SimBasedPredicates.is_on_top(sim,[pot.handle],[stove['handle']]).is_satisfied)))
        elif event['type']=='cooking_cancelled'and expanded and stir_pose is not None:
            if interleaved:
                release_stir_pose('cancelled')
                return
            stir_records.append(dict(boundary='cancelled',native_time_seconds=float(sim.get_world_time()),audit=stir_pose.audit()))
            gm=sim.agents_mgr[1].grasp_mgr
            if gm.is_grasped and gm.snap_idx==ladle.object_id:gm.desnap(force=True)
            stir_pose.restore();stir_pose=None
            ladle.transformation=ladle_rest
            restore_transport_hand()
        elif event['type']=='meal_ready':
            if interleaved:
                release_stir_pose('finished')
            elif expanded:
                if stir_pose is None:
                    raise RuntimeError('V5 meal readiness has no native ladle-stir pose')
                final_stir=stir_pose.audit()
                stir_records.append(dict(boundary='finished',native_time_seconds=float(sim.get_world_time()),audit=final_stir))
                gm=sim.agents_mgr[1].grasp_mgr
                if not gm.is_grasped or gm.snap_idx!=ladle.object_id:
                    raise RuntimeError('Human lost the actual ladle before cooking finished')
                gm.desnap(force=True)
                stir_pose.restore();stir_pose=None
                ladle.transformation=ladle_rest
                restore_transport_hand()
            pot_food.set_stage('ready')
            stove_checks.append(dict(event='meal_ready',native_id=int(pot.object_id),on_stove=bool(SimBasedPredicates.is_on_top(sim,[pot.handle],[stove['handle']]).is_satisfied)))
        elif event['type']=='portion_cancelled'and soups and portion_pose is not None:
            if natural_motion:
                raise RuntimeError('Natural portion cancelled during actual tool work/return; preserve the failed run')
            portion_records.append(dict(boundary='cancelled',object_id=event.get('object_id'),tick=tick,
                native_time_seconds=float(sim.get_world_time()),audit=portion_pose.audit()))
            if tool_grasp.is_grasped and tool_grasp.snap_idx==ladle.object_id:tool_grasp.desnap(force=True)
            portion_pose.restore();portion_pose=None;ladle.transformation=ladle_rest;restore_transport_hand()
            portion_approach_points=None
        elif (event['type']=='transport_finished' and event.get('succeeded') is True
              and event.get('object_id')=='meal_pot' and event.get('destination')=='dining_table'):
            pot_food.set_stage('served')
    def ensure_work_grasp(name):
        obj=objects[name];gm=sim.agents_mgr[1].grasp_mgr
        if gm.is_grasped:
            if gm.snap_idx!=obj.object_id:raise RuntimeError('Human work cannot replace another held object')
            return
        gm.snap_to_obj(obj.object_id,force=True)
        if not gm.is_grasped or gm.snap_idx!=obj.object_id:raise RuntimeError('Human work grasp failed')
        workflow.ack_grasp(name,'human',dict(object_id=name,actor='human',native_object_id=int(obj.object_id),
            same_id_verified=True,grasp_verified=True))

    workflow=workflow_type(DinnerConfig(ingredients=ingredients,table_settings=settings,
        wash_seconds=args.wash_seconds,chop_seconds=args.chop_seconds,cook_seconds=args.cook_seconds,
        require_human_stir=expanded,stir_after_each_add_seconds=4. if interleaved else 0.,
        human_can_supply_ingredients=interleaved,chop_uses_tool_grasp=interleaved,
        require_serving_handoff=grounded and not soups,require_postcook_cleanup=grounded,
        serve_in_bowls=soups,shared_postcook_tasks=soups,portion_seconds=2*portion_cycle_seconds,retain_qualified_work_for_release=natural_motion),
        on_event=on_event,private_policy=args.private_policy)
    workflow.bind_native_ids({k:int(objects[k].object_id)for k in(*ingredients,*settings,'meal_pot')})
    if interleaved:workflow.bind_chopping_tool(int(knife.object_id))
    if grounded:workflow.bind_cleanup_tools(dict(kitchen_knife=int(knife.object_id),cutting_board=int(board.object_id)))
    if soups:
        workflow.bind_serving_bowls({key:int(objects[key].object_id)for key in soup_bowls},
            ladle_native_id=int(ladle.object_id),initial_locations={key:'serving_counter'for key in soup_bowls})
    initial_native_ids={k:int(o.object_id) for k,o in objects.items()}
    dispatcher=None
    if decision_mode:
        if latest_v9:
            from .dinner_v9_qwen import DinnerV9Dispatcher as DinnerActionDispatcher
        else:
            from .dinner_qwen_actions import DinnerActionDispatcher
        dispatcher=DinnerActionDispatcher(workflow,dt_seconds=dt,
            on_feedback=lambda row:events.append(dict(type='robot_action_feedback',tick=row['tick_end'],**row)))

    station_handles={'fridge':fridge['handle'],'storage':island['handle'],
        'input_counter':island['handle'],'sink':sink_cab['handle'],
        'chopping_board':board.handle,'pot':pot.handle,'dining_table':dining['handle'],
        'serving_counter':board_f['handle'] if soups else serving['handle']}
    def native_support(name,station):
        return bool(SimBasedPredicates.is_on_top(sim,[objects[name].handle],[station_handles[station]]).is_satisfied)

    def native_holder(actor):
        gm=sim.agents_mgr[0 if actor=='robot' else 1].grasp_mgr
        if not gm.is_grasped:return None
        matches=[key for key,obj in objects.items() if int(obj.object_id)==int(gm.snap_idx)]
        return matches[0] if len(matches)==1 else 'unregistered_native_object_'+str(gm.snap_idx)

    def native_at_source(name,source):
        obj=objects[name]
        if int(obj.object_id)!=initial_native_ids[name]:return False
        if source in ('fridge','storage'):
            parent=fridge if source=='fridge' else island
            return bool(SimBasedPredicates.is_inside(sim,[obj.handle],[parent['handle']]).is_satisfied)
        if source=='pot' and name=='meal_pot':
            return bool(SimBasedPredicates.is_on_top(sim,[pot.handle],[stove['handle']]).is_satisfied)
        if grounded and source=='serving_counter'and name=='meal_pot':
            return native_support(name,'serving_counter')
        if soups and source in('serving_counter','chopping_board'):
            if (latest_v9 or cleanup_v10)and name=='cutting_board'and source=='chopping_board':
                return bool(SimBasedPredicates.is_on_top(sim,[obj.handle],[board_f['handle']]).is_satisfied)
            return native_support(name,source)
        return False

    def verify_v10_cleanup_source(event):
        name=event['object_id']
        if not cleanup_v10 or name not in ('kitchen_knife','cutting_board'):return
        from .dinner_cleanup_v10 import verify_cleanup_pickup
        evidence=dict(actor=event['actor'],transport_id=event['transport_id'],
            source=event['source'],actual_location=actual[name],
            same_id=int(objects[name].object_id)==initial_native_ids[name],
            source_supported=native_at_source(name,event['source']),
            native_holders={actor:native_holder(actor)for actor in('robot','human')},
            ingredients_retained=all(key in hidden_membership for key in ingredients),
            pot_on_stove=bool(SimBasedPredicates.is_on_top(sim,[pot.handle],[stove['handle']]).is_satisfied))
        log('v10_cleanup_current_native_precondition_observed',object_id=name,**evidence)
        verify_cleanup_pickup(workflow,name,**evidence)

    def transport_evidence(uid,job,destination,human_holds):
        e=job['event'];name=e['object_id'];obj=objects[name]
        gm=sim.agents_mgr[uid].grasp_mgr
        consumed=destination=='pot' and name in ingredients
        return dict(object_id=name,actor=e['actor'],native_object_id=int(obj.object_id),
            observed=True,destination=destination,same_id_verified=int(obj.object_id)==initial_native_ids[name],arrived=actual[name]==destination,
            human_holds=bool(uid==1 and gm.is_grasped and gm.snap_idx==obj.object_id),
            work_location_verified=bool(human_holds and actual[name]==destination),
            released=not gm.is_grasped,
            supported=(consumed and name in hidden_membership) or (False if human_holds else native_support(name,destination)),
            pot_id='meal_pot',pot_native_object_id=int(pot.object_id),
            added_to_pot_verified=bool(consumed and name in hidden_membership),
            source_container_closed=(job.get('source_closed_at_departure')is True if interleaved else
                containers[e['source']].is_closed())if e['source']in containers else True,
            source_container_currently_closed=containers[e['source']].is_closed()if e['source']in containers else True,
            source_closed_departure_tick=job.get('source_closed_departure_tick'),
            **({'native_fill_observed':native_bowl_filled(name)}if soups else{}))

    def native_bowl_filled(name):
        if name not in soup_bowls:return False
        audit=bowl_visual.audit(name)
        return bool(audit['fill_fraction']==1. and audit.get('liquid_geometry_inside_visual_bowl')is True
            and audit.get('liquid_attached_transform_error_m',float('inf'))<1e-4)

    hidden_membership={}
    def pause_human_for_tool_return():
        if 'auto_human'not in natural_return_pause:natural_return_pause['auto_human']=workflow._auto_human
        workflow._auto_human=False

    def resume_human_after_tool_return():
        if 'auto_human'in natural_return_pause:workflow._auto_human=natural_return_pause.pop('auto_human')

    def finish_natural_tool_return(work,kind):
        if not work.return_complete or tool_grasp.is_grasped or work.release_audit is None:
            raise RuntimeError('Tool return needs actual release and completed native retract')
        tool_transition_records.append(dict(kind=kind,tick=tick,native_time_seconds=float(sim.get_world_time()),audit=work.audit()))
        work.restore();restore_transport_hand()
        resume_human_after_tool_return()

    def release_stir_pose(boundary,object_id=None):
        nonlocal stir_pose,stir_context
        if stir_pose is None:
            raise RuntimeError('Stir completion lacks an actual native ladle pose')
        gm=sim.agents_mgr[1].grasp_mgr
        record=dict(boundary=boundary,native_time_seconds=float(sim.get_world_time()),audit=stir_pose.audit())
        if interleaved:record.update(stir_context or {},object_id=object_id)
        stir_records.append(record)
        if natural_motion:
            if not stir_pose.work_active:raise RuntimeError('Natural stirring ended before actual qualified tool work')
            stir_pose.begin_return(float(sim.get_world_time()))
            stir_context['returning']=True
            pause_human_for_tool_return()
            return
        if not gm.is_grasped or gm.snap_idx!=ladle.object_id:
            raise RuntimeError('Human lost the actual stirring ladle')
        gm.desnap(force=True);stir_pose.restore();stir_pose=None;stir_context=None
        ladle.transformation=ladle_rest
        restore_transport_hand()

    def update_stir_pose():
        nonlocal stir_pose,stir_context
        if natural_motion and stir_pose is not None and stir_context.get('returning'):
            stir_pose.apply(float(sim.get_world_time()))
            if stir_pose.return_complete:
                finish_natural_tool_return(stir_pose,'stir')
                stir_pose=None;stir_context=None
            return
        per_add=interleaved and workflow.stirring_object is not None
        if not expanded or not(workflow.cooking or per_add):
            return
        if stir_pose is None:
            if 1 in jobs or any(e['actor']=='human'for e in pending_requests):
                return
            if pose is not None:
                raise RuntimeError('Human cannot chop/wash and stir at the same time')
            gm=sim.agents_mgr[1].grasp_mgr
            if gm.is_grasped:
                raise RuntimeError('Human must release the ingredient before grasping the ladle')
            select_tool_hand()
            before=float(sim.get_world_time())
            if grounded:
                if natural_motion:
                    from .dinner_work_motion_v9 import set_natural_stir_pose as set_immersed_ladle_stir_pose
                    from .dinner_tool_transition_v9 import set_tool_work_transition
                    stir_pose=set_tool_work_transition(env,ladle,lambda:set_immersed_ladle_stir_pose(env,pot,ladle,
                        float(sim.get_world_time()),gm,soup_object=pot_food.props[0][0],soup_radius=pot_food.radius,human_uid=1),
                        before,gm,ladle_rest)
                else:
                    from .dinner_stir_motion_v7 import set_immersed_ladle_stir_pose
                    stir_pose=set_immersed_ladle_stir_pose(env,pot,ladle,before,gm,
                        soup_object=pot_food.props[0][0],soup_radius=pot_food.radius,human_uid=1)
            elif interleaved:
                from .dinner_stir_motion_v6 import set_gripped_ladle_stir_pose
                stir_pose=set_gripped_ladle_stir_pose(env,pot,ladle,native_time_seconds=before,
                    human_uid=1,grasp_manager=gm)
            else:
                from .dinner_cooking_motion import set_ladle_stir_pose
                stir_pose=set_ladle_stir_pose(env,pot,ladle,native_time_seconds=before,human_uid=1)
            if float(sim.get_world_time())!=before:
                raise RuntimeError('Stir pose construction advanced native time')
            if not natural_motion:
                kwargs=dict(keep_T=stir_pose.keep_transform)if interleaved else{}
                gm.snap_to_obj(ladle.object_id,force=True,**kwargs)
                if not gm.is_grasped or gm.snap_idx!=ladle.object_id:
                    raise RuntimeError('Human failed to grasp the actual ladle')
                if interleaved:stir_pose.apply(before)
            stir_context=dict(stage='per_add'if per_add else'final_cook',
                object_id=workflow.stirring_object if per_add else None)
            if not natural_motion:
                record=dict(boundary='started',native_time_seconds=before,audit=stir_pose.audit())
                if interleaved:record.update(stir_context)
                stir_records.append(record)
        stir_pose.apply(float(sim.get_world_time()))
        if natural_motion and stir_pose.work_active and not stir_context.get('work_started_recorded'):
            record=dict(boundary='started',native_time_seconds=float(sim.get_world_time()),audit=stir_pose.audit())
            record.update(stir_context);stir_records.append(record);stir_context['work_started_recorded']=True

    invalid_wash_since={}
    def update_work_evidence():
        name=workflow.washing_object or workflow.chopping_object
        if name is not None:
            obj=objects[name];gm=sim.agents_mgr[1].grasp_mgr
            audit=pose.audit() if pose else {}
            errors=audit.get('hand_target_distances_m',[float('inf')])
            station='sink' if workflow.washing_object else 'chopping_board'
            position=np.asarray(obj.translation,dtype=float)
            target=last_placed[name]
            valid=bool(pose and max(errors)<.08 and np.linalg.norm(position-target)<.03)
            if natural_motion:
                valid=valid and audit.get('natural_arm_pose_valid')is True
                if workflow.washing_object:
                    valid=valid and audit.get('work_motion_valid')is True and pose.work_active
                    valid=valid and float(sim.get_world_time())-getattr(pose,'native_wash_start_time',float('inf'))>1e-7
            proof=dict(object_id=name,native_object_id=int(obj.object_id),actor='human',
                station=station,pose_valid=valid,at_station=actual[name]==station,
                human_holds=bool(gm.is_grasped and gm.snap_idx==obj.object_id),same_id_verified=True)
            if natural_motion and workflow.washing_object and pose is not None and pose.work_active:
                now=float(sim.get_world_time())
                if valid:invalid_wash_since.pop(name,None)
                else:
                    since=invalid_wash_since.setdefault(name,now)
                    if now-since>3.:
                        write('wash_work_failure_v9.json',dict(
                            scope='NATIVE_WASH_GEOMETRY_EXECUTION_ERROR_NOT_MODEL_TASK_FAILURE',
                            object_id=name,native_object_id=int(obj.object_id),tick=tick,
                            native_time_seconds=now,consecutive_invalid_seconds=now-since,
                            actual_food_position=position.tolist(),work_anchor=target.tolist(),
                            actual_food_transform_columns=[list(objects[name].transformation[c])for c in range(4)],
                            actual_world_aabb_size=list(objects[name].aabb.size()),
                            actual_food_anchor_distance_m=float(np.linalg.norm(position-target)),
                            human_base_position=list(sim.agents_mgr[1].articulated_agent.base_pos),
                            human_base_rotation=float(sim.agents_mgr[1].articulated_agent.base_rot),
                            ownership_proof=proof,audit=audit))
                        raise RuntimeError('Persistent invalid native washing geometry: '+name)
            if interleaved and workflow.chopping_object:
                knife_grasped=bool(gm.is_grasped and gm.snap_idx==knife.object_id and gm.ee_index==1)
                proof.update(tool_native_object_id=int(knife.object_id),food_released=not(gm.is_grasped and gm.snap_idx==obj.object_id),
                    food_supported=native_support(name,station),tool_grasp_verified=knife_grasped,human_holds_tool=knife_grasped,
                    pose_valid=valid and audit.get('chop_motion_valid')is True)
            workflow.observe_work(proof)
        per_add=interleaved and workflow.stirring_object is not None
        if workflow.cooking or per_add:
            cooking_evidence=dict(pot_id='meal_pot',native_object_id=int(pot.object_id),
                on_stove=bool(SimBasedPredicates.is_on_top(sim,[pot.handle],[stove['handle']]).is_satisfied),
                ingredients_retained=all(k in hidden_membership for k in (workflow.added if per_add else ingredients)))
            if expanded:
                audit=stir_pose.audit() if stir_pose is not None else {}
                cooking_evidence.update(human_at_stove=audit.get('human_at_stove')is True,
                    ladle_grasped=audit.get('ladle_grasped')is True,
                    ladle_in_pot=audit.get('bowl_inside_pot')is True,
                    stir_motion_valid=audit.get('stir_motion_valid')is True)
            if per_add:
                name=workflow.stirring_object
                cooking_evidence.update(object_id=name,native_object_id=int(objects[name].object_id),
                    pot_native_object_id=int(pot.object_id),same_id_verified=True)
                workflow.observe_stir(cooking_evidence)
            else:workflow.observe_cooking(cooking_evidence)

    def commit_ready_work():
        nonlocal pose
        ready=workflow.work_ready
        if not ready:return
        name=ready['object_id'];kind=ready['kind'];station=ready['station']
        obj=objects[name];gm=sim.agents_mgr[1].grasp_mgr
        knife_work=interleaved and kind=='chop'
        if natural_motion and kind=='wash':
            if pose is None:raise RuntimeError('Natural wash completion lacks its actual entry/return motion')
            if not pose.return_complete:
                if pose.work_active:
                    destination=place(obj,station,name,apply=False)
                    target=mn.Matrix4(obj.transformation);target.translation=mn.Vector3(destination)
                    pose.begin_return(float(sim.get_world_time()),target);pause_human_for_tool_return()
                return
            audit=pose.last_valid_work_audit
            supported=native_support(name,station);released=not gm.is_grasped
            if not audit or audit.get('work_motion_valid')is not True or not released or not supported or actual[name]!=station:
                raise RuntimeError('Natural wash completion lacks qualified work/current release/current support')
            from habitat.sims.habitat_simulator.object_state_machine import set_state_of_obj,get_state_of_obj
            set_state_of_obj(obj,'is_clean',True)
            transition=pose.audit();release=deepcopy(pose.release_audit)
            tool_transition_records.append(dict(kind='wash',tick=tick,native_time_seconds=float(sim.get_world_time()),audit=transition))
            pose.restore();pose=None;resume_human_after_tool_return()
            last_placed[name]=np.asarray(obj.translation,dtype=float).copy()
            workflow.finish_work(dict(object_id=name,native_object_id=int(obj.object_id),actor='human',kind=kind,
                station=station,pose_valid=max(audit['hand_target_distances_m'])<.08 and audit.get('natural_arm_pose_valid')is True,
                work_motion_verified=audit['work_motion_valid'],human_released=released,supported=supported,
                at_station=actual[name]==station,same_id_verified=True,native_clean_state=bool(get_state_of_obj(obj,'is_clean')),
                hands_free=released,last_qualified_work_audit=audit,actual_release=release))
            return
        if natural_motion and knife_work:
            if pose is None:raise RuntimeError('Natural chop completion lacks actual tool transition')
            if not pose.return_complete:
                if pose.work_active:
                    pose.begin_return(float(sim.get_world_time()));pause_human_for_tool_return()
                return
            audit=pose.last_valid_work_audit
            if not audit or audit.get('chop_motion_valid')is not True:
                raise RuntimeError('Natural chop has no actual positive qualified work observation')
            released=not gm.is_grasped
            supported=native_support(name,station)
            if not released or not supported or actual[name]!=station:
                raise RuntimeError('Natural chop completion lacks current release/support at the same station')
            transition=pose.audit()
            chop_motion_records.append(dict(boundary='finished',object_id=name,native_object_id=int(obj.object_id),
                native_time_seconds=float(sim.get_world_time()),food_released=True,food_supported=supported,
                audit=audit,audit_source='last_actual_qualified_work_before_animated_return',tool_return=transition))
            finish_natural_tool_return(pose,'chop');pose=None
            workflow.finish_work(dict(object_id=name,native_object_id=int(obj.object_id),actor='human',kind=kind,
                station=station,pose_valid=max(audit['hand_target_distances_m'])<.08,
                work_motion_verified=audit['chop_motion_valid'],human_released=released,supported=supported,
                at_station=actual[name]==station,same_id_verified=True,native_clean_state=True,
                tool_native_object_id=int(knife.object_id),food_released=True,food_supported=supported,
                tool_released=released,hands_free=released,last_qualified_work_audit=audit,
                actual_tool_release=transition['actual_release_audit']))
            return
        expected=knife.object_id if knife_work else obj.object_id
        if not pose or not gm.is_grasped or gm.snap_idx!=expected:
            raise RuntimeError('Timed work lacks the same held native prop')
        audit=pose.audit()
        if knife_work:
            chop_motion_records.append(dict(boundary='finished',object_id=name,native_object_id=int(obj.object_id),
                native_time_seconds=float(sim.get_world_time()),food_released=True,
                food_supported=native_support(name,station),audit=audit))
            gm.desnap(force=True)
        pose.restore();pose=None
        if gm.is_grasped:gm.desnap(force=True)
        if gm.is_grasped:raise RuntimeError('Human failed to release completed work')
        place(obj,station,name)
        if kind=='wash':
            from habitat.sims.habitat_simulator.object_state_machine import set_state_of_obj,get_state_of_obj
            set_state_of_obj(obj,'is_clean',True)
            clean=bool(get_state_of_obj(obj,'is_clean'))
        else:
            clean=True
            knife.transformation=knife_rest
        if knife_work:restore_transport_hand()
        proof=dict(object_id=name,native_object_id=int(obj.object_id),actor='human',kind=kind,
            station=station,pose_valid=max(audit['hand_target_distances_m'])<.08,
            work_motion_verified=True,human_released=not gm.is_grasped,
            supported=native_support(name,station),at_station=actual[name]==station,
            same_id_verified=True,native_clean_state=clean)
        if knife_work:proof.update(tool_native_object_id=int(knife.object_id),food_released=True,
            food_supported=native_support(name,station),tool_released=not gm.is_grasped,hands_free=not gm.is_grasped,
            work_motion_verified=audit.get('chop_motion_valid')is True)
        workflow.finish_work(proof)

    def portion_proof(name):
        audit=portion_pose.audit()if portion_pose is not None else{}
        human_at_station=audit.get('human_at_station')is True
        if natural_motion:
            point=np.asarray(sim.agents_mgr[1].articulated_agent.base_pos,dtype=float)
            human_at_station=all(np.linalg.norm((point-np.asarray(target))[[0,2]])<=1.5
                for target in(stations['pot'],np.asarray(objects[name].translation,dtype=float)))
        return dict(object_id=name,native_object_id=int(objects[name].object_id),same_id_verified=True,
            actor='human',station='serving_counter',pot_id='meal_pot',pot_native_object_id=int(pot.object_id),
            ladle_native_object_id=int(ladle.object_id),
            pot_on_stove=bool(SimBasedPredicates.is_on_top(sim,[pot.handle],[stove['handle']]).is_satisfied),
            ingredients_retained=all(k in hidden_membership for k in ingredients),
            bowl_supported=native_support(name,'serving_counter'),
            bowl_released=all(not sim.agents_mgr[u].grasp_mgr.is_grasped or sim.agents_mgr[u].grasp_mgr.snap_idx!=objects[name].object_id for u in(0,1)),
            human_at_station=bool(human_at_station),
            ladle_grasped=bool(tool_grasp.is_grasped and tool_grasp.snap_idx==ladle.object_id)if natural_motion else audit.get('ladle_grasped')is True,
            portion_motion_valid=audit.get('portion_motion_valid')is True)

    def update_portion_pose():
        nonlocal portion_pose,portion_approach_points
        if not soups or workflow.portioning_bowl is None:return
        name=workflow.portioning_bowl
        if portion_pose is None:
            if 1 in jobs or any(e['actor']=='human'for e in pending_requests):return
            if pose is not None or stir_pose is not None or tool_grasp.is_grasped:
                raise RuntimeError('Portioning requires the released cooking tool and an idle human')
            human=sim.agents_mgr[1].articulated_agent
            if portion_approach_points is None:
                path=habitat_sim.ShortestPath()
                path.requested_start=sim.pathfinder.snap_point(human.base_pos)
                path.requested_end=mn.Vector3(portion_stance(name))
                if not sim.pathfinder.find_path(path):raise RuntimeError('No native path to shared serving stance')
                portion_approach_points=[np.asarray(p,dtype=float)for p in path.points][1:]
                events.append(dict(type='native_portion_approach',object_id=name,tick=tick,
                    destination=list(path.requested_end),actor='human',private_reference_execution=True))
            previous=np.asarray(human.base_pos,dtype=float).copy();current=previous.copy()
            from .dinner_locomotion_v7 import bounded_heading,wrapped_angle
            while portion_approach_points and np.linalg.norm((portion_approach_points[0]-current)[[0,2]])<=.001:
                current=portion_approach_points.pop(0)
            if portion_approach_points:
                delta=portion_approach_points[0]-current;distance=float(np.linalg.norm(delta))
                desired=math.atan2(-float(delta[2]),float(delta[0]))
                human.base_rot=bounded_heading(float(human.base_rot),desired,dt,max_yaw_rate=math.pi/2)
                if abs(wrapped_angle(desired-float(human.base_rot)))<math.radians(12):
                    if distance<=.85*dt:current=portion_approach_points.pop(0)
                    else:current+=delta*(.85*dt/distance)
            human.base_pos=mn.Vector3(current);human.update()
            locomotion.step(1,previous,current,dt,carrying=False)
            if portion_approach_points:return
            locomotion.stop(1,carrying=False)
            if natural_motion:
                facing=(np.asarray(pot.translation,dtype=float)+np.asarray(objects[name].translation,dtype=float))*.5
                if not natural_portion:
                    if name not in portion_facing_plans:
                        from .dinner_portion_motion_v8 import plan_legacy_portion_facing
                        portion_facing_plans[name]=plan_legacy_portion_facing(env,pot,objects[name],soup_object=pot_food.props[0][0])
                        write('portion_facing_plans.json',portion_facing_plans)
                    facing=np.asarray(portion_facing_plans[name]['reach_facing_target_world'],dtype=float)
                now=float(sim.get_world_time())
                control=portion_facing_controls.setdefault(name,dict(held=False,start_native_time_seconds=now))
                if not face_transport_target(1,control,facing,
                        angular_tolerance=.025 if natural_portion else .001):
                    if now-control['start_native_time_seconds']>5.:
                        write('portion_facing_controls.json',portion_facing_controls)
                        raise RuntimeError('Native serving facing did not finish within five seconds')
                    return
                control.update(completed=True,completed_native_time_seconds=now)
                write('portion_facing_controls.json',portion_facing_controls)
            select_tool_hand()
            if natural_portion:
                from .dinner_work_motion_v9 import set_natural_portion_pose as set_ladle_portion_pose
            else:
                from .dinner_portion_motion_v8 import set_ladle_portion_pose
            now=float(sim.get_world_time())
            if natural_motion:
                from .dinner_tool_transition_v9 import set_tool_work_transition
                portion_pose=set_tool_work_transition(env,ladle,lambda:set_ladle_portion_pose(env,pot,ladle,objects[name],
                    float(sim.get_world_time()),tool_grasp,soup_object=pot_food.props[0][0],cycle_seconds=portion_cycle_seconds,cycles=2),
                    now,tool_grasp,ladle_rest)
            else:
                portion_pose=set_ladle_portion_pose(env,pot,ladle,objects[name],now,tool_grasp,
                    soup_object=pot_food.props[0][0],cycle_seconds=6.,cycles=2)
            if float(sim.get_world_time())!=now:raise RuntimeError('Portion pose construction advanced native time')
            if not natural_motion:
                tool_grasp.snap_to_obj(ladle.object_id,force=True,keep_T=portion_pose.keep_transform)
                portion_pose.apply(now)
                portion_records.append(dict(boundary='started',object_id=name,tick=tick,native_time_seconds=now,audit=portion_pose.audit()))
        portion_pose.apply(float(sim.get_world_time()))
        if natural_motion:
            if not portion_pose.work_active:return
            if not getattr(portion_pose,'native_portion_start_recorded',False):
                portion_records.append(dict(boundary='started',object_id=name,tick=tick,
                    native_time_seconds=float(sim.get_world_time()),audit=portion_pose.audit()))
                portion_pose.native_portion_start_recorded=True
        work_start=portion_pose.work.start_time if natural_motion else portion_pose.start_time
        audit=portion_pose.audit()
        if (not audit['portion_motion_valid']and audit['geometry_and_grasp_valid']and audit['dip_geometric']
                and audit['stage']=='dip'and audit['cycle_index']==0 and audit['right_hand_delta_m']==0
                and 0<float(sim.get_world_time())-work_start<=.25
                and not any(r['boundary']=='uncredited_initial_rest'and r['object_id']==name for r in portion_records)):
            portion_records.append(dict(boundary='uncredited_initial_rest',object_id=name,tick=tick,
                native_time_seconds=float(sim.get_world_time()),credited_work_seconds=0,audit=audit))
        if float(sim.get_world_time())-work_start>workflow.config.portion_seconds+.5 and not workflow.portion_ready:
            write('portion_failure.json',dict(object_id=name,actual_audit=audit,
                qualified_seconds=workflow.portion_elapsed_seconds,bowl_support=native_support(name,'serving_counter')))
            raise RuntimeError('Actual portion trajectory ended without the full qualified native duration')
        desired=min(2,int(audit['pour_count']))*.5
        current=bowl_visual.audit(name)['fill_fraction']
        if desired>current:
            if desired-current>.5:raise RuntimeError('A serving visual cannot skip a native observed scoop')
            bowl_visual.set_fill_fraction(name,desired)
            portion_records.append(dict(boundary='native_pour',object_id=name,tick=tick,
                native_time_seconds=float(sim.get_world_time()),audit=audit,bowl_visual=bowl_visual.audit(name)))
        if tick%5==0:portion_records.append(dict(boundary='working',object_id=name,tick=tick,
            native_time_seconds=float(sim.get_world_time()),audit=audit))

    def commit_ready_portion():
        nonlocal portion_pose,portion_approach_points
        if not soups or not workflow.portion_ready:return
        name=workflow.portioning_bowl
        if portion_pose is None:raise RuntimeError('Portion completion has no actual ladle motion')
        if natural_motion:
            if not portion_pose.return_complete:
                if portion_pose.work_active:
                    portion_pose.begin_return(float(sim.get_world_time()));pause_human_for_tool_return()
                return
            audit=portion_pose.last_valid_work_audit
            if not audit or audit.get('portion_motion_valid')is not True:
                raise RuntimeError('Natural portion lacks an actual positive qualified motion observation')
        else:audit=portion_pose.audit()
        proof=portion_proof(name)
        if int(audit['scoop_count'])<2 or int(audit['pour_count'])<2 or not native_bowl_filled(name):
            raise RuntimeError('Portion completion lacks two actual dips/pours and observed filled bowl')
        transition=portion_pose.audit()if natural_motion else None
        if natural_motion:finish_natural_tool_return(portion_pose,'portion')
        else:
            tool_grasp.desnap(force=True);portion_pose.restore()
        portion_pose=None
        portion_approach_points=None
        if not natural_motion:ladle.transformation=ladle_rest;restore_transport_hand()
        proof.update(at_station=proof['human_at_station'],portion_motion_verified=audit['portion_motion_valid'],
            native_fill_observed=native_bowl_filled(name),ladle_released=not tool_grasp.is_grasped,
            hands_free=not tool_grasp.is_grasped,native_dip_count=int(audit['scoop_count']),native_pour_count=int(audit['pour_count']))
        if natural_motion:proof.update(last_qualified_work_audit=audit,actual_tool_release=transition['actual_release_audit'])
        portion_records.append(dict(boundary='finished',object_id=name,tick=tick,
            native_time_seconds=float(sim.get_world_time()),audit=audit,proof=proof,bowl_visual=bowl_visual.audit(name),
            audit_source='last_actual_qualified_work_before_animated_return'if natural_motion else'current_work',tool_return=transition))
        workflow.finish_portion(proof)

    def ground_goal(target):
        # Approach the real site from valid navmesh points; no straight-line fallback.
        candidates=[]
        for radius in ((.30,.40,.55,.75,.95,1.15)if natural_motion else(.55,.75,.95,1.15)):
            for angle in np.linspace(0,2*math.pi,16,endpoint=False):
                p=sim.pathfinder.snap_point(mn.Vector3(float(target[0]+radius*math.cos(angle)),.18,float(target[2]+radius*math.sin(angle))))
                a=np.asarray(p,dtype=float)
                if np.isfinite(a).all() and np.linalg.norm(a[[0,2]]-np.asarray(target)[[0,2]])<1.6:
                    candidates.append((radius,a))
        if not candidates: raise RuntimeError('No navmesh approach '+str(target))
        return candidates

    def route(uid,target,max_distance=None,*,place_keep=None,place_object=None):
        agent=sim.agents_mgr[uid].articulated_agent
        start=sim.pathfinder.snap_point(agent.base_pos)
        best=None;reachable_candidates={}
        for radius,p in ground_goal(target):
            actual_distance=float(np.linalg.norm(p[[0,2]]-np.asarray(target)[[0,2]]))
            if max_distance is not None and actual_distance>max_distance:continue
            path=habitat_sim.ShortestPath();path.requested_start=start;path.requested_end=mn.Vector3(p)
            if sim.pathfinder.find_path(path):
                score=(abs(actual_distance-(.40 if natural_motion and uid==1 else .55)),float(path.geodesic_distance))
                if natural_motion and uid==1:
                    reachable_candidates[tuple(round(float(v),3)for v in p)]=(score,p,[np.asarray(x,dtype=float)for x in path.points])
                if best is None or score<best[0]:
                    best=(score,[np.asarray(x,dtype=float) for x in path.points])
        if best is None:raise RuntimeError('No path for actor '+str(uid))
        if natural_motion and uid==1:
            # A navmesh point near a counter can still leave a prop beyond the
            # native arm. Test a bounded set of real approach points as a skill
            # planning operation, then WALK the selected route. No object,
            # clock, workflow state or observed frame is advanced by planning.
            gm=sim.agents_mgr[1].grasp_mgr
            placing=place_keep is not None
            source_obj=place_object if placing else next((obj for obj in objects.values()if np.linalg.norm(np.asarray(obj.translation)-np.asarray(target))<.001),None)
            if placing and(not gm.is_grasped or source_obj is None or gm.snap_idx!=source_obj.object_id):
                raise RuntimeError('Destination reach planning requires actual same-ID held object')
            if gm.is_grasped and not placing:source_obj=None
            if source_obj is not None:
                from .dinner_human_transport_motion_v9 import _state,_apply_state,set_human_pickup_motion,_fit_existing_reach
                original=_state(agent);attempts=[];chosen=None;clock=float(sim.get_world_time())
                object_before=mn.Matrix4(source_obj.transformation)
                owner_before=(bool(gm.is_grasped),gm.snap_idx,int(gm.ee_index))
                keep_before=mn.Matrix4(gm._keep_T)if getattr(gm,'_kinematic_mode',False)and gm.is_grasped else None
                if placing:
                    from .workspace_pose import controller as reach_controller
                    from .dinner_locomotion_v7 import merge_lower_body,wrapped_angle
                    candidate_controller=reach_controller(env,1)
                try:
                    for score,point,path_points in sorted(reachable_candidates.values(),key=lambda x:x[0])[:12]:
                        _apply_state(agent,original)
                        delta=np.asarray(target)-np.asarray(point);agent.base_rot=math.atan2(-float(delta[2]),float(delta[0]))
                        # Match actual walking/facing: changing SDK yaw alone
                        # can shift the derived ground point with a mocap offset.
                        agent.base_pos=mn.Vector3(point);agent.update()
                        try:
                            if placing:
                                desired_yaw=math.atan2(-float(delta[2]),float(delta[0]))
                                # Same standing lower body/carry arms as arrival.
                                # Use a separate reach controller; never mutate
                                # locomotion history or the held object/GM.
                                stopped_ok=False
                                for facing_attempt in range(3):
                                    candidate_base=mn.Matrix4(agent.base_transformation)
                                    candidate_controller.reset(candidate_base);candidate_controller.calculate_stop_pose()
                                    candidate_joints=merge_lower_body(list(agent.sim_obj.joint_positions),list(candidate_controller.joint_pose),locomotion.human_lower)
                                    agent.set_joint_transform(candidate_joints,candidate_controller.obj_transform_offset,candidate_base);agent.update()
                                    if abs(wrapped_angle(desired_yaw-float(agent.base_rot)))<=.025:
                                        stopped_ok=True;break
                                    if facing_attempt<2:
                                        agent.base_rot=desired_yaw;agent.base_pos=mn.Vector3(point);agent.update()
                                if not stopped_ok:
                                    raise RuntimeError('Candidate stopped carry heading did not match actual placement facing')
                                candidate_root_error=float(np.linalg.norm(np.asarray(agent.base_pos)-point))
                                if candidate_root_error>.002:raise RuntimeError('Candidate stopped carry root differs from actual path endpoint')
                                # Predict the object rotation from this candidate
                                # EE and the actual calibrated native keep. Its
                                # off-centre grip rotates while the human walks.
                                candidate_grip=np.asarray(target)-np.asarray(agent.ee_transform(0).transform_vector(place_keep.translation))
                                _,receipt=_fit_existing_reach(env,agent,candidate_grip,human_uid=1,hand=0,base=_state(agent).base)
                                attempts.append(dict(stance=point.tolist(),fit=True,grip_target=list(candidate_grip),endpoint_error_m=receipt['canonical_endpoint_error_m'],path_endpoint_root_error_m=candidate_root_error))
                            else:
                                plan=set_human_pickup_motion(env,source_obj,clock,gm,human_uid=1,hand=0)
                                attempts.append(dict(stance=point.tolist(),fit=True,duration_seconds=plan.duration_seconds))
                            chosen=path_points;break
                        except RuntimeError as error:attempts.append(dict(stance=point.tolist(),fit=False,error=str(error)))
                finally:_apply_state(agent,original)
                restored=_state(agent)
                restoration_error=max(max(abs(restored.base[c][r]-original.base[c][r])for c in range(4)for r in range(4)),
                    max(abs(restored.offset[c][r]-original.offset[c][r])for c in range(4)for r in range(4)),
                    max(abs(a-b)for a,b in zip(restored.joints,original.joints)))
                clock_delta=float(sim.get_world_time())-clock
                object_error=max(abs(source_obj.transformation[c][r]-object_before[c][r])for c in range(4)for r in range(4))
                owner_unchanged=owner_before==(bool(gm.is_grasped),gm.snap_idx,int(gm.ee_index))
                keep_error=max(abs(gm._keep_T[c][r]-keep_before[c][r])for c in range(4)for r in range(4))if keep_before is not None else 0.
                if abs(clock_delta)>1e-7 or restoration_error>.002 or object_error>1e-7 or not owner_unchanged or keep_error>1e-7:
                    raise RuntimeError('Reachable-approach planning failed to restore its actual actor/object/clock')
                events.append(dict(type='native_human_reachable_approach_plan',tick=tick,native_time_seconds=clock,
                    target=list(target),object_native_id=int(source_obj.object_id),attempts=attempts,
                    purpose='place'if placing else'pickup',grip_target=attempts[-1].get('grip_target')if placing else list(target),
                    actual_native_clock_advanced=abs(clock_delta)>1e-7,actual_actor_moved_by_planning=restoration_error>.002,
                    actual_native_clock_delta=clock_delta,actual_pose_restoration_error=restoration_error,actual_object_transform_error=object_error,
                    actual_native_owner_unchanged=owner_unchanged,actual_native_keep_transform_error=keep_error,
                    temporary_unobserved_fk_candidate_poses=True))
                if chosen is None:raise RuntimeError('No bounded actual navmesh approach passed native human '+('place'if placing else'pickup')+' planning')
                return chosen[1:]
        return best[1][1:]

    def natural_human_transport(uid):
        return uid==1 and getattr(args,'human_motion_profile','legacy')=='natural_v9'

    def wash_handoff_target(name):
        if wash_approach is None:raise RuntimeError('Natural wash handoff has no qualified physical worksite')
        return np.asarray(wash_approach.materials[name].target_world,dtype=float).copy()

    def transport_destination_position(uid,event):
        if natural_human_transport(uid)and event['destination']=='sink'and event['object_id']in ingredients:
            return wash_handoff_target(event['object_id'])
        if event['transport_id']in dining_positions:
            return np.asarray(dining_positions[event['transport_id']],dtype=float).copy()
        return place(objects[event['object_id']],event['destination'],event['object_id'],apply=False)

    def dining_geometry(event,*,planning=False):
        """Current tabletop/payload/occupancy only; no actor role or future plan."""
        transform=dining_rec.get_global_transform(sim);bounds=dining_rec.bounds
        corners=[list(transform.transform_point(mn.Vector3(x,y,z)))for x in(bounds.min[0],bounds.max[0])
            for y in(bounds.min[1],bounds.max[1])for z in(bounds.min[2],bounds.max[2])]
        def offsets(obj):
            box=obj.collision_shape_aabb
            return [list(obj.transformation.transform_vector(mn.Vector3(x,y,z)))for x in(box.min[0],box.max[0])
                for y in(box.min[1],box.max[1])for z in(box.min[2],box.max[2])]
        def occupied_row(key,obj,point,reserved=False):
            shape=offsets(obj);padding=0.
            if reserved:
                from .dinner_table_placement_v9 import rotation_envelope_offsets
                shape=rotation_envelope_offsets(shape);padding=.025
            pts=np.asarray(shape)+np.asarray(point)
            return dict(key=key,bounds=[[float(pts[:,0].min())-padding,float(pts[:,2].min())-padding],
                                       [float(pts[:,0].max())+padding,float(pts[:,2].max())+padding]])
        occupied=[occupied_row(key,obj,obj.translation)for key,obj in objects.items()
            if key!=event['object_id']and actual.get(key)=='dining_table']
        for job in jobs.values():
            other=job['event']
            if other['destination']=='dining_table'and other['transport_id']!=event['transport_id']:
                occupied.append(occupied_row('reserved:'+other['transport_id'],objects[other['object_id']],
                    transport_destination_position(0 if other['actor']=='robot'else 1,other),reserved=True))
        payload=offsets(objects[event['object_id']])
        if planning:
            from .dinner_table_placement_v9 import rotation_envelope_offsets
            payload=rotation_envelope_offsets(payload)
        return corners,payload,occupied

    def verify_table_release(name,event):
        from .dinner_table_placement_v9 import table_candidates
        corners,payload,occupied=dining_geometry(event);point=list(objects[name].translation)
        valid=any(np.linalg.norm(np.asarray(row['position'])-np.asarray(point))<1e-7
            for row in table_candidates(corners,point,payload,occupied))
        if not valid:
            write('dining_placement_release_failure_v9.json',dict(object_id=name,actual_released_position=point,
                actual_table_world_corners=corners,actual_payload_world_offsets=payload,occupied=occupied,
                required_clearance_m=.012,object_pose_corrected=False))
            raise RuntimeError('Actual bowl release is outside the free tabletop footprint')
        receipt=dict(object_id=name,native_object_id=int(objects[name].object_id),
            actual_released_position=point,table_footprint_and_clearance_valid=True,occupied=occupied,
            semantic_task_or_actor_assignment_modified=False)
        dining_position_audits.append(dict(boundary='native_release',**receipt))
        write('dining_placement_audit_v9.json',dining_position_audits)
        return receipt

    def destination_route(uid,event):
        if(natural_motion and event['destination']=='dining_table'and event['object_id']in soup_bowls
                and event['transport_id']not in dining_positions):
            from .dinner_table_placement_v9 import table_candidates
            corners,payload,occupied=dining_geometry(event,planning=True)
            nominal=place(objects[event['object_id']],'dining_table',event['object_id'],apply=False)
            candidates=table_candidates(corners,list(nominal),payload,occupied,margin_m=.04)
            def rank(row):
                point=np.asarray(row['position']);snap=np.asarray(sim.pathfinder.snap_point(mn.Vector3(point[0],.18,point[2])))
                distance=float(np.linalg.norm((point-snap)[[0,2]]))if np.isfinite(snap).all()else float('inf')
                return distance,float(np.linalg.norm(point-nominal))
            attempts=[]
            for row in sorted(candidates,key=rank)[:12]:
                point=np.asarray(row['position'],dtype=float)
                try:
                    if natural_human_transport(uid):
                        obj=objects[event['object_id']];agent=sim.agents_mgr[uid].articulated_agent
                        keep=agent.ee_transform(0).inverted()@obj.transformation
                        path=route(uid,point,place_keep=keep,place_object=obj)
                    else:path=route(uid,point)
                except RuntimeError as error:
                    if not str(error).startswith(('No bounded actual navmesh approach','No path for actor')):raise
                    attempts.append(dict(position=point.tolist(),accepted=False,error=str(error)[:300]));continue
                dining_positions[event['transport_id']]=point.tolist()
                attempts.append(dict(position=point.tolist(),accepted=True))
                dining_position_audits.append(dict(boundary='reserved',transport_id=event['transport_id'],actor=event['actor'],
                    object_id=event['object_id'],nominal_position=nominal.tolist(),selected_position=point.tolist(),
                    footprint_bounds=row['footprint_bounds'],occupied=occupied,candidate_count=len(candidates),attempts=attempts,
                    table_world_corners=corners,planning_payload_rotation_envelope=payload,
                    planning_clearance_m=.04,actual_release_clearance_m=.012,reserved_translation_padding_m=.025))
                write('dining_placement_audit_v9.json',dining_position_audits)
                return path
            write('dining_placement_failure_v9.json',dict(object_id=event['object_id'],candidate_count=len(candidates),
                nominal_position=nominal.tolist(),occupied=occupied,attempts=attempts,table_world_corners=corners,
                planning_payload_rotation_envelope=payload,planning_clearance_m=.04))
            raise RuntimeError('No bounded free tabletop position passed native placement approach')
        if not natural_human_transport(uid):
            target=transport_destination_position(uid,event)if event['transport_id']in dining_positions else stations[event['destination']]
            return route(uid,target)
        obj=objects[event['object_id']];agent=sim.agents_mgr[uid].articulated_agent
        position=transport_destination_position(uid,event)
        if event['destination']=='sink'and event['object_id']in ingredients:
            spec=wash_approach.materials[event['object_id']];gm=sim.agents_mgr[uid].grasp_mgr
            if not gm.is_grasped or gm.snap_idx!=obj.object_id:raise RuntimeError('Qualified wash navigation requires actual same-ID native grasp')
            target=mn.Vector3(spec.stance_world);snapped=np.asarray(sim.pathfinder.snap_point(target),dtype=float)
            if not np.isfinite(snapped).all()or np.linalg.norm(snapped-np.asarray(spec.stance_world))>.002:
                raise RuntimeError('Qualified wash stance no longer matches the current navmesh')
            path=habitat_sim.ShortestPath();path.requested_start=sim.pathfinder.snap_point(agent.base_pos);path.requested_end=target
            if not sim.pathfinder.find_path(path):raise RuntimeError('No native path to the qualified wash stance')
            log('native_qualified_wash_route',object_id=event['object_id'],native_time_seconds=float(sim.get_world_time()),
                physical_stance=list(spec.stance_world),wash_target=position.tolist(),recorded_yaw=spec.yaw_radians,
                actual_walk_required=True,object_or_actor_teleported=False)
            return [np.asarray(point,dtype=float)for point in path.points][1:]
        # The actual grasp may be off centre. Preserve that measured local
        # point rather than navigating to the station centre and overreaching.
        keep=agent.ee_transform(0).inverted()@obj.transformation
        return route(uid,position,place_keep=keep,place_object=obj)

    def update_transport_hold(uid,job):
        agent=sim.agents_mgr[uid].articulated_agent;obj=objects[job['event']['object_id']]
        if natural_human_transport(uid):
            gm=sim.agents_mgr[uid].grasp_mgr
            if not gm.is_grasped or gm.snap_idx!=obj.object_id:raise RuntimeError('Natural human transport lost same-ID native grasp')
            keep=job.get('native_keep_transform')
            if keep is None:raise RuntimeError('Natural human transport has no calibrated actual native grip')
            if getattr(gm,'_kinematic_mode',False)is True:
                if not hasattr(gm,'_keep_T'):raise RuntimeError('Unsupported actual native kinematic grasp layout')
                gm._keep_T=keep
            gm.update_object_to_grasp()
        else:
            obj.translation=agent.ee_transform().translation
            obj.rotation=job['carry_rotation']

    def face_transport_target(uid,job,target,angular_tolerance=.025):
        from .dinner_locomotion_v7 import bounded_heading,wrapped_angle,_assert_path_root
        agent=sim.agents_mgr[uid].articulated_agent
        before=np.asarray(agent.base_pos,dtype=float).copy();delta=np.asarray(target,dtype=float)-before
        desired=math.atan2(-float(delta[2]),float(delta[0]))
        commanded_yaw=bounded_heading(float(agent.base_rot),desired,dt,max_yaw_rate=math.pi/2)
        agent.base_rot=commanded_yaw
        after_yaw=np.asarray(agent.base_pos,dtype=float).copy()
        # SDK yaw changes the composite body transform. Reapply the same
        # authoritative ground point, as the walking advance path already does.
        agent.base_pos=mn.Vector3(before);agent.update()
        anchored=np.asarray(agent.base_pos,dtype=float).copy()
        if np.linalg.norm(after_yaw-before)>1e-6:
            log('native_heading_ground_anchor',actor_uid=uid,native_time_seconds=float(sim.get_world_time()),
                authoritative_world=before.tolist(),after_yaw_before_anchor_world=after_yaw.tolist(),
                after_anchor_world=anchored.tolist(),raw_yaw_ground_displacement_m=float(np.linalg.norm(after_yaw-before)),
                final_ground_error_m=float(np.linalg.norm(anchored-before)))
        _assert_path_root(uid,before,anchored)
        if grounded:locomotion.step(uid,before,before,dt,carrying=job['held'])
        if job['held']:update_transport_hold(uid,job)
        job['last_face_control']=dict(native_time_seconds=float(sim.get_world_time()),
            desired_yaw=desired,commanded_yaw=commanded_yaw,actual_yaw=float(agent.base_rot),
            actual_error_radians=wrapped_angle(desired-float(agent.base_rot)),tolerance_radians=angular_tolerance)
        # Gait offset affects the SDK's composite yaw getter. Decide whether
        # the command arrived first, then verify its stopped-pose heading.
        if abs(wrapped_angle(desired-commanded_yaw))>angular_tolerance:return False
        if grounded:locomotion.stop(uid,carrying=job['held'])
        if job['held']:update_transport_hold(uid,job)
        job['last_face_control'].update(actual_yaw=float(agent.base_rot),
            actual_error_radians=wrapped_angle(desired-float(agent.base_rot)))
        return abs(wrapped_angle(desired-float(agent.base_rot)))<=angular_tolerance

    def carry_after_native_pickup(uid,job):
        if 'container' in job:
            log('source_container_open_at_pick',actor_uid=uid,object_id=job['event']['object_id'],
                container=job['container'],audit=containers[job['container']].audit())
            job['phase']='pick_hold';job['phase_elapsed']=0.0
        else:
            job['phase']='carry';job['points']=destination_route(uid,job['event'])

    def begin_upright_carry(uid,job):
        from .dinner_carry_recovery_v9 import set_upright_carry_recovery
        obj=objects[job['event']['object_id']]
        motion=set_upright_carry_recovery(env,obj,float(sim.get_world_time()),
            sim.agents_mgr[uid].grasp_mgr,human_uid=uid,hand=0)
        motion.apply(float(sim.get_world_time()))
        job.update(phase='human_stand_motion',human_carry_recovery=motion)
        log('human_native_carry_recovery_started',object_id=job['event']['object_id'],audit=motion.audit())

    def start_native(event):
        nonlocal pose
        verify_v10_cleanup_source(event)
        uid=0 if event['actor']=='robot' else 1
        if uid in jobs:raise RuntimeError('Actor busy')
        obj=objects[event['object_id']]
        grasp=sim.agents_mgr[uid].grasp_mgr
        keep_work_arms=bool(natural_human_transport(uid)and grasp.is_grasped and grasp.snap_idx==obj.object_id)
        if uid==1 and pose:
            if not keep_work_arms:pose.restore()
            pose=None
        if grounded and locomotion is not None:locomotion.stop(uid,carrying=keep_work_arms)
        if grasp.is_grasped and grasp.snap_idx!=obj.object_id:raise RuntimeError('Actor already holds another object')
        if uid==1 and grasp.is_grasped and grasp.snap_idx==obj.object_id:
            jobs[uid]=dict(event=event,phase='carry',held=True,
                carry_rotation=mn.Quaternion(obj.rotation.vector,obj.rotation.scalar))
            if natural_human_transport(uid):
                jobs[uid]['native_keep_transform']=sim.agents_mgr[uid].articulated_agent.ee_transform(0).inverted()@obj.transformation
                begin_upright_carry(uid,jobs[uid])
            else:jobs[uid]['points']=destination_route(uid,event)
        else:
            jobs[uid]=dict(event=event,phase='approach',points=route(uid,obj.translation),held=False)

    def log(kind,**data):
        events.append(dict(type=kind,tick=tick,**data))

    def pickup(uid,job):
        name=job['event']['object_id'];obj=objects[name]
        verify_v10_cleanup_source(job['event'])
        if name=='meal_pot':
            if soups:raise RuntimeError('V8 pot stays on the stove; transport filled bowls instead')
            permitted=workflow.meal_ready and(uid==0 or grounded and uid==1 and job['event']['destination']=='serving_counter')
            if not permitted:raise RuntimeError('Cooked pot transport requires the correct actor and handoff stage')
        if actual[name] in ('fridge','storage'):
            rec,relative=storage_bindings[name]
            obj.transformation=rec.get_global_transform(sim)@relative
        grasp=sim.agents_mgr[uid].grasp_mgr
        if grasp.is_grasped:raise RuntimeError('Pickup requires an empty gripper')
        job['carry_rotation']=mn.Quaternion(obj.rotation.vector,obj.rotation.scalar)
        if natural_human_transport(uid):
            job['phase']='human_face_pick';job['human_pick_target']=np.asarray(obj.translation,dtype=float).copy()
            return
        grasp.snap_to_obj(obj.object_id,force=True)
        if not grasp.is_grasped or grasp.snap_idx!=obj.object_id:raise RuntimeError('Native grasp failed')
        workflow.ack_grasp(name,job['event']['actor'],dict(object_id=name,actor=job['event']['actor'],native_object_id=int(obj.object_id),grasp_verified=True,same_id_verified=True,
            source_container_open_at_pick=not containers[job['container']].is_closed() if 'container' in job else True))
        actual[job['event']['object_id']]='held_'+str(uid);job['held']=True
        log('native_grasp',actor_uid=uid,object_id=job['event']['object_id'],native_id=int(obj.object_id))
        if 'container' in job:
            motion=containers[job['container']]
            log('source_container_open_at_pick',actor_uid=uid,object_id=job['event']['object_id'],container=job['container'],audit=motion.audit())
            job['phase']='pick_hold';job['phase_elapsed']=0.0
        else:
            job['phase']='carry';job['points']=destination_route(uid,job['event'])

    def advance(uid,job):
        agent=sim.agents_mgr[uid].articulated_agent
        obj=objects[job['event']['object_id']]
        current_grasp=sim.agents_mgr[uid].grasp_mgr
        if job['held'] and (not current_grasp.is_grasped or current_grasp.snap_idx!=obj.object_id):
            raise RuntimeError('Native same-ID ownership was lost during transport')
        if natural_human_transport(uid)and job['phase']=='human_face_pick':
            if not face_transport_target(uid,job,job['human_pick_target']):return False
            from .dinner_human_transport_motion_v9 import set_human_pickup_motion
            try:
                motion=set_human_pickup_motion(env,obj,float(sim.get_world_time()),current_grasp,
                    human_uid=uid,hand=0,grip_world=list(obj.translation))
            except RuntimeError as error:
                # Opening an actual door-mounted shelf may change the source
                # point. Re-approach its CURRENT position with the same native
                # reach checks; do not teleport or weaken the grasp guard.
                if job.get('source_reapproaches',0)>=2:raise
                job['source_reapproaches']=job.get('source_reapproaches',0)+1
                log('native_human_source_reapproach',object_id=job['event']['object_id'],reason=str(error),attempt=job['source_reapproaches'])
                job.update(phase='approach',points=route(uid,obj.translation))
                return False
            motion.apply(float(sim.get_world_time()));job.update(phase='human_pick_motion',human_transport_motion=motion)
            log('human_native_pick_motion_started',object_id=job['event']['object_id'],audit=motion.audit())
            return False
        if natural_human_transport(uid)and job['phase']=='human_pick_motion':
            motion=job['human_transport_motion'];motion.apply(float(sim.get_world_time()))
            if job['held']:update_transport_hold(uid,job)
            audit=motion.audit()
            if audit['ready_to_grasp']:
                verify_v10_cleanup_source(job['event'])
                original=mn.Matrix4(obj.transformation)
                current_grasp.snap_to_obj(obj.object_id,force=True,keep_T=motion.keep_transform)
                force_position=list(obj.translation);job['native_keep_transform']=motion.keep_transform;job['held']=True
                update_transport_hold(uid,job);motion.acknowledge_grasp()
                workflow.ack_grasp(job['event']['object_id'],job['event']['actor'],dict(
                    object_id=job['event']['object_id'],actor=job['event']['actor'],native_object_id=int(obj.object_id),
                    grasp_verified=True,same_id_verified=True,human_native_motion=motion.audit(),
                    source_container_open_at_pick=not containers[job['container']].is_closed()if'container'in job else True))
                actual[job['event']['object_id']]='held_'+str(uid)
                log('native_grasp',actor_uid=uid,object_id=job['event']['object_id'],native_id=int(obj.object_id),
                    human_native_motion=motion.audit(),force_snap_intermediate_position=force_position,
                    net_native_object_displacement_m=float(np.linalg.norm(np.asarray(obj.translation)-np.asarray(original.translation))))
            if motion.audit()['completed']:
                log('human_native_pick_motion_finished',object_id=job['event']['object_id'],audit=motion.audit())
                del job['human_transport_motion'];begin_upright_carry(uid,job)
            return False
        if natural_human_transport(uid)and job['phase']=='human_stand_motion':
            motion=job['human_carry_recovery'];motion.apply(float(sim.get_world_time()))
            update_transport_hold(uid,job)
            audit=motion.audit()
            if audit['completed']:
                log('human_native_carry_recovery_finished',object_id=job['event']['object_id'],audit=audit)
                del job['human_carry_recovery'];carry_after_native_pickup(uid,job)
            return False
        if natural_human_transport(uid)and job['phase']=='human_face_place':
            now=float(sim.get_world_time());face_start=job.setdefault('human_place_face_start',now)
            if not face_transport_target(uid,job,job.get('human_place_facing_target',job['human_place_position']),
                angular_tolerance=job.get('human_place_angular_tolerance',.025)):
                if now-face_start>5.:
                    write('human_place_facing_failure_v9.json',dict(object_id=job['event']['object_id'],
                        tick=tick,native_time_seconds=now,elapsed_seconds=now-face_start,
                        actual_base_position=list(agent.base_pos),last_control=job.get('last_face_control')))
                    raise RuntimeError('Native human placement facing did not finish within five seconds')
                return False
            if job['event']['destination']=='sink'and job['event']['object_id']in ingredients:
                spec=wash_approach.materials[job['event']['object_id']]
                if np.linalg.norm(np.asarray(agent.base_pos)-np.asarray(spec.stance_world))>.002:
                    raise RuntimeError('Placement facing moved the qualified wash stance')
            from .dinner_human_transport_motion_v9 import set_human_place_motion
            local_grip=obj.transformation.inverted().transform_point(agent.ee_transform(0).translation)
            desired=mn.Matrix4.from_(obj.rotation.to_matrix(),mn.Vector3(job['human_place_position']))
            target=desired.transform_point(local_grip)
            motion=set_human_place_motion(env,obj,list(target),float(sim.get_world_time()),current_grasp,human_uid=uid,hand=0)
            motion.apply(float(sim.get_world_time()));job.update(phase='human_place_motion',human_transport_motion=motion)
            update_transport_hold(uid,job)
            log('human_native_place_motion_started',object_id=job['event']['object_id'],audit=motion.audit(),
                actual_face_control=job.get('last_face_control'))
            return False
        if natural_human_transport(uid)and job['phase']=='human_place_motion':
            motion=job['human_transport_motion'];motion.apply(float(sim.get_world_time()))
            if job['held']:update_transport_hold(uid,job)
            audit=motion.audit();name=job['event']['object_id'];destination=job['event']['destination']
            if audit['ready_to_release']:
                p=np.asarray(obj.translation,dtype=float).copy()
                if float(np.linalg.norm(p-job['human_place_position']))>.08:
                    raise RuntimeError('Natural human lower did not reach actual destination object pose')
                if name in ingredients and destination in('sink','chopping_board'):
                    # This is a work handoff with retained native ownership,
                    # not a fabricated release or helper release ACK.
                    actual[name]=destination;last_placed[name]=p.copy()
                    log('native_work_arrival',actor_uid=uid,object_id=name,destination=destination,
                        held_id=int(current_grasp.snap_idx),position=p.tolist(),human_native_motion=audit)
                    workflow.finish_transport(job['event']['transport_id'],actual_location=destination,
                        native_evidence=transport_evidence(uid,job,destination,human_holds=True))
                    return True
                current_grasp.desnap(force=True)
                if current_grasp.is_grasped:raise RuntimeError('Natural human release did not empty the actual hand')
                if destination!='pot'and not native_support(name,destination):
                    raise RuntimeError('Natural human release lacks actual native destination support')
                if natural_motion and destination=='dining_table'and name in soup_bowls:
                    verify_table_release(name,job['event'])
                motion.acknowledge_release();job['held']=False;last_placed[name]=p.copy()
                if soups and name in soup_bowls:bowl_visual.update(name)
                if destination=='pot'and name in ingredients:
                    hidden_membership[name]=dict(native_id=int(obj.object_id),pot_native_id=int(pot.object_id),
                        actual_release_at_pot=True,position_before_hiding=p.tolist())
                    hidden.append(hide_ingredient(env,obj.handle));pot_food.set_filled(True,hot=False)
                actual[name]=destination
                log('native_release',actor_uid=uid,object_id=name,native_id=int(obj.object_id),
                    destination=destination,position=p.tolist(),human_native_motion=motion.audit())
            if motion.audit()['completed']:
                proof=transport_evidence(uid,job,destination,human_holds=False)
                log('human_native_place_motion_finished',object_id=name,audit=motion.audit())
                workflow.finish_transport(job['event']['transport_id'],actual_location=destination,native_evidence=proof)
                return True
            return False
        if job['phase']=='waiting_for_container':
            source=job['event']['source']
            if source in container_owners:return False
            container_owners[source]=uid
            job['container']=source;job['phase']='opening';containers[source].begin(True)
            log('container_open_started',actor_uid=uid,container=source,object_id=job['event']['object_id'])
            return False
        if job['phase'] in ('open_hold','pick_hold'):
            if job['held']:update_transport_hold(uid,job)
            job['phase_elapsed']+=dt
            if job['phase_elapsed'] < (.4 if job['phase']=='open_hold' else .3):return False
            if job['phase']=='open_hold':pickup(uid,job)
            else:
                containers[job['container']].begin(False);job['phase']='closing'
                log('container_close_started',actor_uid=uid,container=job['container'])
            return False
        if job['phase'] in ('opening','closing'):
            motion=containers[job['container']]
            if job['held']:update_transport_hold(uid,job)
            if not motion.advance(dt):return False
            if job['phase']=='opening':
                log('container_open_finished',actor_uid=uid,container=job['container'],audit=motion.audit())
                job['phase']='open_hold';job['phase_elapsed']=0.0
            else:
                if not motion.is_closed():raise RuntimeError('Source container must be closed before carrying')
                if interleaved:
                    job['source_closed_at_departure']=True;job['source_closed_departure_tick']=tick
                log('container_close_finished',actor_uid=uid,container=job['container'],audit=motion.audit())
                if container_owners.pop(job['container'])!=uid:raise RuntimeError('Container ownership mismatch')
                job['phase']='carry'
                job['points']=destination_route(uid,job['event'])
            return False
        points=job['points'];budget=1.35*dt
        previous=np.asarray(agent.base_pos,dtype=float).copy()
        p=previous.copy()
        if grounded:
            from .dinner_locomotion_v7 import bounded_heading,wrapped_angle
            while points and np.linalg.norm(points[0][[0,2]]-p[[0,2]])<=.001:
                p=points.pop(0)
            if points:
                delta=points[0]-p
                if np.linalg.norm(delta[[0,2]])>.001:
                    desired=math.atan2(-float(delta[2]),float(delta[0]))
                    agent.base_rot=bounded_heading(float(agent.base_rot),desired,dt,max_yaw_rate=math.pi/2)
                    budget=(.85 if uid==1 else 1.)*dt if abs(wrapped_angle(desired-float(agent.base_rot)))<math.radians(12)else 0.
                    distance=float(np.linalg.norm(delta))
                    if distance<=budget:p=points.pop(0)
                    elif budget>0:p=p+delta*(budget/distance)
        while not grounded and points and budget>0:
            delta=points[0]-p;distance=float(np.linalg.norm(delta))
            if distance<=budget:
                p=points.pop(0);budget-=distance
            else:
                p=p+delta*(budget/distance);budget=0
            if np.linalg.norm(delta[[0,2]])>.001:
                agent.base_rot=math.atan2(-float(delta[2]),float(delta[0]))
        agent.base_pos=mn.Vector3(p);agent.update()
        if grounded:
            locomotion.step(uid,previous,p,dt,carrying=job['held'])
            if tick%10==0:locomotion_records.append(dict(tick=tick,actor_uid=uid,
                native_time_seconds=float(sim.get_world_time()),audit=locomotion.audit(uid)))
        if job['held']:
            update_transport_hold(uid,job)
        if points:return False
        if grounded:locomotion.stop(uid,carrying=job['held'])
        grasp=sim.agents_mgr[uid].grasp_mgr
        if job['phase']=='approach':
            source=job['event']['source']
            if source in containers and 'container'not in job:
                job['phase']='waiting_for_container'
            else:pickup(uid,job)
            return False
        name=job['event']['object_id'];destination=job['event']['destination']
        if natural_human_transport(uid):
            job['human_place_position']=transport_destination_position(uid,job['event'])
            if destination=='sink'and name in ingredients:
                spec=wash_approach.materials[name]
                error=float(np.linalg.norm(np.asarray(agent.base_pos)-np.asarray(spec.stance_world)))
                if error>.002:raise RuntimeError('Human did not actually walk to the qualified wash stance')
                job['human_place_facing_target']=np.asarray(agent.base_pos,dtype=float).copy()+np.asarray([math.cos(spec.yaw_radians),0.,-math.sin(spec.yaw_radians)])
                # One milliradian is at most1mm at the1m facing reference,
                # below the existing2mm root and12mm palm attachment gates.
                # Repeated float32 SDK stop/reapply must not spin forever.
                job['human_place_angular_tolerance']=.001
            job['phase']='human_face_place'
            return False
        if uid==1 and name in ingredients and destination in ('sink','chopping_board'):
            # Keep native ownership for two-hand washing / left-hand chopping.
            p=place(obj,destination,name)
            log('native_work_arrival',actor_uid=uid,object_id=name,destination=destination,held_id=int(grasp.snap_idx),position=p.tolist())
            actual[name]=destination
            workflow.finish_transport(job['event']['transport_id'],actual_location=destination,native_evidence=transport_evidence(uid,job,destination,human_holds=True))
            return True
        grasp.desnap(force=True)
        if grasp.is_grasped:raise RuntimeError('Native release failed')
        if job['event']['transport_id']in dining_positions:
            p=transport_destination_position(uid,job['event']);obj.translation=mn.Vector3(p);last_placed[name]=p.copy()
        else:p=place(obj,destination,name)
        if natural_motion and destination=='dining_table'and name in soup_bowls:
            if not native_support(name,destination):raise RuntimeError('Bowl placement lacks actual native table support')
            verify_table_release(name,job['event'])
        if soups and name in soup_bowls:bowl_visual.update(name)
        if destination=='pot' and name in ingredients:
            hidden_membership[name]=dict(native_id=int(obj.object_id),pot_native_id=int(pot.object_id),
                actual_release_at_pot=True,position_before_hiding=p.tolist())
            hidden.append(hide_ingredient(env,obj.handle))
            pot_food.set_filled(True,hot=False)
        actual[name]=destination
        events.append(dict(type='native_release',actor_uid=uid,object_id=name,native_id=int(obj.object_id),destination=destination,position=p.tolist(),tick=tick))
        proof=transport_evidence(uid,job,destination,human_holds=False)
        if grounded and name=='meal_pot'and destination=='serving_counter':
            handoff_records.append(dict(tick=tick,native_time_seconds=float(sim.get_world_time()),
                actor_uid=uid,proof=dict(proof),position=list(obj.translation)))
        if decision_mode and uid==0:
            dispatcher.finish_transport(job['event']['transport_id'],tick=tick,
                actual_location=destination,native_evidence=proof)
        else:
            workflow.finish_transport(job['event']['transport_id'],actual_location=destination,native_evidence=proof)
        return True

    from .dinner_visualization import DinnerRecorder
    if grounded:
        from .dinner_locomotion_v7 import NativeDinnerLocomotion
        locomotion=NativeDinnerLocomotion(env)
    public_stations={key:list(stations[source]) for key,source in (
        ('fridge','fridge'),('input_counter','input_counter'),('sink','sink'),
        ('chopping_board','chopping_board'),('stove','pot'),('cupboard','storage'),('dining_table','dining_table'))}
    public_camera_geometry=None
    use_fixed_bird=getattr(args,'bird_camera','original') == 'fixed_public_v1'
    use_stove_closeup=getattr(args,'stove_closeup_qa',False)
    if use_fixed_bird or use_stove_closeup:
        # One actual native dining support, with all eight transformed bounds
        # corners. Contents points use the public asset plane at setup, never a
        # workflow readiness/progress flag or future human action.
        transform=dining_rec.get_global_transform(sim)
        lower,upper=dining_rec.bounds.min,dining_rec.bounds.max
        corners=[list(transform.transform_point(mn.Vector3(x,y,z)))
                 for x in (lower[0],upper[0]) for y in (lower[1],upper[1]) for z in (lower[2],upper[2])]
        plane=[(0.,float(pot_food.surface_y),0.)]+[
            (.075*math.cos(i*math.pi/4),float(pot_food.surface_y),.075*math.sin(i*math.pi/4))
            for i in range(8)]
        public_camera_geometry=dict(station_anchors=public_stations,
            dining_receptacles=[dict(id=dining_rec.unique_name,world_corners=corners)],
            pot_contents_points=[list(pot.transformation.transform_point(mn.Vector3(point))) for point in plane],
            pot_native_id=int(pot.object_id))
    work_detail=None
    if interleaved:
        from .dinner_work_detail_camera_v6 import WorkDetailRecorder
        work_detail=WorkDetailRecorder(sim,out/'work_detail',
            dict(chopping_board=stations['chopping_board'],stove=stations['pot'],input_counter=stations['input_counter']),
            dict(knife=int(knife.object_id),pot=int(pot.object_id),ladle=int(ladle.object_id)))
    visual_observation=None
    if grounded:
        from .dinner_visual_observation_v7 import FixedKitchenObservation
        visual_observation=FixedKitchenObservation(sim,out/'visual_observation',
            dict(stove=stations['pot'],serving_counter=stations['serving_counter'],
                input_counter=stations['input_counter'],sink=stations['sink']),initial_pot_native_id=int(pot.object_id))
    recorder= DinnerRecorder(sim, objects, jobs, workflow, out, args.repo,
        ingredients=ingredients, settings=settings, containers=containers,
        robot_controller=robot_controller,scenario_id='dinner_preparation_'+scenario_version,
        stir_pose_active=lambda:stir_pose is not None,
        work_detail=work_detail,
        visual_observation=visual_observation,
        public_static_stations=public_stations,
        fixed_bird_geometry=public_camera_geometry if use_fixed_bird else None,
        stove_closeup_geometry=public_camera_geometry if use_stove_closeup else None)
    def frame(final_hold=False,record=False):
        return recorder.capture(tick=tick, final_hold=final_hold,record=record)

    def record_human_activity():
        if not interleaved:return
        name=workflow.washing_object or workflow.chopping_object
        if 1 in jobs:
            job=jobs[1];key=(job['phase'],job['event']['object_id'],job['event']['destination'])
        elif workflow.washing_object:key=('wash',name,'sink')
        elif workflow.chopping_object:key=('chop',name,'chopping_board')
        elif stir_pose is not None:key=('stir',stir_context['object_id'],stir_context['stage'])
        elif soups and workflow.portioning_bowl is not None:key=('portion',workflow.portioning_bowl,'serving_counter')
        elif workflow.stirring_object is not None or workflow.cooking:key=('tool_setup',workflow.stirring_object,'pot')
        else:
            feasible=workflow.enabled_human_actions()
            key=('idle_with_feasible_work'if feasible else'idle_no_available_work',None,None)
        if not human_activity_records or tuple(human_activity_records[-1]['activity'])!=key:
            human_activity_records.append(dict(tick=tick,native_time_seconds=float(sim.get_world_time()),activity=list(key)))

    try:
        last_frame=frame(record=not args.setup_only);last_frame.save(out/'initial.png')
        if getattr(args,'dining_placement_qa',False):
            from .dinner_table_placement_probe_v9 import run_table_placement_probe
            result=run_table_placement_probe(env,out,objects=objects,stations=stations,place=place,actual=actual,
                destination_route=destination_route,transport_destination_position=transport_destination_position,
                native_support=native_support,frame=lambda:frame(record=False),table_release_check=verify_table_release,
                max_native_seconds=args.seconds)
            write('result.json',result)
            return
        if getattr(args,'natural_portion_calibration',False):
            from .dinner_portion_calibration_v9 import calibrate_natural_portion
            result=calibrate_natural_portion(env,out,objects=objects,pot_food=pot_food,ladle=ladle,gm=tool_grasp,
                select_tool_hand=select_tool_hand,restore_transport_hand=restore_transport_hand,
                candidate_provider=portion_stance_candidates,soup_bowls=list(soup_bowls),max_native_seconds=args.seconds)
            write('result.json',result)
            return
        if getattr(args,'motion_showcase',False):
            from .dinner_motion_showcase_v9 import run_motion_showcase
            result=run_motion_showcase(env,out,objects=objects,stations=stations,cutting=cutting,pot_food=pot_food,
                ladle=ladle,select_tool_hand=select_tool_hand,restore_transport_hand=restore_transport_hand,
                place=place,portion_stance=portion_stance,max_native_seconds=args.seconds,
                selected_stage=getattr(args,'motion_showcase_stage','all'),portion_motion_profile=getattr(args,'portion_motion_profile','match_human'))
            write('result.json',result)
            return
        if args.setup_only:
            write('result.json',dict(status='setup_only',stations={k:v.tolist() for k,v in stations.items()},food=pot_food.audit()))
            return
        if neural_mode:
            if latest_v9:
                if getattr(args,'coordinate_binding_version',1)==2:
                    from .dinner_v9_qwen_v2 import DinnerV9ModelLoop
                else:
                    from .dinner_v9_qwen import DinnerV9ModelLoop
                decision_loop=DinnerV9ModelLoop(out,port=args.port,model_root=args.model_root,
                    region_anchors=dict(public_stations,serving_counter=list(stations['serving_counter'])),
                    native_clock=sim.get_world_time,max_decisions=args.max_decisions,protocol_version=args.protocol_version)
            else:
                from .dinner_native_model import DinnerNativeModelLoop
                decision_loop=DinnerNativeModelLoop(out,port=args.port,model_root=args.model_root,
                    region_anchors=public_stations,native_clock=sim.get_world_time,
                    max_decisions=args.max_decisions,protocol_version=getattr(args,'protocol_version','v2'),
                    policy_kind=robot_controller,head_dir=getattr(args,'head_dir',None))
        elif teacher_mode:
            from .dinner_native_teacher import DinnerNativeTeacherLoop
            decision_loop=DinnerNativeTeacherLoop(out,workflow=workflow,region_anchors=public_stations,
                native_clock=sim.get_world_time,max_decisions=args.max_decisions,
                teacher_perturbation=teacher_perturbation,private_policy=args.private_policy)
        import imageio
        video_name='dinner_qwen.mp4' if qwen_mode else 'dinner_frozen_head.mp4'if head_mode else'dinner_teacher.mp4' if teacher_mode else 'dinner_reference.mp4'
        writer=imageio.get_writer(str(out/video_name),fps=10,codec='libx264',quality=7,macro_block_size=1)
        writer.append_data(np.asarray(last_frame));frame_count+=1
        while ((float(sim.get_world_time()) if decision_mode else tick*dt)<args.seconds
                and(not workflow.semantic_complete or(latest_v9 and dispatcher.pending is not None))):
            workflow.tick(0)
            if decision_mode and dispatcher.pending is not None and dispatcher.pending['kind']=='wait':
                wait=dispatcher.pending
                if tick>=wait['minimum_end_tick'] and float(sim.get_world_time())-wait['native_time_start']+1e-3>=1.:
                    dispatcher.finish_wait(tick=tick,native_time_seconds=float(sim.get_world_time()))
            if 0 not in jobs and not any(e['actor']=='robot' for e in pending_requests):
                if decision_mode:
                    if dispatcher.pending is None:
                        if latest_v9 and workflow.semantic_complete:pass
                        elif decision_loop.exhausted:
                            if latest_v9:
                                if not decision_limit_reached:
                                    events.append(dict(type='passive_tail_started',tick=tick,
                                        native_time_seconds=float(sim.get_world_time()),model_choices=len(decision_loop.decisions),
                                        no_new_robot_choices=True,not_a_model_WAIT=True,deadline_native_seconds=args.seconds))
                                decision_limit_reached=True
                            else:
                                decision_limit_reached=True
                                break
                        else:
                            decision_loop.choose(tick=tick,recorder=recorder,dispatcher=dispatcher,
                                event_prefix_length=len(events),dispatch_kwargs=dict(actual_locations=dict(actual),
                                    native_held_object=native_holder,native_at_source=native_at_source,
                                    robot_busy=False,moving_object_ids=[job['event']['object_id'] for job in jobs.values()]+[
                                        event['object_id'] for event in pending_requests],
                                    **({'native_bowl_filled':native_bowl_filled}if latest_v9 else{})))
                else:
                    options=workflow.robot_tasks()
                    if options:
                        chosen=next((x for x in options if x['object_id']=='meal_pot'),options[0])
                        if soups and workflow.meal_ready:
                            # An example scheduling preference, never an action mask or capability restriction.
                            chosen=next((x for x in options if x['object_id']in soup_bowls and x['destination']=='dining_table'),
                                next((x for x in options if x['object_id']=='cutting_board'),chosen))
                        if interleaved and chosen['object_id']!='meal_pot':
                            human_fetching=any(e['actor']=='human'and e['source']=='fridge'
                                and e['destination']=='input_counter'for e in pending_requests)
                            if 1 in jobs:
                                e=jobs[1]['event']
                                human_fetching=human_fetching or(e['source']=='fridge'and e['destination']=='input_counter')
                            if human_fetching:
                                chosen=next((x for x in options if x['object_id']in settings),chosen)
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
            update_stir_pose()
            update_portion_pose()
            if pose:
                if natural_motion:
                    pose.apply(float(sim.get_world_time()))
                    if workflow.chopping_object:acknowledge_natural_chop(workflow.chopping_object)
                    elif workflow.washing_object and pose.work_active and not getattr(pose,'native_wash_start_recorded',False):
                        last_placed[workflow.washing_object]=np.asarray(objects[workflow.washing_object].translation,dtype=float).copy()
                        pose.native_wash_start_recorded=True
                        pose.native_wash_start_time=float(sim.get_world_time())
                elif interleaved and workflow.chopping_object:pose.apply(float(sim.get_world_time()))
                else:pose.apply()
            pot_food.update(tick)
            if soups:bowl_visual.update()
            # Bind active work to the actual native ingredient position.
            washing=workflow.washing_object or workflow.chopping_object
            if washing is not None:
                distance=float(np.linalg.norm(np.asarray(objects[washing].translation)-last_placed[washing]))
                grasped_by_robot=sim.agents_mgr[0].grasp_mgr.is_grasped and sim.agents_mgr[0].grasp_mgr.snap_idx==objects[washing].object_id
                work_id=knife.object_id if interleaved and workflow.chopping_object else objects[washing].object_id
                human_owns=sim.agents_mgr[1].grasp_mgr.is_grasped and sim.agents_mgr[1].grasp_mgr.snap_idx==work_id
                managed_tool_transition=bool(natural_motion and pose is not None and
                    (workflow.chopping_object or not pose.work_active))
                intended_wash_transition=bool(managed_tool_transition and workflow.washing_object)
                if(distance>.10 and not intended_wash_transition)or grasped_by_robot or(not human_owns and not managed_tool_transition):
                    workflow.update_locations({washing:None})
            update_work_evidence()
            if soups and workflow.portioning_bowl is not None:workflow.observe_portion(portion_proof(workflow.portioning_bowl))
            workflow.tick(dt);tick+=1
            commit_ready_work()
            commit_ready_portion()
            record_human_activity()
            last_frame=frame(record=True);writer.append_data(np.asarray(last_frame));frame_count+=1
            if tick%50==0:
                write('progress.json',dict(tick=tick,workflow=workflow.snapshot(),frames=frame_count))
            if workflow.washing_object and not (out/'washing.png').exists():last_frame.save(out/'washing.png')
            if workflow.chopping_object and not (out/'chopping.png').exists():last_frame.save(out/'chopping.png')
            if interleaved and workflow.chopping_object and tick%10==0:
                name=workflow.chopping_object
                target_records=tool_transition_records if natural_motion and not pose.work_active else chop_motion_records
                target_records.append(dict(boundary='working'if target_records is chop_motion_records else'tool_transition',object_id=name,native_object_id=int(objects[name].object_id),
                    native_time_seconds=float(sim.get_world_time()),food_released=tool_grasp.snap_idx!=objects[name].object_id,
                    food_supported=native_support(name,'chopping_board'),audit=pose.audit()))
            if workflow.cooking and not (out/'cooking.png').exists():last_frame.save(out/'cooking.png')
            if stir_pose is not None and tick%20==0:
                in_transition=bool(natural_motion and not stir_pose.work_active)
                record=dict(boundary='tool_transition'if in_transition else'working',tick=tick,native_time_seconds=float(sim.get_world_time()),audit=stir_pose.audit())
                if interleaved:record.update(stir_context)
                if in_transition:tool_transition_records.append(record)
                else:stir_records.append(record)
                write('stirring_progress.json',dict(tick=tick,cook_elapsed_seconds=workflow.cook_elapsed_seconds,
                    required_cook_seconds=workflow.config.cook_seconds,latest=record))
                if not(out/'stirring.png').exists():last_frame.save(out/'stirring.png')
            if 1 in jobs and jobs[1]['event']['object_id'] in settings and not (out/'human_table_setting.png').exists():last_frame.save(out/'human_table_setting.png')
            if 0 in jobs and jobs[0]['event']['object_id']=='meal_pot' and jobs[0]['held'] and not (out/'pot_transport.png').exists():last_frame.save(out/'pot_transport.png')
            if workflow.meal_served and not (out/'serving.png').exists():last_frame.save(out/'serving.png')
        from habitat_llm.agent.env.evaluation.predicate_wrappers import SimBasedPredicates
        supports={name:bool(SimBasedPredicates.is_on_top(sim,[objects[name].handle],[dining['handle']]).is_satisfied) for name in (*settings,'meal_pot')}
        if soups:supports={name:native_support(name,'dining_table')for name in(*settings,*soup_bowls)}
        pot_carried_by_spot=any(e['type']=='native_release' and e['actor_uid']==0 and e['object_id']=='meal_pot' and e['destination']=='dining_table' for e in events)
        human_settings=[e['object_id'] for e in events if e['type']=='native_release' and e['actor_uid']==1 and e['object_id'] in settings and e['destination']=='dining_table']
        both_empty=not any(sim.agents_mgr[u].grasp_mgr.is_grasped for u in (0,1))
        closed={k:m.is_closed() for k,m in containers.items()}
        from habitat.sims.habitat_simulator.object_state_machine import get_state_of_obj
        held_ids={int(sim.agents_mgr[u].grasp_mgr.snap_idx) for u in (0,1) if sim.agents_mgr[u].grasp_mgr.is_grasped}
        terminal_evidence=dict(observed=True,native_object_ids={k:int(o.object_id) for k,o in objects.items()},
            washed_ids=[k for k in ingredients if bool(get_state_of_obj(objects[k],'is_clean'))],
            added_ids=list(hidden_membership),dining_support=supports,
            dining_unheld={k:objects[k].object_id not in held_ids for k in supports},
            containers_closed=closed,hands_free={name:not sim.agents_mgr[u].grasp_mgr.is_grasped for u,name in ((0,'robot'),(1,'human'))},
            same_pot_id_verified=int(pot.object_id)==initial_native_ids['meal_pot'],pot_carried_by_robot=pot_carried_by_spot,
            native_jobs_empty=not jobs and not pending_requests,container_claims_empty=not container_owners)
        if grounded:
            terminal_evidence['native_object_ids']={k:int(objects[k].object_id)for k in(*ingredients,*settings,'meal_pot')}
            terminal_evidence.update(serving_handoff_verified=bool(handoff_records)and all(
                    r['actor_uid']==1 and r['proof']['released']is True and r['proof']['supported']is True
                    and r['proof']['native_object_id']==int(pot.object_id)for r in handoff_records),
                serving_handoff_pot_native_id=int(pot.object_id),
                cleanup_native_object_ids={k:int(objects[k].object_id)for k in('kitchen_knife','cutting_board')},
                cleanup_support={k:native_support(k,'sink')for k in('kitchen_knife','cutting_board')},
                cleanup_unheld={k:objects[k].object_id not in held_ids for k in('kitchen_knife','cutting_board')})
        if soups:
            terminal_evidence.update(bowl_native_object_ids={key:int(objects[key].object_id)for key in soup_bowls},
                filled_bowl_ids=[key for key in soup_bowls if bowl_visual.audit(key)['fill_fraction']==1.],
                pot_on_stove_verified=bool(SimBasedPredicates.is_on_top(sim,[pot.handle],[stove['handle']]).is_satisfied),
                pot_native_object_id=int(pot.object_id))
        workflow.observe_terminal(terminal_evidence)
        write('terminal_native_evidence.json',terminal_evidence)
        write('ingredient_membership.json',hidden_membership)
        supported=all(supports.values()) and pot_carried_by_spot and len(stove_checks)==2 and all(x['on_stove'] for x in stove_checks) and all(closed.values()) and both_empty and not container_owners
        if soups:supported=all(supports.values())and terminal_evidence['pot_on_stove_verified']and not pot_carried_by_spot and len(stove_checks)==2 and all(x['on_stove']for x in stove_checks)and all(closed.values())and both_empty and not container_owners
        if latest_v9:supported=supported and dispatcher.pending is None
        last_frame.save(out/'final.png')
        for _ in range(30):writer.append_data(np.asarray(frame(final_hold=True,record=True)));frame_count+=1
        status='complete' if workflow.success and supported else 'placement_check_failed' if workflow.semantic_complete else 'deadline'
        model_fields={}
        if decision_mode:
            status='complete' if workflow.success and supported else 'NATIVE_TERMINAL_CHECK_FAILED' if workflow.semantic_complete else 'DECISION_LIMIT' if decision_limit_reached else 'TASK_TIMEOUT'
            model_fields=dict(model_calls=len(decision_loop.decisions)if neural_mode else 0,optimizer_steps=0,training_steps=0,
                protocol_version=decision_loop.protocol['public_protocol_version'],model_image_count=3,native_source_view_count=4,
                max_decisions=args.max_decisions,max_native_seconds=args.seconds,
                inflight_robot_choice_at_terminal=dispatcher.pending,video_file=video_name,
                invalid_or_rejected_choice_native_step_seconds=dt)
            if latest_v9:
                model_fields.update(model_budget_exhausted=decision_loop.exhausted,
                    passive_tail_started=decision_limit_reached,passive_tail_not_model_samples=True,
                    current_terminal=bool(workflow.success and supported),http_inflight=False)
                if not workflow.success and float(sim.get_world_time())>=args.seconds:status='TASK_TIMEOUT'
            if teacher_mode:model_fields.update(teacher_steps=len(decision_loop.decisions),private_policy=args.private_policy,
                teacher_label_source='CURRENT_WORKFLOW_ROBOT_TASKS_NOT_FUTURE_HUMAN_PLAN',model_requests=0,
                teacher_perturbation=teacher_perturbation,teacher_perturbation_attempts=decision_loop.perturbation_attempts)
            if head_mode:model_fields.update(policy_kind='frozen_mlp_head',generation_mode='NONE_CLASSIFIER_ARGMAX',
                llm_generation_calls=0,generated_tokens=0,backbone_forward_calls=sum(r['backbone_forward_calls']for r in decision_loop.decisions),
                head_forward_calls=sum(r['head_forward_calls']for r in decision_loop.decisions),
                head_predictions=sum(r['head_predictions']for r in decision_loop.decisions),
                head_checkpoint_sha256=decision_loop.model.head_sha,head_config_sha256=decision_loop.model.config_sha,
                model_calls_semantics='Verified neural-policy queries, not LLM text generations',
                prior_training='Supervised MLP head; backbone frozen; no RL or online optimizer updates')
        write('result.json',dict(status=status,success=workflow.success and supported,
            human_motion_profile=getattr(args,'human_motion_profile','legacy'),
            wash_approach_plan=None if wash_approach is None else str(args.wash_stance_plan),
            portion_motion_profile='natural_v9'if natural_portion else'legacy',
            scenario_id='dinner_preparation_'+scenario_version,
            mode='frozen_qwen27b_native_evaluation_no_training' if qwen_mode else'frozen_backbone_sft_head_native_evaluation'if head_mode else 'scripted_teacher_native_collection_no_model' if teacher_mode else 'scripted_kinematic_native_reference_not_VLM_or_RL',gpu='physical_0',
            workflow=workflow.snapshot(),world_time_seconds=float(sim.get_world_time()),final_native_on_dining_table=supports,
            same_cooking_and_serving_pot_native_id=int(pot.object_id),cooking_stove_checks=stove_checks,pot_carried_by_spot=pot_carried_by_spot,
            human_table_settings=human_settings,both_actors_empty_handed=both_empty,source_containers_closed=closed,container_audits={k:m.audit() for k,m in containers.items()},
            native_grasps_and_releases=[x for x in events if x['type'].startswith('native_')],
            objects={k:dict(handle=v.handle,native_id=int(v.object_id),position=list(v.translation),location=actual[k]) for k,v in objects.items()},
            human_poses=pose_records,stirring=stir_records,ingredient_ids=list(ingredients),
            chop_motion=chop_motion_records if interleaved else None,
            ladle_native_id=None if ladle is None else int(ladle.object_id),
            pot_visual=pot_food.audit(),cutting_station=cutting.audit(),frames=frame_count,
            video=dict(continuous=True,cuts=0,speed_multiplier=1,fps=10,simulation_frames=tick,initial_frames=1,final_hold_frames=30),
            abstractions=['procedural open pot and napkins','rigid vegetables consumed into pot','timer cooking and schematic soup/steam','kinematic navmesh transport, native grasp ownership'],**model_fields))
    finally:
        if portion_pose is not None:
            if tool_grasp.is_grasped and tool_grasp.snap_idx==ladle.object_id:tool_grasp.desnap(force=True)
            portion_pose.restore();portion_pose=None
            if not natural_motion:ladle.transformation=ladle_rest
        if soups:
            write('portion_motion_audit.json',dict(scenario_id='dinner_preparation_v8',records=portion_records,
                bowl_native_ids={key:int(objects[key].object_id)for key in soup_bowls},
                semantic_liquid_not_fluid_physics=True,
                **(dict(model_requests_not_recorded_here=True,model_request_authority='model_inputs/decision_*/inference_request.json')if latest_v9 else dict(model_requests=0))))
            write('bowl_visual_audit.json',{key:bowl_visual.audit(key)for key in soup_bowls})
        if stir_pose is not None:
            gm=sim.agents_mgr[1].grasp_mgr
            if gm.is_grasped and ladle is not None and gm.snap_idx==ladle.object_id:gm.desnap(force=True)
            stir_pose.restore()
            if not natural_motion and ladle is not None and ladle_rest is not None:ladle.transformation=ladle_rest
        if expanded:
            write('stirring_audit.json',dict(scenario_id='dinner_preparation_'+scenario_version,records=stir_records,
                ladle_native_id=None if ladle is None else int(ladle.object_id),
                **(dict(model_requests_not_recorded_here=True,model_request_authority='model_inputs/decision_*/inference_request.json')if latest_v9 else dict(model_requests=0))))
        if interleaved:
            write('chop_motion_audit.json',dict(scenario_id='dinner_preparation_'+scenario_version,records=chop_motion_records,
                knife_native_id=int(knife.object_id),
                **(dict(model_requests_not_recorded_here=True,model_request_authority='model_inputs/decision_*/inference_request.json')if latest_v9 else dict(model_requests=0))))
            write('human_activity.json',dict(scenario_id='dinner_preparation_'+scenario_version,
                records=human_activity_records,final_native_seconds=float(sim.get_world_time())))
            if tool_grasp.is_grasped and tool_grasp.snap_idx==knife.object_id:
                tool_grasp.desnap(force=True)
            if pose:pose.restore();pose=None
            if not natural_motion and(not grounded or actual.get('kitchen_knife')!='sink'):knife.transformation=knife_rest
            if not tool_grasp.is_grasped:restore_transport_hand()
        if natural_motion:
            write('tool_work_transitions_v9.json',dict(records=tool_transition_records,
                work_time_excludes_pickup_lift_blend_and_return=True,kinematic_regrip_not_contact_physics=True,
                historical_work_audit_timestamps_preserved=True))
        if grounded and locomotion is not None:
            write('locomotion_audit.json',dict(records=locomotion_records,spot_setup_fit=locomotion.fit_receipt,
                final=[locomotion.audit(uid)for uid in(0,1)],authored_gait_not_physical_contact_validation=True))
            write('serving_handoff_audit.json',dict(records=handoff_records,
                model_input=False,no_completion_text_sent=True))
        if decision_loop is not None:decision_loop.save(dispatcher)
        if writer:writer.close()
        write('events.json',events)
        recorder.close()


def run(args):
    try:
        _execute(args)
    except BaseException:
        if getattr(args,'coordinate_binding_version',1)==2:
            try:
                import traceback
                with(Path(args.out)/'runtime_inner_traceback_v2.txt').open('x',encoding='utf-8')as stream:
                    stream.write(traceback.format_exc())
            except BaseException:pass  # Never replace the primary error/owned-close path.
        raise
    finally:
        env=getattr(args,'_owned_environment',None)
        if env is not None:
            env.env.close()
            (Path(args.out)/'owned_cleanup.json').write_text(json.dumps(dict(
                pid=os.getpid(),owned_environment_closed=True,physical_gpu=0,
                signals_to_other_processes=0),indent=2))
