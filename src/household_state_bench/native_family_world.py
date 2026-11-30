"""One authored native family scene. Imports and simulator creation are explicit.

This is a kinematic reference world, not contact-force or cloth simulation.
"""
import gzip
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import shutil
import sys


class FamilyWorld:
    def __init__(self, repo, runtime_path, out, seed):
        import numpy as np
        import magnum as mn
        import habitat_sim as hs
        from .native_runtime_adapter import build_scene_survey_dataset, write_survey_dataset, initialize_native_scene
        from .family_visualization import capture_native_views, compose_frame
        from .family_workflow import BAG_MEMBERS
        self.np,self.mn,self.hs=np,mn,hs
        self.repo,self.out=Path(repo).resolve(),Path(out).resolve()
        self.out.mkdir(parents=True,exist_ok=False)
        (self.out/'snapshots').mkdir()
        self.events,self.pose_records,self.visualizers=[],[],{}
        self.tick,self.dt,self.frames=0,.1,0
        snapshot=self.out/'source_snapshot';snapshot.mkdir()
        source_rows=[]
        for relative in ('scripts/run_family_reference.py','src/household_state_bench/native_family_world.py',
                         'src/household_state_bench/native_family_reference.py','src/household_state_bench/native_family_pose.py',
                         'src/household_state_bench/family_workflow.py','src/household_state_bench/family_visualization.py',
                         'assets/manifest.json','assets/family_travel_packing_v2.json','assets/family_reference_context_v1.json',
                         'benchmark/scenarios/family_travel_packing_v2/definition.json',
                         'benchmark/scenarios/family_travel_packing_v2/private/adaptive_human_policies.json',
                         'benchmark/scenarios/family_travel_packing_v2/inference_protocol.json',
                         'benchmark/visualization/chair_visual_seat_anchor.json',
                         'src/household_state_bench/data/scenarios/family_travel_packing_v2/inference_protocol.json',
                         'vendor/prototypes/family_travel_packing_v1/source/partnr_bridge/dinner_visuals.py'):
            source=self.repo/relative
            if source.is_file():
                target=snapshot/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
                source_rows.append({'path':relative,'sha256':hashlib.sha256(source.read_bytes()).hexdigest()})
        self.write('run_config.json',{'seed':int(seed),'scope':'scripted kinematic native family reference',
            'physical_gpu':0,'private_policy_is_model_input':False,'source_snapshot':source_rows,
            'cloth_or_contact_force_simulation':False,'new_model_or_training_runs':0})
        self.capture,self.compose=capture_native_views,compose_frame
        self.runtime=json.loads(Path(runtime_path).read_text())
        self.runtime['output']=str(self.out)
        self.runtime['object_template_dirs']=[]
        self.write('runtime_paths.json',self.runtime)
        with gzip.open(self.runtime['dataset'],'rt') as stream: source=json.load(stream)
        scaffold=build_scene_survey_dataset(source,'9502','survey_family_reference_'+str(seed))
        dataset=self.out/'scene_scaffold.json.gz';write_survey_dataset(dataset,scaffold)
        self.init_audit={}
        self.env,_,self.episode=initialize_native_scene(self.runtime,dataset,
            'survey_family_reference_'+str(seed),int(seed),self.out,initialization_audit=self.init_audit)
        self.sim=self.env.sim;self.rom=self.sim.get_rigid_object_manager()
        from habitat_llm.agent.env.evaluation.predicate_wrappers import SimBasedPredicates
        self.pred=SimBasedPredicates
        self.inventory=json.loads((self.repo/'assets/family_travel_packing_v2.json').read_text())
        self.rows={r['id']:r for r in self.inventory['assets']}
        contexts=json.loads((self.repo/'assets/family_reference_context_v1.json').read_text())
        self.context_rows={r['id']:r for r in contexts['assets']}
        tasks=json.loads((self.repo/'benchmark/definitions/private_tasks.json').read_text())
        task=next(t for t in tasks if t['case_id']=='9502')
        self.furniture={r['id']:r for r in task['locations']}
        self.surfaces={key:self.furniture_object(self.furniture[alias]['handles'][0])
                       for key,alias in [('work','table_32'),('staging','table_10'),
                                        ('activity','counter_53'),('clothing','table_13'),
                                        ('snacks','counter_19'),('care','table_37')]}
        if any(v is None for v in self.surfaces.values()):raise RuntimeError('Declared real furniture missing')
        self.hidden_context=[]
        for alias in ('chair_33','chair_34','chair_35','chair_36'):
            if alias not in self.furniture:continue
            obj=self.rom.get_object_by_handle(self.furniture[alias]['handles'][0])
            if obj is not None:
                self.hidden_context.append(dict(alias=alias,id=int(obj.object_id),before=list(obj.translation)))
                obj.motion_type=hs.physics.MotionType.KINEMATIC;obj.collidable=False
                obj.translation=mn.Vector3(0,-1000-len(self.hidden_context),0)
        self.ready_table=self.spawn('ready_table',self.context_rows['ready_table'])
        self.ready_table.translation=mn.Vector3(-4.8,.002,-7.67)
        self.ready_table.motion_type=hs.physics.MotionType.STATIC
        self.surfaces['completed']=self.ready_table
        self.chair=self.spawn('packing_chair',self.context_rows['packing_chair'])
        self.chair.translation=mn.Vector3(-7.78,.002,-7.67)
        self.chair.rotation=mn.Quaternion.rotation(mn.Rad(math.pi/2),mn.Vector3.y_axis())
        self.chair.motion_type=hs.physics.MotionType.STATIC
        self.centers={k:np.asarray(o.translation,dtype=float) for k,o in self.surfaces.items()}
        self.tops={k:self.surface_top(o,self.centers[k]) for k,o in self.surfaces.items()}
        chair_center=np.asarray(self.chair.translation,dtype=float)
        self.seat_world=np.asarray(self.chair.transformation.transform_point(mn.Vector3(0.,.46934287462891366,.08)))
        self.seat_anchor={'method':'authored anchor measured on original GLB Seat cushion triangle 119',
                          'source_receipt':'benchmark/visualization/chair_visual_seat_anchor.json',
                          'local_point':[0.,.46934287462891366,.08],
                          'collision_hull_top_y':self.surface_top(self.chair,self.seat_world),
                          'physical_contact_validated':False}
        self.navigation_floor_y=float(self.sim.pathfinder.snap_point(mn.Vector3(-7.8,.1,-7.67))[1])
        floor_hits=[h for h in self.sim.cast_ray(hs.geo.Ray(mn.Vector3(float(self.seat_world[0]),.30,float(self.seat_world[2])),mn.Vector3(0,-1,0))).hits
                    if int(h.object_id)!=int(self.chair.object_id) and float(h.normal[1])>.8
                    and float(h.point[1])<=self.navigation_floor_y+.02]
        if not floor_hits:raise RuntimeError('No measured physical floor below the packing chair')
        self.floor_y=float(floor_hits[0].point[1])
        self.items={k:self.spawn(k,r) for k,r in self.rows.items()}
        self.source_placements={}
        bag_offsets={'backpack':(-.35,-.20),'suitcase':(.25,-.20),'lunch_cooler':(-.35,.25),'toiletry_bag':(.25,.25)}
        group_surface={'backpack':'activity','suitcase':'clothing','lunch_cooler':'snacks','toiletry_bag':'care'}
        self.bag_members=BAG_MEMBERS
        for bag,members in BAG_MEMBERS.items():
            self.place_center(bag,'staging',bag_offsets[bag])
            for index,key in enumerate(members):
                offset=([-.30,0.,.25][index] if bag=='suitcase' else (index-1)*.19,0.)
                self.place_center(key,group_surface[bag],offset)
            for key in (bag,)+tuple(members):
                self.source_placements[key]=mn.Matrix4(self.items[key].transformation)
        self.input_slots=[None,None]
        self.input_offsets=[(-.59,-.22),(-.59,.22)]
        self.ready_offsets={'backpack':(-.35,-.10),'suitcase':(.30,-.15),
                            'lunch_cooler':(.30,.15),'toiletry_bag':(-.35,.23)}
        self.entry_centers={'backpack':(-1.8,-8.30),'suitcase':(-1.15,-8.30),
                            'lunch_cooler':(-1.8,-7.65),'toiletry_bag':(-1.15,-7.65)}
        self.entry_floor_probes=self.floor_probes()
        self.entry_floor_y={}
        for key,probe in self.entry_floor_probes.items():
            hits=[h for h in probe['hits']if h['normal'][1]>.8 and h['point'][1]<=self.navigation_floor_y+.02]
            if not hits:raise RuntimeError('No physical entrance floor measured for '+key)
            self.entry_floor_y[key]=float(hits[0]['point'][1])
        self.layout_check=self.layout_audit()
        self.write('initial_layout_audit.json',self.layout_check)
        if not self.layout_check['pass']:raise RuntimeError('Initial native support/non-overlap audit failed')
        self.raw_capture=self.capture_now()
        self.raw_capture['frames']['bird'].save(self.out/'snapshots/scene_initial_bird.png')
        # Reuse exact existing native reach/walk helper as an archived reference.
        helper=self.repo/'vendor/prototypes/family_travel_packing_v1/source/partnr_bridge/dinner_visuals.py'
        spec=importlib.util.spec_from_file_location('family_archived_reach',helper)
        module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
        self.reach_helper=module.set_human_work_pose
        self.walk=module._controller(self.env,1)
        self.font=next((p for directory in ('/usr/share/fonts','/usr/local/share/fonts')
                        for p in Path(directory).rglob('*') if p.suffix.lower() in ('.ttf','.otf','.ttc')
                        and any(s in p.name.lower() for s in ('notosanscjk','nanumgothic','notosanskr'))),None)
        self.write('initial_geometry.json',self.geometry())

    def write(self,name,data):
        (self.out/name).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

    def spawn(self,key,row):
        cfg=self.repo/row['object_config'];mesh=self.repo/row['mesh']
        if row.get('mesh_sha256') and hashlib.sha256(mesh.read_bytes()).hexdigest()!=row['mesh_sha256']:
            raise RuntimeError('Actual model SHA mismatch: '+key)
        manager=self.sim.get_object_template_manager();ids=manager.load_configs(str(cfg))
        if not ids:raise RuntimeError('Native template missing: '+key)
        attr=manager.get_template_by_id(ids[0]);attr.compute_COM_from_shape=False
        attr.com=self.mn.Vector3(0,0,0);attr.margin=.001
        template=manager.register_template(attr,'family_ref_'+key)
        obj=self.rom.add_object_by_template_id(template)
        obj.motion_type=self.hs.physics.MotionType.KINEMATIC
        return obj

    def actor(self,uid):return self.sim.agents_mgr[uid].articulated_agent
    def grasp(self,uid):return self.sim.agents_mgr[uid].grasp_mgr

    def furniture_object(self,handle):
        objects=self.rom.get_objects_by_handle_substring(handle)
        if handle in objects:return objects[handle]
        objects=self.sim.get_articulated_object_manager().get_objects_by_handle_substring(handle)
        return objects.get(handle)

    def bounds(self,obj):
        box=obj.aabb
        return self.np.asarray(box.min,dtype=float),self.np.asarray(box.max,dtype=float)

    def rotated_bounds(self,obj,rotation=None):
        lo,hi=self.bounds(obj);q=obj.rotation if rotation is None else rotation
        pts=[self.np.asarray(q.transform_vector(self.mn.Vector3(x,y,z)))
             for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])]
        return self.np.min(pts,axis=0),self.np.max(pts,axis=0)

    def surface_top(self,obj,point):
        ray=self.hs.geo.Ray(self.mn.Vector3(float(point[0]),3.,float(point[2])),self.mn.Vector3(0,-1,0))
        ids={int(obj.object_id)}
        if hasattr(obj,'get_link_object_ids'):ids.update(int(x) for x in obj.get_link_object_ids())
        mapping=getattr(obj,'link_object_ids',None)
        if mapping is not None:ids.update(int(x) for x in mapping)
        all_hits=list(self.sim.cast_ray(ray).hits)
        hits=[h for h in all_hits if int(h.object_id) in ids]
        if not hits:raise RuntimeError('No actual surface ray hit: '+obj.handle+' ids='+str(ids)+' hits='+str([(int(h.object_id),list(h.point))for h in all_hits]))
        return float(hits[0].point[1])

    def place_center(self,key,surface,offset=(0.,0.),rotation=None):
        obj=self.items[key]
        if rotation is not None:obj.rotation=rotation
        lo,hi=self.rotated_bounds(obj)
        center=self.centers[surface].copy();center[0]+=offset[0];center[2]+=offset[1]
        center[1]=self.tops[surface]-lo[1]+.002
        center[0]-=(lo[0]+hi[0])*.5;center[2]-=(lo[2]+hi[2])*.5
        obj.translation=self.mn.Vector3(center);obj.collidable=True
        return center

    def work_transform(self,bag):
        obj=self.items[bag]
        q=(self.mn.Quaternion.rotation(self.mn.Rad(math.pi/2),self.mn.Vector3.z_axis())
           if bag=='suitcase' else self.mn.Quaternion())
        lo,hi=self.rotated_bounds(obj,q)
        center=self.centers['work'].copy();center[0]=self.centers['work'][0]-.29-lo[0]
        center[1]=self.tops['work']-lo[1]+.002;center[2]+=.15-(lo[2]+hi[2])*.5
        return self.mn.Matrix4.from_(q.to_matrix(),self.mn.Vector3(center))

    def packing_target(self,bag):
        obj=self.items[bag];transform=self.work_transform(bag)
        lo,hi=self.bounds(obj)
        corners=[self.np.asarray(transform.transform_point(self.mn.Vector3(x,y,z)))
                 for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])]
        low,high=self.np.min(corners,0),self.np.max(corners,0)
        return self.np.asarray([low[0]+.025,low[1]+min(.18,(high[1]-low[1])*.5),(low[2]+high[2])*.5])

    def supported(self,key,surface):
        return bool(self.pred.is_on_top(self.sim,[self.items[key].handle],[self.surfaces[surface].handle]).is_satisfied)

    def layout_audit(self):
        expected={bag:'staging' for bag in self.bag_members}
        for bag,surface in [('backpack','activity'),('suitcase','clothing'),('lunch_cooler','snacks'),('toiletry_bag','care')]:
            expected.update({key:surface for key in self.bag_members[bag]})
        rows={}
        for key,obj in self.items.items():
            lo,hi=self.rotated_bounds(obj);position=self.np.asarray(obj.translation)
            rows[key]={'native_id':int(obj.object_id),'surface':expected[key],
                       'native_support':self.supported(key,expected[key]),
                       'min_world':(position+lo).tolist(),'max_world':(position+hi).tolist()}
        overlaps=[]
        keys=list(rows)
        for i,a in enumerate(keys):
            for b in keys[i+1:]:
                intersection=self.np.minimum(rows[a]['max_world'],rows[b]['max_world'])-self.np.maximum(rows[a]['min_world'],rows[b]['min_world'])
                if bool(self.np.all(intersection>.003)):overlaps.append({'objects':[a,b],'intersection_xyz_m':intersection.tolist()})
        return {'scope':'actual initial task-object native AABB non-overlap and native furniture support',
                'objects':rows,'overlaps':overlaps,'collision_or_grasp_clearance_certified':False,
                'pass':all(x['native_support']for x in rows.values())and not overlaps}

    def actor_packet(self,uid):
        actor=self.actor(uid);yaw=float(actor.base_rot)
        return {'position':list(actor.base_pos),'forward':[math.cos(yaw),0,-math.sin(yaw)],
                'body_height':1.3 if uid else .85}

    def camera_clear(self,eye,target,actor_name):
        uid=0 if actor_name=='robot' else 1
        actor=self.actor(uid).sim_obj
        excluded={int(actor.object_id)}|{int(x)for x in actor.link_object_ids}
        if self.grasp(uid).is_grasped:excluded.add(int(self.grasp(uid).snap_idx))
        eye,target=self.np.asarray(eye,dtype=float),self.np.asarray(target,dtype=float)
        for offset in ((0,0,0),(.08,.06,0),(-.08,.06,0)):
            delta=target+self.np.asarray(offset)-eye;length=float(self.np.linalg.norm(delta))
            hits=self.sim.cast_ray(self.hs.geo.Ray(self.mn.Vector3(eye),self.mn.Vector3(delta/length)),max_distance=length).hits
            if any(int(h.object_id)not in excluded and float(h.ray_distance)<length-.22 for h in hits):return False
        return True

    def capture_now(self,work_target=None):
        labels=[{'key':k,'label':k,'world_point':list(o.translation)}
                for k,o in self.items.items() if float(o.translation[1])>-20] if hasattr(self,'items') else []
        before=float(self.sim.get_world_time())
        result=self.capture(self.sim,robot=self.actor_packet(0),human=self.actor_packet(1),
            overhead={'eye':[-9.3,13.3,-2.0],'target':[-9.3,.3,-1.99]},labels=labels,
            human_work_target=None if work_target is None else list(work_target),visualizers=self.visualizers,
            occlusion_test=self.camera_clear)
        self.visualizers=result['visualizers']
        if float(self.sim.get_world_time())!=before:raise RuntimeError('Camera capture advanced native time')
        return result

    def geometry(self):
        return {'initialization':self.init_audit,'seat_world':self.seat_world.tolist(),'floor_y':self.floor_y,
                'seat_anchor':self.seat_anchor,'navigation_floor_y':self.navigation_floor_y,'physical_entrance_floor_y':self.entry_floor_y,
                'entrance_floor_rays':self.entry_floor_probes,
                'surface_tops':self.tops,'surfaces':{k:{'id':int(o.object_id),'handle':o.handle,'position':list(o.translation)}
                                                  for k,o in self.surfaces.items()},
                'task_objects':{k:{'id':int(o.object_id),'position':list(o.translation),'source_bag':self.rows[k]['bag_assignment']}
                                for k,o in self.items.items()},'hidden_house_chairs':self.hidden_context}

    def floor_probes(self):
        result={}
        for key,(x,z) in self.entry_centers.items():
            nav=self.np.asarray(self.sim.pathfinder.snap_point(self.mn.Vector3(x,self.floor_y,z)))
            origin=self.mn.Vector3(x,float(nav[1])+.45,z)
            hits=self.sim.cast_ray(self.hs.geo.Ray(origin,self.mn.Vector3(0,-1,0))).hits
            result[key]={'nav_point':nav.tolist(),'origin':list(origin),
                         'hits':[{'native_id':int(h.object_id),'point':list(h.point),
                                  'normal':list(h.normal),'distance':float(h.ray_distance)}for h in hits]}
        return result

    def setup_probe(self):
        from .native_family_pose import set_seated_pose
        human=self.actor(1);original=(list(human.sim_obj.joint_positions),self.mn.Matrix4(human.offset_transform),self.mn.Matrix4(human.base_transformation))
        records=[];world_before=float(self.sim.get_world_time())
        try:
            for bag in self.bag_members:
                human.set_joint_transform(*original);human.update()
                target=self.packing_target(bag)
                targets=[target+self.np.array([0,0,-.055]),target+self.np.array([0,0,.055])]
                pose=set_seated_pose(self.env,1,self.seat_world,target,hand_targets=targets,floor_y=self.floor_y,
                    urdf_path=self.runtime['humanoid_urdf'])
                audit=pose.audit();audit['bag']=bag;records.append(audit)
                capture=self.capture_now(target)
                for view,image in capture['frames'].items():image.save(self.out/'snapshots'/('pose_'+bag+'_'+view+'.png'))
                self.compose(capture,{'tick':0,'native_time_seconds':world_before,'robot_action':'setup only',
                    'human_action':'seated pose probe','captions':['Source-only engineering pose check; no task action executed.'],
                    'current_objects':[]},font_path=self.font).save(self.out/'snapshots'/('pose_'+bag+'.png'))
                pose.restore()
                if not audit['packing_work_pose_fit']:raise RuntimeError('Native seated fit failed for '+bag)
        finally:
            human.set_joint_transform(*original);human.update()
            self.write('seated_probe.json',{'poses':records,'world_before':world_before,
                'world_after':float(self.sim.get_world_time()),'task_steps':0,
                'pass':len(records)==4 and all(r['packing_work_pose_fit'] for r in records)})

    def close(self):
        self.env.env.close()
