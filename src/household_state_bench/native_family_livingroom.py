"""Separate coffee-table family workflow and static seated packing reference.

Existing family worlds/references remain unchanged. Transport retains their
explicit kinematic macro semantics; packing is a same-ID static authored hold
followed by semantic membership, not cloth, zipper or physical interior proof.
No native dependency is imported until a world is explicitly constructed.
"""
import gzip
import hashlib
import importlib.util
import json
import math
import numbers
import os
from pathlib import Path
import shutil
import sys

from .native_family_world import FamilyWorld
from .native_family_reference import FamilyReference
from .family_workflow import BAG_MEMBERS
from .family_livingroom_config import PACK_SECONDS,PACK_VISIBLE_HOLD_SECONDS,PACK_LOWER_SECONDS,FINISH_SECONDS,TRANSPORT_PUTDOWN_SECONDS,pack_visual_phase,timing_config
from .native_family_livingroom_putdown import PROFILE as HUMAN_TABLE_PUTDOWN_PROFILE,WALK_PROFILE as HUMAN_WALK_PROFILE,HumanHeldTablePutdown,BODY_LEAN_SPEC,declared_body_reach

VERSION='family_livingroom_table10_r17_single_heading_constrained_half_step'
SCHEDULER_PROFILE='CURRENT_WORK_PIPELINE_AND_REAL_STANDBY_V21_ROBOT_PROMOTION_PREFERENCE'
GOAL_SEMANTICS='VISUAL_TOP_PACKING_PROXY_NOT_PHYSICAL_INSIDE'
GRASP_PROFILE='PROPS12_VISUAL_AABB_TOP_CENTER_BAGS4_ORIGINAL_70_PERCENT'
PACK_START_PROFILE='KINEMATIC_SEATED_PACK_START_NO_CONTACT_OR_REACH'
HUMAN_TABLE_ACCESS_PROFILE='R17_DECLARED_HALF_STEP_ENVELOPE_GUARDED_REAL_WALK_TABLE_ACCESS'
STATIC_POSE_TOLERANCE=1e-5
LAYOUT='benchmark/scenarios/family_travel_livingroom_v3/layout.json'


def load_human_table_reach_model(path):
    """Exact unchanged URDF serial-chain necessary bound, not a pose planner."""
    import xml.etree.ElementTree as ET
    path=Path(path);document=ET.parse(path).getroot();names=('spine1','spine2','spine3','left_collar','left_shoulder','left_elbow','left_wrist','left_index1')
    parents=('pelvis',)+names[:-1];rows=[]
    for name,parent in zip(names,parents):
        joint=document.find("joint[@name='"+name+"']")
        if joint is None or joint.find('parent').get('link')!=parent or joint.find('child').get('link')!=name:raise ValueError('Exact native humanoid torso/left-hand chain required')
        origin=joint.find('origin');xyz=[float(v) for v in origin.get('xyz').split()];rpy=[float(v) for v in origin.get('rpy','0 0 0').split()]
        if len(xyz)!=3 or len(rpy)!=3 or not all(math.isfinite(v) for v in xyz+rpy) or any(abs(v)>1e-12 for v in rpy):raise ValueError('Finite unrotated original native joint origins required')
        rows.append(dict(name=name,origin=xyz,length_m=math.sqrt(sum(v*v for v in xyz))))
    radius=sum(r['length_m'] for r in rows[1:]);spine=rows[0]['origin']
    return dict(urdf_path=str(path),urdf_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),spine1_origin=spine,
        spine1_horizontal_radius=math.hypot(spine[0],spine[2]),chain_radius_m=radius,wrist_chain_radius_m=radius-rows[-1]['length_m'],base_offset_y=-.9,segments=rows[1:],necessary_not_sufficient=True)


def optimistic_human_table_reach(model,candidate,target_hand,body_motion=False):
    if body_motion:return declared_body_reach(model,candidate,target_hand)
    p,e=[tuple(float(v) for v in a) for a in (candidate,target_hand)]
    if any(len(a)!=3 or not all(math.isfinite(v) for v in a) for a in (p,e)):raise ValueError('Finite native candidate and fixed hand target required')
    horizontal=math.hypot(e[0]-p[0],e[2]-p[2]);best_horizontal=max(horizontal-model['spine1_horizontal_radius'],0.)
    spine_y=p[1]-model['base_offset_y']+model['spine1_origin'][1];required=math.hypot(best_horizontal,e[1]-spine_y)
    return dict(accepted=required<=model['chain_radius_m'],candidate=list(p),target_hand=list(e),optimistic_required_m=required,
        chain_radius_m=model['chain_radius_m'],spine_horizontal_radius_m=model['spine1_horizontal_radius'],optimistic_spine_y=spine_y,
        rule='Yaw-independent necessary serial-chain distance; no pose/FK query, not sufficiency',planning_margin_m=0.)


class HumanTableAccessPutdown(HumanHeldTablePutdown):
    def _plan_lower(self):
        w,np=self.w,self.w.np;model=self.ref.human_table_reach_model();root=np.asarray(self.human.sim_obj.transformation)
        target_hand=(self.target@np.linalg.inv(self.attachment))[:3,3];row=declared_body_reach(model,self.human.base_pos,target_hand)
        self._row('ACTUAL_FACED_STANCE_DECLARED_BODY_ENVELOPE',actual_root_transform=root.tolist(),urdf_sha256=model['urdf_sha256'],**row)
        self.ref.require(row['accepted'],'Actual faced human stance exceeds declared body reach envelope; no IK/pose retry')
        return super()._plan_lower()


NATIVE_SOURCE_FILES=(
 'scripts/run_family_livingroom_reference.py',
 'src/household_state_bench/__init__.py','src/household_state_bench/native_family_livingroom.py',
 'src/household_state_bench/family_livingroom_workflow.py','src/household_state_bench/family_livingroom_inputs.py',
 'src/household_state_bench/family_livingroom_config.py','src/household_state_bench/family_livingroom_motion.py','src/household_state_bench/native_family_livingroom_visual.py',
 'src/household_state_bench/family_livingroom_hand.py','src/household_state_bench/native_family_livingroom_putdown.py',
 'src/household_state_bench/native_family_world.py','src/household_state_bench/native_family_reference.py',
 'src/household_state_bench/native_family_pose.py','src/household_state_bench/family_workflow.py',
 'src/household_state_bench/native_runtime_adapter.py','src/household_state_bench/family_navigation.py',
 'src/household_state_bench/family_visualization.py','src/household_state_bench/family_qwen_policy.py',
 'vendor/prototypes/family_travel_packing_v1/source/partnr_bridge/dinner_visuals.py',
 'assets/family_travel_packing_v2.json','assets/family_reference_context_v1.json','benchmark/definitions/private_tasks.json',
 'benchmark/visualization/chair_visual_seat_anchor.json',LAYOUT,
 'benchmark/scenarios/family_travel_livingroom_v3/definition.json',
 'benchmark/scenarios/family_travel_livingroom_v3/private/human_policies.json',
 'benchmark/scenarios/family_travel_livingroom_v3/inference_protocol.json',
 'src/household_state_bench/data/scenarios/family_travel_livingroom_v3/inference_protocol.json')


def actual_elapsed(before,after):
    a,b=float(before),float(after)
    if not all(math.isfinite(v) for v in (a,b)) or b<=a:raise RuntimeError('Actual finite positive native interval required')
    return b-a


def recordable(value):
    if value is None or isinstance(value,(str,bool)):return value
    if isinstance(value,numbers.Integral):return int(value)
    if isinstance(value,numbers.Real):return float(value) if math.isfinite(float(value)) else repr(float(value))
    if isinstance(value,dict):return {str(k):recordable(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [recordable(v) for v in value]
    if hasattr(value,'tolist'):return recordable(value.tolist())
    raise TypeError('Unrecordable native care/packing evidence: '+type(value).__name__)


def native_pose_snapshot(human):
    """Copy actual native state; never substitute the pose control arguments."""
    import numpy as np
    obj=human.sim_obj;groups=[]
    for link in obj.get_link_ids():
        count=int(obj.get_link_num_joint_pos(link))
        if count:
            groups.append(dict(link_id=int(link),name=str(obj.get_link_name(link)),
                start=int(obj.get_link_joint_pos_offset(link)),count=count))
    return dict(native_actor_id=int(obj.object_id),joint_groups=groups,
        joints=[float(v) for v in obj.joint_positions],
        offset=np.asarray(human.offset_transform,dtype=float).tolist(),
        base=np.asarray(human.base_transformation,dtype=float).tolist(),
        matrix_encoding='numpy.asarray(native Matrix4); actual-to-actual same encoding')


def compare_native_pose(reference,current):
    """Same-pose readback comparison, with native spherical q/-q equivalence.

    The original 1e-5 component tolerance remains fixed. Unit-norm checks prevent
    normalization from accepting scaled/zero quaternions; scalar joint positions
    and both actual native transforms retain their direct component comparison.
    """
    import numpy as np
    tol=STATIC_POSE_TOLERANCE
    result=dict(tolerance=tol,static_hold_verified=False,errors=[],quaternion_errors=[])
    try:
        if reference['native_actor_id']!=current['native_actor_id']:raise ValueError('Native actor ID changed')
        if reference['joint_groups']!=current['joint_groups']:raise ValueError('Actual native joint topology changed')
        a,b=(np.asarray(s['joints'],dtype=float) for s in (reference,current))
        if a.ndim!=1 or not len(a) or a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('Finite equal native joint vectors required')
        used=set();errors=[]
        for g in reference['joint_groups']:
            start,count=int(g['start']),int(g['count']);indices=set(range(start,start+count))
            if start<0 or count<=0 or start+count>len(a) or used.intersection(indices):raise ValueError('Invalid native joint slice')
            used.update(indices)
            if count!=4:continue
            q,r=a[start:start+4],b[start:start+4];qn,rn=float(np.linalg.norm(q)),float(np.linalg.norm(r))
            if not all(math.isfinite(n) and abs(n-1.)<=tol for n in (qn,rn)):raise ValueError('Native quaternion is not unit length within fixed tolerance')
            q,r=q/qn,r/rn
            error=min(float(np.max(np.abs(q-r))),float(np.max(np.abs(q+r))))
            result['quaternion_errors'].append(dict(link_id=g['link_id'],name=g['name'],start=start,antipodal_equivalent_error=error,
                reference_norm=qn,current_norm=rn));errors.append(error)
        quaternion_indices={i for g in reference['joint_groups'] if g['count']==4 for i in range(g['start'],g['start']+4)}
        scalar_indices=[i for i in range(len(a)) if i not in quaternion_indices]
        result['scalar_joint_error']=float(np.max(np.abs(a[scalar_indices]-b[scalar_indices]))) if scalar_indices else 0.
        result['joint_error']=max(errors+[result['scalar_joint_error']])
        for name in ('offset','base'):
            x,y=(np.asarray(s[name],dtype=float) for s in (reference,current))
            if x.shape!=(4,4) or y.shape!=(4,4) or not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('Finite native '+name+' Matrix4 required')
            result[name+'_error']=float(np.max(np.abs(x-y)))
        result['joint_unchanged']=result['joint_error']<=tol
        result['offset_unchanged']=result['offset_error']<=tol
        result['base_unchanged']=result['base_error']<=tol
        result['static_hold_verified']=all(result[k] for k in ('joint_unchanged','offset_unchanged','base_unchanged'))
    except (KeyError,TypeError,ValueError,OverflowError) as error:result['errors'].append(repr(error))
    return result


def slot_offset(layout,destination):
    key={'active_bag_slot':'bag_work','bag_waiting_slot':'bag_waiting','input_slot_0':'input_0','input_slot_1':'input_1'}[destination]
    value=layout['slots'][key]['offset_xz_m']
    if len(value)!=2 or not all(math.isfinite(float(v)) for v in value):raise ValueError('One declared finite slot offset required')
    return tuple(float(v) for v in value)


class FamilyLivingroomWorld(FamilyWorld):
    def write(self,name,data):
        (self.out/name).write_text(json.dumps(recordable(data),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

    def append_evidence(self,name,data):
        # Each sampled interval reaches disk before its gate can raise. Append
        # avoids rewriting an increasingly large pose history every 0.1 seconds.
        with (self.out/name).open('a',encoding='utf-8') as stream:
            stream.write(json.dumps(recordable(data),ensure_ascii=False,allow_nan=False)+'\n');stream.flush();os.fsync(stream.fileno())

    def __init__(self,repo,runtime_path,out,seed,layout_path=None):
        import numpy as np
        import magnum as mn
        import habitat_sim as hs
        from .native_runtime_adapter import build_scene_survey_dataset,write_survey_dataset,initialize_native_scene
        from .family_visualization import capture_native_views,compose_frame
        self.repo,self.out=Path(repo).resolve(),Path(out).resolve();self.out.mkdir(parents=True,exist_ok=False)
        (self.out/'snapshots').mkdir();self.np,self.mn,self.hs=np,mn,hs
        self.tick,self.dt,self.frames=0,.1,0;self.events,self.pose_records,self.visualizers=[],[],{}
        self.capture,self.compose=capture_native_views,compose_frame;self.hidden_context=[]
        path=Path(layout_path) if layout_path else self.repo/LAYOUT
        self.layout=json.loads(path.read_text(encoding='utf-8'))
        if self.layout.get('scenario_id')!='family_travel_livingroom_v3' or self.layout['surfaces']['work']!='table_10':raise ValueError('Exact new living-room table10 layout required')
        expected=set(BAG_MEMBERS)|{i for members in BAG_MEMBERS.values() for i in members}
        if set(self.layout['source_placements'])!=expected:raise ValueError('Exactly four distributed bags and twelve source items required')
        camera=self.layout['overhead']
        if math.hypot(camera['eye'][0]-camera['target'][0],camera['eye'][2]-camera['target'][2])<1e-6:raise ValueError('Frozen nonsingular overhead camera required')
        self.runtime=json.loads(Path(runtime_path).read_text(encoding='utf-8'));self.runtime.update(output=str(self.out),object_template_dirs=[])
        self.write('runtime_paths.json',self.runtime);self.write('livingroom_layout.json',self.layout)
        self.write('run_config.json',dict(version=VERSION,seed=int(seed),scene_init='EMPTY_KNOWN_HOUSE_NEW_INITIAL_LAYOUT',
            no_ready_side_table_spawn=True,no_existing_dining_chair_removal=True,**timing_config(),
            static_authored_sit_stand=True,arm_interpolation='PACK_LEFT_ARM_AND_HELD_HUMAN_TABLE_FULL_BODY',physical_bag_interior_or_force=False,model_calls=0,native_ready=False,
            grasp_anchor_profile=GRASP_PROFILE,grasp_anchor_rule='Props12 local visual-AABB top center; bags4 original centerXZ/Y70%; no clearance/fallback/search',
            pack_start_profile=PACK_START_PROFILE,pack_start_standing_pick_reach=False,stay_seated_between_work=True,same_bag_pose_reuse=True,
            human_table_putdown_profile=HUMAN_TABLE_PUTDOWN_PROFILE,human_walk_profile=HUMAN_WALK_PROFILE,human_table_access_profile=HUMAN_TABLE_ACCESS_PROFILE,body_motion_spec=dict(BODY_LEAN_SPEC),bag_capacity=dict(work=1,waiting=1,input=2)))
        snapshot=self.out/'source_snapshot';snapshot.mkdir();self.source_rows=[]
        for relative in NATIVE_SOURCE_FILES:
            source=self.repo/relative;target=snapshot/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
            self.source_rows.append(dict(path=relative,sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
        self.write('source_manifest.json',self.source_rows)
        with gzip.open(self.runtime['dataset'],'rt',encoding='utf-8') as f:source=json.load(f)
        episode='survey_family_livingroom_'+str(seed);dataset=self.out/'scene_scaffold.json.gz'
        write_survey_dataset(dataset,build_scene_survey_dataset(source,self.layout['house_scaffold_episode'],episode));self.init_audit={}
        self.env,_,self.episode=initialize_native_scene(self.runtime,dataset,episode,int(seed),self.out,initialization_audit=self.init_audit)
        self.sim=self.env.sim;self.rom=self.sim.get_rigid_object_manager()
        from habitat_llm.agent.env.evaluation.predicate_wrappers import SimBasedPredicates
        self.pred=SimBasedPredicates
        self.inventory=json.loads((self.repo/'assets/family_travel_packing_v2.json').read_text(encoding='utf-8'));self.rows={r['id']:r for r in self.inventory['assets']}
        self.context_rows={r['id']:r for r in json.loads((self.repo/'assets/family_reference_context_v1.json').read_text(encoding='utf-8'))['assets']}
        task=next(t for t in json.loads((self.repo/'benchmark/definitions/private_tasks.json').read_text(encoding='utf-8')) if t['case_id']=='9502')
        self.furniture={r['id']:r for r in task['locations']}
        self.surfaces={name:self.furniture_object(self.furniture[alias]['handles'][0]) for name,alias in self.layout['surfaces'].items()}
        if any(o is None for o in self.surfaces.values()):raise RuntimeError('Declared original room support missing')
        self.centers={k:np.asarray(v.translation,dtype=float) for k,v in self.surfaces.items()}
        self.tops={k:self.surface_top(v,self.centers[k]) for k,v in self.surfaces.items()}
        # Only this existing coffee table and the one new chair are obstacles
        # to the reused planner. This alias DOES NOT spawn a completed-bag table.
        self.ready_table=self.surfaces['work']
        seat=self.layout['seat'];self.chair=self.spawn(seat['asset_id'],self.context_rows[seat['asset_id']])
        self.chair.translation=mn.Vector3(seat['position_world']);q=seat['rotation_xyzw']
        self.chair.rotation=mn.Quaternion(mn.Vector3(q[:3]),q[3]);self.chair.motion_type=hs.physics.MotionType.STATIC
        self.seat_world=np.asarray(self.chair.transformation.transform_point(mn.Vector3(seat['local_seat_anchor'])),dtype=float)
        self.seat_anchor=dict(source_receipt=seat['source_anchor_receipt'],local_point=seat['local_seat_anchor'],physical_contact_validated=False)
        nav=np.asarray(self.sim.pathfinder.snap_point(mn.Vector3(self.seat_world)),dtype=float)
        if not np.isfinite(nav).all():raise RuntimeError('No native navigation floor near declared seat')
        self.navigation_floor_y=float(nav[1])
        hits=[h for h in self.sim.cast_ray(hs.geo.Ray(mn.Vector3(float(self.seat_world[0]),float(nav[1])+.45,float(self.seat_world[2])),mn.Vector3(0,-1,0))).hits
              if int(h.object_id)!=int(self.chair.object_id) and float(h.normal[1])>.8 and float(h.point[1])<=self.navigation_floor_y+.02]
        if not hits:raise RuntimeError('No actual physical floor below authored chair')
        self.floor_y=float(hits[0].point[1]);self.bag_members=BAG_MEMBERS
        self.items={k:self.spawn(k,r) for k,r in self.rows.items()};self.source_placements={};self.source_surfaces={}
        for key,row in self.layout['source_placements'].items():
            q=row['rotation_xyzw'];rotation=mn.Quaternion(mn.Vector3(q[:3]),q[3])
            self.place_center(key,row['surface'],row['offset_xz_m'],rotation);self.source_placements[key]=mn.Matrix4(self.items[key].transformation);self.source_surfaces[key]=row['surface']
        self.input_slots=[None,None];self.input_offsets=[slot_offset(self.layout,s) for s in ('input_slot_0','input_slot_1')]
        self.entry_centers={k:tuple(v) for k,v in self.layout['entrance_centers_xz_m'].items()}
        self.entry_floor_probes=self.floor_probes();self.entry_floor_y={}
        for key,probe in self.entry_floor_probes.items():
            floor_hits=[h for h in probe['hits'] if h['normal'][1]>.8 and h['point'][1]<=self.navigation_floor_y+.02]
            if not floor_hits:raise RuntimeError('No actual entrance floor for '+key)
            self.entry_floor_y[key]=float(floor_hits[0]['point'][1])
        helper=self.repo/'vendor/prototypes/family_travel_packing_v1/source/partnr_bridge/dinner_visuals.py'
        spec=importlib.util.spec_from_file_location('livingroom_authored_reach',helper);module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
        self.reach_helper,self.walk=module.set_human_work_pose,module._controller(self.env,1)
        self.font=next((p for d in ('/usr/share/fonts','/usr/local/share/fonts') for p in Path(d).rglob('*') if p.suffix.lower() in ('.ttf','.ttc','.otf') and any(s in p.name.lower() for s in ('notosanscjk','nanum','notosanskr'))),None)
        self.layout_check=self.layout_audit();self.write('initial_geometry.json',self.geometry());self.write('initial_layout_audit.json',self.layout_check)
        self.raw_capture=self.capture_now()
        for name,image in self.raw_capture['frames'].items():image.save(self.out/'snapshots'/('initial_raw_'+name+'.png'))
        if not self.layout_check['pass']:raise RuntimeError('New initial room placement/support/nonoverlap failed')

    def work_transform(self,bag,zone='active_bag_slot'):
        slot='bag_work' if zone=='active_bag_slot' else 'bag_waiting'
        q=self.layout['slots'][slot]['bag_rotations_xyzw'][bag];rotation=self.mn.Quaternion(self.mn.Vector3(q[:3]),q[3])
        lo,hi=self.rotated_bounds(self.items[bag],rotation);point=self.centers['work'].copy();dx,dz=slot_offset(self.layout,zone)
        point+=self.np.asarray([dx,0,dz]);point[1]=self.surface_top(self.surfaces['work'],point)-lo[1]+.002
        point[0]-=(lo[0]+hi[0])/2;point[2]-=(lo[2]+hi[2])/2
        return self.mn.Matrix4.from_(rotation.to_matrix(),self.mn.Vector3(point))

    def packing_target(self,bag):
        # One common authored interaction proxy for every bag, not a measured
        # physical opening/interior. Missing/legacy/alternate rules never fall
        # back to a lower target or a different per-bag height.
        rule=self.layout['slots']['bag_work']['packing_target_rule']
        allowed=dict(reference='current_visual_AABB',edge='world_x_max',edge_inset_m=.025,
            y_from_visual_top_m=.02,z='world_z_center',semantic='authored_packing_interaction_proxy_not_verified_opening')
        if set(rule)!=set(allowed)|{'source'} or any(rule[k]!=v for k,v in allowed.items()) or not isinstance(rule['source'],str) or not rule['source'].strip():
            raise ValueError('Only the declared common visual-top packing proxy rule is supported')
        obj=self.items[bag];lo,hi=self.rotated_bounds(obj);p=self.np.asarray(obj.translation,dtype=float)
        lo,hi=lo+p,hi+p
        if not self.np.isfinite(lo).all() or not self.np.isfinite(hi).all() or self.np.any(hi<=lo):raise ValueError('Current finite positive visual bounds required')
        return self.np.asarray([hi[0]-rule['edge_inset_m'],hi[1]+rule['y_from_visual_top_m'],(lo[2]+hi[2])/2])

    def layout_audit(self):
        rows={}
        for key,obj in self.items.items():
            surface=self.source_surfaces[key];lo,hi=self.rotated_bounds(obj);p=self.np.asarray(obj.translation)
            rows[key]=dict(native_id=int(obj.object_id),surface=surface,native_support=self.supported(key,surface),min_world=(lo+p).tolist(),max_world=(hi+p).tolist())
        overlaps=[]
        keys=list(rows)
        for i,a in enumerate(keys):
            for b in keys[i+1:]:
                depth=self.np.minimum(rows[a]['max_world'],rows[b]['max_world'])-self.np.maximum(rows[a]['min_world'],rows[b]['min_world'])
                if self.np.all(depth>.003):overlaps.append(dict(objects=[a,b],depth_xyz_m=depth.tolist()))
        return dict(objects=rows,overlaps=overlaps,**{'pass':all(r['native_support'] for r in rows.values()) and not overlaps},work_furniture='table_10',ready_side_table_spawned=False,old_chairs_removed=False,native_ready=False)

    def actor_packet(self,uid):
        if uid==0:return super().actor_packet(uid)
        if uid!=1:raise ValueError('Only declared robot/human camera actors')
        from .native_family_pose import _named_links,_link_position
        from .native_family_livingroom_putdown import body_forward_measurement
        human=self.actor(1);names=_named_links(human);body=body_forward_measurement(self,human,names)
        head=_link_position(human,names['head']);base=self.np.asarray(human.base_pos,dtype=float)
        height=float(head[1]-base[1]+.18)
        if not self.np.isfinite(head).all() or not self.np.isfinite(base).all() or not math.isfinite(height) or height<=0:raise RuntimeError('Current finite measured human camera landmarks required')
        return dict(position=base.tolist(),forward=body['forward_world'],body_height=height,
            current_geometry_provenance=dict(definition='Actual signed hip/neck frontal proxy; height actual head landmark minus actual base plus declared .18m top margin',
                body=body,head_world=head.tolist(),base_world=base.tolist(),head_top_margin_m=.18,pose_or_clock_modified=False))

    def capture_now(self,work_target=None):
        labels=[dict(key=k,label=k,world_point=list(o.translation)) for k,o in self.items.items() if float(o.translation[1])>-20]
        table=self.centers['work'].copy();table[1]=self.tops['work']
        entry=[sum(p[0] for p in self.entry_centers.values())/4,self.floor_y,sum(p[1] for p in self.entry_centers.values())/4]
        labels.extend([dict(key='livingroom_table',label='livingroom_table',world_point=table.tolist()),dict(key='entrance',label='entrance',world_point=entry)])
        before=float(self.sim.get_world_time())
        human=self.actor_packet(1)
        views=self.capture(self.sim,robot=self.actor_packet(0),human=human,overhead=self.layout['overhead'],labels=labels,
            human_work_target=None if work_target is None else list(work_target),visualizers=self.visualizers,occlusion_test=self.camera_clear)
        views['cameras']['human']['current_actor_geometry']=human['current_geometry_provenance']
        self.visualizers=views['visualizers']
        if float(self.sim.get_world_time())!=before:raise RuntimeError('Three-current-view capture advanced native time')
        return views


class LivingroomReference(FamilyReference):
    """Symmetric transport choices and one human seated static hold per item."""
    def __init__(self,world,private_policy,max_seconds):
        import imageio.v2 as imageio
        from .family_livingroom_workflow import LivingRoomFamilyWorkflow
        from .family_livingroom_inputs import load_protocol
        self.w=world;self.flow=LivingRoomFamilyWorkflow(private_policy,PACK_SECONDS,FINISH_SECONDS);self.members=BAG_MEMBERS
        self.initial_ids={k:int(v.object_id) for k,v in world.items.items()};self.flow.bind_native_ids(self.initial_ids)
        self.max_seconds=float(max_seconds);self.native_start=float(world.sim.get_world_time())
        if not math.isfinite(self.max_seconds) or self.max_seconds<=0:raise ValueError('Explicit finite positive native deadline required')
        self.jobs={};self.events=[];self.pose_records=[];self.static_references=[];self.frame_records=[];self.walk_samples=[];self.idle_seated_pose=None;self.current_seated_cache=None
        self.human_standby_settled=False;self.scheduler_profile=SCHEDULER_PROFILE
        self.packed=set();self.finished=set();self.delivered=set();self.supplied=set();self.member_ids={b:[] for b in BAG_MEMBERS}
        self.work_target=None;self.last_frame=None;self.input_samples=set();self.error=None;self.terminal_native=None
        self.source_surface=world.source_surfaces;self.protocol=load_protocol();self.robot_client=None;self.robot_feedback=[];self.decisions=[];self.model_requests=0
        self.writer=imageio.get_writer(str(world.out/'family_livingroom_reference.mp4'),fps=10,codec='libx264',quality=7,macro_block_size=1)
        self.metadata=(world.out/'frame_metadata.jsonl').open('x',encoding='utf-8');(world.out/'raw_frames').mkdir();(world.out/'model_input_samples').mkdir()
        self._last_captured_tick=-1;self.probe_mode=False;self.probe_result=None

    def evidence(self,key,actor='human',**fields):
        return dict(object_id=key,actor=actor,native_id=int(self.w.items[key].object_id),measurement_source='native_adapter',same_id_verified=int(self.w.items[key].object_id)==self.initial_ids[key],
            measured_native_time_seconds=float(self.w.sim.get_world_time()),**fields)

    def local_grip(self,key):
        # The same anchor is dispatched by inherited grip_world AND update_held.
        # A changed objective is explicit authoring, not a tolerance/FK fallback.
        lo,hi=self.w.bounds(self.w.items[key]);center=(lo+hi)*.5
        if key in BAG_MEMBERS:center[1]=lo[1]+(hi[1]-lo[1])*.70
        elif any(key in members for members in BAG_MEMBERS.values()):center[1]=hi[1]
        else:raise ValueError('Only the declared four bags and twelve props have a grasp anchor')
        return center

    def move(self,uid,points):
        if uid==0:return super().move(uid,points)
        if uid!=1:raise ValueError('Only declared human/robot transport actors')
        from .native_family_livingroom_putdown import authored_walk_controls,native_matrix,body_forward_measurement,proper_transform_metrics
        from .native_family_pose import _named_links
        w,np,human=self.w,self.w.np,self.w.actor(1);position=np.asarray(human.base_pos,dtype=float).copy();before=position.copy();budget=1.1*w.dt
        if not hasattr(self,'_human_route_yaw'):
            forward=body_forward_measurement(w,human,_named_links(human))['forward_world'];self._human_route_yaw=math.atan2(-float(forward[2]),float(forward[0]))
        yaw=self._human_route_yaw
        # Identical route consumption and1.1*requested-dt speed budget as the
        # legacy path; no measured base-angle or measured-B feedback cycle.
        while points and budget>1e-8:
            delta=points[0]-position;distance=float(np.linalg.norm(delta))
            if np.linalg.norm(delta[[0,2]])>.001:yaw=math.atan2(-float(delta[2]),float(delta[0]))
            if distance<=budget:position,budget=points.pop(0),budget-distance
            else:position,budget=position+delta*budget/distance,0.
        travelled=float(np.linalg.norm(position-before));self._human_route_yaw=yaw
        if travelled>1e-6:
            expected_C=np.asarray([[0.,1.,0.,0.],[0.,0.,1.,0.],[1.,0.,0.,0.],[0.,0.,0.,1.]])
            actual_C=np.asarray(human.offset_transform_base,dtype=float)
            self.require(np.isfinite(actual_C).all() and np.max(np.abs(actual_C-expected_C))<=1e-5 and abs(float(human.offset_rot)+math.pi/2)<=1e-5
                and np.max(np.abs(np.asarray(human.params.base_offset)-np.asarray([0.,-.9,0.])))<=1e-5,'Pinned SDK human base-frame constants differ')
            _,_,base,_=authored_walk_controls(np,[0.,0.,0.,1.],np.eye(4).tolist(),yaw,position)
            w.walk.reset(native_matrix(w.mn,base));w.walk.translate_and_rotate_with_gait(travelled,0.)
            raw_joint=list(w.walk.joint_pose);raw_offset=np.asarray(w.walk.obj_transform_offset).tolist()
            joints,offset,base,audit=authored_walk_controls(np,raw_joint,raw_offset,yaw,position)
            topology=native_pose_snapshot(human)
            self.require(len(joints)==len(topology['joints']) and all(g['count']==4 for g in topology['joint_groups']),'Native authored walking joint topology differs')
            human.set_joint_transform(joints,native_matrix(w.mn,offset),native_matrix(w.mn,base));human.update()
            actual=native_pose_snapshot(human);expected=dict(actual,joints=joints,offset=offset,base=base);comparison=compare_native_pose(expected,actual)
            actual_root=np.asarray(human.sim_obj.transformation);metrics={k:proper_transform_metrics(np,v) for k,v in dict(base=actual['base'],offset=actual['offset'],root=actual_root).items()}
            ground_error=float(np.linalg.norm(np.asarray(human.base_pos)-position))
            w.append_evidence('human_authored_walk_controls.jsonl',dict(tick=w.tick,native_time_seconds=float(w.sim.get_world_time()),profile=HUMAN_WALK_PROFILE,
                requested_ground=position.tolist(),requested_yaw_radians=yaw,travelled_m=travelled,mocap_frame=int(w.walk.walk_mocap_frame),raw_controller_joints=raw_joint,
                raw_controller_offset=raw_offset,authored_controls=dict(joints=joints,offset=offset,base=base),control_audit=audit,actual_native_state=actual,
                actual_root_transform=actual_root.tolist(),actual_proper_metrics=metrics,actual_ground_error_m=ground_error,control_readback_comparison=comparison,actual_measurement_normalized=False))
            self.require(comparison['static_hold_verified'] and math.isfinite(ground_error) and ground_error<=1e-5 and all(v['accepted'] for v in metrics.values()),'Authored walking actual native readback/proper-frame gate failed')
            if len(self.walk_samples)<20:self.walk_samples.append(dict(tick=w.tick,base_pos=list(human.base_pos),mocap_frame=int(w.walk.walk_mocap_frame),profile=HUMAN_WALK_PROFILE))
        return not points

    def start_transport_for(self,uid,kind,key):
        if uid==1:self.human_standby_settled=False
        claim=self.flow.claim_transport(key,kind,'human' if uid else 'robot')
        self.jobs[uid]=dict(kind=kind,key=key,phase='approach',held=False,destination=claim['destination'],origin_slot=claim['origin_slot'],origin_cleared=claim['origin_cleared'],start_tick=self.w.tick,points=self.route(uid,self.grip_world(key)))
        self.event('actor_transport_started',actor_uid=uid,object_id=key,kind=kind,destination=claim['destination'])
        if kind=='SupplyBag' and claim['destination']=='bag_waiting_slot':
            current=self.flow.current_progress();active=current['active_bag'];self.jobs[uid]['prefetch_context']=dict(active_bag=active,started_tick=self.w.tick)
            self.event('PREFETCH_BAG_STARTED_CURRENT_EVIDENCE',actor_uid=uid,object_id=key,
                active_bag=active,active_bag_finished=active in current['finished_bags'] if active else None,current_committed_counts=current['committed_counts'],
                current_slots=current['slots'],human_current_job={k:v for k,v in self.jobs.get(1,{}).items() if k in ('kind','key','bag','phase')},
                prefetch_before_active_finish=bool(active and active not in current['finished_bags']),evidence_scope='Actual dispatch/current ACK state only; not planned future success')

    def human_table_reach_model(self):
        if not hasattr(self,'_table_reach_model'):
            human=self.w.actor(1);params=human.params
            self.require(int(params.ee_links[0])==20 and human.sim_obj.get_link_name(20).lower()=='left_index1'
                and self.w.np.linalg.norm(self.w.np.asarray(params.ee_offset[0]))<=1e-12
                and self.w.np.max(self.w.np.abs(self.w.np.asarray(params.base_offset)-self.w.np.asarray([0.,-.9,0.])))<=1e-5,'Pinned native left-hand/root frame mapping differs')
            self._table_reach_model=load_human_table_reach_model(self.w.runtime['humanoid_urdf'])
        return self._table_reach_model

    def route_transport_destination(self,uid,job):
        target=self.destination(job)
        if uid!=1 or job['destination'] not in ('active_bag_slot','bag_waiting_slot','input_slot_0','input_slot_1'):return self.route(uid,target)
        w=self.w;clock=float(w.sim.get_world_time());object_target,_=self.transport_target(job);hand=(w.np.asarray(object_target)@w.np.r_[self.local_grip(job['key']),1.])[:3]
        model=self.human_table_reach_model();count=[0]
        obstacles=[]
        for name,obj in (('table',w.ready_table),('chair',w.chair)):
            lo,hi=w.rotated_bounds(obj);position=w.np.asarray(obj.translation)
            obstacles.append(dict(kind=name,native_id=int(obj.object_id),min_world=(lo+position).tolist(),max_world=(hi+position).tolist()))
        w.append_evidence('human_table_access_candidates.jsonl',dict(tick=w.tick,native_time_seconds=clock,stage='GUARDED_ROUTE_CURRENT_GEOMETRY',object_id=job['key'],
            current_actor_start_base=list(w.actor(uid).base_pos),target_hand=hand.tolist(),target_object_transform=w.np.asarray(object_target).tolist(),
            chain_radius_m=model['chain_radius_m'],spine_horizontal_radius_m=model['spine1_horizontal_radius'],urdf_sha256=model['urdf_sha256'],
            legacy_inflated_path_radius_m=.25,actual_added_obstacles=obstacles,path_validity_not_inferred=True))
        def guard(candidate):
            row=optimistic_human_table_reach(model,candidate,hand,body_motion=True);count[0]+=1
            w.append_evidence('human_table_access_candidates.jsonl',dict(tick=w.tick,native_time_seconds=clock,stage='FINITE_NATIVE_CANDIDATE_NECESSARY_BOUND',
                candidate_index=count[0],object_id=job['key'],destination=job['destination'],urdf_sha256=model['urdf_sha256'],**row))
            return row['accepted']
        try:points=self.route(uid,target,candidate_guard=guard)
        except BaseException as error:
            w.append_evidence('human_table_access_candidates.jsonl',dict(tick=w.tick,native_time_seconds=float(w.sim.get_world_time()),stage='GUARDED_NATIVE_ROUTE_FAILED',
                object_id=job['key'],error=repr(error),eligible_reach_candidate_checks=count[0],target_hand=hand.tolist(),actual_added_obstacles=obstacles,automatic_retry=False))
            raise
        selected=optimistic_human_table_reach(model,points[-1],hand,body_motion=True)
        w.append_evidence('human_table_access_candidates.jsonl',dict(tick=w.tick,native_time_seconds=clock,stage='SELECTED_NATIVE_ROUTE_STAND',object_id=job['key'],
            destination=job['destination'],path=[p.tolist() for p in points],urdf_sha256=model['urdf_sha256'],**selected))
        self.require(selected['accepted'] and float(w.sim.get_world_time())==clock,'Guarded human table route target changed or advanced native time')
        job['table_hand_target']=hand.tolist();return points

    def grasp(self,uid,key,job):
        gm,obj=self.w.grasp(uid),self.w.items[key]
        self.require(not gm.is_grasped and self.holder(key) is None,'Native hand/object ownership conflict')
        q=obj.rotation;rotation=self.w.mn.Quaternion(q.vector,q.scalar);before=list(obj.translation)
        gm.snap_to_obj(obj.object_id,force=True)
        verified=bool(gm.is_grasped and int(gm.snap_idx)==self.initial_ids[key]);self.require(verified,'Actual native same-ID grasp absent')
        evidence=self.evidence(key,'human' if uid else 'robot',grasp_verified=verified)
        if job['kind']=='DeliverBag':evidence.update(committed_member_ids=list(self.member_ids[key]),contents_retained=self.contents_retained(key))
        self.flow.ack_grasp(key,evidence['actor'],evidence)
        job.update(held=True,carry_rotation=rotation,carry_yaw=float(self.w.actor(uid).base_rot));self.update_held(uid,job)
        self.event('native_kinematic_grasp',actor_uid=uid,object_id=key,native_id=int(obj.object_id),before_position=before,after_position=list(obj.translation),force=True,physical_contact_force=False,
            grasp_anchor_profile=GRASP_PROFILE,grasp_anchor_local=self.local_grip(key).tolist())

    def slot_region(self,slot):
        name={'active_bag_slot':'bag_work','bag_waiting_slot':'bag_waiting','input_slot_0':'input_0','input_slot_1':'input_1'}[slot]
        row=self.w.layout['slots'][name];half=self.w.np.asarray(row['region_half_extents_xz_m'],dtype=float)
        if half.shape!=(2,) or not self.w.np.isfinite(half).all() or self.w.np.any(half<=0):raise ValueError('One frozen positive slot region required')
        x,z=slot_offset(self.w.layout,slot);center=self.w.centers['work']+self.w.np.asarray([x,0,z]);top=float(self.w.tops['work'])
        return [float(center[0]-half[0]),top,float(center[2]-half[1])],[float(center[0]+half[0]),top+2.,float(center[2]+half[1])]

    def object_world_bounds(self,key):
        lo,hi=self.w.rotated_bounds(self.w.items[key]);position=self.w.np.asarray(self.w.items[key].translation)
        return lo+position,hi+position

    def maybe_ack_origin_clearance(self,uid,job):
        if self.probe_mode or not job.get('held') or job.get('origin_cleared',True) or job.get('origin_slot') is None:return
        key,slot=job['key'],job['origin_slot'];lo,hi=self.object_world_bounds(key);region_lo,region_hi=self.slot_region(slot)
        clear=any(hi[i]<=region_lo[i] or lo[i]>=region_hi[i] for i in (0,2));gm=self.w.grasp(uid)
        self.w.append_evidence('origin_slot_clearance.jsonl',dict(tick=self.w.tick,native_time_seconds=float(self.w.sim.get_world_time()),object_id=key,actor_uid=uid,
            native_id=int(self.w.items[key].object_id),actual_actor_body_native_id=int(self.w.actor(uid).sim_obj.object_id),actual_gm_is_grasped=bool(gm.is_grasped),
            actual_gm_snap_idx=int(gm.snap_idx) if gm.is_grasped else None,origin_slot=slot,object_aabb_world_min=lo.tolist(),object_aabb_world_max=hi.tolist(),slot_region_world_min=region_lo,slot_region_world_max=region_hi,clear=clear))
        if clear:
            actual=gm.is_grasped and int(gm.snap_idx)==self.initial_ids[key]
            self.require(actual,'Origin clearance requires current actual same-ID native grasp')
            self.flow.ack_slot_cleared(key,'human' if uid else 'robot',slot,self.evidence(key,'human' if uid else 'robot',origin_slot=slot,grasp_verified=True,
                origin_slot_clear_verified=True,object_aabb_world_min=lo.tolist(),object_aabb_world_max=hi.tolist(),slot_region_world_min=region_lo,slot_region_world_max=region_hi))
            job['origin_cleared']=True

    def update_held(self,uid,job):
        if job.get('human_table_motion') is not None:
            if job.get('held'):job['human_table_motion'].follow_held()
        else:super().update_held(uid,job)
        self.maybe_ack_origin_clearance(uid,job)

    def destination_audit(self,key,zone):
        lo,hi=self.object_world_bounds(key);region_lo,region_hi=self.slot_region(zone)
        fit=all(lo[i]>=region_lo[i]-1e-5 and hi[i]<=region_hi[i]+1e-5 for i in (0,2));overlaps=[]
        for other in self.w.items:
            if other==key or self.holder(other) is not None or float(self.w.items[other].translation[1])<-20 or not self.w.supported(other,'work'):continue
            a,b=self.object_world_bounds(other);depth=self.w.np.minimum(hi,b)-self.w.np.maximum(lo,a)
            if self.w.np.all(depth>.003):overlaps.append(dict(other=other,depth_xyz_m=depth.tolist()))
        row=dict(object_id=key,zone=zone,native_id=int(self.w.items[key].object_id),object_aabb_world_min=lo.tolist(),object_aabb_world_max=hi.tolist(),
            region_world_min=region_lo,region_world_max=region_hi,region_fullfit_xz=fit,overlaps=overlaps,accepted=fit and not overlaps)
        self.w.append_evidence('destination_geometry.jsonl',dict(tick=self.w.tick,native_time_seconds=float(self.w.sim.get_world_time()),**row))
        return row

    def destination(self,job):
        zone,key=job['destination'],job['key'];w=self.w
        if zone in ('active_bag_slot','bag_waiting_slot'):return w.np.asarray(w.work_transform(key,zone).translation,dtype=float)
        if zone.startswith('input_slot_'):
            dx,dz=slot_offset(w.layout,zone);return w.centers['work']+w.np.asarray([dx,0,dz])
        if zone.startswith('source_'):return w.np.asarray(w.source_placements[key].translation,dtype=float)
        x,z=w.entry_centers[key];return w.np.asarray([x,w.entry_floor_y[key],z])

    def transport_target(self,job):
        w,key,zone=self.w,job['key'],job['destination'];original=w.mn.Matrix4(w.items[key].transformation)
        try:
            if zone in ('active_bag_slot','bag_waiting_slot'):return w.mn.Matrix4(w.work_transform(key,zone)),'work'
            if zone.startswith('input_slot_'):w.place_center(key,'work',slot_offset(w.layout,zone),rotation=w.mn.Quaternion());surface='work'
            elif zone.startswith('source_'):w.items[key].transformation=w.source_placements[key];surface=w.source_surfaces[key]
            else:self.place_entry(key);surface=None
            return w.mn.Matrix4(w.items[key].transformation),surface
        finally:w.items[key].transformation=original

    def begin_transport_putdown(self,uid,job):
        w=self.w;clock=float(w.sim.get_world_time());target,surface=self.transport_target(job)
        if float(w.sim.get_world_time())!=clock:raise RuntimeError('Putdown target authoring advanced native time')
        if uid==1 and job['destination'] in ('active_bag_slot','bag_waiting_slot','input_slot_0','input_slot_1'):
            hand=(w.np.asarray(target)@w.np.r_[self.local_grip(job['key']),1.])[:3];arrival=optimistic_human_table_reach(self.human_table_reach_model(),w.actor(1).base_pos,hand,body_motion=True)
            w.append_evidence('human_table_access_candidates.jsonl',dict(tick=w.tick,native_time_seconds=clock,stage='ACTUAL_WALK_ARRIVAL_NECESSARY_BOUND',object_id=job['key'],**arrival))
            self.require(arrival['accepted'],'Actual walking arrival cannot reach fixed table hand target')
            job['human_table_motion']=HumanTableAccessPutdown(self,job,target,surface);job.update(phase='human_table_putdown',putdown_surface=surface)
            self.work_target=w.np.asarray(target.translation,dtype=float).copy()
            self.event('HUMAN_HELD_TABLE_PUTDOWN_STARTED',object_id=job['key'],native_id=int(w.items[job['key']].object_id),pure_release_ACK=False)
            return
        self.desnap(uid,job['key']);job['held']=False
        job.update(phase='released_putdown',putdown_started=clock,putdown_start=w.np.asarray(w.items[job['key']].transformation).tolist(),putdown_target=w.np.asarray(target).tolist(),putdown_surface=surface)
        self.event('RELEASED_KINEMATIC_PLACEMENT_STARTED',actor_uid=uid,object_id=job['key'],native_id=int(w.items[job['key']].object_id),
            start_transform=job['putdown_start'],target_transform=job['putdown_target'],duration_seconds=TRANSPORT_PUTDOWN_SECONDS,
            pure_release_ACK=False,lease_retained=True,physical_contact_or_hand_tracking=False)

    def advance_transport_putdown(self,uid,job):
        from .family_livingroom_motion import interpolate_rigid_transform
        w=self.w;key=job['key'];elapsed=float(w.sim.get_world_time())-job['putdown_started']
        self.require(self.holder(key) is None and not w.grasp(uid).is_grasped and int(w.items[key].object_id)==self.initial_ids[key],'Released putdown native ownership/ID changed')
        rows=interpolate_rigid_transform(job['putdown_start'],job['putdown_target'],elapsed,TRANSPORT_PUTDOWN_SECONDS)
        columns=[w.mn.Vector4(*[rows[r][c] for r in range(4)]) for c in range(4)]
        w.items[key].transformation=w.mn.Matrix4(*columns)
        error=float(w.np.max(w.np.abs(w.np.asarray(w.items[key].transformation)-w.np.asarray(rows))))
        w.append_evidence('transport_putdown_measurements.jsonl',dict(tick=w.tick,native_time_seconds=float(w.sim.get_world_time()),object_id=key,actor_uid=uid,
            native_id=int(w.items[key].object_id),elapsed_seconds=elapsed,rows=rows,actual_transform=w.np.asarray(w.items[key].transformation).tolist(),matrix_roundtrip_error=error,
            released=True,lease_retained=True,physical_contact_or_hand_tracking=False))
        self.require(error<=1e-5,'Native putdown matrix roundtrip mismatch')
        if elapsed+1e-9<TRANSPORT_PUTDOWN_SECONDS:return False
        job['putdown_motion_verified']=True;job['putdown_verified_time']=float(w.sim.get_world_time());job['putdown_finished']=float(w.sim.get_world_time())
        if self.probe_mode and job.get('probe_no_task_ACK'):
            supported=w.supported(key,job['putdown_surface']) if job['putdown_surface'] is not None else self.floor_audit(key)['floor_supported']
            self.require(supported,'Visual placement prerequisite destination support failed')
            self.event('VISUAL_PLACEMENT_PREREQUISITE_NO_TASK_ACK',object_id=key,elapsed_seconds=elapsed,support_verified=supported,task_success_evaluated=False)
        else:self.release_transport(uid,job)
        return True

    def release_transport(self,uid,job):
        w,key,zone=self.w,job['key'],job['destination'];before=list(w.items[key].translation)
        self.require(job['phase'] in ('released_putdown','human_table_putdown'),'Final putdown ACK requires its actual motion phase')
        elapsed=job['putdown_finished']-job['putdown_started'];surface=job['putdown_surface']
        self.require(job.get('putdown_motion_verified') is True and job.get('putdown_verified_time')==float(w.sim.get_world_time()),'Final release ACK needs current verified trajectory endpoint')
        released=not w.grasp(uid).is_grasped and self.holder(key) is None
        self.require(released and elapsed+1e-9>=TRANSPORT_PUTDOWN_SECONDS,'Actual released putdown duration not reached')
        supported=self.floor_audit(key)['floor_supported'] if surface is None else w.supported(key,surface)
        self.require(supported,'Current released destination support failed')
        support_id='entrance_floor' if surface is None else int(w.surfaces[surface].object_id)
        table=zone in ('active_bag_slot','bag_waiting_slot','input_slot_0','input_slot_1')
        destination=self.destination_audit(key,zone) if table else None
        if table:self.require(destination['accepted'],'Current released table slot fullfit/nonoverlap failed')
        evidence=self.evidence(key,'human' if uid else 'robot',zone=zone,released=released,hand_empty=not w.grasp(uid).is_grasped,support_verified=supported,support_id=support_id,
            putdown_motion_verified=True,putdown_started_native_time_seconds=job['putdown_started'],putdown_finished_native_time_seconds=job['putdown_finished'],measured_putdown_seconds=elapsed,
            destination_nonoverlap_verified=bool(destination and destination['accepted']),human_table_facing_verified=bool(job.get('human_table_facing_verified')),
            empty_retract_verified=bool(job.get('empty_retract_verified')),measured_face_seconds=job.get('measured_face_seconds'),measured_retract_seconds=job.get('measured_retract_seconds'))
        if job['kind']=='DeliverBag':evidence.update(committed_member_ids=list(self.member_ids[key]),contents_retained=self.contents_retained(key));self.delivered.add(key)
        self.flow.ack_release(key,evidence['actor'],zone,evidence)
        if job.get('prefetch_context') is not None:
            old_active=job['prefetch_context']['active_bag'];self.event('PREFETCH_BAG_RELEASED_CURRENT_EVIDENCE',actor_uid=uid,object_id=key,native_id=int(w.items[key].object_id),
                previous_active_bag=old_active,prefetch_before_active_finish=bool(old_active and old_active not in self.finished),
                current_active_bag=self.flow.current_progress()['active_bag'],actual_destination=zone,support_verified=supported,destination_geometry=destination,
                pure_release_ACK=True,human_current_job={k:v for k,v in self.jobs.get(1,{}).items() if k in ('kind','key','bag','phase')})
        self.event('native_transport_release',actor_uid=uid,object_id=key,kind=job['kind'],destination=zone,native_id=int(w.items[key].object_id),support_verified=supported,
            before_position=before,after_position=list(w.items[key].translation),kinematic_endpoint_placement=True,physical_force_place=False)

    def advance_transport(self,uid,job):
        if job['phase']=='human_table_putdown':
            motion=job['human_table_motion'];result=motion.advance();self.maybe_ack_origin_clearance(uid,job)
            if result=='RELEASE_AND_CHECK_SUPPORT':
                self.require(self.w.supported(job['key'],'work'),'Actual held endpoint is not on declared table support')
                self.desnap(uid,job['key']);job['held']=False
                self.require(self.w.supported(job['key'],'work'),'Actual native release lost table support')
                self.event('HUMAN_TABLE_NATIVE_RELEASE_SUPPORT_EVIDENCE',object_id=job['key'],native_id=int(self.w.items[job['key']].object_id),support_verified=True,pure_release_ACK=False)
                self.capture('human_table_release_tick_%06d'%self.w.tick,record=False)
                job.update(putdown_started=motion.lower_started,putdown_finished=motion.lower_finished,putdown_motion_verified=True)
                motion.begin_empty_retract()
            elif result=='DONE':
                job.update(putdown_verified_time=float(self.w.sim.get_world_time()),human_table_facing_verified=True,empty_retract_verified=True,
                    measured_face_seconds=motion.lower_started-motion.started,measured_retract_seconds=float(self.w.sim.get_world_time())-motion.stage_started)
                self.work_target=None
                if self.probe_mode and job.get('probe_no_task_ACK'):return True
                self.release_transport(uid,job);return True
            return False
        if job['phase']=='released_putdown':return self.advance_transport_putdown(uid,job)
        arrived=self.move(uid,job['points']);self.update_held(uid,job)
        if not arrived:return False
        if job['phase']=='approach':
            if uid==1:self.reach(self.grip_world(job['key']))
            self.grasp(uid,job['key'],job);job.update(phase='carry',points=self.route_transport_destination(uid,job));return False
        self.begin_transport_putdown(uid,job);return False

    def seated_pose(self,bag):
        from .native_family_livingroom_visual import create_visual_pose,visual_targets
        w=self.w;lo,hi=w.rotated_bounds(w.items[bag]);position=w.np.asarray(w.items[bag].translation)
        heights=[float((w.rotated_bounds(w.items[item])[1]-w.rotated_bounds(w.items[item])[0])[1]) for item in self.members[bag]]
        targets=visual_targets(lo+position,hi+position,heights);pose=create_visual_pose(w,bag,targets);target=w.packing_target(bag)
        audit=pose.audit();self.pose_records.append(dict(tick=self.w.tick,kind='ONE_STATIC_SEATED_HOLD',bag=bag,audit=audit))
        self.require(audit['packing_work_pose_fit'],'Actual static seated bag-target fit failed; no alternate pose')
        return pose,target

    def seated_work_pose(self,bag):
        """Reuse one actual accepted pose while the same bag/person stay still."""
        w=self.w;cache=self.current_seated_cache
        if self.idle_seated_pose is not None and cache is not None and cache['bag']==bag:
            errors={}
            def read(name,call):
                try:return call()
                except Exception as error:errors[name]=repr(error);return None
            def delta(reference,current,shape):
                a,b=w.np.asarray(reference,dtype=float),w.np.asarray(current,dtype=float)
                if a.shape!=shape or b.shape!=shape or not w.np.isfinite(a).all() or not w.np.isfinite(b).all():raise ValueError('Finite same-shaped cached/current values required')
                return float(w.np.max(w.np.abs(a-b)))
            current=read('current_native_pose',lambda:native_pose_snapshot(w.actor(1)))
            comparison=compare_native_pose(cache['pose'].expected_native_snapshot(),current or {})
            bag_transform=read('current_bag_transform',lambda:w.np.asarray(w.items[bag].transformation,dtype=float).tolist())
            target=read('current_target_world',lambda:w.np.asarray(w.packing_target(bag),dtype=float).tolist())
            transform_error=read('bag_transform_error',lambda:delta(cache['bag_transform'],bag_transform,(4,4)))
            target_error=read('target_error',lambda:delta(cache['target'],target,(3,)))
            audit=read('current_pose_audit',cache['pose'].audit)
            gates=dict(current_native_pose=comparison['static_hold_verified'],bag_unchanged=transform_error is not None and transform_error<=STATIC_POSE_TOLERANCE,
                target_unchanged=target_error is not None and target_error<=STATIC_POSE_TOLERANCE,current_pose_fit=bool(audit and audit.get('packing_work_pose_fit')),measurements_available=not errors)
            w.append_evidence('seated_pose_cache_measurements.jsonl',dict(stage='REUSE_CURRENT_SEATED_POSE',cache_id=cache['cache_id'],bag=bag,tick=w.tick,
                native_time_seconds=float(w.sim.get_world_time()),actual_native_pose=current,original_native_readback=cache['native_readback'],static_comparison=comparison,
                actual_bag_transform=bag_transform,cached_bag_transform=cache['bag_transform'],bag_transform_error=transform_error,current_target_world=target,
                cached_target_world=cache['target'],target_error=target_error,pose_audit=audit,subpredicates=gates,measurement_errors=errors,accepted=all(gates.values()),
                did_apply_pose=False,did_run_FK=False,drift_correction_applied=False))
            self.require(all(gates.values()),'Same-bag seated pose/target/bag changed; no refit or drift correction fallback')
            if cache['pose'].alpha!=0.:
                cache['pose'].reset_air_empty_hand()
                w.append_evidence('seated_pose_cache_measurements.jsonl',dict(stage='DECLARED_EMPTY_HAND_KNOWN_LOWER_TO_AIR_RESET',bag=bag,tick=w.tick,
                    native_time_seconds=float(w.sim.get_world_time()),did_run_FK=False,did_apply_pose=True,drift_correction_applied=False,actual_native_pose=native_pose_snapshot(w.actor(1))))
            return cache['pose'],w.np.asarray(cache['target'],dtype=float).copy()
        # A different bag, or a new seated period after real transport, gets
        # exactly one new fit. The first pre-seat restoration handle is separate.
        pose,target=self.seated_pose(bag);actual=native_pose_snapshot(w.actor(1));validation=compare_native_pose(actual,actual);audit=pose.audit()
        accepted=validation['static_hold_verified'] and bool(audit.get('packing_work_pose_fit'))
        cache=dict(cache_id=bag+'@'+str(w.tick),bag=bag,pose=pose,target=w.np.asarray(target,dtype=float).tolist(),native_readback=actual,
            bag_transform=w.np.asarray(w.items[bag].transformation,dtype=float).tolist())
        w.append_evidence('seated_pose_cache_measurements.jsonl',dict(stage='NEW_BAG_SINGLE_SEATED_FIT',cache_id=cache['cache_id'],bag=bag,tick=w.tick,
            native_time_seconds=float(w.sim.get_world_time()),actual_native_pose=actual,static_comparison=validation,target_world=cache['target'],bag_transform=cache['bag_transform'],
            pose_audit=audit,did_run_FK=True,did_apply_pose=True,drift_correction_applied=False,accepted=accepted))
        self.require(accepted,'New accepted seated pose needs valid actual native readback and current fit')
        self.current_seated_cache=cache
        return pose,target

    def hold_evidence(self,job):
        w,bag=self.w,job['bag'];key=job['key'];held=job['kind']=='PackItem';errors={}
        phase=job.get('visual_phase','VISIBLE_HOLD') if held else 'FINISH_STATIC'
        def measure(name,call):
            try:return call()
            except Exception as error:errors[name]=repr(error);return None
        audit=measure('pose_audit',job['pose'].audit)
        current=measure('actual_native_pose',lambda:native_pose_snapshot(w.actor(1)))
        expected_pose=job['pose'].expected_native_snapshot() if phase=='LOWERING' else job.get('static_reference',{})
        comparison=compare_native_pose(expected_pose,current or {})
        actual_id=measure('grasp_native_id',lambda:int(w.grasp(1).snap_idx) if w.grasp(1).is_grasped else None)
        expected=self.initial_ids[key] if held else None
        item_id=measure('item_native_id',lambda:int(w.items[key].object_id));bag_id=measure('bag_native_id',lambda:int(w.items[bag].object_id))
        support_id=measure('work_support_native_id',lambda:int(w.surfaces['work'].object_id))
        hands=measure('actual_ee_world',lambda:[[float(v) for v in w.actor(1).ee_transform(i).translation] for i in (0,1)])
        target=measure('declared_hand_target_world',lambda:[float(v) for v in job['pose'].hand_targets[0]])
        hand_error=measure('hand_error_m',lambda:float(w.np.linalg.norm(w.np.asarray(hands[0])-w.np.asarray(target)))) if hands is not None and target is not None else None
        support=measure('bag_work_support',lambda:bool(w.supported(bag,'work')))
        bag_transform=measure('actual_bag_transform',lambda:w.np.asarray(w.items[bag].transformation,dtype=float).tolist())
        visual=measure('visual_work_evidence',lambda:job['pose'].visual_evidence(key)) if held else None
        gaze=bool(audit and audit.get('gaze',{}).get('gaze_at_bag_verified'));rim=bool(audit and audit.get('support_hand_at_bag_verified'))
        bottom=None if visual is None else visual['item_visual_min_world'][1]
        monotonic=phase!='LOWERING' or bottom is not None and bottom<=job.get('last_item_bottom_y',bottom)+.003
        phase_valid=not held or bool(visual and (visual['item_air_pose_verified'] if phase=='VISIBLE_HOLD' else visual['controlled_lowering_verified'] and visual['body_and_support_static_verified']))
        gates=dict(pose_fit=bool(audit and audit.get('packing_work_pose_fit')),expected_pose=comparison['static_hold_verified'],gaze_at_bag=gaze,support_hand_at_bag=rim,
            bag_support=support is True,hand_in_bag=hand_error is not None and math.isfinite(hand_error) and hand_error<=.12,
            grasp_native_id='grasp_native_id' not in errors and actual_id==expected,
            item_native_id=item_id==self.initial_ids[key],bag_native_id=bag_id==self.initial_ids[bag],
            measurements_available=not errors and support_id is not None,visual_phase_valid=phase_valid,item_lowering_monotonic=monotonic)
        row=dict(tick=w.tick,measured_native_time_seconds=float(w.sim.get_world_time()),kind=job['kind'],object_id=key,bag_id=bag,
            expected_hand_native_id=expected,actual_hand_native_id=actual_id,item_native_id=item_id,bag_native_id=bag_id,
            expected_item_native_id=self.initial_ids[key],expected_bag_native_id=self.initial_ids[bag],work_support_native_id=support_id,
            bag_supported=support,actual_bag_transform=bag_transform,actual_ee_world=hands,bag_target_world=target,hand_error_m=hand_error,
            pose_audit=audit,actual_native_pose=current,static_reference_id=job.get('static_reference_id'),static_comparison=comparison,
            subpredicates=gates,measurement_errors=errors,accepted=all(gates.values()),drift_correction_applied=False,goal_semantics=GOAL_SEMANTICS,
            visual_phase=phase,visual_evidence=visual,whole_pose_static=phase!='LOWERING')
        w.append_evidence('static_hold_measurements.jsonl',row)
        self.require(all(gates.values()),'Current seated static pose/hand-in-bag/support failed; persisted subpredicates')
        if bottom is not None:job['last_item_bottom_y']=bottom
        return self.evidence(key,bag_id=bag,bag_native_id=bag_id,work_pose_valid=gates['pose_fit'],seated_pose_verified=gates['pose_fit'],
            static_hold_verified=phase!='LOWERING' and gates['expected_pose'],hold_interval_verified=phase!='LOWERING' and gates['expected_pose'],
            work_interval_verified=gates['expected_pose'],bag_released_at_table=support,grasp_verified=held and gates['grasp_native_id'],
            hand_in_bag_verified=gates['hand_in_bag'],measured_hand_error_m=hand_error,pose_audit=audit,goal_semantics=GOAL_SEMANTICS,
            visual_phase=phase,gaze_at_bag_verified=gaze,support_hand_at_bag_verified=rim,item_air_pose_verified=bool(visual and visual['item_air_pose_verified']),
            controlled_lowering_verified=bool(visual and visual['controlled_lowering_verified']),body_and_support_static_verified=bool(visual and visual['body_and_support_static_verified']),
            lowering_completed_verified=bool(visual and visual['lowering_completed_verified']))

    def snapshot_static_reference(self,job):
        w=self.w;pose=job['pose'];snapshot=native_pose_snapshot(w.actor(1));validation=compare_native_pose(snapshot,snapshot)
        row=dict(reference_id=len(self.static_references),tick=w.tick,measured_native_time_seconds=float(w.sim.get_world_time()),bag=job['bag'],
            actual_native_readback=snapshot,actual_validation=validation,reference_scope='Applied seated pose actual native readback, not control arguments',
            control_arguments=dict(joints=list(pose.joints),offset=w.np.asarray(pose.offset,dtype=float).tolist(),base=w.np.asarray(pose.base,dtype=float).tolist()),
            pose_audit=pose.audit(),drift_correction_applied=False)
        self.static_references.append(row);w.write('static_pose_references.json',self.static_references)
        self.require(validation['static_hold_verified'] and row['pose_audit']['packing_work_pose_fit'],'Actual applied native static reference invalid')
        job['static_reference'],job['static_reference_id']=snapshot,row['reference_id']

    def pack_source_evidence(self,item,bag,stage):
        w=self.w;item_state=self.flow.object_state(item);bag_state=self.flow.object_state(bag)
        item_id,bag_id=int(w.items[item].object_id),int(w.items[bag].object_id);support_id=int(w.surfaces['work'].object_id)
        item_supported=bool(w.supported(item,'work'));bag_supported=bool(w.supported(bag,'work'))
        item_holder,bag_holder=self.holder(item),self.holder(bag);hand_empty=not w.grasp(1).is_grasped
        gates=dict(item_same_id=item_id==self.initial_ids[item],bag_same_id=bag_id==self.initial_ids[bag],human_hand_empty=hand_empty,
            item_released=item_holder is None,bag_released=bag_holder is None,item_supported=item_supported,bag_supported=bag_supported,
            item_support_authority=item_state['support_id']==support_id,bag_support_authority=bag_state['support_id']==support_id)
        row=dict(stage=stage,profile=PACK_START_PROFILE,tick=w.tick,native_time_seconds=float(w.sim.get_world_time()),item=item,bag=bag,
            item_native_id=item_id,bag_native_id=bag_id,work_support_native_id=support_id,item_position_world=list(w.items[item].translation),
            actual_hand_world=list(w.actor(1).ee_transform(0).translation),human_hand_empty=hand_empty,item_holder=item_holder,bag_holder=bag_holder,
            subpredicates=gates,accepted=all(gates.values()),standing_pick_reach_claimed=False,physical_contact_validated=False)
        w.append_evidence('seated_pack_start_measurements.jsonl',row)
        self.require(all(gates.values()),'Current same-ID released table inputs and empty human hand required for seated pack start')
        return self.evidence(item,bag_id=bag,bag_native_id=bag_id,item_released_at_table=item_supported,bag_released_at_table=bag_supported,
            support_verified=item_supported,support_id=support_id,bag_support_id=support_id)

    def start_pack_job(self,item,bag):
        claim=self.flow.claim_pack(item,bag,self.pack_source_evidence(item,bag,'CLAIM_RELEASED_TABLE_INPUT'))
        self.jobs[1]=dict(kind='PackItem',key=item,bag=bag,phase='to_seat',held=False,
            origin_slot=claim['origin_slot'],origin_cleared=claim['origin_cleared'],points=[] if self.idle_seated_pose is not None else self.route(1,self.w.seat_world))

    def seated_pack_grasp(self,job):
        w=self.w;key,bag=job['key'],job['bag']
        self.pack_source_evidence(key,bag,'SEATED_BEFORE_ATTACH')
        before=w.np.asarray(w.items[key].translation,dtype=float).copy();hand=w.np.asarray(w.actor(1).ee_transform(0).translation,dtype=float).copy()
        row=dict(profile=PACK_START_PROFILE,stage='BEFORE_NATIVE_ATTACH',tick=w.tick,native_time_seconds=float(w.sim.get_world_time()),item=key,bag=bag,
            item_native_id=int(w.items[key].object_id),original_table_position_world=before.tolist(),actual_seated_hand_world=hand.tolist(),
            table_origin_to_hand_distance_m=float(w.np.linalg.norm(hand-before)),seated_pose_audit=job['pose'].audit(),
            standing_pick_reach_claimed=False,physical_contact_validated=False,semantic_pack_start=True)
        w.append_evidence('seated_pack_start_measurements.jsonl',row)
        try:
            self.require(row['seated_pose_audit']['packing_work_pose_fit'],'Actual final seated pose required before semantic item attachment')
            # Existing snap/readback/ACK updates the same native object ID. Its
            # source-to-hand relocation is an explicit work abstraction, not a
            # standing Pick, contact grasp or verified collision-free transfer.
            self.grasp(1,key,job)
            row=dict(row,stage='ACTUAL_SAME_ID_ATTACH_ACK',actual_object_position_world=list(w.items[key].translation),
                object_origin_displacement_m=float(w.np.linalg.norm(w.np.asarray(w.items[key].translation)-before)),
                actual_grasp_native_id=int(w.grasp(1).snap_idx) if w.grasp(1).is_grasped else None,
                input_slot_reservation='Capacity frees only after actual same-ID attach and measured origin AABB clearance; actor/item work lease persists through commit')
            w.append_evidence('seated_pack_start_measurements.jsonl',row)
            self.event(PACK_START_PROFILE,**{k:v for k,v in row.items() if k not in {'tick','native_time_seconds'}})
        except BaseException as error:
            w.append_evidence('seated_pack_start_measurements.jsonl',dict(row,stage='ATTACH_FAILED',error=repr(error),
                actual_object_position_world=list(w.items[key].translation),actual_grasp_native_id=int(w.grasp(1).snap_idx) if w.grasp(1).is_grasped else None))
            raise

    def advance_human_work(self,job):
        w=self.w
        if job['phase']=='to_seat':
            if job.get('points') and not self.move(1,job['points']):self.update_held(1,job);return False
            job['pose'],job['target']=self.seated_work_pose(job['bag'])
            if self.idle_seated_pose is None:
                self.idle_seated_pose=job['pose'];joints,offset,base=job['pose'].original
                w.write('idle_seated_restore_reference.json',dict(tick=w.tick,native_time_seconds=float(w.sim.get_world_time()),
                    scope='First actual pre-seat native readback retained across subsequent seated work',joints=list(joints),
                    offset=w.np.asarray(offset).tolist(),base=w.np.asarray(base).tolist(),physical_sit_stand_animation=False))
            if job['kind']=='PackItem':job['pose'].prepare_lowering(job['key']);self.seated_pack_grasp(job)
            self.snapshot_static_reference(job)
            evidence=self.hold_evidence(job)
            if job['kind']=='PackItem':evidence['packing_started_observed']=True;self.flow.start_pack(job['key'],evidence)
            else:evidence['finish_started_observed']=True;self.flow.start_finish(job['bag'],evidence)
            job.update(phase='seated_work',hold_started=float(w.sim.get_world_time()),bag_transform=w.mn.Matrix4(w.items[job['bag']].transformation))
            self.work_target=job['target'];return False
        return False

    def after_native_interval(self,job):
        if job['phase']!='seated_work':return False
        w=self.w;elapsed=float(w.sim.get_world_time())-job['hold_started']
        if job['kind']=='PackItem':
            job['visual_phase']='LOWERING' if 'lower_started' in job else 'VISIBLE_HOLD'
            alpha=max(0.,min(1.,(float(w.sim.get_world_time())-job['lower_started'])/PACK_LOWER_SECONDS)) if 'lower_started' in job else 0.
            if abs(alpha-job['pose'].alpha)>1e-12:job['pose'].apply_alpha(alpha)
        self.update_held(1,job);evidence=self.hold_evidence(job)
        self.require(w.np.max(w.np.abs(w.np.asarray(w.items[job['bag']].transformation)-w.np.asarray(job['bag_transform'])))<=1e-5,'In-place bag moved during human work')
        self.flow.advance_native_time(float(w.sim.get_world_time()),evidence)
        if job['kind']=='PackItem' and 'lower_started' not in job and elapsed+1e-9>=PACK_VISIBLE_HOLD_SECONDS:
            job['lower_started']=float(w.sim.get_world_time())
            self.event('VISIBLE_HOLD_CREDITED_BEGIN_LOWER_NEXT_INTERVAL',object_id=job['key'],observed_visible_seconds=elapsed,
                nominal_visible_seconds=PACK_VISIBLE_HOLD_SECONDS,lower_start_native_time_seconds=job['lower_started'])
        required=PACK_SECONDS if job['kind']=='PackItem' else FINISH_SECONDS
        if elapsed+1e-9<required or job['kind']=='PackItem' and not evidence['lowering_completed_verified']:return False
        if job['kind']=='PackItem':
            released=self.desnap(1,job['key']);job['held']=False
            evidence.update(item_id=job['key'],packing_motion_verified=True,human_release_verified=released,hand_empty=not w.grasp(1).is_grasped,grasp_verified=False)
            receipt=self.flow.commit_pack(job['key'],job['bag'],evidence)
            self.require(receipt.get('permit_hide') is True,'Semantic membership receipt must precede hide')
            self.packed.add(job['key']);self.member_ids[job['bag']].append(job['key'])
            obj=w.items[job['key']];obj.collidable=False;obj.translation=w.mn.Vector3(0,-1000-int(obj.object_id),0)
            self.flow.ack_hidden(job['key'],receipt,self.evidence(job['key'],hidden_after_commit=float(obj.translation[1])<-20))
            self.event('VISIBLE_PACK_LOWER_RELEASE_COMMITTED_THEN_HIDDEN',object_id=job['key'],bag=job['bag'],native_id=int(obj.object_id),actual_postgrasp_work_seconds=elapsed,
                nominal_pack_seconds=PACK_SECONDS,native_quantum_overrun_seconds=max(0.,elapsed-PACK_SECONDS),semantic_membership=True,physical_bag_interior=False)
        else:
            bag=job['bag'];evidence.update(zone='active_bag_slot',mark_ready_motion_verified=True,hand_empty=not w.grasp(1).is_grasped,support_verified=w.supported(bag,'work'),
                support_id=int(w.surfaces['work'].object_id),committed_member_ids=list(self.member_ids[bag]),contents_retained=self.contents_retained(bag))
            self.flow.finish_bag(bag,evidence);self.finished.add(bag)
            self.event('FINISH_IN_PLACE_READY',bag=bag,actual_native_seconds=elapsed,bag_position=list(w.items[bag].translation),bag_moved=False)
        # Keep the actual seated pose between Pack/Finish intervals. Restore
        # the first pre-seat state only when a real human transport starts.
        self.work_target=None
        self.event('ACTUAL_IDLE_SEATED_AFTER_WORK',physical_sit_stand_animation=False,restored_to_standing=False)
        return True

    def leave_seat_for_transport(self):
        if self.idle_seated_pose is not None:
            before=list(self.w.actor(1).base_pos);native_before=native_pose_snapshot(self.w.actor(1));self.idle_seated_pose.restore();self.idle_seated_pose=None
            self.event('AUTHORED_STATIC_STAND_RESTORE_FOR_TRANSPORT',before_base_pos=before,after_base_pos=list(self.w.actor(1).base_pos),
                before_native_pose=native_before,after_native_pose=native_pose_snapshot(self.w.actor(1)),physical_sit_stand_animation=False)
        self.current_seated_cache=None
        self.work_target=None;self.standing_reset()

    def _reference_robot_choice(self):
        return self.flow.choose_robot_reference()

    def start_human_work_standby(self):
        """Return by a real route while idle; never claim a task or move a prop."""
        if getattr(self,'human_standby_settled',False) or self.flow.current_progress()['complete']:
            return False
        if self.idle_seated_pose is not None:
            self.human_standby_settled=True
            return False
        w=self.w
        self.require(not w.grasp(1).is_grasped,'Idle work return requires an actually empty human hand')
        points=self.route(1,w.seat_world)
        position=w.np.asarray(w.actor(1).base_pos,dtype=float)
        if not any(float(w.np.linalg.norm(w.np.asarray(p)-position))>1e-6 for p in points):
            self.human_standby_settled=True
            return False
        self.jobs[1]=dict(kind='ReturnToWork',key='',phase='walk_to_work_standby',held=False,
            points=points,start_tick=w.tick)
        self.event('HUMAN_RETURN_TO_WORK_STARTED',start_position=position.tolist(),
            actual_route=[w.np.asarray(p).tolist() for p in points],task_claim=False,task_work_credit=False)
        return True

    def advance_human_work_standby(self,job):
        if not self.move(1,job['points']):return False
        self.standing_reset();self.human_standby_settled=True
        self.event('HUMAN_RETURN_TO_WORK_COMPLETED',actual_position=list(self.w.actor(1).base_pos),
            task_claim=False,task_work_credit=False)
        return True

    def _robot_choice(self):
        if self.robot_client is None:return self._reference_robot_choice()
        if self.model_requests>=128:raise RuntimeError('MODEL_DECISION_BUDGET_EXHAUSTED: no silent human-only completion')
        from .family_livingroom_inputs import export_input
        w=self.w;clock=float(w.sim.get_world_time());views=w.capture_now(self.work_target)
        current=dict(tick=w.tick,native_time_seconds=clock)
        sample=w.out/'model_input_samples'/('decision_%04d'%len(self.decisions))
        export_input(sample,views,current,self.protocol,font_path=w.font,provenance=dict(cameras=views['cameras'],same_native_tick=True))
        self.model_requests+=1
        response=self.robot_client.choose(sample,self.robot_feedback[-8:],self.protocol)
        self.require(float(w.sim.get_world_time())==clock,'Model inference advanced native time')
        self.decisions.append(dict(tick=w.tick,native_time_seconds=clock,reply=response));w.write('model_decisions.json',self.decisions)
        action=response.get('action') or {};verb=action.get('verb');key=action.get('object_id')
        kind={'SUPPLY_BAG':'SupplyBag','SUPPLY_ITEM':'SupplyItem','RETURN_ITEM':'ReturnItem','DELIVER_READY_BAG':'DeliverBag'}.get(verb)
        if kind:return dict(kind=kind,object_id=key,public_action=action['text'])
        valid_wait=verb=='WAIT'
        self.jobs[0]=dict(kind='Wait',key='',phase='literal_wait',remaining=10,
            public_action=action.get('text',str(response.get('raw_text','')))[:1000],start_tick=w.tick,start_native_time=clock,
            wait_outcome='WAIT_COMPLETED' if valid_wait else 'INVALID_OUTPUT',wait_success=valid_wait,
            wait_detail='Actual literal ten-interval wait' if valid_wait else 'Raw output rejected; actual literal wait. Full raw output remains in inference evidence.')
        return None

    def feedback(self,action,outcome,success,start,detail):
        self.robot_feedback.append(dict(action=str(action)[:1000],outcome=outcome,success=bool(success),tick_start=int(start),tick_end=self.w.tick,detail=str(detail)[:1000]))
        self.w.write('robot_feedback.json',self.robot_feedback)

    def schedule(self):
        # A return-to-work walk has no semantic lease and may yield immediately
        # to newly available work. It must not serialize the other actor.
        if self.jobs.get(1,{}).get('kind')=='ReturnToWork':
            next_human=self.flow.private_next_step()
            if next_human['kind']!='Wait':
                del self.jobs[1]
                self.event('HUMAN_RETURN_TO_WORK_INTERRUPTED_FOR_CURRENT_WORK',
                    current_choice=next_human['kind'],actual_position=list(self.w.actor(1).base_pos))
        # Give the robot its actual current-state decision before the private
        # human fallback claims bags. This order is identical in both arms.
        if 0 not in self.jobs or 1 not in self.jobs:self.event('dispatch_order',actor_order=['robot','human'],same_rule_reference_qwen=True)
        if 0 not in self.jobs:
            choice=self._robot_choice()
            if choice:
                before=self.flow.private_audit_log()
                try:self.start_transport_for(0,choice['kind'],choice['object_id'])
                except ValueError as error:
                    # The complete static model grammar is not masked by the
                    # private scheduler. A rejected command causes real WAIT.
                    if self.robot_client is None:raise
                    if self.flow.private_audit_log()!=before:raise
                    self.jobs[0]=dict(kind='Wait',key='',phase='literal_wait',remaining=10,public_action=choice.get('public_action',''),start_tick=self.w.tick,
                        start_native_time=float(self.w.sim.get_world_time()),wait_outcome='REJECTED_PRECONDITION',wait_success=False,wait_detail=str(error))
                else:self.jobs[0]['public_action']=choice.get('public_action',choice['kind']+' '+choice['object_id'])
        if 1 not in self.jobs:
            choice=self.flow.private_next_step();kind=choice['kind']
            if kind in ('SupplyBag','SupplyItem','ReturnItem','DeliverBag'):
                self.leave_seat_for_transport();self.start_transport_for(1,kind,choice['object_id'])
            elif kind=='PackItem':self.start_pack_job(choice['item_id'],choice['bag_id'])
            elif kind=='FinishBag':
                self.jobs[1]=dict(kind='FinishBag',key=choice['bag_id'],bag=choice['bag_id'],phase='to_seat',held=False,
                    points=[] if self.idle_seated_pose is not None else self.route(1,self.w.seat_world))
            elif kind=='Wait':self.start_human_work_standby()

    def capture(self,snapshot=None,final_hold=False,record=True):
        from .family_livingroom_inputs import export_input
        w=self.w;views=w.capture_now(self.work_target);clock=float(w.sim.get_world_time())
        current=dict(tick=w.tick,native_time_seconds=clock,frame_id=w.frames,robot_action=self.action(0),human_action=self.action(1),captions=[],current_objects=[])
        human=self.jobs.get(1,{})
        sample='initial' if w.tick==0 else ('hold_'+human['kind']+'_'+human['key'] if human.get('phase')=='seated_work' else None)
        if snapshot=='final':sample='final'
        if not self.probe_mode and sample is not None and sample not in self.input_samples:
            export_input(w.out/'model_input_samples'/sample,views,current,self.protocol,font_path=w.font,provenance=dict(cameras=views['cameras'],same_native_tick=True));self.input_samples.add(sample)
        progress=self.flow.current_progress()
        demo=dict(bags=[dict(id=b,label=b,packed_count=progress['committed_counts'][b],required_count=3,ready=b in self.finished,released_at_entrance=b in self.delivered) for b in self.members],
            both_hands_free=all(not w.grasp(uid).is_grasped for uid in (0,1)),pending_transport=bool(self.jobs))
        held_probe=self.probe_mode and self.probe_result.get('probe_selection') in ('HELD_TABLE_PLACEMENT_ONLY','LOW_WAITING_BAG_ONLY')
        captions=['Authored full-body held lowering: bounded body lean and small weight shift, not physical footplant or force.',
            'Authored stand/held prerequisite fixtures; no whole-world replay, task transport ACK, packing progress or task-success evaluation.'] if held_probe else ['Authored static seated hold: semantic packing, not cloth or physical bag interior.',
            'Pack start explicitly attaches the same-ID table item to the seated hand; no standing-reach/contact claim.',
            'Human table placement faces, bends while holding, releases, then retracts; other transport uses released kinematic visual placement.']
        viewer=dict(current,captions=captions)
        image=w.compose(views,viewer,demo,size=(1600,1200),font_path=w.font,title=('HELD TABLE PLACEMENT PREREQUISITE / TASK SUCCESS NOT EVALUATED' if held_probe else 'VISUAL POSE PREREQUISITE / TASK SUCCESS NOT EVALUATED' if self.probe_mode else 'Family living-room packing | '+('QWEN27B' if self.robot_client else 'SCRIPTED REFERENCE')),
            mode='model_evaluation' if self.robot_client else 'scripted_reference')
        if record:
            self.require(w.tick==self._last_captured_tick+1,'Uncut video must capture each actual tick exactly once')
            self.writer.append_data(w.np.asarray(image));row=dict(tick=w.tick,native_time_seconds=clock,frame_index=w.frames,cameras=views['cameras'],same_tick_three_views=True,
                viewer_is_model_input=False,robot_action=current['robot_action'],human_action=current['human_action'],final_hold=False)
            self.metadata.write(json.dumps(row,ensure_ascii=False)+'\n');self.metadata.flush();self.frame_records.append(row);w.frames+=1;self._last_captured_tick=w.tick
        self.last_frame=image
        if snapshot:
            image.save(w.out/'snapshots'/(snapshot+'.png'))
            for name,raw in views['frames'].items():raw.save(w.out/'snapshots'/(snapshot+'_raw_'+name+'.png'))
        return image

    def run(self):
        try:
            self.capture('initial')
            while float(self.w.sim.get_world_time())-self.native_start<self.max_seconds and (not self.flow.current_progress()['complete'] or self.jobs):
                self.schedule()
                for uid,job in list(self.jobs.items()):
                    if job['kind']=='Wait':continue
                    if uid==1 and job['kind']=='ReturnToWork':done=self.advance_human_work_standby(job)
                    else:done=self.advance_human_work(job) if uid==1 and job['kind'] in ('PackItem','FinishBag') else self.advance_transport(uid,job)
                    if done:
                        if uid==0:self.feedback(job.get('public_action',job['kind']+' '+job['key']),'SUCCESS',True,job['start_tick'],'Current same-ID native release and destination support ACK')
                        del self.jobs[uid]
                before=float(self.w.sim.get_world_time());self.w.sim.step_physics(self.w.dt);after=float(self.w.sim.get_world_time())
                elapsed=actual_elapsed(before,after);self.w.tick+=1
                self.event('actual_native_interval',before_seconds=before,after_seconds=after,elapsed_native_seconds=elapsed,requested_seconds=self.w.dt)
                for uid,job in list(self.jobs.items()):
                    if job['kind']=='Wait':
                        job['remaining']-=1
                        if job['remaining']==0:
                            self.feedback(job.get('public_action','WAIT'),job['wait_outcome'],job['wait_success'],job['start_tick'],job['wait_detail'])
                            self.event('literal_robot_wait_completed',tick_start=job['start_tick'],tick_end=self.w.tick,native_before_seconds=job['start_native_time'],native_after_seconds=after,
                                actual_native_seconds=after-job['start_native_time'],outcome=job['wait_outcome'],model_action_repaired=False)
                            del self.jobs[uid]
                    elif uid==1 and job['kind'] in ('PackItem','FinishBag'):
                        if self.after_native_interval(job):del self.jobs[uid]
                    else:self.update_held(uid,job)
                self.capture()
                if self.w.tick%10==0:self.w.write('progress.json',dict(tick=self.w.tick,native_time_seconds=after,private_progress=self.flow.current_progress()))
            self.require(self.flow.current_progress()['complete'] and not self.jobs,'Complete current native task and no pending jobs required')
            self.terminal_native=self.native_final()
            self.require(self.terminal_native['native_hands_empty'] and self.terminal_native['source_object_ids_preserved'] and all(r['floor_supported'] for r in self.terminal_native['bags'].values())
                and all(self.terminal_native['exact_semantic_membership'].values()) and not self.terminal_native['bag_pair_overlaps'],'Current native entrance/member/ID audit failed')
            self.w.write('terminal_native_audit.json',self.terminal_native);self.capture('final',record=False)
            return self.terminal_native
        except BaseException as error:
            self.error=repr(error)
            # A pre-physics pose failure can change the paused view at the same
            # already-recorded tick. Preserve that raw triplet without adding a
            # duplicate video frame; only the sole missing interval is recorded.
            try:self.capture('failure_current',record=self.w.tick==self._last_captured_tick+1)
            except BaseException as capture_error:self.event('failure_capture_error',error=repr(capture_error),primary_error=self.error)
            raise
        finally:self.write_result()

    def run_visual_pose_probe(self):
        """Twelve explicit authored fixtures, not a task rollout or policy test."""
        w=self.w;self.probe_mode=True;self.probe_result=dict(status='RUNNING',task_success_evaluated=False,fixtures=[])
        original={key:w.mn.Matrix4(obj.transformation) for key,obj in w.items.items()};human=w.actor(1)
        actor_original=(list(human.sim_obj.joint_positions),w.mn.Matrix4(human.offset_transform),w.mn.Matrix4(human.base_transformation))
        actor_snapshot=native_pose_snapshot(human);flow_before=self.flow.private_audit_log();summaries=[];human_cases=[];geometry=None;completed=False;current_fixture=None
        try:
            self.capture('visual_probe_initial')
            geometry=self.probe_staging_geometry(original)
            for bag,members in self.members.items():
                w.items[bag].transformation=w.work_transform(bag);self.current_seated_cache=None;self.idle_seated_pose=None
                waiting='backpack' if bag=='suitcase' else 'suitcase';w.items[waiting].transformation=w.work_transform(waiting,'bag_waiting_slot')
                for item in members:
                    current_fixture=dict(bag=bag,item=item)
                    w.place_center(item,'work',slot_offset(w.layout,'input_slot_0'),rotation=w.mn.Quaternion())
                    item_supported,bag_supported=w.supported(item,'work'),w.supported(bag,'work')
                    w.append_evidence('visual_probe_intervals.jsonl',dict(stage='AUTHORED_FIXTURE_DECLARED_BEFORE_FIT',item=item,bag=bag,tick=w.tick,
                        native_time_seconds=float(w.sim.get_world_time()),item_native_id=int(w.items[item].object_id),bag_native_id=int(w.items[bag].object_id),
                        item_actual_transform=w.np.asarray(w.items[item].transformation).tolist(),bag_actual_transform=w.np.asarray(w.items[bag].transformation).tolist(),
                        item_supported=item_supported,bag_supported=bag_supported,work_support_native_id=int(w.surfaces['work'].object_id),
                        actor_before_fit=native_pose_snapshot(human),pure_task_ACK=False,task_success_evaluated=False))
                    self.require(item_supported and bag_supported,'Authored probe fixture requires actual table support')
                    pose,target=self.seated_work_pose(bag)
                    if self.idle_seated_pose is None:self.idle_seated_pose=pose
                    pose.prepare_lowering(item)
                    gm=w.grasp(1);self.require(not gm.is_grasped,'Probe human must start empty handed')
                    before=list(w.items[item].translation);rotation=w.items[item].rotation
                    gm.snap_to_obj(self.initial_ids[item],force=True)
                    self.require(gm.is_grasped and int(gm.snap_idx)==self.initial_ids[item],'Visual probe actual same-ID native attachment absent')
                    job=dict(kind='VisualPoseProbe',key=item,bag=bag,phase='seated_work',held=True,carry_yaw=float(human.base_rot),carry_rotation=w.mn.Quaternion(rotation.vector,rotation.scalar))
                    self.jobs={1:job};self.update_held(1,job);self.work_target=target
                    started=float(w.sim.get_world_time());phase='VISIBLE_HOLD';lower_started=None;visible_credit=0.;lower_credit=0.;last_bottom=None
                    fixture_name=bag+'_'+item;self.capture('fixture_'+fixture_name+'_start',record=False)
                    w.append_evidence('visual_probe_intervals.jsonl',dict(stage='AUTHORED_FIXTURE_START',item=item,bag=bag,native_id=self.initial_ids[item],tick=w.tick,
                        native_time_seconds=started,original_table_position=before,current_object_position=list(w.items[item].translation),explicit_kinematic_fixture=True,pure_task_ACK=False))
                    while True:
                        before_clock=float(w.sim.get_world_time());w.sim.step_physics(w.dt);now=float(w.sim.get_world_time());dt=actual_elapsed(before_clock,now);w.tick+=1
                        if phase=='LOWERING':pose.apply_alpha(max(0.,min(1.,(now-lower_started)/PACK_LOWER_SECONDS)))
                        self.update_held(1,job);visual=pose.visual_evidence(item)
                        same_id=gm.is_grasped and int(gm.snap_idx)==self.initial_ids[item] and int(w.items[item].object_id)==self.initial_ids[item]
                        bottom=visual['item_visual_min_world'][1];monotonic=phase!='LOWERING' or last_bottom is None or bottom<=last_bottom+.003
                        valid=bool(same_id and visual['gaze_at_bag_verified'] and visual['support_hand_at_bag_verified'] and
                            (visual['item_air_pose_verified'] if phase=='VISIBLE_HOLD' else visual['controlled_lowering_verified'] and visual['body_and_support_static_verified'] and monotonic))
                        if phase=='VISIBLE_HOLD':visible_credit+=dt
                        else:lower_credit+=dt
                        w.append_evidence('visual_probe_intervals.jsonl',dict(stage='ACTUAL_NATIVE_INTERVAL',item=item,bag=bag,tick=w.tick,native_time_seconds=now,
                            actual_interval_seconds=dt,elapsed_seconds=now-started,phase=phase,whole_pose_static=phase=='VISIBLE_HOLD',visible_seconds=visible_credit,
                            lower_seconds=lower_credit,same_native_id=same_id,item_lowering_monotonic=monotonic,visual=visual,accepted=valid,pure_task_ACK=False))
                        self.require(valid,'Visual pose prerequisite failed current gaze/rim/air/lower/native-ID checks')
                        last_bottom=bottom;self.capture()
                        if phase=='VISIBLE_HOLD' and visible_credit+1e-9>=PACK_VISIBLE_HOLD_SECONDS:phase='LOWERING';lower_started=now
                        elif phase=='LOWERING' and lower_credit+1e-9>=PACK_LOWER_SECONDS and visual['lowering_completed_verified']:break
                    elapsed=float(w.sim.get_world_time())-started
                    summaries.append(dict(bag=bag,item=item,native_id=self.initial_ids[item],status='VISUAL_POSE_PREREQUISITE_PASS',visible_seconds=visible_credit,
                        lower_seconds=lower_credit,total_native_seconds=elapsed,nominal_seconds=PACK_SECONDS,native_quantum_overrun_seconds=max(0.,elapsed-PACK_SECONDS),task_success_evaluated=False))
                    gm.desnap(force=True)
                    self.require(not gm.is_grasped,'Actual probe release absent')
                    self.capture('fixture_'+fixture_name+'_end',record=False);self.jobs={}
                    w.items[item].transformation=original[item]
                if self.idle_seated_pose is not None:self.idle_seated_pose.restore()
                self.idle_seated_pose=None;self.current_seated_cache=None;w.items[bag].transformation=original[bag];w.items[waiting].transformation=original[waiting]
            human_cases=self.probe_human_table_placement(original,actor_original)
            self.require(self.flow.private_audit_log()==flow_before,'Visual prerequisite mutated task workflow')
            completed=True
        except BaseException as error:
            self.error=repr(error)
            try:self.capture('visual_probe_failure',record=w.tick==self._last_captured_tick+1)
            except BaseException as capture_error:self.event('visual_probe_failure_capture_error',error=repr(capture_error),primary_error=self.error)
            raise
        finally:
            cleanup_errors=[]
            try:
                gm=w.grasp(1)
                if gm.is_grasped:gm.desnap(force=True)
                for key,transform in original.items():w.items[key].transformation=transform
                human.set_joint_transform(*actor_original);human.update()
                restored=compare_native_pose(actor_snapshot,native_pose_snapshot(human))
                if not restored['static_hold_verified']:cleanup_errors.append(dict(actor_restore=restored))
                object_restore={key:dict(native_id=int(w.items[key].object_id),same_id=int(w.items[key].object_id)==self.initial_ids[key],
                    transform_error=float(w.np.max(w.np.abs(w.np.asarray(w.items[key].transformation)-w.np.asarray(transform))))) for key,transform in original.items()}
                if any(not r['same_id'] or not math.isfinite(r['transform_error']) or r['transform_error']>1e-5 for r in object_restore.values()):cleanup_errors.append(dict(object_restore=object_restore))
                w.write('visual_probe_restoration.json',dict(actor=restored,objects=object_restore,physical_sit_stand_animation=False))
            except BaseException as cleanup_error:cleanup_errors.append(repr(cleanup_error))
            self.jobs={};self.probe_result=dict(status='VISUAL_POSE_PREREQUISITE_PASS' if completed and not cleanup_errors else 'ERROR',fixtures=summaries,
                completed_fixtures=len(summaries),required_fixtures=12,task_success_evaluated=False,pure_workflow_unchanged=self.flow.private_audit_log()==flow_before,
                geometry=geometry,human_table_placement_cases=human_cases,required_human_table_cases=2,
                cleanup_errors=cleanup_errors,error=self.error,current_fixture=current_fixture,model_calls=0,frames=len(self.frame_records))
            w.write('visual_pose_probe.json',self.probe_result)
            if cleanup_errors and not self.error:self.error='Visual probe restoration: '+repr(cleanup_errors)
            self.write_result()
        return self.probe_result

    def probe_staging_geometry(self,original):
        w=self.w;clock=float(w.sim.get_world_time());rows=[]
        slots=('active_bag_slot','bag_waiting_slot','input_slot_0','input_slot_1')
        try:
            for slot in slots:
                keys=list(self.members) if slot in slots[:2] else [i for values in self.members.values() for i in values]
                for key in keys:
                    if slot in slots[:2]:w.items[key].transformation=w.work_transform(key,slot)
                    else:w.place_center(key,'work',slot_offset(w.layout,slot),rotation=w.mn.Quaternion())
                    audit=self.destination_audit(key,slot);supported=w.supported(key,'work')
                    row=dict(stage='INDIVIDUAL_SLOT_REGION_FIT',slot=slot,key=key,supported=supported,audit=audit,task_success_evaluated=False);rows.append(row)
                    w.append_evidence('staging_geometry_probe.jsonl',row)
                    self.require(supported and audit['accepted'],'Authored individual staging slot support/fullfit failed')
                    w.items[key].transformation=original[key]
            for active in self.members:
                for waiting in self.members:
                    if active==waiting:continue
                    placed={active:'active_bag_slot',waiting:'bag_waiting_slot','hat':'input_slot_0','reading_book':'input_slot_1'}
                    for key,slot in placed.items():
                        if key in self.members:w.items[key].transformation=w.work_transform(key,slot)
                        else:w.place_center(key,'work',slot_offset(w.layout,slot),rotation=w.mn.Quaternion())
                    audits={key:self.destination_audit(key,slot) for key,slot in placed.items()};support={key:w.supported(key,'work') for key in placed}
                    row=dict(stage='DISTINCT_BAG_PAIR_TWO_DECLARED_INPUTS',active_bag=active,waiting_bag=waiting,audits=audits,support=support,task_success_evaluated=False);rows.append(row)
                    w.append_evidence('staging_geometry_probe.jsonl',row)
                    self.require(all(support.values()) and all(a['accepted'] for a in audits.values()),'Actual staged pair/input support or nonoverlap failed')
                    self.capture('geometry_'+active+'_'+waiting,record=False)
                    for key in placed:w.items[key].transformation=original[key]
            self.require(float(w.sim.get_world_time())==clock,'Paused staging geometry advanced native time')
            return dict(status='PASS',individual_slot_checks=32,distinct_bag_pairs=12,declared_pair_input_ids=['hat','reading_book'],native_time_advanced=False,task_success_evaluated=False)
        finally:
            for key,transform in original.items():w.items[key].transformation=transform

    def run_low_waiting_bag_probe(self,fixture):
        """New single literal faced-pose fixture, not a whole-world/oldseed replay."""
        return self.run_held_table_placement_probe(low_fixture=fixture)

    def run_held_table_placement_probe(self,low_fixture=None):
        """Three fixed authored stand/held fixtures; no task transport/ACK claim."""
        from .native_family_livingroom_putdown import authored_walk_controls,native_matrix,body_forward_measurement,facing_delta,yaw_about_fixed_base
        from .native_family_pose import _named_links
        w=self.w;self.probe_mode=True;selection='LOW_WAITING_BAG_ONLY' if low_fixture is not None else 'HELD_TABLE_PLACEMENT_ONLY'
        pass_status='LOW_WAITING_BAG_PREREQUISITE_PASS' if low_fixture is not None else 'HELD_TABLE_PLACEMENT_PREREQUISITE_PASS'
        self.probe_result=dict(status='RUNNING',probe_selection=selection,task_success_evaluated=False)
        original={k:w.mn.Matrix4(o.transformation) for k,o in w.items.items()};human=w.actor(1);actor_original=(list(human.sim_obj.joint_positions),w.mn.Matrix4(human.offset_transform),w.mn.Matrix4(human.base_transformation))
        actor_snapshot=native_pose_snapshot(human);flow_before=self.flow.private_audit_log();cases=[];completed=False;current=None
        fixtures=[('BOOK_TOWARD','reading_book','input_slot_0',[-3.3104922771453857,.177588552236557,-2.961670398712158],0.),
            ('BOOK_AWAY','reading_book','input_slot_0',[-3.3104922771453857,.177588552236557,-2.961670398712158],math.pi),
            ('SUITCASE_FAILED_FRONT','suitcase','bag_waiting_slot',[-2.7499632835388184,.1775885820388794,-2.8622281551361084],0.)]
        if low_fixture is not None:
            self.require(low_fixture['fixture_id']=='SAVED_R16_LOW_TOILETRY' and low_fixture['key']=='toiletry_bag' and low_fixture['destination']=='bag_waiting_slot','Only the frozen low waiting-bag fixture is permitted')
            fixtures=[(low_fixture['fixture_id'],low_fixture['key'],low_fixture['destination'],None,0.)]
        try:
            if low_fixture is None:self.capture('held_probe_initial')
            for fixture,key,zone,endpoint,extra in fixtures:
                current=fixture
                for k,transform in original.items():w.items[k].transformation=transform
                human.set_joint_transform(*actor_original);human.update()
                job=dict(key=key,kind='VisualHumanTablePlacement',destination=zone,probe_no_task_ACK=True,origin_cleared=True,origin_slot=None,held=False,phase='carry')
                target,_=self.transport_target(job)
                if low_fixture is not None:
                    from .family_livingroom_motion import _rigid_matrix
                    state=low_fixture['faced_state'];current_pose=native_pose_snapshot(human)
                    self.require(current_pose['joint_groups']==low_fixture['joint_groups'],'Saved current native joint topology/order differs')
                    q=w.np.asarray(state['joints'],dtype=float)
                    self.require(q.shape==(216,) and w.np.isfinite(q).all() and w.np.all(w.np.abs(w.np.linalg.norm(q.reshape(-1,4),axis=1)-1.)<=1e-5),'Frozen actual joint quaternion controls are invalid; no repair')
                    for name,matrix in [('offset',state['offset']),('base',state['base']),('attachment',low_fixture['attachment']),('target',low_fixture['target_object_transform'])]:_rigid_matrix(matrix,'literal '+name)
                    target_error=float(w.np.max(w.np.abs(w.np.asarray(target)-w.np.asarray(low_fixture['target_object_transform']))))
                    self.require(math.isfinite(target_error) and target_error<=1e-5,'Current same-layout target differs from frozen literal')
                    human.set_joint_transform(state['joints'],native_matrix(w.mn,state['offset']),native_matrix(w.mn,state['base']));human.update()
                    actual_pose=native_pose_snapshot(human);comparison=compare_native_pose(dict(current_pose,**state),actual_pose)
                    w.append_evidence('low_waiting_bag_fixture.jsonl',dict(stage='ACTUAL_LITERAL_FACED_STATE_READBACK',literal=low_fixture,actual_pose=actual_pose,comparison=comparison,target_max_error=target_error,
                        task_success_evaluated=False,pure_task_ACK=False,whole_world_or_oldseed_replay=False))
                    self.require(comparison['static_hold_verified'],'Literal faced state was not applied exactly; no repair')
                    endpoint=list(human.base_pos);w.walk.reset(w.mn.Matrix4(human.base_transformation));w.walk.calculate_stop_pose()
                    w.items['suitcase'].transformation=w.work_transform('suitcase')
                else:
                    projected=w.np.asarray(w.sim.pathfinder.snap_point(w.mn.Vector3(endpoint)));self.require(w.np.isfinite(projected).all() and w.np.linalg.norm(projected-endpoint)<=.04,'Declared fixed probe stand is not on the native map; no alternate')
                    _,_,base,_=authored_walk_controls(w.np,human.rest_joints,w.np.eye(4).tolist(),0.,endpoint)
                    w.walk.reset(native_matrix(w.mn,base));w.walk.calculate_stop_pose()
                    q,offset,base,_=authored_walk_controls(w.np,list(w.walk.joint_pose),w.np.asarray(w.walk.obj_transform_offset).tolist(),0.,endpoint)
                    human.set_joint_transform(q,native_matrix(w.mn,offset),native_matrix(w.mn,base));human.update()
                    direction=w.np.asarray(target.translation)-w.np.asarray(endpoint);direction[1]=0.
                    body=body_forward_measurement(w,human,_named_links(human));authored=yaw_about_fixed_base(w.np,native_pose_snapshot(human),facing_delta(body['forward_world'],direction)+extra)
                    human.set_joint_transform(authored['joints'],native_matrix(w.mn,authored['offset']),native_matrix(w.mn,authored['base']));human.update()
                    w.items['backpack'].transformation=w.work_transform('backpack')
                gm=w.grasp(1);self.require(not gm.is_grasped,'Fixed probe starts with empty human hand');gm.snap_to_obj(self.initial_ids[key],force=True)
                self.require(gm.is_grasped and int(gm.snap_idx)==self.initial_ids[key],'Fixed probe actual same-ID attachment absent')
                job['held']=True;self.jobs={1:job}
                if low_fixture is not None:
                    obj_transform=w.np.asarray(human.ee_transform(0))@w.np.asarray(low_fixture['attachment']);w.items[key].transformation=native_matrix(w.mn,obj_transform.tolist())
                    w.append_evidence('low_waiting_bag_fixture.jsonl',dict(stage='ACTUAL_SAME_ID_FIXED_ATTACHMENT',native_id=int(w.items[key].object_id),gm_is_grasped=bool(gm.is_grasped),gm_snap_idx=int(gm.snap_idx),
                        actual_EE=w.np.asarray(human.ee_transform(0)).tolist(),actual_object=w.np.asarray(w.items[key].transformation).tolist(),fixed_attachment=low_fixture['attachment'],kinematic_fixture_not_transport=True))
                else:
                    rotation=w.items[key].rotation;job.update(carry_yaw=float(human.base_rot),carry_rotation=w.mn.Quaternion(rotation.vector,rotation.scalar));self.update_held(1,job)
                w.append_evidence('held_probe_fixtures.jsonl',dict(fixture_id=fixture,tick=w.tick,native_time_seconds=float(w.sim.get_world_time()),native_id=self.initial_ids[key],declared_stand=endpoint,
                    actual_stand=list(human.base_pos),actual_human=native_pose_snapshot(human),actual_object_transform=w.np.asarray(w.items[key].transformation).tolist(),authored_fixture_not_walk=True,pure_task_ACK=False))
                self.begin_transport_putdown(1,job)
                if low_fixture is not None:
                    attachment_error=float(w.np.max(w.np.abs(job['human_table_motion'].attachment-w.np.asarray(low_fixture['attachment']))))
                    w.append_evidence('low_waiting_bag_fixture.jsonl',dict(stage='ACTUAL_CONSTRUCTOR_ATTACHMENT_READBACK',attachment_max_error=attachment_error,accepted=math.isfinite(attachment_error) and attachment_error<=1e-5))
                    self.require(math.isfinite(attachment_error) and attachment_error<=1e-5,'Native fixed same-ID attachment differs after constructor')
                    self.capture('held_probe_initial')
                self.capture('held_'+fixture+'_start',record=False)
                while True:
                    self.require(float(w.sim.get_world_time())-self.native_start<self.max_seconds,'Held-only native horizon exhausted')
                    done=self.advance_transport(1,job);before=float(w.sim.get_world_time());w.sim.step_physics(w.dt);actual_elapsed(before,float(w.sim.get_world_time()));w.tick+=1
                    self.update_held(1,job);self.capture()
                    if done:break
                support=w.supported(key,'work');self.require(support and not gm.is_grasped,'Fixed probe actual released support/emptyhand absent')
                cases.append(dict(fixture_id=fixture,status=pass_status,native_id=self.initial_ids[key],measured_face_seconds=job['measured_face_seconds'],
                    measured_lower_seconds=job['putdown_finished']-job['putdown_started'],measured_retract_seconds=job['measured_retract_seconds'],support_verified=support,pure_task_ACK=False,task_success_evaluated=False))
                self.capture('held_'+fixture+'_end',record=False);self.jobs={}
            self.require(self.flow.private_audit_log()==flow_before,'Held-only probe mutated task workflow');completed=True
        except BaseException as error:
            self.error=repr(error)
            try:self.capture('held_probe_failure_current',record=w.tick==self._last_captured_tick+1)
            except BaseException as capture_error:self.event('held_probe_failure_capture_error',error=repr(capture_error),primary_error=self.error)
            raise
        finally:
            errors=[]
            try:
                if w.grasp(1).is_grasped:w.grasp(1).desnap(force=True)
                for key,transform in original.items():w.items[key].transformation=transform
                human.set_joint_transform(*actor_original);human.update();restored=compare_native_pose(actor_snapshot,native_pose_snapshot(human))
                object_restore={key:dict(native_id=int(w.items[key].object_id),same_id=int(w.items[key].object_id)==self.initial_ids[key],
                    transform_error=float(w.np.max(w.np.abs(w.np.asarray(w.items[key].transformation)-w.np.asarray(transform))))) for key,transform in original.items()}
                if not restored['static_hold_verified'] or any(not r['same_id'] or not math.isfinite(r['transform_error']) or r['transform_error']>1e-5 for r in object_restore.values()):errors.append(dict(actor=restored,objects=object_restore))
                w.write('held_probe_restoration.json',dict(actor=restored,objects=object_restore))
            except BaseException as error:errors.append(repr(error))
            if errors and not self.error:self.error='Held-only restoration: '+repr(errors)
            self.jobs={};self.probe_result=dict(status=pass_status if completed and not errors else 'ERROR',probe_selection=selection,completed_cases=len(cases),required_cases=len(fixtures),cases=cases,
                current_fixture=current,pure_workflow_unchanged=self.flow.private_audit_log()==flow_before,task_success_evaluated=False,pure_task_ACK=False,cleanup_errors=errors,error=self.error,model_calls=0)
            w.write('low_waiting_bag_probe.json' if low_fixture is not None else 'held_table_placement_probe.json',self.probe_result);self.write_result()
        return self.probe_result

    def probe_human_table_placement(self,original,actor_original):
        from .native_family_livingroom_putdown import body_forward_measurement,facing_delta,yaw_about_fixed_base,native_matrix
        from .native_family_pose import _named_links
        w=self.w;human=w.actor(1);key='reading_book';cases=[]
        job_template=dict(key=key,kind='VisualHumanTablePlacement',destination='input_slot_0',probe_no_task_ACK=True,origin_cleared=True,origin_slot=None)
        target,_=self.transport_target(job_template);points=self.route(1,w.np.asarray(target.translation));endpoint=w.np.asarray(points[-1]).copy()
        for name,extra_yaw in [('toward_table',0.),('away_from_table',math.pi)]:
            for obj,transform in original.items():w.items[obj].transformation=transform
            human.set_joint_transform(*actor_original);human.update();human.base_pos=w.mn.Vector3(endpoint)
            w.walk.reset(w.mn.Matrix4(human.base_transformation));w.walk.calculate_stop_pose()
            human.set_joint_transform(list(w.walk.joint_pose),w.walk.obj_transform_offset,w.walk.obj_transform_base);human.update();human.base_pos=w.mn.Vector3(endpoint)
            body=body_forward_measurement(w,human,_named_links(human));direction=w.np.asarray(target.translation)-endpoint;direction[1]=0.
            authored=dict(joints=[float(q) for q in human.sim_obj.joint_positions],offset=w.np.asarray(human.offset_transform).tolist(),base=w.np.asarray(human.base_transformation).tolist())
            authored=yaw_about_fixed_base(w.np,authored,facing_delta(body['forward_world'],direction)+extra_yaw)
            human.set_joint_transform(authored['joints'],native_matrix(w.mn,authored['offset']),native_matrix(w.mn,authored['base']));human.update()
            w.items['backpack'].transformation=w.work_transform('backpack');w.items['suitcase'].transformation=w.work_transform('suitcase','bag_waiting_slot')
            gm=w.grasp(1);gm.snap_to_obj(self.initial_ids[key],force=True)
            self.require(gm.is_grasped and int(gm.snap_idx)==self.initial_ids[key],'Actual probe held item absent')
            rotation=w.items[key].rotation;job=dict(job_template,held=True,phase='carry',carry_yaw=float(human.base_rot),carry_rotation=w.mn.Quaternion(rotation.vector,rotation.scalar))
            self.jobs={1:job};self.update_held(1,job);self.begin_transport_putdown(1,job)
            self.capture('human_table_'+name+'_start',record=False)
            while True:
                done=self.advance_transport(1,job)
                before=float(w.sim.get_world_time());w.sim.step_physics(w.dt);actual_elapsed(before,float(w.sim.get_world_time()));w.tick+=1
                self.update_held(1,job);self.capture()
                if done:break
            cases.append(dict(initial_facing=name,status='HUMAN_HELD_TABLE_PLACEMENT_PREREQUISITE_PASS',route_endpoint=endpoint.tolist(),
                native_id=self.initial_ids[key],measured_face_seconds=job['measured_face_seconds'],measured_lower_seconds=job['putdown_finished']-job['putdown_started'],
                measured_retract_seconds=job['measured_retract_seconds'],support_verified=w.supported(key,'work'),pure_task_ACK=False))
            self.capture('human_table_'+name+'_end',record=False);self.jobs={}
        return cases

    def write_result(self):
        scalar_job_fields={'kind','key','bag','phase','held','destination','origin_slot','origin_cleared','start_tick','hold_started','lower_started','putdown_started','putdown_finished','remaining','start_native_time','public_action','wait_outcome','wait_success','wait_detail'}
        self.w.write('result.json',dict(version=VERSION,status='ERROR' if self.error else self.probe_result['status'] if self.probe_result else 'CURRENT_TERMINAL_PENDING_OWNED_CLOSE' if self.terminal_native else 'INCOMPLETE',
            error=self.error,controller='qwen27b' if self.robot_client else 'scripted_reference',model_calls=self.model_requests if self.robot_client else 0,
            scheduler_profile=getattr(self,'scheduler_profile','LEGACY_REFERENCE'),
            tick=self.w.tick,native_time_seconds=float(self.w.sim.get_world_time()),frame_count=len(self.frame_records),private_progress=self.flow.current_progress(),pending_jobs={str(u):{k:v for k,v in j.items() if k in scalar_job_fields} for u,j in self.jobs.items()},
            native_ready=False,physical_bag_interior_or_force=False,arm_interpolation='PACK_LEFT_ARM_AND_HELD_HUMAN_TABLE_FULL_BODY',semantic_pack_seconds=PACK_SECONDS,finish_in_place_seconds=FINISH_SECONDS,
            pack_start_profile=PACK_START_PROFILE,pack_start_standing_pick_reach=False,stay_seated_between_work=True,same_bag_pose_reuse='KNOWN_AIR_AND_LOWER_ENDPOINTS',
            timing=timing_config(),human_table_putdown_profile=HUMAN_TABLE_PUTDOWN_PROFILE,human_walk_profile=HUMAN_WALK_PROFILE,human_table_access_profile=HUMAN_TABLE_ACCESS_PROFILE,body_motion_spec=dict(BODY_LEAN_SPEC),bag_capacity=dict(work=1,waiting=1,input=2),visual_pose_probe=self.probe_result))

    def close(self):
        errors=[]
        try:
            for uid in (0,1):
                gm=self.w.grasp(uid)
                if gm.is_grasped:gm.desnap(force=True)
        except BaseException as error:errors.append(repr(error))
        finally:
            for stream in (self.writer,self.metadata):
                try:stream.close()
                except BaseException as error:errors.append(repr(error))
            for name,value in (('events.json',self.events),('private_actual_sequence.json',self.flow.private_audit_log()),('human_pose_audit.json',self.pose_records),('native_walk_samples.json',self.walk_samples),('robot_feedback.json',self.robot_feedback),('model_decisions.json',self.decisions)):
                try:self.w.write(name,value)
                except BaseException as write_error:errors.append(dict(path=name,error=repr(write_error)))
            video=self.w.out/'family_livingroom_reference.mp4'
            try:self.w.write('recording_manifest.json',dict(video=video.name,frames=len(self.frame_records),fps=10,
                native_time_is_not_video_time=True,video_sha256=hashlib.sha256(video.read_bytes()).hexdigest() if video.exists() else None,uncut_ticks=[r['tick'] for r in self.frame_records]==list(range(self.w.tick+1))))
            except BaseException as write_error:errors.append(dict(path='recording_manifest.json',error=repr(write_error)))
            try:self.w.write('driver_cleanup.json',dict(environment_close_responsibility='ROOT caller',errors=errors))
            except BaseException as write_error:errors.append(dict(path='driver_cleanup.json',error=repr(write_error)))
            if errors and not self.error:self.error='Driver cleanup: '+repr(errors)
            self.write_result()
