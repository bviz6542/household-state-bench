"""Explicit seven-part native garment initialization; importing has no SDK work.

The ROOT invokes prepare_native_garment only in its owned native world. Fixed
source geometry is aligned once to actual named-bone FK. Parts remain separate
noncolliding visuals off scene until the existing measured dressing/ACK adapter
activates them. This is rigid authored representation, not cloth or skin fit.
"""
import copy
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

from .geometry_inspection import identity, multiply, transform
from .native_mesh_frames import native_rows, rigid_inverse
from .hygiene_v2_motions import GARMENT_PARTS

ASSET_IDS = {'torso':'night_clothes_torso_overlay',
             **{p:'night_clothes_'+p for p in GARMENT_PARTS if p!='torso'}}


class GarmentBindingBlocked(ValueError):
    """Missing measurement or a fixed-size representation that does not fit."""


def _require(value,message):
    if not value:raise GarmentBindingBlocked(message)


def _vec(value):
    _require(isinstance(value,(list,tuple)) and len(value)==3 and
             all(type(v) in (int,float) and math.isfinite(v) for v in value),'Explicit finite xyz required')
    return [float(v) for v in value]


def _sub(a,b):return [x-y for x,y in zip(a,b)]
def _dot(a,b):return sum(x*y for x,y in zip(a,b))
def _cross(a,b):return [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]
def _norm(a):return math.sqrt(_dot(a,a))
def _unit(a):
    n=_norm(a);_require(n>1e-8,'Unknown/degenerate garment axis; no orientation guess')
    return [v/n for v in a]


def _read_pin(pin):
    _require(isinstance(pin,dict) and {'path','sha256'}<=set(pin),'Exact inventory path/SHA required')
    p=Path(pin['path']).resolve();raw=p.read_bytes()
    _require(hashlib.sha256(raw).hexdigest()==pin['sha256'],'Inventory bytes changed')
    return json.loads(raw.decode('utf-8')),dict(path=str(p),sha256=pin['sha256'])


def fixed_segment_source_pose(markers,proximal_world,distal_world,front_world,*,
                              coverage_fraction_range,maximum_overrun_m,front_standoff_m):
    """One rigid alignment, preserving the original metric segment length."""
    p,q=_vec(markers['proximal_local_m']),_vec(markers['distal_local_m'])
    a,b=_vec(proximal_world),_vec(distal_world);source_delta=_sub(q,p);bone_delta=_sub(b,a)
    length,span=_norm(source_delta),_norm(bone_delta)
    ref=markers['reference_length_m']
    _require(type(ref) in (int,float) and math.isfinite(ref) and ref>0 and abs(length-ref)<=1e-7,
             'Source endpoint length/reference disagree')
    _require(span>1e-8,'Missing actual proximal/distal bone span')
    source_axis,axis=_unit(source_delta),_unit(bone_delta)
    _require(_norm(_sub(source_axis,_unit(_vec(markers['length_axis_local']))))<=1e-6,
             'Source length-axis marker differs from its endpoints')
    limits=coverage_fraction_range
    _require(isinstance(limits,(list,tuple)) and len(limits)==2 and
             all(type(x) in (int,float) and math.isfinite(x) for x in limits) and 0<limits[0]<=limits[1],
             'Explicit fixed-size coverage limits required')
    _require(type(maximum_overrun_m) in (int,float) and math.isfinite(maximum_overrun_m) and maximum_overrun_m>=0,
             'Explicit nonnegative endpoint-overrun limit required')
    ratio=length/span
    _require(limits[0]<=ratio<=limits[1] and length<=span+maximum_overrun_m,
             'Fixed garment segment length is unsuitable for this actual bone; scale/search forbidden')
    _require(type(front_standoff_m) in (int,float) and math.isfinite(front_standoff_m) and front_standoff_m>=0,
             'Explicit finite front stand-off required')
    sf=_unit(_vec(markers['front_axis_local']))
    _require(abs(_dot(sf,source_axis))<=1e-6,'Source front/length marker axes are not orthogonal')
    raw_front=_vec(front_world);front=_unit([v-_dot(raw_front,axis)*u for v,u in zip(raw_front,axis)])
    source_basis=[source_axis,sf,_cross(source_axis,sf)];world_basis=[axis,front,_cross(axis,front)]
    R=[[sum(world_basis[k][r]*source_basis[k][c] for k in range(3)) for c in range(3)] for r in range(3)]
    A=identity()
    for r in range(3):
        A[r][:3]=R[r]
        A[r][3]=a[r]+front_standoff_m*front[r]-sum(R[r][c]*p[c] for c in range(3))
    rigid_inverse(A)  # Reject scale/shear/reflection rather than normalize it.
    actual_p,actual_q=transform(p,A),transform(q,A)
    return dict(source_world_candidate=A,source_length_m=length,actual_bone_span_m=span,
        coverage_fraction=ratio,maximum_overrun_m=maximum_overrun_m,front_standoff_m=front_standoff_m,
        transformed_proximal_world=actual_p,transformed_distal_world=actual_q,
        distal_endpoint_gap_to_full_bone_m=span-length,source_scale=[1.,1.,1.],
        actual_worn_endpoint_fit_verified=False,orientation_basis='Actual declared FK endpoints and observed front; one rigid candidate')


@dataclass
class PreparedNativeGarment:
    bindings: dict
    report: dict
    readback_provider: object


def initial_stature_evidence(top_world,bottom_world,stature):
    """Measure only the declared initial garment-bind pose, not care/bed support.

    Pose acceptance follows the frozen authoring limits. The metric neither
    changes a skeleton nor asserts skin fit, contact, balance or task success.
    """
    span=_sub(_vec(top_world),_vec(bottom_world));height=span[1]
    limits=stature['head_to_ankle_span_bounds_m'];maximum=stature.get('maximum_lean_ratio')
    lean=math.hypot(span[0],span[2])/height if height>0 else None
    height_ok=(isinstance(limits,list) and len(limits)==2 and
        all(type(x) in (int,float) and math.isfinite(x) for x in limits) and
        0<limits[0]<=limits[1] and limits[0]<=height<=limits[1])
    lean_ok=(lean is not None and type(maximum) in (int,float) and math.isfinite(maximum) and 0<=lean<=maximum)
    return dict(head_minus_mean_ankle_world_m=span,measured_head_to_ankle_span_m=height,
        measured_lean_ratio=lean,declared_head_to_ankle_span_bounds_m=copy.deepcopy(limits),
        declared_maximum_lean_ratio=maximum,within_declared_vertical_span=bool(height_ok),
        within_declared_initial_lean=bool(lean_ok),
        scope='INITIAL_GARMENT_BIND_ONLY_NOT_CARE_BED_FLOOR_OR_REACH_VALIDATION')


def offscene_cache_evidence(point,profile,*,floor_y=None,visual_height=None,rotation=None):
    """Check one explicit private cache request; never repair a failed pose.

    Legacy files retain their original absolute-Y declaration. The new bounded
    cache keeps float32 coordinates small while requiring the entire visual
    envelope to remain five metres below the actual current scene floor.
    """
    point=_vec(point)
    if profile is None:
        _require(point[1]<=-100.,'Initial garment props must be explicitly off scene, not worn')
        return dict(profile='LEGACY_EXPLICIT_ABSOLUTE_Y_CACHE',declared_visual_bottom_world_m=point,
                    private_staging_only=True,not_a_task_pose_or_worn_fit=True)
    _require(profile==dict(kind='BOUNDED_BELOW_FLOOR_PRIVATE_CACHE_V1',
        bounds_world_m=dict(min=[-16.,-16.,-16.],max=[16.,-6.,16.]),
        minimum_visual_top_below_floor_m=5.),'Exact reviewed bounded private cache profile required')
    _require(rotation==[0,0,0,1],'Bounded cache uses the declared identity source orientation')
    _require(type(floor_y) in (int,float) and math.isfinite(floor_y) and
             type(visual_height) in (int,float) and math.isfinite(visual_height) and visual_height>0,
             'Actual floor and hashed source visual height required for bounded cache')
    low,high=profile['bounds_world_m']['min'],profile['bounds_world_m']['max']
    _require(all(low[i]<=point[i]<=high[i] for i in range(3)),'Private cache request outside bounded volume')
    top=point[1]+visual_height;gap=floor_y-top
    _require(gap>=profile['minimum_visual_top_below_floor_m'],'Whole cached visual must remain below current floor')
    return dict(profile=profile['kind'],declared_visual_bottom_world_m=point,source_visual_height_m=visual_height,
        declared_visual_top_y_world_m=top,current_floor_y_world_m=floor_y,
        visual_top_below_floor_m=gap,private_staging_only=True,not_a_task_pose_or_worn_fit=True)


def prepare_native_garment(world,frozen_binding_config):
    """Spawn fixed seven visuals once, off scene, and return existing motion bindings.

    Config declares every bone/anchor/length limit/off-scene pose. No defaults
    choose a missing bone or fit. The caller subsequently constructs the existing
    NativeGarmentRepresentation and installs the independent capture wrapper.
    This initializer never activates/ACKs clothing, steps, or changes an avatar.
    """
    c=frozen_binding_config
    _require(c.get('kind')=='HYGIENE_V2_NATIVE_GARMENT_BINDING_V1' and c.get('actor_uid')==1,
             'Explicit human-only frozen garment configuration required')
    _require(set(c.get('parts',{}))==set(GARMENT_PARTS),'Exact seven garment parts required')
    _require(world.tick==0,'Garment preload belongs to initial paused authoring only')
    _require(not any(key in world.authored_sources or key in world.frame_bindings for key in ASSET_IDS.values()),
             'Garment source already initialized; no duplicate preload')
    inventory,inventory_pin=_read_pin(c['asset_inventory'])
    rows={r['id']:r for r in inventory['generated_assets']}
    _require(len(rows)==len(inventory['generated_assets']),'Duplicate generated asset ID')
    human=world.actor(1);native=human.sim_obj;clock=float(world.sim.get_world_time())
    links=list(native.get_link_ids());names={}
    for link in links:
        name=native.get_link_name(link).lower()
        _require(name not in names,'Ambiguous actual humanoid bone name')
        names[name]=int(link)
    actor_native_id=int(native.object_id)
    def bone(name):
        current=world.actor(1).sim_obj
        _require(int(current.object_id)==actor_native_id,'Actual avatar identity changed')
        _require(isinstance(name,str) and name in names,'Actual named humanoid bone unavailable: '+str(name))
        index=names[name]
        _require(current.get_link_name(index).lower()==name,'Actual bone index/name changed')
        ids=[int(k) for k,v in dict(current.link_object_ids).items() if int(v)==index]
        _require(len(ids)==1,'Actual bone native object ID unavailable/ambiguous: '+name)
        node=current.get_link_scene_node(index);matrix=node.absolute_transformation
        matrix=native_rows(matrix() if callable(matrix) else matrix);rigid_inverse(matrix)
        return dict(name=name,link_id=index,native_id=ids[0],world_transform_rows=matrix)
    def anchor(spec):
        _require(isinstance(spec,dict) and isinstance(spec.get('bones'),list) and bool(spec['bones']),
                 'Explicit named FK anchor required')
        _require(len(spec['bones'])==len(set(spec['bones'])),'Duplicate bone in declared mean anchor')
        values=[bone(name) for name in spec['bones']]
        point=[sum(v['world_transform_rows'][r][3] for v in values)/len(values) for r in range(3)]
        return dict(world_m=point,source='MEAN_OF_EXPLICIT_CURRENT_NATIVE_BONE_ORIGINS',bones=values)
    # Validate stature/front and every declaration/asset before creating a prop.
    stature=c['upright_reference'];top=anchor(stature['top_anchor']);bottom=anchor(stature['bottom_anchor'])
    measured=initial_stature_evidence(top['world_m'],bottom['world_m'],stature)
    height=measured['measured_head_to_ankle_span_m'];lean=measured['measured_lean_ratio']
    # Preserve the actual pre-bind FK even when this first stature gate rejects.
    # No corrective pose, alternative bone, scale or relaxed limit is tried.
    preflight=dict(status='ACTUAL_INITIAL_STATURE_MEASURED_NOT_ACCEPTED',actor_native_id=actor_native_id,
        tick=world.tick,read_native_time_seconds=clock,stature_top=top,stature_bottom=bottom,
        **measured,
        actual_native_joint_positions=list(native.joint_positions) if hasattr(native,'joint_positions') else None,
        actual_native_joint_positions_available=hasattr(native,'joint_positions'),
        avatar_pose_changed_by_garment_binding=False,garment_props_created=0,fit_search_attempts=0,
        avatar_pose_scope='Current paused native FK and fixed declaration only; no worn-cloth/task success')
    world.write('garment_binding_stature_preflight.json',preflight)
    _require(measured['within_declared_vertical_span'],
             'Actual head-to-ankle vertical span outside declared garment binding range')
    _require(measured['within_declared_initial_lean'],'Actual bind pose is not declared upright; no pose reset')
    preflight['status']='ACTUAL_INITIAL_STATURE_WITHIN_DECLARED_LIMITS_NOT_WORN_FIT'
    world.write('garment_binding_stature_preflight.json',preflight)
    front_tail=anchor(c['front_reference']['tail_anchor']);front_tip=anchor(c['front_reference']['tip_anchor'])
    forward=_sub(front_tip['world_m'],front_tail['world_m']);_unit(forward)
    declarations={};positions=[]
    for part in GARMENT_PARTS:
        spec=c['parts'][part];key=ASSET_IDS[part]
        _require(spec.get('asset_id')==key and key in rows and key in world.rows,'Exact source asset for garment part required')
        row=rows[key];_require(row['root']=='repository' and row.get('scale')==[1,1,1],
                              'Original fixed unit-scale garment geometry required')
        _require(world.rows[key]['mesh_sha256']==row['mesh_sha256'] and world.rows[key]['config_sha256']==row['config_sha256'],
                 'World/inventory garment asset bytes differ')
        pins={}
        for field,digest in (('mesh','mesh_sha256'),('object_config','config_sha256'),('source_markers','source_markers_sha256')):
            path=(world.repo/row[field]).resolve()
            _require(path.is_relative_to(world.repo.resolve()) and hashlib.sha256(path.read_bytes()).hexdigest()==row[digest],
                     'Pinned garment source path/bytes differ: '+key)
            pins[field]=dict(path=str(path),sha256=row[digest])
        cfg=json.loads(Path(pins['object_config']['path']).read_text(encoding='utf-8'))
        _require(cfg.get('scale')==[1,1,1],'Native garment config scale changed')
        markers=json.loads(Path(pins['source_markers']['path']).read_text(encoding='utf-8'))
        _require(markers.get('id')==key,'Source garment marker identity changed')
        for field in ('proximal_local_m','distal_local_m','reference_length_m','length_axis_local','front_axis_local'):
            _require(markers.get(field)==row.get(field),'Inventory/source garment marker changed: '+field)
        bound=bone(spec['bone']);p=anchor(spec['proximal_anchor']);q=anchor(spec['distal_anchor'])
        fit=fixed_segment_source_pose(markers,p['world_m'],q['world_m'],forward,
            coverage_fraction_range=spec['coverage_fraction_range'],maximum_overrun_m=spec['maximum_overrun_m'],
            front_standoff_m=spec['front_standoff_m'])
        off=_vec(spec['offscene_visual_bottom_center_world_m']);positions.append(off)
        rotation=spec['initial_source_rotation_xyzw']
        _require(isinstance(rotation,list) and len(rotation)==4 and all(type(v) in (int,float) and math.isfinite(v) for v in rotation)
                 and abs(sum(v*v for v in rotation)-1.)<=1e-6,'Explicit unit source off-scene rotation required')
        cache_profile=c.get('private_cache_staging');height=None
        if cache_profile is not None:
            from .native_mesh_frames import _source_geometry
            geometry,unused=_source_geometry(Path(pins['mesh']['path']).read_bytes())
            points=[p for primitive in geometry['primitive_bounds'] for p in primitive['points']]
            height=max(p[1] for p in points)-min(p[1] for p in points)
        cache=offscene_cache_evidence(off,cache_profile,floor_y=getattr(world,'floor_y',None),
                                     visual_height=height,rotation=rotation)
        declarations[part]=dict(asset_id=key,bone=bound,proximal=p,distal=q,fit=fit,source_pins=pins,
                                offscene_world_m=off,initial_source_rotation_xyzw=rotation,markers=markers,
                                private_cache_evidence=cache)
    _require(all(math.dist(a,b)>.5 for i,a in enumerate(positions) for b in positions[i+1:]),
             'Off-scene part staging positions must be distinct')
    report=dict(status='PRELOADING_OFFSCENE_NOT_ACTIVE',asset_inventory=inventory_pin,actor_native_id=int(native.object_id),
        configuration_canonical_sha256=hashlib.sha256(json.dumps(c,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest(),
        initial_native_time_seconds=clock,stature_top=top,stature_bottom=bottom,measured_head_to_ankle_span_m=height,
        measured_lean_ratio=lean,front_reference_tail=front_tail,front_reference_tip=front_tip,
        part_declarations=copy.deepcopy(declarations),created_parts=[],representation_active=False,
        dressing_ACK_executed=False,workflow_commit_executed=False,scale_changes=0,fit_search_attempts=0,
        physical_cloth=False,native_worn_pose_fit_verified=False)
    world.write('garment_binding_initialization.json',report);bindings={}
    try:
        for part in GARMENT_PARTS:
            decl=declarations[part];key=decl['asset_id']
            obj=world.spawn_initial(key,decl['offscene_world_m'],decl['initial_source_rotation_xyzw'])
            obj.collidable=False
            _require(bool(obj.collidable) is False,'Off-scene garment must remain noncolliding visual')
            _require(obj.motion_type==world.hs.physics.MotionType.KINEMATIC,'Garment must be kinematic visual, never dynamic cloth')
            candidate=world.frame_bindings[key]
            _require(candidate.get('status')=='PROVISIONAL_BOUNDS_CONSISTENT_CANDIDATE' and
                     candidate.get('captured_template_scale')==[1.,1.,1.] and
                     candidate.get('source_mesh_sha256')==rows[key]['mesh_sha256'],
                     'Actual unit-scale source/body frame observation required')
            M=candidate['provisional_body_from_source_rows'];rigid_inverse(M)
            actual=native_rows(obj.transformation);rigid_inverse(actual)
            expected=multiply(world.authored_sources[key],rigid_inverse(M))
            _require(max(abs(actual[r][s]-expected[r][s]) for r in range(4) for s in range(4))<=1e-5,
                     'Initial off-scene source/body transform readback differs')
            target=multiply(decl['fit']['source_world_candidate'],rigid_inverse(M))
            local=multiply(rigid_inverse(decl['bone']['world_transform_rows']),target);rigid_inverse(local)
            row=rows[key]
            bindings[part]=dict(native_object=obj,bone=decl['bone']['name'],bone_from_visual=local,
                mesh_sha256=row['mesh_sha256'],asset_id=key,bone_native_id=decl['bone']['native_id'],
                source_markers_sha256=row['source_markers_sha256'])
            report['created_parts'].append(dict(part=part,asset_id=key,native_id=int(obj.object_id),
                bone=decl['bone']['name'],bone_link_id=decl['bone']['link_id'],bone_native_id=decl['bone']['native_id'],
                bone_world=decl['bone']['world_transform_rows'],actual_world=actual,bone_from_visual=local,
                bound_candidate_world=target,source_world_candidate=decl['fit']['source_world_candidate'],
                source_body_hypothesis=copy.deepcopy(M),initial_collidable=False,initial_motion_type=str(obj.motion_type),
                template_scale_readback=candidate['captured_template_scale'],mesh_sha256=row['mesh_sha256'],
                native_worn_endpoint_fit_verified=False,FRAME_BOUND=False))
            world.write('garment_binding_initialization.json',report)
        ids=[int(b['native_object'].object_id) for b in bindings.values()]
        _require(len(set(ids))==7 and not set(ids)&{int(o.object_id) for o in world.items.values()},
                 'Seven distinct garment visuals must not replace nine task tools')
        _require(float(world.sim.get_world_time())==clock,'Static garment initialization advanced native time')
        report['status']='SEVEN_OFFSCENE_NATIVE_PARTS_BOUND_CANDIDATE_NOT_ACTIVE'
        world.write('garment_binding_initialization.json',report)
    except BaseException as error:
        report.update(status='GARMENT_INITIALIZATION_BLOCKED_OR_ERROR',error=repr(error))
        world.write('garment_binding_initialization.json',report);raise
    def readback():
        result=[]
        for part,b in bindings.items():
            current=bone(b['bone']);actual=native_rows(b['native_object'].transformation)
            rigid_inverse(actual)
            result.append(dict(part=part,state='CURRENT_TRANSFORMS_NOT_A_DRESSING_ACK',native_id=int(b['native_object'].object_id),
                bone=b['bone'],bone_native_id=current['native_id'],bone_world=current['world_transform_rows'],
                actual_world=actual,bone_from_visual=copy.deepcopy(b['bone_from_visual']),mesh_sha256=b['mesh_sha256'],
                read_native_time_seconds=float(world.sim.get_world_time())))
        return result
    return PreparedNativeGarment(bindings,report,readback)
