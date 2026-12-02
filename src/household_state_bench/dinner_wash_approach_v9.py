"""Read operator wash proposals without applying poses or claiming task success.

Targets belong to a fixed public sink layout. The current native run must still
validate its own navmesh, walk every route, bind current objects and pass the
actual wash guards. Historical object IDs are neither trusted nor returned.
"""
from dataclasses import dataclass
import json
import math
from numbers import Real
from pathlib import Path
from typing import Dict,Tuple


MATERIAL_IDS=('tomato_a','tomato_b','potato','carrot','onion')
OFFSETS=(0.,.05,.10)
SCHEMA='dinner_v9_wash_approach_calibration_v1'
Point=Tuple[float,float,float]
RotationColumns=Tuple[Point,Point,Point]


@dataclass(frozen=True)
class WashMaterialApproach:
    material_id:str
    target_world:Point
    stance_world:Point
    yaw_radians:float
    hand_separation_m:float
    food_rotation_columns:RotationColumns
    actual_world_aabb_size:Point


@dataclass(frozen=True)
class WashApproachPlan:
    chosen_front_offset_world_x_m:float
    sink_position:Point
    materials:Dict[str,WashMaterialApproach]
    proposal_only:bool=True
    native_ready:bool=False
    full_reference_must_walk:bool=True


def _need(condition,message):
    if not condition:raise ValueError('Invalid wash approach proposal: '+message)


def _number(value,label):
    _need(not isinstance(value,bool)and isinstance(value,Real)and math.isfinite(value),label+' must be finite numeric')
    return float(value)


def _point(value,label):
    _need(isinstance(value,(list,tuple))or hasattr(value,'tolist'),label+' must be a three-vector')
    values=list(value);_need(len(values)==3,label+' must have three coordinates')
    return tuple(_number(v,label)for v in values)


def _exact_ids(value,label):
    _need(isinstance(value,list)and len(value)==5 and all(isinstance(v,str)for v in value)
          and len(set(value))==5 and set(value)==set(MATERIAL_IDS),label+' must contain exactly the five unique material IDs')


def _matrix_rotation(columns):
    _need(isinstance(columns,list)and len(columns)==4,'food transform must have four native columns')
    result=[]
    for column in columns:
        _need(isinstance(column,(list,tuple))and len(column)==4,'food transform column must have four values')
        result.append(tuple(_number(v,'food transform')for v in column))
    _need(all(abs(result[c][3])<=1e-4 for c in range(3))and abs(result[3][3]-1.)<=1e-4,'food transform must be affine')
    rotation=tuple(column[:3]for column in result[:3])
    dot=lambda a,b:sum(x*y for x,y in zip(a,b))
    _need(all(abs(dot(c,c)-1.)<=1e-4 for c in rotation),'food rotation must have unit native columns')
    _need(all(abs(dot(rotation[i],rotation[j]))<=1e-4 for i,j in ((0,1),(0,2),(1,2))),'food rotation must be orthogonal')
    a,b,c=rotation;cross=(a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])
    _need(abs(dot(cross,c)-1.)<=1e-4,'food rotation must be proper, not reflected or scaled')
    # This snapshot precedes the animated wash entry, after native grasp.
    # Its translation is the source grip pose, not the final wash target.
    # Validate it as finite affine data; return only its rotation.
    return rotation


def load_wash_approach(path,sink_position):
    """Validate the producer's fixed-layout proposal and return typed values."""
    document=json.loads(Path(path).read_text(encoding='utf-8'))
    _need(isinstance(document,dict)and document.get('schema')==SCHEMA,'schema mismatch')
    for key,expected in (('proposal_only',True),('native_ready',False),('full_reference_must_walk',True),
                         ('operator_initial_placement_only',True),('full_task_success',False)):
        _need(document.get(key)is expected,key+' must preserve the proposal-only validation scope')
    _need(document.get('status')=='CALIBRATION_PROPOSAL_REQUIRES_NATIVE_WALK_AND_VISUAL_REVIEW','no qualified calibration proposal')
    for key in ('task_trials','model_requests','workflow_work_credit'):
        _need(type(document.get(key))is int and document[key]==0,key+' must remain zero')
    _need(type(document.get('required_valid_work_samples_per_material'))is int
          and document['required_valid_work_samples_per_material']==11,'exactly eleven qualified samples are required per material')
    _exact_ids(document.get('expected_material_ids'),'expected_material_ids')
    conditions=document.get('conditions');_need(isinstance(conditions,list)and len(conditions)==3,'all three authored conditions are required')
    seen=set();eligible=[]
    for condition in conditions:
        _need(isinstance(condition,dict),'condition must be a dictionary')
        offset=_number(condition.get('front_offset_world_x_m'),'condition offset')
        _need(offset in OFFSETS and offset not in seen,'condition offsets must be unique0/0.05/0.10')
        seen.add(offset);_exact_ids(condition.get('material_ids'),'condition material_ids')
        _need(type(condition.get('fixture_count'))is int and condition['fixture_count']==5,'every condition must contain five material fixtures')
        rendered,qualified=(condition.get(k)for k in ('rendered_fixture_count','qualified_fixture_count'))
        _need(type(rendered)is int and type(qualified)is int and 0<=qualified<=rendered<=5,'qualified/rendered fixture counts are inconsistent')
        all_qualified=qualified==5 and rendered==5
        _need(condition.get('all_five_materials_qualified')is all_qualified,'qualification flag disagrees with the observed fixture counts')
        if all_qualified:eligible.append(offset)
    chosen=_number(document.get('chosen_front_offset_world_x_m'),'chosen offset')
    _need(eligible and chosen==min(eligible),'chosen offset must be the smallest fully qualified condition')
    sink=_point(sink_position,'current sink');target=(sink[0]+chosen,sink[1]-.02,sink[2])
    stances,targets=(document.get(k)for k in ('selected_material_stances','selected_material_targets'))
    _need(isinstance(stances,dict)and set(stances)==set(MATERIAL_IDS),'selected stance IDs must match the five materials')
    _need(isinstance(targets,dict)and set(targets)==set(MATERIAL_IDS),'selected target IDs must match the five materials')
    materials={}
    for material in MATERIAL_IDS:
        snapshot,geometry=stances[material],targets[material]
        _need(isinstance(snapshot,dict)and isinstance(geometry,dict),'selected material data must be dictionaries')
        _need(geometry.get('material_id')==material,'selected target material label differs from its key')
        _need(_number(geometry.get('front_offset_world_x_m'),'material offset')==chosen,'selected material uses a different condition')
        actual_target=_point(geometry.get('target_world'),'material target')
        _need(max(abs(a-b)for a,b in zip(actual_target,target))<=1e-4,'material target does not match the current sink and selected offset')
        size=_point(snapshot.get('food_world_aabb_size'),'actual world AABB size')
        _need(all(v>0 for v in size),'actual world AABB dimensions must be positive')
        width=_number(geometry.get('actual_world_aabb_width_m'),'actual material width')
        _need(width>0 and abs(width-max(size[0],size[2]))<=1e-4,'material width disagrees with its actual world AABB')
        separation=_number(geometry.get('hand_separation_m'),'hand separation')
        _need(abs(separation-min(.15,max(.075,width*.95)))<=1e-6,'hand separation differs from the unchanged width-based formula')
        materials[material]=WashMaterialApproach(material_id=material,target_world=actual_target,
            stance_world=_point(snapshot.get('human_base_position'),'material stance'),
            yaw_radians=_number(snapshot.get('human_base_yaw'),'material stance yaw'),hand_separation_m=separation,
            food_rotation_columns=_matrix_rotation(snapshot.get('food_transform_columns')),actual_world_aabb_size=size)
    return WashApproachPlan(chosen,sink,materials)
