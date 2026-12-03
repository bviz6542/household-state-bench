"""Opt-in candidate2 ONE-POSE pixel/binding diagnostic, never a work/model result.

The existing main-only parent owns GPU0. Only seven noncolliding visual poses
change between paired captures. Original author joint-fit UNSUPPORTED survives
any pixel PASS. Importing this entry does not import an SDK or initialize Env.
"""
import argparse
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

KIND='HYGIENE_CANDIDATE2_PAUSED_PIXEL_BINDING_DIAGNOSTIC_ONLY'
INVENTORY_SHA='6c78dbf23dc2a50c0e811c122cfffdd61b372fc17aa7ca03c713b8d7820f2be2'
BASE_SHA='d311364ef4033ff6f56c9837bf6eb042976a167429c874d14ebf18fe5dffceb1'
POSE_SHA='6d6a36bf9108f40979c9c27ebac6b20241d01fc589e9a5cf78c403ca55eff5d3'
BIND_INIT_SHA='a7528bd550a3a110fd4944ff8a2c4d5ea0aa8124854a96bceadaf245f53e83d5'
H019_PLAN_SHA='f5c6e811731db77ada8c2e4d8aa4840503b3ef96b64bf55afd4c4a2184f91274'
NEW_MESHES={'torso':'211f1156d350e72c3cc4abe1f51de0393d1e81fdf2b5ba2083b7d68ebdfd2488',
 'left_upper_arm':'e68c46eaf304edda1329f3671a1029edcaf802df895dcbc26346801a4001d3eb',
 'right_upper_arm':'da9f60cad4ed2214e234f2f0589fb494db1c54d6ee22260ac0398475dee02c81'}
PARTS=('torso','left_upper_arm','right_upper_arm','left_thigh','right_thigh','left_shin','right_shin')
ASSETS={part:'night_clothes_'+('torso_overlay' if part=='torso' else part) for part in PARTS}
NATIVE=Path('/home/users/junwoojung/hri-proactive-poc-20261126/.habitat/bin/python')
UUID='GPU-87736b57-143b-db07-62c0-3ab60b4165d8'


def require(ok,message):
    if not ok:raise ValueError(message)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def pinned(row):
    path=Path(row['path']).resolve();require(path.is_file() and sha(path)==row['sha256'],'Frozen input differs: '+str(path));return path


def validate_pose(state):
    from household_state_bench.hygiene_v2_garment_evidence import _state
    value=_state(state)
    require(len(value['human_joints'])==216,'Exact saved216values/54quaternions required')
    return value


def validate_inventory(base,candidate):
    original={x['id']:x for x in base['generated_assets']};rows={x['id']:x for x in candidate['generated_assets']}
    require(len(rows)==len(candidate['generated_assets']) and set(rows)==set(original),'Exact original asset identities required')
    changed={ASSETS[k] for k in NEW_MESHES}
    require(set(candidate['changed_asset_ids'])==changed,'Only the existing candidate2 three meshes allowed')
    for key,row in rows.items():
        if key not in changed:require(row==original[key],'Unchanged inventory row differs: '+key)
    for part,digest in NEW_MESHES.items():
        row=rows[ASSETS[part]];old=original[ASSETS[part]]
        require(row['mesh_sha256']==digest and row['collision_sha256']==digest and row['scale']==[1,1,1],'Exact candidate2 unit mesh required')
        for key in ('config_sha256','source_markers_sha256','proximal_local_m','distal_local_m','reference_length_m','length_axis_local','front_axis_local'):
            require(row[key]==old[key],'Original config/marker contract differs: '+key)
    return rows


def validate_files(repo,path,digest):
    require(sha(path)==digest,'Exact diagnostic plan SHA required');p=read(path)
    require(p.get('kind')==KIND and p.get('mode')=='component' and p.get('geometry_survey_mode') is True,
            'Explicit diagnostic-only geometry initialization required')
    require(p.get('training') is False and p.get('model_endpoint')=='' and p.get('model_calls_planned')==0,
            'No model/training endpoint allowed')
    require(p.get('physical_gpu')==0 and p.get('gpu_uuid')==UUID,'Physical GPU0 only')
    require(type(p.get('seed')) is int and p['seed']>=0,'Fresh explicit seed required')
    output=Path(p['output']).resolve();require(output.is_relative_to(repo/'outputs') and not output.exists(),'Fresh owned output required')
    require(p['asset_inventory']['sha256']==INVENTORY_SHA and p['source_pose']['sha256']==POSE_SHA
            and p['source_h019_task_plan']['sha256']==H019_PLAN_SHA
            and p['source_binding_initialization']['sha256']==BIND_INIT_SHA,'Exact candidate2/H019 evidence only')
    candidate=read(pinned(p['asset_inventory']));pose_document=read(pinned(p['source_pose']));source=read(pinned(p['source_h019_task_plan']))
    base=repo/'assets/after_work_hygiene_v2.json';require(sha(base)==BASE_SHA,'Original inventory changed')
    rows=validate_inventory(read(base),candidate);validate_pose(pose_document['state']);pinned(p['source_binding_initialization'])
    require(p.get('garment_qa_cameras')==source['garment_qa_cameras'],'Exact H019 two frozen QA cameras required')
    original_binding=read(pinned(p['source_binding_config']))
    require(p['source_binding_config']['sha256']==source['garment_binding_config']['sha256'],'Original H019 binding config required')
    binding=read(pinned(p['garment_binding_config']));expected=deepcopy(original_binding);expected['asset_inventory']=p['asset_inventory']
    require(binding==expected,'Only opt-in inventory pin may differ in binding configuration')
    for key in ('runtime','layout','object_locations','predicate_source','garment_sensor_documents'):
        require(p[key]['sha256']==source[key]['sha256'],'Original H019 scene/source input differs: '+key);pinned(p[key])
    require(p['descriptor_proof']==source['descriptor_proof'],'Original SDK descriptor proof pins required')
    for row in p['descriptor_proof'].values():pinned(row)
    for key in ('actor_initial_yaw_radians','overhead','geometry_survey_camera_offsets_m','observation_condition'):
        require(p[key]==source[key],'Original initializer/camera declaration differs: '+key)
    files={str(pinned(row)):row['sha256'] for row in p['asset_files']}
    for part,key in ASSETS.items():
        row=rows[key]
        for field,hashkey in (('mesh','mesh_sha256'),('object_config','config_sha256'),('source_markers','source_markers_sha256')):
            q=(repo/row[field]).resolve()
            require(q.is_relative_to(repo) and files.get(str(q))==row[hashkey] and sha(q)==row[hashkey],
                    'Actual seven-part payload is not pinned: '+key+':'+field)
    dependencies=('scripts/run_hygiene_v2_candidate2_paused_probe.py','scripts/run_main_qwen_task_group_v1.py',
      'scripts/run_hygiene_v2_qwen.py','scripts/run_hygiene_v2_reference.py','scripts/run_hygiene_v2_scene_probe.py',
      'src/household_state_bench/hygiene_v2_native_scene.py','src/household_state_bench/hygiene_task_world.py',
      'src/household_state_bench/hygiene_v2_garment_binding.py','src/household_state_bench/hygiene_v2_garment_capture.py',
      'src/household_state_bench/hygiene_v2_garment_evidence.py','src/household_state_bench/native_mesh_frames.py')
    require(set(dependencies)<=set(p['source_sha256']),'Diagnostic dependency closure incomplete')
    for rel,d in p['source_sha256'].items():
        q=(repo/rel).resolve();require(q.is_relative_to(repo) and q.is_file() and sha(q)==d,'Current source differs: '+rel)
    require(p.get('source_reviews'),'Independent actual-source reviews required')
    for row in p['source_reviews']:require(str(read(pinned(row)).get('status','')).startswith('PASS'),'Source review not PASS')
    from household_state_bench.hygiene_v2_native_scene import validate_scene_inputs
    validate_scene_inputs(repo,p,True)
    return p,pose_document


def matrix(world,rows):
    # Magnum indexes columns; source/native metadata contains row-major rows.
    return world.mn.Matrix4([[rows[r][c] for r in range(4)] for c in range(4)])


def native_state(world,bindings):
    from household_state_bench.native_mesh_frames import native_rows
    objects={}
    for category in ('items','fixtures','furniture'):
        for key,obj in getattr(world,category).items():
            objects[category+':'+key]=dict(id=int(obj.object_id),world=native_rows(obj.transformation))
    actors={str(uid):dict(id=int(world.actor(uid).sim_obj.object_id),world=native_rows(world.actor(uid).sim_obj.transformation),
          joints=[float(x) for x in world.actor(uid).sim_obj.joint_positions]) for uid in (0,1)}
    grasps=[]
    for uid in (0,1):
        data=world.sim.agents_mgr[uid];managers=list(data.grasp_mgrs);require(managers,'Actual all-slot grasp inventory missing')
        for i,g in enumerate(managers):
            require(g._sim is world.sim and g._managed_articulated_agent is world.actor(uid) and g.ee_index==i,'Grasp ownership differs')
            grasps.append(dict(uid=uid,index=i,held_id=int(g.snap_idx) if g.is_grasped else None))
    flow=asdict(world.flow)
    for key in ('completed','used'):flow[key]=sorted(flow[key])
    garments={k:dict(id=int(b['native_object'].object_id),world=native_rows(b['native_object'].transformation),
       bone=b['bone'],bone_native_id=b['bone_native_id'],mesh_sha256=b['mesh_sha256'],collidable=bool(b['native_object'].collidable),
       motion_type=str(b['native_object'].motion_type)) for k,b in bindings.items()}
    return dict(tick=world.tick,native_time_seconds=float(world.sim.get_world_time()),actors=actors,objects=objects,
                grasps=grasps,workflow=flow,garments=garments)


def assert_paused(state):
    require(state['tick']==0 and state['native_time_seconds']==0.,'Diagnostic clock/tick must remain actual0')
    require(all(x['held_id'] is None for x in state['grasps']),'No held tools or grasp changes allowed')


def assert_only_visuals_changed(before,after):
    assert_paused(before);assert_paused(after)
    require(set(before['garments'])==set(after['garments'])==set(PARTS),'Seven fixed parts required')
    require({k:v for k,v in before.items() if k!='garments'}=={k:v for k,v in after.items() if k!='garments'},
            'Non-garment actor/tool/fixture/workflow/grasp/clock state changed')
    a={k:{f:v for f,v in row.items() if f!='world'} for k,row in before['garments'].items()}
    b={k:{f:v for f,v in row.items() if f!='world'} for k,row in after['garments'].items()}
    require(a==b and len({x['id'] for x in a.values()})==7,'Actual part IDs/bones/meshes/properties changed')
    require(all(not x['collidable'] for x in a.values()),'Only noncolliding visual geometry allowed')


def set_saved_pose(world,state):
    saved=validate_pose(state);obj=world.actor(1).sim_obj
    obj.joint_positions=list(saved['human_joints']);obj.transformation=matrix(world,saved['human_world'])
    from household_state_bench.native_mesh_frames import native_rows
    np=world.np
    root=native_rows(obj.transformation);joints=[float(x) for x in obj.joint_positions]
    root_error=float(np.max(np.abs(np.asarray(root)-saved['human_world'])));joint_error=float(np.max(np.abs(np.asarray(joints)-saved['human_joints'])))
    world.write('diagnostic_saved_pose_initialization.json',dict(expected=saved,actual_root=root,actual_joints=joints,root_error=root_error,joint_error=joint_error,tick=world.tick,native_time_seconds=float(world.sim.get_world_time()),semantic_work=False))
    require(root_error<=1e-5 and joint_error<=1e-5,'Actual saved-pose readback differs')
    require(world.tick==0 and float(world.sim.get_world_time())==0.,'Saved-pose initialization advanced clock')


def place_visuals(world,bindings):
    from household_state_bench.native_family_pose import _named_links,_world_transform
    from household_state_bench.native_mesh_frames import native_rows
    from household_state_bench.geometry_inspection import multiply
    names=_named_links(world.actor(1));observed=[]
    for part in PARTS:
        b=bindings[part];node=world.actor(1).sim_obj.get_link_scene_node(names[b['bone']])
        target=multiply(native_rows(_world_transform(node)),b['bone_from_visual'])
        b['native_object'].transformation=matrix(world,target)
        actual=native_rows(b['native_object'].transformation)
        maximum=max(abs(actual[r][c]-target[r][c]) for r in range(4) for c in range(4))
        observed.append(dict(part=part,native_id=int(b['native_object'].object_id),target=target,actual=actual,maximum_matrix_error=maximum))
        world.write('diagnostic_visual_placements.json',observed)
        require(maximum<=1e-5,'Actual visual binding readback differs')
    return observed


def verify_fixed_bones_and_calibration(world,current,pose_document,prepared,original):
    from household_state_bench.geometry_inspection import multiply
    rows=[];old={x['part']:x for x in original['created_parts']};new={x['part']:x for x in prepared.report['created_parts']}
    for part in PARTS:
        actual=current['parts'][part];saved=pose_document['measured_part_bindings']['parts'][part]
        require(actual['bone']==saved['bone'],'Saved named bone differs')
        bone_error=max(abs(actual['bone_world'][r][c]-saved['bone_world'][r][c]) for r in range(4) for c in range(4))
        a=multiply(new[part]['bone_from_visual'],new[part]['source_body_hypothesis'])
        b=multiply(old[part]['bone_from_visual'],old[part]['source_body_hypothesis'])
        source_error=max(abs(a[r][c]-b[r][c]) for r in range(4) for c in range(4))
        rows.append(dict(part=part,bone=actual['bone'],actual_bone_native_id=actual['bone_native_id'],actual_bone_world=actual['bone_world'],saved_bone_world=saved['bone_world'],maximum_bone_pose_error=bone_error,new_bone_from_source=a,old_bone_from_source=b,maximum_source_binding_error=source_error,new_source_body_hypothesis=new[part]['source_body_hypothesis']))
        world.write('diagnostic_bone_and_newmesh_calibration.json',rows)
        require(bone_error<=1e-5 and source_error<=1e-5,'Saved bone pose or newmesh source-to-bone semantics differ')
    return rows


def verify_source_snapshot(world,p):
    for rel,digest in p['source_sha256'].items():
        require(sha(world.out/'source_snapshot'/rel)==digest,'Copied actual source snapshot differs: '+rel)


def restore_owned(world,bindings,factory):
    from household_state_bench.native_mesh_frames import native_rows
    obj=world.actor(1).sim_obj;initial=factory['actors']['1']
    obj.joint_positions=list(initial['joints']);obj.transformation=matrix(world,initial['world'])
    for part,b in bindings.items():b['native_object'].transformation=matrix(world,factory['garments'][part]['world'])
    actual=native_state(world,bindings);assert_paused(actual)
    expected=deepcopy(factory);np=world.np
    for key in ('world','joints'):
        require(np.max(np.abs(np.asarray(actual['actors']['1'][key])-expected['actors']['1'][key]))<=1e-5,'Human rollback readback differs')
        actual['actors']['1'][key]=expected['actors']['1'][key]
    for part in PARTS:
        require(np.max(np.abs(np.asarray(actual['garments'][part]['world'])-expected['garments'][part]['world']))<=1e-5,'Garment rollback readback differs')
        actual['garments'][part]['world']=expected['garments'][part]['world']
    require(actual==expected,'Rollback changed another owned state')
    return dict(status='OWNED_POSE_ROLLBACK_READBACK_VERIFIED',native_clock=actual['native_time_seconds'])


def raw_pixel_counts(before,after,bindings):
    import numpy as np
    counts={part:[] for part in PARTS}
    for old,new in zip(before['views'],after['views']):
        a=np.load(old['rgb_npy'],allow_pickle=False);b=np.load(new['rgb_npy'],allow_pickle=False)
        ids=np.load(new['object_ids_npy'],allow_pickle=False);oldids=np.load(old['object_ids_npy'],allow_pickle=False)
        changed=np.max(np.abs(b.astype(np.int16)-a.astype(np.int16)),axis=2)>2
        for part in PARTS:
            native_id=bindings['parts'][part]['native_id'];mask=ids==native_id
            counts[part].append(dict(before=int((oldids==native_id).sum()),visible=int(mask.sum()),changed=int((mask&changed).sum())))
    return counts


def run_probe(world,p,pose_document):
    from household_state_bench.hygiene_v2_garment_binding import prepare_native_garment
    from household_state_bench.hygiene_v2_garment_capture import NativeGarmentCapture
    from household_state_bench.hygiene_v2_garment_evidence import measure_activation,measure_current
    capture=None;factory=None;bindings={};rollback=None;close_errors=[];observation=None;primary=None
    try:
        prepared=prepare_native_garment(world,read(pinned(p['garment_binding_config'])));bindings=prepared.bindings
        factory=native_state(world,bindings);assert_paused(factory);world.write('diagnostic_factory_state.json',factory)
        set_saved_pose(world,pose_document['state'])
        capture=NativeGarmentCapture(world,bindings,out=world.out/'candidate2_paused_qa',fixed_cameras=p['garment_qa_cameras'],sensor_documents=pinned(p['garment_sensor_documents']))
        verify_fixed_bones_and_calibration(world,capture.current_bindings(),pose_document,prepared,read(pinned(p['source_binding_initialization'])))
        baseline=native_state(world,bindings);assert_paused(baseline);world.write('diagnostic_before_state.json',baseline)
        before=capture.capture('DIAGNOSTIC_ONLY_BEFORE_SEVEN_VISUAL_PLACEMENTS')
        placements=place_visuals(world,bindings);world.write('diagnostic_visual_placements.json',placements)
        after=capture.capture('DIAGNOSTIC_ONLY_AFTER_SEVEN_VISUAL_PLACEMENTS')
        current=native_state(world,bindings);world.write('diagnostic_after_state.json',current);assert_only_visuals_changed(baseline,current)
        counts=raw_pixel_counts(before,after,after['bindings']);world.write('diagnostic_all7_pixel_counts.json',counts)
        activation=measure_activation([dict(before=a,after=b) for a,b in zip(before['views'],after['views'])],after['bindings'])
        world.write('diagnostic_activation_pixel_receipt.json',activation.receipt)
        fresh=capture.capture('DIAGNOSTIC_ONLY_CURRENT_UNCHANGED_FIXED_POSE')
        assert_only_visuals_changed(baseline,native_state(world,bindings))
        evidence=measure_current(fresh['views'],fresh['bindings'],activation);world.write('diagnostic_current_pixel_receipt.json',evidence.receipt)
        observation=dict(pixel_binding_pass=True,scope='ONE_FIXED_POSE_PRIVATE_QA_ONLY_NOT_DRESSING_READY',all7_counts=counts)
    except BaseException as error:primary=error
    finally:
        if factory is not None:
            try:rollback=restore_owned(world,bindings,factory);world.write('diagnostic_rollback.json',rollback)
            except BaseException as error:close_errors.append(dict(stage='owned_pose_rollback',error=repr(error)))
        if capture is not None:
            try:capture.close()
            except BaseException as error:close_errors.append(dict(stage='owned_QA_camera_close',error=repr(error)))
    return observation,primary,rollback,close_errors


def execute_owned(repo,p,pose_document,parent):
    from household_state_bench.hygiene_v2_native_scene import EveningCareWorld
    from household_state_bench.hygiene_v2_garment_evidence import GarmentEvidenceBlocked
    from household_state_bench.hygiene_v2_garment_binding import GarmentBindingBlocked
    world=EveningCareWorld.__new__(EveningCareWorld);error=None;observation=None;rollback=None;extra=[];started=time.time()
    result=dict(status='CANDIDATE2_DIAGNOSTIC_INITIALIZING',scope='PIXEL_BINDING_DIAGNOSTIC_ONLY',parent=parent,
      pid=os.getpid(),main_commit=p['main_commit'],seed=p['seed'],source_snapshot_verified=False,
      candidate_joint_fit='UNSUPPORTED_PRESERVED',native_pixel_binding_observation='UNKNOWN',task_success=False,
      dressing_ready=False,full_reference_completed=False,work_ACKs=0,model_calls=0,training_steps=0)
    try:
        EveningCareWorld.__init__(world,repo,p,p['output'],geometry_survey_mode=True);verify_source_snapshot(world,p);result['source_snapshot_verified']=True
        observation,error,rollback,extra=run_probe(world,p,pose_document)
        if error is not None:result.update(error=repr(error),traceback=''.join(traceback.format_exception(type(error),error,error.__traceback__)))
    except BaseException as failure:error=failure;result.update(error=repr(failure),traceback=traceback.format_exc())
    finally:
        last_clock=None
        if hasattr(world,'sim'):
            try:last_clock=float(world.sim.get_world_time())
            except BaseException as failure:extra.append(dict(stage='pre_close_clock_readback',error=repr(failure)))
        try:cleanup=world.close() if hasattr(world,'env') else dict(owned_environment_closed=False,environment_not_returned=True)
        except BaseException as failure:cleanup=dict(owned_environment_closed=False,error=repr(failure));extra.append(dict(stage='owned_Env_close',error=repr(failure)))
        result.update(observation=observation,rollback=rollback,cleanup=cleanup,additional_cleanup_errors=extra,
          owned_environment_closed=cleanup.get('owned_environment_closed') is True,actual_tick=getattr(world,'tick',None),
          actual_native_time_seconds_before_close=last_clock,started_wall_time=started,finished_wall_time=time.time())
        closed=result['owned_environment_closed'] and not cleanup.get('errors') and not extra
        if closed and error is None:result.update(status='CANDIDATE2_ONE_POSE_PIXEL_BINDING_PASS_NOT_DRESSING_READY',native_pixel_binding_observation='PASS_ONLY_THIS_POSE')
        elif closed and isinstance(error,(GarmentEvidenceBlocked,GarmentBindingBlocked)):
            result.update(status='CANDIDATE2_ONE_POSE_VISIBILITY_OR_BINDING_BLOCKED',native_pixel_binding_observation='BLOCKED_ONLY_THIS_ATTEMPT')
        else:result['status']='CANDIDATE2_DIAGNOSTIC_IMPLEMENTATION_OR_CLEANUP_ERROR'
        out=Path(p['output']);out.mkdir(parents=True,exist_ok=True)
        with (out/'worker_exit.json').open('x',encoding='utf-8') as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    if result['status']=='CANDIDATE2_DIAGNOSTIC_IMPLEMENTATION_OR_CLEANUP_ERROR':raise RuntimeError(result.get('error','Diagnostic cleanup failed')) from error

    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ('plan','plan-sha256'):ap.add_argument('--'+key,required=True)
    ap.add_argument('--lock-fd',type=int);ap.add_argument('--validate-only',action='store_true');a=ap.parse_args()
    raw=read(a.plan);repo=Path(raw['repo']).resolve();sys.path.insert(0,str(repo/'src'))
    require(sys.version_info[:2]==(3,9) and __debug__ and Path(__file__).resolve()==repo/'scripts/run_hygiene_v2_candidate2_paused_probe.py','Exact nonoptimized Native3.9 main worker required')
    p,pose_document=validate_files(repo,a.plan,a.plan_sha256)
    if a.validate_only:
        print(json.dumps(dict(status='CANDIDATE2_DIAGNOSTIC_FILES_PASS_NO_ENV',Env=0,model=0)));return
    require(a.lock_fd is not None and Path(sys.executable).resolve()==NATIVE.resolve() and os.environ.get('CUDA_VISIBLE_DEVICES')=='0'
      and not any(os.environ.get(k) for k in ('PYTHONHOME','PYTHONPATH','PYTHONUSERBASE')),'Separate Native3.9 owned GPU0 required')
    from run_hygiene_v2_qwen import main_parent_guard
    parent=main_parent_guard(p,a.plan,a.plan_sha256,a.lock_fd)
    group=read(Path(parent['argv'][parent['argv'].index('--plan')+1]));require(group['with_model'] is False,'Existing parent must be native-only')
    return execute_owned(repo,p,pose_document,parent)


if __name__=='__main__':main()
