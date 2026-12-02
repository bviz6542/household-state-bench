"""New bench-only CPU evidence, not a native solve or whole-scene approval."""
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'src'))
from household_state_bench.exercise_session_motion_v2 import sample_authored_work, WORK_DURATIONS, work_frame, _elbow
from household_state_bench.exercise_session_motion_v3 import full_native_transverse_targets
from household_state_bench.native_mesh_frames import _source_geometry
from validate_cpu_assets import collision_triangles, highest_vertical_hit


def read(path):return json.loads(path.read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def serial(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,dict):return {k:serial(v)for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [serial(v)for v in value]
    if isinstance(value,np.generic):return value.item()
    return value


def body_for(anatomy,drop,pitch,head_offset):
    up=np.array([0.,1.,0.]);forward=np.array([1.,0.,0.])
    body={'pelvis':anatomy['pelvis']-up*drop};old='pelvis';current=body['pelvis']
    axis=up*math.cos(pitch)+forward*math.sin(pitch)
    for name in ('spine3','neck','head'):
        current=current+axis*np.linalg.norm(anatomy[name]-anatomy[old]);body[name]=current.copy();old=name
    if np.linalg.norm(head_offset)>1e-10:body['head']=anatomy['head']+head_offset
    transverse,frame=full_native_transverse_targets(anatomy,body,forward)
    return dict(body,**transverse),frame


def segment_intersects_box(a,b,low,high):
    """Closed slab test; used on a .035m-expanded AABB as a coarse arm tube."""
    t0,t1=0.,1.;direction=b-a
    for i in range(3):
        if abs(direction[i])<1e-12:
            if a[i]<low[i]or a[i]>high[i]:return False
        else:
            q0,q1=sorted(((low[i]-a[i])/direction[i],(high[i]-a[i])/direction[i]))
            t0=max(t0,q0);t1=min(t1,q1)
            if t0>t1:return False
    return True


def main():
    out=ROOT/'assets/sources/home_exercise_v2/CPU_ready_bench_v2_checks.json'
    if out.exists():raise FileExistsError('Do not repeat the same author evidence')
    layout_path=ROOT/'benchmark/scenarios/home_exercise_v2/layout_candidate_v2.json'
    manifest_path=ROOT/'assets/home_exercise_v2.json'
    candidate=read(layout_path);rows={r['id']:r for r in read(manifest_path)['assets']}
    fixture=candidate['fixtures']['ready_equipment_pad'];record=rows['ready_equipment_pad']
    centre=np.array(fixture['pose']['position']);extent=np.array(record['extents_xyz_m'])
    low=centre-np.array([extent[0]/2,0,extent[2]/2]);high=low+extent
    assert np.allclose(high-low,[.64,.55,1.40],atol=1e-7)
    for field,digest in [('mesh','mesh_sha256'),('object_config','config_sha256'),('collision_asset','collision_sha256')]:
        assert sha(ROOT/record[field])==record[digest]
    _,triangles=collision_triangles(ROOT/record['collision_asset'])
    rays=[]
    for x in (-.30,0.,.30):
        for z in (-.68,0.,.68):
            hit=highest_vertical_hit(triangles,x,z);assert abs(hit-.55)<1e-7
            rays.append(dict(local_xz=[x,z],highest_triangle_y=hit))
    fixture_conflicts=[]
    for key,row in candidate['fixtures'].items():
        if key=='ready_equipment_pad':continue
        c=np.array(row['pose']['position']);e=np.array(rows[row['asset_id']]['extents_xyz_m'])
        lo=c-np.array([e[0]/2,0,e[2]/2]);hi=lo+e
        if np.all(np.minimum(high,hi)-np.maximum(low,lo)>1e-7):fixture_conflicts.append(key)
    assert not fixture_conflicts
    support=record['support_surfaces'][0];footprints=[];grips={}
    for key in ('dumbbell','kettlebell','hand_towel','water_bottle'):
        row=candidate['objects'][key];point=np.array(row['staging']['position'])
        source,_=_source_geometry((ROOT/rows[key]['mesh']).read_bytes())
        bounds=np.array([source['bounds_min'],source['bounds_max']])
        quat=row['staging']['rotation_xyzw'];rotation=np.diag([1.,-1.,-1.])if quat==[1,0,0,0]else np.eye(3)
        corners=np.array([[x,y,z]for x in bounds[:,0]for y in bounds[:,1]for z in bounds[:,2]])@rotation.T
        lo,hi=corners.min(0),corners.max(0);anchor=np.array([(lo[0]+hi[0])/2,lo[1],(lo[2]+hi[2])/2])
        actual_low=lo+point-anchor;actual_high=hi+point-anchor
        margins=[]
        for i,axis in enumerate((0,2)):
            margins.extend([actual_low[axis]-(centre[axis]+support['min_xz'][i]),
                centre[axis]+support['max_xz'][i]-actual_high[axis]])
        assert min(margins)>0 and abs(actual_low[1]-high[1])<1e-6
        grips[key]=rotation@np.array(row['grip_anchor_mesh_m'])+point-anchor
        footprints.append(dict(object=key,minimum_planar_margin_m=min(margins),
            grip_world=grips[key],bounds_world=[actual_low,actual_high]))
    for i,a in enumerate(footprints):
        for b in footprints[i+1:]:
            if np.all(np.minimum(a['bounds_world'][1],b['bounds_world'][1])-np.maximum(a['bounds_world'][0],b['bounds_world'][0])>1e-7):
                raise AssertionError('Staged prop intersection: '+a['object']+'/'+b['object'])
    actual_path=ROOT.parents[1]/'artifacts/exercise_r28/episode/prerequisite_report.json'
    actual=read(actual_path)
    old={k:np.array(v)for k,v in actual['native_retarget_metadata']['initial_native_links'].items()}
    old['pelvis']=(old['left_hip']+old['right_hip'])/2
    # At source_index0, unchanged rest-to-grip source code returns initial EE.
    # These are saved commanded rest targets, independently measured within
    # 1.5 micrometres in that same old frame; no new EE readback is claimed.
    hands=np.array(actual['frames'][0]['target_grips_world'])
    original_base=np.array([-4.8,candidate['floor_y_reference']+.18,-4.7])
    lengths=[]
    for i,side in enumerate(('left','right')):
        upper=float(np.linalg.norm(old[side+'_elbow']-old[side+'_shoulder']))
        lower=float(np.linalg.norm(old[side+'_wrist']-old[side+'_elbow'])+np.linalg.norm(hands[i]-old[side+'_wrist']))
        lengths.append(dict(side=side,upper_m=upper,forearm_plus_wrist_to_EE_m=lower,total_m=upper+lower))
    reaches=[]
    for key,target in grips.items():
        stance=np.array(candidate['human_pickup_stances'][key]['position']);shift=stance-original_base
        anatomy={k:v+shift for k,v in old.items()}
        body,_=body_for(anatomy,.24,math.radians(30),np.zeros(3))
        distances=[]
        for i,side in enumerate(('left','right')):
            distance=float(np.linalg.norm(target-body[side+'_shoulder']));margin=lengths[i]['total_m']-distance
            assert margin>0 and distance>abs(lengths[i]['upper_m']-lengths[i]['forearm_plus_wrist_to_EE_m'])
            distances.append(dict(side=side,distance_m=distance,outer_reach_margin_m=margin))
        reaches.append(dict(object=key,stance=stance,grip_world=target,drop_m=.24,pitch_degrees=30.,arms=distances))
    # Existing authored target functions are only sampled for NEW coarse bench
    # interference.  This neither runs native FK nor repeats prior motion QA.
    work_rows=[];hits=[];unconstructable_elbows=[]
    for work in ('ArmCurl','GobletSquat','YogaSequence','TowelWipe','DrinkWater','Rest'):
        stance_row=candidate['human_workstations'].get(work,candidate['human_workstations'].get('Yoga'))
        stance=np.array(stance_row['position']);shift=stance-original_base
        anatomy={k:v+shift for k,v in old.items()};rest=hands+shift
        samples=[]
        for index in range(31):
            elapsed=WORK_DURATIONS[work]*index/30
            sample=sample_authored_work(work,elapsed,anatomy,rest)
            body,frame=body_for(anatomy,sample['pelvis_drop'],sample['torso_pitch'],sample['head_offset_world'])
            elbows=sample['elbows_world']
            if elbows is None:
                elbows=[]
                for i,side in enumerate(('left','right')):
                    hint=-frame['up']+frame['right']*(-.35 if i==0 else .35)-frame['forward']*.15
                    try:elbows.append(_elbow(body[side+'_shoulder'],sample['hands_world'][i],lengths[i]['upper_m'],lengths[i]['forearm_plus_wrist_to_EE_m'],hint))
                    except ValueError as e:unconstructable_elbows.append(dict(work=work,index=index,side=side,error=str(e)));elbows.append(None)
            samples.append(dict(index=index,elapsed=elapsed,hands_world=sample['hands_world'],elbows_world=elbows))
            for i,side in enumerate(('left','right')):
                hand=sample['hands_world'][i];elbow=elbows[i]
                if elbow is None:continue
                for segment,a,b in [('upper_arm',body[side+'_shoulder'],elbow),('forearm',elbow,hand)]:
                    if segment_intersects_box(np.array(a),np.array(b),low-.035,high+.035):
                        hits.append(dict(work=work,index=index,side=side,segment=segment))
        work_rows.append(dict(work=work,samples=samples))
    assert not hits, hits
    yoga=[r for r in unconstructable_elbows if r['work']=='YogaSequence']
    assert not yoga,yoga
    human_gap=float(low[0]-(-4.65));robot_gap=float(-3.4-high[0])
    assert human_gap>=.22 and robot_gap>=.30
    report=dict(status='NEW_BENCH_CPU_GEOMETRY_REACH_BOUND_AND_SAMPLED_ARM_CLEARANCE_PASS_NATIVE_PENDING',
        independent=False,scope='One new bench design; actual previous native anatomy used only as CPU measurements. No native constructor/FK or whole-scene collision approval.',
        source_sha256=sha(Path(__file__)),layout_sha256=sha(layout_path),manifest_sha256=sha(manifest_path),
        actual_anatomy_source=str(actual_path),actual_anatomy_sha256=sha(actual_path),
        saved_rest_target_basis='Old source_index0 rest target, same-frame measured EE max error 1.431e-6m; not newnative rest EE.',
        actual_arm_lengths=lengths,bench_world_AABB=[low,high],flat_top_9_CPU_triangle_rays=rays,
        new_fixture_other_fixture_AABB_conflicts=fixture_conflicts,staged_footprints=footprints,
        approach_gap_m=dict(human=human_gap,robot=robot_gap),geometric_pickup_arm_bounds=reaches,
        sampled_work_31_per_kind=work_rows,coarse_arm_radius_m=.035,sampled_arm_tube_bench_AABB_hits=hits,
        unconstructable_non_yoga_elbows=unconstructable_elbows,
        whole_body_feet_house_furniture_navmesh_collision_grasp_accuracy='PENDING_NATIVE',
        no_sweep_or_search=True,no_fit_threshold_changed=True,execution=dict(native=0,model=0,GPU=0))
    out.write_text(json.dumps(serial(report),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(dict(status=report['status'],reach_min_margin_m=min(x['outer_reach_margin_m']for r in reaches for x in r['arms']),
        coarse_hits=len(hits),unconstructable_elbows=len(unconstructable_elbows),report=str(out)),indent=2))


if __name__=='__main__':main()
