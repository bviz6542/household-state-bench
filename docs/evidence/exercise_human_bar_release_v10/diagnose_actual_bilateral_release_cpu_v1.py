"""Read-only captured human bilateral bar path and necessary reach geometry."""
import hashlib,importlib.util,json,math,sys
from pathlib import Path
import numpy as np

WT=Path(__file__).resolve().parents[2];HRI=WT.parents[1];sys.path.insert(0,str(WT/'src'))
from household_state_bench.exercise_motion import quaternion_slerp_xyzw,transform_points
from household_state_bench.exercise_session_motion_v2 import work_frame
from household_state_bench.exercise_session_motion_v4 import relative_segment_frame,relative_chest_anatomy_targets
from household_state_bench.exercise_session_motion_v5 import native_parent_torso_targets
p=HRI/'.worktrees/exercise-held-lane-v6/build/exercise-held-lane-v6/probe_actual_urdf_continuation_v7.py'
s=importlib.util.spec_from_file_location('pure_rotation_helpers',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
RAW=HRI/'artifacts/exv9qwen/episode'
def rows(name):return [json.loads(x)for x in (RAW/name).read_text().splitlines()]
fits=rows('session_human_transport_fit.jsonl');proposals=rows('session_human_transport_proposals.jsonl')
good=fits[-1];p0=proposals[-2];failed=proposals[-1]
assert good['tick']==1150 and failed['tick']==1151
heading=rows('human_supply_heading_binding.jsonl')[-1]['after']['actual_yaw']
forward=np.array([math.cos(heading),0.,-math.sin(heading)]);frame=work_frame(forward)
def bend(pitch):
    axis=frame['right'];c,s=math.cos(-pitch),math.sin(-pitch);x,y,z=axis
    skew=np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
    return np.eye(3)+s*skew+(1-c)*(skew@skew)
# Invert the exact V5 native-parent command equations from saved1150 targets.
# This reconstructs the cached torso/shoulder input, not measured native links.
body0={k:np.array(v)for k,v in p0['body_targets'].items()}
drop,pitch=p0['pelvis_drop_m'],p0['torso_pitch_radians'];R=bend(pitch)
anatomy={k:body0[k]+[0.,drop,0.]for k in ('pelvis','spine1')}
for lower,upper in (('spine1','spine2'),('spine2','spine3'),('spine3','neck'),('neck','head')):
    anatomy[upper]=anatomy[lower]+R.T@(body0[upper]-body0[lower])
chestR,_=relative_segment_frame(anatomy,body0,'spine3','neck',forward)
for name in ('left_shoulder','right_shoulder'):
    anatomy[name]=anatomy['spine3']+chestR.T@(np.array(good['audit']['body_targets_world'][name])-body0['spine3'])
def shoulders(amount):
    r=bend(math.radians(30)*amount)
    body=native_parent_torso_targets(anatomy,anatomy['pelvis']-[0.,.24*amount,0.],r,r,r)
    # Only named shoulders are needed by the necessary sphere calculation.
    complete=dict(anatomy,left_collar=anatomy['left_shoulder'],right_collar=anatomy['right_shoulder'])
    return relative_chest_anatomy_targets(complete,body,forward)[0]
checks=[]
for row in proposals:
    if row['phase']=='bar_align_human'and row['tick']<=1150:
        wanted=shoulders(row['already_eased_fraction'])
        errs=[float(np.linalg.norm(wanted[d['side']+'_shoulder']-d['nominal_target_shoulder_world']))for d in row['necessary_reach_diagnostics']]
        checks.append(dict(tick=row['tick'],shoulder_target_reconstruction_errors_m=errs))
assert max(max(x['shoulder_target_reconstruction_errors_m'])for x in checks)<1e-10
limits={d['side']:d['nominal_maximum_reach_m']for d in good['necessary_reach_diagnostics']}
def assess(hands,raw_fraction):
    amount=raw_fraction*raw_fraction*(3-2*raw_fraction);centres=shoulders(amount);result=[]
    for i,side in enumerate(('left','right')):
        distance=float(np.linalg.norm(np.array(hands[i])-centres[side+'_shoulder']))
        miss=max(distance-limits[side],0.)
        result.append(dict(side=side,shoulder=centres[side+'_shoulder'].tolist(),hand=list(hands[i]),
            distance_m=distance,maximum_nominal_m=limits[side],sphere_miss_m=miss,
            unchanged_envelope_m=.055+.065,accepted=miss<=.12+1e-12))
    return result
actualfailure=assess(failed['original_hand_targets'],failed['raw_body_fraction'])
held=rows('session_human_held_continuity.jsonl');before=next(x for x in reversed(held)if x['tick']<1147)
start=np.asarray(before['raw_observed_body']);contacts=np.asarray(before['body_contact_anchors'])
assert all(np.array_equal(x['body_contact_anchors'],contacts)for x in held)
layout=json.loads((RAW/'session_runtime_layout.json').read_text());pose=layout['destinations']['barbell_storage']['barbell']
goal=np.eye(4);goal[:3,:3]=m.qrot(pose['rotation_xyzw']);goal[:3,3]=pose['position'];above=goal.copy();above[1,3]+=.30
def blend(left,right,u):
    v=u*u*(3-2*u);r=np.eye(4)
    r[:3,:3]=m.qrot(quaternion_slerp_xyzw(m.quat(left[:3,:3]),m.quat(right[:3,:3]),v))
    r[:3,3]=left[:3,3]*(1-v)+right[:3,3]*v;return r
events=json.loads((RAW/'actual_events.json').read_text());target_checks=[]
for event in events:
    if event['event']=='human_bar_rigid_bilateral_release_sample':
        reconstructed=blend(start,above,event['fraction'])
        target_checks.append(dict(tick=event['tick'],max_body_target_reconstruction_error=float(np.max(np.abs(reconstructed-event['intended_body'])))))
assert max(x['max_body_target_reconstruction_error']for x in target_checks)<1e-6
failedbody=blend(start,above,.62)
failedtarget_error=float(np.max(np.abs(transform_points(failedbody,contacts)-failed['original_hand_targets'])))
assert failedtarget_error<1e-6
# One explicit geometry-supported alternative: complete the rotation near the
# current carry center while rising to the same above-height, then translate the
# already-canonical body to the same above-goal, then use the existing lowering.
rotate_end=above.copy();rotate_end[0,3]=start[0,3];rotate_end[2,3]=start[2,3]
old=[];proposal=[]
for i in range(101):
    u=i/100;body=blend(start,above,u);old.append(dict(fraction=u,phase='old_simultaneous_alignment',reach=assess(transform_points(body,contacts),.65*u)))
    body=blend(start,rotate_end,u);proposal.append(dict(fraction=u,phase='rotate_at_carry_center',reach=assess(transform_points(body,contacts),.65*u)))
    body=blend(rotate_end,above,u);proposal.append(dict(fraction=u,phase='translate_canonical_above',reach=assess(transform_points(body,contacts),.65)))
    body=blend(above,goal,u);proposal.append(dict(fraction=u,phase='original_vertical_lower',reach=assess(transform_points(body,contacts),.65+.35*u)))
def summarize(samples):
    return {phase:dict(max_sphere_miss_m=max(x['sphere_miss_m']for r in samples if r['phase']==phase for x in r['reach']),
        all_inside_necessary_envelope=all(x['accepted']for r in samples if r['phase']==phase for x in r['reach']))for phase in sorted({r['phase']for r in samples})}
out=WT/'build/exercise-human-bar-return-v10';out.mkdir(exist_ok=True)
report=dict(status='READ_ONLY_ACTUAL_FAILURE_GEOMETRY_DIAGNOSIS_NOT_NATIVE_PROOF',
    scope='Cached torso/shoulder command input inverted from saved1150 V5 target equations, validated against four actual proposals. Actual native arm lengths+contact anchors+fixedforward retained; no Env/model/IK solve.101 analytic parameter samples per fixed path, not seed/layout/posture search.',
    inputs={name:hashlib.sha256((RAW/name).read_bytes()).hexdigest()for name in ('session_human_transport_fit.jsonl','session_human_transport_proposals.jsonl','session_human_held_continuity.jsonl','human_supply_heading_binding.jsonl','actual_events.json','session_runtime_layout.json')},
    fixed_forward=forward.tolist(),cached_torso_reconstruction={k:v.tolist()for k,v in anatomy.items()},
    shoulder_target_reconstruction=checks,body_target_reconstruction=target_checks,failed_hand_target_reconstruction_error_m=failedtarget_error,
    actual1151necessary_reach=actualfailure,contacts_unchanged=contacts.tolist(),actual_release_from=start.tolist(),canonical_above=above.tolist(),canonical_goal=goal.tolist(),
    old_path_summary=summarize(old),one_fixed_path_proposal_summary=summarize(proposal),
    source_goal_yaw_hand_ids_contacts_pose_sizes_gates_unchanged=True,
    inference='Read numerical summaries: necessary sphere pass is not native FK/contact/foot/yaw feasibility. No implementation or native run authorized by this report alone.')
(out/'actual_bilateral_release_geometry_diagnosis_v1.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
(out/'actual_bilateral_release_geometry_sample_rows_v1.json').write_text(json.dumps(dict(old=old,proposal=proposal),indent=2),encoding='utf-8')
print(json.dumps(dict(actualfailure=actualfailure,old=report['old_path_summary'],proposal=report['one_fixed_path_proposal_summary'],target_reconstruction=target_checks),indent=2))
