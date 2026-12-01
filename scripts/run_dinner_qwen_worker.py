"""One Dinner episode under its parent's already-held Pro6000 GPU0 group lock."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import signal
import sys


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_new(path, value):
    with Path(path).open('x',encoding='utf-8') as stream:
        json.dump(value,stream,indent=2,ensure_ascii=False,allow_nan=False);stream.write('\n')


def audit_model_episode(out, result, freeze):
    """CPU inspection after native closure; this is not a scripted-only audit."""
    from household_state_bench.family_visualization import audit_frame_sequence
    import imageio.v2 as imageio
    frames=[read_json_line for read_json_line in
        (json.loads(line) for line in (out/'frame_metadata.jsonl').read_text().splitlines())]
    continuity=audit_frame_sequence([{key:row[key] for key in
        ('tick','native_time_seconds','frame_id','final_hold')} for row in frames])
    head_mode=freeze.get('robot_controller','frozen_qwen27b')=='frozen_mlp_head'
    decisions=read(out/('head_decisions.json'if head_mode else'model_decisions.json'))
    request_name,response_name,decision_name=('head_request.json','head_response.json','head_decision.json')if head_mode else('inference_request.json','inference_response.json','decision.json')
    request_files=list((out/'model_inputs').glob('decision_*/'+request_name))
    response_files=list((out/'model_inputs').glob('decision_*/'+response_name))
    verified_files=list((out/'model_inputs').glob('decision_*/'+decision_name))
    expected_version=freeze['protocol_version']
    if expected_version not in ('v2','v3') or result.get('protocol_version')!=expected_version:
        raise ValueError('Actual result differs from the frozen native protocol')
    input_ok=True
    native_v3_proofs=[]
    for index,decision in enumerate(decisions):
        sample=out/decision['sample'];meta=read(sample/'metadata.json');reply=read(sample/decision_name)
        input_ok &= (meta['protocol_version']==expected_version and meta['native_source_count']==4
            and len(meta['model_images'])==3 and reply['image_groups']==3
            and decision['inference_advanced_native_time'] is False
            and meta['tick']==decision['tick'] and meta['native_time_seconds']==decision['native_time_seconds'])
        if head_mode:
            response=read(sample/response_name)
            input_ok &= (reply.get('policy_kind')==decision.get('policy_kind')==response.get('policy_kind')=='frozen_mlp_head'
                and reply.get('generation_mode')==response.get('generation_mode')=='NONE_CLASSIFIER_ARGMAX'
                and response.get('schema')=='dinner_frozen_head_action_response_v1'and 'choices'not in response
                and reply.get('raw_text')==decision['raw_text']==response.get('action')
                and all(reply.get(k)==response.get(k)==1 for k in('backbone_forward_calls','head_forward_calls','head_predictions'))
                and reply.get('generated_tokens')==response.get('generated_tokens')==0
                and reply.get('head_checkpoint_sha256')==response.get('head_checkpoint_sha256')==freeze['head_checkpoint_sha256']
                and reply.get('head_config_sha256')==response.get('head_config_sha256')==freeze['head_config_sha256'])
        if expected_version=='v3' and index in (0,len(decisions)-1):
            from household_state_bench.dinner_native_crop_input import validate_native_crop_sample
            validate_native_crop_sample(sample,meta)
            native_v3_proofs.append(dict(decision_index=index,metadata_sha256=sha(sample/'metadata.json'),
                source_v2_metadata_sha256=meta['source_v2']['metadata_sha256'],
                model_image_sha256=[r['sha256'] for r in meta['model_images']],tick=meta['tick'],
                native_time_seconds=meta['native_time_seconds'],frame_id_is_next_encoded_slot_not_video_alignment_proof=True))
    if expected_version=='v3':
        expected_indices=([0] if len(decisions)==1 else [0,len(decisions)-1]) if decisions else []
        proof_ok=bool(decisions) and input_ok and [p['decision_index'] for p in native_v3_proofs]==expected_indices
        write_new(out/'native_v3_first_final_input_proof.json',dict(status='PASS' if proof_ok else 'FAIL',protocol_version='v3',
            expected_decision_indices=expected_indices,all_saved_decisions_match_frozen_clock_version=bool(input_ok),samples=native_v3_proofs,
            scope='Actual saved first/final native-v3 input packaging; not new camera geometry or per-pixel video alignment proof.'))
    decoded=0
    reader=imageio.get_reader(str(out/('dinner_frozen_head.mp4'if head_mode else'dinner_qwen.mp4')))
    try:
        for frame in reader:
            if tuple(frame.shape[:2])!=(1200,1600):raise RuntimeError('Unexpected Qwen viewer frame dimensions')
            decoded+=1
    finally:reader.close()
    cleanup=read(out/'owned_cleanup.json')
    policy_binding=read(out/'private_policy_binding.json')
    checks=dict(native_owned_environment_closed=cleanup.get('owned_environment_closed') is True,
        private_policy_launch_bound=(policy_binding.get('private_policy')==freeze['private_policy']
            and policy_binding.get('native_argument_private_policy')==freeze['private_policy']),
        source_snapshots_preserved=all(sha(out/'source_snapshot'/rel)==expected
            for rel,expected in freeze['source_sha256'].items()),
        verified_responses_match_decisions=len(decisions)==len(request_files)==len(response_files)==len(verified_files)==result['model_calls'],
        bounded_real_model_calls=1<=len(decisions)<=64,three_images_four_sources_and_paused_clock=bool(input_ok),
        video_frame_count=decoded==len(frames)==result['frames'],
        continuous_native_ticks=continuity['status']=='METADATA_CONTINUITY_PASS',
        no_optimizer=result['optimizer_steps']==0)
    if head_mode:checks['explicit_head_counts_without_text_generation']=(result.get('policy_kind')=='frozen_mlp_head'
        and result.get('mode')=='frozen_backbone_sft_head_native_evaluation'and result.get('generated_tokens')==result.get('llm_generation_calls')==0
        and all(result.get(k)==len(decisions)for k in('backbone_forward_calls','head_forward_calls','head_predictions'))
        and result.get('head_checkpoint_sha256')==freeze['head_checkpoint_sha256']and result.get('head_config_sha256')==freeze['head_config_sha256'])
    return dict(status='PASS' if all(checks.values()) else 'FAIL',checks=checks,decoded_frames=decoded,
        continuity=continuity,model_calls=len(decisions),training_steps=0,optimizer_steps=0,private_policy=freeze['private_policy'],
        scope='Recorded input/response/native-clock attestations, source snapshots, closure and full video decode; not full contact physics or pixel-to-codec equivalence.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('repo','runtime','assets','out','model-root','private-policy','protocol-version',
                 'parent-binding','parent-binding-sha256','source-freeze'):
        parser.add_argument('--'+name,required=True)
    for name in ('seed','port','max-decisions','parent-pid','parent-start-tick','parent-lock-fd'):
        parser.add_argument('--'+name,type=int,required=True)
    parser.add_argument('--max-seconds',type=float,required=True)
    parser.add_argument('--robot-controller',default='frozen_qwen27b',choices=['frozen_qwen27b','frozen_mlp_head'])
    for name in('head-dir','head-checkpoint-sha256','head-config-sha256'):parser.add_argument('--'+name)
    args=parser.parse_args()
    if os.name!='posix' or os.environ.get('CUDA_VISIBLE_DEVICES')!='0':
        raise RuntimeError('Native model execution requires the authorized Linux physical GPU0 group')
    from run_dinner_qwen_pilot import PRIVATE_POLICIES, POLICY, verify_worker_binding,head_binding
    if (args.private_policy not in PRIVATE_POLICIES or args.protocol_version not in ('v2','v3')
            or args.max_decisions!=64 or args.max_seconds!=500):
        raise ValueError('Use one allowlisted private human policy and the frozen Dinner v2/v3 public budget')
    proof=verify_worker_binding(args)
    head=head_binding(vars(args))
    repo,out=Path(args.repo).resolve(),Path(args.out).resolve()
    if not out.is_relative_to(repo/'outputs') or out.exists():
        raise ValueError('Fresh bound episode output under repository outputs required')
    out.mkdir(parents=True,exist_ok=False)
    parent_freeze=read(args.source_freeze)
    snapshot=out/'source_snapshot';snapshot.mkdir()
    for rel,expected in parent_freeze['source_sha256'].items():
        path=PurePosixPath(rel)
        if path.is_absolute() or '..' in path.parts:raise ValueError('Invalid relative source pin')
        source=repo/rel;destination=snapshot/rel;data=source.read_bytes()
        if hashlib.sha256(data).hexdigest()!=expected:raise RuntimeError('Source changed before native import: '+rel)
        destination.parent.mkdir(parents=True,exist_ok=True);destination.write_bytes(data)
    freeze=dict(status='FROZEN_BEFORE_NATIVE_IMPORT',scenario='dinner_preparation_v4',seed=args.seed,
        private_policy=args.private_policy,physical_gpu=0,model_requests_at_launch=0,training_steps=0,
        source_sha256=parent_freeze['source_sha256'],parent_binding=proof,
        parent_freeze_sha256=sha(args.source_freeze),protocol_version=args.protocol_version,
        runtime=read(args.runtime),asset_manifest_sha256=sha(Path(args.assets)/'manifest.json'),
        timings=dict(wash=5.,chop=4.,cook=8.,control_dt=.1),max_native_seconds=500,max_decisions=64,
        implementation='frozen_backbone_supervised_head_native_evaluation'if head else'frozen_qwen27b_three_images_four_native_sources_no_training',
        **head)
    write_new(out/'execution_freeze.json',freeze)
    sys.path.insert(0,str(repo/'src'))
    native=argparse.Namespace(repo=str(repo),runtime=args.runtime,assets=args.assets,out=str(out),
        seed=args.seed,private_policy=args.private_policy,seconds=500.,wash_seconds=5.,chop_seconds=4.,
        cook_seconds=8.,setup_only=False,bird_camera='original',stove_closeup_qa=True,
        robot_controller=args.robot_controller,port=args.port,model_root=args.model_root,max_decisions=64,
        protocol_version=args.protocol_version,head_dir=args.head_dir)
    write_new(out/'private_policy_binding.json',dict(schema='dinner_native_private_policy_binding_v1',
        private_policy=freeze['private_policy'],native_argument_private_policy=native.private_policy,
        primary_reference_policy=POLICY,policy_specific_full_reference_validated=native.private_policy==POLICY,
        scope='Exact launch argument passed to the existing native workflow; not proof of policy-specific feasibility or model generalization.'))
    def interrupted(signum,frame):
        raise InterruptedError('Owned worker received signal '+str(signum))
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    try:
        from household_state_bench.native_dinner_reference import run
        run(native)
        result=read(out/'result.json')
        status=str(result['status']).upper()
        if status not in ('COMPLETE','DECISION_LIMIT','TASK_TIMEOUT'):
            raise RuntimeError('Native terminal check or unknown termination: '+status)
        audit=audit_model_episode(out,result,freeze)
        write_new(out/'model_episode_audit.json',audit)
        if audit['status']!='PASS':raise RuntimeError('Model episode provenance/video audit failed')
        print(json.dumps(dict(status=status,model_calls=result['model_calls'],success=result['success'],audit='PASS')))
    except BaseException as error:
        names=('head_request.json','head_response.json','head_decision.json','head_error.json')if head else('inference_request.json','inference_response.json','decision.json','inference_error.json')
        counts={name:len(list((out/'model_inputs').glob('decision_*/'+filename)))for name,filename in zip(
            ('saved_request_files','saved_response_files','verified_decision_files','saved_inference_error_files'),names)}
        decisions_path=out/('head_decisions.json'if head else'model_decisions.json')
        try:counts['dispatched_decision_count']=len(read(decisions_path)) if decisions_path.exists() else 0
        except (OSError,ValueError,TypeError):counts['dispatched_decision_count']=None
        write_new(out/'failure.json',dict(status='INFRASTRUCTURE_ERROR',error=repr(error),physical_gpu=0,
            optimizer_steps=0,training_steps=0,**counts))
        raise


if __name__=='__main__':main()
