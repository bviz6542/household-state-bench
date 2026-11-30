"""One independently gated full scripted attempt; no model, retries or task reward."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

UUID='GPU-87736b57-143b-db07-62c0-3ab60b4165d8'


def reference_checklist(world,complete):
    """Attach actual records, but leave native validation to independent review."""
    source=world.repo/'benchmark/scenarios/after_work_hygiene_v1/checklist.json'
    value=json.loads(source.read_text(encoding='utf-8'));value['native_ready']=False
    value['stage']='CPU_CONTRACT_TESTED'
    evidence={}
    for name in ('workflow_events.json','reference_terminal.json','reference_motion_samples.json',
                 'native_asset_frame_diagnostics.json','frame_metadata.jsonl','video_receipt.json','owned_cleanup.json'):
        path=world.out/name
        if path.is_file():evidence[name]=hashlib.sha256(path.read_bytes()).hexdigest()
    value['actual_reference_attempt']=dict(current_terminal_and_clean_video_recorded=complete,
        independent_actual_audit='PENDING',model_runs=0,evidence_sha256=evidence,
        semantic_limits='Authored kinematic care gestures; no fluid, oral/skin contact, biological cleanliness or medical efficacy proof.')
    for row in value['checks']:
        if row['id'] in ('native_scale_orientation_collision_and_support','layout_reach_grasp_release_and_navigation',
            'exclusive_ownership_and_ack_gated_transitions','explicit_work_commit_and_membership_semantics',
            'exact_three_same_tick_camera_inputs','raw_input_demo_overlay_and_caption_provenance',
            'actual_action_wait_log_and_reproducibility_freeze','complete_native_reference_and_final_current_state_audit'):
            row['status']='PENDING';row['evidence']=[dict(path=k,sha256=v) for k,v in evidence.items()]
            row['note']='Actual attempt records attached; independent current-state/geometry/motion/input/video audit required.'
    world.write('reference_checklist.json',value)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',required=True);parser.add_argument('--plan',required=True)
    parser.add_argument('--plan-sha256',required=True);parser.add_argument('--execute',action='store_true')
    args=parser.parse_args();repo=Path(args.repo).resolve();sys.path.insert(0,str(repo/'src'))
    from household_state_bench.hygiene_reference_plan import validate_plan
    receipts={};plan=validate_plan(repo,args.plan,args.plan_sha256,receipts=receipts)
    if not args.execute:
        print(json.dumps(dict(status='FULL_REFERENCE_FILE_GATES_PASS_NO_NATIVE',plan_sha256=args.plan_sha256,native_calls=0)))
        return
    if os.name!='posix' or tuple(sys.version_info[:2])!=(3,9) or os.environ.get('CUDA_VISIBLE_DEVICES')!='0':
        raise RuntimeError('Native3.9 on authorized Pro6000 Linux physicalGPU0 only')
    if os.environ.get('PYTHONPATH') or os.environ.get('PYTHONHOME'):raise RuntimeError('No system-Python overlay in native runtime')
    if hashlib.sha256(os.environ.get('LD_LIBRARY_PATH','').encode()).hexdigest()!=plan['native_ld_sha256']:
        raise RuntimeError('Exact frozen native-only LD environment required')
    import fcntl
    records=repo/'outputs/operator_records';records.mkdir(parents=True,exist_ok=True)
    lock=(records/'pro6000_gpu0.lock').open('a+');fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    world=None;reference=None;final=None;primary=None;traceback=None;cleanup_error=None
    try:
        raw=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True)
        uuid,free=[x.strip() for x in raw.strip().split(',')]
        if uuid!=UUID or int(free)<4096:raise RuntimeError('Physical GPU0 UUID/admission failed')
        registry=records/'hygiene_seeds';registry.mkdir(exist_ok=True)
        with (registry/(str(plan['seed'])+'.json')).open('x') as stream:
            json.dump(dict(seed=plan['seed'],pid=os.getpid(),scope='full_scripted_reference',plan_sha256=args.plan_sha256),stream)
        (records/'gpu0_current_owner.json').write_text(json.dumps(dict(pid=os.getpid(),tag='hygiene_reference',output=plan['output'],gpu_lock_held=True)))
        from household_state_bench.hygiene_reference_world import HygieneReferenceWorld
        from household_state_bench.hygiene_reference import HygieneReference
        world=HygieneReferenceWorld.__new__(HygieneReferenceWorld)
        world.__init__(repo,plan,plan['output'],plan_sha256=args.plan_sha256,pre_native_receipts=receipts)
        reference=HygieneReference(world,private_policy=plan['private_policy'],control_budget=plan['control_budget'],prerequisites=receipts['prerequisites'])
        final=reference.run();world.reference_current_terminal_verified=True
    except BaseException as error:
        primary=error;traceback=error.__traceback__
        if world is not None and getattr(world,'out',None) and world.out.is_dir():
            try:world.write('failure.json',dict(error=repr(error),pid=os.getpid(),reference_complete=False))
            except BaseException:pass
    finally:
        try:
            if reference is not None:
                try:reference.preserve_evidence()
                except BaseException as error:cleanup_error=error
            if world is not None and hasattr(world,'env'):
                receipt=world.close();receipt['pid']=os.getpid();world.write('owned_cleanup.json',receipt)
                if not receipt['owned_environment_closed'] or receipt['errors'] or receipt.get('lingering_grasps'):
                    world.write('cleanup_failure.json',receipt);cleanup_error=RuntimeError('Reference cleanup/video evidence failed')
        except BaseException as error:cleanup_error=error
        finally:
            fcntl.flock(lock.fileno(),fcntl.LOCK_UN);lock.close()
    complete=primary is None and cleanup_error is None and final is not None
    if world is not None and getattr(world,'out',None) and world.out.is_dir():
        try:
            reference_checklist(world,complete)
            if cleanup_error is not None:world.write('cleanup_failure_summary.json',dict(error=repr(cleanup_error),primary_failure_preserved=primary is not None))
            if complete:world.write('reference_result.json',dict(status='SCRIPTED_REFERENCE_PASS',final=final,model_result=False,
                source_video='hygiene_reference.mp4',native_ready=False,native_ready_requires_independent_actual_audit=True))
        except BaseException as error:
            if cleanup_error is None:cleanup_error=error
    if primary is not None:raise primary.with_traceback(traceback)
    if cleanup_error is not None:raise cleanup_error
    if not complete:raise RuntimeError('Full reference did not finish')


if __name__=='__main__':main()
