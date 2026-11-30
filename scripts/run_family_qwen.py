"""One actual family Qwen evaluation; local model server must already be owned.

Never starts/downloads a model or chooses a GPU beyond authorized Pro6000 GPU0.
Requires a successful native reference audit before executing the evaluation.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('repo','runtime','out','model-root','reference-audit'):
        parser.add_argument('--'+name,required=True)
    parser.add_argument('--port',type=int,required=True)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--private-policy',default='private_priority_01',
                        choices=['private_priority_01','private_priority_02','private_priority_03'])
    parser.add_argument('--condition',default='identity_captioned',choices=['identity_captioned','raw_vision','current_caption','native_state_diagnostic'])
    parser.add_argument('--protocol-version',choices=['v2','v3','v4','v5'],default=None,
                        help='Default V2 images/captions or V3 native-state diagnostic; V4 image-only rules; V5 privileged joint control')
    parser.add_argument('--max-seconds',type=float,default=500.)
    parser.add_argument('--max-decisions',type=int,default=64)
    parser.add_argument('--wait-seconds',type=float,default=1.)
    args=parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='0':raise RuntimeError('Only physical GPU0 may be used')
    gpu=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True)
    uuid,free=[x.strip()for x in gpu.strip().split(',')]
    if uuid!='GPU-87736b57-143b-db07-62c0-3ab60b4165d8' or int(free)<4096:
        raise RuntimeError('Authorized Pro6000 GPU0 identity/free-memory gate failed')
    audit_path=Path(args.reference_audit).resolve()
    audit=json.loads(audit_path.read_text(encoding='utf-8'))
    video=[row for row in audit.get('checks',[])if row.get('name')=='source_video_hash_and_optional_actual_decode']
    if (audit.get('status')!='PASS' or audit.get('decode_video_requested')is not True
            or len(video)!=1 or video[0].get('evidence',{}).get('decoded')is not True):
        raise RuntimeError('A successful independently decoded native-reference audit is required')
    root=Path(args.repo).resolve();sys.path.insert(0,str(root/'src'))
    from household_state_bench.native_family_qwen import select_public_protocol
    protocol_version=select_public_protocol(args.condition,args.protocol_version)
    if Path(args.out).exists():raise FileExistsError('Preserve previous evaluation output; choose a fresh run')
    registry=root/'outputs/operator_records/family_seeds';registry.mkdir(parents=True,exist_ok=True)
    with (registry/(str(args.seed)+'.json')).open('x') as stream:
        json.dump({'seed':args.seed,'pid':os.getpid(),'output':args.out,'scope':'qwen_family_evaluation'},stream)
    from household_state_bench.family_qwen_policy import LocalFamilyQwen
    from household_state_bench.native_family_world import FamilyWorld
    from household_state_bench.native_family_qwen import run_qwen_evaluation
    world=FamilyWorld.__new__(FamilyWorld)
    try:
        client=LocalFamilyQwen(args.port,model_root=args.model_root)
        world.__init__(root,args.runtime,args.out,args.seed)
        snapshot=world.out/'source_snapshot'
        snapshot_paths=('scripts/run_family_qwen.py','src/household_state_bench/family_qwen_policy.py',
                         'src/household_state_bench/native_family_qwen.py',
                         'src/household_state_bench/family_observable_state.py',
                         'benchmark/scenarios/family_travel_packing_v2/inference_protocol_v2.json',
                         'src/household_state_bench/data/scenarios/family_travel_packing_v2/inference_protocol_v2.json',
                         'benchmark/scenarios/family_travel_packing_v2/inference_protocol_v3.json',
                         'src/household_state_bench/data/scenarios/family_travel_packing_v2/inference_protocol_v3.json')
        if protocol_version=='v4':
            snapshot_paths+=('benchmark/scenarios/family_travel_packing_v2/inference_protocol_v4.json',
                             'src/household_state_bench/data/scenarios/family_travel_packing_v2/inference_protocol_v4.json')
        if protocol_version=='v5':
            snapshot_paths+=('benchmark/scenarios/family_travel_packing_v2/inference_protocol_v5.json',
                             'src/household_state_bench/data/scenarios/family_travel_packing_v2/inference_protocol_v5.json')
        for relative in snapshot_paths:
            source=root/relative;target=snapshot/relative;target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(source.read_bytes())
        world.write('qwen_execution_freeze.json',dict(seed=args.seed,private_policy=args.private_policy,
            physical_gpu=0,gpu_uuid=uuid,CUDA_VISIBLE_DEVICES='0',model_source=client.provenance,
            reference_audit=str(audit_path),reference_audit_sha256=hashlib.sha256(audit_path.read_bytes()).hexdigest(),
            observation_condition=args.condition,public_protocol_version=protocol_version,max_seconds=args.max_seconds,max_decisions=args.max_decisions,
            observation_assistance='PRIVILEGED_NATIVE_CURRENT_STATE_ASSISTANCE' if args.condition=='native_state_diagnostic' else 'none',
            wait_seconds=args.wait_seconds,inference_native_time='paused',private_policy_is_model_input=False,
            frozen_before_first_physics_tick=world.tick==0 and float(world.sim.get_world_time())==0.,
            three_images='bird,human,robot',candidate_mask='complete static grammar; no private GT filtering'))
        run_qwen_evaluation(world,client,args.private_policy,args.max_seconds,
            condition=args.condition,protocol_version=protocol_version,max_decisions=args.max_decisions,wait_seconds=args.wait_seconds)
    except BaseException as error:
        if Path(args.out).is_dir():
            (Path(args.out)/'failure.json').write_text(json.dumps({'error':repr(error),'pid':os.getpid()},indent=2))
        raise
    finally:
        if hasattr(world,'env'):
            world.close()
            (Path(args.out)/'owned_cleanup.json').write_text(json.dumps(dict(pid=os.getpid(),
                owned_environment_closed=True,physical_gpu=0,signals_to_other_processes=0),indent=2))


if __name__=='__main__':main()
