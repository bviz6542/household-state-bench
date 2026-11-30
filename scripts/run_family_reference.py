"""Explicit one-run native family reference on authorized Pro6000 physical GPU0."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',required=True);parser.add_argument('--runtime',required=True)
    parser.add_argument('--out',required=True);parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--setup-only',action='store_true')
    parser.add_argument('--private-policy',default='private_priority_01',
                        choices=['private_priority_01','private_priority_02','private_priority_03'])
    parser.add_argument('--max-seconds',type=float,default=500.)
    args=parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='0':raise RuntimeError('Only physical GPU0 may be used')
    gpu=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True)
    uuid,free=[v.strip() for v in gpu.strip().split(',')]
    if uuid!='GPU-87736b57-143b-db07-62c0-3ab60b4165d8' or int(free)<4096:raise RuntimeError('Pro6000 GPU0 identity/free-memory gate failed')
    root=Path(args.repo).resolve();sys.path.insert(0,str(root/'src'))
    if Path(args.out).exists():raise FileExistsError('Preserve existing run output; choose a new run')
    registry=root/'outputs/operator_records/family_seeds'
    registry.mkdir(parents=True,exist_ok=True)
    with (registry/(str(args.seed)+'.json')).open('x') as stream:
        json.dump({'seed':args.seed,'pid':os.getpid(),'output':args.out,'scope':'new_family_engineering_reference'},stream)
    from household_state_bench.native_family_world import FamilyWorld
    world=FamilyWorld.__new__(FamilyWorld)
    try:
        world.__init__(root,args.runtime,args.out,args.seed)
        import habitat_sim
        world.write('execution_freeze.json',{'seed':args.seed,'private_policy':args.private_policy,
            'physical_gpu':0,'gpu_uuid':uuid,'CUDA_VISIBLE_DEVICES':'0',
            'max_seconds':args.max_seconds,'pack_seconds':4.,'finish_seconds':1.2,'control_dt':world.dt,
            'private_policy_is_model_input':False,'setup_only':args.setup_only,
            'native_python':sys.version,'habitat_sim_version':getattr(habitat_sim,'__version__','unreported'),
            'frozen_before_first_physics_tick':world.tick==0 and float(world.sim.get_world_time())==0.,
            'source_and_asset_freeze':'run_config.json','initial_layout':'initial_layout_audit.json'})
        if args.setup_only:world.setup_probe()
        else:
            from household_state_bench.native_family_reference import run_reference
            run_reference(world,private_policy=args.private_policy,max_seconds=args.max_seconds)
    except BaseException as error:
        out=Path(args.out)
        if out.is_dir():(out/'failure.json').write_text(json.dumps({'error':repr(error),'pid':os.getpid()},indent=2))
        raise
    finally:
        if hasattr(world,'env'):
            world.close()
            (Path(args.out)/'owned_cleanup.json').write_text(json.dumps({'pid':os.getpid(),
                'owned_environment_closed':True,'physical_gpu':0,'signals_to_other_processes':0},indent=2))


if __name__=='__main__':main()
