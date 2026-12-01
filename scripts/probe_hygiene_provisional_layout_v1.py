"""ROOT-only initial hygiene placement/raw geometry diagnostic; no action test.

The child owns the single shared GPU0 flock. A future reviewed wait-only parent
must preserve actual returncode/owned exit; it must not hold another OFD lock
while starting this child. No automatic launch, retry, model or native step.
"""
import argparse
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

def main():
    if not __debug__: raise RuntimeError('Optimized execution is forbidden')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', required=True); parser.add_argument('--plan', required=True)
    parser.add_argument('--plan-sha256', required=True); parser.add_argument('--execute', action='store_true')
    args = parser.parse_args(); repo = Path(args.repo).resolve()
    if Path(__file__).resolve() != repo/'scripts/probe_hygiene_provisional_layout_v1.py':
        raise ValueError('Execute the exact task-owned child')
    sys.path.insert(0, str(repo/'src'))
    from household_state_bench import hygiene_provisional_layout as h
    p, runtime, source, rows, layout, out, control = h.preflight(repo, args.plan, args.plan_sha256)
    if not args.execute: raise ValueError('No run: explicit --execute required after ROOT review/freeze')
    if (os.name != 'posix' or os.environ.get('CUDA_VISIBLE_DEVICES') != '0'
            or any(os.environ.get(k) for k in ('PYTHONPATH','PYTHONHOME','PYTHONOPTIMIZE'))):
        raise RuntimeError('Pro6000 Linux native3.9 physicalGPU0 without overlays required')
    import fcntl
    records = control/'outputs/operator_records'; records.mkdir(parents=True, exist_ok=True)
    with (records/'pro6000_gpu0.lock').open('a+') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if h.preflight(repo, args.plan, args.plan_sha256) != (p,runtime,source,rows,layout,out,control):
            raise RuntimeError('Exact controls changed after shared lock acquisition')
        owner_path = records/'gpu0_current_owner.json'
        previous = h.read(owner_path) if owner_path.exists() else {}
        for key in ('pid','parent_pid','server_pid','native_pid','parent','server','native'):
            value = previous.get(key); pid = value.get('pid') if isinstance(value,dict) else value
            if type(pid) is int and pid != os.getpid() and Path('/proc',str(pid)).exists():
                raise RuntimeError('Prior owned GPU group still live; no adoption or signals')
        uuid, free = [v.strip() for v in subprocess.check_output(['nvidia-smi','-i','0',
            '--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'], text=True).strip().split(',')]
        if uuid != h.GPU_UUID or int(free) < 4096: raise RuntimeError('GPU0 UUID/4GiB admission failed')
        seeds = records/'hygiene_seeds'; seeds.mkdir(exist_ok=True)
        with (seeds/(str(p['seed'])+'.json')).open('x', encoding='utf-8') as stream:
            json.dump(dict(seed=p['seed'],pid=os.getpid(),output=str(out),plan_sha256=args.plan_sha256,
                           status='RESERVED_BEFORE_ENV_NOT_INITIALIZATION_PROOF',mode=h.MODE),stream)
        out.mkdir(exist_ok=False)
        report = dict(kind='hygiene_provisional_initial_layout_v1', status='STARTED', pid=os.getpid(),
            seed=p['seed'], plan_sha256=args.plan_sha256, mode=h.MODE, initialization={},
            templates={k:dict(status='NOT_ATTEMPTED') for k in h.ORDER}, attempted_templates=[], regions={}, support_rays={},
            FRAME_BOUND=False, anchor_ready=False, action_authority=False, native_authority=False,
            semantic_anchor_validated=False, live_drawable_membership_verified=False,
            physical_contact_validated=False, native_ready=False, prerequisite_pass=False,
            actor_initial_authored_placements='NOT_ATTEMPTED', explicit_control_steps=0, motor_commands=0,
            initial_authoring_pose_calls=0, initial_authoring_readbacks_verified=0,
            six_tool_grip_and_tip_operational_checks='NOT_ATTEMPTED', eight_gestures='NOT_ATTEMPTED',
            full_workflow='NOT_ATTEMPTED', model_calls=0, workflow_commits=0, owned_environment_closed=False,
            policy='STOP_FIRST_IMPORT_CANDIDATE_OR_FIXED_SUPPORT_UNSUPPORTED_NO_SEARCH_RETRY_CORRECTION',
            authority='INITIAL_AUTHORING_RAW_ONLY_NOT_ASSET_FRAME_OR_TASK_READY')
        h.write(owner_path, dict(tag='hygiene_provisional_layout_v1',pid=os.getpid(),physical_gpu=0,output=str(out),gpu_lock_held=True))
        try:
            shutil.copyfile(args.plan, out/'plan.json')
            for rel in p['source_sha256']:
                target = out/'source_snapshot'/rel; target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(repo/rel,target)
            for name,row in p['descriptor_proof'].items(): shutil.copyfile(row['path'],out/(name+'.json'))
            for key in ('source_review','layout_review','visual_candidate_review'):
                shutil.copyfile(p[key]['path'],out/(key+'.json'))
            # Bind every actually loaded repository helper before native imports.
            loaded = {}
            for rel in h.PYTHON_CLOSURE - {'scripts/probe_hygiene_provisional_layout_v1.py'}:
                name = 'household_state_bench' if rel.endswith('/__init__.py') else 'household_state_bench.'+Path(rel).stem
                module = importlib.import_module(name)
                actual = Path(module.__file__).resolve()
                if actual != (repo/rel).resolve() or h.sha(actual) != p['source_sha256'][rel]:
                    raise RuntimeError('Loaded repository source binding differs: '+rel)
                loaded[rel] = dict(path=str(actual),sha256=h.sha(actual))
            report['loaded_repository_sources'] = loaded
            h.run_layout(repo,p,runtime,source,rows,layout,out,report)
        except BaseException as error:
            report.update(status='DIAGNOSTIC_ERROR',error=repr(error)); raise
        finally:
            h.write(out/'result.json',report)
            current = h.read(owner_path)
            if current.get('pid') == os.getpid():
                h.write(owner_path,dict(current,status='EXITING',gpu_lock_held=False))
        if report['status'] == 'DIAGNOSTIC_ERROR': raise RuntimeError('Diagnostic invariant or owned cleanup failed')


if __name__ == '__main__': main()
