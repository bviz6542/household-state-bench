"""Separate V2 numeric-binding entry; immutable V1 execute/closure guards reused.

CPU freeze reserves no seed. Actual execution still requires ROOT's fresh group,
prospective plan, original pinned27B and inherited whole-lifetime GPU0 flock.
"""
import argparse
import json
from pathlib import Path
import traceback

import run_dinner_v9_qwen_worker_v1 as v1


def source_paths(repo):
    return sorted(set(v1.source_paths(repo))|{Path(repo)/'scripts/run_dinner_v9_qwen_worker_v2.py'})


def freeze(args):
    required=('repo','runtime','assets','out','model_root','seed','portion_stance_plan','wash_stance_plan')
    if any(getattr(args,k,None)is None for k in required):raise ValueError('Freeze requires '+','.join(required))
    repo=Path(args.repo).resolve();out=Path(args.out).resolve()
    if not out.is_relative_to(repo/'outputs')or out.exists():raise ValueError('Fresh V2 output required; preserve V1')
    if type(args.seed)is not int or args.seed<0:raise ValueError('ROOT-inventoried fresh seed required')
    reference=repo/'docs/evidence/dinner_motion_connection_v9/full112/execution_freeze.json'
    v1.validate_reference(v1.read(reference));external={}
    for key in('runtime','portion_stance_plan','wash_stance_plan'):
        p=Path(getattr(args,key)).resolve()
        if not p.is_file():raise FileNotFoundError(p)
        h=v1.digest(p)
        if key in v1.CALIBRATIONS and h!=v1.CALIBRATIONS[key]:raise ValueError('Changed full112 calibration: '+key)
        external[key]=dict(path=str(p),sha256=h)
    assets=Path(args.assets).resolve();manifest=assets/'manifest.json'
    if v1.digest(manifest)!=v1.ASSET_MANIFEST:raise ValueError('Retain exact full112 asset manifest')
    external['asset_manifest']=dict(path=str(manifest),sha256=v1.digest(manifest))
    external['reference_freeze']=dict(path=str(reference),sha256=v1.digest(reference))
    plan=dict(schema='dinner_full112_qwen27b_plan_v1',runtime_binding_version=2,
        status='CPU_FROZEN_NOT_EXECUTED',repo=str(repo),out=str(out),output=str(out),seed=args.seed,
        model_root=str(Path(args.model_root).resolve()),model=v1.MODEL,revision=v1.REVISION,
        native_python=v1.read(args.runtime)['native_python'],assets=str(assets),external=external,
        source_sha256={p.relative_to(repo).as_posix():v1.digest(p)for p in source_paths(repo)},
        native_controls=dict(scenario_version='v8',human_motion_profile='natural_v9',portion_motion_profile='legacy',
            private_policy='private_dinner_priority_03',wash_seconds=5.,chop_seconds=4.,cook_seconds=25.,seconds=900.,
            max_decisions=64,setup_only=False,bird_camera='original',stove_closeup_qa=True,
            robot_controller='frozen_qwen27b',protocol_version=v1.PROTOCOL,coordinate_binding_version=2),
        generation=dict(greedy=True,max_tokens=192,thinking=False,hardmask=False,output_repair=False),
        passive_tail='After64 completed choices, no new robot choices; unchanged human/native work continues to current terminal or900native seconds.',
        source_and_motion_limit='V2 changes only supplied public numeric representation. V1 source/raw/consumed seed preserved. Motor branches remain unscored if unsupported.',
        no_server_start=True,no_training=True,no_seed_reservation_at_freeze=True)
    path=Path(args.freeze_plan);path.parent.mkdir(parents=True,exist_ok=True);v1.write_new(path,plan)
    print(json.dumps(dict(status=plan['status'],plan=str(path),sha256=v1.digest(path),source_count=len(plan['source_sha256']))))


def execute(args):
    if v1.digest(args.plan)!=args.plan_sha:raise ValueError('Changed V2 prospective plan')
    p=v1.read(args.plan);rel='scripts/run_dinner_v9_qwen_worker_v2.py'
    if(p.get('runtime_binding_version')!=2 or p.get('native_controls',{}).get('coordinate_binding_version')!=2
            or p['source_sha256'].get(rel)!=v1.digest(__file__)):
        raise ValueError('Explicit source-pinned V2 binding required; do not retry V1')
    try:return v1.execute(args)
    except BaseException:
        # The inner native wrapper keeps the original traceback before V1's
        # preserved repr-only end contract. This outer trace is supplementary.
        try:
            out=v1.output_from_plan(p)
            if out.is_dir():
                with(out/'runtime_entry_traceback_v2.txt').open('x',encoding='utf-8')as f:f.write(traceback.format_exc())
        except BaseException:pass
        raise


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--freeze-plan');a.add_argument('--plan');a.add_argument('--plan-sha');a.add_argument('--execute',action='store_true')
    a.add_argument('--group-binding');a.add_argument('--group-binding-sha');a.add_argument('--parent-lock-fd',type=int)
    for k in('repo','runtime','assets','out','model-root','portion-stance-plan','wash-stance-plan'):a.add_argument('--'+k)
    a.add_argument('--seed',type=int);args=a.parse_args()
    if args.freeze_plan:
        if args.execute or args.plan:raise ValueError('Freeze and execute are separate manual operations')
        freeze(args)
    elif args.execute and all(getattr(args,k)is not None for k in('plan','plan_sha','group_binding','group_binding_sha','parent_lock_fd')):
        execute(args)
    else:a.error('Use --freeze-plan, or all exact group-bound --plan/--execute arguments')


if __name__=='__main__':main()
