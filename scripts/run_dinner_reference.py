"""One isolated versioned dinner native reference on Pro6000 physical GPU0."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

UUID = 'GPU-87736b57-143b-db07-62c0-3ab60b4165d8'


def open_shared_gpu0_lock(records, *, wait=False, inherited_fd=None):
    """Keep one kernel lease across a source-admission parent/child handoff."""
    import fcntl
    import stat
    lock_path=Path(records)/'pro6000_gpu0.lock'
    if inherited_fd is not None:
        if inherited_fd<3 or wait:raise ValueError('Use one inherited shared-lock descriptor without a second wait')
        actual,named=os.fstat(inherited_fd),lock_path.stat()
        if not stat.S_ISREG(actual.st_mode)or(actual.st_dev,actual.st_ino)!=(named.st_dev,named.st_ino):
            raise ValueError('Inherited descriptor is not the shared GPU0 kernel lock')
        lock=os.fdopen(inherited_fd,'a+')
    else:lock=lock_path.open('a+')
    try:
        if wait:print('WAITING_FOR_SHARED_GPU0_KERNEL_LOCK_BEFORE_NATIVE_IMPORT',flush=True)
        fcntl.flock(lock,fcntl.LOCK_EX|(0 if wait else fcntl.LOCK_NB))
    except BaseException:
        lock.close();raise
    return lock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('repo', 'runtime', 'assets', 'out'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--private-policy', default='private_dinner_priority_01',
                        choices=['private_dinner_priority_01', 'private_dinner_priority_02', 'private_dinner_priority_03'])
    parser.add_argument('--seconds', type=float, default=400.)
    parser.add_argument('--wash-seconds', type=float, default=5.)
    parser.add_argument('--chop-seconds', type=float, default=4.)
    parser.add_argument('--cook-seconds', type=float, default=None)
    parser.add_argument('--scenario-version',default='v4',choices=['v4','v5','v6','v7','v8'])
    parser.add_argument('--cleanup-readiness-profile',default='after_cooking_v8',
                        choices=['after_cooking_v8','after_all_prep_v10'],
                        help='Explicit scripted-only V10 prep-complete cleanup; old references stay unchanged')
    parser.add_argument('--setup-only', action='store_true')
    parser.add_argument('--tool-geometry-qa',action='store_true',help='Save actual drawable/body frames and skeleton setup for operator inspection')
    parser.add_argument('--bird-camera', default='original', choices=['original', 'fixed_public_v1'],
                        help='Optional setup-time fixed camera selected using public geometry only')
    parser.add_argument('--stove-closeup-qa', action='store_true',
                        help='Separate fixed stove camera for operator QA, never a model image')
    parser.add_argument('--robot-controller',default='scripted_reference',choices=['scripted_reference','scripted_teacher'])
    parser.add_argument('--protocol-version',default='v3',choices=['v3'])
    parser.add_argument('--max-decisions',type=int,default=64)
    parser.add_argument('--teacher-perturbation',default='none',choices=['none','duplicate_first_supply_once'])
    parser.add_argument('--wait-for-gpu0',action='store_true',help='Wait on the shared kernel lock before any native import or seed claim')
    parser.add_argument('--gpu0-lock-fd',type=int,help='Reuse the shared kernel lock inherited from a source-admission parent')
    parser.add_argument('--portion-stance-plan',help='Native-validated fixed-layout V8 human stance calibration JSON')
    parser.add_argument('--wash-stance-plan',help='Measured natural_v9 wash approach proposal; the full run must walk and revalidate it')
    parser.add_argument('--human-motion-profile',default='legacy',choices=['legacy','natural_v9'])
    parser.add_argument('--dining-layout-profile',default='original_v9',
                        choices=['original_v9','inset_columns_v11'],
                        help='Explicit V11 scene layout: move the two setting columns 2cm inward; sizes and bowl clearance guards unchanged')
    parser.add_argument('--portion-motion-profile',default='match_human',choices=['match_human','legacy'],
                        help='A full revised-preparation reference can retain validated legacy serving motions')
    parser.add_argument('--motion-showcase',action='store_true',help='Operator-only bounded human motion engineering render, not a task trial')
    parser.add_argument('--motion-showcase-stage',default='all',choices=['all','preparation','pickup_place','wash','chop','stir','portion','wash_materials','wash_approach_calibration'],
                        help='Isolate one operator-only motion without replaying completed stages')
    parser.add_argument('--natural-portion-calibration',action='store_true',
                        help='Setup-only bounded native serving-stance calibration for natural_v9')
    parser.add_argument('--dining-placement-qa',action='store_true',
                        help='Setup-only native two-bowl placement check; not a task or model trial')
    args = parser.parse_args()
    if args.human_motion_profile!='legacy'and args.scenario_version!='v8':
        raise ValueError('Natural human motion currently binds the unchanged V8 task only')
    if args.dining_layout_profile!='original_v9'and(args.scenario_version!='v8'or args.human_motion_profile!='natural_v9'):
        raise ValueError('V11 layout requires the existing V8 dinner task and natural_v9 transport')
    if args.wash_stance_plan and(args.human_motion_profile!='natural_v9'or args.setup_only):
        raise ValueError('A wash approach proposal belongs to a full natural_v9 reference')
    if args.human_motion_profile=='natural_v9'and not args.setup_only and not args.wash_stance_plan:
        raise ValueError('A full revised reference requires a measured wash approach proposal')
    if args.portion_motion_profile=='legacy'and(args.human_motion_profile!='natural_v9'or(args.setup_only and not(
            (args.motion_showcase and args.motion_showcase_stage=='portion')or args.dining_placement_qa))):
        raise ValueError('A serving-only legacy override needs a full revised reference or its isolated serving showcase')
    if args.dining_placement_qa and(not args.setup_only or args.human_motion_profile!='natural_v9'
            or args.motion_showcase or args.natural_portion_calibration or args.tool_geometry_qa):
        raise ValueError('Dining placement QA is a separate setup-only natural_v9 primitive check')
    if args.motion_showcase and(not args.setup_only or args.human_motion_profile!='natural_v9' or args.tool_geometry_qa):
        raise ValueError('Showcase requires setup-only natural_v9 and separate tool geometry QA')
    if args.motion_showcase_stage!='all'and not args.motion_showcase:
        raise ValueError('A selected motion stage is an operator-only showcase option')
    if args.natural_portion_calibration and(not args.setup_only or args.human_motion_profile!='natural_v9'
            or args.motion_showcase or args.tool_geometry_qa or args.portion_stance_plan):
        raise ValueError('Natural serving calibration needs a fresh setup-only natural_v9 run')
    if args.human_motion_profile=='natural_v9'and args.tool_geometry_qa:
        raise ValueError('Use motion-showcase for the natural profile; the legacy geometry calibration keeps its original timings')
    if args.tool_geometry_qa and not args.setup_only:
        raise ValueError('Geometry QA is a setup-only engineering probe, never a task rollout')
    if args.cook_seconds is None:
        args.cook_seconds=25. if args.scenario_version in('v5','v6','v7','v8') else 8.
    scenario_id='dinner_preparation_'+args.scenario_version
    if args.cleanup_readiness_profile!='after_cooking_v8':
        sys.path.insert(0,str(Path(args.repo).resolve()/'src'))
        from household_state_bench.dinner_cleanup_v10 import workflow_class_for_profile
        workflow_class_for_profile(args)  # Before kernel lock, GPU, output or seed admission.
    if args.scenario_version=='v8'and not args.setup_only and not args.portion_stance_plan:
        raise ValueError('Full V8 reference requires the validated native serving-stance calibration')
    if args.scenario_version in('v5','v6','v7','v8')and args.robot_controller!='scripted_reference':
        raise ValueError('Expanded Dinner currently supports native scripted references only; its model protocol is pending')
    if not all(math.isfinite(x) and x > 0 for x in (args.seconds,args.wash_seconds,args.chop_seconds,args.cook_seconds)):
        raise ValueError('Use finite positive native-time limits and authored durations')
    if args.robot_controller=='scripted_teacher'and(args.seconds!=500 or args.max_decisions!=64 or args.setup_only
            or args.bird_camera!='original'or not args.stove_closeup_qa
            or(args.wash_seconds,args.chop_seconds,args.cook_seconds)!=(5.,4.,8.)):
        raise ValueError('Teacher requires the unchanged v3 cameras/timings,64choices and500native seconds')
    if args.teacher_perturbation!='none'and(args.robot_controller!='scripted_teacher'
            or args.private_policy not in('private_dinner_priority_01','private_dinner_priority_02')):
        raise ValueError('Recovery perturbation requires scripted teacher and training policy01/02')
    if os.name != 'posix' or os.environ.get('CUDA_VISIBLE_DEVICES') != '0':
        raise RuntimeError('Native runs require the authorized Linux server and physical GPU0')
    repo, out = Path(args.repo).resolve(), Path(args.out).resolve()
    if not out.is_relative_to(repo / 'outputs') or out.exists():
        raise ValueError('Choose a fresh output under this repository outputs/')
    records = repo / 'outputs/operator_records'
    records.mkdir(parents=True, exist_ok=True)
    # An admission parent can retain the same open-file-description across
    # deployment and native execution, so another queued job cannot enter
    # between those phases. The child still closes its lease after Env close.
    try:
        lock=open_shared_gpu0_lock(records,wait=args.wait_for_gpu0,inherited_fd=args.gpu0_lock_fd)
    except BlockingIOError:
        raise RuntimeError('A coordinated GPU0 group already owns the kernel lock')
    gpu = subprocess.check_output(['nvidia-smi', '-i', '0', '--query-gpu=uuid,memory.free',
                                   '--format=csv,noheader,nounits'], text=True)
    uuid, free = [x.strip() for x in gpu.strip().split(',')]
    if uuid != UUID or int(free) < 4096:
        raise RuntimeError('Pro6000 GPU0 identity/free-memory check failed')
    out.mkdir(parents=True, exist_ok=False)
    seeds = records / 'dinner_seeds'; seeds.mkdir(exist_ok=True)
    with (seeds / (str(args.seed) + '.json')).open('x') as stream:
        json.dump(dict(seed=args.seed, pid=os.getpid(), output=str(out), scenario=scenario_id), stream)
    owner = dict(status='DINNER_NATIVE_REFERENCE', pid=os.getpid(), output=str(out), physical_gpu=0,
                 lock=str(records / 'pro6000_gpu0.lock'), source=str(Path(__file__).resolve()))
    (records / 'gpu0_current_owner.json').write_text(json.dumps(owner, indent=2))
    source_paths = [Path(__file__).resolve()]
    if args.portion_stance_plan:
        plan=Path(args.portion_stance_plan).resolve()
        if not plan.is_relative_to(repo/'outputs')or not plan.is_file():raise ValueError('Use a preserved native calibration under outputs/')
        source_paths.append(plan)
    if args.wash_stance_plan:
        plan=Path(args.wash_stance_plan).resolve()
        if not plan.is_relative_to(repo/'outputs')or not plan.is_file():raise ValueError('Use a preserved wash approach proposal under outputs/')
        source_paths.append(plan)
    source_paths += sorted((repo / 'src/household_state_bench').glob('*dinner*.py'))
    source_paths += [repo / 'src/household_state_bench/family_visualization.py']
    if args.human_motion_profile=='natural_v9':
        source_paths += [repo/'src/household_state_bench'/name for name in(
            'workspace_transport.py','workspace_pose.py','native_family_pose.py')]
        source_paths += [repo/'vendor/prototypes/family_travel_packing_v1'/name for name in(
            'source/partnr_bridge/dinner_visuals.py','SOURCE_MANIFEST.json')]
    source_paths += sorted((repo / 'benchmark/scenarios'/scenario_id).rglob('*.json'))
    if args.cleanup_readiness_profile=='after_all_prep_v10':
        source_paths += [repo/'benchmark/profiles/dinner_cleanup_v10/profile.json',
                         repo/'src/household_state_bench/data/dinner_cleanup_v10.json']
    source_paths += sorted((repo / 'vendor/prototypes/dinner_preparation_v3').rglob('*.py'))
    source_paths += [repo / 'vendor/prototypes/dinner_preparation_v3/SOURCE_MANIFEST.json']
    if args.robot_controller=='scripted_teacher':
        source_paths += [repo/'src/household_state_bench/data/scenarios/dinner_preparation_v4'/('inference_protocol_'+version+'.json')for version in('v2','v3')]
    snapshot = out / 'source_snapshot'; snapshot.mkdir()
    hashes = {}
    for path in source_paths:
        relative = path.relative_to(repo)
        destination = snapshot / relative; destination.parent.mkdir(parents=True, exist_ok=True)
        data = path.read_bytes(); destination.write_bytes(data)
        hashes[str(relative)] = hashlib.sha256(data).hexdigest()
    freeze = dict(status='FROZEN_BEFORE_NATIVE_IMPORT', scenario=scenario_id, seed=args.seed,
        private_policy=args.private_policy, model_requests=0, training_steps=0, physical_gpu=0, gpu_uuid=uuid,
        source_sha256=hashes, runtime=json.loads(Path(args.runtime).read_text()),
        asset_manifest_sha256=hashlib.sha256((Path(args.assets) / 'manifest.json').read_bytes()).hexdigest(),
        timings=dict(wash=args.wash_seconds, chop=args.chop_seconds, cook=args.cook_seconds, control_dt=.1),
        v6_mechanics=None if args.scenario_version!='v6'else dict(stir_after_each_add_seconds=4.,
            human_can_supply_ingredients=True,chop_uses_tool_grasp=True,tool_ee=1),
        v7_mechanics=None if args.scenario_version!='v7'else dict(require_serving_handoff=True,
            require_postcook_cleanup=True,rendered_liquid_contact_required=True,walking=True,visual_only_observation=True),
        v8_mechanics=None if args.scenario_version!='v8'else dict(serve_in_bowls=True,shared_postcook_tasks=True,
            pot_stays_on_stove=True,portion_seconds_per_bowl=16. if args.human_motion_profile=='natural_v9'and args.portion_motion_profile!='legacy'else 12.,scoops_per_bowl=2,initial_empty_bowls='serving_counter',
            require_postcook_cleanup=True,rendered_liquid_contact_required=True,walking=True,visual_only_observation=True),
        setup_only=args.setup_only, bird_camera=args.bird_camera, stove_closeup_qa=args.stove_closeup_qa,
        tool_geometry_qa=args.tool_geometry_qa,human_motion_profile=args.human_motion_profile,motion_showcase=args.motion_showcase,
        wash_stance_plan=args.wash_stance_plan,
        portion_motion_profile=args.portion_motion_profile,
        dining_layout_profile=args.dining_layout_profile,
        motion_showcase_stage=args.motion_showcase_stage,
        natural_portion_calibration=args.natural_portion_calibration,
        max_native_seconds=args.seconds, argv=list(sys.argv), native_python=sys.executable,
        pid=os.getpid(), implementation='scripted_current_gt_teacher_no_model'if args.robot_controller=='scripted_teacher'else'scripted_kinematic_native_reference',
        robot_controller=args.robot_controller,protocol_version=args.protocol_version,max_decisions=args.max_decisions,
        teacher_perturbation=args.teacher_perturbation)
    if args.cleanup_readiness_profile=='after_all_prep_v10':
        from household_state_bench.dinner_cleanup_v10 import PUBLIC_RULE
        freeze['cleanup_readiness_profile']=dict(id=args.cleanup_readiness_profile,
            public_rule=PUBLIC_RULE,native_qualification='PENDING_BEFORE_THIS_RUN',
            old_Qwen_protocol_reused=False)
    (out / 'execution_freeze.json').write_text(json.dumps(freeze, indent=2))
    sys.path.insert(0, str(repo / 'src'))
    try:
        from household_state_bench.native_dinner_reference import run
        run(args)
        if args.robot_controller=='scripted_teacher':
            from household_state_bench.dinner_native_teacher import write_teacher_dataset
            write_teacher_dataset(repo,out)
    except BaseException as error:
        (out / 'failure.json').write_text(json.dumps(dict(error=repr(error), pid=os.getpid(),
            teacher_perturbation=args.teacher_perturbation,training_eligible=False), indent=2))
        raise
    finally:
        owner.update(status='DINNER_REFERENCE_CHILD_EXIT', pid=None, last_pid=os.getpid())
        (records / 'gpu0_current_owner.json').write_text(json.dumps(owner, indent=2))
        lock.close()


if __name__ == '__main__':
    main()
