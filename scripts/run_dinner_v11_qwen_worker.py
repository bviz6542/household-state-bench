"""Owned original27B evaluation after the closed V11 native reference.

The V11 layout and1024-choice public condition are explicit. Historical64-call
attempts are retained. All native/model imports occur after source, actual
reference, seed, direct-parent/model identities and inherited flock validation.
"""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

import run_dinner_v9_qwen_worker_v1 as legacy

PROTOCOL = 'dinner_v11_full_horizon_qwen27b_v1'
MODEL_ONLY_FILES = {'src/household_state_bench/dinner_v9_qwen.py'}
NATIVE_SOURCE = 'src/household_state_bench/native_dinner_reference.py'
# Authored from the actual0d55 reference and reviewed7273+V11 model entry.
# These literals are never derived from a candidate input during validation.
REFERENCE_NATIVE_LF_SHA256 = 'c4046b8251e6982e8457bdf30c42a3eac2e72f67b581dc9a6f76599d725b4101'
MODEL_NATIVE_LF_SHA256 = 'd44709637724abd7aad6687c48e8fa0643a955d490c2c4230346a7950cf2da91'
RUNTIME_SHA256 = 'f17be7614a1e984bfdf961f27addf3678a6a811c2f5a0d15e3b5ca18c06bc81b'
ASSET_MANIFEST_SHA256 = 'a1807445cf2e7ae844a43cbb52b0fb1856e667e877fada1eeb384acdce27b8b9'
CALIBRATION_SHA256 = {
    'portion_stance_plan':'30046413e3b461793f6df5e4cf5b1ee1b363b526905844a1577c31e92ac5d1b1',
    'wash_stance_plan':'bbd9f64372db0bbfb35f70fdec8f92d41c134aad64f607455a9072e60bda0bdb'}


class ScriptedReferencePath(ast.NodeTransformer):
    """These branches are false for the actual scripted_reference controller."""
    def __init__(self):
        self.in_execute=False
        self.direct_assignments=set()

    def visit_FunctionDef(self,node):
        if self.in_execute:
            return node  # Nested physical helpers must remain wholly exact.
        if node.name!='_execute':
            return self.generic_visit(node)
        self.in_execute=True
        self.direct_assignments={id(n)for n in node.body if isinstance(n,ast.Assign)}
        try:return self.generic_visit(node)
        finally:self.in_execute=False;self.direct_assignments=set()

    def visit_Assign(self, node):
        targets=[t.id for t in node.targets if isinstance(t,ast.Name)]
        if self.in_execute and id(node) in self.direct_assignments and any(t in ('latest_v9','latest_v11')for t in targets):
            if len(node.targets)!=1 or len(targets)!=1:
                raise ValueError('Unknown model-entry assignment shape')
            expressions={
                'latest_v9':[
                    "robot_controller=='frozen_qwen27b'and getattr(args,'protocol_version',None)=='dinner_full112_qwen27b_v1'",
                    "robot_controller=='frozen_qwen27b'and getattr(args,'protocol_version',None)in('dinner_full112_qwen27b_v1','dinner_v11_full_horizon_qwen27b_v1')"],
                'latest_v11':["robot_controller=='frozen_qwen27b'and getattr(args,'protocol_version',None)=='dinner_v11_full_horizon_qwen27b_v1'"]}
            allowed={ast.dump(ast.parse(s,mode='eval').body,include_attributes=False)for s in expressions[targets[0]]}
            if ast.dump(node.value,include_attributes=False)not in allowed:
                raise ValueError('Only known side-effect-free model-entry flag expressions may normalize')
            return None
        return self.generic_visit(node)

    def visit_If(self, node):
        if self.in_execute and isinstance(node.test, ast.Name) and node.test.id in ('latest_v9','latest_v11','neural_mode','teacher_mode'):
            result=[]
            for child in node.orelse:
                value=self.visit(child)
                result.extend(value if isinstance(value,list) else [] if value is None else [value])
            return result
        return self.generic_visit(node)

    def visit_Call(self, node):
        node=self.generic_visit(node)
        # Independently reviewed7273 metadata correction. Keep every physical
        # and remaining audit expression exact; recognize only these literals.
        if (self.in_execute and isinstance(node.func,ast.Name) and node.func.id=='write' and node.args
                and isinstance(node.args[0],ast.Constant) and node.args[0].value=='dining_layout_profile_v11.json'):
            if len(node.args)!=2:raise ValueError('Unknown dining actuation audit call')
            value=node.args[1]
            if not isinstance(value,ast.Call) or not isinstance(value.func,ast.Name) or value.func.id!='dict':
                raise ValueError('Unknown dining audit representation')
            fields={k.arg:k.value for k in value.keywords}
            newer={'new_post_release_position_correction_added':False,
                   'inherited_robot_endpoint_actuation':'kinematic_endpoint_assignment_after_desnap_or_place_apply',
                   'shared_human_robot_physical_release_validated':False}
            present=set(newer).intersection(fields)
            if present:
                if present!=set(newer) or 'post_release_position_correction' in fields:
                    raise ValueError('Unknown mixture of dining actuation audit fields')
                for key,expected in newer.items():
                    v=fields[key]
                    if not isinstance(v,ast.Constant) or type(v.value) is not type(expected) or v.value!=expected:
                        raise ValueError('Unreviewed dining actuation audit value')
                keywords=[]
                for keyword in value.keywords:
                    if keyword.arg=='new_post_release_position_correction_added':
                        keywords.append(ast.keyword(arg='post_release_position_correction',value=ast.Constant(False)))
                    elif keyword.arg not in newer:
                        keywords.append(keyword)
                value.keywords=keywords
            elif (not isinstance(fields.get('post_release_position_correction'),ast.Constant)
                    or fields['post_release_position_correction'].value is not False):
                raise ValueError('Unknown legacy dining actuation audit field')
        return node


def native_source_fingerprint(source):
    return hashlib.sha256(source.replace('\r\n','\n').encode('utf-8')).hexdigest()


def _normalized_reference_ast(source):
    tree=ast.parse(source)
    return ast.dump(ScriptedReferencePath().visit(tree),include_attributes=False)


def reference_path_ast(source):
    if native_source_fingerprint(source) not in (REFERENCE_NATIVE_LF_SHA256,MODEL_NATIVE_LF_SHA256):
        raise ValueError('Unreviewed whole native module; a new reference/source review is required')
    return _normalized_reference_ast(source)


def validate_reference(plan):
    repo=Path(plan['repo'])
    inputs=plan['external']
    freeze=legacy.read(inputs['reference_freeze']['path'])
    result=legacy.read(inputs['reference_result']['path'])
    closed=legacy.read(inputs['reference_group_result']['path'])
    terminal=legacy.read(inputs['reference_terminal_evidence']['path'])
    if not (closed['status']=='OWNED_REFERENCE_CLOSED' and closed['native_returncode']==0
            and closed['owned_environment_closed'] is True and closed['native_pid_absent'] is True
            and closed.get('error') is None and result.get('success') is True
            and result.get('status')=='complete' and result.get('workflow',{}).get('success') is True
            and result['workflow'].get('semantic_complete') is True
            and result.get('both_actors_empty_handed') is True
            and not result['workflow'].get('pending_transports')):
        raise ValueError('Actual V11 native current terminal and owned closure required')
    required=('observed','native_jobs_empty','container_claims_empty','same_pot_id_verified','pot_on_stove_verified')
    settings={'plate_1','plate_2','spoon_1','spoon_2','napkin_1','napkin_2','bread_side','soup_bowl_1','soup_bowl_2'}
    def true_map(value,keys):
        return isinstance(value,dict) and set(value)==set(keys) and all(v is True for v in value.values())
    if (any(terminal.get(key) is not True for key in required)
            or set(terminal.get('filled_bowl_ids',[]))!={'soup_bowl_1','soup_bowl_2'}
            or not true_map(terminal.get('hands_free'),{'robot','human'})
            or not true_map(terminal.get('dining_support'),settings)
            or not true_map(terminal.get('dining_unheld'),settings)
            or not true_map(terminal.get('cleanup_support'),{'kitchen_knife','cutting_board'})
            or not true_map(terminal.get('cleanup_unheld'),{'kitchen_knife','cutting_board'})
            or not true_map(terminal.get('containers_closed'),{'fridge','storage'})):
        raise ValueError('Actual final supported/unheld current Dinner terminal evidence required')
    if (freeze.get('scenario')!='dinner_preparation_v8'
            or freeze.get('dining_layout_profile')!='inset_columns_v11'
            or freeze.get('robot_controller')!='scripted_reference'
            or freeze.get('private_policy')!='private_dinner_priority_03'
            or freeze.get('max_native_seconds')!=900.
            or freeze.get('human_motion_profile')!='natural_v9'
            or freeze.get('portion_motion_profile')!='legacy'
            or freeze.get('timings')!=dict(wash=5.,chop=4.,cook=25.,control_dt=.1)):
        raise ValueError('Wrong actual V11 reference condition')
    argv=freeze.get('argv',[])
    def reference_argument(key):
        if not isinstance(argv,list) or argv.count(key)!=1:
            raise ValueError('Missing/duplicate actual reference physical argument: '+key)
        return argv[argv.index(key)+1]
    reference_repo=Path(reference_argument('--repo')).resolve()
    for role,expected in CALIBRATION_SHA256.items():
        supplied=Path(inputs[role]['path'])
        relative=Path(reference_argument('--'+role.replace('_','-'))).resolve().relative_to(reference_repo).as_posix()
        if freeze.get('source_sha256',{}).get(relative)!=expected or legacy.digest(supplied)!=expected:
            raise ValueError('Actual calibration role differs from qualified reference: '+role)
    runtime=Path(inputs['runtime']['path'])
    if legacy.digest(runtime)!=RUNTIME_SHA256 or legacy.read(runtime)!=freeze.get('runtime'):
        raise ValueError('Actual runtime role differs from qualified reference')
    assets=Path(plan['assets']).resolve();manifest=Path(inputs['asset_manifest']['path']).resolve()
    if (assets!=Path(reference_argument('--assets')).resolve() or manifest!=assets/'manifest.json'
            or freeze.get('asset_manifest_sha256')!=ASSET_MANIFEST_SHA256
            or legacy.digest(manifest)!=ASSET_MANIFEST_SHA256):
        raise ValueError('Actual asset root/manifest differs from qualified reference')
    native_identity=closed.get('native_identity')
    if native_identity and Path('/proc/'+str(native_identity['pid'])).exists():
        raise ValueError('The reference native process is still present')
    snapshot=Path(inputs['reference_result']['path']).parent/'source_snapshot'
    essential={NATIVE_SOURCE,'src/household_state_bench/dinner_dining_layout_v11.py',
               'src/household_state_bench/dinner_table_placement_v9.py','src/household_state_bench/dinner_workflow.py'}
    if not essential.issubset(freeze.get('source_sha256',{})):
        raise ValueError('Reference physical source contract is incomplete')
    checked=[]
    for rel, expected in freeze['source_sha256'].items():
        relpath=Path(rel)
        if relpath.is_absolute() or '..' in relpath.parts:
            raise ValueError('Unsafe reference source name')
        source=snapshot/relpath
        if legacy.digest(source)!=expected:
            raise ValueError('Reference source snapshot changed: '+rel)
        if rel==NATIVE_SOURCE:
            before=source.read_text(encoding='utf-8');after=(repo/relpath).read_text(encoding='utf-8')
            if (native_source_fingerprint(before)!=REFERENCE_NATIVE_LF_SHA256
                    or native_source_fingerprint(after)!=MODEL_NATIVE_LF_SHA256):
                raise ValueError('Reference/actor native source pair differs from the exact approved protocol')
            if reference_path_ast(before)!=reference_path_ast(after):
                raise ValueError('Scripted physical execution changed beyond explicit model-only entry branches')
        elif rel in MODEL_ONLY_FILES:
            continue  # This client was not executed by the scripted reference.
        elif legacy.digest(repo/relpath)!=expected:
            raise ValueError('Reference physical/task/calibration source changed: '+rel)
        checked.append(rel)
    return dict(reference_seed=freeze['seed'],reference_native_seconds=result.get('native_time_seconds',result.get('world_time_seconds')),
                unchanged_reference_source_files=checked,model_only_changed_files=sorted(MODEL_ONLY_FILES),
                scripted_reference_path_ast_equal=True,reference_not_model_score=True)


def inherited_main_group(plan,plan_path,plan_sha,fd):
    """Actual main-parent PID/ledger/server/source/FD binding, before Env import."""
    import fcntl
    import stat
    import run_main_qwen_task_group_v1 as main_group
    base=main_group.BASE
    ledger=base/'outputs/operator_records/three_task_seed_reservations'/(str(plan['seed'])+'.json')
    deadline=time.monotonic()+10
    while True:
        try:row=legacy.read(ledger);break
        except (FileNotFoundError,json.JSONDecodeError):
            if time.monotonic()>=deadline or not Path('/proc/'+str(os.getppid())).exists():
                raise ValueError('Actual main-parent seed ledger missing')
            time.sleep(.02)
    if (row.get('task')!='dinner' or row.get('seed')!=plan['seed']
            or row.get('parent_pid')!=os.getppid() or row.get('native_pid')!=os.getpid()
            or row.get('main_commit')!=plan['main_commit']):
        raise ValueError('Actual main-parent/native/seed/source binding differs')
    parent=legacy.process_identity(os.getppid())
    def argument(argv,key):
        if argv.count(key)!=1:raise ValueError('Missing/duplicate actual process argument: '+key)
        return argv[argv.index(key)+1]
    if str(Path(plan['repo'])/'scripts/run_main_qwen_task_group_v1.py') not in parent['argv'] or '--execute' not in parent['argv']:
        raise ValueError('Direct genuine main task-group parent required')
    group_path=argument(parent['argv'],'--plan');group_sha=argument(parent['argv'],'--plan-sha256')
    if legacy.digest(group_path)!=group_sha or row['group_plan_sha256']!=group_sha:
        raise ValueError('Actual main group plan SHA differs')
    group=legacy.read(group_path)
    if (group['schema']!='main_qwen27b_single_task_group_v1' or group['with_model'] is not True
            or group['task_id']!='dinner' or group['repo']!=plan['repo']
            or group['main_commit']!=plan['main_commit'] or group['seed']!=plan['seed']
            or group['worker']!=str(Path(__file__).resolve())
            or Path(group['worker_plan']).resolve()!=Path(plan_path).resolve()
            or group['worker_plan_sha256']!=plan_sha or group['worker_exit']!=plan['worker_exit']
            or group['output']!=plan['output'] or group['port']!=plan['port'] or group['training'] is not False):
        raise ValueError('Main parent/child task contract differs')
    source=main_group.main_checkout(plan['repo'],plan['main_commit'])
    if (plan.get('actor_source_commit')!=plan['main_commit'] or plan.get('source_branch')!='main'
            or plan.get('published_main_claim') is not True
            or plan['model_endpoint']!='http://127.0.0.1:'+str(plan['port'])):
        raise ValueError('Truthful main-source and owned-loopback model provenance required')
    records=Path(group['records']);launch=legacy.read(records/'launch.json')
    if launch['parent_pid']!=parent['pid'] or launch['plan_sha256']!=group_sha or launch['source']['commit']!=plan['main_commit']:
        raise ValueError('Actual main launch receipt differs')
    saved_server=legacy.read(records/'server_launch.json');server=legacy.process_identity(saved_server['pid'])
    if any(server[key]!=saved_server[key] for key in ('pid','start_tick','argv')) or server['ppid']!=parent['pid']:
        raise ValueError('Original owned model process identity differs')
    if (str(Path(plan['repo'])/'scripts/serve_family_qwen.py') not in server['argv']
            or argument(server['argv'],'--port')!=str(plan['port'])
            or argument(server['argv'],'--repo')!=plan['repo']
            or argument(server['argv'],'--model-root')!=plan['model_root']):
        raise ValueError('Owned original model source/port/resource differs')
    canonical=base/'outputs/operator_records/pro6000_gpu0.lock';named=canonical.stat();actual=os.fstat(fd)
    if fd<3 or not stat.S_ISREG(actual.st_mode) or (actual.st_dev,actual.st_ino)!=(named.st_dev,named.st_ino):
        raise ValueError('Inherited canonical GPU0 lock descriptor required')
    with canonical.open('a+') as probe:
        try:fcntl.flock(probe,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:pass
        else:raise ValueError('Main parent lifetime kernel lease is not held')
    h=legacy.read(plan['external']['prior_hygiene_group_result']['path'])
    if (h.get('task')!='hygiene' or h.get('seed')!=107040020 or h.get('native_pid_absent') is not True
            or h.get('server_pid_absent') is not True or h.get('cleanup_errors')
            or h.get('native_exit',{}).get('owned_environment_closed') is not True
            or Path('/proc/'+str(h['parent_pid'])).exists()):
        raise ValueError('Coordinated hygiene diagnostic needs actual owned closure')
    return dict(schema='main_owned_dinner_v11_proof_v1',parent_identity=parent,server_identity=server,
                group_plan_sha256=group_sha,source=source,port=plan['port'],
                endpoint=plan['model_endpoint'],lock=dict(path=str(canonical),fd=fd,
                st_dev=named.st_dev,st_ino=named.st_ino),inherited_fd_unchanged=True,separate_probe_blocked=True)


def execute(args):
    if os.name!='posix' or os.environ.get('CUDA_VISIBLE_DEVICES')!='0':
        raise RuntimeError('Authorized Pro6000 physicalGPU0 required')
    if any(os.environ.get(k) for k in ('PYTHONPATH','PYTHONHOME','PYTHONUSERBASE')):
        raise RuntimeError('Isolated Native3.9 without inherited overlays required')
    if sys.version_info[:2]!=(3,9) or legacy.digest(args.plan)!=args.plan_sha256:
        raise ValueError('Pinned prospective plan and Native3.9 required')
    plan=legacy.read(args.plan)
    if plan['schema']!='dinner_v11_full_horizon_qwen_plan_v1' or plan['model']!=legacy.MODEL or plan['revision']!=legacy.REVISION:
        raise ValueError('Explicit original27B V11 evaluation schema required')
    if (plan['native_python']!='/home/users/junwoojung/hri-proactive-poc-20261126/.habitat/bin/python'
            or Path(sys.executable).resolve()!=Path(plan['native_python']).resolve()
            or plan['model_root']!='/home/users/junwoojung/household-state-bench/models/Qwen3.8-27B/'+legacy.REVISION):
        raise ValueError('Exact isolated Native3.9 and existing original27B resource paths required')
    repo=Path(plan['repo']).resolve();out=legacy.output_from_plan(plan)
    for rel, expected in plan['source_sha256'].items():
        path=Path(rel)
        if path.is_absolute() or '..' in path.parts or legacy.digest(repo/path)!=expected:
            raise ValueError('Actor source pin changed: '+rel)
    for row in plan['external'].values():
        if legacy.digest(row['path'])!=row['sha256']:
            raise ValueError('External reference/input pin changed')
    contract=validate_reference(plan)
    proof=inherited_main_group(plan,args.plan,args.plan_sha256,args.lock_fd)
    if not out.is_relative_to(repo/'outputs') or out.exists():
        raise ValueError('Fresh task-owned output required')
    controls=dict(plan['native_controls'],repo=str(repo),out=str(out),runtime=plan['external']['runtime']['path'],
                  assets=plan['assets'],seed=plan['seed'],model_root=plan['model_root'],port=proof['port'],
                  portion_stance_plan=plan['external']['portion_stance_plan']['path'],
                  wash_stance_plan=plan['external']['wash_stance_plan']['path'])
    sys.path.insert(0,str(repo/'src'))
    from household_state_bench.dinner_v11_protocol import validate_args, protocol
    native=argparse.Namespace(**controls);validate_args(native)
    seeds=Path(proof['lock']['path']).parent/'dinner_seeds';seeds.mkdir(exist_ok=True)
    legacy.write_new(seeds/(str(plan['seed'])+'.json'),dict(seed=plan['seed'],pid=os.getpid(),out=str(out),plan_sha256=args.plan_sha256))
    out.mkdir(parents=True,exist_ok=False)
    legacy.write_new(out/'group_binding_verification.json',proof)
    legacy.write_new(out/'reference_physical_source_contract.json',contract)
    snapshot=out/'source_snapshot';snapshot.mkdir()
    for rel in plan['source_sha256']:
        target=snapshot/rel;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes((repo/rel).read_bytes())
    legacy.write_new(out/'execution_freeze.json',dict(plan=plan,plan_sha256=args.plan_sha256,worker_pid=os.getpid(),
                     native_python=sys.executable,group_plan_sha256=proof['group_plan_sha256'],model_requests_at_launch=0))
    legacy.write_new(out/'actuation_scope_v11.json',dict(
        new_post_release_position_repair_added_by_layout=False,
        inherited_robot_legacy_placement='desnap_then_kinematic_endpoint_assignment_preserved',
        natural_human_placement='existing_timed_FK_release_and_support_checks',
        equal_human_robot_physical_actuation_claim=False,contact_force_validated=False,
        legacy_layout_audit_false_field_scope='No NEW V11 repair; inherited robot endpoint assignment is retained'))
    legacy.write_new(out/'public_protocol.json',protocol())
    error=raw=None
    try:
        from household_state_bench.native_dinner_reference import run
        run(native)
        raw=legacy.read(out/'result.json')
    except BaseException as exc:
        error=repr(exc)
        legacy.write_new(out/'runtime_failure.json',dict(classification='UNSCORED_RUNTIME_INTERRUPTION',error=error,
                                                       task_success_scored=False,no_retry=True,traceback=traceback.format_exc()))
    finally:
        requests=list((out/'model_inputs').glob('decision_*/inference_request.json'))
        responses=list((out/'model_inputs').glob('decision_*/inference_response.json'))
        errors=list((out/'model_inputs').glob('decision_*/inference_error.json'))
        choices=legacy.read(out/'model_decisions.json') if (out/'model_decisions.json').exists() else []
        closed=legacy.read(out/'owned_cleanup.json').get('owned_environment_closed') is True if (out/'owned_cleanup.json').exists() else False
        current=legacy.closed_current_terminal(raw,error,closed)
        classification=('UNSCORED_RUNTIME_INTERRUPTION' if error or not closed else
                        'CURRENT_TERMINAL_REACHED' if current else 'BOUNDED_TASK_INCOMPLETE')
        end=dict(classification=classification,model_calls=len(responses),
            dispatched_choices=len(choices),owned_environment_closed=closed,inflight_http=len(requests)>len(responses),
            http_error=bool(errors),error=error,current_terminal=current,raw_status=None if raw is None else raw.get('status'),
            raw_result='result.json' if raw else None,max_decisions=1024,max_native_seconds=900.,
            passive_tail_not_model_samples=True,model_budget_exhausted=bool(raw and raw.get('model_budget_exhausted')),
            training_steps=0,worker_pid=os.getpid(),parent_lock_never_unlocked=True)
        legacy.write_new(out/'end_result.json',end)
        legacy.write_new(Path(plan['worker_exit']),end)
        os.close(args.lock_fd)
    if error or not closed:
        raise RuntimeError(error or 'Owned environment closure missing')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('plan','plan-sha256'):
        ap.add_argument('--'+name,required=True)
    ap.add_argument('--lock-fd',type=int,required=True)
    args=ap.parse_args()
    execute(args)


if __name__=='__main__':main()
