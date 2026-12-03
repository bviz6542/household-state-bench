"""Owned original27B evaluation after the closed V11 native reference.

The V11 layout and1024-choice public condition are explicit. Historical64-call
attempts are retained. All native/model imports occur after source, actual
reference, seed, direct-parent/model identities and inherited flock validation.
"""
import argparse
import ast
import json
import os
from pathlib import Path
import sys
import traceback

import run_dinner_v9_qwen_worker_v1 as legacy

PROTOCOL = 'dinner_v11_full_horizon_qwen27b_v1'
MODEL_ONLY_FILES = {'src/household_state_bench/dinner_v9_qwen.py'}
NATIVE_SOURCE = 'src/household_state_bench/native_dinner_reference.py'


class ScriptedReferencePath(ast.NodeTransformer):
    """These branches are false for the actual scripted_reference controller."""
    def visit_Assign(self, node):
        if any(isinstance(t, ast.Name) and t.id in ('latest_v9','latest_v11') for t in node.targets):
            return None
        return self.generic_visit(node)

    def visit_If(self, node):
        if isinstance(node.test, ast.Name) and node.test.id in ('latest_v9','latest_v11','neural_mode','teacher_mode'):
            result=[]
            for child in node.orelse:
                value=self.visit(child)
                result.extend(value if isinstance(value,list) else [] if value is None else [value])
            return result
        return self.generic_visit(node)


def reference_path_ast(source):
    tree=ast.parse(source)
    return ast.dump(ScriptedReferencePath().visit(tree),include_attributes=False)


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
            if reference_path_ast(source.read_text(encoding='utf-8'))!=reference_path_ast((repo/relpath).read_text(encoding='utf-8')):
                raise ValueError('Scripted physical execution changed beyond explicit model-only entry branches')
        elif rel in MODEL_ONLY_FILES:
            continue  # This client was not executed by the scripted reference.
        elif legacy.digest(repo/relpath)!=expected:
            raise ValueError('Reference physical/task/calibration source changed: '+rel)
        checked.append(rel)
    return dict(reference_seed=freeze['seed'],reference_native_seconds=result.get('native_time_seconds',result.get('world_time_seconds')),
                unchanged_reference_source_files=checked,model_only_changed_files=sorted(MODEL_ONLY_FILES),
                scripted_reference_path_ast_equal=True,reference_not_model_score=True)


def execute(args):
    if os.name!='posix' or os.environ.get('CUDA_VISIBLE_DEVICES')!='0':
        raise RuntimeError('Authorized Pro6000 physicalGPU0 required')
    if any(os.environ.get(k) for k in ('PYTHONPATH','PYTHONHOME','PYTHONUSERBASE')):
        raise RuntimeError('Isolated Native3.9 without inherited overlays required')
    if sys.version_info[:2]!=(3,9) or legacy.digest(args.plan)!=args.plan_sha:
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
    proof=legacy.verify_group(args.group_binding,args.group_binding_sha,args.parent_lock_fd)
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
    legacy.write_new(seeds/(str(plan['seed'])+'.json'),dict(seed=plan['seed'],pid=os.getpid(),out=str(out),plan_sha256=args.plan_sha))
    out.mkdir(parents=True,exist_ok=False)
    legacy.write_new(out/'group_binding_verification.json',proof)
    legacy.write_new(out/'reference_physical_source_contract.json',contract)
    snapshot=out/'source_snapshot';snapshot.mkdir()
    for rel in plan['source_sha256']:
        target=snapshot/rel;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes((repo/rel).read_bytes())
    legacy.write_new(out/'execution_freeze.json',dict(plan=plan,plan_sha256=args.plan_sha,worker_pid=os.getpid(),
                     native_python=sys.executable,group_binding_sha256=args.group_binding_sha,model_requests_at_launch=0))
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
        legacy.write_new(out/'end_result.json',dict(classification=classification,model_calls=len(responses),
            dispatched_choices=len(choices),owned_environment_closed=closed,inflight_http=len(requests)>len(responses),
            http_error=bool(errors),error=error,current_terminal=current,raw_status=None if raw is None else raw.get('status'),
            raw_result='result.json' if raw else None,max_decisions=1024,max_native_seconds=900.,
            passive_tail_not_model_samples=True,model_budget_exhausted=bool(raw and raw.get('model_budget_exhausted')),
            training_steps=0,worker_pid=os.getpid(),parent_lock_never_unlocked=True))
        os.close(args.parent_lock_fd)
    if error or not closed:
        raise RuntimeError(error or 'Owned environment closure missing')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('plan','plan-sha','group-binding','group-binding-sha'):
        ap.add_argument('--'+name,required=True)
    ap.add_argument('--parent-lock-fd',type=int,required=True)
    ap.add_argument('--execute',action='store_true')
    args=ap.parse_args()
    if not args.execute:
        raise ValueError('Explicit manual group execution required')
    execute(args)


if __name__=='__main__':main()
