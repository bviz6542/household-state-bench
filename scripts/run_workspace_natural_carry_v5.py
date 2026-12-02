"""One explicit owned Native3.9 reference or geometry-only seated probe."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--plan',required=True);ap.add_argument('--plan-sha256',required=True);ap.add_argument('--lock-fd',type=int,required=True);a=ap.parse_args()
    assert __debug__ and sys.version_info[:2]==(3,9) and sys.platform.startswith('linux')
    p=Path(a.plan);assert hashlib.sha256(p.read_bytes()).hexdigest()==a.plan_sha256
    plan=json.loads(p.read_text());repo=Path(plan['repo']);assert repo.parent==Path('/home/users/junwoojung/household-state-bench/task_worktrees')
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0'and not os.environ.get('PYTHONPATH')and not os.environ.get('PYTHONHOME')
    import fcntl
    fcntl.flock(a.lock_fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    sys.path.insert(0,str(repo/'src'))
    from household_state_bench.workspace_natural_carry_v5 import NaturalCarryWorkspaceWorld as SeatedWorkspaceWorld
    from household_state_bench.workspace_seated_state_v4 import PlanningSnapshot,native_state,sensor_nodes
    from household_state_bench.workspace_transitions import PlanningClock
    world=SeatedWorkspaceWorld.__new__(SeatedWorkspaceWorld);error=None;closed=False
    try:
        world.__init__(repo,plan['runtime'],plan['output'],plan['seed'],controls=plan['controls'])
        if plan['kind']=='route_probe':
            rows=[];clock=float(world.sim.get_world_time())
            world.sim.pathfinder.save_nav_mesh(str(world.out/'layout.navmesh'))
            for uid in(0,1):
                for key in world.items:
                    for endpoint in('source','destination'):
                        target=world.items[key].translation if endpoint=='source'else world.destination_root(key)
                        try:
                            points=world.route(uid,target)
                            rows.append(dict(uid=uid,item=key,endpoint=endpoint,supported=True,points=[x.tolist()for x in points]))
                        except RuntimeError as failure:rows.append(dict(uid=uid,item=key,endpoint=endpoint,supported=False,error=repr(failure)))
            assert float(world.sim.get_world_time())==clock and not world.flow.completed_work and not world.flow.claims
            world.write('seated_route_probe.json',dict(status='READ_ONLY_ROUTE_PROBE_COMPLETE',rows=rows,native_steps=0,task_action_ACKs=0,model_calls=0))
            world.close(setup_only=True);closed=True
        elif plan['kind']=='pose_probe':
            original={k:world.mn.Matrix4(o.transformation)for k,o in world.items.items()};placed={k:v.copy()for k,v in world.last_placed.items()};rows=[];clock=float(world.sim.get_world_time())
            for kind in('save_session','connect_dock','resume_work'):
                # Keep actual pybind scene-node wrappers alive, exactly as the
                # reused V15 planning path does; no sensor identity waiver.
                pins=sensor_nodes(world);saved=PlanningSnapshot(world)
                saved._sensor_node_keepalive=pins
                try:
                    if kind!='save_session':
                        for k in world.items:world.place_item(k,'cable_storage'if k=='usb_cable'else'new_desk')
                    world.make_pose(kind)
                    audit=world.pose.audit();world.render('pose_only_'+kind,record=False)
                    rows.append(dict(kind=kind,audit=audit,native_time=float(world.sim.get_world_time()),task_action_ACKs=0))
                finally:
                    for k,o in world.items.items():o.transformation=original[k]
                    world.last_placed={k:v.copy()for k,v in placed.items()}
                    saved.restore(PlanningClock(world._plan_event))
            assert float(world.sim.get_world_time())==clock and not world.flow.completed_work and not world.flow.claims and not world.jobs
            world.write('seated_pose_probe.json',dict(status='THREE_SEATED_POSES_PASS',rows=rows,native_steps=0,task_action_ACKs=0,model_calls=0,restored=True,not_a_task_reference=True))
            world.close(setup_only=True);closed=True
        else:
            assert plan['kind']=='reference';world.run();world.close();closed=True
    except BaseException as exc:
        error=repr(exc);traceback.print_exc()
        if hasattr(world,'out'):
            world.error=error
            try:world.close(setup_only=plan['kind']=='pose_probe');closed=True
            except BaseException:
                traceback.print_exc()
                if hasattr(world,'env'):world.env.env.close();closed=True
    finally:
        q=Path(plan['worker_exit']);q.write_text(json.dumps(dict(error=error,owned_environment_closed=closed,pid=os.getpid(),seed=plan['seed'],kind=plan['kind']))+'\n')
    if error:raise RuntimeError(error)


if __name__=='__main__':main()
