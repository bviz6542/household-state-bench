"""Explicit Native3.9 component or whole reference; no model or retries."""
import argparse,hashlib,json,os,sys,traceback
from pathlib import Path


def component(world,key='laptop'):
    from household_state_bench.workspace_seated_state_v4 import PlanningSnapshot,sensor_nodes,native_state,adapter_reference_digest
    from household_state_bench.workspace_transitions import PlanningClock
    from household_state_bench.workspace_arm_transport_v6 import plan_palm_reach,carry_object_matrix,object_matrix
    from household_state_bench.workspace_human_reach_v14 import set_fraction
    w=world;w.VIEWER_TITLE='V6 PAUSED POSE DIAGNOSTIC | NOT A TASK EXECUTION'
    pins=sensor_nodes(w);initial=PlanningSnapshot(w);initial._sensor_node_keepalive=pins
    assert key in('laptop','keyboard','mouse','usb_dock','usb_cable')
    w.jobs[1]=dict(type='transport',key=key,phase='approach',held=False,points=[])
    point=w.route(1,w.items[key].translation)[-1]
    w.set_ground(1,point,w.items[key].translation)
    w.jobs[1]['upright_native']=native_state(w)
    original={k:w.mn.Matrix4(o.transformation)for k,o in w.items.items()};rows=[]
    try:
        for phase in('grasp','carry','place'):
            if phase=='place':
                w.jobs[1]['held']=True
                point=w.route(1,w.destination_root(key))[-1]
                w.set_ground(1,point,w.destination_root(key))
                desired=object_matrix(w,w.destination_root(key),3.141592653589793)
            else:desired=w.mn.Matrix4(w.items[key].transformation)if phase=='grasp'else carry_object_matrix(w,key)
            plan=plan_palm_reach(w,w.jobs[1],desired,phase,support_other=phase!='grasp')
            # Planning intentionally appends diagnostic path events. The pose
            # transaction starts AFTER these events, rather than treating an
            # append-only diagnostic log as a physical-state mutation.
            pins=sensor_nodes(w);saved=PlanningSnapshot(w);saved._sensor_node_keepalive=pins
            try:
                set_fraction(w,plan,1.)
                if phase=='grasp':
                    hypothetical_calibration=w.actor(1).ee_transform(w.HUMAN_CARRY_HAND).inverted()@w.items[key].transformation
                # Hypothetical pose-only visual placement, never a grasp/action ACK.
                if phase!='grasp':
                    w.items[key].transformation=(w.actor(1).ee_transform(w.HUMAN_CARRY_HAND)@w.jobs[1]['hand_to_object']
                        if key!='laptop'and phase=='carry'else desired)
                views=w.capture_now();name='diagnostic_'+phase
                for v in('bird','human','robot'):views['frames'][v].save(w.out/'snapshots'/(name+'_'+v+'.png'))
                w.render(name,record=False)
                rows.append(dict(phase=phase,native_time=float(w.sim.get_world_time()),
                    anatomical_receipt=plan['anatomical_receipt'],hypothetical_object_pose=phase!='grasp',
                    hypothetical_grasp_frame_calibration=phase!='grasp',native_grasp_called=False,
                    task_ACKs=0,motor_intervals=0))
            finally:
                for k,o in w.items.items():o.transformation=original[k]
                saved.restore(PlanningClock(w._plan_event))
            if phase=='grasp'and plan.get('finger_seed'):
                w.jobs[1]['finger_pose']=dict(plan['finger_seed'])
            if phase=='grasp':
                # Paused pose preflight also constrains later poses by this
                # source hand/object calibration. This is not a native grasp.
                w.jobs[1].update(held=True,hand_to_object=hypothetical_calibration)
    finally:
        for k,o in w.items.items():o.transformation=original[k]
        w.jobs.clear();clock=PlanningClock(w._plan_event)
        initial.restore_native(clock);initial.restore_controllers(clock)
        for key,value in initial.refs.items():setattr(w,key,value)
        assert all(adapter_reference_digest(k,getattr(w,k))==v for k,v in initial.ref_digests.items())
        initial.verify_native_controller(require_clock=True)
        packet=initial.adapter_packet()
        assert {k:v for k,v in packet.items()if k!='events'}=={k:v for k,v in initial.adapter.items()if k!='events'}
        assert packet['events']>=initial.adapter['events'] # intentional diagnostic events only
    w.write('motion_component.json',dict(stage='PAUSED_ANATOMICAL_POSE_COMPONENT',rows=rows,
        actual_motor_execution=False,model_calls=0,native_time_unchanged=True,original_objects_restored=True))


def reference_preflight(w):
    """Verify this V6 layout's two work poses before its first motor interval."""
    from household_state_bench.workspace_seated_state_v4 import PlanningSnapshot,sensor_nodes
    from household_state_bench.workspace_transitions import PlanningClock
    original={k:w.mn.Matrix4(o.transformation)for k,o in w.items.items()}
    placed={k:v.copy()for k,v in w.last_placed.items()};rows=[]
    for kind in('save_session','resume_work'):
        pins=sensor_nodes(w);saved=PlanningSnapshot(w);saved._sensor_node_keepalive=pins
        try:
            if kind=='resume_work':
                for k in w.items:w.place_item(k,'cable_storage'if k=='usb_cable'else'new_desk')
            w.make_pose(kind);audit=w.pose.audit();w.render('preflight_'+kind,record=False)
            assert audit['packing_work_pose_fit']
            rows.append(dict(kind=kind,audit=audit,native_time=float(w.sim.get_world_time()),task_ACKs=0))
        finally:
            for k,o in w.items.items():o.transformation=original[k]
            w.last_placed={k:v.copy()for k,v in placed.items()}
            saved.restore(PlanningClock(w._plan_event))
    w.write('v6_work_pose_preflight.json',dict(status='TWO_V6_WORK_POSES_PASS',rows=rows,
        hypothetical_device_placement=True,restored=True,motor_intervals=0,task_ACKs=0))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--plan',required=True);ap.add_argument('--plan-sha256',required=True);ap.add_argument('--lock-fd',type=int,required=True);a=ap.parse_args()
    assert sys.version_info[:2]==(3,9)and sys.platform.startswith('linux')and __debug__
    p=Path(a.plan);assert hashlib.sha256(p.read_bytes()).hexdigest()==a.plan_sha256;plan=json.loads(p.read_text())
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0'and not os.environ.get('PYTHONPATH')and not os.environ.get('PYTHONHOME')
    import fcntl
    fcntl.flock(a.lock_fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    repo=Path(plan['repo']);sys.path.insert(0,str(repo/'src'))
    sys.path.insert(0,str(repo/'vendor/prototypes/family_travel_packing_v1/source'))
    sys.path.insert(0,str(repo/'vendor/prototypes/dinner_preparation_v3/source'))
    from household_state_bench.workspace_interdependent_v6 import InterdependentWorkspaceWorld
    w=InterdependentWorkspaceWorld.__new__(InterdependentWorkspaceWorld);error=None;closed=False
    try:
        w.__init__(repo,plan['runtime'],plan['output'],plan['seed'],controls=plan['controls'])
        if plan['kind']=='motion_probe':component(w,plan.get('probe_item','laptop'))
        else:
            assert plan['kind']=='reference';reference_preflight(w);w.run()
        w.close(setup_only=plan['kind']=='motion_probe');closed=True
    except BaseException as exc:
        error=repr(exc);traceback.print_exc()
        if hasattr(w,'out'):
            w.error=error
            try:w.close(setup_only=plan['kind']=='motion_probe');closed=True
            except BaseException:
                traceback.print_exc()
                if hasattr(w,'env'):w.env.env.close();closed=True
    finally:
        Path(plan['worker_exit']).write_text(json.dumps(dict(error=error,owned_environment_closed=closed,pid=os.getpid(),seed=plan['seed'],kind=plan['kind']))+'\n')
    if error:raise RuntimeError(error)


if __name__=='__main__':main()
