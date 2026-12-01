"""Runnable workspace use-frame v3-r11 fixed80; one profile shared by reference and Qwen.

This new authored profile retains all four devices/five works and original
thresholds. No prior failed run is repaired or reclassified. SDK imports stay
inside the existing explicit constructor; this module performs no native run.
"""
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

from .workspace_native import WorkspaceWorld
from .workspace_transition_world import WorkspaceTransitionWorld, API_PINS
from .workspace_transition_state import PlanningSnapshot, native_state, controllers, sensor_nodes
from .workspace_transitions import (InteractionLeases, DEADLINE, PlanningClock, TOL, LIMITS,
    rigid, deltas, rotation_quaternion, rotation_matrix, slerp, interpolate_joints, check_interval, require_remaining)
from .workspace_gait_v8 import advance_human_route, interpolate_rigid, control_joints
from .workspace_facing_v9 import face_human
from .workspace_workflow import parse_action
from .workspace_release_after_retract_v5 import advance_release_retract, commit_release_after_actual_retract

PROFILE = 'benchmark/scenarios/workspace_relocation_v2/useframe_pi_v3_r11.json'
PROTOCOL = 'benchmark/scenarios/workspace_relocation_v2/inference_protocol_useframe_v3_r11.json'
VERSION = 'workspace_dedicated_useframe_pi_v3_r11_fixed80'
TASK_DEADLINE = 300.


def rotate_offset(station, offset):
    """One declared use-frame: old identity, dedicated desk Ry(pi)."""
    if station not in ('old_desk', 'new_desk'): raise ValueError('Unknown station')
    return [-float(offset[0]), -float(offset[1])] if station == 'new_desk' else [float(v) for v in offset]


def require_controls(controls, repo, runtime):
    if controls.get('version') != VERSION or controls.get('status') != 'FROZEN_ROOT_EXECUTION':
        raise ValueError('Exact new-version ROOT execution controls required')
    if hashlib.sha256(Path(runtime).read_bytes()).hexdigest() != controls['runtime_sha256']:
        raise ValueError('Frozen runtime bytes differ')
    for relative, expected in controls['source_sha256'].items():
        p = (Path(repo)/relative).resolve()
        if not p.is_relative_to(Path(repo).resolve()) or hashlib.sha256(p.read_bytes()).hexdigest() != expected:
            raise ValueError('Frozen source/input differs: '+relative)
    if set(controls['installed_transition_sources']) != set(API_PINS): raise ValueError('Exact three installed controller sources required')
    for module, path in controls['installed_transition_sources'].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != API_PINS[module]:
            raise ValueError('Installed controller source changed')
    profile = json.loads((Path(repo)/PROFILE).read_text(encoding='utf-8'))
    if (profile['version'] != VERSION or profile['new_desk_use_yaw_rad'] != math.pi
            or profile['front_distance_m'] != .625 or profile['snap_tolerance_m'] != .04
            or profile['navmesh_radius_m'] != .25 or profile['work_count'] != 5 or profile['movable_count'] != 4
            or profile['transition_intervals'] != 80 or profile['transition_samples'] != 81
            or profile['post_retract_release_ACK'] is not True
            or profile.get('wait_intervals') != 50 or profile.get('max_native_seconds') != TASK_DEADLINE):
        raise ValueError('Frozen authored use-frame/unchanged geometry gates differ')
    return profile


def export_useframe_input(repo, out, views, current):
    from .workspace_inputs import export_input
    metadata = export_input(repo, out, views, current,
        provenance=dict(camera_metadata=views['cameras'], same_tick_raw_input=True))
    protocol_path = Path(repo)/PROTOCOL
    protocol = json.loads(protocol_path.read_text(encoding='utf-8'))
    prompt = protocol['neutral_prompt']+'\nIMAGE CONDITION: identity_captioned; images ordered bird, human, robot.\n'
    target = Path(out)/'prompt.txt'; target.write_text(prompt, encoding='utf-8')
    metadata.update(schema='workspace_three_view_useframe_v3_r11', base_protocol_sha256=metadata['protocol_sha256'],
        protocol_sha256=hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
        prompt_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
        runtime_version=VERSION, future_human_plan_included=False, viewer_progress_in_model_inputs=False)
    (Path(out)/'metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    return metadata, protocol


def absolute_path_fixed80(start, goal, groups):
    """Predeclared fixed80: 79 moving intervals and one real endpoint barrier.

    The returned N+1 states include alpha0.  No adaptive subdivision after a failed sample, extra
    endpoint solver, N growth or alternative path is offered.
    """
    import numpy as np
    values = deltas(start, goal, groups)
    L = max([1] + [math.ceil(values[k]/LIMITS[k]) for k in LIMITS])
    if L+1 > 80: raise RuntimeError('One fixed path exceeds 80 intervals')
    N = 80
    first, last = rigid(start['F']), rigid(goal['F'])
    B, C = interpolate_rigid(goal['B'], goal['B'], 0.), rigid(goal['C'])
    if (np.max(np.abs(rigid(start['C'])-C)) > TOL
            or np.max(np.abs(rigid(start['B'])[:3, 3]-B[:3, 3])) > TOL):
        raise RuntimeError('Fixed base anchor/C changed; no hidden frame translation')
    qa, qb = rotation_quaternion(first), rotation_quaternion(last)
    states = []
    for index in range(N+1):
        alpha = min(index/(N-1), 1.)
        F = interpolate_rigid(first, last, alpha)
        O = C @ np.linalg.inv(B) @ F
        if np.max(np.abs(B @ np.linalg.inv(C) @ O-F)) > TOL: raise RuntimeError('Paired frame rebase did not preserve F')
        states.append(dict(index=index, alpha=alpha, barrier=index == N,
                           F=F.tolist(), B=B.tolist(), C=C.tolist(), O=rigid(O).tolist(),
                           q=control_joints(interpolate_joints(start['q'], goal['q'], groups, alpha), groups)))
    return dict(N=N, L=L, planned_states=len(states), endpoint_deltas=values, states=states,
                foot_contact='UNVALIDATED', force='UNVALIDATED', whole_pose='UNVALIDATED')


class WorkspaceUseFrameWorld(WorkspaceTransitionWorld):
    def __init__(self, repo, runtime, out, seed, private_policy='prepare_first', *, controls, mode='reference'):
        self.transition_enabled = False
        self.profile = require_controls(controls, repo, runtime)
        if mode not in ('reference', 'qwen'): raise ValueError('Reference or Qwen mode required')
        self.mode, self.robot_client = mode, None
        self.decisions, self.robot_feedback, self.robot_pending = [], [], None
        self.policy_requests = 0
        self.release_support_records = []
        self.max_decisions = 64; self.wait_intervals = 50
        self.controls = deepcopy(controls)
        self._operator_phase = None; self._operator_started = None
        self._operator_heartbeat('IDLE')
        # Deliberately use the NEW profile, without the old all-five paused
        # prerequisite. The unchanged gates are checked at actual admission.
        WorkspaceWorld.__init__(self, repo, runtime, out, seed, private_policy, TASK_DEADLINE, 'root_heading_once_v1')
        from functools import partial
        from .workspace_camera_v10 import candidates
        self.capture_views = partial(self.capture_views, camera_candidate_factory=candidates)
        for module, expected in API_PINS.items():
            loaded = sys.modules.get(module)
            if loaded is None or hashlib.sha256(Path(loaded.__file__).read_bytes()).hexdigest() != expected:
                raise RuntimeError('Loaded controller source differs: '+module)
        self.interactions = InteractionLeases(); self.transition = None
        self.transition_records, self.planning_records = [], []
        self.transition_enabled = True; self.runtime_version = VERSION
        self.previous_human = native_state(self); controllers(self)
        compose = self.compose
        def labelled(views, current, progress=None, **kwargs):
            kwargs['title'] = 'Workspace relocation | '+('QWEN27B' if self.mode == 'qwen' else 'SCRIPTED REFERENCE')
            return compose(views, current, progress, **kwargs)
        self.compose = labelled
        self.write('useframe_profile.json', self.profile)
        self.write('execution_controls.json', self.controls)
        config = json.loads((self.out/'run_config.json').read_text(encoding='utf-8'))
        config.update(stage='NEW_VERSION_ACTUAL_WORK_ADMISSION', runtime_version=VERSION,
            controller=mode, pose_transition_implemented=True, all_five_preflight_required=False,
            original_work_predicates_preserved=True, native_ready=False)
        self.write('run_config.json', config)

    def _operator_heartbeat(self, phase):
        if phase != self._operator_phase:
            self._operator_phase = phase; self._operator_started = time.time()
        path = Path(self.controls['heartbeat_path'])
        path.parent.mkdir(parents=True, exist_ok=True)
        value = dict(phase=phase, started_unix=self._operator_started, pid=os.getpid())
        temp = path.with_suffix('.tmp'); temp.write_text(json.dumps(value)+'\n', encoding='utf-8'); temp.replace(path)

    def _plan_event(self, value):
        if not getattr(self, '_planning_active', False): phase = 'IDLE'
        elif value.get('restoration'): phase = 'RESTORING'
        else: phase = 'PLANNING'
        self._operator_heartbeat(phase)
        return super()._plan_event(value)

    def _plan(self, job, entry):
        self._planning_active = True
        self._planning_transaction = getattr(self, '_planning_transaction', 0)+1
        self._plan_event(dict(stage='PLAN_START', direction='ENTRY' if entry else 'EXIT'))
        clock = PlanningClock(self._plan_event)
        self._planning_started = clock.started
        clock.check('snapshot_inventory_before')
        # Keep the original exact snapshot class and all identity/matrix gates.
        # A pybind wrapper lifetime is a hypothesis, not a native-owner proof.
        pin_nodes = sensor_nodes(self)
        pin_before = {name: id(node) for name, node in pin_nodes.items()}
        snapshot = PlanningSnapshot(self)
        snapshot._sensor_node_keepalive = pin_nodes
        self.planning_records.append(dict(sensor_wrapper_keepalive_before=pin_before,
            snapshot_sensor_ids=dict(snapshot.sensor_ids), wrapper_lifetime_hypothesis=True))
        clock.check('snapshot_inventory_after')
        original_error = None; path = None; payload = None
        try:
            clock.check('before_endpoint_or_exit_capture')
            if entry:
                self._endpoint_once(job['work_kind'], clock)
                payload = dict(pose=self.pose, work_targets=self.work_targets, work_motion=self.work_motion,
                               work_motion_links=self.work_motion_links)
                goal = native_state(self)
            else:
                goal = job['entry_snapshot'].native
            path = absolute_path_fixed80(snapshot.native, goal, snapshot.native['groups'])
            measurements = []; previous = snapshot.native
            for state in path['states']:
                measured = self._apply_state(state, clock)
                if measured['native_time'] != snapshot.native['native_time']:
                    raise RuntimeError('Hypothetical FK path advanced native time')
                measurements.append(dict(index=state['index'], alpha=state['alpha'], barrier=state['barrier'],
                    native=measured, deltas=check_interval(previous, measured, snapshot.native['groups'])))
                previous = measured
            path['measured_hypothetical_states'] = measurements
            clock.check('path_validated')
        except BaseException as failure:
            original_error = failure
            try: failed = native_state(self)
            except Exception as read_error: failed = dict(read_error=repr(read_error))
            try:
                self.write('transition_failed_planning_before_restore.json', dict(error=repr(failure), current=failed,
                           lease=deepcopy(self.interactions.items), phase=job['phase']))
            except Exception as logging_error:
                self.planning_records.append(dict(primary_failure=repr(failure), failure_record_write_error=repr(logging_error)))
        finally:
            restore_error = None
            try: restored = snapshot.restore(clock)
            except BaseException as failure:
                restore_error = failure; restored = dict(error=repr(failure))
            try: pin_after = {name: id(node) for name, node in sensor_nodes(self).items()}
            except Exception as pin_read_error: pin_after = dict(read_error=repr(pin_read_error))
            row = dict(sensor_wrapper_keepalive=dict(before=pin_before, after=pin_after,
                           snapshot_ids=dict(snapshot.sensor_ids), wrapper_lifetime_hypothesis=True,
                           native_owner_change_allowed=False),
                       direction='ENTRY' if entry else 'EXIT', error=repr(original_error) if original_error else None,
                       restore_error=repr(restore_error) if restore_error else None,
                       restoration=restored, planning_timed_out=clock.timed_out, path=path)
            self.transition_records.append(row)
            logging_error = None
            try: self.write('transition_planning_records.json', self.transition_records)
            except Exception as failure: logging_error = failure
            self._planning_active = False
            try: self._plan_event(dict(stage='PLAN_FAILED' if original_error or restore_error else 'PLAN_DONE',
                                       restoration_passed=restore_error is None))
            except Exception as failure:
                if logging_error is None: logging_error = failure
            if restore_error is not None:
                if original_error is not None: raise original_error from restore_error
                raise restore_error
            if logging_error is not None and original_error is None: raise logging_error
        if original_error is not None: raise original_error
        if clock.timed_out: raise TimeoutError('Timed-out planning cannot produce work ACK')
        if entry:
            require_remaining(float(self.sim.get_world_time()), self.world_start, deadline=self.max_seconds, intervals=path['N'],
                              work_seconds=self.flow.durations[job['work_kind']], reserve_exit=True)
            job['entry_snapshot'] = snapshot
            for key, value in payload.items(): setattr(self, key, value)
        else:
            require_remaining(float(self.sim.get_world_time()), self.world_start, deadline=self.max_seconds, intervals=path['N'])
        # Paired-frame alpha0 application must preserve the already visible
        # restored F/q/anchor. It does not consume or skip an actual interval.
        alpha0 = self._apply_state(path['states'][0])
        check_interval(snapshot.native, alpha0, snapshot.native['groups'])
        self.transition = dict(path=path, index=0, direction='ENTRY' if entry else 'EXIT')
        job['phase'] = 'ENTER' if entry else 'EXIT'
        self.interactions.items[job['key']]['phase'] = job['phase']

    def place_at(self, obj, station, offset, yaw=0.):
        point = rotate_offset(station, offset)
        return WorkspaceWorld.place_at(self, obj, station, point, float(yaw)+(math.pi if station == 'new_desk' else 0.))

    def place_item(self, key, station):
        physical = 'new_desk' if station == 'cable_storage' else station
        p = self.place_at(self.items[key], physical, self.anchors[physical][key], 0.)
        self.last_placed[key] = p.copy(); return p

    def destination(self, key):
        offset = rotate_offset('new_desk', self.anchors['new_desk'][key])
        p = self.centers['new_desk'].copy(); p[0] += offset[0]; p[2] += offset[1]; p[1] = self.tops['new_desk']
        return p

    def route(self, uid, target):
        target = self.np.asarray(target, dtype=float)
        station = min(self.centers, key=lambda k: float(self.np.linalg.norm((target-self.centers[k])[[0, 2]])))
        side = -1. if station == 'new_desk' else 1.
        desired = self.np.asarray([target[0], .18, self.centers[station][2]+side*.625])
        snapped = self.np.asarray(self.sim.pathfinder.snap_point(self.mn.Vector3(desired)), dtype=float)
        error = float(self.np.linalg.norm((snapped-desired)[[0, 2]]))
        self.event('useframe_single_front_snap', actor='human' if uid else 'robot', station=station,
            declared=desired.tolist(), actual=snapped.tolist(), xz_error_m=error, tolerance_m=.04)
        if not self.np.isfinite(snapped).all() or error > .04:
            raise RuntimeError('New authored single use-side point blocked; no fallback/search')
        path = self.hs.ShortestPath(); path.requested_start = self.sim.pathfinder.snap_point(self.actor(uid).base_pos)
        path.requested_end = self.mn.Vector3(snapped)
        if not self.sim.pathfinder.find_path(path): raise RuntimeError('No native path to one authored use-side point')
        self.event('useframe_native_route', station=station, actor='human' if uid else 'robot',
            geodesic_distance=float(path.geodesic_distance), declared=desired.tolist(), actual=snapped.tolist())
        return [self.np.asarray(p, dtype=float) for p in path.points][1:] or [snapped]

    def focus(self, kind, hypothetical=False):
        key = 'keyboard' if kind == 'install_keyboard' else 'mouse' if kind == 'install_mouse' else 'laptop'
        station = 'old_desk' if kind == 'prepare_laptop' else 'new_desk'
        p = self.destination(key) if hypothetical and station == 'new_desk' else self.np.asarray(self.items[key].translation, dtype=float).copy()
        p[1] = self.tops[station]+(.025 if key == 'laptop' else .024)
        if key == 'laptop': p[2] += .05*(-1. if station == 'new_desk' else 1.)
        return p

    def make_pose(self, kind, hypothetical=False):
        from .workspace_pose import _quaternion_increment
        center = self.focus(kind, hypothetical); sign = 1. if kind == 'prepare_laptop' else -1.
        if kind == 'install_mouse': offsets = [[0., 0, 0], [-.15*sign, 0, 0]]
        else:
            span = .10 if 'laptop' in kind or kind == 'typing' else .08
            offsets = [[-span*sign, 0, 0], [span*sign, 0, 0]]
        targets = [center+self.np.asarray(v) for v in offsets]; self.work_targets = targets
        self.pose = self.merge_pose(self.env, self.mn.Vector3(self.np.mean(targets, axis=0)),
            [self.mn.Vector3(v) for v in targets], face_target=True)
        key = 'keyboard' if kind == 'install_keyboard' else 'mouse' if kind == 'install_mouse' else 'laptop'
        # Persistent admitted job supplies the current item, never a future GT.
        self.validate_work_endpoint(kind)
        facing = self.pose_gate_records[-1]
        errors = self.hand_distances(); a = list(self.pose.joints); b = list(a); animated = []; self.work_motion_links = []
        native = self.actor(1).sim_obj
        for link in native.get_link_ids():
            name = native.get_link_name(link).lower()
            if int(native.get_link_num_joint_pos(link)) == 4 and ('wrist' in name or 'index1' in name):
                start = int(native.get_link_joint_pos_offset(link))
                b[start:start+4] = _quaternion_increment(a[start:start+4], 0, .06).tolist()
                animated.append(name); self.work_motion_links.append(int(link))
        if not animated: raise RuntimeError('Native wrist/finger motion mapping unavailable')
        self.work_motion = (a, b); self.pose.joints = b; self.pose.apply()
        endpoint_errors = self.hand_distances(); self.pose.joints = a; self.pose.apply()
        self.pose_records.append(dict(kind=kind, tick=self.tick, useframe=VERSION, item=key,
            hand_targets=[v.tolist() for v in targets], hand_errors_m=errors,
            actual_hand_positions=[v.tolist() for v in self.measure_hands(self.actor(1))],
            motion_endpoint_hand_errors_m=endpoint_errors, authored_motion_joints=animated,
            device_front_cosine_to_human=facing['device_front_cosine_to_human'],
            human_forward_cosine_to_target=facing['human_forward_cosine_to_target'],
            device_up_world_y=facing['device_up_world_y'], hypothetical_setup_probe=bool(hypothetical),
            native_method=self.pose.method, motion_amplitude_rad=.06, motion_period_seconds=.8))
        if max(errors+endpoint_errors) > .12: raise RuntimeError('Original .12m actual hand gate rejected new profile')

    def _feedback(self, action, outcome, success, tick_start, detail):
        row = dict(action=action, outcome=outcome, success=bool(success), start_tick=int(tick_start),
                   end_tick=int(self.tick), detail=str(detail))
        self.robot_feedback.append(row); self.write('robot_feedback.json', self.robot_feedback)

    def _schedule_robot(self):
        if 0 in self.jobs or self.robot_pending is not None: return
        if len(self.decisions) >= self.max_decisions:
            self.robot_pending = dict(action='LITERAL_PASSIVE_WAIT_AFTER_CAP', start=self.tick,
                remaining=self.wait_intervals, outcome='WAIT_COMPLETED', success=False, detail='No new model generation; fixed decision cap')
            return
        views = self.capture_now(); now = float(self.sim.get_world_time())
        current = dict(tick=int(self.tick), native_time_seconds=now, frame_id=int(self.frames), ack_id=len(self.events),
                       robot_action=self.current_action(0), human_action=self.current_action(1), captions=[], current_objects=[])
        directory = self.out/'model_inputs'/('decision_%04d'%len(self.decisions))
        metadata, protocol = export_useframe_input(self.repo, directory, views, current)
        if self.mode == 'qwen':
            if self.robot_client is None: raise RuntimeError('Explicit parent-owned Qwen client missing')
            self._operator_heartbeat('POLICY_REQUEST')
            self.policy_requests += 1
            try: reply = self.robot_client.choose(directory, self.robot_feedback[-8:], protocol)
            finally: self._operator_heartbeat('IDLE')
            action = reply.get('action') if reply.get('valid') is True else None
        else:
            action = 'WAIT'
            for candidate in self.flow.help_set(self.observation()):
                if candidate == ('WAIT',): break
                try: self.interactions.check_transport(0, candidate[1], int(self.items[candidate[1]].object_id), self.jobs)
                except RuntimeError: continue
                action = ' '.join(candidate); break
            reply = dict(raw_text=action, action=action, valid=True, controller='SCRIPTED_REFERENCE_NO_MODEL')
        if float(self.sim.get_world_time()) != now: raise RuntimeError('Policy inference advanced native time')
        record = dict(index=len(self.decisions), tick=self.tick, native_time_seconds=now,
            sample=directory.relative_to(self.out).as_posix(), reply=reply, controller=self.mode,
            inference_advanced_native_time=False, selected_image_hashes=[r['sha256'] for r in metadata['model_images']])
        self.decisions.append(record); self.write('model_decisions.json', self.decisions)
        start = self.tick
        try:
            if not isinstance(action, str) or len(action.strip().splitlines()) != 1: raise ValueError('One complete raw action line required')
            parsed = parse_action(action)
        except ValueError as error:
            self.robot_pending = dict(action=str(reply.get('raw_text', '')), start=start, remaining=self.wait_intervals,
                outcome='INVALID_OUTPUT', success=False, detail='Raw output rejected; literal actual WAIT: '+str(error)); return
        if parsed == ('WAIT',):
            self.robot_pending = dict(action=action, start=start, remaining=self.wait_intervals,
                outcome='WAIT_COMPLETED', success=True, detail='Actual fifty control intervals; measured elapsed retained'); return
        claims_before = deepcopy(self.flow.claims); jobs_before = set(self.jobs)
        try: self.start_transport(0, parsed[1])
        except (ValueError, RuntimeError) as error:
            if self.flow.claims != claims_before or set(self.jobs) != jobs_before: raise
            self.robot_pending = dict(action=action, start=start, remaining=self.wait_intervals,
                outcome='REJECTED_PRECONDITION', success=False, detail='Current precondition rejected; literal actual WAIT: '+str(error)); return
        self.jobs[0]['public_action'] = action; self.jobs[0]['decision_tick'] = start

    def schedule(self):
        if not self.interactions.human_busy(self.jobs, self.flow, self.transition):
            choice = self.flow.human_choice(self.observation())
            if choice['kind'] == 'work':
                kind, key = choice['work_kind'], choice['item']
                if self.interactions.admit_work(kind, key, int(self.items[key].object_id), self.observation(), self.flow,
                    self.jobs, lambda: dict(type='work_transition', key=key, work_kind=kind, phase='APPROACH', held=False), self.actor(1)._fix_joint_values):
                    self.jobs[1]['points'] = self.route(1, self.focus(kind))
            elif choice['kind'] == 'transport': self.start_transport(1, choice['item'])
        self._schedule_robot()

    def advance_job(self, uid, job):
        if job.get('done_after_interval'): return False
        if job['type'] == 'transport' and job['phase'] in ('reach_release', 'retract'):
            # Preserve the original live flow/lease checks before each command.
            self.flow.validate(self.observation())
            self.interactions.check_transport(uid, job['key'], int(self.items[job['key']].object_id), self.jobs)
            return advance_release_retract(self, uid, job['key'], job)
        done = super().advance_job(uid, job)
        if done:
            job['done_after_interval'] = True
            return False
        return done

    def after_interval(self, elapsed):
        super().after_interval(elapsed)
        for uid, job in list(self.jobs.items()):
            if job.get('support_due_after_interval'):
                commit_release_after_actual_retract(self, uid, job['key'], job)
            if job.get('done_after_interval'):
                if uid == 0:
                    self._feedback(job.get('public_action', 'MOVE '+job['key']), 'SUCCESS', True,
                        job.get('decision_tick', self.tick), 'Actual same-ID desnap, final native retraction interval, then current nine-ray/native support and membership ACK')
                del self.jobs[uid]
        if self.robot_pending is not None:
            self.robot_pending['remaining'] -= 1
            if self.robot_pending['remaining'] == 0:
                p = self.robot_pending; self.robot_pending = None
                self._feedback(p['action'], p['outcome'], p['success'], p['start'], p['detail'])

    def face_target(self, uid, target):
        if uid == 1: return face_human(self, target)
        return super().face_target(uid, target)

    def move_along(self, uid, points):
        if uid == 1:
            return advance_human_route(self, points)
        return super().move_along(uid, points)

    def runtime_terminal(self):
        return bool(super().runtime_terminal() and self.robot_pending is None)

    def actor_packet(self, uid):
        if uid != 1: return super().actor_packet(uid)
        from .workspace_facing_v9 import logical_heading
        from .native_family_pose import _link_position
        a = self.actor(1)
        heads = [i for i in a.sim_obj.get_link_ids() if a.sim_obj.get_link_name(i) == 'head']
        if len(heads) != 1: raise RuntimeError('One actual native head required')
        yaw = logical_heading(dict(F=self.np.asarray(a.sim_obj.transformation), offset_rot=float(a.offset_rot)))
        return dict(position=list(a.base_pos), forward=[math.cos(yaw),0.,-math.sin(yaw)],
                    current_native_head=list(_link_position(a, heads[0])))

    def camera_clear(self, eye, target, actor_name):
        if not super().camera_clear(eye, target, actor_name):
            return False
        if actor_name == 'human' and self.work_targets:
            human = self.actor(1)
            heads = [i for i in human.sim_obj.get_link_ids()
                     if human.sim_obj.get_link_name(i) == 'head']
            if len(heads) != 1:
                return False
            from .native_family_pose import _link_position
            # Select a camera using current FK only; do not move props/actors.
            # A clear desk ray alone did not establish a clear face or hands.
            points = [_link_position(human, heads[0])]
            points += [human.ee_transform(i).translation for i in (0, 1)]
            if not all(super(WorkspaceUseFrameWorld, self).camera_clear(
                    eye, point, actor_name) for point in points):
                return False
        return True

    def close(self, setup_only=False):
        try: super().close(setup_only)
        finally:
            if hasattr(self, 'out') and (self.out/'result.json').is_file():
                result = json.loads((self.out/'result.json').read_text(encoding='utf-8'))
                result.update(runtime_version=VERSION, controller=self.mode,
                    model_calls=self.policy_requests if self.mode == 'qwen' else 0,
                    policy_decisions=len(self.decisions), model_responses_received=len(self.decisions) if self.mode == 'qwen' else 0,
                    model_call_semantics='Explicit client choose attempts; inspect request/response/error transport evidence',
                    native_ready=False, model_training_steps=0)
                self.write('result.json', result)
