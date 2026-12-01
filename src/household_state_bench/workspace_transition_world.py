"""Distinct workspace full-transition driver; existing setup-only guards stay.

Implementation is CPU authored, NOT native-ready.  Its five endpoint/layout
prerequisite is currently unmet.  A new source/layout/parent-watchdog review,
fresh plan and owned GPU admission are required before constructing this class.
No CLI or automatic launch is supplied by this module.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

from .workspace_native import WorkspaceWorld
from .workspace_transitions import (VERSION, DT, TOL, DEADLINE, INTERVAL_UPPER,
    InteractionLeases, PlanningClock, absolute_path, check_interval, require_remaining, rigid)
from .workspace_transition_state import PlanningSnapshot, native_state, controllers

WORK_KINDS = {'prepare_laptop', 'install_keyboard', 'install_mouse', 'configure_laptop', 'typing'}
API_PINS = {
    'habitat.articulated_agent_controllers.humanoid_base_controller':
        '62dbdd3c3dca7ea0c20155e6ea3c256a303a6cb78f3ca5377b06982e15b6da1e',
    'habitat.articulated_agent_controllers.humanoid_rearrange_controller':
        'ea9b9982278ee5343e380579ae9b9d59ec266dd381210eb04fcb67ce90491955',
    'habitat.articulated_agents.humanoids.kinematic_humanoid':
        '14403bb58ea3661db12046c438fa58f1e164ca9c555358e950f344ea3c8e8f5e'}


def _linked_json(link):
    if not isinstance(link, dict) or set(link) != {'path', 'sha256'}:
        raise ValueError('Exact raw evidence path/SHA required')
    raw = Path(link['path']).read_bytes()
    if hashlib.sha256(raw).hexdigest() != link['sha256']: raise ValueError('Evidence raw SHA differs')
    return json.loads(raw)


def prerequisite_gate(controls, repo):
    """Fail before Env. A future ROOT plan must bind these normalized controls.

    This is not an operator, seed inventory or GPU-lock implementation.  No
    report declaring only a source review or failed/partial endpoints is enough.
    """
    if not isinstance(controls, dict) or controls.get('status') != 'FROZEN_FULL_TRANSITION_CONTROLS':
        raise ValueError('No reviewed full-transition plan/control binding')
    endpoints = _linked_json(controls['endpoint_independent_audit'])
    if (endpoints.get('status') != 'PASS' or endpoints.get('all_five_current_endpoints_pass') is not True
            or set(endpoints.get('endpoint_passes', {})) != WORK_KINDS
            or any(v is not True for v in endpoints['endpoint_passes'].values())
            or endpoints.get('layout_sha256') != controls.get('layout_sha256')
            or endpoints.get('runtime_sha256') != controls.get('runtime_sha256')):
        raise ValueError('Actual reviewed all-five endpoint/layout prerequisite NOT MET')
    review = _linked_json(controls['full_source_review'])
    if review.get('status') != 'PASS' or review.get('scope') != 'workspace_full_transition_source':
        raise ValueError('Independent full-transition source review missing')
    pins = review.get('source_sha256', {})
    required = {'src/household_state_bench/'+name+'.py' for name in (
        'workspace_transitions', 'workspace_transition_state', 'workspace_transition_world',
        'workspace_native', 'workspace_pose', 'workspace_workflow', 'workspace_transport',
        'workspace_inputs', 'workspace_evidence', 'native_family_pose', 'native_runtime_adapter',
        'family_visualization', 'family_navigation', '__init__')}
    required |= {'assets/workspace_relocation_v2.json', 'benchmark/definitions/private_tasks.json',
        'benchmark/scenarios/workspace_relocation_v2/definition.json',
        'benchmark/scenarios/workspace_relocation_v2/inference_protocol.json',
        'benchmark/scenarios/workspace_relocation_v2/private/human_policies.json',
        'benchmark/scenarios/workspace_relocation_v2/motion_bindings.json',
        'vendor/prototypes/family_travel_packing_v1/source/partnr_bridge/dinner_visuals.py'}
    if not required <= set(pins): raise ValueError('Transition source closure incomplete')
    for relative, sha in pins.items():
        p = (Path(repo)/relative).resolve()
        if not p.is_relative_to(Path(repo).resolve()) or hashlib.sha256(p.read_bytes()).hexdigest() != sha:
            raise ValueError('Reviewed transition source differs: '+relative)
    layout_file = Path(repo)/'benchmark/scenarios/workspace_relocation_v2/definition.json'
    if hashlib.sha256(layout_file.read_bytes()).hexdigest() != controls['layout_sha256']:
        raise ValueError('Normalized endpoint layout pin must name these exact definition bytes')
    watchdog = _linked_json(controls['parent_watchdog_review'])
    if (watchdog.get('status') != 'PASS' or watchdog.get('scope') != 'workspace_transition_owning_parent_watchdog'
            or watchdog.get('planning_wall_seconds') != 60 or watchdog.get('restore_grace_seconds') != 10
            or watchdog.get('owned_child_only') is not True):
        raise ValueError('Wait-only parent cannot authorize full planning/restore watchdog')
    sources = controls.get('installed_transition_sources', {})
    if set(sources) != set(API_PINS): raise ValueError('Installed base/reach/human source inventory incomplete')
    for name, sha in API_PINS.items():
        if hashlib.sha256(Path(sources[name]).read_bytes()).hexdigest() != sha:
            raise ValueError('Installed transition API source differs: '+name)
    return controls


class WorkspaceTransitionWorld(WorkspaceWorld):
    def __init__(self, repo, runtime_path, out, seed, private_policy='prepare_first', *, controls=None):
        self.transition_enabled = False
        controls = prerequisite_gate(controls, repo)
        if hashlib.sha256(Path(runtime_path).read_bytes()).hexdigest() != controls['runtime_sha256']:
            raise ValueError('Reviewed runtime path bytes differ')
        # Retain all old layout/route/facing thresholds and the same endpoint
        # solver. Neither original run() nor its setup-only guard is changed.
        super().__init__(repo, runtime_path, out, seed, private_policy, DEADLINE, 'root_heading_once_v1')
        for name, sha in API_PINS.items():
            module = sys.modules.get(name)
            if module is None or not getattr(module, '__file__', None) or hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() != sha:
                raise RuntimeError('Loaded transition native source differs: '+name)
        self.controls = deepcopy(controls)
        self.interactions = InteractionLeases()
        self.transition = None; self.transition_records = []; self.planning_records = []
        self.transition_enabled = True; self.runtime_version = VERSION
        self.previous_human = native_state(self)
        controllers(self)  # Verify cached alias resolution without a factory.
        self.write('full_transition_controls.json', self.controls)
        self.write('full_transition_scope.json', dict(version=VERSION, native_ready=False,
            endpoint_solver='unchanged root_heading_once_v1 single48FK', full_reference_validated=False,
            foot_plant='UNVALIDATED', force='UNVALIDATED', anatomical_limits='UNVALIDATED', whole_pose='UNVALIDATED',
            model_calls=0, new_geometry_or_thresholds=False))
        configuration = json.loads((self.out/'run_config.json').read_text(encoding='utf-8'))
        configuration.update(stage='NEW_SCRIPTED_WORKSPACE_FULL_TRANSITION_REFERENCE', runtime_version=VERSION,
            pose_transition_implemented=True, native_ready=False, full_reference_validated=False,
            endpoint_independent_audit_sha256=controls['endpoint_independent_audit']['sha256'])
        self.write('run_config.json', configuration)

    def _plan_event(self, value):
        row = dict(value, tick=self.tick, native_time=float(self.sim.get_world_time()),
                   planning_active=getattr(self, '_planning_active', False),
                   planning_transaction=getattr(self, '_planning_transaction', 0),
                   planning_started_monotonic=getattr(self, '_planning_started', None))
        self.planning_records.append(row)
        # Parent watches this file using a separately reviewed monotonic stage
        # heartbeat. Atomic replace is diagnostic only, never a workflow ACK.
        target = self.out/'transition_planning_heartbeat.json'
        temp = self.out/'transition_planning_heartbeat.tmp'
        temp.write_text(json.dumps(row, allow_nan=False), encoding='utf-8'); temp.replace(target)

    def _apply_state(self, state, clock=None):
        import numpy as np
        if clock: clock.check('paused_state_apply_before')
        a = self.actor(1)
        a.set_joint_transform(list(state['q']), self.mn.Matrix4(np.asarray(state['O'], dtype=float)),
                              self.mn.Matrix4(np.asarray(state['B'], dtype=float)))
        a.update()
        measured = native_state(self)
        for key in ('F', 'B', 'O', 'C', 'q'):
            if np.asarray(measured[key]).shape != np.asarray(state[key]).shape or np.max(np.abs(np.asarray(measured[key])-state[key]), initial=0) > TOL:
                raise RuntimeError('Actual absolute path apply/readback failed: '+key)
        if clock: clock.check('paused_state_apply_after')
        return measured

    def _endpoint_once(self, kind, clock):
        """One existing solver call; cooperative checks at Python operation edges.

        A blocked native call cannot be interrupted here. The prerequisite
        requires an owning-parent watchdog; missing restore remains NOT_OBSERVED.
        Existing trace hooks are not silently replaced.
        """
        if sys.gettrace() is not None: raise RuntimeError('Existing trace owner prevents scoped planning watchdog')
        count = dict(Python_call_edges=0, final_FK_calls=0)
        allowed_names = {'_refine_native_hands', '_merge_pose_heading_aligned_v1', 'set_human_work_pose',
                         'apply', 'set_joint_transform', 'calculate_reach_pose', 'calculate_stop_pose', 'reset', 'update'}
        allowed_paths = {str(Path(__file__).with_name('workspace_pose.py').resolve()),
                         str((self.repo/'vendor/prototypes/family_travel_packing_v1/source/partnr_bridge/dinner_visuals.py').resolve())}
        allowed_paths |= {str(Path(p).resolve()) for p in self.controls['installed_transition_sources'].values()}
        def trace(frame, event, arg):
            if (event in ('call', 'return') and frame.f_code.co_name in allowed_names
                    and str(Path(frame.f_code.co_filename).resolve()) in allowed_paths):
                clock.check('endpoint_'+event+'_'+frame.f_code.co_name)
                if event == 'call':
                    count['Python_call_edges'] += 1
                    if frame.f_code.co_name == '_refine_native_hands': count['final_FK_calls'] += 1
            return trace
        clock.check('endpoint_once_before')
        try:
            sys.settrace(trace)
            self.make_pose(kind)
        finally:
            sys.settrace(None)
            self.planning_records.append(dict(endpoint_operation_counts=count, kind=kind))
        clock.check('endpoint_once_after')
        if count['final_FK_calls'] != 1: raise RuntimeError('Exactly one final48-per-hand endpoint FK call required')

    def _plan(self, job, entry):
        self._planning_active = True
        self._planning_transaction = getattr(self, '_planning_transaction', 0)+1
        self._plan_event(dict(stage='PLAN_START', direction='ENTRY' if entry else 'EXIT'))
        clock = PlanningClock(self._plan_event)
        self._planning_started = clock.started
        clock.check('snapshot_inventory_before')
        snapshot = PlanningSnapshot(self)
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
            path = absolute_path(snapshot.native, goal, snapshot.native['groups'])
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
            row = dict(direction='ENTRY' if entry else 'EXIT', error=repr(original_error) if original_error else None,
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

    def validate_work_endpoint(self, kind):
        # Same .2/.8/.95 gate and .12m hands, no solver or alternate target.
        import math
        np = self.np; center = self.focus(kind); key = self.jobs[1]['key']; obj = self.items[key]
        toward = np.asarray(self.actor(1).base_pos)-center; toward[1] = 0.
        length = float(np.linalg.norm(toward))
        front = np.asarray(obj.rotation.transform_vector(self.mn.Vector3(0, 0, 1)))
        up = np.asarray(obj.rotation.transform_vector(self.mn.Vector3(0, 1, 0)))
        yaw = float(self.actor(1).base_rot); forward = np.asarray([math.cos(yaw), 0, -math.sin(yaw)])
        fc = float(np.dot(front, toward/length)) if length > 1e-6 else -1.
        bc = float(np.dot(forward, -toward/length)) if length > 1e-6 else -1.
        self.check_pose_facing_gate(kind, False, center, self.work_targets, key, obj, toward, length, front, up, fc, yaw, forward, bc)
        if max(self.hand_distances()) > .12: raise RuntimeError('Original actual work hand-reach gate failed')

    def start_transport(self, uid, key):
        if self.transition_enabled:
            self.interactions.check_transport(uid, key, int(self.items[key].object_id), self.jobs)
            if uid == 1 and self.interactions.human_busy(self.jobs, self.flow, self.transition):
                raise RuntimeError('BUSY: human live transition/lease/job')
        return super().start_transport(uid, key)

    def schedule(self):
        if not self.interactions.human_busy(self.jobs, self.flow, self.transition):
            choice = self.flow.human_choice(self.observation())
            if choice['kind'] == 'work':
                kind, key = choice['work_kind'], choice['item']
                admitted = self.interactions.admit_work(kind, key, int(self.items[key].object_id),
                    self.observation(), self.flow, self.jobs,
                    lambda: dict(type='work_transition', key=key, work_kind=kind, phase='APPROACH', held=False),
                    self.actor(1)._fix_joint_values)
                if admitted:
                    # Admission is already exclusive before route computation.
                    # A failed unchanged fixed-front route remains a failed job.
                    self.jobs[1]['points'] = self.route(1, self.focus(kind))
            elif choice['kind'] == 'transport':
                try: self.start_transport(1, choice['item'])
                except RuntimeError as error:
                    if str(error).startswith('BUSY:'): self.event('current_BUSY', actor='human', item=choice['item'], reason=str(error))
                    else: raise
        if 0 not in self.jobs:
            # Private scripted selection filters only real current ownership;
            # public parse_action/complete grammar and model menu are unchanged.
            for option in self.flow.help_set(self.observation()):
                if option == ('WAIT',): break
                try: self.start_transport(0, option[1]); break
                except RuntimeError as error:
                    if str(error).startswith('BUSY:'): self.event('current_BUSY', actor='robot', item=option[1], reason=str(error))
                    else: raise

    def advance_job(self, uid, job):
        if job['type'] != 'work_transition':
            self.flow.validate(self.observation())
            self.interactions.check_transport(uid, job['key'], int(self.items[job['key']].object_id), self.jobs)
            return super().advance_job(uid, job)
        self.interactions.check_work(job, self.observation(), self.flow)
        if job['phase'] == 'APPROACH':
            if not self.move_along(1, job['points']): return False
            if not self.face_target(1, self.focus(job['work_kind'])): return False
            job['phase'] = 'PLAN'; self.interactions.items[job['key']]['phase'] = 'PLAN'
            self._plan(job, True)
        if job['phase'] == 'EXIT_PLAN':
            self._plan(job, False)
        if job['phase'] in ('ENTER', 'EXIT', 'RESUME_BARRIER'):
            transition = self.transition
            if transition is None: raise RuntimeError('Persistent transition state missing')
            index = transition['index']+1
            state = transition['path']['states'][index]
            self._apply_state(state)
            transition['index'] = index
            if transition['direction'] == 'EXIT' and state['barrier']:
                job['phase'] = 'RESUME_BARRIER'
                clock = PlanningClock(self._plan_event)
                saved = job['entry_snapshot']
                saved.restore_native(clock); saved.restore_controllers(clock)
                saved.verify_native_controller()
                clock.check('exit_resume_before_real_interval', restoration=True)
        elif job['phase'] == 'WORK':
            remaining_work = max(0., self.flow.work['duration']-self.flow.work['elapsed'])
            require_remaining(float(self.sim.get_world_time()), self.world_start, deadline=self.max_seconds,
                              work_seconds=remaining_work, reserve_exit=True)
            self.validate_work_endpoint(job['work_kind']); self.apply_work_motion()
        return False

    def after_interval(self, elapsed):
        job = self.jobs.get(1)
        if job is not None and job['type'] == 'work_transition':
            self.interactions.check_work(job, self.observation(), self.flow)
        if job and job['type'] == 'work_transition' and job['phase'] in ('ENTER', 'EXIT', 'RESUME_BARRIER'):
            transition = self.transition
            if transition['index'] == transition['path']['N']:
                if transition['direction'] == 'ENTRY':
                    self.validate_work_endpoint(job['work_kind'])
                    require_remaining(float(self.sim.get_world_time()), self.world_start, deadline=self.max_seconds,
                        work_seconds=self.flow.durations[job['work_kind']], reserve_exit=True)
                    # This measured interval was ENTER, not work. Advance the
                    # common clock before installing the newly started timer.
                    self.flow.advance(elapsed, self.observation())
                    self.flow.start_work(job['work_kind'], self.observation())
                    self.start_work_measurement(job['work_kind'])
                    job['phase'] = 'WORK'; self.transition = None
                    self.interactions.items[job['key']]['phase'] = 'WORK'
                    self.event('work_native_pose_started', kind=job['work_kind'], item=job['key'], hand_errors_m=self.hand_distances())
                    return
                else:
                    job['entry_snapshot'].verify_native_controller()
                    self.pose, self.work_targets, self.work_motion, self.work_actual_motion = None, None, None, None
                    self.work_motion_links = []; self.transition = None
                    self.interactions.release(job['key'], self.jobs, True)
        elif job and job['type'] == 'work_transition' and job['phase'] == 'WORK':
            self.validate_work_endpoint(job['work_kind'])
            motion = self.sample_work_measurement()
            self.work_samples.append(dict(tick=self.tick, native_time_seconds=float(self.sim.get_world_time()),
                kind=job['work_kind'], joints=[float(v) for v in self.actor(1).sim_obj.joint_positions],
                hand_errors_m=self.hand_distances(), actual_hands=[x.tolist() for x in self.measure_hands(self.actor(1))], **motion))
            due = self.flow.advance(elapsed, self.observation())
            if self.flow.work is None: raise RuntimeError('Native work invalidated; lease/job retained')
            if due:
                require_remaining(float(self.sim.get_world_time()), self.world_start, deadline=self.max_seconds, reserve_exit=True)
                ack = self.native_work_ack(); self.flow.commit_work(self.observation(), ack)
                self.event('work_native_ACK', kind=job['work_kind'], item=ack['item'], native_id=ack['native_id'],
                           hand_errors_m=self.hand_distances(), native_motion_measurement=ack, success=True)
                job['phase'] = 'EXIT_PLAN'; self.interactions.items[job['key']]['phase'] = 'EXIT'
            return
        self.flow.advance(elapsed, self.observation())

    def current_action(self, uid):
        if self.transition_enabled and uid == 1:
            job = self.jobs.get(1)
            if job and job['type'] == 'work_transition':
                phase = job['phase']
                label = 'APPROACH' if phase == 'APPROACH' else 'WORK' if phase == 'WORK' else 'EXIT' if phase.startswith('EXIT') or phase == 'RESUME_BARRIER' else 'ENTER'
                return label+' '+job['key']
        return super().current_action(uid)

    def runtime_terminal(self):
        return bool(self.interactions.runtime_terminal(self.observation(), self.flow, self.jobs, self.transition, self.pose, self.work_motion)
                    and self.work_targets is None and not self.work_motion_links and self.work_actual_motion is None)

    def _run_intervals(self):
        from .workspace_transport import held_update
        while not self.runtime_terminal():
            require_remaining(float(self.sim.get_world_time()), self.world_start, deadline=self.max_seconds, intervals=1)
            before = float(self.sim.get_world_time())
            self.schedule()
            for uid, job in list(self.jobs.items()):
                require_remaining(float(self.sim.get_world_time()), self.world_start, deadline=self.max_seconds, intervals=1)
                if self.advance_job(uid, job): del self.jobs[uid]
                if float(self.sim.get_world_time()) != before: raise RuntimeError('Command-side clock advance before native interval')
            idle = [uid for uid in (0, 1) if uid not in self.jobs and not (uid == 1 and self.interactions.human_busy(self.jobs, self.flow, self.transition))]
            require_remaining(float(self.sim.get_world_time()), self.world_start, deadline=self.max_seconds, intervals=1)
            elapsed = self.step_native(before)
            interval = dict(kind='ACTUAL_INTERVAL', tick=self.tick, elapsed_native=elapsed,
                status='POST_STEP_VALIDATION_PENDING', phase=self.jobs.get(1, {}).get('phase'),
                lease=deepcopy(self.interactions.items))
            self.transition_records.append(interval)
            for uid, job in self.jobs.items():
                if job.get('held'):
                    self.interactions.check_transport(uid, job['key'], int(self.items[job['key']].object_id), self.jobs)
                    held_update(self, uid, job['key'], job)
            current = native_state(self)
            interval['current'] = current
            if self.transition is not None:
                expected = self.transition['path']['measured_hypothetical_states'][self.transition['index']]['native']
                for key in ('F', 'q', 'hands', 'feet'):
                    if key in ('hands', 'feet'):
                        if set(current[key]) != set(expected[key]) or any(
                                self.np.max(self.np.abs(self.np.asarray(current[key][i])-expected[key][i])) > TOL for i in current[key]):
                            raise RuntimeError('Post-step path FK readback differed: '+key)
                    elif self.np.max(self.np.abs(self.np.asarray(current[key])-expected[key])) > TOL:
                        raise RuntimeError('Post-step fixed path state differed: '+key)
            delta = check_interval(self.previous_human, current, current['groups'])
            interval.update(status='CONTINUITY_VALID', deltas=delta, first_subsequent_gait_checked=True)
            self.previous_human = current
            self.after_interval(elapsed)
            for uid in idle: self.event('observed_WAIT', actor='human' if uid else 'robot', native_ticks=1,
                interval_seconds=elapsed, reason='No accepted native job/transition/lease throughout this interval')
            self.render()
            self._last_captured_tick = self.tick
            # Append each measured interval once. Rewriting the complete growing
            # history every tick is quadratic telemetry work, not simulation.
            with (self.out/'transition_actual_intervals.jsonl').open('a',encoding='utf-8') as ledger:
                ledger.write(json.dumps(interval,ensure_ascii=False,allow_nan=False)+'\n')
            self.write('progress.json', dict(tick=self.tick, native_time_seconds=float(self.sim.get_world_time()),
                state=self.flow.snapshot(), human_phase=self.jobs.get(1, {}).get('phase'),
                robot_action=self.current_action(0), human_action=self.current_action(1)))

    def run(self):
        import imageio.v2 as imageio
        if not self.transition_enabled: raise RuntimeError('Full transition controls not bound')
        self.writer = imageio.get_writer(str(self.out/'workspace_reference.mp4'), fps=10, codec='libx264', quality=7, macro_block_size=1)
        self.render('initial', export_sample=True)
        self._last_captured_tick = self.tick
        try:
            self._run_intervals()
        except BaseException as failure:
            self.error = repr(failure)
            if self.transition_records and self.transition_records[-1].get('tick') == self.tick:
                self.transition_records[-1].update(post_interval_failure=repr(failure))
            # A real interval rejected by a post-step gate still belongs in the
            # uncut reference. No normal frame is exported from a temporary FK
            # state or a failed restore (those have not advanced this tick).
            capture = dict(actual_tick=self.tick, attempted=False, model_input=False)
            if self.tick > self._last_captured_tick:
                capture['attempted'] = True
                try:
                    self.render('failure_actual_current', export_sample=False)
                    self._last_captured_tick = self.tick; capture['captured'] = True
                except Exception as camera_error: capture['error'] = repr(camera_error)
            try:
                self.write('transition_failure_capture.json', dict(primary_failure=repr(failure), capture=capture))
                self.write('transition_actual_intervals.json', [r for r in self.transition_records if r.get('kind') == 'ACTUAL_INTERVAL'])
            except Exception as log_error:
                print('WORKSPACE_TRANSITION_FAILURE_LOG_ERROR '+repr(log_error), flush=True)
            raise
        layout = self.layout_audit(); self.write('final_layout_audit.json', layout)
        if layout['conservative_visual_AABB_overlaps']: raise RuntimeError('Final mesh AABBs overlap')
        self.render('final', record=False, export_sample=True)
        for _ in range(20): self.render(final_hold=True)

    def release_pose(self):
        if not self.transition_enabled: return super().release_pose()
        # Never teleport back on a failed phase or semantic ACK. Actual exit is
        # the only release path; Env teardown keeps the failed pose/job raw.
        if self.pose is not None: self.event('pose_restore_skipped_on_close', reason='Explicit EXIT/RESUME required; failed raw retained')

    def close(self, setup_only=False):
        terminal = False
        try:
            if self.transition_enabled:
                self.write('transition_actual_intervals.json', [r for r in self.transition_records if r.get('kind') == 'ACTUAL_INTERVAL'])
                terminal_error = None; current = None
                try:
                    terminal = self.runtime_terminal(); current = native_state(self)
                except Exception as failure: terminal_error = repr(failure)
                self.write('transition_runtime_final.json', dict(runtime_terminal=terminal,
                    final_measurement_error=terminal_error, current_native=current, transition=self.transition, jobs={
                    str(uid): {k: v for k, v in job.items() if k != 'entry_snapshot'} for uid, job in self.jobs.items()},
                    leases=self.interactions.items, admissions=self.interactions.events, pending=self.interactions.pending,
                    foot_contact='UNVALIDATED', force='UNVALIDATED', whole_pose='UNVALIDATED',
                    full_reference_validated=False, native_ready=False))
        finally:
            # Diagnostic I/O/current-measurement failure must not bypass the
            # superclass's owned EnvironmentInterface.env.close() finally.
            super().close(setup_only)
        if self.transition_enabled:
            result = json.loads((self.out/'result.json').read_text(encoding='utf-8'))
            result.update(success=bool(result['success'] and terminal), runtime_terminal=terminal,
                          runtime_version=VERSION, native_ready=False, foot_contact='UNVALIDATED')
            if not terminal and not self.error: result['status'] = 'INCOMPLETE'
            self.write('result.json', result)
