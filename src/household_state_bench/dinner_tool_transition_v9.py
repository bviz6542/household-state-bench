"""Timed native tool pickup, entry to work, and actual rest release/retract.

Reuse the existing reach-mocap pickup/place helpers. Work time begins only after
pickup/lift/blend. Changing keep frames is limited to explicit authored blends
on the verified native kinematic GM branch, not contact/grasp-force simulation.
"""
from copy import deepcopy
import math
from types import SimpleNamespace

from .dinner_cooking_motion import _legacy, _v3, _norm, _sub
from .dinner_human_transport_motion_v9 import (
    NativePoseState, _state, _apply_state, _blend_states, smooth_fraction,
    set_human_pickup_motion, set_human_place_motion, MAX_NATIVE_SAMPLE_DT,
)
from .dinner_locomotion_v7 import _matrix_snapshot

WORK_FLAGS = ('chop_motion_valid','stir_motion_valid','portion_motion_valid','geometry_and_grasp_valid','work_motion_valid')
CREDIT_FLAGS = ('chop_motion_valid','stir_motion_valid','portion_motion_valid','work_motion_valid')


def _copy(matrix):
    import magnum as mn
    return mn.Matrix4(matrix)


def _blend_keep(before,after,alpha):
    import magnum as mn
    from .workspace_transport import blend_matrix
    return blend_matrix(SimpleNamespace(mn=mn),before,after,alpha)


def _matrix_error(left,right):
    return max(abs(float(left[c][r])-float(right[c][r])) for c in range(4) for r in range(4))


def _root_equal(left,right):
    return max(abs(left[c][r]-right[c][r]) for c in range(4) for r in range(4)) < .002


class ToolWorkTransition:
    def __init__(self,env,tool,work_factory,now,gm,rest_transform,*,human_uid=1,blend_seconds=.6):
        if not math.isfinite(blend_seconds) or not .4 <= blend_seconds <= 1.2:
            raise ValueError('Bounded authored work-blend duration required')
        self.env,self.sim,self.gm = env,_legacy()._sim(env),gm
        self.human = _legacy()._human(self.sim,human_uid)
        self.tool = _legacy()._object(env,tool); self.native_id = int(self.tool.object_id)
        self.hand,self.human_uid = int(gm.ee_index),human_uid
        if self.hand != 1 or gm.is_grasped:raise RuntimeError('Tool transition requires an empty selected right EE1')
        self.start_time = float(now); self._last_time = None
        self._clock(now,first=True)
        self.original_state = _state(self.human)
        self.source_transform,self.rest_transform = _copy(self.tool.transformation),_copy(rest_transform)
        self.blend_seconds = float(blend_seconds); self.phase = 'pickup'
        self.last_valid_work_audit = None; self.release_audit = None; self.grasp_audit = None
        self.work_start_time = None; self._last_tool_position = _v3(self.tool.translation)
        self._last_tool_time = self.start_time; self.failed_step_receipt = None
        self.records = []; self.pickup = self.place = None
        try:
            self.work = work_factory()
            if gm.is_grasped:raise RuntimeError('Planning factory must not create a native grasp')
            if int(self.tool.object_id) != self.native_id:raise RuntimeError('Planning replaced the actual tool')
            self.work_state = _state(self.human)
            if not _root_equal(self.work_state.base,self.original_state.base):
                raise RuntimeError('Work factory changed the authoritative root; caller must face the station first')
            self.work_state = NativePoseState(self.work_state.joints,self.work_state.offset,self.original_state.base)
        finally:
            # These are unrecorded planning poses; the actual source is retained
            # throughout the following visible reach until a measured grasp.
            _apply_state(self.human,self.original_state)
            self.tool.transformation = _copy(self.source_transform)
        if abs(float(self.sim.get_world_time())-self.start_time) > 1e-7:
            raise RuntimeError('Tool-work planning advanced native time')
        grip = (self.source_transform @ self.work.keep_transform.inverted()).translation
        self.pickup = set_human_pickup_motion(env,self.tool,self.start_time,gm,
            grip_world=grip,human_uid=human_uid,hand=self.hand,duration_seconds=1.2)
        self.entry_forecast = self._forecast_entry()
        self.blend_seconds = self.entry_forecast['selected_duration_seconds']
        self._sample = {}

    @property
    def work_active(self):return self.phase == 'work'

    @property
    def return_complete(self):return self.phase == 'complete'

    @property
    def pose(self):return self.work.pose

    @property
    def keep_transform(self):return self.work.keep_transform

    def _clock(self,now,first=False):
        now = float(now)
        if not math.isfinite(now) or now < self.start_time-1e-7 or abs(float(self.sim.get_world_time())-now) > .01:
            raise RuntimeError('Tool transition requires the actual current native clock')
        previous = self.start_time if self._last_time is None else self._last_time
        if not first and (now < previous-1e-7 or now-previous > MAX_NATIVE_SAMPLE_DT+1e-7):
            raise RuntimeError('Tool transition requires consecutive native samples <=0.25s')
        return now

    def _held(self):return bool(self.gm.is_grasped and self.gm.snap_idx == self.native_id and int(self.gm.ee_index) == self.hand)

    def _forecast_entry(self):
        """Paused actual FK: no snap, GM update, object edit or physics step."""
        original = _state(self.human); tool_before = _copy(self.tool.transformation)
        now = float(self.sim.get_world_time())
        gm_before = (bool(self.gm.is_grasped),self.gm.snap_idx,int(self.gm.ee_index))
        keep_before = _matrix_snapshot(self.gm._keep_T)if hasattr(self.gm,'_keep_T')and self.gm._keep_T is not None else None
        start = self.pickup.states[-1]
        if not _root_equal(start.base,self.work_state.base):raise RuntimeError('Entry forecast changed the authoritative root')
        start = NativePoseState(start.joints,start.offset,self.work_state.base)
        candidates = []; selected = None
        try:
            for duration in (.6,1.,1.5,2.,3.,4.):
                previous = None; maxima = dict(left_hand=0.,right_hand=0.,tool_body_origin=0.); worst = {}
                for index in range(int(math.ceil(duration/.1))+1):
                    elapsed = min(duration,index*.1); alpha = smooth_fraction(elapsed/duration)
                    _apply_state(self.human,_blend_states(start,self.work_state,alpha,self.work.spherical_starts))
                    if not _root_equal(_state(self.human).base,self.work_state.base):
                        raise RuntimeError('Actual FK entry forecast moved the fixed root')
                    keep = _blend_keep(self.pickup.keep_transform,self.work.keep_transform,alpha)
                    points = dict(left_hand=_v3(self.human.ee_transform(0).translation),
                        right_hand=_v3(self.human.ee_transform(1).translation),
                        tool_body_origin=_v3((self.human.ee_transform(self.hand)@keep).translation))
                    if previous is not None:
                        for name,point in points.items():
                            distance = _norm(_sub(point,previous[1][name]))
                            if distance > maxima[name]:
                                maxima[name] = distance
                                worst[name] = dict(elapsed_from_seconds=previous[0],elapsed_to_seconds=elapsed,
                                    from_world=list(previous[1][name]),to_world=list(point),delta_m=distance)
                    previous = (elapsed,points)
                maximum = max(maxima.values())
                candidates.append(dict(duration_seconds=duration,maximum_steps_m=maxima,worst_steps=worst,
                    maximum_step_m=maximum,accepted=maximum<=.10))
                if maximum <= .10:selected=duration;break
        finally:
            _apply_state(self.human,original)
            if float(self.sim.get_world_time())!=now:raise RuntimeError('Paused FK entry forecast advanced native time')
            if _matrix_error(self.tool.transformation,tool_before)>1e-7:raise RuntimeError('Paused FK entry forecast moved the actual tool')
            if gm_before!=(bool(self.gm.is_grasped),self.gm.snap_idx,int(self.gm.ee_index)):
                raise RuntimeError('Paused FK entry forecast changed actual native grasp state')
            after = _matrix_snapshot(self.gm._keep_T)if hasattr(self.gm,'_keep_T')and self.gm._keep_T is not None else None
            if keep_before!=after:raise RuntimeError('Paused FK entry forecast changed the native keep transform')
        receipt = dict(method='actual_paused_native_FK_with_joint_and_keep_frame_blends',
            status='SELECTED'if selected is not None else'NO_ACCEPTABLE_ENTRY_DURATION',
            selected_duration_seconds=selected,forecast_sample_seconds=.1,selection_limit_m=.10,
            unchanged_runtime_limit_m=.12,candidates=candidates,physics_steps=0,
            native_grasp_or_object_mutated=False,human_pose_restored=True)
        if selected is None:raise RuntimeError('No bounded native work-entry blend meets10cm/sample: '+str(receipt))
        return receipt

    def _set_keep(self,keep):
        if not self._held():raise RuntimeError('Actual same-ID tool ownership required before keep-frame update')
        if getattr(self.gm,'_kinematic_mode',False) is not True or not hasattr(self.gm,'_keep_T'):
            raise RuntimeError('Timed keep-frame blend requires the verified native kinematic GM branch')
        self.gm._keep_T = _copy(keep)
        self.gm.update_object_to_grasp()

    def _tool_step(self,now=None,*,phase=None):
        now = float(self.sim.get_world_time()if now is None else now)
        point = _v3(self.tool.translation)
        distance = _norm(_sub(point,self._last_tool_position))
        if distance > .12:
            self.failed_step_receipt = dict(phase=self.phase if phase is None else phase,
                native_time_seconds=now,previous_native_time_seconds=self._last_tool_time,
                actual_step_dt_seconds=now-self._last_tool_time,native_object_id=self.native_id,
                from_world=list(self._last_tool_position),to_world=list(point),delta_m=distance,limit_m=.12)
            self.records.append(dict(boundary='actual_tool_step_guard_failure',**deepcopy(self.failed_step_receipt)))
            raise RuntimeError('Actual tool step exceeds12cm; phase={phase}, time={native_time_seconds}, previous_time={previous_native_time_seconds}, from={from_world}, to={to_world}, delta={delta_m}m'.format(**self.failed_step_receipt))
        self._last_tool_position = point; self._last_tool_time = now
        if int(self.tool.object_id) != self.native_id:raise RuntimeError('Tool native identity changed')

    def _remember_work(self):
        observation = self.work.audit()
        if observation.get('native_clock_matches_sample') is True and any(observation.get(key) is True for key in CREDIT_FLAGS):
            self.last_valid_work_audit = deepcopy(observation)
        return observation

    def _activate(self,now):
        self.phase = 'work'; self.work_start_time = float(now); self.work.start_time = float(now)
        for key in ('_last_time','_last_hand'):
            if hasattr(self.work,key):setattr(self.work,key,None)
        for key in ('_recent','_recent_hands'):
            if hasattr(self.work,key):setattr(self.work,key,[])
        self.work._sample = {}
        self.work.apply(now)  # Real zero-dt start: old work guards grant no time.
        self.records.append(dict(boundary='work_started',native_time_seconds=now,native_object_id=self.native_id))

    def apply(self,native_time_seconds=None):
        now = self._clock(self.sim.get_world_time() if native_time_seconds is None else native_time_seconds)
        phase_before = self.phase
        if int(self.gm.ee_index) != self.hand:raise RuntimeError('Tool transition EE mapping changed')
        if self.phase == 'pickup':
            if not self.gm.is_grasped and _matrix_error(self.tool.transformation,self.source_transform) > 1e-5:
                raise RuntimeError('Actual source tool moved before pickup; do not reach a stale target')
            self.pickup.apply(now)
            if self._held():self.gm.update_object_to_grasp()
            observation = self.pickup.audit()
            if observation['ready_to_grasp']:
                before = _copy(self.tool.transformation)
                keep = self.human.ee_transform(self.hand).inverted() @ before
                self.gm.snap_to_obj(self.native_id,force=True,keep_T=keep)
                self._set_keep(keep)
                if _matrix_error(before,self.tool.transformation) > 1e-5:raise RuntimeError('Native grasp moved the resting tool')
                self.pickup.acknowledge_grasp(); self.grasp_audit = deepcopy(self.pickup.audit())
                self.records.append(dict(boundary='native_grasp_ack',native_time_seconds=now,native_object_id=self.native_id))
            if self.pickup.audit()['completed']:
                self.phase = 'work_blend'; self.blend_start = now
                current = _state(self.human)
                if not _root_equal(current.base,self.original_state.base):raise RuntimeError('Native pickup moved the work root')
                self.blend_state = NativePoseState(current.joints,current.offset,self.original_state.base)
                self.blend_keep = _copy(self.gm._keep_T)
        elif self.phase == 'work_blend':
            alpha = smooth_fraction((now-self.blend_start)/self.blend_seconds)
            _apply_state(self.human,_blend_states(self.blend_state,self.work_state,alpha,self.work.spherical_starts))
            self._set_keep(_blend_keep(self.blend_keep,self.work.keep_transform,alpha))
            if alpha >= 1.:self._activate(now)
        elif self.phase == 'work':
            if not self._held():raise RuntimeError('Tool lost actual same-ID native grasp during work')
            self.work.apply(now); self._remember_work()
        elif self.phase == 'return':
            self.place.apply(now)
            before_ack = self.place._ack_time is None
            if before_ack:
                alpha = self.place.audit()['fraction']
                self._set_keep(_blend_keep(self.return_keep,self.return_end_keep,alpha))
                observation = self.place.audit()
                if observation['ready_to_release']:
                    if _matrix_error(self.tool.transformation,self.rest_transform) > .005:
                        raise RuntimeError('Actual tool has not reached its rest pose; release cannot park it')
                    self.gm.desnap(force=True)
                    if self.gm.is_grasped:raise RuntimeError('Native tool release failed')
                    self.place.acknowledge_release(); self.released_transform = _copy(self.tool.transformation)
                    self.release_audit = deepcopy(self.place.audit())
                    self.release_audit.update(actual_rest_matrix_error=_matrix_error(self.tool.transformation,self.rest_transform),
                        actual_release_native_time_seconds=now,support_verified_by_helper=False)
                    self.records.append(dict(boundary='native_release_ack',native_time_seconds=now,native_object_id=self.native_id))
            elif _matrix_error(self.tool.transformation,self.released_transform) > .002:
                raise RuntimeError('Released tool moved during hand retract')
            if self.place.audit()['completed']:self.phase = 'complete'
        self._tool_step(now,phase=phase_before); self._last_time = now
        self._sample = dict(native_time_seconds=now,phase=self.phase)
        return self

    def begin_return(self,now):
        now = self._clock(now)
        if not self.work_active or not self._held():raise RuntimeError('Return requires active same-ID native tool work')
        observation = self._remember_work()
        if observation.get('native_clock_matches_sample') is not True:
            raise RuntimeError('Return must preserve the last actual work observation, not fabricate a fresh one')
        self.return_keep = _copy(self.gm._keep_T)
        target = (self.rest_transform @ self.return_keep.inverted()).translation
        self.place = set_human_place_motion(self.env,self.tool,target,now,self.gm,
            human_uid=self.human_uid,hand=self.hand,duration_seconds=1.2)
        original = _state(self.human); before = _copy(self.tool.transformation)
        try:
            _apply_state(self.human,self.place.states[1])
            self.return_end_keep = self.human.ee_transform(self.hand).inverted() @ self.rest_transform
            self.place.grip_local_body = _v3(self.rest_transform.inverted().transform_point(self.human.ee_transform(self.hand).translation))
        finally:_apply_state(self.human,original)
        if _matrix_error(before,self.tool.transformation) > 1e-5:raise RuntimeError('Return planning moved the held tool')
        self.phase = 'return'; self._last_time = now
        self.records.append(dict(boundary='return_started',native_time_seconds=now,native_object_id=self.native_id))
        return self

    def audit(self):
        if self.work_active:
            result = deepcopy(self.work.audit())
            result.update(tool_transition_phase='work',work_active=True,work_start_time=self.work_start_time,
                entry_forecast=deepcopy(self.entry_forecast),actual_failed_step=deepcopy(self.failed_step_receipt))
            return result
        helper = self.pickup if self.phase == 'pickup' else self.place if self.phase in ('return','complete') else None
        result = dict(mode='native_tool_work_transition_v9',phase=self.phase,work_active=False,
            return_complete=self.return_complete,native_object_id=self.native_id,native_tool_grasp_held=self._held(),
            native_time_seconds=self._sample.get('native_time_seconds',self.start_time),
            transport=None if helper is None else deepcopy(helper.audit()),
            work_start_time=self.work_start_time,last_valid_work_audit=deepcopy(self.last_valid_work_audit),
            actual_release_audit=deepcopy(self.release_audit),records=deepcopy(self.records),
            entry_forecast=deepcopy(self.entry_forecast),actual_failed_step=deepcopy(self.failed_step_receipt),
            keep_frame_blends_are_authored_kinematic_regrips=True,
            keep_frame_blend_phases=['work_blend','return_lower'],
            physical_contact_validated=False,support_verified_by_helper=False)
        result.update({key:False for key in WORK_FLAGS})
        return result

    def restore(self):
        if self.gm.is_grasped:raise RuntimeError('Desnap the owned native tool before restoring human arms')
        _apply_state(self.human,self.place.states[-1] if self.return_complete else self.original_state)


def set_tool_work_transition(env,tool,work_factory,now,gm,rest_transform,*,human_uid=1):
    return ToolWorkTransition(env,tool,work_factory,now,gm,rest_transform,human_uid=human_uid)
