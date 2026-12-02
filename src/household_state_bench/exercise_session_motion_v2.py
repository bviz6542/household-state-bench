"""Authored four-exercise motion targets and a transverse-frame native fitter.

This module changes neither the historical NPZ nor the old fitter.  Targets
are commands, not corrected native measurements.  Native imports remain lazy;
the CPU functions do not construct a simulator or start a process.
"""
import math

from .exercise_motion import NativeDeadliftRetarget, torso_segment_alignment


PROFILE = 'EXERCISE_SESSION_FIXED_TRANSVERSE_FRAME_V2'
WORK_DURATIONS = {
    'DeadliftSet': 16.8, 'ArmCurl': 12., 'GobletSquat': 12.,
    'YogaSequence': 14., 'TowelWipe': 4., 'DrinkWater': 4., 'Rest': 4.,
}
WORK_EQUIPMENT = {
    'DeadliftSet': 'barbell', 'ArmCurl': 'dumbbell',
    'GobletSquat': 'kettlebell', 'YogaSequence': 'yoga_mat',
    'TowelWipe': 'hand_towel', 'DrinkWater': 'water_bottle', 'Rest': None,
}
SHOULDER_TWIST_MAX_DEGREES = 12.
HEAD_FACING_MAX_DEGREES = 12.
SHOULDER_POSITION_TOLERANCE_M = .055
ELBOW_POSITION_TOLERANCE_M = .08


def _array(value, shape, name):
    import numpy as np
    a = np.asarray(value, dtype=float)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(name + ' requires finite coordinates of shape ' + str(shape))
    return a


def _unit(value, name):
    import numpy as np
    a = _array(value, (3,), name)
    n = float(np.linalg.norm(a))
    if n < 1e-8:
        raise ValueError(name + ' must be nondegenerate')
    return a / n


def work_frame(forward):
    """Commanded upright frame: +forward, world +Y, anatomical right.

    A forward command with a vertical component is rejected, not projected.
    The frame is frozen for a work bout, rather than inferred from each fitted
    shoulder orientation (which would permit the very twist being checked).
    """
    import numpy as np
    f = _unit(forward, 'forward')
    if abs(float(f[1])) > 1e-6:
        raise ValueError('Exercise heading must be horizontal')
    up = np.asarray([0., 1., 0.])
    return {'forward': f, 'up': up, 'right': np.cross(f, up)}


def _smooth(u):
    u = min(1., max(0., float(u)))
    return u * u * (3. - 2. * u)


def _cycle(elapsed, duration, repetitions=3):
    """C1 down/up/down cycle including an unambiguous final rest endpoint."""
    if not math.isfinite(float(elapsed)) or not math.isfinite(float(duration)) or duration <= 0:
        raise ValueError('Finite nonnegative elapsed time and positive duration required')
    if elapsed < 0:
        raise ValueError('Elapsed time cannot be negative')
    alpha = min(1., elapsed / duration)
    progress = alpha * repetitions
    repetition = min(repetitions, int(progress) + 1)
    within = 0. if alpha == 1. else progress % 1.
    amplitude = .5 - .5 * math.cos(2. * math.pi * within)
    return alpha, repetition, amplitude, within


def _landmarks(anatomy, rest_hands):
    import numpy as np
    required = ('pelvis', 'head', 'neck', 'left_shoulder', 'right_shoulder',
                'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist')
    points = {k: _array(anatomy[k], (3,), k) for k in required}
    hands = _array(rest_hands, (2, 3), 'rest_hands')
    for i, side in enumerate(('left', 'right')):
        upper = float(np.linalg.norm(points[side+'_elbow'] - points[side+'_shoulder']))
        forearm = float(np.linalg.norm(hands[i] - points[side+'_elbow']))
        if min(upper, forearm) < .05:
            raise ValueError('Actual nondegenerate native arm lengths required')
    return points, hands


def sample_authored_work(work, elapsed, anatomy, rest_hands, *, forward=(1., 0., 0.), duration=None):
    """Return continuous world targets for qualified work, excluding pickup.

    ``anatomy`` is the fitter's measured initial named links plus ``pelvis``;
    ``rest_hands`` is its actual two EE positions.  Root/runtime must animate
    preparation into the first held pose and release/recovery after the last.
    ``qualified_work_finished`` is a motion boundary, never a native work ACK.
    Keep the same use lease through all repetitions and between-rep pauses.
    """
    import numpy as np
    work = {'ArmCurlSet':'ArmCurl','GobletSquatSet':'GobletSquat'}.get(work,work)
    if work not in WORK_DURATIONS or work == 'DeadliftSet':
        raise ValueError('Deadlift uses the unchanged Timeline and .fit(source_index)')
    duration = WORK_DURATIONS[work] if duration is None else float(duration)
    alpha, repetition, wave, within = _cycle(float(elapsed), duration)
    p, rest = _landmarks(anatomy, rest_hands)
    frame = work_frame(forward); f, up, right = (frame[k] for k in ('forward', 'up', 'right'))
    hands = rest.copy(); elbows = None; drop = 0.; pitch = 0.
    head_offset = np.zeros(3); tool_axis = up.copy(); phase = 'work'
    if work == 'ArmCurl':
        # Three unilateral left-arm curls. Upper arm stays beside the torso;
        # the actual elbow->EE radius follows a sagittal arc, not a vertical
        # endpoint lerp that can flip the elbow behind the body.
        radius = float(np.linalg.norm(rest[0] - p['left_elbow']))
        angle = math.radians(18.) + wave * math.radians(112.)
        hands[0] = p['left_elbow'] + radius * (f * math.sin(angle) - up * math.cos(angle))
        elbows = [p['left_elbow'].copy(), p['right_elbow'].copy()]
        phase = 'curl_raise' if within < .5 else 'curl_lower'
    elif work == 'GobletSquat':
        drop = .24 * wave
        pitch = math.radians(9.) * wave
        head_offset = -up * drop + f * (.055 * wave)
        centre = p['neck'] - up * (.22 + drop) + f * (.20 + .035 * wave)
        hands = np.asarray([centre - right*.052, centre + right*.052])
        phase = 'squat_lower' if within < .5 else 'squat_rise'
    elif work == 'YogaSequence':
        # Mountain -> upward salute -> chair -> gentle forward fold -> mountain.
        # Feet remain on the already-flat mat: there is no rolled/flat swap.
        overhead = np.asarray([p['head'] + up*.15 - right*.18 + f*.04,
                               p['head'] + up*.15 + right*.18 + f*.04])
        chair = np.asarray([p['neck'] - up*.18 - right*.17 + f*.30,
                            p['neck'] - up*.18 + right*.17 + f*.30])
        fold = np.asarray([p['pelvis'] - up*.28 - right*.13 + f*.28,
                           p['pelvis'] - up*.28 + right*.13 + f*.28])
        knots = [
            (0., rest, 0., 0., np.zeros(3), 'mountain'),
            (.18, overhead, 0., 0., np.zeros(3), 'upward_salute'),
            (.36, overhead, 0., 0., np.zeros(3), 'upward_salute_hold'),
            (.55, chair, .20, math.radians(9.), -up*.20+f*.05, 'chair'),
            (.69, chair, .20, math.radians(9.), -up*.20+f*.05, 'chair_hold'),
            (.84, fold, .18, math.radians(28.), -up*.24+f*.20, 'gentle_forward_fold'),
            (1., rest, 0., 0., np.zeros(3), 'mountain_recovery'),
        ]
        for a, b in zip(knots, knots[1:]):
            if alpha <= b[0]:
                t = _smooth((alpha-a[0]) / (b[0]-a[0]))
                hands = (1-t)*a[1] + t*b[1]
                drop, pitch = (1-t)*a[2]+t*b[2], (1-t)*a[3]+t*b[3]
                head_offset = (1-t)*a[4]+t*b[4]; phase = b[5]
                break
    elif work == 'TowelWipe':
        hands[0] = p['head'] + f*.10 - up*.015 + right*(.045*math.sin(4*math.pi*alpha))
        phase = 'wipe_forehead'
    elif work == 'DrinkWater':
        # Rigid, already-open/uncapped bottle approximation. The held bottle
        # tilts toward the mouth; no fluid, swallow or cap operation is claimed.
        tilt = math.radians(55.) * math.sin(math.pi*alpha)**2
        tool_axis = up*math.cos(tilt) - f*math.sin(tilt)
        # Authoring anchor from the known initial upright head/facing. This is
        # NOT a measured anatomical mouth landmark. Actual head/bottle-rim
        # readback and visible contact remain a native adapter qualification.
        mouth = p['head'] + f*.105 - up*.085
        hands[0] = mouth - tool_axis*.14
        phase = 'drink_tilt' if alpha < .5 else 'drink_untilt'
    else:
        # Small breathing-like shoulder/hand excursion is only authored motion.
        # Physiological recovery is not simulated.
        hands = rest + up*(.004*math.sin(math.pi*alpha)**2)
        phase = 'rest_between_exercises'
    active = WORK_EQUIPMENT[work] is not None
    return {
        'profile': PROFILE, 'work': work, 'elapsed': min(float(elapsed), duration),
        'duration': duration, 'fraction': alpha, 'repetition': repetition if work in ('ArmCurl', 'GobletSquat') else None,
        'phase': phase, 'required_equipment': WORK_EQUIPMENT[work],
        'hands_world': hands, 'elbows_world': elbows, 'pelvis_drop': float(drop),
        'torso_pitch': float(pitch), 'head_offset_world': head_offset,
        'tool_axis_world': tool_axis, 'forward_world': f.copy(),
        'mouth_target_basis': 'INITIAL_UPRIGHT_HEAD_AND_KNOWN_FACING_AUTHORING_ANCHOR_NOT_MEASURED_MOUTH' if work=='DrinkWater' else None,
        'use_lease_required': active, 'must_hold': work in ('ArmCurl','GobletSquat','TowelWipe','DrinkWater'),
        'qualified_work_finished': alpha == 1., 'completion_ACK': False,
        'release_at_rep_bottom': False,
        'rest_boundary_candidate': bool(work in ('ArmCurl','GobletSquat') and 0.<alpha<1. and abs((alpha*3.)%1.)<1e-8),
        'authored_not_mocap': True, 'native_fit_and_visual_quality': 'PENDING',
    }


def transverse_frame_targets(anatomy, torso_targets, forward):
    """Actual shoulder/collar spans in a fixed forward/lateral bend frame."""
    import numpy as np
    frame = work_frame(forward)
    axis = _unit(np.asarray(torso_targets['head']) - np.asarray(torso_targets['pelvis']), 'torso axis')
    # The commanded lateral is perpendicular to the bend; no measured pose is
    # repaired. Degenerate side-bending requests fail rather than choosing yaw.
    side = frame['right'] - axis * float(np.dot(frame['right'], axis))
    side = _unit(side, 'torso lateral command')
    face = _unit(np.cross(axis, side), 'torso forward command')
    initial_pelvis = np.asarray(anatomy['pelvis'], dtype=float)
    initial_chest = np.asarray(anatomy['spine3'], dtype=float)
    old_axis = _unit(np.asarray(anatomy['head']) - initial_pelvis, 'initial torso')
    out = {}
    for part in ('collar', 'shoulder'):
        left, right = (np.asarray(anatomy[s+'_'+part], dtype=float) for s in ('left','right'))
        centre = (left+right)/2
        along = float(np.dot(centre-initial_chest, old_axis))
        centre_target = np.asarray(torso_targets['spine3']) + axis*along
        span = float(np.linalg.norm(right-left))
        if span < .03:
            raise ValueError('Actual named shoulder/collar span required')
        out['left_'+part] = centre_target-side*(span/2)
        out['right_'+part] = centre_target+side*(span/2)
    return out, {'up': axis, 'right': side, 'forward': face}


def shoulder_twist_audit(actual_left, actual_right, target_frame):
    """Measure raw anatomy's transverse error; never alter the raw points."""
    import numpy as np
    v = _array(actual_right, (3,), 'right shoulder') - _array(actual_left, (3,), 'left shoulder')
    axis = _unit(target_frame['up'], 'target torso')
    transverse = v-axis*float(np.dot(v, axis))
    transverse = _unit(transverse, 'actual transverse shoulder axis')
    right = _unit(target_frame['right'], 'target right')
    face = _unit(target_frame['forward'], 'target forward')
    signed = math.degrees(math.atan2(float(np.dot(transverse, face)), float(np.dot(transverse, right))))
    return {'shoulder_twist_degrees': signed, 'absolute_shoulder_twist_degrees': abs(signed),
            'maximum_degrees': SHOULDER_TWIST_MAX_DEGREES,
            'verified': abs(signed) <= SHOULDER_TWIST_MAX_DEGREES,
            'actual_shoulder_vector': v.tolist(), 'measured_pose_corrected': False}


def head_target_frame(body_targets, forward):
    """Commanded head frame follows neck->head pitch, with fixed lateral yaw."""
    import numpy as np
    up = _unit(np.asarray(body_targets['head'])-np.asarray(body_targets['neck']), 'neck to head command')
    lateral = work_frame(forward)['right']
    right = _unit(lateral-up*float(np.dot(lateral,up)), 'head lateral command')
    face = _unit(np.cross(up,right), 'head forward command')
    return {'up':up,'right':right,'forward':face}


def head_facing_audit(actual_forward, actual_right, target_frame):
    """Angular readback audit only; raw native vectors are retained unmodified."""
    import numpy as np
    raw = {'forward':_array(actual_forward,(3,),'actual head forward'),
           'right':_array(actual_right,(3,),'actual head right')}
    errors = {}
    for axis, value in raw.items():
        norm = float(np.linalg.norm(value))
        if norm < 1e-8:
            raise ValueError('Nondegenerate actual head orientation required')
        target = _unit(target_frame[axis], 'target head '+axis)
        cosine = float(np.clip(np.dot(value,target)/norm,-1.,1.))
        errors[axis+'_error_degrees'] = math.degrees(math.acos(cosine))
    return dict(errors, maximum_degrees=HEAD_FACING_MAX_DEGREES,
                verified=max(errors.values())<=HEAD_FACING_MAX_DEGREES,
                actual_forward_vector=raw['forward'].tolist(),actual_right_vector=raw['right'].tolist(),
                measured_pose_corrected=False,
                mouth_landmark_measured=False)


def _elbow(shoulder, hand, upper, forearm, bend_hint):
    """Exact two-link bend target; outside reach is an authoring error."""
    import numpy as np
    shoulder, hand = _array(shoulder, (3,), 'shoulder'), _array(hand, (3,), 'hand')
    delta = hand-shoulder; distance = float(np.linalg.norm(delta))
    if distance < 1e-8 or distance > upper+forearm+1e-6 or distance < abs(upper-forearm)-1e-6:
        raise ValueError('Authored hand target outside actual two-link arm reach')
    line = delta/distance
    hint = _array(bend_hint, (3,), 'bend hint')
    bend = _unit(hint-line*float(np.dot(hint, line)), 'elbow bend plane')
    along = (upper*upper-forearm*forearm+distance*distance)/(2*distance)
    height = math.sqrt(max(0., upper*upper-along*along))
    return shoulder+line*along+bend*height


class NativeSessionRetargetV2(NativeDeadliftRetarget):
    """New opt-in fitter: same source/hand/feet gates, explicit torso yaw gate.

    The old centreline-only objective cannot distinguish a twisted chest from
    one facing forward. Named collar/shoulder points and a calibrated chest
    orientation marker now constrain that missing transverse dimension.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        import numpy as np
        from .native_family_pose import _world_transform
        self.profile = PROFILE
        self.anatomy = dict(self.initial, pelvis=self.pelvis0)
        yaw = float(self.human.base_rot)
        self.work_forward = np.asarray([math.cos(yaw), 0., -math.sin(yaw)])
        self._marker_local = {}
        self._marker_calibration = {}
        # Calibrate actual link axes once from the admitted initial anatomy.
        # solve() maps the commanded upright directions into the link frame;
        # it does not project a fitted rotation back onto SO(3).
        for name in ('spine3','head'):
            transform = _world_transform(self.human.sim_obj.get_link_scene_node(self.names[name]))
            columns = np.column_stack([np.asarray(transform.transform_vector(self.mn.Vector3(x)),dtype=float)
                                       for x in ((1.,0.,0.),(0.,1.,0.),(0.,0.,1.))])
            if not np.isfinite(columns).all() or abs(float(np.linalg.det(columns))) < 1e-8:
                raise ValueError('Nondegenerate actual native chest orientation required')
            frame = work_frame(self.work_forward)
            self._marker_local[name] = {k:np.linalg.solve(columns, frame[k]) for k in ('right','forward')}
            self._marker_calibration[name] = dict(
                raw_initial_world_rotation_rows=columns.tolist(),
                local_axes={k:v.tolist()for k,v in self._marker_local[name].items()},
                intended_initial_world_axes={k:frame[k].tolist()for k in ('right','forward')},
                semantic_face_or_mouth_landmark_measured=False,
                measured_pose_corrected=False)
        self.native_metadata.update(motion_profile=PROFILE, fixed_work_forward=self.work_forward.tolist(),
            transverse_frame_measured_on_native=True, shoulder_twist_max_degrees=SHOULDER_TWIST_MAX_DEGREES,
            head_facing_max_degrees=HEAD_FACING_MAX_DEGREES,
            mouth_landmark_measured=False,
            orientation_marker_calibration=self._marker_calibration,
            original_timeline_unchanged=True, native_motion_validation='PENDING')

    def _fit_target_bundle(self, hands, body, *, elbow_targets=None, strict=True, label=None):
        import numpy as np
        from .native_family_pose import _link_position, _world_transform, _solve_fk, _feet_geometry
        hands = _array(hands, (2,3), 'hands')
        transverse, frame = transverse_frame_targets(self.anatomy, body, self.work_forward)
        body = dict(body, **transverse)
        head_frame = head_target_frame(body,self.work_forward)
        marker_frames = {'spine3':frame,'head':head_frame}
        if elbow_targets is None:
            elbow_targets = []
            for i, side in enumerate(('left','right')):
                upper = float(np.linalg.norm(self.initial[side+'_elbow']-self.initial[side+'_shoulder']))
                lower = (float(np.linalg.norm(self.initial[side+'_wrist']-self.initial[side+'_elbow'])) +
                         float(np.linalg.norm(self.initial_hands[i]-self.initial[side+'_wrist'])))
                hint = -frame['up'] + frame['right'] * (-.35 if i==0 else .35) - frame['forward']*.15
                elbow_targets.append(_elbow(body[side+'_shoulder'], hands[i], upper, lower, hint))
        elbows = _array(elbow_targets,(2,3),'elbows')
        centre_names = ('left_knee','right_knee','spine3','neck','head')
        transverse_names = ('left_collar','right_collar','left_shoulder','right_shoulder')
        def marker():
            values=[]
            for name, axes in self._marker_local.items():
                transform=_world_transform(self.human.sim_obj.get_link_scene_node(self.names[name]))
                for axis in ('right','forward'):
                    values.extend(np.asarray(transform.transform_vector(self.mn.Vector3(axes[axis])),dtype=float)*.35)
            return values
        def measured():
            feet=[_link_position(self.human,self.names[x])for x in ('left_ankle','right_ankle','left_foot','right_foot')]
            values=[np.asarray(feet).reshape(-1)*self.objective_weights['feet'],
                    np.asarray([_link_position(self.human,self.names[x])for x in centre_names]).reshape(-1)*self.objective_weights['body'],
                    np.asarray([_link_position(self.human,self.names[x])for x in transverse_names]).reshape(-1)*3.,
                    np.asarray([_link_position(self.human,self.names[x])for x in ('left_elbow','right_elbow')]).reshape(-1)*1.5,
                    np.asarray([self.human.ee_transform(i).translation for i in (0,1)]).reshape(-1)*4.,
                    np.asarray(marker())]
            return np.concatenate(values)
        desired_marker=[]
        for name in self._marker_local:
            for axis in ('right','forward'):desired_marker.extend(marker_frames[name][axis]*.35)
        desired=np.r_[np.asarray(self.initial_feet).reshape(-1)*self.objective_weights['feet'],
                      np.asarray([body[x]for x in centre_names]).reshape(-1)*self.objective_weights['body'],
                      np.asarray([body[x]for x in transverse_names]).reshape(-1)*3.,
                      elbows.reshape(-1)*1.5,hands.reshape(-1)*4.,desired_marker]
        fit=_solve_fk(self,self.groups,measured,desired,iterations=self.iterations,tolerance=.015)
        quaternions=np.asarray(self.joints).reshape(-1,4)
        quaternions[np.sum(quaternions*self.previous_quaternions,axis=1)<0]*=-1
        self.joints=quaternions.reshape(-1).tolist();self.apply();self.previous_quaternions=quaternions.copy()
        actual_feet=[_link_position(self.human,self.names[x])for x in ('left_ankle','right_ankle','left_foot','right_foot')]
        drift=max(float(np.linalg.norm(a-b))for a,b in zip(actual_feet,self.initial_feet))
        actual_hands=np.asarray([self.human.ee_transform(i).translation for i in (0,1)])
        hand_errors=np.linalg.norm(actual_hands-hands,axis=1)
        geometry=_feet_geometry(self.human,self.names,self.urdf_geometry)
        sole=min((float(x['min_world'][1])for x in geometry),default=float('-inf'))
        feet_ok=drift<=self.feet_tolerance and self.floor_y-.015<=sole<=self.floor_y+.08
        actual_body={x:_link_position(self.human,self.names[x])for x in centre_names+transverse_names}
        actual_body['pelvis']=(_link_position(self.human,self.names['left_hip'])+_link_position(self.human,self.names['right_hip']))/2
        alignment=torso_segment_alignment(actual_body,body)
        body_errors={x:float(np.linalg.norm(actual_body[x]-body[x]))for x in centre_names+transverse_names}
        twist=shoulder_twist_audit(actual_body['left_shoulder'],actual_body['right_shoulder'],frame)
        head_transform=_world_transform(self.human.sim_obj.get_link_scene_node(self.names['head']))
        head_readback={axis:np.asarray(head_transform.transform_vector(self.mn.Vector3(self._marker_local['head'][axis])),dtype=float)
                       for axis in ('forward','right')}
        head_facing=head_facing_audit(head_readback['forward'],head_readback['right'],head_frame)
        actual_elbows=np.asarray([_link_position(self.human,self.names[x])for x in ('left_elbow','right_elbow')])
        elbow_errors=np.linalg.norm(actual_elbows-elbows,axis=1)
        body_ok=(alignment['pelvis->head']>=math.cos(math.radians(45.))and
                 max(body_errors[x]for x in ('left_knee','right_knee'))<=.18)
        transverse_ok=(twist['verified']and max(body_errors[x]for x in transverse_names)<=SHOULDER_POSITION_TOLERANCE_M)
        elbows_ok=max(elbow_errors)<=ELBOW_POSITION_TOLERANCE_M
        row=dict(motion_profile=PROFILE,label=label,work_hand_targets_world=hands.tolist(),
                 actual_hands_world=actual_hands.tolist(),hand_errors_m=hand_errors.tolist(),
                 foot_anchor_max_drift_m=drift,foot_visual_min_y=sole,floor_y=self.floor_y,
                 feet_verified=bool(feet_ok),body_target_errors_m=body_errors,
                 body_targets_world={k:np.asarray(v).tolist()for k,v in body.items()},
                 actual_body_links_world={k:np.asarray(v).tolist()for k,v in actual_body.items()},
                 torso_segment_cosines=alignment,transverse_frame={k:v.tolist()for k,v in frame.items()},
                 shoulder_twist=twist,elbow_targets_world=elbows.tolist(),actual_elbows_world=actual_elbows.tolist(),
                 head_target_frame={k:v.tolist()for k,v in head_frame.items()},head_facing=head_facing,
                 elbow_errors_m=elbow_errors.tolist(),transverse_pose_verified=bool(transverse_ok),
                 elbows_verified=bool(elbows_ok),native_joint_positions=list(self.joints),
                 native_pose_verified=bool(feet_ok and body_ok and max(hand_errors)<=self.hand_tolerance and transverse_ok and elbows_ok and head_facing['verified']),
                 solver=fit,original_hand_tolerance_m=self.hand_tolerance,original_feet_tolerance_m=self.feet_tolerance,
                 force_contact_or_biomechanics_validated=False,measured_pose_corrected=False)
        if strict and not row['native_pose_verified']:
            raise RuntimeError('Session fixed-frame native pose gate failed: '+str(label))
        return row

    def fit(self,index,*,strict=True):
        """Drop-in old timeline API with new transverse constraints and audit."""
        sample=self.timeline.sample(index);targets=self._targets(sample)
        delta=self.scene[:3,:3]@(sample['positions'][self.timeline.names.index('pelvis')]-self.source_pelvis0)
        self.base=self.mn.Matrix4(self.original[2]);self.base.translation+=self.mn.Vector3(delta);self.apply()
        row=self._fit_target_bundle(targets['hands'],targets,strict=strict,label='DeadliftSet')
        row.update(source_index=index,source_seconds=sample['source_seconds'],phase=sample['phase'],
                   repetition=sample['repetition'],source_held=sample['held'],
                   bilateral_grip_verified=bool(max(row['hand_errors_m'])<=self.hand_tolerance and sample['held']),
                   target_grips_world=targets['hands'].tolist(),root_matrix_columns=[list(x)for x in self.base],
                   pose_contract=PROFILE,kinematic_authored_not_mocap=True)
        self.history.append(row);return row

    def fit_targets(self,hand_targets,*,pelvis_drop=0.,torso_pitch=0.,head_offset=(0.,0.,0.),elbow_targets=None,strict=True,label=None):
        """Native work API; targets/offsets are world coordinates and radians."""
        import numpy as np
        from .native_family_pose import reachable_knee_target
        drop=float(pelvis_drop);pitch=float(torso_pitch)
        if not math.isfinite(drop)or not 0<=drop<=.35 or not math.isfinite(pitch)or abs(pitch)>math.radians(40.):
            raise ValueError('Bounded explicit pelvis drop and torso pitch required')
        frame=work_frame(self.work_forward);f,up=frame['forward'],frame['up'];delta=-up*drop
        self.base=self.mn.Matrix4(self.original[2]);self.base.translation+=self.mn.Vector3(delta);self.apply()
        body={'pelvis':self.pelvis0+delta}
        old='pelvis';current=body['pelvis'];initial=dict(self.initial,pelvis=self.pelvis0)
        axis=up*math.cos(pitch)+f*math.sin(pitch)
        for name in ('spine3','neck','head'):
            current=current+axis*float(np.linalg.norm(initial[name]-initial[old]));body[name]=current.copy();old=name
        # Caller can reproduce the legacy low reach's explicit head displacement.
        offset=_array(head_offset,(3,),'head_offset')
        if float(np.linalg.norm(offset))>1e-10:body['head']=self.initial['head']+offset
        for side in ('left','right'):
            hip=self.initial[side+'_hip']+delta;ankle=self.initial[side+'_ankle']
            upper=float(np.linalg.norm(self.initial[side+'_knee']-self.initial[side+'_hip']))
            lower=float(np.linalg.norm(self.initial[side+'_ankle']-self.initial[side+'_knee']))
            body[side+'_knee']=reachable_knee_target(hip,ankle,upper,lower,f)
        return self._fit_target_bundle(hand_targets,body,elbow_targets=elbow_targets,strict=strict,label=label)

    def fit_work(self,hand_targets,*,pelvis_drop=0.,head_offset=(0.,0.,0.),strict=True):
        return self.fit_targets(hand_targets,pelvis_drop=pelvis_drop,head_offset=head_offset,strict=strict,label='legacy_work_fixed_frame')

    def fit_authored_work(self,work,elapsed,*,duration=None,strict=True):
        sample=sample_authored_work(work,elapsed,self.anatomy,self.initial_hands,forward=self.work_forward,duration=duration)
        row=self.fit_targets(sample['hands_world'],pelvis_drop=sample['pelvis_drop'],torso_pitch=sample['torso_pitch'],
            head_offset=sample['head_offset_world'],elbow_targets=sample['elbows_world'],strict=strict,label=work)
        row.update(authored_work_sample={k:(v.tolist()if hasattr(v,'tolist')else v)for k,v in sample.items()if k!='elbows_world'},
                   work=work,phase=sample['phase'],fraction=sample['fraction'],qualified_work_finished=sample['qualified_work_finished'])
        return row


def centreline_yaw_blindness_counterexample():
    """CPU witness: the old torso gate accepts a 90-degree transverse twist."""
    actual={'pelvis':[0.,0.,0.],'spine3':[0.,.30,0.],'neck':[0.,.50,0.],'head':[0.,.65,0.]}
    old=torso_segment_alignment(actual,actual)
    target={'up':[0.,1.,0.],'right':[0.,0.,1.],'forward':[1.,0.,0.]}
    new=shoulder_twist_audit([-.15,.30,0.],[.15,.30,0.],target)
    return dict(centreline_cosines=old,old_hip_to_head_45degree_gate_accepts=True,
                transverse_twist_degrees=new['absolute_shoulder_twist_degrees'],new_transverse_gate_accepts=new['verified'],
                scope='Synthetic CPU underconstraint witness, not replay or exact cause proof of an old native clip')
