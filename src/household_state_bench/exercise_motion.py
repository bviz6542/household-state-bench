"""Exact authored deadlift timeline and task-owned native anatomy retargeting.

The source is positional authored animation, NOT mocap/native joint rotations.
Only Timeline.load uses NumPy; native classes import Magnum lazily. No process,
simulator, model, download or GPU work starts at module import.
"""
import hashlib
import math
from pathlib import Path


SOURCE_SHA = "e33ff74a85830b93988446937391e1fc4edddd1e2c82f63efada82736ef722e3"
PREREQUISITE_FRAMES = (0, 78, 132, 186, 432, 504)
CONTROL_DT = .1


def pose_objective_weights(hand_tolerance, feet_tolerance, body_reference_scale=.18):
    """Equal objective contribution at each declared physical residual scale."""
    values=tuple(float(x) for x in (hand_tolerance,feet_tolerance,body_reference_scale))
    if not all(math.isfinite(x) and x>0 for x in values):
        raise ValueError('Positive finite pose tolerances required')
    scale=4.*values[0]
    return dict(hands=scale/values[0],feet=scale/values[1],body=scale/values[2])


def native_torso_chain_targets(initial_native, source_current, pelvis_target, rotation):
    """Retain actual adjacent segment lengths and authored segment directions."""
    import numpy as np
    r=np.asarray(rotation,dtype=float);current=np.asarray(pelvis_target,dtype=float)
    if r.shape!=(3,3) or current.shape!=(3,) or not np.isfinite(r).all() or not np.isfinite(current).all():
        raise ValueError('Finite torso frame and pelvis required')
    if not np.allclose(r.T@r,np.eye(3),atol=1e-6) or abs(np.linalg.det(r)-1)>1e-6:
        raise ValueError('Proper torso rotation required')
    result={};old_native='pelvis';old_source='pelvis'
    for name,source in (('spine3','chest'),('neck','neck'),('head','head')):
        a,b=(np.asarray(initial_native[k],dtype=float)for k in (old_native,name))
        c,d=(np.asarray(source_current[k],dtype=float)for k in (old_source,source))
        if any(v.shape!=(3,)or not np.isfinite(v).all()for v in (a,b,c,d)):
            raise ValueError('Finite named torso points required')
        length=float(np.linalg.norm(b-a));direction=r@(d-c);norm=float(np.linalg.norm(direction))
        if min(length,norm)<1e-8:raise ValueError('Nondegenerate torso segment required')
        current=current+direction/norm*length;result[name]=current.copy()
        old_native,old_source=name,source
    return result


def torso_segment_alignment(actual, wanted):
    """Direction fidelity independent of the avatar's segment lengths."""
    import numpy as np
    result={}
    for a,b in (('pelvis','spine3'),('spine3','neck'),('neck','head'),('pelvis','head')):
        x=np.asarray(actual[b],dtype=float)-np.asarray(actual[a],dtype=float)
        y=np.asarray(wanted[b],dtype=float)-np.asarray(wanted[a],dtype=float)
        if x.shape!=(3,)or y.shape!=(3,)or not np.isfinite(x).all()or not np.isfinite(y).all():
            raise ValueError('Finite torso segments required')
        norm=float(np.linalg.norm(x)*np.linalg.norm(y))
        if norm<1e-10:raise ValueError('Nondegenerate torso alignment required')
        result[a+'->'+b]=float(np.clip(np.dot(x,y)/norm,-1.,1.))
    return result


def empty_hand_targets(initial_native, source_initial, source_current, rotation):
    """Retain actual native rest hands, replay original empty-hand displacement."""
    import numpy as np
    a,b,c=(np.asarray(x,dtype=float) for x in (initial_native,source_initial,source_current))
    r=np.asarray(rotation,dtype=float)
    if any(x.shape!=(2,3) or not np.isfinite(x).all() for x in (a,b,c)) or r.shape!=(3,3) or not np.isfinite(r).all() or not np.allclose(r.T@r,np.eye(3),atol=1e-6) or abs(np.linalg.det(r)-1)>1e-6:
        raise ValueError('Two finite native/source hand positions and proper rotation required')
    return a+(c-b)@r.T


def rest_to_grip_targets(initial_native,source_initial,source_current,source_grips,scene):
    """Fade rig-specific rest offset to zero at the actual shaft anchors."""
    import numpy as np
    native,rest,current,grips=(np.asarray(x,dtype=float) for x in (initial_native,source_initial,source_current,source_grips))
    if any(x.shape!=(2,3) or not np.isfinite(x).all() for x in (native,rest,current,grips)):
        raise ValueError('Two finite native/rest/current/grip positions required')
    rigid_inverse(scene)
    rest_world=transform_points(scene,rest);current_world=transform_points(scene,current)
    remaining=np.linalg.norm(current-grips,axis=1);span=np.linalg.norm(rest-grips,axis=1)
    weight=np.clip(remaining/np.maximum(span,1e-9),0.,1.)
    return current_world+(native-rest_world)*weight[:,None]


def playback_indices():
    """169 uniformly timed samples incl. t=0 and16.8; no discarded interval."""
    return tuple(range(0, 505, 3))


def rigid_inverse(matrix):
    import numpy as np
    m = np.asarray(matrix, dtype=float)
    if m.shape != (4, 4) or not np.isfinite(m).all() or not np.allclose(m[3], [0, 0, 0, 1]):
        raise ValueError("A finite row-major affine transform is required")
    r = m[:3, :3]
    if not np.allclose(r.T @ r, np.eye(3), atol=1e-6) or abs(np.linalg.det(r)-1) > 1e-6:
        raise ValueError("No asset/body rescaling or reflection is allowed")
    result = np.eye(4)
    result[:3, :3], result[:3, 3] = r.T, -r.T @ m[:3, 3]
    return result


def transform_points(matrix, points):
    import numpy as np
    m, p = np.asarray(matrix, dtype=float), np.asarray(points, dtype=float)
    return (m[:3, :3] @ p.reshape(-1, 3).T).T.reshape(p.shape) + m[:3, 3]


def quaternion_slerp_xyzw(a,b,alpha):
    """Shortest normalized quaternion arc; no dependency on native math API."""
    import numpy as np
    a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    if a.shape!=(4,)or b.shape!=(4,)or not 0<=alpha<=1 or min(np.linalg.norm(a),np.linalg.norm(b))<1e-10:
        raise ValueError('Two finite nonzero xyzw quaternions and bounded fraction required')
    a=a/np.linalg.norm(a);b=b/np.linalg.norm(b);dot=float(np.dot(a,b))
    if dot<0:b=-b;dot=-dot
    if dot>.9995:
        q=(1-alpha)*a+alpha*b
        return q/np.linalg.norm(q)
    angle=math.acos(max(-1.,min(1.,dot)))
    return (math.sin((1-alpha)*angle)*a+math.sin(alpha*angle)*b)/math.sin(angle)


class Timeline:
    def __init__(self, arrays):
        import numpy as np
        self.arrays = arrays
        self.positions = np.asarray(arrays['positions_m'], dtype=float)
        self.times = np.asarray(arrays['timestamps_seconds'], dtype=float)
        self.names = tuple(str(x) for x in arrays['joint_names'])
        self.bar = np.asarray(arrays['barbell_transform_world'], dtype=float)
        self.grips = np.asarray(arrays['authored_bar_grip_targets_world_m'], dtype=float)
        self.held = np.asarray(arrays['held'], dtype=bool)
        self.phases = tuple(str(x) for x in arrays['phase'])
        self.reps = np.asarray(arrays['repetition'], dtype=int)
        if self.positions.shape != (505, 21, 3) or self.bar.shape != (505, 4, 4) or self.grips.shape != (505, 2, 3):
            raise ValueError("Original 505-frame authored resource shape changed")
        if len(set(self.names)) != 21 or self.held.shape != (505,) or len(self.phases) != 505:
            raise ValueError("Incomplete authored phase/marker inventory")
        if not all(np.isfinite(x).all() for x in (self.positions, self.times, self.bar, self.grips)):
            raise ValueError("Nonfinite motion")
        if self.times.shape != (505,) or not np.allclose(self.times, np.arange(505)/30., atol=1e-10):
            raise ValueError("Preserve original30fps/16.8-second timestamps")
        local = np.array([[0., .225, -.3], [0., .225, .3]])
        for i, matrix in enumerate(self.bar):
            rigid_inverse(matrix)
            if not np.allclose(transform_points(matrix, local), self.grips[i], atol=1e-8):
                raise ValueError("Original .60m bilateral shaft anchors changed")
        if any(not self.held[i] for i, phase in enumerate(self.phases) if phase == 'floor_hold'):
            raise ValueError("A source floor pause cannot release the bar")

    @classmethod
    def load(cls, path):
        import numpy as np
        path = Path(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE_SHA:
            raise ValueError("Authored NPZ bytes differ; no resampling/rewrite of original")
        with np.load(path, allow_pickle=False) as loaded:
            arrays = {key: loaded[key].copy() for key in loaded.files}
        return cls(arrays)

    def sample(self, index):
        if type(index) is not int or not 0 <= index < 505:
            raise ValueError("Exact source frame required")
        return {'source_index': index, 'source_seconds': float(self.times[index]),
                'positions': self.positions[index].copy(), 'bar': self.bar[index].copy(),
                'grips': self.grips[index].copy(), 'held': bool(self.held[index]),
                'phase': self.phases[index], 'repetition': int(self.reps[index])}


class NativeDeadliftRetarget:
    """Warm-start bounded native quaternion fit, not direct copying of XYZ.

    Source body displacement/segment directions produce targets on the actual
    rig's segment lengths; actual feet remain anchored. Both EE-to-bar anchors
    have priority. Every accepted native sample reports residuals. Failure never
    changes the source geometry, floor, timeline or solver tolerance.
    """
    def __init__(self, human, timeline, scene_transform, floor_y, urdf_path,
                 hand_tolerance=.065, feet_tolerance=.045, iterations=65):
        import numpy as np
        import magnum as mn
        from .native_family_pose import _named_links, _joint_groups, _link_position, _urdf_visual_boxes
        self.np, self.mn, self.human, self.timeline = np, mn, human, timeline
        self.scene = np.asarray(scene_transform, dtype=float)
        rigid_inverse(self.scene)
        self.floor_y, self.hand_tolerance, self.feet_tolerance = float(floor_y), float(hand_tolerance), float(feet_tolerance)
        if not 0 < self.hand_tolerance <= .075 or not 0 < self.feet_tolerance <= .05 or not 1 <= iterations <= 80:
            raise ValueError("Predeclare conservative fit limits")
        self.iterations = int(iterations)
        self.objective_weights=pose_objective_weights(self.hand_tolerance,self.feet_tolerance)
        self.original = (list(human.sim_obj.joint_positions), mn.Matrix4(human.offset_transform),
                         mn.Matrix4(human.base_transformation))
        self.joints, self.offset, self.base = self.original
        self.joints = list(self.joints)
        self.names = _named_links(human)
        required = ('left_hip', 'right_hip', 'left_knee', 'right_knee', 'left_ankle', 'right_ankle',
                    'left_foot', 'right_foot', 'spine1', 'spine2', 'spine3', 'neck', 'head',
                    'left_collar', 'right_collar', 'left_shoulder', 'right_shoulder', 'left_elbow',
                    'right_elbow', 'left_wrist', 'right_wrist')
        if any(name not in self.names for name in required):
            raise ValueError("Missing exact named native anatomy; no index fallback")
        self.groups = _joint_groups(human, [self.names[name] for name in required])
        self.initial = {name: _link_position(human, self.names[name]) for name in required}
        self.pelvis0 = (self.initial['left_hip'] + self.initial['right_hip'])/2
        self.initial_feet = [self.initial[x].copy() for x in ('left_ankle', 'right_ankle', 'left_foot', 'right_foot')]
        self.initial_hands = np.asarray([human.ee_transform(i).translation for i in (0,1)],dtype=float)
        self.urdf_geometry = _urdf_visual_boxes(urdf_path)
        self.native_metadata = {'joint_slices': self.groups, 'initial_native_links': {k: v.tolist() for k, v in self.initial.items()},
            'ee_link_names': [human.sim_obj.get_link_name(link) for link in human.params.ee_links],
            'base_offset': list(human.params.base_offset), 'source_markers_are_native_rotations': False}
        if self.native_metadata['ee_link_names'] != ['left_index1', 'right_index1']:
            raise ValueError("Actual EE side identity differs from frozen left/right mapping")
        self.source0 = {key: timeline.positions[0, timeline.names.index(key)] for key in timeline.names}
        self.source_pelvis0 = self.source0['pelvis']
        self.previous_quaternions = self.np.asarray(self.joints).reshape(-1, 4).copy()
        self.history = []

    def apply(self):
        self.human.set_joint_transform(self.joints, self.offset, self.base)
        self.human.update()

    def restore(self):
        self.human.set_joint_transform(*self.original)
        self.human.update()

    def _targets(self, sample):
        np = self.np
        p = {key: sample['positions'][self.timeline.names.index(key)] for key in self.timeline.names}
        r = self.scene[:3, :3]
        delta = r @ (p['pelvis'] - self.source_pelvis0)
        targets = {'pelvis': self.pelvis0 + delta}
        # Preserve bend directions, use actual segment lengths, never source .43/.33 bones.
        for side in ('left', 'right'):
            h, k, a = (side+'_'+part for part in ('hip', 'knee', 'ankle'))
            hip = self.initial[h] + delta
            source_dir = r @ (p[k]-p[h]); source_dir /= np.linalg.norm(source_dir)
            targets[k] = hip + source_dir * np.linalg.norm(self.initial[k]-self.initial[h])
        targets.update(native_torso_chain_targets(dict(self.initial,pelvis=self.pelvis0),p,targets['pelvis'],r))
        grip_phase=sample['held'] or sample['phase'] in ('grip','release')
        targets['hands'] = (transform_points(self.scene,sample['grips']) if grip_phase else
            rest_to_grip_targets(self.initial_hands,[self.source0[n] for n in ('left_hand','right_hand')],
                [p[n] for n in ('left_hand','right_hand')],sample['grips'],self.scene))
        return targets

    def fit(self, index, *, strict=True):
        import numpy as np
        from .native_family_pose import _link_position, _solve_fk, _feet_geometry
        sample = self.timeline.sample(index)
        targets = self._targets(sample)
        source_delta = self.scene[:3, :3] @ (sample['positions'][self.timeline.names.index('pelvis')] - self.source_pelvis0)
        self.base = self.mn.Matrix4(self.original[2])
        self.base.translation += self.mn.Vector3(source_delta)
        self.apply()
        def measured():
            feet = [_link_position(self.human, self.names[x]) for x in ('left_ankle', 'right_ankle', 'left_foot', 'right_foot')]
            body = [_link_position(self.human, self.names[x]) for x in ('left_knee', 'right_knee', 'spine3', 'neck', 'head')]
            values = [np.asarray(feet).reshape(-1)*self.objective_weights['feet'], np.asarray(body).reshape(-1)*self.objective_weights['body']]
            if targets['hands'] is not None:
                values.append(np.asarray([self.human.ee_transform(i).translation for i in (0, 1)]).reshape(-1)*4.)
            return np.concatenate(values)
        desired = [np.asarray(self.initial_feet).reshape(-1)*self.objective_weights['feet'],
                   np.asarray([targets[x] for x in ('left_knee', 'right_knee', 'spine3', 'neck', 'head')]).reshape(-1)*self.objective_weights['body']]
        if targets['hands'] is not None: desired.append(targets['hands'].reshape(-1)*4.)
        fit = _solve_fk(self, self.groups, measured, np.concatenate(desired), iterations=self.iterations, tolerance=.015)
        quaternions = np.asarray(self.joints).reshape(-1, 4)
        # Equivalent q/-q sign continuity; no new geometry/root target adjustment.
        quaternions[np.sum(quaternions*self.previous_quaternions, axis=1) < 0] *= -1
        self.joints = quaternions.reshape(-1).tolist(); self.apply()
        self.previous_quaternions = quaternions.copy()
        actual_feet = [_link_position(self.human, self.names[x]) for x in ('left_ankle', 'right_ankle', 'left_foot', 'right_foot')]
        foot_drift = max(float(np.linalg.norm(a-b)) for a, b in zip(actual_feet, self.initial_feet))
        hands = np.asarray([self.human.ee_transform(i).translation for i in (0, 1)])
        hand_errors = [] if targets['hands'] is None else np.linalg.norm(hands-targets['hands'], axis=1).tolist()
        feet_geometry = _feet_geometry(self.human, self.names, self.urdf_geometry)
        min_sole = min((float(row['min_world'][1]) for row in feet_geometry), default=float('-inf'))
        feet_ok = foot_drift <= self.feet_tolerance and self.floor_y-.015 <= min_sole <= self.floor_y+.08
        hands_ok = not hand_errors or max(hand_errors) <= self.hand_tolerance
        body_errors = {name: float(np.linalg.norm(_link_position(self.human, self.names[name])-targets[name]))
                       for name in ('left_knee', 'right_knee', 'spine3', 'neck', 'head')}
        actual_body={name:_link_position(self.human,self.names[name]) for name in ('spine3','neck','head')}
        actual_body['pelvis']=(_link_position(self.human,self.names['left_hip'])+_link_position(self.human,self.names['right_hip']))/2
        alignment=torso_segment_alignment(actual_body,targets)
        direction_floor=math.cos(math.radians(45.))
        body_ok=(alignment['pelvis->head']>=direction_floor and
                 max(body_errors[name] for name in ('left_knee','right_knee'))<=.18)
        row = {'source_index': index, 'source_seconds': sample['source_seconds'], 'phase': sample['phase'],
               'repetition': sample['repetition'], 'source_held': sample['held'], 'hand_errors_m': hand_errors,
               'actual_hands_world': hands.tolist(), 'target_grips_world': None if targets['hands'] is None else targets['hands'].tolist(),
               'foot_anchor_max_drift_m': foot_drift, 'foot_visual_min_y': min_sole, 'floor_y': self.floor_y,
               'body_target_errors_m': body_errors,
               'body_targets_world':{name:targets[name].tolist() for name in body_errors},
               'actual_body_links_world':{name:_link_position(self.human,self.names[name]).tolist() for name in body_errors},
               'torso_target_profile':'NATIVE_ADJACENT_SEGMENT_LENGTHS_AUTHORED_DIRECTIONS',
               'torso_segment_cosines':alignment,'minimum_torso_axis_cosine':direction_floor,'torso_axis':'hip_midpoint_to_head',
               'torso_direction_tolerance_degrees':45.,'torso_position_residuals_are_diagnostic':True,
               'pose_contract':'NATIVE_ANATOMY_TASK_MOTION_V18',
               'native_pose_verified': bool(hands_ok and feet_ok and body_ok),
               'feet_verified': bool(feet_ok), 'bilateral_grip_verified': bool(hands_ok and len(hand_errors) == 2 and (sample['held'] or sample['phase'] in ('grip','release'))),
               'hands_target_profile': 'EXACT_AUTHORED_BAR_GRIPS' if sample['held'] or sample['phase'] in ('grip','release') else 'ORIGINAL_HAND_PATH_NATIVE_REST_OFFSET_FADES_TO_SHAFT',
               'solver': fit, 'objective_weights':dict(self.objective_weights), 'native_joint_positions': list(self.joints), 'root_matrix_columns': [list(x) for x in self.base],
               'kinematic_authored_not_mocap': True, 'force_balance_or_dual_physical_contact_validated': False}
        self.history.append(row)
        if strict and not row['native_pose_verified']:
            raise RuntimeError("Authored exercise retarget prerequisite/sample failed at frame %s" % index)
        return row

    def fit_work(self, hand_targets, *, pelvis_drop=0., head_offset=(0., 0., 0.), strict=True):
        """New authored next-station gesture, not a relabeled deadlift/mocap clip.

        Targets are declared by the exercise driver. The current native body
        anchors/lengths are retained. Both feet and actual EE samples are audited.
        """
        import numpy as np
        from .native_family_pose import _link_position, _solve_fk, _feet_geometry
        targets=np.asarray(hand_targets,dtype=float)
        if targets.shape!=(2,3) or not np.isfinite(targets).all() or not 0<=pelvis_drop<=.35:
            raise ValueError('Two bounded authored hand targets required')
        self.base=self.mn.Matrix4(self.original[2])
        self.base.translation+=self.mn.Vector3(0.,-float(pelvis_drop),0.)
        self.apply()
        head_target=self.initial['head']+np.asarray(head_offset,dtype=float)
        def measure():
            feet=[_link_position(self.human,self.names[x]) for x in ('left_ankle','right_ankle','left_foot','right_foot')]
            hands=[self.human.ee_transform(i).translation for i in (0,1)]
            return np.r_[np.asarray(feet).reshape(-1)*self.objective_weights['feet'],np.asarray(hands).reshape(-1)*4.,
                         _link_position(self.human,self.names['head'])*.4]
        desired=np.r_[np.asarray(self.initial_feet).reshape(-1)*self.objective_weights['feet'],targets.reshape(-1)*4.,head_target*.4]
        fit=_solve_fk(self,self.groups,measure,desired,iterations=self.iterations,tolerance=.015)
        hands=np.asarray([self.human.ee_transform(i).translation for i in (0,1)])
        errors=np.linalg.norm(hands-targets,axis=1)
        feet=[_link_position(self.human,self.names[x]) for x in ('left_ankle','right_ankle','left_foot','right_foot')]
        drift=max(float(np.linalg.norm(a-b)) for a,b in zip(feet,self.initial_feet))
        geometry=_feet_geometry(self.human,self.names,self.urdf_geometry)
        sole=min((float(r['min_world'][1]) for r in geometry),default=float('-inf'))
        feet_ok=drift<=self.feet_tolerance and self.floor_y-.015<=sole<=self.floor_y+.08
        row={'work_hand_targets_world':targets.tolist(),'actual_hands_world':hands.tolist(),
             'hand_errors_m':errors.tolist(),'foot_anchor_max_drift_m':drift,'foot_visual_min_y':sole,
             'feet_verified':bool(feet_ok),'native_pose_verified':bool(feet_ok and max(errors)<=self.hand_tolerance),
             'native_joint_positions':list(self.joints),'solver':fit,'physical_contact_validated':False}
        if strict and not row['native_pose_verified']:raise RuntimeError('Next-station gesture target unreachable')
        return row
