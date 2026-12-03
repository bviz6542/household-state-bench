"""Waist-level, continuous same-ID carry; no camera or pose hiding of failures."""
import math
from .workspace_seated_v4 import SeatedWorkspaceWorld


def carry_target(base, forward):
    """Fixed body-relative target, never a private goal or an endpoint search."""
    import numpy as np
    b, f = np.asarray(base, dtype=float), np.asarray(forward, dtype=float).copy()
    if b.shape != (3,) or f.shape != (3,) or not np.isfinite([b, f]).all():
        raise ValueError('Finite base and heading required')
    f[1] = 0.
    length = float(np.linalg.norm(f))
    if length < 1e-6:
        raise ValueError('Horizontal heading required')
    f /= length
    left = np.asarray([-f[2], 0., f[0]])
    return b + .38*f + .24*left + [0., 1.00, 0.]


class NaturalCarryWorkspaceWorld(SeatedWorkspaceWorld):
    VERSION = 'workspace_natural_carry_v5'
    PROFILE = 'benchmark/scenarios/workspace_relocation_v5/definition.json'
    PROTOCOL = 'benchmark/scenarios/workspace_relocation_v5/inference_protocol.json'
    VIEWER_TITLE = 'Workspace natural carry V5 | SCRIPTED REFERENCE'
    HUMAN_CARRY_HAND = 0

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Real initial standing upper body, not the bent tabletop grasp pose.
        from .workspace_pose import _arm_slices
        h = self.actor(1)
        indices, metadata = _arm_slices(h, self.runtime['humanoid_urdf'])
        upper = set(indices[0]) | set(indices[1])
        for link in h.sim_obj.get_link_ids():
            if h.sim_obj.get_link_name(link) in ('spine1','spine2','spine3','neck','head'):
                start = int(h.sim_obj.get_link_joint_pos_offset(link))
                upper.update(range(start, start+int(h.sim_obj.get_link_num_joint_pos(link))))
        q = list(h.sim_obj.joint_positions)
        self.carry_neutral = {i:q[i] for i in sorted(upper)}
        self.carry_audits = []
        self.write('carry_authoring.json', dict(upper_body_indices=sorted(upper), arm_metadata=metadata,
            body_forward_m=.38, body_left_m=.24, height_above_base_m=1.,
            original_task_flow_unchanged=True, object_pose_repair=False, force_simulation=False))

    def plan_low_carry(self, job):
        from .native_family_pose import refine_standing_reach
        from .workspace_human_reach_v14 import validate_path
        from .workspace_seated_transport_v4 import retime_reach
        from .workspace_facing_v9 import logical_heading
        from .workspace_seated_state_v4 import native_state
        a, np = self.actor(1), self.np
        original = (list(a.sim_obj.joint_positions), self.mn.Matrix4(a.offset_transform), self.mn.Matrix4(a.base_transformation))
        clock = float(self.sim.get_world_time())
        objects = {k:np.asarray(o.transformation).copy() for k,o in self.items.items()}
        heading = logical_heading(native_state(self))
        target = carry_target(a.base_pos, [math.cos(heading),0.,-math.sin(heading)])
        fitted = None
        try:
            q = list(original[0])
            for i,v in self.carry_neutral.items(): q[i] = v
            a.set_joint_transform(q, original[1], original[2]); a.update()
            fitted = refine_standing_reach(self.env, target, human_uid=1, hand=0,
                tolerance=.025, allow_spine=False, arm_iterations=80, strict=True)
            end = (list(a.sim_obj.joint_positions), self.mn.Matrix4(a.offset_transform), self.mn.Matrix4(a.base_transformation))
            offsets = [int(a.sim_obj.get_link_joint_pos_offset(i)) for i in a.sim_obj.get_link_ids()
                       if int(a.sim_obj.get_link_num_joint_pos(i)) == 4]
            plan = dict(kind='human', start=original, end=end, quaternion_offsets=offsets,
                endpoint_error_m=float(np.linalg.norm(np.asarray(a.ee_transform(0).translation)-target)),
                target=target, index=0, item=job['key'], phase='lower_to_waist',
                previous_ee=np.asarray(a.ee_transform(0).translation).copy())
        finally:
            if fitted: fitted.restore()
            a.set_joint_transform(*original); a.update()
        plan['previous_ee'] = np.asarray(a.ee_transform(0).translation).copy()
        validate_path(self, plan)
        retime_reach(self, 1, plan)
        if float(self.sim.get_world_time()) != clock or any(np.max(np.abs(np.asarray(self.items[k].transformation)-v))>1e-6 for k,v in objects.items()):
            raise RuntimeError('Paused carry authoring changed time or an item')
        job['low_carry_plan'] = plan
        job['phase'] = 'LOWER_TO_WAIST'
        self.event('low_carry_planned', item=job['key'], target=target.tolist(),
            intervals=plan['steps'], spine_fit=False, object_pose_repair=False)

    def advance_job(self, uid, job):
        from .workspace_transport import apply_reach, held_update
        if uid == 1 and job['type'] == 'transport':
            if job['phase'] == 'PLAN_LOW_CARRY':
                self.plan_low_carry(job)
                return False
            if job['phase'] == 'LOWER_TO_WAIST':
                done = apply_reach(self, 1, job['low_carry_plan'])
                held_update(self, 1, job['key'], job)
                if done:
                    q = list(self.actor(1).sim_obj.joint_positions)
                    job['carry_arm'] = {i:q[i] for i in self.carry_neutral}
                    job['phase'] = 'carry'
                return False
            phase = job['phase']
            result = super().advance_job(uid, job)
            if phase == 'reach_grasp' and job.get('held') and job['phase'] == 'carry':
                job.pop('carry_arm', None)
                job['phase'] = 'PLAN_LOW_CARRY'
            return result
        return super().advance_job(uid, job)

    def current_action(self, uid):
        job = self.jobs.get(uid, {})
        if uid == 1 and job.get('type') == 'work_transition':
            names = {'save_session':'SAVE existing laptop session (3s)',
                     'connect_dock':'CONNECT laptop to arrived dock (4s)',
                     'resume_work':'RESUME seated keyboard work (12s)'}
            return names[job['work_kind']]+' | '+job['phase']
        return super().current_action(uid)

    def make_pose(self, kind, hypothetical=False):
        super().make_pose(kind, hypothetical=hypothetical)
        if kind == 'connect_dock':
            from .workspace_pose import _quaternion_increment
            # Keep the laptop hand steady. Only the dock-side fingers/wrist
            # manipulate the connector area; this is not another typing loop.
            a = list(self.pose.joints)
            b = list(a)
            self.work_motion_links = []
            obj = self.actor(1).sim_obj
            for link in obj.get_link_ids():
                name = obj.get_link_name(link).lower()
                if (name in ('right_wrist','right_index1','right_middle1')
                        and int(obj.get_link_num_joint_pos(link)) == 4):
                    start = int(obj.get_link_joint_pos_offset(link))
                    b[start:start+4] = _quaternion_increment(a[start:start+4], 0, .08).tolist()
                    self.work_motion_links.append(int(link))
            if not self.work_motion_links:
                raise RuntimeError('No actual dock-side hand joints')
            self.work_motion = (a, b)

    def capture_now(self):
        # Carry camera targets current physical head+held object only. Work
        # and travel keep the existing cameras; no clipping is edited away.
        job = self.jobs.get(1, {})
        if not job.get('held'):
            return super().capture_now()
        labels = [dict(key=k,label=k,world_point=list(o.translation))
                  for k,o in {**self.items,**self.context}.items()]
        labels += [dict(key=k,label=k,world_point=[self.centers[k][0],self.tops[k],self.centers[k][2]]) for k in self.desks]
        labels += [dict(key=k,label=k,world_point=list(self.actor(uid).base_pos)) for uid,k in ((0,'robot'),(1,'human'))]
        clock = float(self.sim.get_world_time())
        views = self.capture_views(self.sim,robot=self.actor_packet(0),human=self.actor_packet(1),
            overhead=dict(eye=[-9.3,13.3,-2.0],target=[-9.3,.3,-1.99]),labels=labels,
            human_work_target=list(self.items[job['key']].translation),visualizers=self.visualizers,
            occlusion_test=self.camera_clear,resolutions={'bird':(900,1200),'robot':(400,776),'human':(400,776)})
        self.visualizers = views['visualizers']
        if float(self.sim.get_world_time()) != clock:
            raise RuntimeError('Carry camera capture advanced native time')
        return views

    def after_interval(self, elapsed):
        super().after_interval(elapsed)
        job = self.jobs.get(1, {})
        if job.get('held') and job.get('phase') in ('carry','align_release'):
            a = self.actor(1)
            from .native_family_pose import _link_position, _named_links
            names = _named_links(a)
            hand = self.np.asarray(a.ee_transform(self.HUMAN_CARRY_HAND).translation)
            head = self.np.asarray(_link_position(a, names['head']))
            row = dict(tick=self.tick, item=job['key'], hand=hand.tolist(), head=head.tolist(),
                       hand_above_base_m=float(hand[1]-a.base_pos[1]),
                       hand_below_head_m=float(head[1]-hand[1]))
            self.carry_audits.append(row)
            if not .70 <= row['hand_above_base_m'] <= 1.25 or row['hand_below_head_m'] < .25:
                raise RuntimeError('Carried hand left the declared waist/chest band')

    def close(self, setup_only=False):
        if hasattr(self, 'carry_audits'):
            self.write('actual_carry_heights.json', self.carry_audits)
        return super().close(setup_only=setup_only)
