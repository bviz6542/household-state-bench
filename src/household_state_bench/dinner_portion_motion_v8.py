"""Two actual-wrist ladle scoop/pour cycles into one native serving bowl.

The runner owns approach, EE1 snap/desnap, clock, workflow and visual fills.
This helper changes human joints and asks the actual GM to maintain its fixed
grip. Native drawable frames compensate OBJ recentering; no per-frame tool
teleport, food mutation or fluid/contact simulation is performed here.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import math

from .dinner_cooking_motion import (
    _legacy, _v3, _add, _sub, _mul, _norm, _unit, _matvec,
    _native_transform, alignment_rotation, interpolate_joints, BOWL_CENTER_LOCAL,
)
from .dinner_cooking_motion_v6 import (
    PALM_GRIP_WRIST_LOCAL, _refine_right_wrist, _finger_curl, _matmul, _transpose,
)
from .dinner_stir_motion_v6 import LADLE_IN_WRIST_ROTATION, ladle_grip_geometry, _point
from .dinner_stir_motion_v7 import (
    bind_native_drawable_frame, soup_upper_triangles, immersed_bowl_target,
    bowl_mesh_vertices, bowl_liquid_evidence, _transform_distance,
)
from .dinner_locomotion_v7 import _matrix_snapshot, _matrix_from_snapshot

BASE_KEY_PHASES = (0., .10, .22, .36, .50, .60, .68, .78, .90, 1.)
IK_SUBDIVISIONS = 4
# Densify the same piecewise-linear Cartesian path before solving actual wrist
# IK. Sparse joint-space interpolation does not retain the ladle-centre path,
# especially while the pouring wrist untwists on its way back to the pot.
KEY_PHASES = tuple(BASE_KEY_PHASES[i]+(BASE_KEY_PHASES[i+1]-BASE_KEY_PHASES[i])*part/IK_SUBDIVISIONS
                   for i in range(len(BASE_KEY_PHASES)-1) for part in range(IK_SUBDIVISIONS))+(1.,)
BOWL_OPENING_INNER_RADIUS_M = .092


def qualify_native_probe(samples):
    """Require twelve actual seconds of motion; initial resting dip earns zero."""
    if len(samples)!=122:raise ValueError('Initial observation plus121 actual control samples required')
    if any(not 0<b['native_time_seconds']-a['native_time_seconds']<=.25 for a,b in zip(samples,samples[1:])):
        raise ValueError('Positive bounded actual native clock increments required')
    prefix=samples[1:-120]
    excluded=0
    for sample in prefix:
        if sample['portion_motion_valid']:continue
        elapsed=sample['native_time_seconds']-samples[0]['native_time_seconds']
        rest=(0<elapsed<=.25 and sample['stage']=='dip'and sample['cycle_index']==0
            and sample['geometry_and_grasp_valid']is True and sample['dip_geometric']is True
            and sample['right_hand_delta_m']==0 and sample['motion_sample_dt_seconds']>0)
        if not rest:raise ValueError('Only an actual initial resting dip may precede qualified work')
        excluded+=1
    if excluded>1 or not all(s['portion_motion_valid']is True for s in samples[-120:]):
        raise ValueError('All120 credited samples must contain valid actual portion motion')
    start=samples[-121]['native_time_seconds'];finish=samples[-1]['native_time_seconds']
    if abs(finish-start-12.)>1e-6:raise ValueError('Credited native interval must be exactly twelve seconds')
    return dict(qualified_final_12_seconds=True,qualified_control_samples=120,
        qualified_native_start=start,qualified_native_finish=finish,
        qualified_native_seconds=finish-start,uncredited_initial_rest_samples=excluded,
        initial_rest_credited_seconds=0)


def portion_clock(elapsed, *, cycle_seconds=6., cycles=2):
    if (not math.isfinite(elapsed) or elapsed < -1e-7 or not math.isfinite(cycle_seconds)
            or cycle_seconds < 5. or type(cycles) is not int or cycles != 2):
        raise ValueError('Two bounded six-second-scale cycles and nonnegative time required')
    elapsed=max(0.,elapsed); complete=elapsed>=cycle_seconds*cycles-1e-7
    cycle=min(cycles-1,int(elapsed/cycle_seconds))
    phase=1. if complete else (elapsed-cycle*cycle_seconds)/cycle_seconds
    stage='complete' if complete else 'dip' if phase<.22 else 'lift' if phase<.36 else 'transfer' if phase<.60 else 'pour' if phase<.82 else 'return'
    return dict(cycle_index=cycle, cycle_number=cycle+1, phase=phase,
                stage=stage, complete=complete, duration_seconds=cycle_seconds*cycles)


def _axis_rotation(axis, angle):
    x,y,z=_unit(axis);c,s=math.cos(angle),math.sin(angle);v=1.-c
    return ((x*x*v+c,x*y*v-z*s,x*z*v+y*s),
            (y*x*v+z*s,y*y*v+c,y*z*v-x*s),
            (z*x*v-y*s,z*y*v+x*s,z*z*v+c))


def portion_grip_geometry(bowl_world, actor_right, *, tilt_radians=0., palm_grip=PALM_GRIP_WRIST_LOCAL):
    """Rotate the real ladle about its bowl centre while retaining the palm grip."""
    if not math.isfinite(tilt_radians) or not 0<=tilt_radians<=math.radians(80):
        raise ValueError('A bounded zero-to-80-degree pour tilt is required')
    base=ladle_grip_geometry(bowl_world,actor_right,palm_grip=palm_grip)
    rotation=_matmul(_axis_rotation(actor_right,tilt_radians),base['ladle_rotation'])
    wrist_rotation=_matmul(rotation,_transpose(LADLE_IN_WRIST_ROTATION))
    grip=_sub(_v3(bowl_world),_matvec(rotation,BOWL_CENTER_LOCAL))
    return dict(bowl=_v3(bowl_world),right=_sub(grip,_matvec(wrist_rotation,_v3(palm_grip))),
                wrist_rotation=wrist_rotation,grip=grip,ladle_rotation=rotation,
                tilt_radians=tilt_radians)


def portion_key_targets(dip_world, opening_world):
    """Same ten Cartesian knots, with 37 IK samples; repeat one cycle twice."""
    dip,opening=_v3(dip_world),_v3(opening_world)
    high=max(dip[1]+.185,opening[1]+.16)
    lifted=(dip[0],high,dip[2]); middle=((dip[0]+opening[0])*.5,high,(dip[2]+opening[2])*.5)
    hover=(opening[0],opening[1]+.11,opening[2]);pour=(opening[0],opening[1]+.065,opening[2])
    base=tuple(dict(phase=phase,bowl_world=point,tilt_radians=math.radians(tilt))
        for phase,point,tilt in zip(BASE_KEY_PHASES,
            (dip,_add(dip,(.008,0.,0.)),dip,lifted,middle,hover,pour,pour,middle,dip),
            (0.,0.,0.,0.,0.,25.,60.,70.,0.,0.)))
    dense=[]
    for i in range(len(base)-1):
        for part in range(IK_SUBDIVISIONS):
            alpha=part/IK_SUBDIVISIONS
            dense.append(dict(phase=KEY_PHASES[len(dense)],
                bowl_world=_lerp(base[i]['bowl_world'],base[i+1]['bowl_world'],alpha),
                tilt_radians=base[i]['tilt_radians']*(1-alpha)+base[i+1]['tilt_radians']*alpha))
    return tuple(dense)+(dict(base[-1]),)


def _segment(phase,phases=KEY_PHASES):
    phase=max(0.,min(1.,float(phase)))
    for index in range(len(phases)-1):
        if phase<=phases[index+1]:
            return index,(phase-phases[index])/(phases[index+1]-phases[index])
    return len(phases)-2,1.


def _lerp(a,b,alpha):return tuple(x*(1.-alpha)+y*alpha for x,y in zip(a,b))


def opening_pour_evidence(center, ladle_up, opening, *, inner_radius=BOWL_OPENING_INNER_RADIUS_M):
    center,up,opening=_v3(center),_unit(ladle_up),_v3(opening)
    radial=math.hypot(center[0]-opening[0],center[2]-opening[2]);height=center[1]-opening[1]
    tilt=math.acos(max(-1.,min(1.,up[1])))
    return dict(pour_center_radial_error_m=radial,pour_center_height_above_opening_m=height,
        ladle_bowl_tilt_radians=tilt,
        pour_geometric=bool(radial<=inner_radius-.040 and .025<=height<=.145 and math.radians(40)<=tilt<=math.radians(100)))


@dataclass
class PortionCrossings:
    """Counts actual valid observations once per cycle; audit never increments."""
    scooped: set=field(default_factory=set)
    poured: set=field(default_factory=set)
    events: list=field(default_factory=list)
    def observe(self,cycle,stage,*,valid,dip_geometric,pour_geometric,native_time):
        if type(cycle)is not int or cycle not in (0,1):raise ValueError('Unknown portion cycle')
        if not valid:return
        if stage=='dip' and dip_geometric and cycle not in self.scooped:
            self.scooped.add(cycle);self.events.append(dict(kind='scoop',cycle=cycle,native_time_seconds=native_time))
        if stage=='pour' and pour_geometric and cycle in self.scooped and cycle not in self.poured:
            self.poured.add(cycle);self.events.append(dict(kind='pour',cycle=cycle,native_time_seconds=native_time))


def _native_bowl_opening(bowl, mesh_to_body):
    """Simple upright concave bowl: actual visual bounds top is opening proxy."""
    points=[]
    for node in bowl.visual_scene_nodes:
        transform=node.absolute_transformation
        transform=transform()if callable(transform)else transform
        box=node.cumulative_bb
        points.extend(_point(transform,(x,y,z))for x in(box.min[0],box.max[0])
                      for y in(box.min[1],box.max[1])for z in(box.min[2],box.max[2]))
    if not points:raise RuntimeError('Serving bowl native drawable bounds unavailable')
    low=tuple(min(p[i]for p in points)for i in range(3));high=tuple(max(p[i]for p in points)for i in range(3))
    radius=min(high[0]-low[0],high[2]-low[2])*.5
    world=bowl.transformation@mesh_to_body
    up=_sub(_point(world,(0.,1.,0.)),_point(world,(0.,0.,0.)))
    if up[1]<.999 or not .09<=radius<=.12 or not .065<=high[1]-low[1]<=.09:
        raise RuntimeError('Expected the upright v8 handle-free native serving bowl geometry')
    return ((low[0]+high[0])*.5,high[1],(low[2]+high[2])*.5),dict(
        source='native_visual_cumulative_bounds_top_opening_proxy_for_simple_handle_free_bowl',
        actual_world_bounds=[list(low),list(high)],outer_radius_m=radius,
        authored_inner_opening_radius_m=BOWL_OPENING_INNER_RADIUS_M,
        authored_model_opening_y_m=.078,native_body_COM_used_as_opening=False)


@dataclass
class LadlePortionPose:
    env: object=field(repr=False)
    pose: object=field(repr=False)
    pot: object=field(repr=False)
    ladle: object=field(repr=False)
    bowl: object=field(repr=False)
    soup: object=field(repr=False)
    grasp_manager: object=field(repr=False)
    keyframes: tuple=field(repr=False)
    targets: tuple=field(repr=False)
    spherical_starts: tuple
    left_target: tuple
    actor_right: tuple
    start_time: float
    keep_transform: object=field(repr=False)
    ladle_frame: object=field(repr=False)
    soup_frame: object=field(repr=False)
    bowl_frame: object=field(repr=False)
    triangles: tuple=field(repr=False)
    opening_world: tuple
    frame_receipts: dict=field(repr=False)
    fixed_base: tuple=field(repr=False)
    fixed_offset: tuple=field(repr=False)
    finger_channels: tuple=field(default=(),repr=False)
    ik_receipts: tuple=field(default=(),repr=False)
    cycle_seconds: float=6.
    cycles: int=2
    palm_grip_local: tuple=PALM_GRIP_WRIST_LOCAL
    key_phases: tuple=KEY_PHASES
    crossings: object=field(default_factory=PortionCrossings,init=False,repr=False)
    _sample: dict=field(default_factory=dict,init=False,repr=False)
    _last_time: object=field(default=None,init=False,repr=False)
    _last_hand: object=field(default=None,init=False,repr=False)
    _recent: list=field(default_factory=list,init=False,repr=False)
    _kinematic_keep_adapter: bool=field(default=False,init=False,repr=False)

    def apply(self,native_time_seconds=None):
        import magnum as mn
        legacy=_legacy();sim=legacy._sim(self.env)
        now=float(sim.get_world_time()if native_time_seconds is None else native_time_seconds)
        if (not math.isfinite(now)or now<self.start_time-1e-7
                or(self._last_time is not None and(now<self._last_time-1e-7 or now-self._last_time>.25+1e-7))):
            raise RuntimeError('Portion motion requires consecutive monotone native samples <=0.25 seconds')
        gm=self.grasp_manager
        if int(gm.ee_index)!=1 or not gm.is_grasped or gm.snap_idx!=self.ladle.object_id:
            raise RuntimeError('Portion motion requires the actual right EE1 ladle grasp')
        clock=portion_clock(now-self.start_time,cycle_seconds=self.cycle_seconds,cycles=self.cycles)
        index,alpha=_segment(clock['phase'],self.key_phases)
        self.pose.joints=interpolate_joints(self.keyframes[index],self.keyframes[index+1],alpha,self.spherical_starts)
        self.pose.base=_matrix_from_snapshot(mn,self.fixed_base);self.pose.offset=_matrix_from_snapshot(mn,self.fixed_offset)
        self.pose.apply()
        if getattr(gm,'_kinematic_mode',False)is True:
            if not hasattr(gm,'_keep_T'):raise RuntimeError('Unknown native kinematic keep-transform layout')
            gm._keep_T=self.keep_transform;self._kinematic_keep_adapter=True
        gm.update_object_to_grasp()
        hand=_v3(legacy._measure_hands(self.pose.human)[1]);dt=0. if self._last_time is None else now-self._last_time
        if self._last_time is not None and abs(dt)<1e-7:
            delta=self._sample.get('right_hand_delta_m',0.);dt=self._sample.get('motion_sample_dt_seconds',0.)
        else:
            self._recent=[(t,p)for t,p in self._recent if 0<=now-t<=.5]
            delta=max([0. if self._last_hand is None else _norm(_sub(hand,self._last_hand))]
                      +[_norm(_sub(hand,p))for _,p in self._recent])
            self._recent.append((now,hand));self._last_time,self._last_hand=now,hand
        target_bowl=_lerp(self.targets[index]['bowl_world'],self.targets[index+1]['bowl_world'],alpha)
        target_right=_lerp(self.targets[index]['right'],self.targets[index+1]['right'],alpha)
        self._sample=dict(mode='native_right_wrist_ladle_portion_v8',native_time_seconds=now,
            **clock,target_hand_world=[list(self.left_target),list(target_right)],
            bowl_target_world=list(target_bowl),right_hand_delta_m=delta,motion_sample_dt_seconds=dt,
            keyframe_count=len(self.keyframes),static_pose=False)
        evidence=self.audit()
        # A real initial dip can count at t=0, but motion_valid still requires
        # positive measured time/motion. A stage timer alone never counts work.
        self.crossings.observe(clock['cycle_index'],clock['stage'],valid=evidence['geometry_and_grasp_valid'],
            dip_geometric=evidence['dip_geometric'],pour_geometric=evidence['pour_geometric'],native_time=now)
        return self

    def audit(self):
        result=deepcopy(self._sample)
        if not result:return result
        legacy=_legacy();sim=legacy._sim(self.env);human=self.pose.human;gm=self.grasp_manager
        hands=tuple(_v3(p)for p in legacy._measure_hands(human));mesh=self.ladle.transformation@self.ladle_frame
        center=_point(mesh,BOWL_CENTER_LOCAL);grip=_point(mesh,(0.,0.,0.));palm=_point(human.ee_transform(1),self.palm_grip_local)
        soup_world=self.soup.transformation@self.soup_frame;inverse=soup_world.inverted()
        actual_points=[_point(mesh,p)for p in bowl_mesh_vertices()]
        liquid=bowl_liquid_evidence([_point(inverse,p)for p in actual_points],_point(inverse,center),self.triangles)
        pot_inverse=self.pot.transformation.inverted();pot_points=[_point(pot_inverse,p)for p in actual_points]
        pot_radial=max(math.hypot(p[0],p[2])for p in pot_points)
        pot_low,pot_high=min(p[1]for p in pot_points),max(p[1]for p in pot_points)
        inside_pot=bool(pot_radial<=.135 and pot_low>=-.106 and pot_high<=.122)
        up=_sub(_point(mesh,(0.,1.,0.)),_point(mesh,(0.,0.,0.)))
        opening,opening_receipt=_native_bowl_opening(self.bowl,self.bowl_frame)
        pouring=opening_pour_evidence(center,up,opening)
        hand_errors=[_norm(_sub(hands[i],result['target_hand_world'][i]))for i in(0,1)]
        center_error=_norm(_sub(center,result['bowl_target_world']));grip_error=_norm(_sub(grip,palm))
        fresh=abs(float(sim.get_world_time())-result['native_time_seconds'])<.01
        actual_keep=getattr(gm,'_keep_T',None);keep_error=None if actual_keep is None else _transform_distance(actual_keep,self.keep_transform)
        keep_matches=keep_error is not None and keep_error<1e-5
        frames_match=True
        for obj,bound in((self.ladle,self.ladle_frame),(self.soup,self.soup_frame),(self.bowl,self.bowl_frame)):
            live,_=bind_native_drawable_frame(obj);frames_match=frames_match and _transform_distance(live,bound)<1e-5
        actual_base=_matrix_snapshot(human.base_transformation)
        base_error=max(abs(actual_base[c][r]-self.fixed_base[c][r])for c in range(4)for r in range(4))
        opening_error=_norm(_sub(opening,self.opening_world))
        human_position=_v3(human.base_pos)
        pot_center=_point(self.pot.transformation,(0.,0.,0.));soup_center=_point(soup_world,(0.,0.,0.))
        station_distances={name:math.hypot(human_position[0]-point[0],human_position[2]-point[2])
            for name,point in(('pot',pot_center),('soup',soup_center),('serving_bowl',opening))}
        at_station=bool(all(distance<=1.5 for distance in station_distances.values()))
        grasped=bool(int(gm.ee_index)==1 and gm.is_grasped and gm.snap_idx==self.ladle.object_id)
        geometry_valid=bool(fresh and keep_matches and frames_match and base_error<.002 and opening_error<.002
            and at_station and grasped and grip_error<.025 and center_error<.075 and max(hand_errors)<.08)
        moving=bool(result['right_hand_delta_m']>1e-5 and 0<result['motion_sample_dt_seconds']<=.25+1e-7)
        result.update(liquid);result.update(pouring)
        result.update(scoop_count=len(self.crossings.scooped),pour_count=len(self.crossings.poured),
            native_dip_count=len(self.crossings.scooped),native_pour_count=len(self.crossings.poured),
            crossing_events=deepcopy(self.crossings.events),cycle_scoop_observed=result['cycle_index']in self.crossings.scooped,
            cycle_pour_observed=result['cycle_index']in self.crossings.poured,
            actual_hand_world=[list(p)for p in hands],hand_target_distances_m=hand_errors,
            ladle_bowl_world=list(center),bowl_center_target_error_m=center_error,
            right_hand_grip_distance_m=grip_error,ladle_grasped=grasped,human_ee_index=int(gm.ee_index),
            ladle_native_id=int(self.ladle.object_id),grasped_native_id=gm.snap_idx,
            serving_bowl_native_id=int(self.bowl.object_id),serving_bowl_opening_world=list(opening),
            serving_bowl_opening_measurement=opening_receipt,serving_bowl_opening_drift_m=opening_error,
            human_base_position=list(human_position),human_at_station=at_station,
            human_to_pot_horizontal_m=station_distances['pot'],human_to_soup_horizontal_m=station_distances['soup'],
            human_to_serving_bowl_horizontal_m=station_distances['serving_bowl'],station_distance_limit_m=1.5,
            dip_geometric=liquid['liquid_contact_valid'] and inside_pot,bowl_inside_pot=inside_pot,
            bowl_pot_radial_extent_m=pot_radial,bowl_pot_local_height_range_m=[pot_low,pot_high],
            native_clock_matches_sample=fresh,
            actual_keep_transform_matches=keep_matches,keep_transform_probe_error_m=keep_error,
            actual_drawable_frames_match_binding=frames_match,drawable_frame_bindings=deepcopy(self.frame_receipts),
            fixed_human_root_max_matrix_error=base_error,geometry_and_grasp_valid=geometry_valid,
            portion_motion_valid=geometry_valid and moving,
            finger_channels=deepcopy(list(self.finger_channels)),finger_pose_authored=bool(self.finger_channels),
            kinematic_keep_transform_adapter=self._kinematic_keep_adapter,visual_only=True,
            food_fill_modified_by_helper=False,fluid_simulated=False,physical_contact_simulated=False)
        return result

    def restore(self):
        """Caller desnaps the ladle first, then restores/parks its own objects."""
        self.pose.restore()


def plan_legacy_portion_facing(env,pot,bowl,*,soup_object,human_uid=1):
    """Plan the original second facing target; restore every temporary SDK pose."""
    legacy=_legacy();sim=legacy._sim(env);human=legacy._human(sim,human_uid)
    clock=float(sim.get_world_time());root=_matrix_snapshot(human.base_transformation)
    native_root=_matrix_snapshot(human.sim_obj.transformation)
    offset=_matrix_snapshot(human.offset_transform);joints=tuple(float(v)for v in human.sim_obj.joint_positions)
    managers=tuple(sim.agents_mgr[human_uid].grasp_mgrs)
    grasp_before=tuple((bool(g.is_grasped),g.snap_idx,int(g.ee_index))for g in managers)
    pot,bowl,soup=(legacy._object(env,obj)for obj in(pot,bowl,soup_object))
    objects=(pot,bowl,soup);identities=tuple(int(obj.object_id)for obj in objects)
    transforms=tuple(_matrix_snapshot(obj.transformation)for obj in objects)
    soup_frame,soup_receipt=bind_native_drawable_frame(soup);bowl_frame,bowl_receipt=bind_native_drawable_frame(bowl)
    opening,opening_receipt=_native_bowl_opening(bowl,bowl_frame)
    triangles=soup_upper_triangles();dip=_point(soup.transformation@soup_frame,immersed_bowl_target(0.,triangles))
    center=_mul(_add(dip,opening),.5);provisional=None;root_roundtrip=None
    try:
        provisional=legacy.set_human_work_pose(env,center,human_uid=human_uid,face_target=True,allow_manual_fallback=False)
        right=_v3(legacy._right_axis(human))
    finally:
        if provisional is not None:
            provisional.restore()
            # The SDK derived-base setter multiplies offset transforms again.
            # Restore the original actual articulated-object matrix instead of
            # accepting that paused planning left a different world root.
            from .dinner_human_transport_motion_v9 import _root_roundtrip_receipt
            root_roundtrip=_root_roundtrip_receipt(_matrix_snapshot(human.base_transformation),root,
                'legacy_portion_provisional_restore_before_exact_native_root')
            paused_offset=_matrix_snapshot(human.offset_transform)
            paused_joints=tuple(float(v)for v in human.sim_obj.joint_positions)
            paused_errors=[abs(a-b)for ac,bc in zip(offset,paused_offset)for a,b in zip(ac,bc)]
            paused_errors.extend([abs(a-b)for a,b in zip(joints,paused_joints)])
            paused_errors.extend(abs(a-b)for before,obj in zip(transforms,objects)
                for ac,bc in zip(before,_matrix_snapshot(obj.transformation))for a,b in zip(ac,bc))
            paused_clock=float(sim.get_world_time())-clock
            if (not root_roundtrip['within_existing_root_envelope'] or len(joints)!=len(paused_joints)
                    or not all(math.isfinite(v)and v<=1e-6 for v in paused_errors)
                    or not math.isfinite(paused_clock)or abs(paused_clock)>1e-7
                    or identities!=tuple(int(obj.object_id)for obj in objects)
                    or tuple((bool(g.is_grasped),g.snap_idx,int(g.ee_index))for g in managers)!=grasp_before):
                raise RuntimeError('Legacy portion facing plan did not restore native root/pose/objects/clock/grasp: '+str(root_roundtrip))
            import magnum as mn
            human.sim_obj.transformation=_matrix_from_snapshot(mn,native_root)
            human.update()
    root_after=_matrix_snapshot(human.base_transformation);offset_after=_matrix_snapshot(human.offset_transform)
    root_error=max(abs(a-b)for ac,bc in zip(root,root_after)for a,b in zip(ac,bc))
    native_root_after=_matrix_snapshot(human.sim_obj.transformation)
    native_root_error=max(abs(a-b)for ac,bc in zip(native_root,native_root_after)for a,b in zip(ac,bc))
    offset_error=max(abs(a-b)for ac,bc in zip(offset,offset_after)for a,b in zip(ac,bc))
    joint_after=tuple(float(v)for v in human.sim_obj.joint_positions)
    joint_error=float('inf')if len(joints)!=len(joint_after)else max([abs(a-b)for a,b in zip(joints,joint_after)]+[0.])
    clock_delta=float(sim.get_world_time())-clock
    object_error=max(abs(a-b)for before,obj in zip(transforms,objects)for ac,bc in zip(before,_matrix_snapshot(obj.transformation))for a,b in zip(ac,bc))
    grasp_after=tuple((bool(g.is_grasped),g.snap_idx,int(g.ee_index))for g in managers)
    restored_finite=all(math.isfinite(v)for matrix in(root_after,native_root_after,offset_after)
        for column in matrix for v in column)and all(math.isfinite(v)for v in joint_after)
    restored_finite=restored_finite and all(math.isfinite(v)for obj in objects
        for column in _matrix_snapshot(obj.transformation)for v in column)
    if (not restored_finite or not all(math.isfinite(v)and v<=1e-6 for v in
            (root_error,native_root_error,offset_error,joint_error,object_error))
            or not math.isfinite(clock_delta)or abs(clock_delta)>1e-7
            or identities!=tuple(int(obj.object_id)for obj in objects)or grasp_after!=grasp_before):
        raise RuntimeError('Legacy portion facing plan did not restore native root/pose/objects/clock/grasp: '+str(
            dict(root_error=root_error,native_root_error=native_root_error,offset_error=offset_error,joint_error=joint_error,object_error=object_error,clock_delta=clock_delta)))
    left=_add(_add(center,_mul(right,-.18)),(0.,.055,0.))
    initial=portion_grip_geometry(dip,right);reach_center=_mul(_add(left,initial['right']),.5)
    return dict(reach_facing_target_world=list(reach_center),target_world=list(reach_center),reach_center_world=list(reach_center),center_world=list(center),
        actor_right_world=list(right),dip_world=list(dip),opening_world=list(opening),left_target_world=list(left),
        initial_right_wrist_target_world=list(initial['right']),
        receipt=dict(scope='paused_original_SDK_facing_plan_not_timed_work_or_IK_trajectory',
            native_time_seconds=clock,native_clock_delta_seconds=clock_delta,root_restoration_max_matrix_error=root_error,
            original_native_root_columns=[list(c)for c in native_root],native_root_restoration_max_matrix_error=native_root_error,
            derived_root_before_exact_native_restore=root_roundtrip,exact_native_root_restored=True,
            offset_restoration_error=offset_error,joint_restoration_error=joint_error,object_restoration_error=object_error,
            original_root_columns=[list(c)for c in root],temporary_pose_restored=True,grasp_state_unchanged=True,
            caller_must_bounded_face_target=True,legacy37_keyframe_IK_called=False,physics_steps=0,
            native_ids=list(identities),soup_binding=soup_receipt,bowl_binding=bowl_receipt,opening_binding=opening_receipt))


def set_ladle_portion_pose(env,pot,ladle,bowl,native_time_seconds,grasp_manager,*,soup_object,
                          human_uid=1,cycle_seconds=6.,cycles=2,face_target=True):
    """One bowl, two scoops. Snap empty right EE1 with returned keep_transform."""
    import magnum as mn
    legacy=_legacy();sim=legacy._sim(env);human=legacy._human(sim,human_uid)
    if isinstance(bowl,(list,tuple)):raise ValueError('One actual serving bowl per portion work is required')
    now=float(native_time_seconds);portion_clock(0.,cycle_seconds=cycle_seconds,cycles=cycles)
    if not math.isfinite(now)or now<0 or abs(float(sim.get_world_time())-now)>.01:raise ValueError('Actual current native time required')
    if int(grasp_manager.ee_index)!=1 or grasp_manager.is_grasped:raise RuntimeError('Prepare portion with empty right EE1 manager')
    pot,ladle,bowl,soup=(legacy._object(env,obj)for obj in(pot,ladle,bowl,soup_object))
    ladle_frame,ladle_receipt=bind_native_drawable_frame(ladle)
    soup_frame,soup_receipt=bind_native_drawable_frame(soup)
    bowl_frame,bowl_receipt=bind_native_drawable_frame(bowl)
    opening,opening_receipt=_native_bowl_opening(bowl,bowl_frame)
    triangles=soup_upper_triangles();soup_world=soup.transformation@soup_frame
    dip=_point(soup_world,immersed_bowl_target(0.,triangles))
    targets=portion_key_targets(dip,opening)
    center=_mul(_add(dip,opening),.5)
    provisional=legacy.set_human_work_pose(env,center,human_uid=human_uid,face_target=face_target,allow_manual_fallback=False)
    right=_v3(legacy._right_axis(human));provisional.restore()
    left=_add(_add(center,_mul(right,-.18)),(0.,.055,0.))
    initial=portion_grip_geometry(dip,right);first=None
    # As in the validated v7 stir helper, orient the shared reach around the
    # actual two hand targets, not the soup/serving-opening midpoint. This only
    # chooses the reach-facing yaw; the caller must first approach the station.
    reach_center=_mul(_add(left,initial['right']),.5)
    initial_base_position=_v3(human.base_pos)
    try:
        first=legacy._merge_pose(env,reach_center,[left,initial['right']],human_uid=human_uid,face_target=face_target,correction_rounds=4)
        fixed_base=_matrix_snapshot(first.base);fixed_offset=_matrix_snapshot(first.offset)
        frames=[];receipts=[];geometries=[];fingers=[]
        for key_index,target in enumerate(targets):
            geometry=portion_grip_geometry(target['bowl_world'],right,tilt_radians=target['tilt_radians'])
            first.base=_matrix_from_snapshot(mn,fixed_base);first.offset=_matrix_from_snapshot(mn,fixed_offset);first.apply()
            receipt=_refine_right_wrist(first,geometry['right'],geometry['wrist_rotation'],first.details['chain_info'])
            receipt.update(keyframe_index=key_index,keyframe_phase=target['phase'],
                target_right_wrist_world=list(geometry['right']),target_left_wrist_world=list(left),
                target_ladle_bowl_world=list(target['bowl_world']),target_tilt_radians=target['tilt_radians'],
                actual_hand_world=[list(_v3(p))for p in legacy._measure_hands(human)],
                actual_human_base_position=list(_v3(human.base_pos)),
                initial_human_base_position=list(initial_base_position),reach_facing_target_world=list(reach_center),
                fixed_base_columns=[list(column)for column in fixed_base],
                root_policy='CALLER_APPROACHED_CURRENT_NATIVE_POSITION_WITH_FIXED_REACH_FACING_NO_TRANSLATION')
            values,fingers=_finger_curl(first.joints,human.sim_obj,legacy._quaternion_increment)
            if receipt['final_position_error_m']>.060:
                raise RuntimeError('Native portion keyframe wrist target exceeds60mm: '+str(receipt))
            frames.append(tuple(float(v)for v in values));receipts.append(receipt)
            geometries.append(dict(target,right=geometry['right']))
        starts=tuple(int(human.sim_obj.get_link_joint_pos_offset(link))for link in human.sim_obj.get_link_ids()
            if int(human.sim_obj.get_link_num_joint_pos(link))==4)
        first.joints=list(frames[0]);first.base=_matrix_from_snapshot(mn,fixed_base);first.offset=_matrix_from_snapshot(mn,fixed_offset);first.apply()
        keep=_native_transform(LADLE_IN_WRIST_ROTATION,PALM_GRIP_WRIST_LOCAL)@ladle_frame.inverted()
        if abs(float(sim.get_world_time())-now)>1e-7:raise RuntimeError('Portion IK construction advanced native time')
        return LadlePortionPose(env,first,pot,ladle,bowl,soup,grasp_manager,tuple(frames),tuple(geometries),starts,
            left,right,now,keep,ladle_frame,soup_frame,bowl_frame,triangles,opening,
            dict(ladle=ladle_receipt,soup=soup_receipt,bowl=bowl_receipt,opening=opening_receipt,
                 preparation=dict(initial_human_base_position=list(initial_base_position),
                     reach_facing_target_world=list(reach_center),left_target_world=list(left),
                     initial_right_wrist_target_world=list(initial['right']),
                     root_position_owned_by_caller=True)),fixed_base,fixed_offset,
            tuple(fingers),tuple(receipts),cycle_seconds,cycles)
    except BaseException:
        if first is not None:first.restore()
        raise
