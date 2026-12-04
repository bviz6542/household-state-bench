"""V2 care paths and explicit native bridges; importing creates no simulator.

The pure samplers are desired paths, not native evidence.  Native execution is
an opt-in generator driven one measured control interval at a time by the task
owner.  No function commits the household workflow or calls a model.
"""
from copy import deepcopy
from dataclasses import dataclass
import math

VERSION = 'hygiene_evening_care_motion_v2'
WORK_PHASES = {
    'WashFace': ('cleanser_dispense', 'face_wash_bent'),
    'ShampooHair': ('shampoo_dispense', 'scalp_wash_bent', 'hair_rinse_bent'),
    'BrushTeeth': ('toothpaste_dispense', 'brush_strokes', 'rinse'),
    'TowelDry': ('towel_face_dry', 'towel_hair_dry'),
    'Moisturize': ('moisturizer_dispense', 'lotion_rub'),
    'BlowDryHair': ('hair_dry_sweep',),
    'ChangeClothes': ('change_clothes',),
    'Sleep': ('sleep',),
}
LEGACY_PHASES = {'cleanser_dispense', 'toothpaste_dispense', 'brush_strokes',
                 'rinse', 'moisturizer_dispense', 'lotion_rub'}
BENT_PHASES = {'face_wash_bent', 'scalp_wash_bent', 'hair_rinse_bent'}
NEW_CARE_PHASES = BENT_PHASES | {'shampoo_dispense', 'towel_face_dry',
                                'towel_hair_dry', 'hair_dry_sweep'}
CARE_PHASES = NEW_CARE_PHASES | LEGACY_PHASES
HELD_TOOLS = {'towel_face_dry': 'face_towel', 'towel_hair_dry': 'face_towel',
              'hair_dry_sweep': 'hairdryer', 'change_clothes': 'night_clothes_bundle',
              'toothpaste_dispense':'toothpaste','brush_strokes':'toothbrush','rinse':'rinse_cup',
              'shampoo_dispense':'shampoo'}
GARMENT_PARTS = ('torso', 'left_upper_arm', 'right_upper_arm', 'left_thigh',
                 'right_thigh', 'left_shin', 'right_shin')


class UnsupportedMotion(RuntimeError):
    """A required native binding/representation is absent; never timer success."""


def xyz(value, name='point'):
    result = tuple(float(x) for x in value)
    if len(result) != 3 or not all(math.isfinite(x) for x in result):
        raise ValueError(name+' requires three finite values')
    return result


def add(*vectors):
    return tuple(sum(v[i] for v in vectors) for i in range(3))


def scale(v, s):
    return tuple(float(s)*x for x in v)


def norm(v):
    return math.sqrt(sum(x*x for x in v))


def unit(v):
    v = xyz(v); length = norm(v)
    if length < 1e-8: raise ValueError('A nonzero direction is required')
    return scale(v, 1/length)


def lerp(a, b, t):
    return add(scale(a, 1-t), scale(b, t))


@dataclass(frozen=True)
class CareContext:
    """Actual head plus declared station targets; no private future/task flags."""
    head_world: tuple
    forward_world: tuple
    basin_world: tuple
    pump_tip_world: tuple = None
    tool_axis_length_m: float = None

    def __post_init__(self):
        for key in ('head_world', 'forward_world', 'basin_world'):
            object.__setattr__(self, key, xyz(getattr(self, key), key))
        f = self.forward_world
        if abs(f[1]) > 1e-6: raise ValueError('Declared level forward direction required')
        object.__setattr__(self, 'forward_world', unit(f))
        if self.pump_tip_world is not None:
            object.__setattr__(self, 'pump_tip_world', xyz(self.pump_tip_world))
        if self.tool_axis_length_m is not None and not (
                math.isfinite(self.tool_axis_length_m) and .01 <= self.tool_axis_length_m <= .30):
            raise ValueError('Actual bound nozzle-axis marker length required')

    @property
    def right(self):
        f = self.forward_world
        return (-f[2], 0., f[0])


def care_target(phase, fraction, context):
    """One desired sample.  Hairdryer tail->tip points toward the head.

    Basin and head paths are metric world coordinates.  No human root or object
    is moved by this sampler.  The caller must refresh head_world after bending.
    """
    u = float(fraction)
    if not math.isfinite(u) or not 0 <= u <= 1: raise ValueError('Fraction must be in[0,1]')
    if phase not in CARE_PHASES: raise ValueError('Unknown V2 care phase')
    h, f, r = context.head_world, context.forward_world, context.right
    wave = math.sin(6*math.pi*u)
    if phase=='shampoo_dispense':
        if context.pump_tip_world is None or context.tool_axis_length_m is None:
            raise ValueError('Declared free-palm target and bound shampoo axis length required')
        palm=context.pump_tip_world;tip=add(palm,(0,.025+.008*wave,0))
        return dict(mode='tool_axis_with_free_hand',points=[tip,add(tip,(0,context.tool_axis_length_m,0)),palm])
    if phase in ('cleanser_dispense','moisturizer_dispense','toothpaste_dispense'):
        if context.pump_tip_world is None: raise ValueError('Actual supported dispensing target required')
        mode='tool_tip' if phase=='toothpaste_dispense' else 'hands'
        return dict(mode=mode, points=[add(context.pump_tip_world,(0,.015+.008*wave,0))])
    if phase=='brush_strokes':
        return dict(mode='tool_tip',points=[add(h,scale(f,.10),scale(r,.018*wave),(0,-.065,0))])
    if phase=='rinse':
        return dict(mode='tool_tip',points=[add(h,scale(f,.135),(0,-.095+.02*wave,0))])
    if phase=='lotion_rub':
        center=add(h,scale(f,.10),(0,-.025,0))
        return dict(mode='hands',points=[add(center,scale(r,-.06),(0,.025*wave,0)),add(center,scale(r,.06),(0,-.025*wave,0))])
    if phase == 'face_wash_bent':
        # Each cycle visibly travels basin -> face -> basin, rather than only
        # waving hands at an upright face.  Both hands have distinct targets.
        t = .5-.5*math.cos(6*math.pi*u)
        low = add(context.basin_world,(0,.06,0))
        face = add(h,scale(f,.09),(0,-.04,0))
        center = lerp(low,face,t)
        return dict(mode='hands', points=[add(center,scale(r,-.045)),add(center,scale(r,.045))])
    if phase in ('scalp_wash_bent','hair_rinse_bent'):
        center = add(h,(0,.085,0),scale(f,-.015))
        if phase == 'hair_rinse_bent':
            center = lerp(add(context.basin_world,(0,.07,0)),center,.5-.5*math.cos(6*math.pi*u))
        return dict(mode='hands',points=[add(center,scale(r,-.065),scale(f,.025*wave)),
                                         add(center,scale(r,.065),scale(f,-.025*wave))])
    if phase == 'towel_face_dry':
        return dict(mode='tool_tip',points=[add(h,scale(f,.12),scale(r,.045*wave),(0,-.04+.025*math.sin(2*math.pi*u),0))])
    if phase == 'towel_hair_dry':
        return dict(mode='tool_tip',points=[add(h,scale(r,.065*wave),(0,.10+.025*math.cos(2*math.pi*u),0))])
    if context.tool_axis_length_m is None: raise ValueError('Bound dryer tip/tail length required')
    angle = .8*math.sin(4*math.pi*u)
    outward = unit(add(scale(f,math.cos(angle)),scale(r,math.sin(angle)),(0,.18,0)))
    tip = add(h,scale(outward,.27))
    z=scale(outward,-1);up=(0.,1.,0.);y=unit(add(up,scale(z,-sum(a*b for a,b in zip(up,z)))))
    # The authored dryer is Y-up/+Z air: tip[0,.150,.160],
    # grip[0,.062,-.040].  This third real marker keeps the handle below the
    # nozzle rather than leaving free roll around its air axis.
    grip=add(tip,scale(y,-.088),scale(z,-.200))
    return dict(mode='tool_rigid',points=[tip,add(tip,scale(outward,context.tool_axis_length_m)),grip])


def phase_samples(phase, context, count):
    if type(count) is not int or count < 3: raise ValueError('At least three explicit path samples required')
    return [care_target(phase,i/(count-1),context) for i in range(count)]


def bend_targets(standing_head, upper_torso, forward, basin, *, head_drop_m=.22,
                 head_advance_m=.12, torso_drop_m=.06, torso_advance_m=.05):
    """A single declared candidate, never an IK/layout/height search.

    These candidate values need native reach, basin clearance and visual review.
    Callers freeze the resulting points before an attempt; no success is implied.
    """
    h,t,b = xyz(standing_head),xyz(upper_torso),xyz(basin)
    f = unit((xyz(forward)[0],0.,xyz(forward)[2]))
    values=(head_drop_m,head_advance_m,torso_drop_m,torso_advance_m)
    if not all(math.isfinite(x) and x>0 for x in values): raise ValueError('Positive declared bend offsets required')
    head = add(h,scale(f,head_advance_m),(0,-head_drop_m,0))
    torso = add(t,scale(f,torso_advance_m),(0,-torso_drop_m,0))
    if head[1] < b[1]+.12: raise ValueError('Declared head target intersects basin clearance')
    return dict(head_world=head,upper_torso_world=torso,look_proxy_target_world=b,
                desired_head_drop_m=head_drop_m,desired_torso_drop_m=torso_drop_m,
                native_validated=False,rendered_gaze_validated=False)


def _head_markers(world):
    from .native_family_pose import _named_links,_link_position
    human=world.actor(1); names=_named_links(human)
    needed=('head','left_eye_smplhf','right_eye_smplhf','spine3')
    if any(k not in names for k in needed): raise UnsupportedMotion('Actual head/eyes/spine3 markers unavailable')
    p={k:_link_position(human,names[k]) for k in needed}
    return p['head'],(p['left_eye_smplhf']+p['right_eye_smplhf'])/2,p['spine3']


def _bend_groups(human):
    from .native_family_pose import _named_links,_joint_groups
    names=_named_links(human); needed=('spine1','spine2','spine3')
    if any(k not in names for k in needed): raise UnsupportedMotion('Pinned three-spine chain required')
    links=[names[k] for k in needed]+[names[k] for k in ('neck','head') if k in names]
    return _joint_groups(human,links)


def enter_basin_bend(driver, targets):
    """Bend from the actual floor-anchored standing posture, without resetting it."""
    from .hygiene_gestures import GesturePose
    from .native_family_pose import _solve_fk,_named_links,_feet_geometry,_urdf_visual_boxes
    from .hygiene_reference import CONTROLS,standing_visual_feet_valid
    w,np=driver.w,driver.w.np; human=w.actor(1)
    # return_to_standing here would undo prepare_standing_care's measured floor
    # offset.  Spine/neck/head FK cannot repair that inherited foot displacement.
    floor=w.floor_at(human.base_pos)
    feet=_feet_geometry(human,_named_links(human),_urdf_visual_boxes(w.runtime['humanoid_urdf']))
    driver._reach_record(dict(stage='V2_BASIN_ANCHORED_START',measured_floor_y=floor,feet=feet,
        static_standing_gate=standing_visual_feet_valid(feet,floor),physical_foot_contact=False))
    if not standing_visual_feet_valid(feet,floor):
        raise UnsupportedMotion('Basin bend requires the original standing foot gate before FK')
    pose=GesturePose(w); clock=float(w.sim.get_world_time()); before=_head_markers(w)
    head=np.asarray(xyz(targets['head_world'])); torso=np.asarray(xyz(targets['upper_torso_world']))
    look=np.asarray(xyz(targets['look_proxy_target_world'])); length=float(np.linalg.norm(before[1]-before[0]))
    if length<1e-5: raise UnsupportedMotion('Native head/eye proxy separation unavailable')
    eye=head+(look-head)/np.linalg.norm(look-head)*length
    goal=np.concatenate([head,eye,torso]); measure=lambda:np.concatenate(_head_markers(w))
    try:
        fit=_solve_fk(pose,_bend_groups(human),measure,goal,iterations=CONTROLS['ik_iterations'],tolerance=.003)
        err=float(np.max(np.linalg.norm((measure()-goal).reshape(-1,3),axis=1)))
        driver._reach_record(dict(stage='V2_SINGLE_DECLARED_BASIN_BEND_FIT',target=goal.tolist(),actual=measure().tolist(),
                                  error_m=err,fit=fit,native_time_before=clock))
        if err>CONTROLS['fit_tolerance_m'] or not math.isfinite(err): raise UnsupportedMotion('Declared basin bend FK did not fit')
        if float(w.sim.get_world_time())!=clock: raise RuntimeError('Paused bend fitting advanced native time')
        endpoint=(list(pose.joints),w.mn.Matrix4(pose.offset),w.mn.Matrix4(pose.base))
    finally: pose.restore();driver.sync_held()
    yield from driver._body_transition(pose,*endpoint,'ENTER_V2_BASIN_BEND')
    actual=_head_markers(w)
    if actual[0][1]>before[0][1]-.08 or actual[2][1]>before[2][1]-.02:
        raise UnsupportedMotion('Actual head and torso did not visibly lower')
    driver._human_authored_posture_active=True
    driver._v2_bend_goal=goal.copy()
    return dict(kind='native_basin_bend',actual_head=actual[0].tolist(),actual_upper_torso=actual[2].tolist(),
                fit=fit,rendered_gaze_validated=False,physical_contact_validated=False)


def _require_current_care_gate(driver,phase,index,goal,actual,feet,floor,*,stage,fit):
    """Retain original gates and preserve the actual rejected sample before raise."""
    from .hygiene_reference import CONTROLS,standing_visual_feet_valid
    w,np=driver.w,driver.w.np
    error=float(np.max(np.linalg.norm((np.asarray(actual)-goal).reshape(-1,3),axis=1)))
    target_ok=math.isfinite(error) and error<=CONTROLS['fit_tolerance_m']
    feet_ok=standing_visual_feet_valid(feet,floor)
    if not target_ok or not feet_ok:
        row=dict(stage=stage,phase=phase,index=index,tick=w.tick,
            native_time_seconds=float(w.sim.get_world_time()),target=goal.tolist(),
            actual=np.asarray(actual).tolist(),error_m=error,fit=fit,feet=feet,
            measured_floor_y=floor,target_gate=target_ok,standing_foot_gate=feet_ok,
            target_tolerance_m=CONTROLS['fit_tolerance_m'],
            standing_foot_limits_world_y=[floor-.005,floor+.04],workflow_committed=False)
        try:row['actual_human_pose']=driver._human_pose_measurement(goal)
        except BaseException as read_error:row['actual_human_pose_read_error']=repr(read_error)
        try:
            driver._reach_record(row)
        except BaseException as logging_error:
            # A secondary log failure must not replace the measured gate failure.
            w.events.append(dict(kind='care_rejection_logging_error',error=repr(logging_error),
                phase=phase,index=index,target_gate=target_ok,standing_foot_gate=feet_ok))
        raise UnsupportedMotion('Actual care path exceeded original target/foot gate' if stage=='V2_PHASE_GATE_FAILED_BEFORE_YIELD'
                                else 'Post-step care target/foot gate failed')
    return error


def execute_care_phase(driver, phase, context=None, *, item=None, sample_count=None):
    """Run one phase, return measured evidence, never grant a workflow ACK.

    The parent coroutine advances physics/captures each yield and must own the
    work/space/item leases.  It acquires and releases tools using its existing
    same-ID machinery.  Sample count and bend target are prospective plan data.
    """
    if phase not in CARE_PHASES: raise UnsupportedMotion('Use dressing/bed bridge for this work')
    if context is None: raise ValueError('Explicit actual care context required')
    from .hygiene_gestures import GesturePose,validate_motion_rows
    from .native_family_pose import _named_links,_arm_groups,_solve_fk,_feet_geometry,_urdf_visual_boxes
    from .hygiene_reference import CONTROLS
    w,np=driver.w,driver.w.np; human=w.actor(1); names=_named_links(human)
    if phase in BENT_PHASES and not hasattr(driver,'_v2_bend_goal'):
        raise UnsupportedMotion('Measured basin bend must precede bent care')
    if phase not in BENT_PHASES:
        from .hygiene_standing_care import prepare_standing_care
        yield from prepare_standing_care(driver)
        driver.__dict__.pop('_v2_bend_goal',None)
    # Current actual head follows the completed bend/standing transition; an
    # earlier standing target is never reused as if it were a bent face point.
    context=CareContext(tuple(w.head_point()),context.forward_world,context.basin_world,
                        context.pump_tip_world,context.tool_axis_length_m)
    samples=phase_samples(phase,context,sample_count)
    required=HELD_TOOLS.get(phase)
    if required and item!=required: raise ValueError('Wrong held tool for care phase')
    def require_grasp():
        if required and (not w.grasp(1).is_grasped or int(w.grasp(1).snap_idx)!=int(w.items[item].object_id)):
            raise UnsupportedMotion('Care requires the actual same-ID human tool grasp')
    require_grasp(); groups=_arm_groups(human,names,'left')
    if ((samples[0]['mode']=='hands' and len(samples[0]['points'])==2)
            or samples[0]['mode']=='tool_axis_with_free_hand'):groups+=_arm_groups(human,names,'right')
    if phase in BENT_PHASES: groups=_bend_groups(human)+groups
    floor=w.floor_at(human.base_pos); urdf=_urdf_visual_boxes(w.runtime['humanoid_urdf'])
    rows=[]; base=np.asarray(human.base_transformation,dtype=float).copy(); driver.phase=phase
    if not hasattr(driver,'motion_rows'):driver.motion_rows={}
    driver.motion_rows[phase]=rows
    def hand(i):return np.asarray(human.ee_transform(i).translation,dtype=float)
    def measure(sample):
        driver.sync_held(); mode=sample['mode']
        if mode=='hands': result=np.concatenate([hand(i) for i in range(len(sample['points']))])
        else:
            anchors=(('tip',) if mode=='tool_tip' else ('tip','air_axis_tail','grip') if mode=='tool_rigid'
                     else ('tip','dispense_axis_tail' if phase=='shampoo_dispense' else 'air_axis_tail'))
            result=np.concatenate([np.asarray(w.items[item].transformation.transform_point(w.mn.Vector3(w.anchor_body(item,a)))) for a in anchors])
            if mode=='tool_axis_with_free_hand':result=np.concatenate([result,hand(1)])
        if phase in BENT_PHASES: result=np.concatenate([np.concatenate(_head_markers(w)),result])
        return result
    for index,sample in enumerate(samples):
        require_grasp(); goal=np.asarray(sample['points'],dtype=float).reshape(-1)
        if phase in BENT_PHASES: goal=np.concatenate([driver._v2_bend_goal,goal])
        pose=GesturePose(w);clock=float(w.sim.get_world_time())
        try:
            fit=_solve_fk(pose,groups,lambda:measure(sample),goal,iterations=CONTROLS['ik_iterations'],tolerance=.003)
            paused_error=float(np.max(np.linalg.norm((np.asarray(measure(sample))-goal).reshape(-1,3),axis=1)))
            if not math.isfinite(paused_error) or paused_error>CONTROLS['fit_tolerance_m']:
                driver._reach_record(dict(stage='V2_PHASE_FIT_FAILED_BEFORE_MOTOR',phase=phase,index=index,
                                          target=goal.tolist(),actual=np.asarray(measure(sample)).tolist(),fit=fit,error_m=paused_error))
                raise UnsupportedMotion('Paused care target cannot fit; no motor interval executed')
            end=(list(pose.joints),w.mn.Matrix4(pose.offset),w.mn.Matrix4(pose.base))
        finally: pose.restore();driver.sync_held()
        if float(w.sim.get_world_time())!=clock: raise RuntimeError('Paused care fitting advanced time')
        if index==0: yield from driver._body_transition(pose,*end,'ENTER_V2_'+phase.upper())
        else:
            pose.joints,pose.offset,pose.base=end;pose.apply();driver.sync_held()
        actual=np.asarray(measure(sample))
        feet=_feet_geometry(human,names,urdf)
        err=_require_current_care_gate(driver,phase,index,goal,actual,feet,floor,
            stage='V2_PHASE_GATE_FAILED_BEFORE_YIELD',fit=fit)
        yield
        driver.sync_held();require_grasp();actual=np.asarray(measure(sample))
        err=float(np.max(np.linalg.norm((actual-goal).reshape(-1,3),axis=1)))
        rows.append(dict(tick=w.tick,native_time_seconds=float(w.sim.get_world_time()),target=goal.tolist(),actual=actual.tolist(),
                         hands_world=[hand(0).tolist(),hand(1).tolist()],native_id=int(w.items[item].object_id) if required else None,
                         same_id_held=bool(required),error_m=err))
        w.write('motion_v2_'+phase+'_partial.json',dict(status='RUNNING_NOT_COMMITTED',phase=phase,rows=rows))
        _require_current_care_gate(driver,phase,index,goal,actual,_feet_geometry(human,names,urdf),floor,
            stage='V2_PHASE_GATE_FAILED_AFTER_INTERVAL',fit=fit)
        if np.max(np.abs(np.asarray(human.base_transformation)-base))>1e-5: raise RuntimeError('Care moved fixed base')
    metrics=validate_motion_rows(rows,CONTROLS['fit_tolerance_m']);driver.phase=None
    evidence=dict(phase=phase,measurement_source='native_adapter',actor='human',samples=len(rows),rows=rows,**metrics,
                  trajectory_complete=True,work_pose_valid=True,workflow_committed_here=False,
                  physical_contact_or_hair_cleanliness=False,rendered_gaze_validated=False)
    if item is not None:
        evidence['native_id']=int(w.items[item].object_id)
        evidence['same_id_held']=bool(required)
    w.write('motion_v2_'+phase+'.json',evidence)
    return evidence


def dressing_targets(chest_world, waist_world, forward, count):
    """Visible held-bundle path waist->chest->shoulder->chest, not cloth physics."""
    chest,waist=xyz(chest_world),xyz(waist_world); f=unit(forward)
    if type(count) is not int or count<4: raise ValueError('Four or more dressing samples required')
    waypoints=(add(waist,scale(f,.16)),add(chest,scale(f,.15)),add(chest,scale(f,.12),(0,.12,0)),add(chest,scale(f,.13)))
    result=[]
    for i in range(count):
        t=i/(count-1)*3;j=min(2,int(t));result.append(lerp(waypoints[j],waypoints[j+1],t-j))
    return result


def validate_clothing_evidence(evidence):
    required=('dressing_motion_verified','same_native_id_released','native_grasp_verified',
              'visual_before_captured','visual_after_captured','whole_garment_visible','bundle_representation_worn')
    if not all(evidence.get(k) is True for k in required): raise UnsupportedMotion('Native clothing/whole-garment visual evidence missing')
    before,after=evidence.get('before_image_sha256'),evidence.get('after_image_sha256')
    if not all(isinstance(x,str) and len(x)==64 for x in (before,after)) or before==after:
        raise UnsupportedMotion('Actual different before/after rendered images required')
    if evidence.get('native_id_before')!=evidence.get('native_id_after') or type(evidence.get('native_id_before')) is not int:
        raise UnsupportedMotion('Same actual night-clothes native ID required')
    if set(evidence.get('visible_garment_parts',()))!=set(GARMENT_PARTS): raise UnsupportedMotion('Complete top/arms/trousers representation required')
    return True


def bed_motion_contract(geometry,entry_floor_world,*,sit_inset_m=.12,pelvis_above_mattress_m=.10,bed_rest_profile=None):
    """Declare one bed-edge/center candidate from measured mattress, never COM."""
    if bed_rest_profile not in (None,BED_EDGE_SEATED):raise ValueError('Unknown bed-rest goal')
    support=xyz(geometry['mattress_support_world_m']);bounds=geometry['mattress_usable_world_bounds']
    lo,hi=xyz(bounds['min']),xyz(bounds['max']);entry=xyz(entry_floor_world)
    head=unit((xyz(geometry['head_direction_world'])[0],0.,xyz(geometry['head_direction_world'])[2]))
    right=(head[2],0.,-head[0]);center=((lo[0]+hi[0])/2,support[1],(lo[2]+hi[2])/2)
    if lo[0]>=hi[0] or lo[2]>=hi[2] or not (lo[0]<=support[0]<=hi[0] and lo[2]<=support[2]<=hi[2]):
        raise ValueError('Actual mattress support must lie in nonempty measured footprint')
    if type(geometry['native_id']) is not int or geometry['native_id']<0 or not geometry.get('handle'):raise ValueError('Actual nonnegative bed identity required')
    if not (0<sit_inset_m<.3 and 0<pelvis_above_mattress_m<.3):raise ValueError('Explicit bounded bed candidate offsets required')
    corners=[(x,0,z) for x in (lo[0],hi[0]) for z in (lo[2],hi[2])]
    halfwidth=max(abs(sum((p[i]-center[i])*right[i] for i in (0,2))) for p in corners)
    if halfwidth<=sit_inset_m+.12:raise UnsupportedMotion('Measured mattress too narrow for declared sitting inset')
    sign=1 if sum((entry[i]-center[i])*right[i] for i in (0,2))>=0 else -1
    side=scale(right,sign);sit=add(center,scale(side,halfwidth-sit_inset_m));inward=scale(side,-1)
    person_right=(-inward[2],0.,inward[0])
    hands=[add(sit,scale(person_right,-.13),scale(inward,.16),(0,.025,0)),add(sit,scale(person_right,.13),scale(inward,.16),(0,.025,0))]
    result=dict(bed_support_native_ids=[geometry['native_id']],bed_handle=geometry['handle'],bed_min_world=lo,bed_max_world=hi,
        mattress_surface_y_m=support[1],
        bed_sit_world=sit,bed_sit_facing_target_world=add(sit,scale(inward,.45)),bed_sit_hand_targets_world=hands,
        bed_pelvis_world=add(center,(0,pelvis_above_mattress_m,0)),bed_long_axis_world=head,
        bed_entry_floor_world=entry,maximum_head_pelvis_height_difference_m=.25,maximum_support_ray_gap_m=.40,
        candidate_source='Single declared offsets from actual mattress support/footprint; body COM is not used',native_validated=False)
    if bed_rest_profile==BED_EDGE_SEATED:
        result.update(bed_rest_profile=BED_EDGE_SEATED,bed_sit_facing_target_world=add(sit,scale(side,.45)),
            seated_facing_policy='OUTWARD_NORMAL_OF_SAME_DECLARED_ENTRY_EDGE',seated_foot_support='dangling')
    return result


class NativeGarmentRepresentation:
    """Seven preloaded kinematic native props bound to actual humanoid bones.

    The world owns templates/materials and initial off-scene setup.  Activation
    is an explicit semantic representation after measured dressing/release, as
    with existing packed-item representation; not transport or cloth simulation.
    """
    def __init__(self,world,bindings,visibility_probe=None):
        if set(bindings)!=set(GARMENT_PARTS): raise UnsupportedMotion('Seven declared pajama-part bindings required')
        self.w=world;self.bindings=bindings;self.active=False;self.visibility_probe=visibility_probe
        from .native_family_pose import _named_links
        self.names=_named_links(world.actor(1))
        for key,b in bindings.items():
            if b.get('bone') not in self.names or b.get('native_object') is None or not b.get('mesh_sha256'):
                raise UnsupportedMotion('Actual bone, mesh provenance and preloaded native object required: '+key)

    def sync(self):
        if not self.active:return []
        from .native_family_pose import _world_transform
        from .native_mesh_frames import native_rows
        from .workspace_transitions import rigid
        w,np=self.w,self.w.np;rows=[]
        for key,b in self.bindings.items():
            node=w.actor(1).sim_obj.get_link_scene_node(self.names[b['bone']])
            local=rigid(b['bone_from_visual']); target=_world_transform(node)@w.mn.Matrix4([[local[r,c] for r in range(4)] for c in range(4)])
            obj=b['native_object'];obj.transformation=target
            actual=native_rows(obj.transformation);expected=native_rows(target)
            if np.max(np.abs(np.asarray(actual)-np.asarray(expected)))>1e-5: raise RuntimeError('Garment bone transform readback differs')
            rows.append(dict(part=key,native_id=int(obj.object_id),bone=b['bone'],actual_world=actual,mesh_sha256=b['mesh_sha256']))
        return rows

    def visibility(self):
        if self.visibility_probe is None:raise UnsupportedMotion('Actual rendered garment visibility binding missing')
        rows=[]
        for key,b in self.bindings.items():
            row=self.visibility_probe(b['native_object'])
            if (row.get('measurement_source') not in ('native_render_object_id','native_rgb_before_after_part_roi') or row.get('visible') is not True
                    or row.get('hit_native_id')!=int(b['native_object'].object_id)):
                raise UnsupportedMotion('Actual garment part not visibly observed: '+key)
            if row.get('part', key) != key:raise UnsupportedMotion('Actual garment part identity differs: '+key)
            rows.append(dict(row,part=key))
        return rows

    def activate(self,item,release_evidence,semantic_authorization):
        if self.active or item!='night_clothes_bundle': raise UnsupportedMotion('One fresh night-clothes representation transition required')
        if not (release_evidence.get('native_grasp_verified') is True and release_evidence.get('same_native_id_released') is True
                and release_evidence.get('dressing_motion_verified') is True and semantic_authorization.get('acknowledged_dressing_use') is True):
            raise UnsupportedMotion('Actual dressing, release and semantic use ACK precede representation')
        w=self.w;obj=w.items[item]
        if int(obj.object_id)!=release_evidence.get('native_id') or w.grasp(1).is_grasped:
            raise UnsupportedMotion('Original bundle released and hand empty before representation')
        before=list(obj.translation);obj.collidable=False
        obj.translation=w.mn.Vector3(0.,-1000.-int(obj.object_id),0.)
        for binding in self.bindings.values():
            part=binding['native_object'];part.collidable=False
            if bool(part.collidable):raise RuntimeError('Worn garment must be noncolliding visual geometry')
        self.active=True;parts=self.sync()
        return dict(native_id=int(obj.object_id),released_before_representation=before,hidden_bundle_position=list(obj.translation),
                    visible_garment_parts=[x['part'] for x in parts],actual_part_bindings=parts,
                    bundle_representation_worn=True,semantic_representation_only=True,physical_cloth=False)


def _current_capture(world):
    import hashlib,json
    if not world.frame_rows:raise UnsupportedMotion('Actual captured before/after frame required')
    row=world.frame_rows[-1]
    if row['tick']!=world.tick or row['capture_time_before']!=row['capture_time_after']:
        raise UnsupportedMotion('Capture must belong to current paused native state')
    folder=world.out/'inputs'/('%06d'%world.tick);metadata=folder/'metadata.json'
    if hashlib.sha256(metadata.read_bytes()).hexdigest()!=row.get('input_metadata_sha256'):
        raise UnsupportedMotion('Current model-input metadata identity differs')
    saved=json.loads(metadata.read_text(encoding='utf-8'));path=folder/'human.png'
    value=hashlib.sha256(path.read_bytes()).hexdigest()
    if value!=saved['hashes']['human.png']:raise UnsupportedMotion('Actual raw human PNG differs')
    return dict(sha256=value,path=str(path),camera=deepcopy(row['cameras']['human']),tick=world.tick)


def execute_change_clothes(driver,garment,*,sample_count,authorize_representation):
    """Measured bundle/body motion, same-ID release, then explicit worn visuals.

    Caller acquires the real bundle before entry.  authorize_representation is
    the V2 workflow's acknowledged-use transaction (not its final work ACK).
    The final work may commit only after returned visual evidence is accepted.
    Call garment.sync from the normal tick sync after activation, including bed.
    """
    from .hygiene_gestures import GesturePose,validate_motion_rows
    from .hygiene_reference import CONTROLS,standing_visual_feet_valid
    from .native_family_pose import _named_links,_link_position,_arm_groups,_solve_fk,_feet_geometry,_urdf_visual_boxes
    w,np=driver.w,driver.w.np;human=w.actor(1);item='night_clothes_bundle';obj=w.items[item];expected=int(obj.object_id)
    gm=w.grasp(1)
    if not gm.is_grasped or int(gm.snap_idx)!=expected:raise UnsupportedMotion('Acquire the real night-clothes bundle first')
    yield from driver.return_to_standing()
    from .hygiene_standing_care import prepare_standing_care
    yield from prepare_standing_care(driver)
    names=_named_links(human)
    if any(k not in names for k in ('spine3','left_hip','right_hip')):raise UnsupportedMotion('Actual chest/hip markers required')
    chest=_link_position(human,names['spine3']);waist=(_link_position(human,names['left_hip'])+_link_position(human,names['right_hip']))/2
    yaw=float(human.base_rot);forward=(math.cos(yaw),0.,-math.sin(yaw));right=np.asarray([-forward[2],0,forward[0]])
    targets=dressing_targets(chest,waist,forward,sample_count);groups=_arm_groups(human,names,'left')+_arm_groups(human,names,'right')
    floor=w.floor_at(human.base_pos);urdf=_urdf_visual_boxes(w.runtime['humanoid_urdf']);rows=[]
    for index,target in enumerate(targets):
        if not gm.is_grasped or int(gm.snap_idx)!=expected:raise UnsupportedMotion('Dressing lost same-ID bundle grasp')
        goal=np.concatenate([target,np.asarray(target)+right*.10]);measure=lambda:np.concatenate([np.asarray(human.ee_transform(i).translation) for i in (0,1)])
        pose=GesturePose(w);clock=float(w.sim.get_world_time())
        try:
            fit=_solve_fk(pose,groups,measure,goal,iterations=CONTROLS['ik_iterations'],tolerance=.003)
            error=float(np.max(np.linalg.norm((measure()-goal).reshape(-1,3),axis=1)))
            if not math.isfinite(error) or error>CONTROLS['fit_tolerance_m']:raise UnsupportedMotion('Dressing same-target hand fit failed')
            end=(list(pose.joints),w.mn.Matrix4(pose.offset),w.mn.Matrix4(pose.base))
        finally:pose.restore();driver.sync_held()
        if float(w.sim.get_world_time())!=clock:raise RuntimeError('Paused dressing fit advanced time')
        if index==0:yield from driver._body_transition(pose,*end,'ENTER_V2_DRESSING_REACH')
        else:pose.joints,pose.offset,pose.base=end;pose.apply();driver.sync_held()
        driver.actions[1]='CHANGE CLOTHES measured bundle-to-body motion';yield
        driver.sync_held();actual=measure();error=float(np.max(np.linalg.norm((actual-goal).reshape(-1,3),axis=1)))
        if error>CONTROLS['fit_tolerance_m'] or not standing_visual_feet_valid(_feet_geometry(human,names,urdf),floor):
            raise UnsupportedMotion('Actual dressing path/feet gate failed')
        rows.append(dict(tick=w.tick,native_time_seconds=float(w.sim.get_world_time()),actual=actual.tolist(),target=goal.tolist(),hands_world=actual.tolist(),native_id=expected))
    metrics=validate_motion_rows(rows,CONTROLS['fit_tolerance_m']);before=_current_capture(w)
    body_before=np.asarray(human.sim_obj.transformation).copy();joints_before=np.asarray(human.sim_obj.joint_positions).copy()
    gm.desnap(force=True)
    if gm.is_grasped:raise UnsupportedMotion('Bundle native release did not finish')
    driver.attachments.pop(1,None)
    release=dict(native_id=expected,native_grasp_verified=True,same_native_id_released=True,dressing_motion_verified=True,
                 release_tick=w.tick,actual_release_world=list(obj.translation),rows=rows,**metrics)
    authorization=authorize_representation(release)
    representation=garment.activate(item,release,authorization);driver.actions[1]='CHANGE CLOTHES explicit worn pajama representation'
    yield;garment.sync();visibility=garment.visibility();after=_current_capture(w)
    if (np.max(np.abs(np.asarray(human.sim_obj.transformation)-body_before))>1e-5
            or np.max(np.abs(np.asarray(human.sim_obj.joint_positions)-joints_before))>1e-5 or before['camera']!=after['camera']):
        raise UnsupportedMotion('Clothing before/after body pose or camera moved; delta is ambiguous')
    evidence=dict(release,**representation,native_id_before=expected,native_id_after=int(obj.object_id),
                  visual_before_captured=True,visual_after_captured=True,before_image_sha256=before['sha256'],after_image_sha256=after['sha256'],
                  before_raw_human_capture=before,after_raw_human_capture=after,
                  whole_garment_visible=True,garment_visibility=visibility,workflow_committed_here=False)
    validate_clothing_evidence(evidence);w.write('motion_v2_change_clothes.json',evidence);return evidence


BED_EDGE_SEATED = 'bed_edge_seated_v1'


def validate_seated_body(audit,contract):
    """Measured seated body only; packing hand-target error is not this goal."""
    legs=audit.get('legs',[]);floor=audit.get('floor_y')
    if len(legs)!=2 or {x.get('side') for x in legs}!={'left','right'} or type(floor) not in (int,float) or not math.isfinite(floor):
        raise UnsupportedMotion('Actual seated legs and floor required')
    for leg in legs:
        angle=leg.get('knee_angle_degrees');forward=leg.get('knee_forward_of_hip_m')
        if (type(angle) not in (int,float) or type(forward) not in (int,float)
                or not math.isfinite(angle) or not math.isfinite(forward)
                or not 55<=angle<=135 or forward<.20
                or abs(xyz(leg['hip_world'])[1]-xyz(leg['knee_world'])[1])>=.20):
            raise UnsupportedMotion('Actual bent-knee seated body not verified')
    feet=audit.get('foot_visual_world_bounds',[])
    if not feet or min(xyz(f['min_world'])[1] for f in feet)<floor-.003:
        raise UnsupportedMotion('Actual seated feet penetrate floor or geometry missing')
    pelvis=xyz(audit['pelvis_world']);seat=xyz(contract['bed_sit_world'])
    wanted=add(seat,(0,.10,0))
    if max(abs(a-b) for a,b in zip(pelvis,wanted))>.045:
        raise UnsupportedMotion('Actual seated pelvis is not at declared bed edge')
    return dict(native_seated_body_verified=True,precise_hand_target_fit_required=False,
        physical_contact_validated=False)


def _validate_seated_bed_geometry(row,contract):
    if row.get('same_native_state') is not True or row.get('hands_empty') is not True:
        raise UnsupportedMotion('Current empty-handed seated state required')
    if row.get('bed_rest_profile')!=BED_EDGE_SEATED:
        raise UnsupportedMotion('Explicit actual bed-edge seated sample required')
    validate_seated_body(row.get('seated_pose_audit',{}),contract)
    pelvis=xyz(row['markers']['pelvis']);lo,hi=xyz(contract['bed_min_world']),xyz(contract['bed_max_world'])
    if not lo[0]<=pelvis[0]<=hi[0] or not lo[2]<=pelvis[2]<=hi[2]:
        raise UnsupportedMotion('Seated pelvis outside measured bed footprint')
    hit=row.get('bed_ray_hits',{}).get('pelvis',{});distance=hit.get('distance_m')
    if (type(hit.get('object_id')) is not int or hit['object_id'] not in contract['bed_support_native_ids']
            or type(distance) not in (int,float) or not math.isfinite(distance)
            or not 0<=distance<=contract['maximum_support_ray_gap_m']):
        raise UnsupportedMotion('Actual seated pelvis lacks named bed support')


def _validate_bed_geometry(row,contract):
    if contract.get('bed_rest_profile')==BED_EDGE_SEATED:
        return _validate_seated_bed_geometry(row,contract)
    raw_ids=contract['bed_support_native_ids']
    if any(type(i) is not int or i<0 for i in raw_ids):raise UnsupportedMotion('Actual nonnegative bed native IDs required')
    ids=set(raw_ids);lo=xyz(contract['bed_min_world']);hi=xyz(contract['bed_max_world'])
    if not ids or lo[0]>=hi[0] or lo[2]>=hi[2] or lo[1]>hi[1]: raise ValueError('Declared actual bed footprint/IDs required')
    surface=contract.get('mattress_surface_y_m')
    if surface is None and abs(hi[1]-lo[1])<=1e-5:surface=lo[1]
    if type(surface) not in (int,float) or not math.isfinite(surface) or not lo[1]-1e-5<=surface<=hi[1]+1e-5:
        raise UnsupportedMotion('Actual measured mattress surface Y is required; body COM is not a fallback')
    gap=contract['maximum_support_ray_gap_m']
    if type(gap) not in (int,float) or not math.isfinite(gap) or gap<=0:raise ValueError('Positive actual bed-ray gap bound required')
    if row.get('same_native_state') is not True or row.get('hands_empty') is not True: raise UnsupportedMotion('Current empty-handed native bed state required')
    markers=row.get('markers',{})
    if set(markers)!= {'head','pelvis','left_heel','right_heel'}: raise UnsupportedMotion('Actual four lying markers required')
    for key,point in markers.items():
        p=xyz(point)
        if not (lo[0]<=p[0]<=hi[0] and lo[2]<=p[2]<=hi[2]): raise UnsupportedMotion('Lying marker outside bed footprint: '+key)
        if p[1]<surface-1e-5:raise UnsupportedMotion('Actual body marker penetrates measured mattress surface: '+key)
    hits=row.get('bed_ray_hits',{})
    if set(hits)!=set(markers) or any(type(h.get('object_id')) is not int or h['object_id'] not in ids
            or h.get('within_declared_gap') is not True or type(h.get('distance_m')) not in (int,float)
            or not math.isfinite(h['distance_m']) or not 0<=h['distance_m']<=gap for h in hits.values()):
        raise UnsupportedMotion('Actual bed support rays missing/wrong support')
    height=contract['maximum_head_pelvis_height_difference_m']
    if type(height) not in (int,float) or not math.isfinite(height) or height<=0:raise ValueError('Positive lying-orientation height bound required')
    if abs(markers['head'][1]-markers['pelvis'][1])>height:
        raise UnsupportedMotion('Actual body is not in the declared lying orientation')


def validate_bed_samples(rows,contract):
    """Current native marker enclosure and actual bed-only ray hits, no sleep biology."""
    if len(rows)<3: raise UnsupportedMotion('At least three measured lying/rest samples required')
    for row in rows:_validate_bed_geometry(row,contract)
    times=[r['native_time_seconds'] for r in rows]
    if any(type(t) not in (int,float) or not math.isfinite(t) or t<0 for t in times) or any(b<=a for a,b in zip(times,times[1:])):
        raise UnsupportedMotion('Strictly advancing measured native rest intervals required')
    seated=contract.get('bed_rest_profile')==BED_EDGE_SEATED
    result=dict(native_lying_pose_verified=not seated,actual_bed_support_verified=True,samples=len(rows),
                measured_rest_seconds=times[-1]-times[0],physiological_sleep_validated=False,physical_contact_validated=False)
    if seated:result.update(native_seated_pose_verified=True,bed_rest_profile=BED_EDGE_SEATED)
    return result


def native_bed_sample(driver,contract):
    from .native_family_pose import _named_links,_link_position
    w,np=driver.w,driver.w.np;human=w.actor(1);names=_named_links(human)
    required=('head','left_hip','right_hip','left_ankle','right_ankle')
    if any(k not in names for k in required):raise UnsupportedMotion('Actual head/hip/ankle native markers required')
    markers=dict(head=_link_position(human,names['head']),pelvis=(_link_position(human,names['left_hip'])+_link_position(human,names['right_hip']))/2,
                 left_heel=_link_position(human,names['left_ankle']),right_heel=_link_position(human,names['right_ankle']))
    link_ids=getattr(human.sim_obj,'link_object_ids',None)
    if not isinstance(link_ids,dict) or not link_ids or any(type(i) is not int or i<0 for i in link_ids):
        raise UnsupportedMotion('Actual humanoid link-object ID mapping required for bed rays')
    excluded={int(human.sim_obj.object_id)}|{int(x) for x in link_ids}|set(int(x) for x in contract.get('garment_native_ids',()))
    hits={};raw_hits={}
    for key,p in markers.items():
        raw=w.sim.cast_ray(w.hs.geo.Ray(w.mn.Vector3(p+np.asarray([0,.02,0])),w.mn.Vector3(0,-1,0))).hits
        raw_hits[key]=[dict(object_id=int(h.object_id),distance_m=float(h.ray_distance)) for h in raw]
        candidates=[]
        for h in raw:
            if int(h.object_id) in excluded:continue
            distance=float(h.ray_distance)
            if not math.isfinite(distance) or distance<0:raise UnsupportedMotion('Actual bed-ray distance is invalid')
            candidates.append(h)
        first=min(candidates,key=lambda h:float(h.ray_distance)) if candidates else None
        hits[key]=dict(object_id=int(first.object_id) if first else None,
            distance_m=float(first.ray_distance) if first else None,
            within_declared_gap=bool(first is not None and float(first.ray_distance)<=contract['maximum_support_ray_gap_m']))
    result=dict(tick=w.tick,native_time_seconds=float(w.sim.get_world_time()),same_native_state=True,
                hands_empty=all(not g.is_grasped for u,i,g in driver.all_grasps()),markers={k:v.tolist() for k,v in markers.items()},bed_ray_hits=hits,
                raw_bed_ray_hits=raw_hits,excluded_native_ids=sorted(excluded),
                actual_human_root_native_id=int(human.sim_obj.object_id),actual_human_link_native_ids=sorted(int(x) for x in link_ids))
    if contract.get('bed_rest_profile')==BED_EDGE_SEATED:
        seat=getattr(driver,'bed_seated_pose',None)
        if seat is None or seat.human is not human:raise UnsupportedMotion('Actual current seated pose authority missing')
        result.update(bed_rest_profile=BED_EDGE_SEATED,seated_pose_audit=seat.audit())
    return result


def lying_rotation(body_long_world,face_proxy_world,bed_long_world):
    """Rigidly map measured body-long/face-proxy axes to bed-long/ceiling.

    No importer/local-axis sign is guessed and no target-directed sign flip is
    allowed.  This only authors one endpoint candidate, not a support/contact fit.
    """
    import numpy as np
    def basis(long,front):
        y=np.asarray(unit(long));z=np.asarray(xyz(front));z=z-y*float(np.dot(z,y))
        z=np.asarray(unit(z));x=np.cross(y,z)
        return np.stack([x,y,z],axis=1)
    before=basis(body_long_world,face_proxy_world)
    after=basis(bed_long_world,(0,1,0))
    return after@before.T


def fit_native_bed_waypoints(driver,contract):
    """One paused native sit fit and one measured-axis recline candidate.

    Required plan fields include bed_sit_world, bed_sit_hand_targets_world,
    bed_sit_facing_target_world, bed_pelvis_world, bed_long_axis_world and the
    bed support contract.  Bed/height/pose search is deliberately absent.  A
    failed fixed candidate is unsupported and restores the input pose.
    """
    from .hygiene_gestures import GesturePose
    from .native_family_pose import set_seated_pose,_named_links,_link_position
    from .native_mesh_frames import native_rows
    from .workspace_transitions import rigid
    w,np=driver.w,driver.w.np;human=w.actor(1);original=GesturePose(w);clock=float(w.sim.get_world_time())
    result=[]
    try:
        seated=contract.get('bed_rest_profile')==BED_EDGE_SEATED
        controls=dict(hand_targets=contract['bed_sit_hand_targets_world'])
        if seated:controls=dict(hand_targets=None,fit_hands=False,foot_support='dangling')
        seat=set_seated_pose(w.env,1,contract['bed_sit_world'],contract['bed_sit_facing_target_world'],
            floor_y=w.floor_at(human.base_pos),urdf_path=w.runtime['humanoid_urdf'],
            hand_tolerance=.025,leg_iterations=70,arm_iterations=70,**controls)
        audit=seat.audit()
        if seated:
            w.write('private/native_v2_bed_seated_fit.json',dict(bed_rest_profile=BED_EDGE_SEATED,
                not_model_input=True,contract=contract,endpoint_audit=audit,
                candidate_pose=dict(joints=list(seat.joints),offset=native_rows(seat.offset),base=native_rows(seat.base)),
                tick=w.tick,native_time_seconds=clock,workflow_committed_here=False))
            validate_seated_body(audit,contract)
        elif not audit['packing_work_pose_fit']:raise UnsupportedMotion('Single declared bed-edge sitting candidate did not fit')
        result.append(dict(kind='sit_on_bed',joints=list(seat.joints),offset=native_rows(seat.offset),base=native_rows(seat.base),
                           native_pose_fit_verified=True,endpoint_audit=audit,physical_contact=False))
        if seated:
            driver.bed_seated_pose=seat
            return result
        original.restore();driver.sync_held()
        names=_named_links(human)
        required=('head','left_hip','right_hip','left_ankle','right_ankle')
        if any(k not in names for k in required):raise UnsupportedMotion('Measured body axis markers missing')
        head,eye,unused=_head_markers(w)
        pelvis=(_link_position(human,names['left_hip'])+_link_position(human,names['right_hip']))/2
        heels=(_link_position(human,names['left_ankle'])+_link_position(human,names['right_ankle']))/2
        R=lying_rotation(head-heels,eye-head,contract['bed_long_axis_world'])
        Q=np.eye(4);Q[:3,:3]=R;Q[:3,3]=np.asarray(xyz(contract['bed_pelvis_world']))-R@pelvis
        actual0=rigid(native_rows(human.sim_obj.transformation));O0=rigid(native_rows(original.offset));B0=rigid(native_rows(original.base))
        # Derive the source-pinned SDK offset convention from actual readback.
        C=np.linalg.inv(actual0@np.linalg.inv(O0))@B0
        Cnative=rigid(native_rows(human.offset_transform_base))
        if np.max(np.abs(C-Cnative))>1e-5:raise UnsupportedMotion('Actual SDK base/offset composition differs from pinned relation')
        B1=B0.copy();p=np.asarray(xyz(contract['bed_pelvis_world']));B1[:3,3]=[p[0],w.floor_at(human.base_pos),p[2]]
        desired=Q@actual0;O1=np.linalg.inv(B1@np.linalg.inv(C))@desired
        pose=GesturePose(w);pose.offset=w.mn.Matrix4([[O1[r,c] for r in range(4)] for c in range(4)])
        pose.base=w.mn.Matrix4([[B1[r,c] for r in range(4)] for c in range(4)]);pose.apply();driver.sync_held()
        if np.max(np.abs(np.asarray(human.sim_obj.transformation)-desired))>1e-5:
            raise UnsupportedMotion('Actual native recline endpoint readback differs')
        observation=native_bed_sample(driver,contract);_validate_bed_geometry(observation,contract)
        result.append(dict(kind='recline_on_bed',joints=list(pose.joints),offset=native_rows(pose.offset),base=native_rows(pose.base),
                           native_pose_fit_verified=True,endpoint_audit=observation,physical_contact=False,rendered_face_front='PENDING_VISUAL_REVIEW'))
        if float(w.sim.get_world_time())!=clock:raise RuntimeError('Paused bed endpoint fitting advanced native time')
        return result
    finally:original.restore();driver.sync_held()


def execute_bed_transition(driver,waypoints,contract,*,rest_samples,garment=None):
    """Execute explicit sit/recline native joint/root waypoints, then audit rest.

    Waypoints are separately fitted/frozen actual-native snapshots, not guessed
    universal joint angles.  No endpoint generation, alternate bed/pose search or
    timer-only fallback occurs here.  Every intermediate pose is rendered by the
    caller.  A generic world-wide collision/skin check is not claimed.
    """
    from .hygiene_gestures import GesturePose
    from .workspace_transitions import rigid,rotation_quaternion,rotation_matrix,slerp,joint_distance,interpolate_joints
    from .native_mesh_frames import native_rows
    w,np=driver.w,driver.w.np;human=w.actor(1)
    if garment is None or not garment.active:raise UnsupportedMotion('Current worn pajama visual binding required before bed')
    seated=contract.get('bed_rest_profile')==BED_EDGE_SEATED
    expected=['sit_on_bed'] if seated else ['sit_on_bed','recline_on_bed']
    if [x.get('kind') for x in waypoints]!=expected:
        raise UnsupportedMotion('Explicit fitted sit and recline waypoints required')
    if type(rest_samples) is not int or rest_samples<3:raise ValueError('Three or more explicit rest samples required')
    if any(g.is_grasped for u,i,g in driver.all_grasps()):raise UnsupportedMotion('Both actors must release held tools before bed transition')
    groups=[]
    for link in human.sim_obj.get_link_ids():
        count=int(human.sim_obj.get_link_num_joint_pos(link))
        if count:groups.append(dict(offset=int(human.sim_obj.get_link_joint_pos_offset(link)),count=count))
    for end in waypoints:
        if end.get('native_pose_fit_verified') is not True:raise UnsupportedMotion('Unverified bed endpoint cannot execute')
        pose=GesturePose(w);startj=np.asarray(pose.joints,dtype=float);endj=np.asarray(end['joints'],dtype=float)
        O0,O1=rigid(native_rows(pose.offset)),rigid(end['offset']);B0,B1=rigid(native_rows(pose.base)),rigid(end['base'])
        qo0,qo1=rotation_quaternion(O0),rotation_quaternion(O1);qb0,qb1=rotation_quaternion(B0),rotation_quaternion(B1)
        from .workspace_transitions import qangle
        count=max(8,int(math.ceil(np.linalg.norm(O1[:3,3]-O0[:3,3])/.08)),int(math.ceil(np.linalg.norm(B1[:3,3]-B0[:3,3])/.08)),
                  int(math.ceil(max(qangle(qo0,qo1),qangle(qb0,qb1))/.12)),int(math.ceil(joint_distance(startj,endj,groups)/.18)))
        for frame in range(1,count+1):
            u=frame/count;O=np.eye(4);B=np.eye(4)
            O[:3,:3]=rotation_matrix(slerp(qo0,qo1,u));B[:3,:3]=rotation_matrix(slerp(qb0,qb1,u))
            O[:3,3]=O0[:3,3]*(1-u)+O1[:3,3]*u;B[:3,3]=B0[:3,3]*(1-u)+B1[:3,3]*u
            pose.joints=interpolate_joints(startj,endj,groups,u).tolist()
            pose.offset=w.mn.Matrix4([[O[r,c] for r in range(4)] for c in range(4)]);pose.base=w.mn.Matrix4([[B[r,c] for r in range(4)] for c in range(4)])
            pose.apply();driver.sync_held();garment.sync();driver.actions[1]='BED '+end['kind'];yield
            if not np.isfinite(np.asarray(human.sim_obj.transformation)).all():raise RuntimeError('Nonfinite actual bed transition readback')
    rows=[]
    for unused in range(rest_samples):
        driver.actions[1]='REST seated at bed edge' if seated else 'REST lying on bed'
        yield;garment.sync();rows.append(native_bed_sample(driver,contract))
    result=validate_bed_samples(rows,contract);result['rows']=rows;result['workflow_committed_here']=False
    w.write('motion_v2_sleep.json',result);return result
